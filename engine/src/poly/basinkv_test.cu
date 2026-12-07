// src/poly/basinkv_test.cu - Comprehensive GPU unit tests for BasinKV (CUDA & HIP).
// Exits with code 77 (CTest SKIP) when no GPU is available.
#include "basinkv.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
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
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int g_failures = 0;

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        std::fprintf(stderr, "CUDA ERROR (%s): %s\n", what, cudaGetErrorString(err));
        std::exit(1);
    }
}

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

// Reference orthonormal Walsh-Hadamard transform on host (FP64) matching basinkv.cu's block-64/32 butterfly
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
        // Matches basinkv.cu: 64-wide block WHT per tile, OR full power-of-2? Check basinkv.cu!
        // In basinkv.cu, warp WHT runs full power-of-2 for 64/128/256/512 and 64-wide tiles for 192/320.
        fwht_block_f64(out.data(), D);
    } else {
        for (int off = 0; off < D; off += 64) fwht_block_f64(out.data() + off, 64);
    }
}

inline float f16_bits_to_f32(uint16_t bits) {
    half h;
    std::memcpy(&h, &bits, sizeof(h));
    return __half2float(h);
}

// Verify strict bijection & valid ranges of page tables for (seq, layer)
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
        // Zero-hole check in sparse steady state: every slot 0..W-1 must be occupied!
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

// ---- Test 1: Quest INT8 outward rounding exactness + Shrunk-Box scoring parity ----
void test_quest_index_and_scoring() {
    std::printf("Test 1: Quest INT8 outward rounding & Shrunk-Box scoring parity...\n");
    for (int D : {128, 256}) {
        for (float alpha : {0.25f, 1.0f}) {
            BasinKvConfig cfg;
            cfg.n_layers = 1;
            cfg.n_head_q = 16;
            cfg.n_head_kv = 2;
            cfg.head_dim = D;
            cfg.block_size = 16;
            cfg.sink_blocks = 2;
            cfg.sparse_blocks = 10;
            cfg.local_blocks = 4;
            cfg.max_seq_len = 512;
            cfg.quest_alpha = alpha;
            cfg.index_mode = BasinIndexMode::kQuestInt8;
            cfg.host_quant = BasinHostQuant::kInt8;

            BasinKvPool pool;
            pool.init(cfg);

            std::mt19937 rng(12345 + D * 7 + (alpha < 0.5f ? 1 : 2));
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
            // Inject adversarial values in block 5: near-zero, identical, large magnitude
            for (int t = 0; t < 16; ++t) {
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 0] = 1e-4f;
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 1] = -42.5f;
                h_k[static_cast<size_t>(5 * 16 + t) * Hk * D + 2] = (t == 7) ? 31.25f : -0.001f;
            }

            float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
            check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t1 dk");
            check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t1 dv");
            check_cuda(cudaMalloc(&d_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t1 dq");
            check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t1 ds");
            check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d k");
            check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d v");

            pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
            check_cuda(cudaDeviceSynchronize(), "t1 sync prefill");

            // Read back Quest INT8 bounds and verify STRICT outward rounding vs FP16-rounded K!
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
                            float f16 = __half2float(__float2half(orig));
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

            // Score query on GPU and compare against exact FP64 Shrunk-Box reference using the sealed bounds
            std::vector<float> h_q(static_cast<size_t>(Hq) * D);
            for (float& x : h_q) x = nd(rng);
            check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t1 h2d q");
            pool.score_layer_f32(0, d_q, d_scores);
            check_cuda(cudaDeviceSynchronize(), "t1 score sync");

            std::vector<float> gpu_scores(static_cast<size_t>(Hk) * M);
            check_cuda(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost), "t1 d2h s");

            const int32_t elig_start = cfg.sink_blocks;
            const int32_t elig_end = n_blks - cfg.local_blocks;
            const int32_t G = Hq / Hk;
            double max_err = 0.0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = elig_start; b < elig_end; ++b) {
                    const int64_t bidx = static_cast<int64_t>(h) * M + b;
                    double best = -std::numeric_limits<double>::infinity();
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
                        best = std::max(best, sc);
                    }
                    double err = std::fabs(static_cast<double>(gpu_scores[bidx]) - best);
                    max_err = std::max(max_err, err);
                }
            }
            expect_true(max_err < 1e-3, "Quest shrunk-box GPU score matches FP64 reference");

            cudaFree(d_scores);
            cudaFree(d_q);
            cudaFree(d_v);
            cudaFree(d_k);
        }
    }
}

// ---- Test 2: SphereIndex INT4 WHT sealing & scoring parity ----
void test_sphere_index_and_scoring() {
    std::printf("Test 2: SphereIndex INT4 WHT sealing & scoring parity (D=64, 128, 256, 512)...\n");
    for (int D : {64, 128, 256, 512}) {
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
        // Plant an aligned needle block at block 10 so query clearly ranks it #1
        std::vector<float> h_q(static_cast<size_t>(Hq) * D);
        for (float& x : h_q) x = nd(rng);
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    h_k[(static_cast<size_t>(10 * cfg.block_size + t) * Hk + h) * D + d] =
                        3.5f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t2 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t2 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t2 dq");
        check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t2 ds");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t2 h2d q");

        pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
        pool.score_layer_f32(0, d_q, d_scores);
        check_cuda(cudaDeviceSynchronize(), "t2 sync");

        std::vector<uint8_t> packed;
        std::vector<float> scales;
        std::vector<uint16_t> radii_f16;
        pool.read_sphere_index(0, packed, scales, radii_f16);
        std::vector<float> gpu_scores(static_cast<size_t>(Hk) * cfg.max_blocks());
        check_cuda(cudaMemcpy(gpu_scores.data(), d_scores, gpu_scores.size() * sizeof(float), cudaMemcpyDeviceToHost), "t2 d2h");

        // Verify planted needle block 10 is strict argmax on every KV head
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

        // Verify SphereIndex score matches FP64 reference reconstructed from packed WHT-INT4 centroid + radii
        std::vector<float> signs;
        basinkv_generate_wht_signs(D, cfg.wht_seed, signs);
        const int32_t G = Hq / Hk;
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
                const double r_rope = __half2float(*reinterpret_cast<const half*>(&radii_f16[bidx * 2 + 0]));
                const double r_nope = __half2float(*reinterpret_cast<const half*>(&radii_f16[bidx * 2 + 1]));
                double best = -std::numeric_limits<double>::infinity();
                for (int32_t g = 0; g < G; ++g) {
                    double dot = 0.0;
                    for (int32_t p = 0; p < D / 2; ++p) {
                        uint8_t byte = packed[bidx * (D / 2) + p];
                        int lo = static_cast<int>(byte & 0x0Fu) - 8;
                        int hi = static_cast<int>((byte >> 4) & 0x0Fu) - 8;
                        dot += q_rot[g][2 * p] * static_cast<double>(lo) + q_rot[g][2 * p + 1] * static_cast<double>(hi);
                    }
                    double val = dot * sc_scale + static_cast<double>(cfg.sphere_beta) * (qn_rope[g] * r_rope + qn_nope[g] * r_nope);
                    best = std::max(best, val);
                }
                max_err = std::max(max_err, std::fabs(static_cast<double>(gpu_scores[bidx]) - best));
            }
        }
        expect_true(max_err < 1e-2, "SphereIndex GPU score matches FP64 WHT-INT4 reference");

        cudaFree(d_scores);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 3: Radix Top-K + 1-hop successor co-fetch + LRS eviction + bijection ----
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

    // Prefill 640 tokens (40 blocks: sink [0..1], eligible [2..35], local [36..39])
    const int32_t seq_len = 640;
    std::vector<float> zeros(static_cast<size_t>(seq_len) * cfg.n_head_kv * cfg.head_dim, 0.25f);
    float *d_k = nullptr, *d_v = nullptr, *d_scores = nullptr;
    check_cuda(cudaMalloc(&d_k, zeros.size() * sizeof(float)), "t3 dk");
    check_cuda(cudaMalloc(&d_v, zeros.size() * sizeof(float)), "t3 dv");
    check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(cfg.n_head_kv) * cfg.max_blocks() * sizeof(float)), "t3 ds");
    check_cuda(cudaMemcpy(d_k, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d k");
    check_cuda(cudaMemcpy(d_v, zeros.data(), zeros.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d v");
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, seq_len);
    check_cuda(cudaDeviceSynchronize(), "t3 sync");
    verify_page_table_invariants(pool, 0, "t3_after_prefill");

    // Craft scores with NaN, -Inf, ties, and a single huge spike at block 10 (whose successor 11 has low raw score!)
    const int32_t M = cfg.max_blocks();
    std::vector<float> scores(static_cast<size_t>(cfg.n_head_kv) * M, 1.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[5] = std::numeric_limits<float>::quiet_NaN();
        row[6] = -std::numeric_limits<float>::infinity();
        row[10] = 100.0f;   // needle!
        row[11] = -5.0f;    // low raw score, MUST be boosted by 1-hop successor co-fetch to nextafter(100, -inf)!
        row[20] = 50.0f;    // tie pair
        row[21] = -2.0f;    // successor of 20
        row[25] = 50.0f;    // tied with 20
    }
    check_cuda(cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d sc");

    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/10, /*cap_override=*/4);
    check_cuda(cudaDeviceSynchronize(), "t3 select1");
    verify_page_table_invariants(pool, 0, "t3_after_select1");

    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 admitted to sparse");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "successor block 11 co-fetched to sparse");
        expect_true(c[5] == -1 && c[6] == -1, "NaN and -Inf blocks never admitted");
    }

    // Step 2: protect block 10 & 11, admit new blocks 15 & 16 -> verify 10 & 11 stay resident (LRS protected)
    std::fill(scores.begin(), scores.end(), 0.0f);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        float* row = scores.data() + static_cast<size_t>(h) * M;
        row[10] = 80.0f;
        row[15] = 90.0f;
    }
    check_cuda(cudaMemcpy(d_scores, scores.data(), scores.size() * sizeof(float), cudaMemcpyHostToDevice), "t3 h2d sc2");
    pool.run_select_from_scores(0, d_scores, 2, 36, /*step=*/20, /*cap_override=*/4);
    check_cuda(cudaDeviceSynchronize(), "t3 select2");
    verify_page_table_invariants(pool, 0, "t3_after_select2");

    pool.read_page_tables(0, g2c, c2g);
    for (int32_t h = 0; h < cfg.n_head_kv; ++h) {
        const int32_t* c = c2g.data() + static_cast<size_t>(h) * M;
        expect_true(c[10] >= cfg.sink_blocks && c[10] < cfg.local_slot_start(), "block 10 protected");
        expect_true(c[11] >= cfg.sink_blocks && c[11] < cfg.local_slot_start(), "block 11 protected");
        expect_true(c[15] >= cfg.sink_blocks && c[15] < cfg.local_slot_start(), "block 15 admitted");
        expect_true(c[16] >= cfg.sink_blocks && c[16] < cfg.local_slot_start(), "successor block 16 admitted");
    }

    cudaFree(d_scores);
    cudaFree(d_v);
    cudaFree(d_k);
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

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_score = nullptr, *d_out_dense = nullptr, *d_out_basin = nullptr;
    uint16_t *d_dense_k = nullptr, *d_dense_v = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t4 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t4 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t4 dq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * total_n * 4 * sizeof(float)), "t4 dscore");
    check_cuda(cudaMalloc(&d_out_dense, h_q.size() * sizeof(float)), "t4 od");
    check_cuda(cudaMalloc(&d_out_basin, h_q.size() * sizeof(float)), "t4 ob");
    check_cuda(cudaMalloc(&d_dense_k, h_k.size() * sizeof(uint16_t)), "t4 ddk");
    check_cuda(cudaMalloc(&d_dense_v, h_v.size() * sizeof(uint16_t)), "t4 ddv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t4 h2d q");

    // Dense FP16 path
    store_f16(d_k, d_dense_k, kv_stride, 0, total_n, nullptr);
    store_f16(d_v, d_dense_v, kv_stride, 0, total_n, nullptr);

    // BasinKV path: prefill 200 + eager single-token decode 56
    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    attend(d_q, d_dense_k, d_dense_v, total_n - 1, 1, d_score, 1, d_out_dense, D, Hq, Hk, scale, nullptr);
    attend(d_q, pool.hot_k(0), pool.hot_v(0), pool.effective_pos(total_n - 1), 1, d_score, 1, d_out_basin, D, Hq, Hk,
           scale, nullptr);
    check_cuda(cudaDeviceSynchronize(), "t4 sync");

    // Bit-for-bit hot slab & output comparison
    std::vector<uint16_t> dense_k(h_k.size()), basin_k(h_k.size()), dense_v(h_v.size()), basin_v(h_v.size());
    check_cuda(cudaMemcpy(dense_k.data(), d_dense_k, dense_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h dk");
    check_cuda(cudaMemcpy(basin_k.data(), pool.hot_k(0), basin_k.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h bk");
    check_cuda(cudaMemcpy(dense_v.data(), d_dense_v, dense_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h dv");
    check_cuda(cudaMemcpy(basin_v.data(), pool.hot_v(0), basin_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t4 d2h bv");
    expect_true(dense_k == basin_k, "short-context hot_k is 100% bit-identical to store_f16");
    expect_true(dense_v == basin_v, "short-context hot_v is 100% bit-identical to store_f16");

    std::vector<uint32_t> od(h_q.size()), ob(h_q.size());
    check_cuda(cudaMemcpy(od.data(), d_out_dense, od.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "t4 d2h od");
    check_cuda(cudaMemcpy(ob.data(), d_out_basin, ob.size() * sizeof(uint32_t), cudaMemcpyDeviceToHost), "t4 d2h ob");
    expect_true(od == ob, "short-context attend() output is 100% bit-identical to dense FP16");

    cudaFree(d_dense_v);
    cudaFree(d_dense_k);
    cudaFree(d_out_basin);
    cudaFree(d_out_dense);
    cudaFree(d_score);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 5: Long-context decode + UVA & non-UVA gather (INT8 & WHT-INT4) ----
void test_long_context_gather(BasinIndexMode idx_mode, BasinHostQuant hq_mode, bool disable_uva) {
    std::printf("Test 5: Long-context gather (idx=%s, host=%s, uva=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode), disable_uva ? "off" : "on");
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
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);
    if (disable_uva) expect_true(!pool.is_using_uva(), "disable_uva forces staged fallback");

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 512;   // 32 blocks (cold eligible = [2..27])
    const int32_t decode_n = 40;     // crosses 2+ block boundaries
    const int32_t total_n = prefill_n + decode_n;

    std::mt19937 rng(9900 + static_cast<int>(idx_mode) * 10 + static_cast<int>(hq_mode) * 3 + (disable_uva ? 1 : 0));
    std::normal_distribution<float> nd(0.0f, 0.7f);
    std::vector<float> h_k(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(total_n) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(Hq) * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    // Plant a strong needle in cold block 8 (tokens 128..143) with known distinct V values
    for (int32_t t = 0; t < cfg.block_size; ++t) {
        for (int32_t h = 0; h < Hk; ++h) {
            for (int32_t d = 0; d < D; ++d) {
                const size_t idx = (static_cast<size_t>(8 * cfg.block_size + t) * Hk + h) * D + d;
                h_k[idx] = 4.0f * h_q[static_cast<size_t>(h * (Hq / Hk)) * D + d];
                h_v[idx] = (d % 2 == 0) ? 1.25f : -0.75f;
            }
        }
    }

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t5 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t5 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t5 dq");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t5 h2d q");

    pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n);
    pool.submit_lookahead_f32(0, d_q);

    for (int32_t t = 0; t < decode_n; ++t) {
        const size_t off = static_cast<size_t>(prefill_n + t) * kv_stride;
        pool.append_decode_token_f32(0, d_k + off, d_v + off, prefill_n + t);
        pool.submit_lookahead_f32(0, d_q);
    }
    pool.wait_layer_ready(0);
    check_cuda(cudaDeviceSynchronize(), "t5 sync");
    verify_page_table_invariants(pool, 0, "t5_after_decode");

    // Verify block 8 & successor block 9 are resident in sparse slots AND gathered V matches planted values!
    std::vector<int32_t> g2c, c2g;
    pool.read_page_tables(0, g2c, c2g);
    std::vector<uint16_t> hot_v(static_cast<size_t>(cfg.resident_tokens()) * kv_stride);
    check_cuda(cudaMemcpy(hot_v.data(), pool.hot_v(0), hot_v.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t5 hv");

    const float v_max_tol  = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.55f : 0.03f;
    const float v_rmse_tol = (hq_mode == BasinHostQuant::kWhtInt4) ? 0.18f : 0.01f;
    for (int32_t h = 0; h < Hk; ++h) {
        const int32_t s8 = c2g[static_cast<size_t>(h) * cfg.max_blocks() + 8];
        const int32_t s9 = c2g[static_cast<size_t>(h) * cfg.max_blocks() + 9];
        expect_true(s8 >= cfg.sink_blocks && s8 < cfg.local_slot_start(), "cold needle block 8 gathered to GPU");
        expect_true(s9 >= cfg.sink_blocks && s9 < cfg.local_slot_start(), "needle successor block 9 co-fetched to GPU");
        if (s8 >= 0) {
            float max_v_err = 0.0f;
            double sq_err = 0.0, dot = 0.0, n_got = 0.0, n_ref = 0.0;
            const int64_t total_v = static_cast<int64_t>(cfg.block_size) * D;
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t off = (static_cast<size_t>(s8 * cfg.block_size + t) * Hk + h) * D + d;
                    float got = __half2float(*reinterpret_cast<const half*>(&hot_v[off]));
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

    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 6: CUDA Graph Capture & Multi-Step Replay Across Linear->Sparse & Block Boundaries ----
void test_cuda_graph_replay() {
    std::printf("Test 6: CUDA Graph capture & replay across resident + block boundaries...\n");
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

    BasinKvPool eager_pool, graph_pool;
    eager_pool.init(cfg);
    graph_pool.init(cfg);
    if (!graph_pool.is_using_uva()) {
        std::printf("  (UVA unavailable on this device; skipping graph capture check)\n");
        return;
    }

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t prefill_n = 240;   // starts BEFORE resident=256!
    const int32_t steps = 64;        // runs pos=240..303: crosses 256 (linear->sparse!) + 272 + 288!

    std::mt19937 rng(202604);
    std::normal_distribution<float> nd(0.0f, 0.8f);
    std::vector<float> h_k(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_v(static_cast<size_t>(prefill_n + steps) * kv_stride);
    std::vector<float> h_q(static_cast<size_t>(steps) * Hq * D);
    for (float& x : h_k) x = nd(rng);
    for (float& x : h_v) x = nd(rng);
    for (float& x : h_q) x = nd(rng);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t6 stream");

    float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_cur_k = nullptr, *d_cur_v = nullptr, *d_cur_q = nullptr;
    float *d_score = nullptr, *d_out_e = nullptr, *d_out_g = nullptr;
    long long* d_pos = nullptr;
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t6 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t6 dv");
    check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t6 dq");
    check_cuda(cudaMalloc(&d_cur_k, kv_stride * sizeof(float)), "t6 dck");
    check_cuda(cudaMalloc(&d_cur_v, kv_stride * sizeof(float)), "t6 dcv");
    check_cuda(cudaMalloc(&d_cur_q, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 dcq");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * cfg.max_seq_len * 4 * sizeof(float)), "t6 dscore");
    check_cuda(cudaMalloc(&d_out_e, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 oe");
    check_cuda(cudaMalloc(&d_out_g, static_cast<size_t>(Hq) * D * sizeof(float)), "t6 og");
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "t6 dpos");

    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d v");
    check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t6 h2d q");

    eager_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    graph_pool.append_prefill_chunk_f32(0, d_k, d_v, 0, prefill_n, st);
    check_cuda(cudaStreamSynchronize(st), "t6 prefill sync");

    // Capture ONE fixed graph for single-token BasinKV decode + attend + lookahead!
    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t6 begin capture");
    graph_pool.append_decode_token_graph_f32(0, d_cur_k, d_cur_v, d_pos, st);
    attend(d_cur_q, graph_pool.hot_k(0), graph_pool.hot_v(0), 0, 1, d_score, 1, d_out_g, D, Hq, Hk, scale, st,
           0, 0, false, graph_pool.d_eff_pos(0), cfg.resident_tokens());
    graph_pool.submit_lookahead_graph_f32(0, d_cur_q, st);
    graph_pool.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "t6 end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t6 instantiate");
    cudaGraphDestroy(graph);

    float max_diff = 0.0f;
    std::vector<float> oe(static_cast<size_t>(Hq) * D), og(static_cast<size_t>(Hq) * D);
    for (int32_t s = 0; s < steps; ++s) {
        const long long pos = prefill_n + s;
        const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
        const size_t q_off = static_cast<size_t>(s) * Hq * D;

        // Eager step
        eager_pool.append_decode_token_f32(0, d_k + kv_off, d_v + kv_off, static_cast<int32_t>(pos), st);
        attend(d_q + q_off, eager_pool.hot_k(0), eager_pool.hot_v(0), eager_pool.effective_pos(pos), 1,
               d_score, 1, d_out_e, D, Hq, Hk, scale, st);
        eager_pool.submit_lookahead_f32(0, d_q + q_off, st);

        // Graph replay step (same graph across all 64 steps, zero re-recording!)
        check_cuda(cudaMemcpyAsync(d_pos, &pos, sizeof(long long), cudaMemcpyHostToDevice, st), "t6 pos");
        check_cuda(cudaMemcpyAsync(d_cur_k, d_k + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 ck");
        check_cuda(cudaMemcpyAsync(d_cur_v, d_v + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 cv");
        check_cuda(cudaMemcpyAsync(d_cur_q, d_q + q_off, static_cast<size_t>(Hq) * D * sizeof(float), cudaMemcpyDeviceToDevice, st), "t6 cq");
        graph_pool.mark_device_state_dirty();
        check_cuda(cudaGraphLaunch(exec, st), "t6 launch");

        check_cuda(cudaMemcpyAsync(oe.data(), d_out_e, oe.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t6 d2h oe");
        check_cuda(cudaMemcpyAsync(og.data(), d_out_g, og.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t6 d2h og");
        check_cuda(cudaStreamSynchronize(st), "t6 step sync");
        for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
    }
    expect_true(max_diff < 1e-4f, "CUDA graph replay matches eager decode across linear->sparse & block boundaries");

    graph_pool.sync_host_state(st);
    expect_true(graph_pool.seq_len(0) == prefill_n + steps, "graph_pool seq_len synced accurately");
    verify_page_table_invariants(graph_pool, 0, "t6_graph_final");
    verify_page_table_invariants(eager_pool, 0, "t6_eager_final");

    std::vector<int32_t> eg2c, ec2g, gg2c, gc2g;
    eager_pool.read_page_tables(0, eg2c, ec2g, st);
    graph_pool.read_page_tables(0, gg2c, gc2g, st);
    expect_true(eg2c == gg2c && ec2g == gc2g, "graph replay page tables match eager page tables exactly");

    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_pos);
    cudaFree(d_out_g);
    cudaFree(d_out_e);
    cudaFree(d_score);
    cudaFree(d_cur_q);
    cudaFree(d_cur_v);
    cudaFree(d_cur_k);
    cudaFree(d_q);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 7: Materialize, Truncate, Reset, and Export/Import FP16 rows ----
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
    check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t7 dk");
    check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t7 dv");
    check_cuda(cudaMalloc(&d_mk, h_k.size() * sizeof(uint16_t)), "t7 dmk");
    check_cuda(cudaMalloc(&d_mv, h_v.size() * sizeof(uint16_t)), "t7 dmv");
    check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 h2d k");
    check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t7 h2d v");

    for (int32_t l = 0; l < cfg.n_layers; ++l) pool.append_prefill_chunk_f32(l, d_k, d_v, 0, total_n);
    pool.materialize_range_f16(0, 0, total_n, d_mk, d_mv);
    check_cuda(cudaDeviceSynchronize(), "t7 mat sync");

    std::vector<uint16_t> mk(h_k.size()), mv(h_v.size());
    check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mk");
    check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mv");
    float max_err = 0.0f;
    for (size_t i = 0; i < h_k.size(); ++i) {
        max_err = std::max(max_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mk[i])) - h_k[i]));
        max_err = std::max(max_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mv[i])) - h_v[i]));
    }
    expect_true(max_err < 0.03f, "materialize_range_f16 reconstructs flushed + open-tail rows accurately");

    // Truncate back across multiple flushed blocks to 305 (19 full + 1 open), then decode 25 more tokens
    pool.truncate_all(305);
    expect_true(pool.seq_len(0) == 305 && pool.seq_len(1) == 305, "truncate_all sets seq_len=305");
    verify_page_table_invariants(pool, 0, "t7_after_truncate");
    for (int32_t t = 305; t < 330; ++t) {
        for (int32_t l = 0; l < cfg.n_layers; ++l)
            pool.append_decode_token_f32(l, d_k + static_cast<size_t>(t) * kv_stride,
                                         d_v + static_cast<size_t>(t) * kv_stride, t);
    }
    verify_page_table_invariants(pool, 0, "t7_after_reappend");

    // Export 330 rows -> reset -> import 330 rows -> verify materialized parity!
    std::vector<uint16_t> exp_k(static_cast<size_t>(330) * kv_stride);
    std::vector<uint16_t> exp_v(static_cast<size_t>(330) * kv_stride);
    pool.export_rows_f16(0, 0, 330, exp_k.data(), exp_v.data());
    pool.reset_all();
    expect_true(pool.seq_len(0) == 0, "reset_all clears seq_len");
    pool.import_rows_f16(0, exp_k.data(), exp_v.data(), 0, 330);
    expect_true(pool.seq_len(0) == 330, "import_rows_f16 restores seq_len");
    verify_page_table_invariants(pool, 0, "t7_after_import");

    pool.materialize_range_f16(0, 0, 330, d_mk, d_mv);
    check_cuda(cudaDeviceSynchronize(), "t7 mat2 sync");
    check_cuda(cudaMemcpy(mk.data(), d_mk, static_cast<size_t>(330) * kv_stride * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t7 d2h mk2");
    float imp_err = 0.0f;
    for (size_t i = 0; i < static_cast<size_t>(330) * kv_stride; ++i) {
        imp_err = std::max(imp_err, std::fabs(__half2float(*reinterpret_cast<const half*>(&mk[i])) - h_k[i]));
    }
    expect_true(imp_err < 0.05f, "export -> reset -> import preserves K values accurately");

    cudaFree(d_mv);
    cudaFree(d_mk);
    cudaFree(d_v);
    cudaFree(d_k);
}

// ---- Test 8: Regression test for #444 (cap_override = 64 > cfg.transfer_cap = 8) ----
// Qwen4 / Qwen3.5 prime sparse blocks after long-context prefill chunks via submit_lookahead_f32(..., 64)
// while BasinKvConfig::transfer_cap defaults to 8. Verify zero OOB writes, valid page tables, and exact gather
// for BOTH UVA and non-UVA paths.
void test_cap_override_exceeds_transfer_cap() {
    std::printf("Test 8: Regression #444 cap_override=64 with transfer_cap=8 (UVA & non-UVA)...\n");
    for (bool disable_uva : {false, true}) {
        BasinKvConfig cfg;
        cfg.n_layers = 2;
        cfg.n_head_q = 16;
        cfg.n_head_kv = 2;
        cfg.head_dim = 256;
        cfg.rope_dim = 64;
        cfg.block_size = 16;
        cfg.sink_blocks = 4;
        cfg.sparse_blocks = 112;
        cfg.local_blocks = 12;   // W = 128 (2048 hot tokens, exact Qwen4 defaults)
        cfg.max_seq_len = 8192;  // 512 blocks
        cfg.transfer_cap = 8;    // default cap, strictly smaller than cap_override = 64
        cfg.successor_cofetch = false;
        cfg.index_mode = BasinIndexMode::kQuestInt8;
        cfg.host_quant = BasinHostQuant::kInt8;
        cfg.disable_uva = disable_uva;

        BasinKvPool pool;
        pool.init(cfg);

        const int32_t Hk = cfg.n_head_kv, Hq = cfg.n_head_q, D = cfg.head_dim;
        const int32_t kv_stride = Hk * D;
        const int32_t seq_len = 4096;   // 256 blocks > 128 resident blocks -> > 120 eligible misses!

        std::mt19937 rng(44400 + (disable_uva ? 1 : 0));
        std::normal_distribution<float> nd(0.0f, 0.5f);
        std::vector<float> h_k(static_cast<size_t>(seq_len) * kv_stride);
        std::vector<float> h_v(static_cast<size_t>(seq_len) * kv_stride);
        std::vector<float> h_q(static_cast<size_t>(Hq) * D, 0.0f);
        for (size_t i = 0; i < h_k.size(); ++i) {
            h_k[i] = nd(rng);
            h_v[i] = nd(rng);
        }
        // Plant strong positive signal in 64 cold blocks [10..73] (all evicted after linear backfill)
        // so topk_evict_rebind_kernel admits a full 64 misses per KV head!
        for (int32_t h = 0; h < Hq; ++h) h_q[static_cast<size_t>(h) * D + 0] = 8.0f;
        for (int32_t b = 10; b < 74; ++b) {
            for (int32_t t = 0; t < cfg.block_size; ++t) {
                for (int32_t h = 0; h < Hk; ++h) {
                    const size_t idx = (static_cast<size_t>(b * cfg.block_size + t) * Hk + h) * D;
                    h_k[idx + 0] = 6.0f + 0.01f * static_cast<float>(b);
                    h_v[idx + 0] = static_cast<float>(b);
                }
            }
        }

        float *d_k = nullptr, *d_v = nullptr, *d_q = nullptr, *d_scores = nullptr;
        check_cuda(cudaMalloc(&d_k, h_k.size() * sizeof(float)), "t8 dk");
        check_cuda(cudaMalloc(&d_v, h_v.size() * sizeof(float)), "t8 dv");
        check_cuda(cudaMalloc(&d_q, h_q.size() * sizeof(float)), "t8 dq");
        check_cuda(cudaMalloc(&d_scores, static_cast<size_t>(Hk) * cfg.max_blocks() * sizeof(float)), "t8 ds");
        check_cuda(cudaMemcpy(d_k, h_k.data(), h_k.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d k");
        check_cuda(cudaMemcpy(d_v, h_v.data(), h_v.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d v");
        check_cuda(cudaMemcpy(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice), "t8 h2d q");

        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            pool.append_prefill_chunk_f32(l, d_k, d_v, 0, seq_len);
            pool.submit_lookahead_f32(l, d_q, nullptr, 64);
            pool.wait_layer_ready(l, nullptr);
        }
        check_cuda(cudaDeviceSynchronize(), "t8 lookahead sync");

        for (int32_t l = 0; l < cfg.n_layers; ++l) {
            verify_page_table_invariants(pool, l, disable_uva ? "t8_non_uva_prime64" : "t8_uva_prime64");
            const uint64_t admitted = pool.read_admitted_count(l);
            expect_true(admitted == static_cast<uint64_t>(Hk * 64),
                        "cap_override=64 admits full 64 blocks per KV head without corruption");

            // Verify gathered V values in hot slab match planted block IDs!
            std::vector<int32_t> g2c, c2g;
            pool.read_page_tables(l, g2c, c2g);
            const size_t hot_elems = static_cast<size_t>(cfg.resident_tokens()) * kv_stride;
            std::vector<uint16_t> h_hot_v(hot_elems);
            check_cuda(cudaMemcpy(h_hot_v.data(), pool.hot_v(l), hot_elems * sizeof(uint16_t), cudaMemcpyDeviceToHost),
                       "t8 d2h hot_v");
            int bad_vals = 0;
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t b = 10; b < 74; ++b) {
                    const int32_t slot = c2g[static_cast<size_t>(h) * cfg.max_blocks() + b];
                    if (slot < cfg.sink_blocks || slot >= cfg.local_slot_start()) {
                        ++bad_vals;
                        continue;
                    }
                    const size_t hot_idx = (static_cast<size_t>(slot * cfg.block_size) * Hk + h) * D;
                    const float got = __half2float(*reinterpret_cast<const half*>(&h_hot_v[hot_idx]));
                    if (std::fabs(got - static_cast<float>(b)) > 1.0f) ++bad_vals;
                }
            }
            expect_true(bad_vals == 0, "all 64 primed cold blocks gathered exact V data into hot slab");
        }

        // Also exercise run_select_from_scores(..., cap_override = 64) directly
        pool.score_layer_f32(0, d_q, d_scores);
        pool.run_select_from_scores(0, d_scores, cfg.sink_blocks, seq_len / cfg.block_size - cfg.local_blocks, 99, 64);
        check_cuda(cudaDeviceSynchronize(), "t8 select sync");
        verify_page_table_invariants(pool, 0, disable_uva ? "t8_non_uva_select64" : "t8_uva_select64");

        cudaFree(d_scores);
        cudaFree(d_q);
        cudaFree(d_v);
        cudaFree(d_k);
    }
}

// ---- Test 10: Multi-sequence isolation, interleaved prefill/decode/lookahead, reset_seq & truncate_seq ----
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
    cfg.local_blocks = 4;   // W = 16, resident = 256
    cfg.max_seq_len = 4096;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;
    cfg.disable_uva = disable_uva;

    BasinKvPool pool;
    pool.init(cfg);

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t G = Hq / Hk;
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

            check_cuda(cudaMalloc(&d_k[s][l], h_k[s][l].size() * sizeof(float)), "t10 dk");
            check_cuda(cudaMalloc(&d_v[s][l], h_v[s][l].size() * sizeof(float)), "t10 dv");
            check_cuda(cudaMalloc(&d_q[s][l], h_q[s][l].size() * sizeof(float)), "t10 dq");
            check_cuda(cudaMemcpy(d_k[s][l], h_k[s][l].data(), h_k[s][l].size() * sizeof(float), cudaMemcpyHostToDevice), "t10 h2d k");
            check_cuda(cudaMemcpy(d_v[s][l], h_v[s][l].data(), h_v[s][l].size() * sizeof(float), cudaMemcpyHostToDevice), "t10 h2d v");
            check_cuda(cudaMemcpy(d_q[s][l], h_q[s][l].data(), h_q[s][l].size() * sizeof(float), cudaMemcpyHostToDevice), "t10 h2d q");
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
    pool.join_all_pending(nullptr);
    pool.sync_background();
    check_cuda(cudaDeviceSynchronize(), "t10 decode sync");

    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_cuda(cudaMalloc(&d_mk, static_cast<size_t>(4096) * kv_stride * sizeof(uint16_t)), "t10 dmk");
    check_cuda(cudaMalloc(&d_mv, static_cast<size_t>(4096) * kv_stride * sizeof(uint16_t)), "t10 dmv");

    const bool is_int4 = (hq_mode == BasinHostQuant::kWhtInt4);
    const float abs_tol = is_int4 ? 0.10f : 0.008f;
    const float rel_tol = is_int4 ? 1.00f : 0.006f;
    const float rel_l2_tol = is_int4 ? 0.25f : 0.02f;

    for (int32_t s = 0; s < 4; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            expect_true(pool.seq_len_seq(s, l) == total_n[s], "t10 seq_len matches");
            verify_page_table_invariants_seq(pool, s, l, "t10_post_decode");

            pool.materialize_range_seq_f16(s, l, 0, total_n[s], d_mk, d_mv);
            check_cuda(cudaDeviceSynchronize(), "t10 mat sync");
            std::vector<uint16_t> mk(static_cast<size_t>(total_n[s]) * kv_stride);
            std::vector<uint16_t> mv(static_cast<size_t>(total_n[s]) * kv_stride);
            check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t10 d2h mk");
            check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t10 d2h mv");

            bool mat_ok = true;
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
                check_cuda(cudaMemcpy(hv.data(), pool.hot_v_seq(s, l), hv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t10 hv");
                const float v_tag = 0.75f + 0.25f * static_cast<float>(s) + 0.125f * static_cast<float>(l);
                const float v_max_tol  = v_tag * (is_int4 ? 0.48f : 0.03f);
                const float v_rmse_tol = v_tag * (is_int4 ? 0.16f : 0.01f);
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
            pool.wait_layer_ready_seq(s, l);
            sn.len[l] = pool.seq_len_seq(s, l);
            sn.hot_k[l].resize(hot_n);
            sn.hot_v[l].resize(hot_n);
            check_cuda(cudaMemcpy(sn.hot_k[l].data(), pool.hot_k_seq(s, l), hot_n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t10 snap hk");
            check_cuda(cudaMemcpy(sn.hot_v[l].data(), pool.hot_v_seq(s, l), hot_n * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t10 snap hv");
            pool.read_page_tables_seq(s, l, sn.g2c[l], sn.c2g[l]);
            if (sn.len[l] > 0) {
                sn.mat_k[l].resize(static_cast<size_t>(sn.len[l]) * kv_stride);
                sn.mat_v[l].resize(static_cast<size_t>(sn.len[l]) * kv_stride);
                pool.materialize_range_seq_f16(s, l, 0, sn.len[l], d_mk, d_mv);
                check_cuda(cudaDeviceSynchronize(), "t10 snap mat");
                check_cuda(cudaMemcpy(sn.mat_k[l].data(), d_mk, sn.mat_k[l].size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t10 snap mk");
                check_cuda(cudaMemcpy(sn.mat_v[l].data(), d_mv, sn.mat_v[l].size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t10 snap mv");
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

    pool.truncate_seq(1, 200);
    expect_true(pool.seq_len_seq(1, 0) == 200 && pool.seq_len_seq(1, 1) == 200, "t10 truncate_seq(1, 200)");
    verify_page_table_invariants_seq(pool, 1, 0, "t10_trunc1_200");
    pool.truncate_seq(1, 100);
    expect_true(pool.seq_len_seq(1, 0) == 100 && pool.seq_len_seq(1, 1) == 100, "t10 truncate_seq(1, 100)");
    pool.reset_seq(1);
    expect_true(pool.seq_len_seq(1, 0) == 0 && pool.seq_len_seq(1, 1) == 0, "t10 reset_seq(1) clears seq 1");
    check_cuda(cudaDeviceSynchronize(), "t10 mut sync");

    check_snap_equal(0, snap0, "t10 seq 0 bit-identical after truncate_seq/reset_seq on seq 1");
    check_snap_equal(2, snap2, "t10 seq 2 bit-identical after truncate_seq/reset_seq on seq 1");
    check_snap_equal(3, snap3, "t10 seq 3 bit-identical after truncate_seq/reset_seq on seq 1");

    pool.truncate_seq(3, 4050);
    check_cuda(cudaDeviceSynchronize(), "t10 trunc3 sync");
    expect_true(pool.seq_len_seq(3, 0) == 4050 && pool.seq_len_seq(3, 1) == 4050, "t10 truncate_seq(3, 4050)");
    verify_page_table_invariants_seq(pool, 3, 0, "t10_trunc3_4050_l0");
    verify_page_table_invariants_seq(pool, 3, 1, "t10_trunc3_4050_l1");
    check_snap_equal(0, snap0, "t10 seq 0 bit-identical after truncate_seq on seq 3");
    check_snap_equal(2, snap2, "t10 seq 2 bit-identical after truncate_seq on seq 3");

    cudaFree(d_mv);
    cudaFree(d_mk);
    for (int32_t s = 0; s < 4; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            cudaFree(d_q[s][l]);
            cudaFree(d_v[s][l]);
            cudaFree(d_k[s][l]);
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
        for (int32_t t = 0; t < cfg.block_size; ++t) {
            for (int32_t h = 0; h < Hk; ++h) {
                for (int32_t d = 0; d < D; ++d) {
                    const size_t idx = (static_cast<size_t>(8 * cfg.block_size + t) * Hk + h) * D + d;
                    h_k[l][idx] = 4.5f * h_q[l][static_cast<size_t>(h * G) * D + d];
                    h_v[l][idx] = (d % 2 == 0) ? 1.5f : -1.0f;
                }
            }
        }
        check_cuda(cudaMalloc(&d_k[l], h_k[l].size() * sizeof(float)), "t11 dk");
        check_cuda(cudaMalloc(&d_v[l], h_v[l].size() * sizeof(float)), "t11 dv");
        check_cuda(cudaMalloc(&d_q[l], h_q[l].size() * sizeof(float)), "t11 dq");
        check_cuda(cudaMemcpy(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t11 h2d k");
        check_cuda(cudaMemcpy(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t11 h2d v");
        check_cuda(cudaMemcpy(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t11 h2d q");
    }

    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_cuda(cudaMalloc(&d_mk, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t11 dmk");
    check_cuda(cudaMalloc(&d_mv, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t11 dmv");

    auto read_seq_state = [&](int32_t s, int32_t l, int32_t active_hot_rows,
                              std::vector<uint16_t>& hk, std::vector<uint16_t>& hv,
                              std::vector<uint16_t>& mk, std::vector<uint16_t>& mv,
                              std::vector<int32_t>& g2c, std::vector<int32_t>& c2g) {
        pool.wait_layer_ready_seq(s, l);
        hk.resize(static_cast<size_t>(active_hot_rows) * kv_stride);
        hv.resize(static_cast<size_t>(active_hot_rows) * kv_stride);
        check_cuda(cudaMemcpy(hk.data(), pool.hot_k_seq(s, l), hk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t11 hk");
        check_cuda(cudaMemcpy(hv.data(), pool.hot_v_seq(s, l), hv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t11 hv");
        pool.read_page_tables_seq(s, l, g2c, c2g);
        const int32_t sl = pool.seq_len_seq(s, l);
        mk.resize(static_cast<size_t>(sl) * kv_stride);
        mv.resize(static_cast<size_t>(sl) * kv_stride);
        if (sl > 0) {
            pool.materialize_range_seq_f16(s, l, 0, sl, d_mk, d_mv);
            check_cuda(cudaDeviceSynchronize(), "t11 mat");
            check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t11 mk");
            check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t11 mv");
        }
    };

    // 11a: Copy empty seq 0 into populated seq 1 -> seq 1 cleanly reset
    for (int32_t l = 0; l < 2; ++l) pool.append_prefill_chunk_seq_f32(1, l, d_k[l], d_v[l], 0, 320);
    pool.copy_seq(0, 1);
    check_cuda(cudaDeviceSynchronize(), "t11a sync");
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
    pool.copy_seq(0, 0);
    pool.copy_seq(0, 1);
    check_cuda(cudaDeviceSynchronize(), "t11b sync");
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
        pool.reset_layer_seq(0, l);
        read_seq_state(1, l, hot_rows, hk1, hv1, mk1, mv1, g1, c1);
        expect_true(hk0 == hk1 && hv0 == hv1 && mk0 == mk1 && mv0 == mv1 && g0 == g1 && c0 == c1,
                    "t11b dst remains intact after resetting src");
    }

    // 11c: Copy long seq 2 (len=500 + 20 decode steps -> 520, with sparse admissions)
    for (int32_t l = 0; l < 2; ++l) {
        pool.append_prefill_chunk_seq_f32(2, l, d_k[l], d_v[l], 0, 500);
        for (int32_t t = 500; t < 520; ++t) {
            const size_t off = static_cast<size_t>(t) * kv_stride;
            pool.append_decode_token_seq_f32(2, l, d_k[l] + off, d_v[l] + off, t);
            pool.submit_lookahead_seq_f32(2, l, d_q[l]);
        }
    }
    pool.copy_seq(2, 3);
    pool.join_all_pending(nullptr);
    pool.sync_background();
    check_cuda(cudaDeviceSynchronize(), "t11c sync");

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

    for (int32_t l = 0; l < 2; ++l) {
        for (int32_t t = 520; t < 540; ++t) {
            const size_t off = static_cast<size_t>(t) * kv_stride;
            pool.append_decode_token_seq_f32(2, l, d_k[l] + off, d_v[l] + off, t);
            pool.submit_lookahead_seq_f32(2, l, d_q[l]);
        }
    }
    pool.reset_seq(2);
    pool.join_all_pending(nullptr);
    pool.sync_background();
    check_cuda(cudaDeviceSynchronize(), "t11c mutate src sync");
    for (int32_t l = 0; l < 2; ++l) {
        std::vector<uint16_t> d_hk, d_hv, d_mk_h, d_mv_h;
        std::vector<int32_t> d_g, d_c;
        read_seq_state(3, l, cfg.resident_tokens(), d_hk, d_hv, d_mk_h, d_mv_h, d_g, d_c);
        expect_true(d_hk == ref_hk[l] && d_hv == ref_hv[l] && d_mk_h == ref_mk[l] && d_mv_h == ref_mv[l] &&
                        d_g == ref_g[l] && d_c == ref_c[l],
                    "t11c dst stays 100% intact after mutating & resetting src");
    }

    // 11d: Copy sequence sitting on exact lazy-flush block boundary after single-token decode (len=320)
    pool.reset_all();
    for (int32_t l = 0; l < 2; ++l) {
        pool.append_prefill_chunk_seq_f32(0, l, d_k[l], d_v[l], 0, 315);
        for (int32_t t = 315; t < 320; ++t) {
            const size_t off = static_cast<size_t>(t) * kv_stride;
            pool.append_decode_token_seq_f32(0, l, d_k[l] + off, d_v[l] + off, t);
        }
    }
    pool.copy_seq(0, 1);
    const bool is_int4 = (hq_mode == BasinHostQuant::kWhtInt4);
    const float abs_tol = is_int4 ? 0.10f : 0.008f;
    const float rel_tol = is_int4 ? 1.00f : 0.006f;
    const float rel_l2_tol = is_int4 ? 0.25f : 0.02f;
    for (int32_t l = 0; l < 2; ++l) {
        const size_t off = static_cast<size_t>(320) * kv_stride;
        pool.append_decode_token_seq_f32(1, l, d_k[l] + off, d_v[l] + off, 320);
        pool.materialize_range_seq_f16(1, l, 0, 321, d_mk, d_mv);
        check_cuda(cudaDeviceSynchronize(), "t11d mat sync");
        std::vector<uint16_t> mk(static_cast<size_t>(321) * kv_stride);
        std::vector<uint16_t> mv(static_cast<size_t>(321) * kv_stride);
        check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t11d d2h k");
        check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t11d d2h v");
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

    cudaFree(d_mv);
    cudaFree(d_mk);
    for (int32_t l = 0; l < 2; ++l) {
        cudaFree(d_q[l]);
        cudaFree(d_v[l]);
        cudaFree(d_k[l]);
    }
}

// ---- Test 12: Multi-sequence CUDA Graph capture & multi-step replay across heterogeneous positions ----
void test_multi_seq_cuda_graph_replay(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 12: Multi-seq CUDA Graph capture & replay across short/boundary/sparse seqs (idx=%s, host=%s)...\n",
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
    cfg.local_blocks = 4;   // W = 16, resident = 256
    cfg.max_seq_len = 1024;
    cfg.transfer_cap = 4;
    cfg.index_mode = idx_mode;
    cfg.host_quant = hq_mode;

    BasinKvPool eager_pool, graph_pool;
    eager_pool.init(cfg);
    graph_pool.init(cfg);
    if (!graph_pool.is_using_uva()) {
        std::printf("  (UVA unavailable on this device; skipping multi-seq graph capture check)\n");
        return;
    }

    const int32_t Hq = cfg.n_head_q, Hk = cfg.n_head_kv, D = cfg.head_dim;
    const int32_t kv_stride = Hk * D;
    const int32_t q_stride  = Hq * D;
    const int32_t prefill_n[3] = {100, 240, 380};
    const int32_t steps = 48;

    std::mt19937 rng(12121 + static_cast<int>(idx_mode) * 23 + static_cast<int>(hq_mode) * 11);
    std::normal_distribution<float> nd(0.0f, 0.8f);

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t12 stream");

    std::vector<float> h_k[3][2], h_v[3][2], h_q[3][2];
    float *d_k[3][2]{}, *d_v[3][2]{}, *d_q[3][2]{};
    float *d_cur_k[3][2]{}, *d_cur_v[3][2]{}, *d_cur_q[3][2]{};
    float *d_out_e[3][2]{}, *d_out_g[3][2]{};
    float *d_score = nullptr;
    long long* d_pos[3]{};
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * cfg.max_seq_len * 4 * sizeof(float)), "t12 dscore");

    for (int32_t s = 0; s < 3; ++s) {
        check_cuda(cudaMalloc(&d_pos[s], sizeof(long long)), "t12 dpos");
        for (int32_t l = 0; l < 2; ++l) {
            const int32_t tot = prefill_n[s] + steps;
            h_k[s][l].resize(static_cast<size_t>(tot) * kv_stride);
            h_v[s][l].resize(static_cast<size_t>(tot) * kv_stride);
            h_q[s][l].resize(static_cast<size_t>(steps) * q_stride);
            for (float& x : h_k[s][l]) x = nd(rng);
            for (float& x : h_v[s][l]) x = nd(rng);
            for (float& x : h_q[s][l]) x = nd(rng);

            check_cuda(cudaMalloc(&d_k[s][l], h_k[s][l].size() * sizeof(float)), "t12 dk");
            check_cuda(cudaMalloc(&d_v[s][l], h_v[s][l].size() * sizeof(float)), "t12 dv");
            check_cuda(cudaMalloc(&d_q[s][l], h_q[s][l].size() * sizeof(float)), "t12 dq");
            check_cuda(cudaMalloc(&d_cur_k[s][l], kv_stride * sizeof(float)), "t12 dck");
            check_cuda(cudaMalloc(&d_cur_v[s][l], kv_stride * sizeof(float)), "t12 dcv");
            check_cuda(cudaMalloc(&d_cur_q[s][l], q_stride * sizeof(float)), "t12 dcq");
            check_cuda(cudaMalloc(&d_out_e[s][l], q_stride * sizeof(float)), "t12 oe");
            check_cuda(cudaMalloc(&d_out_g[s][l], q_stride * sizeof(float)), "t12 og");

            check_cuda(cudaMemcpy(d_k[s][l], h_k[s][l].data(), h_k[s][l].size() * sizeof(float), cudaMemcpyHostToDevice), "t12 h2d k");
            check_cuda(cudaMemcpy(d_v[s][l], h_v[s][l].data(), h_v[s][l].size() * sizeof(float), cudaMemcpyHostToDevice), "t12 h2d v");
            check_cuda(cudaMemcpy(d_q[s][l], h_q[s][l].data(), h_q[s][l].size() * sizeof(float), cudaMemcpyHostToDevice), "t12 h2d q");

            eager_pool.append_prefill_chunk_seq_f32(s, l, d_k[s][l], d_v[s][l], 0, prefill_n[s], st);
            graph_pool.append_prefill_chunk_seq_f32(s, l, d_k[s][l], d_v[s][l], 0, prefill_n[s], st);
        }
    }
    check_cuda(cudaStreamSynchronize(st), "t12 prefill sync");

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t12 begin capture");
    for (int32_t l = 0; l < 2; ++l) {
        for (int32_t s = 0; s < 3; ++s) {
            graph_pool.append_decode_token_graph_seq_f32(s, l, d_cur_k[s][l], d_cur_v[s][l], d_pos[s], st);
            attend(d_cur_q[s][l], graph_pool.hot_k_seq(s, l), graph_pool.hot_v_seq(s, l), 0, 1, d_score, 1,
                   d_out_g[s][l], D, Hq, Hk, scale, st, 0, 0, false,
                   graph_pool.d_eff_pos_seq(s, l), cfg.resident_tokens());
            graph_pool.submit_lookahead_graph_seq_f32(s, l, d_cur_q[s][l], st);
        }
    }
    graph_pool.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "t12 end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t12 instantiate");
    cudaGraphDestroy(graph);

    float max_diff = 0.0f;
    bool eff_pos_ok = true;
    long long h_pos[3]{};
    std::vector<float> oe(static_cast<size_t>(q_stride)), og(static_cast<size_t>(q_stride));
    for (int32_t step = 0; step < steps; ++step) {
        for (int32_t s = 0; s < 3; ++s) {
            h_pos[s] = prefill_n[s] + step;
            check_cuda(cudaMemcpyAsync(d_pos[s], &h_pos[s], sizeof(long long), cudaMemcpyHostToDevice, st), "t12 h2d pos");
            const size_t kv_off = static_cast<size_t>(h_pos[s]) * kv_stride;
            const size_t q_off  = static_cast<size_t>(step) * q_stride;
            for (int32_t l = 0; l < 2; ++l) {
                check_cuda(cudaMemcpyAsync(d_cur_k[s][l], d_k[s][l] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t12 ck");
                check_cuda(cudaMemcpyAsync(d_cur_v[s][l], d_v[s][l] + kv_off, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t12 cv");
                check_cuda(cudaMemcpyAsync(d_cur_q[s][l], d_q[s][l] + q_off,  q_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t12 cq");
            }
        }
        for (int32_t l = 0; l < 2; ++l) {
            for (int32_t s = 0; s < 3; ++s) {
                const long long pos = prefill_n[s] + step;
                const size_t kv_off = static_cast<size_t>(pos) * kv_stride;
                const size_t q_off  = static_cast<size_t>(step) * q_stride;
                eager_pool.append_decode_token_seq_f32(s, l, d_k[s][l] + kv_off, d_v[s][l] + kv_off,
                                                       static_cast<int32_t>(pos), st);
                attend(d_q[s][l] + q_off, eager_pool.hot_k_seq(s, l), eager_pool.hot_v_seq(s, l),
                       eager_pool.effective_pos(pos), 1, d_score, 1, d_out_e[s][l], D, Hq, Hk, scale, st);
                eager_pool.submit_lookahead_seq_f32(s, l, d_q[s][l] + q_off, st);
            }
        }
        graph_pool.join_all_pending(st);
        for (int32_t s = 0; s < 3; ++s) graph_pool.mark_seq_dirty(s);
        check_cuda(cudaGraphLaunch(exec, st), "t12 launch");
        check_cuda(cudaStreamSynchronize(st), "t12 step sync");

        for (int32_t s = 0; s < 3; ++s) {
            const long long pos = prefill_n[s] + step;
            for (int32_t l = 0; l < 2; ++l) {
                long long got_eff = -1;
                check_cuda(cudaMemcpy(&got_eff, graph_pool.d_eff_pos_seq(s, l), sizeof(long long), cudaMemcpyDeviceToHost), "t12 eff");
                if (got_eff != eager_pool.effective_pos(pos)) eff_pos_ok = false;
                check_cuda(cudaMemcpy(oe.data(), d_out_e[s][l], oe.size() * sizeof(float), cudaMemcpyDeviceToHost), "t12 oe");
                check_cuda(cudaMemcpy(og.data(), d_out_g[s][l], og.size() * sizeof(float), cudaMemcpyDeviceToHost), "t12 og");
                for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
            }
        }
    }
    expect_true(eff_pos_ok, "t12 d_eff_pos_seq exact for all 3 seqs x 2 layers across 48 replay steps");
    expect_true(max_diff < 1e-4f, "t12 multi-seq CUDA graph replay matches eager attention (< 1e-4)");

    graph_pool.sync_host_state(st);
    eager_pool.join_all_pending(st);
    eager_pool.sync_background();
    uint16_t *d_mk_e = nullptr, *d_mv_e = nullptr, *d_mk_g = nullptr, *d_mv_g = nullptr;
    check_cuda(cudaMalloc(&d_mk_e, static_cast<size_t>(512) * kv_stride * sizeof(uint16_t)), "t12 mke");
    check_cuda(cudaMalloc(&d_mv_e, static_cast<size_t>(512) * kv_stride * sizeof(uint16_t)), "t12 mve");
    check_cuda(cudaMalloc(&d_mk_g, static_cast<size_t>(512) * kv_stride * sizeof(uint16_t)), "t12 mkg");
    check_cuda(cudaMalloc(&d_mv_g, static_cast<size_t>(512) * kv_stride * sizeof(uint16_t)), "t12 mvg");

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
            check_cuda(cudaStreamSynchronize(st), "t12 mat sync");
            std::vector<uint16_t> mke(static_cast<size_t>(exp_len) * kv_stride);
            std::vector<uint16_t> mve(static_cast<size_t>(exp_len) * kv_stride);
            std::vector<uint16_t> mkg(static_cast<size_t>(exp_len) * kv_stride);
            std::vector<uint16_t> mvg(static_cast<size_t>(exp_len) * kv_stride);
            check_cuda(cudaMemcpy(mke.data(), d_mk_e, mke.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t12 d2h mke");
            check_cuda(cudaMemcpy(mve.data(), d_mv_e, mve.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t12 d2h mve");
            check_cuda(cudaMemcpy(mkg.data(), d_mk_g, mkg.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t12 d2h mkg");
            check_cuda(cudaMemcpy(mvg.data(), d_mv_g, mvg.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t12 d2h mvg");
            expect_true(mke == mkg && mve == mvg, "t12 multi-seq graph materialized K/V bit-identical to eager");
        }
    }

    cudaFree(d_mv_g);
    cudaFree(d_mk_g);
    cudaFree(d_mv_e);
    cudaFree(d_mk_e);
    cudaFree(d_score);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    for (int32_t s = 0; s < 3; ++s) {
        cudaFree(d_pos[s]);
        for (int32_t l = 0; l < 2; ++l) {
            cudaFree(d_out_g[s][l]);
            cudaFree(d_out_e[s][l]);
            cudaFree(d_cur_q[s][l]);
            cudaFree(d_cur_v[s][l]);
            cudaFree(d_cur_k[s][l]);
            cudaFree(d_q[s][l]);
            cudaFree(d_v[s][l]);
            cudaFree(d_k[s][l]);
        }
    }
}

// ---- Test 13: pad_zeros_seq draft-block gap recovery, idempotence, lazy boundary & validation ----
void test_pad_zeros_draft_gap_recovery(BasinIndexMode idx_mode, BasinHostQuant hq_mode) {
    std::printf("Test 13: pad_zeros_seq draft-block gap recovery (idx=%s, host=%s)...\n",
                basinkv_index_mode_name(idx_mode), basinkv_host_quant_name(hq_mode));
    BasinKvConfig cfg;
    cfg.n_seqs = 2;
    cfg.n_layers = 2;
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

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t13 stream");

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
        check_cuda(cudaMalloc(&d_k[l], h_k[l].size() * sizeof(float)), "t13 dk");
        check_cuda(cudaMalloc(&d_v[l], h_v[l].size() * sizeof(float)), "t13 dv");
        check_cuda(cudaMemcpy(d_k[l], h_k[l].data(), h_k[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t13 h2d k");
        check_cuda(cudaMemcpy(d_v[l], h_v[l].data(), h_v[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t13 h2d v");
    }

    uint16_t *d_mk = nullptr, *d_mv = nullptr;
    check_cuda(cudaMalloc(&d_mk, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t13 dmk");
    check_cuda(cudaMalloc(&d_mv, static_cast<size_t>(total_n) * kv_stride * sizeof(uint16_t)), "t13 dmv");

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
    check_cuda(cudaStreamSynchronize(st), "t13 setup sync");

    expect_true(pool.seq_len_seq(0, 0) == target && pool.seq_len_seq(0, 1) == P,
                "t13 trunk=312 and draft=192 before pad_zeros_seq");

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

    pool.pad_zeros_seq(0, 1, target, st);
    expect_true(pool.seq_len_seq(0, 1) == target, "t13 pad_zeros_seq advances draft seq_len to 312");
    pool.pad_zeros_seq(0, 1, target, st);
    pool.pad_zeros_seq(0, 1, 200, st);
    expect_true(pool.seq_len_seq(0, 1) == target, "t13 pad_zeros_seq is idempotent and never truncates");
    verify_page_table_invariants_seq(pool, 0, 1, "t13_after_pad");

    std::vector<uint16_t> exp_k(static_cast<size_t>(target) * kv_stride);
    std::vector<uint16_t> exp_v(static_cast<size_t>(target) * kv_stride);
    pool.export_rows_seq_f16(0, 1, 0, target, exp_k.data(), exp_v.data(), st);
    expect_true(check_rows_match(exp_k, exp_v, 0, P, 1), "t13 exported [0, 192) matches original K/V");
    expect_true(check_rows_exact_zero(exp_k, exp_v, P, target), "t13 exported [192, 312) is exact zero");

    pool.append_prefill_chunk_seq_f32(0, 1, d_k[1] + static_cast<size_t>(target) * kv_stride,
                                      d_v[1] + static_cast<size_t>(target) * kv_stride, target, 40, st);
    pool.append_decode_token_seq_f32(0, 1, d_k[1] + static_cast<size_t>(352) * kv_stride,
                                     d_v[1] + static_cast<size_t>(352) * kv_stride, 352, st);
    expect_true(pool.seq_len_seq(0, 1) == 353, "t13 draft seq_len reaches 353 after pad + prefill + decode");
    verify_page_table_invariants_seq(pool, 0, 1, "t13_after_append");

    pool.materialize_range_seq_f16(0, 1, 0, 353, d_mk, d_mv, st);
    check_cuda(cudaStreamSynchronize(st), "t13 mat sync");
    std::vector<uint16_t> mk(static_cast<size_t>(353) * kv_stride);
    std::vector<uint16_t> mv(static_cast<size_t>(353) * kv_stride);
    check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t13 d2h mk");
    check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t13 d2h mv");
    expect_true(check_rows_match(mk, mv, 0, P, 1), "t13 materialized [0, 192) accurate, no NaN/Inf");
    expect_true(check_rows_exact_zero(mk, mv, P, target), "t13 materialized gap [192, 312) exact zero");
    expect_true(check_rows_match(mk, mv, target, 353, 1), "t13 materialized [312, 353) accurate, no NaN/Inf");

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
    check_cuda(cudaStreamSynchronize(st), "t13 lazy mat sync");
    mk.resize(static_cast<size_t>(90) * kv_stride);
    mv.resize(static_cast<size_t>(90) * kv_stride);
    check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t13 lazy mk");
    check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t13 lazy mv");
    expect_true(check_rows_match(mk, mv, 0, 64, 1) && check_rows_exact_zero(mk, mv, 64, 90),
                "t13 lazy-flush boundary preserves [0, 64) and zero-pads [64, 90)");

    pool.reset_layer_seq(1, 0, st);
    pool.pad_zeros_seq(1, 0, 0, st);
    expect_true(pool.seq_len_seq(1, 0) == 0, "t13 pad_zeros_seq(target=0) is a no-op on empty layer");
    pool.pad_zeros_seq(1, 0, 40, st);
    expect_true(pool.seq_len_seq(1, 0) == 40, "t13 pad_zeros_seq(0 -> 40) succeeds");
    verify_page_table_invariants_seq(pool, 1, 0, "t13_empty_to_40");
    pool.materialize_range_seq_f16(1, 0, 0, 40, d_mk, d_mv, st);
    check_cuda(cudaStreamSynchronize(st), "t13 empty40 mat sync");
    mk.resize(static_cast<size_t>(40) * kv_stride);
    mv.resize(static_cast<size_t>(40) * kv_stride);
    check_cuda(cudaMemcpy(mk.data(), d_mk, mk.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t13 e40 mk");
    check_cuda(cudaMemcpy(mv.data(), d_mv, mv.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t13 e40 mv");
    expect_true(check_rows_exact_zero(mk, mv, 0, 40), "t13 empty-to-40 materialized rows are exact zero");

    bool threw_neg = false, threw_over = false;
    try { pool.pad_zeros_seq(0, 1, -1, st); } catch (const std::out_of_range&) { threw_neg = true; }
    try { pool.pad_zeros_seq(0, 1, cfg.max_seq_len + 1, st); } catch (const std::out_of_range&) { threw_over = true; }
    expect_true(threw_neg && threw_over, "t13 pad_zeros_seq rejects target < 0 and target > max_seq_len");

    cudaStreamDestroy(st);
    cudaFree(d_mv);
    cudaFree(d_mk);
    for (int32_t l = 0; l < 2; ++l) {
        cudaFree(d_v[l]);
        cudaFree(d_k[l]);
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
    if (!graph_pool.is_using_uva()) {
        std::printf("  (UVA unavailable on this device; skipping scoped-dirty graph check)\n");
        return;
    }

    cudaStream_t st = nullptr;
    check_cuda(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking), "t14 stream");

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
    float *d_score = nullptr;
    long long* d_pos = nullptr;
    check_cuda(cudaMalloc(&d_pos, sizeof(long long)), "t14 dpos");
    check_cuda(cudaMalloc(&d_score, static_cast<size_t>(Hq) * cfg.max_seq_len * 4 * sizeof(float)), "t14 dscore");

    for (int32_t s = 0; s < 3; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            h_k[s][l].resize(static_cast<size_t>(max_len) * kv_stride);
            h_v[s][l].resize(static_cast<size_t>(max_len) * kv_stride);
            for (float& x : h_k[s][l]) x = nd(rng);
            for (float& x : h_v[s][l]) x = nd(rng);
            check_cuda(cudaMalloc(&d_k[s][l], h_k[s][l].size() * sizeof(float)), "t14 dk");
            check_cuda(cudaMalloc(&d_v[s][l], h_v[s][l].size() * sizeof(float)), "t14 dv");
            check_cuda(cudaMemcpy(d_k[s][l], h_k[s][l].data(), h_k[s][l].size() * sizeof(float), cudaMemcpyHostToDevice), "t14 h2d k");
            check_cuda(cudaMemcpy(d_v[s][l], h_v[s][l].data(), h_v[s][l].size() * sizeof(float), cudaMemcpyHostToDevice), "t14 h2d v");
            eager_pool.append_prefill_chunk_seq_f32(s, l, d_k[s][l], d_v[s][l], 0, prefill_n[s], st);
            graph_pool.append_prefill_chunk_seq_f32(s, l, d_k[s][l], d_v[s][l], 0, prefill_n[s], st);
        }
    }
    for (int32_t l = 0; l < 2; ++l) {
        h_q[l].resize(static_cast<size_t>(steps) * Hq * D);
        for (float& x : h_q[l]) x = nd(rng);
        check_cuda(cudaMalloc(&d_q[l], h_q[l].size() * sizeof(float)), "t14 dq");
        check_cuda(cudaMemcpy(d_q[l], h_q[l].data(), h_q[l].size() * sizeof(float), cudaMemcpyHostToDevice), "t14 h2d q");
        check_cuda(cudaMalloc(&d_cur_k[l], kv_stride * sizeof(float)), "t14 dck");
        check_cuda(cudaMalloc(&d_cur_v[l], kv_stride * sizeof(float)), "t14 dcv");
        check_cuda(cudaMalloc(&d_cur_q[l], static_cast<size_t>(Hq) * D * sizeof(float)), "t14 dcq");
        check_cuda(cudaMalloc(&d_out_e[l], static_cast<size_t>(Hq) * D * sizeof(float)), "t14 oe");
        check_cuda(cudaMalloc(&d_out_g[l], static_cast<size_t>(Hq) * D * sizeof(float)), "t14 og");
    }
    check_cuda(cudaStreamSynchronize(st), "t14 prefill sync");

    const float scale = 1.0f / std::sqrt(static_cast<float>(D));
    graph_pool.join_all_pending(st);
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    check_cuda(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "t14 begin capture");
    for (int32_t l = 0; l < 2; ++l) {
        graph_pool.append_decode_token_graph_seq_f32(1, l, d_cur_k[l], d_cur_v[l], d_pos, st);
        attend(d_cur_q[l], graph_pool.hot_k_seq(1, l), graph_pool.hot_v_seq(1, l), 0, 1, d_score, 1, d_out_g[l],
               D, Hq, Hk, scale, st, 0, 0, false, graph_pool.d_eff_pos_seq(1, l), cfg.resident_tokens());
        graph_pool.submit_lookahead_graph_seq_f32(1, l, d_cur_q[l], st);
    }
    graph_pool.join_bg_in_capture(st);
    check_cuda(cudaStreamEndCapture(st, &graph), "t14 end capture");
    check_cuda(cudaGraphInstantiateWithFlags(&exec, graph, 0), "t14 instantiate");
    cudaGraphDestroy(graph);

    float max_diff = 0.0f;
    long long h_pos1 = 0;
    std::vector<float> oe(static_cast<size_t>(Hq) * D), og(static_cast<size_t>(Hq) * D);
    int32_t seq0_pos = prefill_n[0];
    for (int32_t step = 0; step < steps; ++step) {
        h_pos1 = prefill_n[1] + step;
        const size_t kv_off1 = static_cast<size_t>(h_pos1) * kv_stride;
        const size_t q_off   = static_cast<size_t>(step) * Hq * D;

        check_cuda(cudaMemcpyAsync(d_pos, &h_pos1, sizeof(long long), cudaMemcpyHostToDevice, st), "t14 pos1");
        for (int32_t l = 0; l < 2; ++l) {
            check_cuda(cudaMemcpyAsync(d_cur_k[l], d_k[1][l] + kv_off1, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t14 ck");
            check_cuda(cudaMemcpyAsync(d_cur_v[l], d_v[1][l] + kv_off1, kv_stride * sizeof(float), cudaMemcpyDeviceToDevice, st), "t14 cv");
            check_cuda(cudaMemcpyAsync(d_cur_q[l], d_q[l] + q_off, static_cast<size_t>(Hq) * D * sizeof(float), cudaMemcpyDeviceToDevice, st), "t14 cq");
        }
        graph_pool.join_all_pending(st);
        graph_pool.mark_seq_dirty(1);
        check_cuda(cudaGraphLaunch(exec, st), "t14 launch");

        for (int32_t l = 0; l < 2; ++l) {
            eager_pool.append_decode_token_seq_f32(1, l, d_k[1][l] + kv_off1, d_v[1][l] + kv_off1, static_cast<int32_t>(h_pos1), st);
            attend(d_q[l] + q_off, eager_pool.hot_k_seq(1, l), eager_pool.hot_v_seq(1, l),
                   eager_pool.effective_pos(h_pos1), 1, d_score, 1, d_out_e[l], D, Hq, Hk, scale, st);
            eager_pool.submit_lookahead_seq_f32(1, l, d_q[l] + q_off, st);
        }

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
            check_cuda(cudaMemcpyAsync(oe.data(), d_out_e[l], oe.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t14 d2h oe");
            check_cuda(cudaMemcpyAsync(og.data(), d_out_g[l], og.size() * sizeof(float), cudaMemcpyDeviceToHost, st), "t14 d2h og");
            check_cuda(cudaStreamSynchronize(st), "t14 step sync");
            for (size_t i = 0; i < oe.size(); ++i) max_diff = std::max(max_diff, std::fabs(oe[i] - og[i]));
        }
    }
    expect_true(max_diff < 1e-4f, "t14 scoped-dirty graph replay matches eager attention");

    graph_pool.copy_seq(1, 2, st);
    eager_pool.join_all_pending(st);
    eager_pool.sync_background();
    check_cuda(cudaStreamSynchronize(st), "t14 copy sync");

    uint16_t *d_mk_e = nullptr, *d_mv_e = nullptr, *d_mk_g = nullptr, *d_mv_g = nullptr;
    check_cuda(cudaMalloc(&d_mk_e, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t14 mke");
    check_cuda(cudaMalloc(&d_mv_e, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t14 mve");
    check_cuda(cudaMalloc(&d_mk_g, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t14 mkg");
    check_cuda(cudaMalloc(&d_mv_g, static_cast<size_t>(max_len) * kv_stride * sizeof(uint16_t)), "t14 mvg");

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
            check_cuda(cudaStreamSynchronize(st), "t14 mat eq sync");
            std::vector<uint16_t> ka(static_cast<size_t>(len) * kv_stride), va(static_cast<size_t>(len) * kv_stride);
            std::vector<uint16_t> kb(static_cast<size_t>(len) * kv_stride), vb(static_cast<size_t>(len) * kv_stride);
            check_cuda(cudaMemcpy(ka.data(), d_mk_e, ka.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t14 ka");
            check_cuda(cudaMemcpy(va.data(), d_mv_e, va.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t14 va");
            check_cuda(cudaMemcpy(kb.data(), d_mk_g, kb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t14 kb");
            check_cuda(cudaMemcpy(vb.data(), d_mv_g, vb.size() * sizeof(uint16_t), cudaMemcpyDeviceToHost), "t14 vb");
            expect_true(ka == kb && va == vb, msg);
        };
        check_mat_eq(eager_pool, 1, graph_pool, 1, 210, "t14 seq 1 materialized K/V matches eager");
        check_mat_eq(eager_pool, 1, graph_pool, 2, 210, "t14 copied seq 2 materialized K/V matches eager");
        check_mat_eq(eager_pool, 0, graph_pool, 0, seq0_pos, "t14 seq 0 materialized K/V matches eager");
    }

    cudaFree(d_mv_g);
    cudaFree(d_mk_g);
    cudaFree(d_mv_e);
    cudaFree(d_mk_e);
    cudaFree(d_score);
    cudaGraphExecDestroy(exec);
    cudaStreamDestroy(st);
    cudaFree(d_pos);
    for (int32_t l = 0; l < 2; ++l) {
        cudaFree(d_out_g[l]);
        cudaFree(d_out_e[l]);
        cudaFree(d_cur_q[l]);
        cudaFree(d_cur_v[l]);
        cudaFree(d_cur_k[l]);
        cudaFree(d_q[l]);
    }
    for (int32_t s = 0; s < 3; ++s) {
        for (int32_t l = 0; l < 2; ++l) {
            cudaFree(d_v[s][l]);
            cudaFree(d_k[s][l]);
        }
    }
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count < 1) {
        std::printf("poly_basinkv_test: no GPU available (skipping)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    check_cuda(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("poly_basinkv_test: running on GPU 0 (%s, CC %d.%d)\n", prop.name, prop.major, prop.minor);

    test_quest_index_and_scoring();
    test_sphere_index_and_scoring();
    test_topk_successor_eviction();
    test_short_context_bit_identical();
    test_long_context_gather(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_long_context_gather(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_long_context_gather(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_long_context_gather(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_cuda_graph_replay();
    test_truncate_materialize_export_import();
    test_cap_override_exceeds_transfer_cap();
    test_multi_seq_isolation_reset_truncate(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_multi_seq_isolation_reset_truncate(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_multi_seq_isolation_reset_truncate(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_multi_seq_isolation_reset_truncate(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_multi_seq_copy_seq(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, false);
    test_multi_seq_copy_seq(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, false);
    test_multi_seq_copy_seq(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8, true);
    test_multi_seq_copy_seq(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4, true);
    test_multi_seq_cuda_graph_replay(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_multi_seq_cuda_graph_replay(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_pad_zeros_draft_gap_recovery(BasinIndexMode::kQuestInt8, BasinHostQuant::kInt8);
    test_pad_zeros_draft_gap_recovery(BasinIndexMode::kSphereInt4, BasinHostQuant::kWhtInt4);
    test_scoped_dirty_sync_isolation();

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_basinkv_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_basinkv_test: ALL PASSED\n");
    return 0;
}
