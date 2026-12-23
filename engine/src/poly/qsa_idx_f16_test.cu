// src/poly/qsa_idx_f16_test.cu - Unit tests, Gate 0 Recall@512 check, and --bench for native FP16 QSA indexer
// idx_pool storage & scoring on CUDA/HIP (qwen4_qsa_idx_f16.cu).
#include "qwen4_kernels.hpp"
#include "strata/quant/fp16.hpp"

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
#include <unordered_set>
#include <vector>

using namespace strata::poly;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "GPU error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

uint16_t f32_to_idx_f16_host(float x) {
    if (std::isnan(x)) return 0x7E00u;
    const float clamped = x < -65504.0f ? -65504.0f : (x > 65504.0f ? 65504.0f : x);
    return strata::quant::fp32_to_fp16(clamped);
}

uint32_t f32_bits(float x) {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    return u;
}

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;

    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() {
        if (ptr) cudaFree(ptr);
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;

    void alloc(size_t n) {
        if (ptr) {
            cudaFree(ptr);
            ptr = nullptr;
        }
        count = n;
        if (n > 0) ck(cudaMalloc(&ptr, n * sizeof(T)), "cudaMalloc");
    }
    void zero() {
        if (count > 0) ck(cudaMemset(ptr, 0, count * sizeof(T)), "cudaMemset");
    }
    void upload(const std::vector<T>& v) {
        check(v.size() == count, "DevBuf upload size mismatch");
        if (count > 0) ck(cudaMemcpy(ptr, v.data(), count * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    }
    std::vector<T> download() const {
        std::vector<T> v(count);
        if (count > 0) ck(cudaMemcpy(v.data(), ptr, count * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
        return v;
    }
};

struct TiledGuard {
    explicit TiledGuard(bool on) { q4_qsa_score_f16_tiled(on); }
    ~TiledGuard() { q4_qsa_score_f16_tiled(true); }
};

// Force exact FP32 reference in q4_qsa_score() (disabling BF16 TC on CUDA / BF16 WMMA on HIP during parity checks).
struct RefExactScoreGuard {
    RefExactScoreGuard() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        q4_qsa_select_v2_override(0);
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
        q4_qsa_hip_wmma_override(0);
#endif
    }
    ~RefExactScoreGuard() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        q4_qsa_select_v2_override(-1);
#elif defined(STRATA_USE_HIP) || defined(__HIPCC__)
        q4_qsa_hip_wmma_override(-1);
#endif
    }
};

std::vector<float> rand_uniform(size_t n, std::mt19937& rng, float scale) {
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (float& x : v) x = dist(rng);
    return v;
}

std::vector<float> rand_rms_norm_rows(int rows, int dim, std::mt19937& rng) {
    std::normal_distribution<float> nd(0.0f, 1.0f);
    std::vector<float> v((size_t) rows * (size_t) dim);
    for (int r = 0; r < rows; ++r) {
        float* row = v.data() + (size_t) r * (size_t) dim;
        double ss = 0.0;
        for (int d = 0; d < dim; ++d) {
            row[d] = nd(rng);
            ss += (double) row[d] * (double) row[d];
        }
        const float inv = 1.0f / std::sqrt((float) (ss / (double) dim) + 1e-6f);
        for (int d = 0; d < dim; ++d) row[d] *= inv;
    }
    return v;
}

// 1) q4_idx_store_pool_f16: large batch (rows=48), small batch (no at + with at), 3D block_axes MRoPE,
//    extreme +/-1e5 clamping -> +/-65504, and NaN -> 0x7E00, asserting 0-bit mismatch vs FP32 reference.
void test_idx_store_pool_f16(std::mt19937& rng, cudaStream_t st) {
    constexpr int kRing = 32;
    constexpr int idx_dim = 128;
    constexpr int idx_block = 4;
    constexpr int n_rot = 64;
    constexpr float theta_scale = 0.91f;
    constexpr int sections = 3;
    constexpr float eps = 1e-6f;
    constexpr int r_large = 48;
    constexpr int r_small_host = 11;
    constexpr int r_small_at = 5;
    constexpr int total_rows = r_large + r_small_host + r_small_at;   // 64 -> 16 blocks
    constexpr int max_b = total_rows / idx_block;

    auto kraw = rand_uniform((size_t) total_rows * idx_dim, rng, 0.8f);
    // Guarantee non-zero positive mean on clamping/Inf test lanes so extreme weights always saturate FP16.
    for (int t = 0; t < total_rows; ++t) {
        kraw[(size_t) t * idx_dim + 65] = 0.75f;
        kraw[(size_t) t * idx_dim + 66] = 0.75f;
        kraw[(size_t) t * idx_dim + 67] = 0.75f;
        kraw[(size_t) t * idx_dim + 68] = 0.75f;
    }
    auto wn = rand_uniform(idx_dim, rng, 0.25f);
    for (float& x : wn) x += 1.0f;
    wn[3] = 2.0e5f;
    wn[65] = 2.0e5f;
    wn[66] = -2.0e5f;
    wn[67] = std::numeric_limits<float>::infinity();    // d >= n_rot: does not affect RMSNorm sum-of-squares
    wn[68] = -std::numeric_limits<float>::infinity();
    wn[99] = std::numeric_limits<float>::quiet_NaN();

    std::vector<int32_t> h_axes((size_t) total_rows * 3);
    for (int t = 0; t < total_rows; ++t) {
        h_axes[(size_t) t * 3 + 0] = t / 4;
        h_axes[(size_t) t * 3 + 1] = (t % 7) + 1;
        h_axes[(size_t) t * 3 + 2] = (t % 5) + 2;
    }

    DevBuf<float> d_kraw(kraw.size()), d_wn(wn.size());
    DevBuf<int32_t> d_axes(h_axes.size());
    DevBuf<float> d_ring_f32((size_t) kRing * idx_dim), d_ring_f16((size_t) kRing * idx_dim);
    DevBuf<float> d_pool_f32((size_t) max_b * idx_dim);
    DevBuf<uint16_t> d_pool_f16((size_t) max_b * idx_dim);
    DevBuf<long long> d_at(2);
    d_kraw.upload(kraw);
    d_wn.upload(wn);
    d_axes.upload(h_axes);
    d_ring_f32.zero();
    d_ring_f16.zero();
    d_pool_f32.zero();
    d_pool_f16.zero();
    const std::vector<long long> h_at = {r_large + r_small_host, r_large + r_small_host};
    d_at.upload(h_at);

    // FP32 reference: large batch (48, with 3D block_axes) + small host (11) + small device-at (5)
    q4_idx_store_pool(d_kraw.ptr, d_wn.ptr, d_ring_f32.ptr, d_pool_f32.ptr,
                      idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, r_large, eps, st,
                      nullptr, d_axes.ptr);
    q4_idx_store_pool(d_kraw.ptr + (size_t) r_large * idx_dim, d_wn.ptr, d_ring_f32.ptr, d_pool_f32.ptr,
                      idx_dim, idx_block, n_rot, theta_scale, sections, r_large, r_large, r_small_host, eps, st);
    q4_idx_store_pool(d_kraw.ptr + (size_t) (r_large + r_small_host) * idx_dim, d_wn.ptr, d_ring_f32.ptr, d_pool_f32.ptr,
                      idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, r_small_at, eps, st, d_at.ptr);

    // FP16 candidate
    q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, d_ring_f16.ptr, d_pool_f16.ptr,
                          idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, r_large, eps, st,
                          nullptr, d_axes.ptr);
    q4_idx_store_pool_f16(d_kraw.ptr + (size_t) r_large * idx_dim, d_wn.ptr, d_ring_f16.ptr, d_pool_f16.ptr,
                          idx_dim, idx_block, n_rot, theta_scale, sections, r_large, r_large, r_small_host, eps, st);
    q4_idx_store_pool_f16(d_kraw.ptr + (size_t) (r_large + r_small_host) * idx_dim, d_wn.ptr, d_ring_f16.ptr, d_pool_f16.ptr,
                          idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, r_small_at, eps, st, d_at.ptr);
    ck(cudaStreamSynchronize(st), "sync store_pool");

    const auto ref_f32 = d_pool_f32.download();
    const auto got_f16 = d_pool_f16.download();
    int bit_mm = 0, unexpected_nonfinite = 0, clamp_ok = 0, inf_clamp_ok = 0, nan_ok = 0;
    for (int b = 0; b < max_b; ++b) {
        for (int d = 0; d < idx_dim; ++d) {
            const size_t i = (size_t) b * idx_dim + (size_t) d;
            const uint16_t exp_h = f32_to_idx_f16_host(ref_f32[i]);
            if (got_f16[i] != exp_h) ++bit_mm;
            if (d == 99) {
                if (got_f16[i] == 0x7E00u) ++nan_ok;
            } else {
                if ((got_f16[i] & 0x7FFFu) >= 0x7C00u) ++unexpected_nonfinite;
            }
            if (d == 65 && got_f16[i] == 0x7BFFu) ++clamp_ok;
            if (d == 66 && got_f16[i] == 0xFBFFu) ++clamp_ok;
            if (d == 67 && got_f16[i] == 0x7BFFu) ++inf_clamp_ok;
            if (d == 68 && got_f16[i] == 0xFBFFu) ++inf_clamp_ok;
        }
    }
    const auto ring_ref = d_ring_f32.download();
    const auto ring_got = d_ring_f16.download();
    const bool ring_exact = (std::memcmp(ring_ref.data(), ring_got.data(), ring_ref.size() * sizeof(float)) == 0);

    // Validation checks: reject device `at` on large batch, bad idx_dim, bad idx_block.
    bool threw_large_at = false, threw_bad_dim = false, threw_bad_blk = false;
    try {
        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, d_ring_f16.ptr, d_pool_f16.ptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, r_large, eps, st, d_at.ptr);
    } catch (const std::invalid_argument&) { threw_large_at = true; }
    try {
        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, d_ring_f16.ptr, d_pool_f16.ptr,
                              48, idx_block, 32, theta_scale, sections, 0, 0, 4, eps, st);
    } catch (const std::invalid_argument&) { threw_bad_dim = true; }
    try {
        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, d_ring_f16.ptr, d_pool_f16.ptr,
                              idx_dim, kRing, n_rot, theta_scale, sections, 0, 0, 4, eps, st);
    } catch (const std::invalid_argument&) { threw_bad_blk = true; }

    std::printf("[1] q4_idx_store_pool_f16 (large=48+small=11+at=5+axes+clamp+inf+nan): "
                "bit_mm=%d nonfinite=%d clamp=%d/%d inf_clamp=%d/%d nan=%d/%d ring_exact=%d\n",
                bit_mm, unexpected_nonfinite, clamp_ok, max_b * 2, inf_clamp_ok, max_b * 2, nan_ok, max_b, (int) ring_exact);
    check(bit_mm == 0, "q4_idx_store_pool_f16 had bit mismatches vs FP32 reference");
    check(unexpected_nonfinite == 0, "q4_idx_store_pool_f16 produced Inf/NaN on finite/Inf lanes");
    check(clamp_ok == max_b * 2, "q4_idx_store_pool_f16 did not clamp +/-2e5 lanes to +/-65504");
    check(inf_clamp_ok == max_b * 2, "q4_idx_store_pool_f16 did not clamp +/-INFINITY lanes to +/-65504");
    check(nan_ok == max_b, "q4_idx_store_pool_f16 did not encode NaN as 0x7E00");
    check(ring_exact, "q4_idx_store_pool_f16 raw ring differed from FP32");
    check(threw_large_at && threw_bad_dim && threw_bad_blk, "q4_idx_store_pool_f16 validation checks failed");
}

// 2) q4_idx_store_pool_seqs_f16: both multi-row-per-seq contiguous segments and interleaved single-row-per-seq.
void test_idx_store_pool_seqs_f16(std::mt19937& rng, cudaStream_t st) {
    constexpr int kRing = 32;
    constexpr int idx_dim = 128;
    constexpr int idx_block = 4;
    constexpr int n_rot = 64;
    constexpr float theta_scale = 0.91f;
    constexpr int sections = 1;
    constexpr float eps = 1e-6f;
    constexpr int n_seqs = 4;
    constexpr int max_b = 16;

    auto wn = rand_uniform(idx_dim, rng, 0.25f);
    for (float& x : wn) x += 1.0f;
    wn[11] = 1.5e5f;
    wn[77] = -1.5e5f;
    DevBuf<float> d_wn(wn.size());
    d_wn.upload(wn);

    // Subcase A: multi-row-per-seq contiguous segments (m = {1, 5, 3, 4} -> 13 rows spanning block boundaries)
    // Subcase B: interleaved single-row-per-seq (1 row each for seqs 0, 1, 2, 3 at block-completing positions)
    for (int mode = 0; mode < 2; ++mode) {
        std::vector<int> row_seq;
        std::vector<long long> h_at;
        if (mode == 0) {
            const int seq_pos0[n_seqs] = {15, 22, 31, 37};
            const int seq_m[n_seqs] = {1, 5, 3, 4};
            for (int si = 0; si < n_seqs; ++si) {
                for (int j = 0; j < seq_m[si]; ++j) {
                    row_seq.push_back(si);
                    h_at.push_back(seq_pos0[si] + j);
                    h_at.push_back(seq_pos0[si] + j);
                }
            }
        } else {
            const int seq_pos[n_seqs] = {7, 15, 23, 35};
            for (int si = 0; si < n_seqs; ++si) {
                row_seq.push_back(si);
                h_at.push_back(seq_pos[si]);
                h_at.push_back(seq_pos[si]);
            }
        }
        const int rows = (int) row_seq.size();
        auto kraw = rand_uniform((size_t) rows * idx_dim, rng, 0.7f);
        DevBuf<float> d_kraw(kraw.size());
        d_kraw.upload(kraw);
        DevBuf<long long> d_at(h_at.size());
        d_at.upload(h_at);

        DevBuf<float> rings_f32[n_seqs], rings_f16[n_seqs], pools_f32[n_seqs];
        DevBuf<uint16_t> pools_f16[n_seqs];
        for (int si = 0; si < n_seqs; ++si) {
            auto rinit = rand_uniform((size_t) kRing * idx_dim, rng, 0.5f);
            rings_f32[si].alloc(rinit.size());
            rings_f16[si].alloc(rinit.size());
            rings_f32[si].upload(rinit);
            rings_f16[si].upload(rinit);
            pools_f32[si].alloc((size_t) max_b * idx_dim);
            pools_f16[si].alloc((size_t) max_b * idx_dim);
            pools_f32[si].zero();
            pools_f16[si].zero();
        }

        Q4IdxSeqs iseq32{};
        Q4IdxSeqsF16 iseq16{};
        for (int r = 0; r < rows; ++r) {
            const int si = row_seq[(size_t) r];
            iseq32.raw_ring[r] = rings_f32[si].ptr;
            iseq32.pool[r] = pools_f32[si].ptr;
            iseq16.raw_ring[r] = rings_f16[si].ptr;
            iseq16.pool[r] = pools_f16[si].ptr;
        }

        q4_idx_store_pool_seqs(d_kraw.ptr, d_wn.ptr, iseq32, d_at.ptr,
                               idx_dim, idx_block, n_rot, theta_scale, sections, rows, eps, st);
        q4_idx_store_pool_seqs_f16(d_kraw.ptr, d_wn.ptr, iseq16, d_at.ptr,
                                   idx_dim, idx_block, n_rot, theta_scale, sections, rows, eps, st);
        ck(cudaStreamSynchronize(st), "sync store_pool_seqs");

        int bit_mm = 0, ring_mm = 0;
        for (int si = 0; si < n_seqs; ++si) {
            const auto pf32 = pools_f32[si].download();
            const auto pf16 = pools_f16[si].download();
            for (size_t i = 0; i < pf32.size(); ++i) {
                if (pf16[i] != f32_to_idx_f16_host(pf32[i])) ++bit_mm;
            }
            const auto r32 = rings_f32[si].download();
            const auto r16 = rings_f16[si].download();
            if (std::memcmp(r32.data(), r16.data(), r32.size() * sizeof(float)) != 0) ++ring_mm;
        }
        std::printf("[2.%d] q4_idx_store_pool_seqs_f16 (%s, rows=%d): bit_mm=%d ring_mm=%d\n",
                    mode, mode == 0 ? "multi-row-per-seq" : "interleaved", rows, bit_mm, ring_mm);
        check(bit_mm == 0 && ring_mm == 0, "q4_idx_store_pool_seqs_f16 mismatch vs FP32");
    }

    // Segment length race guard: reject any contiguous run exceeding kIdxRawRing - idx_block (28 rows).
    {
        constexpr int over_rows = kRing - idx_block + 1;   // 29 <= Q4IdxSeqsF16::kMax (32)
        DevBuf<float> d_kraw((size_t) over_rows * idx_dim), d_ring((size_t) kRing * idx_dim);
        DevBuf<uint16_t> d_pool((size_t) max_b * idx_dim);
        DevBuf<long long> d_at((size_t) over_rows * 2);
        Q4IdxSeqsF16 iseq_over{};
        for (int r = 0; r < over_rows; ++r) {
            iseq_over.raw_ring[r] = d_ring.ptr;
            iseq_over.pool[r] = d_pool.ptr;
        }
        bool threw_seg_over = false;
        try {
            q4_idx_store_pool_seqs_f16(d_kraw.ptr, d_wn.ptr, iseq_over, d_at.ptr,
                                       idx_dim, idx_block, n_rot, theta_scale, sections, over_rows, eps, st);
        } catch (const std::invalid_argument&) { threw_seg_over = true; }
        check(threw_seg_over, "q4_idx_store_pool_seqs_f16 must reject contiguous segment > kIdxRawRing - idx_block");
    }
}

// 3) q4_qsa_score_f16 across ALL 3 kernels (decode rows=1/4/16, tiled prefill rows=37/64, generic idx_dim=64,
//    plus misaligned pointer scalar fallback), asserting bit-identical parity between fast/tiled and generic.
void test_qsa_score_f16(std::mt19937& rng, cudaStream_t st) {
    RefExactScoreGuard ref_exact;
    struct ScoreCase {
        const char* name;
        int rows;
        int max_blocks;
        int score_stride;
        int64_t pos;
        int idx_heads;
        int idx_dim;
        int idx_block;
        bool use_at;
    };
    const ScoreCase cases[] = {
        {"decode_r1_d128",          1, 137, 144,  540, 4, 128, 4, false},
        {"decode_r4_d128_at_bnd",   4, 259, 264,  510, 4, 128, 4, true},
        {"decode_r16_d128",        16, 517, 528, 1980, 4, 128, 4, false},
        {"decode_r4_d128_zero_nv",  4,  32,  32,    0, 4, 128, 4, false},
        {"tiled_r37_d128_tail",    37, 128, 128,  300, 4, 128, 4, false},
        {"tiled_r64_d128_full",    64, 517, 528, 2004, 4, 128, 4, false},
        {"tiled_r64_d128_at_part", 64, 517, 528,  600, 4, 128, 4, true},
        {"generic_r1_d64",          1, 129, 136,  500, 4,  64, 4, false},
        {"generic_r4_d64_at",       4, 129, 136,  254, 4,  64, 4, true},
        {"generic_r32_d64",        32, 129, 136,  380, 4,  64, 4, false},
    };

    // No-op zero cases must return cleanly.
    q4_qsa_score_f16(nullptr, nullptr, nullptr, 0, 0, 4, 128, 4, 0, 0, st);
    q4_qsa_score_f16(nullptr, nullptr, nullptr, 16, 16, 4, 128, 4, 0, 0, st);
    q4_qsa_score_f16(nullptr, nullptr, nullptr, 0, 0, 4, 128, 4, 0, 4, st);

    for (const ScoreCase& tc : cases) {
        auto iq = rand_uniform((size_t) tc.rows * tc.idx_heads * tc.idx_dim, rng, 0.7f);
        auto pool_f32 = rand_uniform((size_t) tc.max_blocks * tc.idx_dim, rng, 0.7f);
        std::vector<uint16_t> pool_f16((size_t) tc.max_blocks * tc.idx_dim);
        std::vector<float> pool_deq((size_t) tc.max_blocks * tc.idx_dim);
        const int64_t nv_max = (tc.pos + tc.rows) / tc.idx_block;
        for (int b = 0; b < tc.max_blocks; ++b) {
            for (int d = 0; d < tc.idx_dim; ++d) {
                const size_t i = (size_t) b * tc.idx_dim + (size_t) d;
                if (b >= nv_max) {
                    // Poison uncommitted blocks with NaN so any OOB/causal leak fails immediately.
                    pool_f16[i] = 0x7E00u;
                    pool_deq[i] = std::numeric_limits<float>::quiet_NaN();
                    pool_f32[i] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);
                    pool_deq[i] = strata::quant::fp16_to_fp32(pool_f16[i]);
                }
            }
        }

        const std::vector<float> sentinel((size_t) tc.rows * tc.score_stride, 777.0f);
        DevBuf<float> d_iq(iq.size()), d_pool_deq(pool_deq.size()), d_pool_f32(pool_f32.size());
        DevBuf<uint16_t> d_pool_f16(pool_f16.size());
        DevBuf<float> d_sc_fast(sentinel.size()), d_sc_gen(sentinel.size()), d_sc_ref_deq(sentinel.size()),
                      d_sc_ref_f32(sentinel.size());
        DevBuf<long long> d_at(1);
        d_iq.upload(iq);
        d_pool_deq.upload(pool_deq);
        d_pool_f32.upload(pool_f32);
        d_pool_f16.upload(pool_f16);
        d_sc_fast.upload(sentinel);
        d_sc_gen.upload(sentinel);
        d_sc_ref_deq.upload(sentinel);
        d_sc_ref_f32.upload(sentinel);
        d_at.upload(std::vector<long long>{(long long) tc.pos});

        const long long* at_p = tc.use_at ? d_at.ptr : nullptr;
        const int64_t call_pos = tc.use_at ? 0 : tc.pos;

        {
            TiledGuard g(true);
            q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_fast.ptr, tc.score_stride, tc.max_blocks,
                             tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p);
        }
        {
            TiledGuard g(false);
            q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_gen.ptr, tc.score_stride, tc.max_blocks,
                             tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p);
        }
        q4_qsa_score(d_iq.ptr, d_pool_deq.ptr, d_sc_ref_deq.ptr, tc.score_stride, tc.max_blocks,
                     tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p);
        q4_qsa_score(d_iq.ptr, d_pool_f32.ptr, d_sc_ref_f32.ptr, tc.score_stride, tc.max_blocks,
                     tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p);
        ck(cudaStreamSynchronize(st), "sync qsa_score_f16");

        const auto g_fast = d_sc_fast.download();
        const auto g_gen = d_sc_gen.download();
        const auto r_deq = d_sc_ref_deq.download();
        const auto r_f32 = d_sc_ref_f32.download();

        int bit_mm_fast_vs_gen = 0, pad_mm = 0, causal_mm = 0;
        float max_err_vs_deq = 0.0f, max_err_vs_f32 = 0.0f;
        for (int t = 0; t < tc.rows; ++t) {
            const int64_t nv = (tc.pos + t + 1) / tc.idx_block;
            for (int b = 0; b < tc.score_stride; ++b) {
                const size_t idx = (size_t) t * tc.score_stride + (size_t) b;
                if (b >= tc.max_blocks) {
                    if (g_fast[idx] != 777.0f || g_gen[idx] != 777.0f) ++pad_mm;
                    continue;
                }
                if (f32_bits(g_fast[idx]) != f32_bits(g_gen[idx])) ++bit_mm_fast_vs_gen;
                if (b >= nv) {
                    if (!(std::isinf(g_fast[idx]) && g_fast[idx] < 0.0f)) ++causal_mm;
                } else {
                    if (!std::isfinite(g_fast[idx]) || !std::isfinite(r_deq[idx]) || !std::isfinite(r_f32[idx])) {
                        ++causal_mm;
                    } else {
                        max_err_vs_deq = std::max(max_err_vs_deq, std::fabs(g_fast[idx] - r_deq[idx]));
                        max_err_vs_f32 = std::max(max_err_vs_f32, std::fabs(g_fast[idx] - r_f32[idx]));
                    }
                }
            }
        }
        std::printf("[3] q4_qsa_score_f16 %-22s: fast_vs_gen_bits=%d pad=%d causal=%d err_deq=%.2e err_f32=%.2e\n",
                    tc.name, bit_mm_fast_vs_gen, pad_mm, causal_mm, max_err_vs_deq, max_err_vs_f32);
        check(bit_mm_fast_vs_gen == 0, "q4_qsa_score_f16 fast/tiled kernel not bit-identical to generic kernel");
        check(pad_mm == 0, "q4_qsa_score_f16 modified score padding past max_blocks");
        check(causal_mm == 0, "q4_qsa_score_f16 causal -INFINITY / finite check failed");
        check(max_err_vs_deq < 1e-4f, "q4_qsa_score_f16 diverged from FP32 score on dequantized pool");
        check(max_err_vs_f32 < 3e-3f, "q4_qsa_score_f16 quantization error vs FP32 pool exceeded tolerance");
    }

    // Misaligned pointer fallback check (idx_dim=128 with 2B-aligned idx_pool_f16 and 4B-aligned idx_q).
    {
        constexpr int rows = 4, max_blocks = 32, idx_heads = 4, idx_dim = 128, idx_block = 4;
        constexpr int64_t pos = 100;
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng, 0.7f);
        auto pool_f32 = rand_uniform((size_t) max_blocks * idx_dim, rng, 0.7f);
        std::vector<uint16_t> pool_f16(pool_f32.size());
        std::vector<float> pool_deq(pool_f32.size());
        for (size_t i = 0; i < pool_f32.size(); ++i) {
            pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);
            pool_deq[i] = strata::quant::fp16_to_fp32(pool_f16[i]);
        }
        std::vector<float> iq_pad(iq.size() + 1, 0.0f);
        std::copy(iq.begin(), iq.end(), iq_pad.begin() + 1);
        std::vector<uint16_t> pool_pad(pool_f16.size() + 1, 0u);
        std::copy(pool_f16.begin(), pool_f16.end(), pool_pad.begin() + 1);

        DevBuf<float> d_iq_pad(iq_pad.size()), d_iq_al(iq.size()), d_pool_deq(pool_deq.size());
        DevBuf<uint16_t> d_pool_pad(pool_pad.size());
        DevBuf<float> d_sc_mis((size_t) rows * max_blocks), d_sc_ref((size_t) rows * max_blocks);
        d_iq_pad.upload(iq_pad);
        d_iq_al.upload(iq);
        d_pool_deq.upload(pool_deq);
        d_pool_pad.upload(pool_pad);

        q4_qsa_score_f16(d_iq_pad.ptr + 1, d_pool_pad.ptr + 1, d_sc_mis.ptr, max_blocks, max_blocks,
                         idx_heads, idx_dim, idx_block, pos, rows, st);
        q4_qsa_score(d_iq_al.ptr, d_pool_deq.ptr, d_sc_ref.ptr, max_blocks, max_blocks,
                     idx_heads, idx_dim, idx_block, pos, rows, st);
        ck(cudaStreamSynchronize(st), "sync misaligned");
        const auto gm = d_sc_mis.download();
        const auto gr = d_sc_ref.download();
        float max_err = 0.0f;
        for (size_t i = 0; i < gm.size(); ++i) {
            if (std::isinf(gr[i]) && gr[i] < 0.0f) {
                check(std::isinf(gm[i]) && gm[i] < 0.0f, "misaligned fallback causal -INFINITY mismatch");
            } else {
                max_err = std::max(max_err, std::fabs(gm[i] - gr[i]));
            }
        }
        std::printf("[3] q4_qsa_score_f16 misaligned_fallback   : max_err=%.2e\n", max_err);
        check(max_err < 1e-4f, "q4_qsa_score_f16 misaligned scalar fallback diverged from FP32 reference");
    }
}

// 4) Gate 0 Recall@512 accuracy test: realistic Qwen4 geometry (idx_dim=128, idx_heads=4, idx_block=4,
//    max_blocks=16384, top_blocks=512) for both decode (rows=4) and tiled prefill (rows=32).
void test_gate0_recall512(std::mt19937& rng, cudaStream_t st) {
    RefExactScoreGuard ref_exact;
    constexpr int idx_dim = 128;
    constexpr int idx_heads = 4;
    constexpr int idx_block = 4;
    constexpr int max_blocks = 16384;
    constexpr int top_blocks = 512;
    constexpr int sel_cap = top_blocks * idx_block + idx_block;

    auto pool_f32 = rand_rms_norm_rows(max_blocks, idx_dim, rng);
    std::vector<uint16_t> pool_f16(pool_f32.size());
    for (size_t i = 0; i < pool_f32.size(); ++i) pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);

    DevBuf<float> d_pool_f32(pool_f32.size());
    DevBuf<uint16_t> d_pool_f16(pool_f16.size());
    d_pool_f32.upload(pool_f32);
    d_pool_f16.upload(pool_f16);

    for (int rows : {4, 32}) {
        const int64_t pos = (int64_t) max_blocks * idx_block - rows;
        auto iq = rand_rms_norm_rows(rows * idx_heads, idx_dim, rng);
        DevBuf<float> d_iq(iq.size());
        d_iq.upload(iq);

        DevBuf<float> d_sc32((size_t) rows * max_blocks), d_sc16((size_t) rows * max_blocks);
        DevBuf<int32_t> d_sel32((size_t) rows * sel_cap), d_sel16((size_t) rows * sel_cap);
        DevBuf<int32_t> d_cnt32(rows), d_cnt16(rows);

        q4_qsa_score(d_iq.ptr, d_pool_f32.ptr, d_sc32.ptr, max_blocks, max_blocks,
                     idx_heads, idx_dim, idx_block, pos, rows, st);
        q4_qsa_topk(d_sc32.ptr, max_blocks, d_sel32.ptr, sel_cap, d_cnt32.ptr,
                    top_blocks, idx_block, pos, rows, st);

        q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc16.ptr, max_blocks, max_blocks,
                         idx_heads, idx_dim, idx_block, pos, rows, st);
        q4_qsa_topk(d_sc16.ptr, max_blocks, d_sel16.ptr, sel_cap, d_cnt16.ptr,
                    top_blocks, idx_block, pos, rows, st);
        ck(cudaStreamSynchronize(st), "sync gate0");

        const auto sc32 = d_sc32.download();
        const auto sc16 = d_sc16.download();
        const auto sel32 = d_sel32.download();
        const auto sel16 = d_sel16.download();
        const auto cnt32 = d_cnt32.download();
        const auto cnt16 = d_cnt16.download();

        double min_recall = 1.0, sum_recall = 0.0;
        float max_rel_err = 0.0f;
        for (int r = 0; r < rows; ++r) {
            check(cnt32[r] == cnt16[r], "Gate 0: sel_count mismatch between FP32 and FP16 topk");
            const int64_t nv = (pos + r + 1) / idx_block;
            const float* s32 = sc32.data() + (size_t) r * max_blocks;
            const float* s16 = sc16.data() + (size_t) r * max_blocks;
            for (int64_t b = 0; b < nv && b < max_blocks; ++b) {
                const float denom = std::max(std::fabs(s32[b]), 1.0f);
                max_rel_err = std::max(max_rel_err, std::fabs(s16[b] - s32[b]) / denom);
            }
            const int32_t* id32 = sel32.data() + (size_t) r * sel_cap;
            const int32_t* id16 = sel16.data() + (size_t) r * sel_cap;
            const int blk_cells = top_blocks * idx_block;
            std::unordered_set<int32_t> ref_blocks;
            ref_blocks.reserve((size_t) top_blocks * 2u);
            for (int k = 0; k < top_blocks; ++k) ref_blocks.insert(id32[k * idx_block] / idx_block);
            int hits = 0;
            for (int k = 0; k < top_blocks; ++k) {
                if (ref_blocks.count(id16[k * idx_block] / idx_block)) ++hits;
            }
            // Tail cells past top_blocks * idx_block must match identically.
            for (int j = blk_cells; j < cnt32[r]; ++j) {
                check(id32[j] == id16[j], "Gate 0: tail cell mismatch");
            }
            const double rec = (double) hits / (double) top_blocks;
            min_recall = std::min(min_recall, rec);
            sum_recall += rec;
        }
        std::printf("[4] Gate 0 Recall@512 (rows=%2d, 16384 blks): min=%.4f avg=%.4f max_rel_err=%.4e\n",
                    rows, min_recall, sum_recall / (double) rows, max_rel_err);
        check(min_recall >= 0.990, "Gate 0 Recall@512 fell below 0.990");
        check(max_rel_err < 5e-3f, "Gate 0 max relative score error exceeded 5e-3");
    }
}

// 5) Optional --bench mode comparing q4_qsa_score_f16 vs q4_qsa_score at 16K, 64K, 256K tokens.
void run_bench(std::mt19937& rng, cudaStream_t st) {
    constexpr int idx_dim = 128;
    constexpr int idx_heads = 4;
    constexpr int idx_block = 4;
    constexpr int kWarm = 5;
    constexpr int kIter = 20;

    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    std::printf("QSA score microbenchmark (idx_dim=%d, idx_heads=%d, idx_block=%d):\n",
                idx_dim, idx_heads, idx_block);
    std::printf("%-8s %-6s %10s %10s %9s %10s %10s\n",
                "ctx", "rows", "f32_ms", "f16_ms", "speedup", "f32_GB/s", "f16_GB/s");

    for (int ctx_k : {16, 64, 256}) {
        const int max_blocks = (ctx_k * 1024) / idx_block;
        auto pool_f32 = rand_rms_norm_rows(max_blocks, idx_dim, rng);
        std::vector<uint16_t> pool_f16(pool_f32.size());
        for (size_t i = 0; i < pool_f32.size(); ++i) pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);

        DevBuf<float> d_pool_f32(pool_f32.size());
        DevBuf<uint16_t> d_pool_f16(pool_f16.size());
        d_pool_f32.upload(pool_f32);
        d_pool_f16.upload(pool_f16);

        for (int rows : {1, 4, 64}) {
            const int64_t pos = (int64_t) max_blocks * idx_block - rows;
            auto iq = rand_rms_norm_rows(rows * idx_heads, idx_dim, rng);
            DevBuf<float> d_iq(iq.size());
            DevBuf<float> d_sc((size_t) rows * max_blocks);
            d_iq.upload(iq);

            for (int w = 0; w < kWarm; ++w)
                q4_qsa_score(d_iq.ptr, d_pool_f32.ptr, d_sc.ptr, max_blocks, max_blocks,
                             idx_heads, idx_dim, idx_block, pos, rows, st);
            ck(cudaEventRecord(ev0, st), "rec0");
            for (int it = 0; it < kIter; ++it)
                q4_qsa_score(d_iq.ptr, d_pool_f32.ptr, d_sc.ptr, max_blocks, max_blocks,
                             idx_heads, idx_dim, idx_block, pos, rows, st);
            ck(cudaEventRecord(ev1, st), "rec1");
            ck(cudaEventSynchronize(ev1), "sync");
            float ms_f32 = 0.0f;
            ck(cudaEventElapsedTime(&ms_f32, ev0, ev1), "elapsed");
            ms_f32 /= (float) kIter;

            for (int w = 0; w < kWarm; ++w)
                q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc.ptr, max_blocks, max_blocks,
                                 idx_heads, idx_dim, idx_block, pos, rows, st);
            ck(cudaEventRecord(ev0, st), "rec0");
            for (int it = 0; it < kIter; ++it)
                q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc.ptr, max_blocks, max_blocks,
                                 idx_heads, idx_dim, idx_block, pos, rows, st);
            ck(cudaEventRecord(ev1, st), "rec1");
            ck(cudaEventSynchronize(ev1), "sync");
            float ms_f16 = 0.0f;
            ck(cudaEventElapsedTime(&ms_f16, ev0, ev1), "elapsed");
            ms_f16 /= (float) kIter;

            const double bytes_f32 = (double) max_blocks * idx_dim * 4.0 + (double) rows * max_blocks * 4.0;
            const double bytes_f16 = (double) max_blocks * idx_dim * 2.0 + (double) rows * max_blocks * 4.0;
            const double gbs_f32 = (bytes_f32 * 1e-6) / std::max((double) ms_f32, 1e-6);
            const double gbs_f16 = (bytes_f16 * 1e-6) / std::max((double) ms_f16, 1e-6);
            std::printf("%3dK     %-6d %10.4f %10.4f %8.2fx %10.1f %10.1f\n",
                        ctx_k, rows, ms_f32, ms_f16, ms_f32 / std::max(ms_f16, 1e-6f), gbs_f32, gbs_f16);
        }
    }

    ck(cudaEventDestroy(ev0), "destroy0");
    ck(cudaEventDestroy(ev1), "destroy1");
}

}  // namespace

int main(int argc, char** argv) {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("poly_qsa_idx_f16_test: no GPU available, skipping\n");
        return 77;
    }
    ck(cudaSetDevice(0), "setDevice");
    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "streamCreate");

    std::mt19937 rng(0x51A7F16u);
    if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) {
        run_bench(rng, st);
        ck(cudaStreamDestroy(st), "streamDestroy");
        return 0;
    }

    test_idx_store_pool_f16(rng, st);
    test_idx_store_pool_seqs_f16(rng, st);
    test_qsa_score_f16(rng, st);
    test_gate0_recall512(rng, st);

    ck(cudaStreamDestroy(st), "streamDestroy");
    std::printf("ALL poly_qsa_idx_f16_test checks PASSED\n");
    return 0;
}
