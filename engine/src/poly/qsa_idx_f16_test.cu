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

struct TcGuard {
    explicit TcGuard(int mode) { q4_qsa_score_f16_tc_override(mode); }
    ~TcGuard() { q4_qsa_score_f16_tc_override(-1); }
};

bool tc_env_enabled() {
#if !defined(STRATA_GPU_METAL) && !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    const char* v = std::getenv("STRATA_POLY_IDX_POOL_FP16_TC");
    return v && v[0] == '1' && v[1] == '\0';
#else
    return false;
#endif
}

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
//    Runs with TC OFF (and leaves default env untouched when unset to verify default-OFF bit-exactness).
void test_qsa_score_f16(std::mt19937& rng, cudaStream_t st) {
    RefExactScoreGuard ref_exact;
    TcGuard tc_off(tc_env_enabled() ? 0 : -1);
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
    TcGuard tc_off(tc_env_enabled() ? 0 : -1);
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

// 5) Optional --bench mode comparing q4_qsa_score (fp32), q4_qsa_score_f16 SIMT, and q4_qsa_score_f16 TC.
void run_bench(std::mt19937& rng, cudaStream_t st) {
    constexpr int idx_dim = 128;
    constexpr int idx_heads = 4;
    constexpr int idx_block = 4;
    constexpr int kWarm = 5;
    constexpr int kIter = 20;

    cudaEvent_t ev0, ev1;
    ck(cudaEventCreate(&ev0), "ev0");
    ck(cudaEventCreate(&ev1), "ev1");

    auto bench_pair = [&](const float* d_iq, const float* d_pool_f32, const uint16_t* d_pool_f16, float* d_sc,
                          int max_blocks, int64_t pos, int rows,
                          float& ms_f32, float& ms_f16_simt, float& ms_f16_tc) {
        for (int w = 0; w < kWarm; ++w)
            q4_qsa_score(d_iq, d_pool_f32, d_sc, max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, st);
        ck(cudaEventRecord(ev0, st), "rec0");
        for (int it = 0; it < kIter; ++it)
            q4_qsa_score(d_iq, d_pool_f32, d_sc, max_blocks, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, st);
        ck(cudaEventRecord(ev1, st), "rec1");
        ck(cudaEventSynchronize(ev1), "sync");
        ck(cudaEventElapsedTime(&ms_f32, ev0, ev1), "elapsed");
        ms_f32 /= (float) kIter;

        {
            TcGuard g(0);
            for (int w = 0; w < kWarm; ++w)
                q4_qsa_score_f16(d_iq, d_pool_f16, d_sc, max_blocks, max_blocks,
                                 idx_heads, idx_dim, idx_block, pos, rows, st);
            ck(cudaEventRecord(ev0, st), "rec0");
            for (int it = 0; it < kIter; ++it)
                q4_qsa_score_f16(d_iq, d_pool_f16, d_sc, max_blocks, max_blocks,
                                 idx_heads, idx_dim, idx_block, pos, rows, st);
            ck(cudaEventRecord(ev1, st), "rec1");
            ck(cudaEventSynchronize(ev1), "sync");
            ck(cudaEventElapsedTime(&ms_f16_simt, ev0, ev1), "elapsed");
            ms_f16_simt /= (float) kIter;
        }
        {
            TcGuard g(1);
            for (int w = 0; w < kWarm; ++w)
                q4_qsa_score_f16(d_iq, d_pool_f16, d_sc, max_blocks, max_blocks,
                                 idx_heads, idx_dim, idx_block, pos, rows, st);
            ck(cudaEventRecord(ev0, st), "rec0");
            for (int it = 0; it < kIter; ++it)
                q4_qsa_score_f16(d_iq, d_pool_f16, d_sc, max_blocks, max_blocks,
                                 idx_heads, idx_dim, idx_block, pos, rows, st);
            ck(cudaEventRecord(ev1, st), "rec1");
            ck(cudaEventSynchronize(ev1), "sync");
            ck(cudaEventElapsedTime(&ms_f16_tc, ev0, ev1), "elapsed");
            ms_f16_tc /= (float) kIter;
        }
    };

    std::printf("QSA score microbenchmark (idx_dim=%d, idx_heads=%d, idx_block=%d):\n",
                idx_dim, idx_heads, idx_block);
    std::printf("%-8s %-6s %10s %11s %10s %9s %9s %10s %10s\n",
                "ctx", "rows", "fp32_ms", "f16_simt_ms", "f16_tc_ms", "simt/tc", "fp32/tc", "f32_GB/s", "f16_GB/s");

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

            float ms_f32 = 0.0f, ms_f16_simt = 0.0f, ms_f16_tc = 0.0f;
            bench_pair(d_iq.ptr, d_pool_f32.ptr, d_pool_f16.ptr, d_sc.ptr, max_blocks, pos, rows,
                       ms_f32, ms_f16_simt, ms_f16_tc);

            const double bytes_f32 = (double) max_blocks * idx_dim * 4.0 + (double) rows * max_blocks * 4.0;
            const double bytes_f16 = (double) max_blocks * idx_dim * 2.0 + (double) rows * max_blocks * 4.0;
            const double gbs_f32 = (bytes_f32 * 1e-6) / std::max((double) ms_f32, 1e-6);
            const double gbs_f16 = (bytes_f16 * 1e-6) / std::max((double) ms_f16_tc, 1e-6);
            std::printf("%3dK     %-6d %10.4f %11.4f %10.4f %8.2fx %8.2fx %10.1f %10.1f\n",
                        ctx_k, rows, ms_f32, ms_f16_simt, ms_f16_tc,
                        ms_f16_simt / std::max(ms_f16_tc, 1e-6f),
                        ms_f32 / std::max(ms_f16_tc, 1e-6f),
                        gbs_f32, gbs_f16);
        }
    }

    std::printf("\nQSA prefill prompt benchmark (rows=1024, f16_simt vs f16_tc vs fp32):\n");
    std::printf("%-8s %-10s %-6s %10s %11s %10s %9s %9s\n",
                "ctx", "max_blocks", "rows", "fp32_ms", "f16_simt_ms", "f16_tc_ms", "simt/tc", "fp32/tc");
    for (int max_blocks : {8192, 16384}) {
        constexpr int rows = 1024;
        const int ctx_k = (max_blocks * idx_block) / 1024;
        const int64_t pos = (int64_t) max_blocks * idx_block - rows;
        auto pool_f32 = rand_rms_norm_rows(max_blocks, idx_dim, rng);
        std::vector<uint16_t> pool_f16(pool_f32.size());
        for (size_t i = 0; i < pool_f32.size(); ++i) pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);
        auto iq = rand_rms_norm_rows(rows * idx_heads, idx_dim, rng);

        DevBuf<float> d_pool_f32(pool_f32.size()), d_iq(iq.size()), d_sc((size_t) rows * max_blocks);
        DevBuf<uint16_t> d_pool_f16(pool_f16.size());
        d_pool_f32.upload(pool_f32);
        d_pool_f16.upload(pool_f16);
        d_iq.upload(iq);

        float ms_f32 = 0.0f, ms_f16_simt = 0.0f, ms_f16_tc = 0.0f;
        bench_pair(d_iq.ptr, d_pool_f32.ptr, d_pool_f16.ptr, d_sc.ptr, max_blocks, pos, rows,
                   ms_f32, ms_f16_simt, ms_f16_tc);
        std::printf("%3dK     %-10d %-6d %10.4f %11.4f %10.4f %8.2fx %8.2fx\n",
                    ctx_k, max_blocks, rows, ms_f32, ms_f16_simt, ms_f16_tc,
                    ms_f16_simt / std::max(ms_f16_tc, 1e-6f),
                    ms_f32 / std::max(ms_f16_tc, 1e-6f));
    }

    ck(cudaEventDestroy(ev0), "destroy0");
    ck(cudaEventDestroy(ev1), "destroy1");
}

// 6) Opt-in SM80+ Tensor Core FP16 QSA scorer (STRATA_POLY_IDX_POOL_FP16_TC=1):
//    covers rows = 16, 17, 32, 37, 64, 129, 512, non-multiple max_blocks, score_stride > max_blocks padding,
//    exact causal -INFINITY (incl. all-masked & pos=0 boundary), device at != nullptr, misaligned fallback to SIMT,
//    extreme/large idx_q clamping (zero NaN/Inf), accuracy vs dequantized FP32 reference, and Recall@512 >= 99.5%.
void test_qsa_score_f16_tc(std::mt19937& rng, cudaStream_t st) {
    RefExactScoreGuard ref_exact;
    TcGuard tc_on(1);

    struct TcCase {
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
    const TcCase cases[] = {
        {"tc_r16_b137_pad",       16,  137,  144,   540, 4, 128,  4, false},
        {"tc_r16_b67_all_masked", 16,   67,   80,     0, 4, 128, 20, false},
        {"tc_r17_b259_at",        17,  259,  272,   510, 4, 128,  4, true},
        {"tc_r32_b31_tiny",       32,   31,   40,    80, 4, 128,  4, false},
        {"tc_r32_b64_pos0",       32,   64,   72,     0, 4, 128,  4, false},
        {"tc_r37_b197_pad",       37,  197,  208,   600, 4, 128,  4, false},
        {"tc_r64_b517_at_part",   64,  517,  528,   600, 4, 128,  4, true},
        {"tc_r129_b523_pad",     129,  523,  544,  1800, 4, 128,  4, false},
        {"tc_r512_b1031_at",     512, 1031, 1040,  3500, 4, 128,  4, true},
    };

    const uint32_t neg_inf_bits = f32_bits(-std::numeric_limits<float>::infinity());
    const uint32_t pad_bits = f32_bits(777.0f);

    for (const TcCase& tc : cases) {
        auto iq = rand_uniform((size_t) tc.rows * tc.idx_heads * tc.idx_dim, rng, 0.7f);
        auto pool_f32 = rand_uniform((size_t) tc.max_blocks * tc.idx_dim, rng, 0.7f);
        std::vector<uint16_t> pool_f16((size_t) tc.max_blocks * tc.idx_dim);
        std::vector<float> pool_deq((size_t) tc.max_blocks * tc.idx_dim);
        const int64_t nv_max = (tc.pos + tc.rows) / tc.idx_block;
        for (int b = 0; b < tc.max_blocks; ++b) {
            for (int d = 0; d < tc.idx_dim; ++d) {
                const size_t i = (size_t) b * tc.idx_dim + (size_t) d;
                if (b >= nv_max) {
                    // Poison uncommitted blocks with NaN so any OOB/causal read leak fails immediately.
                    pool_f16[i] = 0x7E00u;
                    pool_deq[i] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);
                    pool_deq[i] = strata::quant::fp16_to_fp32(pool_f16[i]);
                }
            }
        }

        const std::vector<float> sentinel((size_t) tc.rows * tc.score_stride, 777.0f);
        DevBuf<float> d_iq(iq.size()), d_pool_deq(pool_deq.size());
        DevBuf<uint16_t> d_pool_f16(pool_f16.size());
        DevBuf<float> d_sc_tc(sentinel.size()), d_sc_ref(sentinel.size());
        DevBuf<long long> d_at(1);
        d_iq.upload(iq);
        d_pool_deq.upload(pool_deq);
        d_pool_f16.upload(pool_f16);
        d_sc_tc.upload(sentinel);
        d_sc_ref.upload(sentinel);
        d_at.upload(std::vector<long long>{(long long) tc.pos});

        const long long* at_p = tc.use_at ? d_at.ptr : nullptr;
        const int64_t call_pos = tc.use_at ? 0 : tc.pos;

        q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_tc.ptr, tc.score_stride, tc.max_blocks,
                         tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p);
        q4_qsa_score(d_iq.ptr, d_pool_deq.ptr, d_sc_ref.ptr, tc.score_stride, tc.max_blocks,
                     tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p);
        ck(cudaStreamSynchronize(st), "sync qsa_score_f16_tc");

        const auto g_tc = d_sc_tc.download();
        const auto r_deq = d_sc_ref.download();

        int pad_mm = 0, causal_mm = 0;
        float max_err_vs_deq = 0.0f;
        for (int t = 0; t < tc.rows; ++t) {
            const int64_t nv = (tc.pos + t + 1) / tc.idx_block;
            for (int b = 0; b < tc.score_stride; ++b) {
                const size_t idx = (size_t) t * tc.score_stride + (size_t) b;
                if (b >= tc.max_blocks) {
                    if (f32_bits(g_tc[idx]) != pad_bits) ++pad_mm;
                    continue;
                }
                if (b >= nv) {
                    if (f32_bits(g_tc[idx]) != neg_inf_bits) ++causal_mm;
                } else {
                    if (!std::isfinite(g_tc[idx]) || !std::isfinite(r_deq[idx])) {
                        ++causal_mm;
                    } else {
                        max_err_vs_deq = std::max(max_err_vs_deq, std::fabs(g_tc[idx] - r_deq[idx]));
                    }
                }
            }
        }
        std::printf("[6] q4_qsa_score_f16_tc %-22s: pad=%d causal=%d err_deq=%.2e\n",
                    tc.name, pad_mm, causal_mm, max_err_vs_deq);
        check(pad_mm == 0, "q4_qsa_score_f16_tc modified score padding past max_blocks");
        check(causal_mm == 0, "q4_qsa_score_f16_tc causal -INFINITY / finite check failed");
        check(max_err_vs_deq < 3e-3f, "q4_qsa_score_f16_tc error vs dequantized FP32 reference exceeded 3e-3");
    }

#if !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_USE_HIP)
    // CUDA Graph capture + replay with dynamic device `at` mutation (zero host syncs during launch).
    {
        constexpr int rows = 16, max_blocks = 137, score_stride = 144, idx_heads = 4, idx_dim = 128, idx_block = 4;
        const int64_t pos_a = 120, pos_b = 480;
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng, 0.7f);
        auto pool_f32 = rand_uniform((size_t) max_blocks * idx_dim, rng, 0.7f);
        std::vector<uint16_t> pool_f16(pool_f32.size());
        for (size_t i = 0; i < pool_f32.size(); ++i) pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);

        const std::vector<float> sentinel((size_t) rows * score_stride, 777.0f);
        DevBuf<float> d_iq(iq.size()), d_sc_graph(sentinel.size()), d_sc_eager(sentinel.size());
        DevBuf<uint16_t> d_pool_f16(pool_f16.size());
        DevBuf<long long> d_at(1);
        d_iq.upload(iq);
        d_pool_f16.upload(pool_f16);
        d_sc_graph.upload(sentinel);
        d_sc_eager.upload(sentinel);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        ck(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal), "tc graph begin");
        q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_graph.ptr, score_stride, max_blocks,
                         idx_heads, idx_dim, idx_block, 0, rows, st, d_at.ptr);
        ck(cudaStreamEndCapture(st, &graph), "tc graph end");
        ck(cudaGraphInstantiateWithFlags(&exec, graph, 0), "tc graph inst");

        int graph_mm = 0, graph_pad_mm = 0;
        for (int64_t p_cur : {pos_a, pos_b}) {
            d_at.upload(std::vector<long long>{(long long) p_cur});
            d_sc_graph.upload(sentinel);
            d_sc_eager.upload(sentinel);
            ck(cudaGraphLaunch(exec, st), "tc graph launch");
            q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_eager.ptr, score_stride, max_blocks,
                             idx_heads, idx_dim, idx_block, 0, rows, st, d_at.ptr);
            ck(cudaStreamSynchronize(st), "tc graph sync");
            const auto gg = d_sc_graph.download();
            const auto ge = d_sc_eager.download();
            for (int t = 0; t < rows; ++t) {
                for (int b = 0; b < score_stride; ++b) {
                    const size_t idx = (size_t) t * score_stride + (size_t) b;
                    if (b >= max_blocks) {
                        if (f32_bits(gg[idx]) != pad_bits) ++graph_pad_mm;
                    } else if (f32_bits(gg[idx]) != f32_bits(ge[idx])) {
                        ++graph_mm;
                    }
                }
            }
        }
        (void) cudaGraphExecDestroy(exec);
        (void) cudaGraphDestroy(graph);
        std::printf("[6] q4_qsa_score_f16_tc cuda_graph_at_replay  : bits_mm=%d pad=%d\n", graph_mm, graph_pad_mm);
        check(graph_mm == 0 && graph_pad_mm == 0, "q4_qsa_score_f16_tc CUDA Graph replay mismatch");
    }
#endif

    // Misaligned pointer fallback to SIMT with TC enabled (both 8B-aligned pool -> SIMT tiled and 2B/4B -> generic).
    {
        constexpr int rows = 32, max_blocks = 73, score_stride = 80, idx_heads = 4, idx_dim = 128, idx_block = 4;
        constexpr int64_t pos = 220;
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng, 0.7f);
        auto pool_f32 = rand_uniform((size_t) max_blocks * idx_dim, rng, 0.7f);
        std::vector<uint16_t> pool_f16(pool_f32.size());
        std::vector<float> pool_deq(pool_f32.size());
        for (size_t i = 0; i < pool_f32.size(); ++i) {
            pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);
            pool_deq[i] = strata::quant::fp16_to_fp32(pool_f16[i]);
        }

        const int q_offs[2] = {0, 1};      // 16B-aligned vs 4B-aligned idx_q
        const int p_offs[2] = {4, 1};      // 8B-aligned (non-16B) vs 2B-aligned idx_pool_f16
        const char* labels[2] = {"misalign_8B_pool", "misalign_2B_pool_4B_q"};
        for (int c = 0; c < 2; ++c) {
            std::vector<float> iq_pad(iq.size() + (size_t) q_offs[c], 0.0f);
            std::copy(iq.begin(), iq.end(), iq_pad.begin() + q_offs[c]);
            std::vector<uint16_t> pool_pad(pool_f16.size() + (size_t) p_offs[c], 0u);
            std::copy(pool_f16.begin(), pool_f16.end(), pool_pad.begin() + p_offs[c]);

            const std::vector<float> sentinel((size_t) rows * score_stride, 777.0f);
            DevBuf<float> d_iq_pad(iq_pad.size()), d_iq_al(iq.size()), d_pool_deq(pool_deq.size());
            DevBuf<uint16_t> d_pool_pad(pool_pad.size());
            DevBuf<float> d_sc_tc_fb(sentinel.size()), d_sc_simt(sentinel.size()), d_sc_ref(sentinel.size());
            d_iq_pad.upload(iq_pad);
            d_iq_al.upload(iq);
            d_pool_deq.upload(pool_deq);
            d_pool_pad.upload(pool_pad);
            d_sc_tc_fb.upload(sentinel);
            d_sc_simt.upload(sentinel);
            d_sc_ref.upload(sentinel);

            q4_qsa_score_f16(d_iq_pad.ptr + q_offs[c], d_pool_pad.ptr + p_offs[c], d_sc_tc_fb.ptr,
                             score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, st);
            {
                TcGuard off(0);
                q4_qsa_score_f16(d_iq_pad.ptr + q_offs[c], d_pool_pad.ptr + p_offs[c], d_sc_simt.ptr,
                                 score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, st);
            }
            q4_qsa_score(d_iq_al.ptr, d_pool_deq.ptr, d_sc_ref.ptr,
                         score_stride, max_blocks, idx_heads, idx_dim, idx_block, pos, rows, st);
            ck(cudaStreamSynchronize(st), "sync tc misaligned fallback");

            const auto g_fb = d_sc_tc_fb.download();
            const auto g_simt = d_sc_simt.download();
            const auto g_ref = d_sc_ref.download();
            int bit_mm = 0, pad_mm = 0;
            float max_err = 0.0f;
            for (int t = 0; t < rows; ++t) {
                for (int b = 0; b < score_stride; ++b) {
                    const size_t idx = (size_t) t * score_stride + (size_t) b;
                    if (b >= max_blocks) {
                        if (f32_bits(g_fb[idx]) != pad_bits) ++pad_mm;
                        continue;
                    }
                    if (f32_bits(g_fb[idx]) != f32_bits(g_simt[idx])) ++bit_mm;
                    if (f32_bits(g_ref[idx]) == neg_inf_bits) {
                        check(f32_bits(g_fb[idx]) == neg_inf_bits, "TC misaligned fallback causal -INFINITY mismatch");
                    } else {
                        max_err = std::max(max_err, std::fabs(g_fb[idx] - g_ref[idx]));
                    }
                }
            }
            std::printf("[6] q4_qsa_score_f16_tc %-22s: vs_simt_bits=%d pad=%d err_deq=%.2e\n",
                        labels[c], bit_mm, pad_mm, max_err);
            check(bit_mm == 0, "q4_qsa_score_f16_tc misaligned pointers did not fall back bit-identically to SIMT");
            check(pad_mm == 0, "q4_qsa_score_f16_tc misaligned fallback modified score padding");
            check(max_err < 1e-4f, "q4_qsa_score_f16_tc misaligned fallback diverged from FP32 reference");
        }
    }

    // Extreme/large idx_q values (>> 65504.0f) paired with zero and max-FP16 keys: must clamp cleanly with 0 NaN/Inf.
    {
        constexpr int rows = 32, max_blocks = 71, score_stride = 80, idx_heads = 4, idx_dim = 128, idx_block = 4;
        constexpr int64_t pos = 220;
        const int64_t nv_max = (pos + rows) / idx_block;

        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng, 0.7f);
        std::vector<float> iq_clamped(iq.size());
        for (int t = 0; t < rows; ++t) {
            for (int h = 0; h < idx_heads; ++h) {
                float* row = iq.data() + ((size_t) t * idx_heads + h) * idx_dim;
                row[0] = 1.0e6f;
                row[1] = -1.0e6f;
                row[2] = 1.0e20f;
                row[3] = -1.0e20f;
                row[4] = 1.0e30f;
                row[5] = -1.0e30f;
                row[64] = (t & 1) ? 2.0e5f : -2.0e5f;
            }
        }
        for (size_t i = 0; i < iq.size(); ++i) {
            iq_clamped[i] = std::max(-65504.0f, std::min(65504.0f, iq[i]));
        }

        auto pool_f32 = rand_uniform((size_t) max_blocks * idx_dim, rng, 0.7f);
        std::vector<uint16_t> pool_f16((size_t) max_blocks * idx_dim);
        std::vector<float> pool_deq((size_t) max_blocks * idx_dim);
        for (int b = 0; b < max_blocks; ++b) {
            for (int d = 0; d < idx_dim; ++d) {
                const size_t i = (size_t) b * idx_dim + (size_t) d;
                if (b >= nv_max) {
                    pool_f16[i] = 0x7E00u;
                    pool_deq[i] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    float v = pool_f32[i];
                    if (b == 0) {
                        v = 0.0f;                                          // 0 * clamped(1e30) must stay 0 (never NaN)
                    } else if (b == 1 && d < 6) {
                        v = (d & 1) ? -65504.0f : 65504.0f;                // max-FP16 * max-FP16 stays finite FP32
                    } else if (d == 0 || d == 2 || d == 4) {
                        v = 0.0f;                                          // zero lanes against extreme +idx_q
                    } else if (d == 1 || d == 3 || d == 5) {
                        v = (b & 1) ? 0.25f : -0.25f;                      // non-cancelling negative/positive products
                    } else if (d == 64) {
                        v = 0.125f;
                    }
                    pool_f16[i] = f32_to_idx_f16_host(v);
                    pool_deq[i] = strata::quant::fp16_to_fp32(pool_f16[i]);
                }
            }
        }

        const std::vector<float> sentinel((size_t) rows * score_stride, 777.0f);
        DevBuf<float> d_iq(iq.size()), d_iq_clamped(iq_clamped.size()), d_pool_deq(pool_deq.size());
        DevBuf<uint16_t> d_pool_f16(pool_f16.size());
        DevBuf<float> d_sc_tc(sentinel.size()), d_sc_simt(sentinel.size()), d_sc_ref(sentinel.size());
        d_iq.upload(iq);
        d_iq_clamped.upload(iq_clamped);
        d_pool_deq.upload(pool_deq);
        d_pool_f16.upload(pool_f16);
        d_sc_tc.upload(sentinel);
        d_sc_simt.upload(sentinel);
        d_sc_ref.upload(sentinel);

        q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_tc.ptr, score_stride, max_blocks,
                         idx_heads, idx_dim, idx_block, pos, rows, st);
        {
            TcGuard off(0);
            q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_simt.ptr, score_stride, max_blocks,
                             idx_heads, idx_dim, idx_block, pos, rows, st);
        }
        q4_qsa_score(d_iq_clamped.ptr, d_pool_deq.ptr, d_sc_ref.ptr, score_stride, max_blocks,
                     idx_heads, idx_dim, idx_block, pos, rows, st);
        ck(cudaStreamSynchronize(st), "sync tc extreme idx_q");

        const auto g_tc = d_sc_tc.download();
        const auto g_simt = d_sc_simt.download();
        const auto r_clamped = d_sc_ref.download();
        int nonfinite = 0, pad_mm = 0, causal_mm = 0, vs_simt_bits = 0;
        float max_rel_vs_clamped = 0.0f;
        for (int t = 0; t < rows; ++t) {
            const int64_t nv = (pos + t + 1) / idx_block;
            for (int b = 0; b < score_stride; ++b) {
                const size_t idx = (size_t) t * score_stride + (size_t) b;
                if (b >= max_blocks) {
                    if (f32_bits(g_tc[idx]) != pad_bits) ++pad_mm;
                    continue;
                }
                if (f32_bits(g_tc[idx]) != f32_bits(g_simt[idx])) ++vs_simt_bits;
                if (b >= nv) {
                    if (f32_bits(g_tc[idx]) != neg_inf_bits) ++causal_mm;
                } else {
                    if (!std::isfinite(g_tc[idx]) || g_tc[idx] < 0.0f) {
                        ++nonfinite;
                    } else {
                        const float denom = std::max(std::fabs(r_clamped[idx]), 1.0f);
                        max_rel_vs_clamped = std::max(max_rel_vs_clamped,
                                                      std::fabs(g_tc[idx] - r_clamped[idx]) / denom);
                    }
                }
            }
        }
        const bool tc_ran = (vs_simt_bits > 0);
        std::printf("[6] q4_qsa_score_f16_tc extreme_idx_q         : tc_ran=%d nonfinite=%d pad=%d causal=%d rel_clamped=%.2e\n",
                    (int) tc_ran, nonfinite, pad_mm, causal_mm, max_rel_vs_clamped);
        check(nonfinite == 0, "q4_qsa_score_f16_tc produced NaN/Inf/negative on extreme idx_q");
        check(pad_mm == 0, "q4_qsa_score_f16_tc extreme_idx_q modified score padding");
        check(causal_mm == 0, "q4_qsa_score_f16_tc extreme_idx_q causal -INFINITY mismatch");
        if (tc_ran) {
            check(max_rel_vs_clamped < 5e-3f,
                  "q4_qsa_score_f16_tc extreme_idx_q diverged from clamped FP32 reference");
        }
    }

    // Recall@512 >= 99.5% vs exact FP32 reference at 64K context (16384 blocks, top_blocks=512).
    {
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

        for (int rows : {32, 64}) {
            const int64_t pos = (int64_t) max_blocks * idx_block - rows;
            auto iq = rand_rms_norm_rows(rows * idx_heads, idx_dim, rng);
            DevBuf<float> d_iq(iq.size());
            d_iq.upload(iq);

            DevBuf<float> d_sc32((size_t) rows * max_blocks), d_sc_tc((size_t) rows * max_blocks);
            DevBuf<int32_t> d_sel32((size_t) rows * sel_cap), d_sel_tc((size_t) rows * sel_cap);
            DevBuf<int32_t> d_cnt32(rows), d_cnt_tc(rows);

            q4_qsa_score(d_iq.ptr, d_pool_f32.ptr, d_sc32.ptr, max_blocks, max_blocks,
                         idx_heads, idx_dim, idx_block, pos, rows, st);
            q4_qsa_topk(d_sc32.ptr, max_blocks, d_sel32.ptr, sel_cap, d_cnt32.ptr,
                        top_blocks, idx_block, pos, rows, st);

            q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_tc.ptr, max_blocks, max_blocks,
                             idx_heads, idx_dim, idx_block, pos, rows, st);
            q4_qsa_topk(d_sc_tc.ptr, max_blocks, d_sel_tc.ptr, sel_cap, d_cnt_tc.ptr,
                        top_blocks, idx_block, pos, rows, st);
            ck(cudaStreamSynchronize(st), "sync tc recall512");

            const auto sc32 = d_sc32.download();
            const auto sc_tc = d_sc_tc.download();
            const auto sel32 = d_sel32.download();
            const auto sel_tc = d_sel_tc.download();
            const auto cnt32 = d_cnt32.download();
            const auto cnt_tc = d_cnt_tc.download();

            double min_recall = 1.0, sum_recall = 0.0;
            float max_rel_err = 0.0f;
            for (int r = 0; r < rows; ++r) {
                check(cnt32[r] == cnt_tc[r], "TC Recall@512: sel_count mismatch vs FP32 topk");
                const int64_t nv = (pos + r + 1) / idx_block;
                const float* s32 = sc32.data() + (size_t) r * max_blocks;
                const float* stc = sc_tc.data() + (size_t) r * max_blocks;
                for (int64_t b = 0; b < nv && b < max_blocks; ++b) {
                    const float denom = std::max(std::fabs(s32[b]), 1.0f);
                    max_rel_err = std::max(max_rel_err, std::fabs(stc[b] - s32[b]) / denom);
                }
                const int32_t* id32 = sel32.data() + (size_t) r * sel_cap;
                const int32_t* idtc = sel_tc.data() + (size_t) r * sel_cap;
                const int blk_cells = top_blocks * idx_block;
                std::unordered_set<int32_t> ref_blocks;
                ref_blocks.reserve((size_t) top_blocks * 2u);
                for (int k = 0; k < top_blocks; ++k) ref_blocks.insert(id32[k * idx_block] / idx_block);
                int hits = 0;
                for (int k = 0; k < top_blocks; ++k) {
                    if (ref_blocks.count(idtc[k * idx_block] / idx_block)) ++hits;
                }
                for (int j = blk_cells; j < cnt32[r]; ++j) {
                    check(id32[j] == idtc[j], "TC Recall@512: tail cell mismatch");
                }
                const double rec = (double) hits / (double) top_blocks;
                min_recall = std::min(min_recall, rec);
                sum_recall += rec;
            }
            const double avg_recall = sum_recall / (double) rows;
            std::printf("[6] TC Recall@512 (rows=%2d, 16384 blks)     : min=%.4f avg=%.4f max_rel_err=%.4e\n",
                        rows, min_recall, avg_recall, max_rel_err);
            check(min_recall >= 0.995, "TC Recall@512 min fell below 0.995");
            check(avg_recall >= 0.995, "TC Recall@512 avg fell below 0.995");
            check(max_rel_err < 5e-3f, "TC Recall@512 max relative score error exceeded 5e-3");
        }
    }
}

#if defined(STRATA_POLY_HAS_KV_COW)
// 7) q4_idx_store_pool_f16 2-segment CoW addressing: large batch, small host batch, small device-at batch,
//    straddling prefix boundary, canary verification, and pure-prefix null suffix pool handling.
void test_idx_store_pool_f16_cow(std::mt19937& rng, cudaStream_t st) {
    constexpr int kRing = 32;
    constexpr int idx_dim = 128;
    constexpr int idx_block = 4;
    constexpr int n_rot = 64;
    constexpr float theta_scale = 0.91f;
    constexpr int sections = 3;
    constexpr float eps = 1e-6f;
    constexpr int pfx_blocks = 5;
    constexpr int r_large = 48;
    constexpr int r_small_host = 11;
    constexpr int r_small_at = 5;
    constexpr int total_rows = r_large + r_small_host + r_small_at;   // 64 -> 16 blocks
    constexpr int max_b = total_rows / idx_block;                       // 16
    constexpr int sfx_b = max_b - pfx_blocks;                           // 11
    constexpr int guard_b = 2;
    constexpr uint16_t kCanary = 0xDEADu;

    auto kraw = rand_uniform((size_t) total_rows * idx_dim, rng, 0.8f);
    auto wn = rand_uniform(idx_dim, rng, 0.25f);
    for (float& x : wn) x += 1.0f;
    std::vector<int32_t> h_axes((size_t) total_rows * 3);
    for (int t = 0; t < total_rows; ++t) {
        h_axes[(size_t) t * 3 + 0] = t / 4;
        h_axes[(size_t) t * 3 + 1] = (t % 7) + 1;
        h_axes[(size_t) t * 3 + 2] = (t % 5) + 2;
    }

    DevBuf<float> d_kraw(kraw.size()), d_wn(wn.size());
    DevBuf<int32_t> d_axes(h_axes.size());
    DevBuf<float> d_ring_ref((size_t) kRing * idx_dim), d_ring_cow((size_t) kRing * idx_dim);
    DevBuf<uint16_t> d_pool_ref((size_t) max_b * idx_dim);
    DevBuf<uint16_t> d_sfx_cow((size_t) (sfx_b + guard_b) * idx_dim);
    DevBuf<long long> d_at(2);
    d_kraw.upload(kraw);
    d_wn.upload(wn);
    d_axes.upload(h_axes);
    d_ring_ref.zero();
    d_ring_cow.zero();
    d_pool_ref.upload(std::vector<uint16_t>(d_pool_ref.count, kCanary));
    d_sfx_cow.upload(std::vector<uint16_t>(d_sfx_cow.count, kCanary));
    d_at.upload(std::vector<long long>{r_large + r_small_host, r_large + r_small_host});

    q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, d_ring_ref.ptr, d_pool_ref.ptr,
                          idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, r_large, eps, st,
                          nullptr, d_axes.ptr, 0);
    q4_idx_store_pool_f16(d_kraw.ptr + (size_t) r_large * idx_dim, d_wn.ptr, d_ring_ref.ptr, d_pool_ref.ptr,
                          idx_dim, idx_block, n_rot, theta_scale, sections, r_large, r_large, r_small_host, eps, st,
                          nullptr, nullptr, 0);
    q4_idx_store_pool_f16(d_kraw.ptr + (size_t) (r_large + r_small_host) * idx_dim, d_wn.ptr, d_ring_ref.ptr,
                          d_pool_ref.ptr, idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, r_small_at, eps, st,
                          d_at.ptr, nullptr, 0);

    q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, d_ring_cow.ptr, d_sfx_cow.ptr,
                          idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, r_large, eps, st,
                          nullptr, d_axes.ptr, pfx_blocks);
    q4_idx_store_pool_f16(d_kraw.ptr + (size_t) r_large * idx_dim, d_wn.ptr, d_ring_cow.ptr, d_sfx_cow.ptr,
                          idx_dim, idx_block, n_rot, theta_scale, sections, r_large, r_large, r_small_host, eps, st,
                          nullptr, nullptr, pfx_blocks);
    q4_idx_store_pool_f16(d_kraw.ptr + (size_t) (r_large + r_small_host) * idx_dim, d_wn.ptr, d_ring_cow.ptr,
                          d_sfx_cow.ptr, idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, r_small_at, eps, st,
                          d_at.ptr, nullptr, pfx_blocks);
    ck(cudaStreamSynchronize(st), "sync store_pool_f16_cow");

    const auto ref = d_pool_ref.download();
    const auto got = d_sfx_cow.download();
    int bit_mm = 0, canary_mm = 0;
    for (size_t i = 0; i < (size_t) sfx_b * idx_dim; ++i) {
        if (got[i] != ref[(size_t) pfx_blocks * idx_dim + i]) ++bit_mm;
    }
    for (size_t i = (size_t) sfx_b * idx_dim; i < got.size(); ++i) {
        if (got[i] != kCanary) ++canary_mm;
    }
    const auto ring_ref = d_ring_ref.download();
    const auto ring_cow = d_ring_cow.download();
    const bool ring_exact = (std::memcmp(ring_ref.data(), ring_cow.data(), ring_ref.size() * sizeof(float)) == 0);

    // Small batch straddling b == pfx_blocks - 1 (skipped) and b == pfx_blocks (written to sfx[0]).
    int straddle_mm = 0, straddle_canary_mm = 0, straddle_ring_mm = 0;
    {
        auto rinit = rand_uniform((size_t) kRing * idx_dim, rng, 0.4f);
        DevBuf<float> dr_ref(rinit.size()), dr_cow(rinit.size());
        dr_ref.upload(rinit);
        dr_cow.upload(rinit);
        DevBuf<uint16_t> dp_ref((size_t) (pfx_blocks + 2) * idx_dim), ds_cow((size_t) 2 * idx_dim);
        dp_ref.upload(std::vector<uint16_t>(dp_ref.count, kCanary));
        ds_cow.upload(std::vector<uint16_t>(ds_cow.count, kCanary));
        q4_idx_store_pool_f16(d_kraw.ptr + (size_t) 16 * idx_dim, d_wn.ptr, dr_ref.ptr, dp_ref.ptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 16, 16, 8, eps, st,
                              nullptr, nullptr, 0);
        q4_idx_store_pool_f16(d_kraw.ptr + (size_t) 16 * idx_dim, d_wn.ptr, dr_cow.ptr, ds_cow.ptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 16, 16, 8, eps, st,
                              nullptr, nullptr, pfx_blocks);
        ck(cudaStreamSynchronize(st), "sync store_pool_f16_cow straddle");
        const auto h_pr = dp_ref.download();
        const auto h_sc = ds_cow.download();
        for (int d = 0; d < idx_dim; ++d) {
            if (h_sc[d] != h_pr[(size_t) pfx_blocks * idx_dim + d]) ++straddle_mm;
            if (h_sc[idx_dim + d] != kCanary) ++straddle_canary_mm;
        }
        const auto rr = dr_ref.download(), rc = dr_cow.download();
        if (std::memcmp(rr.data(), rc.data(), rr.size() * sizeof(float)) != 0) ++straddle_ring_mm;
    }

    // Pure-prefix boundary with idx_pool_f16 == nullptr (host pos + device at + large batch > kRing - idx_block):
    // must succeed & update raw ring.
    int null_pfx_ring_mm = 0;
    {
        DevBuf<float> dr_ref((size_t) kRing * idx_dim), dr_cow((size_t) kRing * idx_dim);
        DevBuf<uint16_t> dp_ref((size_t) 8 * idx_dim);
        DevBuf<long long> d_at_pfx(2);
        dr_ref.zero();
        dr_cow.zero();
        dp_ref.zero();
        d_at_pfx.upload(std::vector<long long>{16, 16});

        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, dr_ref.ptr, dp_ref.ptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 16, eps, st,
                              nullptr, nullptr, 0);
        q4_idx_store_pool_f16(d_kraw.ptr + (size_t) 16 * idx_dim, d_wn.ptr, dr_ref.ptr, dp_ref.ptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 3, eps, st,
                              d_at_pfx.ptr, nullptr, 0);

        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, dr_cow.ptr, nullptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 16, eps, st,
                              nullptr, nullptr, pfx_blocks);
        q4_idx_store_pool_f16(d_kraw.ptr + (size_t) 16 * idx_dim, d_wn.ptr, dr_cow.ptr, nullptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 3, eps, st,
                              d_at_pfx.ptr, nullptr, pfx_blocks);
        ck(cudaStreamSynchronize(st), "sync store_pool_f16_cow pure_pfx");
        auto rr = dr_ref.download(), rc = dr_cow.download();
        if (std::memcmp(rr.data(), rc.data(), rr.size() * sizeof(float)) != 0) ++null_pfx_ring_mm;

        // Large batch (rows=32 > kRing - idx_block=28) strictly inside pfx_blocks=8 with idx_pool_f16 == nullptr.
        dr_ref.zero();
        dr_cow.zero();
        dp_ref.zero();
        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, dr_ref.ptr, dp_ref.ptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 32, eps, st,
                              nullptr, nullptr, 0);
        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, dr_cow.ptr, nullptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 32, eps, st,
                              nullptr, nullptr, 8);
        ck(cudaStreamSynchronize(st), "sync store_pool_f16_cow pure_pfx_large");
        rr = dr_ref.download();
        rc = dr_cow.download();
        if (std::memcmp(rr.data(), rc.data(), rr.size() * sizeof(float)) != 0) ++null_pfx_ring_mm;
    }

    bool threw_null_no_pfx = false, threw_null_past_pfx = false, threw_null_large_past_pfx = false;
    try {
        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, d_ring_cow.ptr, nullptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 4, eps, st,
                              nullptr, nullptr, 0);
    } catch (const std::invalid_argument&) { threw_null_no_pfx = true; }
    try {
        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, d_ring_cow.ptr, nullptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 16, 16, 8, eps, st,
                              nullptr, nullptr, pfx_blocks);
    } catch (const std::invalid_argument&) { threw_null_past_pfx = true; }
    try {
        q4_idx_store_pool_f16(d_kraw.ptr, d_wn.ptr, d_ring_cow.ptr, nullptr,
                              idx_dim, idx_block, n_rot, theta_scale, sections, 0, 0, 36, eps, st,
                              nullptr, nullptr, 8);
    } catch (const std::invalid_argument&) { threw_null_large_past_pfx = true; }

    std::printf("[7] q4_idx_store_pool_f16_cow: bit_mm=%d canary=%d ring_exact=%d straddle=%d/%d/%d null_pfx_ring=%d\n",
                bit_mm, canary_mm, (int) ring_exact, straddle_mm, straddle_canary_mm, straddle_ring_mm,
                null_pfx_ring_mm);
    check(bit_mm == 0 && canary_mm == 0 && ring_exact, "q4_idx_store_pool_f16_cow mismatch vs monolithic");
    check(straddle_mm == 0 && straddle_canary_mm == 0 && straddle_ring_mm == 0,
          "q4_idx_store_pool_f16_cow straddle mismatch");
    check(null_pfx_ring_mm == 0, "q4_idx_store_pool_f16_cow pure-prefix null suffix ring mismatch");
    check(threw_null_no_pfx && threw_null_past_pfx && threw_null_large_past_pfx,
          "q4_idx_store_pool_f16_cow null validation failed");
}

// 8) q4_idx_store_pool_seqs_f16 2-segment CoW addressing: mixed pfx_blocks = {0, 3, 5, 0},
//    contiguous multi-row segments, interleaved single-row segments, and pure-prefix null pool slot.
void test_idx_store_pool_seqs_f16_cow(std::mt19937& rng, cudaStream_t st) {
    constexpr int kRing = 32;
    constexpr int idx_dim = 128;
    constexpr int idx_block = 4;
    constexpr int n_rot = 64;
    constexpr float theta_scale = 0.91f;
    constexpr int sections = 1;
    constexpr float eps = 1e-6f;
    constexpr int n_seqs = 4;
    constexpr int max_b = 16;
    constexpr uint16_t kCanary = 0xDEADu;
    const int32_t seq_pfx[n_seqs] = {0, 3, 5, 0};

    auto wn = rand_uniform(idx_dim, rng, 0.25f);
    for (float& x : wn) x += 1.0f;
    DevBuf<float> d_wn(wn.size());
    d_wn.upload(wn);

    for (int mode = 0; mode < 2; ++mode) {
        std::vector<int> row_seq;
        std::vector<long long> h_at;
        std::vector<int32_t> h_pfx_row;
        if (mode == 0) {
            const int seq_pos0[n_seqs] = {14, 10, 18, 23};
            const int seq_m[n_seqs] = {6, 6, 6, 2};
            for (int si = 0; si < n_seqs; ++si) {
                for (int j = 0; j < seq_m[si]; ++j) {
                    row_seq.push_back(si);
                    h_at.push_back(seq_pos0[si] + j);
                    h_at.push_back(seq_pos0[si] + j);
                    h_pfx_row.push_back(seq_pfx[si]);
                }
            }
        } else {
            const int seq_pos[n_seqs] = {7, 11, 23, 35};
            for (int si = 0; si < n_seqs; ++si) {
                row_seq.push_back(si);
                h_at.push_back(seq_pos[si]);
                h_at.push_back(seq_pos[si]);
                h_pfx_row.push_back(seq_pfx[si]);
            }
        }
        const int rows = (int) row_seq.size();
        auto kraw = rand_uniform((size_t) rows * idx_dim, rng, 0.7f);
        DevBuf<float> d_kraw(kraw.size());
        DevBuf<long long> d_at(h_at.size());
        d_kraw.upload(kraw);
        d_at.upload(h_at);

        DevBuf<float> rings_ref[n_seqs], rings_cow[n_seqs];
        DevBuf<uint16_t> pools_ref[n_seqs], pools_cow[n_seqs];
        const std::vector<uint16_t> pool_init((size_t) max_b * idx_dim, kCanary);
        for (int si = 0; si < n_seqs; ++si) {
            auto rinit = rand_uniform((size_t) kRing * idx_dim, rng, 0.5f);
            rings_ref[si].alloc(rinit.size());
            rings_cow[si].alloc(rinit.size());
            rings_ref[si].upload(rinit);
            rings_cow[si].upload(rinit);
            pools_ref[si].alloc((size_t) max_b * idx_dim);
            pools_cow[si].alloc((size_t) max_b * idx_dim);
            pools_ref[si].upload(pool_init);
            pools_cow[si].upload(pool_init);
        }

        Q4IdxSeqsF16 iseq_ref{}, iseq_cow{};
        for (int r = 0; r < rows; ++r) {
            const int si = row_seq[(size_t) r];
            iseq_ref.raw_ring[r] = rings_ref[si].ptr;
            iseq_ref.pool[r] = pools_ref[si].ptr;
            iseq_cow.raw_ring[r] = rings_cow[si].ptr;
            iseq_cow.pool[r] = pools_cow[si].ptr;
        }

        q4_idx_store_pool_seqs_f16(d_kraw.ptr, d_wn.ptr, iseq_ref, d_at.ptr,
                                   idx_dim, idx_block, n_rot, theta_scale, sections, rows, eps, st, nullptr);
        q4_idx_store_pool_seqs_f16(d_kraw.ptr, d_wn.ptr, iseq_cow, d_at.ptr,
                                   idx_dim, idx_block, n_rot, theta_scale, sections, rows, eps, st, h_pfx_row.data());
        ck(cudaStreamSynchronize(st), "sync store_pool_seqs_f16_cow");

        int bit_mm = 0, canary_mm = 0, ring_mm = 0;
        for (int si = 0; si < n_seqs; ++si) {
            const int pb = seq_pfx[si];
            const auto pref = pools_ref[si].download();
            const auto pcow = pools_cow[si].download();
            const int sfx_n = max_b - pb;
            for (size_t i = 0; i < (size_t) sfx_n * idx_dim; ++i) {
                if (pcow[i] != pref[(size_t) pb * idx_dim + i]) ++bit_mm;
            }
            for (size_t i = (size_t) sfx_n * idx_dim; i < pcow.size(); ++i) {
                if (pcow[i] != kCanary) ++canary_mm;
            }
            const auto rr = rings_ref[si].download(), rc = rings_cow[si].download();
            if (std::memcmp(rr.data(), rc.data(), rr.size() * sizeof(float)) != 0) ++ring_mm;
        }
        std::printf("[8.%d] q4_idx_store_pool_seqs_f16_cow (%s, rows=%d): bit_mm=%d canary=%d ring_mm=%d\n",
                    mode, mode == 0 ? "multi-row-per-seq" : "interleaved", rows, bit_mm, canary_mm, ring_mm);
        check(bit_mm == 0 && canary_mm == 0 && ring_mm == 0, "q4_idx_store_pool_seqs_f16_cow mismatch");
    }

    // Pure-prefix null suffix pool allowed iff pfx_blocks[r] > 0; rejected when pfx_blocks[r] == 0.
    // Use distinct rings for the two non-contiguous positions (11 and 19) so each segment is contiguous.
    {
        auto kraw = rand_uniform((size_t) 2 * idx_dim, rng, 0.7f);
        DevBuf<float> d_kraw(kraw.size());
        DevBuf<float> dr_ref0((size_t) kRing * idx_dim), dr_ref1((size_t) kRing * idx_dim);
        DevBuf<float> dr_cow0((size_t) kRing * idx_dim), dr_cow1((size_t) kRing * idx_dim);
        DevBuf<uint16_t> dp_ref0((size_t) max_b * idx_dim), dp_ref1((size_t) max_b * idx_dim);
        DevBuf<long long> d_at(4);
        d_kraw.upload(kraw);
        dr_ref0.zero(); dr_ref1.zero();
        dr_cow0.zero(); dr_cow1.zero();
        dp_ref0.zero(); dp_ref1.zero();
        d_at.upload(std::vector<long long>{11, 11, 19, 19});

        Q4IdxSeqsF16 iseq_ref{}, iseq_cow{};
        iseq_ref.raw_ring[0] = dr_ref0.ptr; iseq_ref.pool[0] = dp_ref0.ptr;
        iseq_ref.raw_ring[1] = dr_ref1.ptr; iseq_ref.pool[1] = dp_ref1.ptr;
        iseq_cow.raw_ring[0] = dr_cow0.ptr; iseq_cow.pool[0] = nullptr;
        iseq_cow.raw_ring[1] = dr_cow1.ptr; iseq_cow.pool[1] = nullptr;
        const int32_t pb_ok[2] = {5, 5};
        q4_idx_store_pool_seqs_f16(d_kraw.ptr, d_wn.ptr, iseq_ref, d_at.ptr,
                                   idx_dim, idx_block, n_rot, theta_scale, sections, 2, eps, st, nullptr);
        q4_idx_store_pool_seqs_f16(d_kraw.ptr, d_wn.ptr, iseq_cow, d_at.ptr,
                                   idx_dim, idx_block, n_rot, theta_scale, sections, 2, eps, st, pb_ok);
        ck(cudaStreamSynchronize(st), "sync store_pool_seqs_f16_cow null_pfx");
        const auto rr0 = dr_ref0.download(), rc0 = dr_cow0.download();
        const auto rr1 = dr_ref1.download(), rc1 = dr_cow1.download();
        check(std::memcmp(rr0.data(), rc0.data(), rr0.size() * sizeof(float)) == 0 &&
              std::memcmp(rr1.data(), rc1.data(), rr1.size() * sizeof(float)) == 0,
              "q4_idx_store_pool_seqs_f16_cow pure-prefix null pool ring mismatch");

        bool threw_null_no_pfx = false;
        try {
            q4_idx_store_pool_seqs_f16(d_kraw.ptr, d_wn.ptr, iseq_cow, d_at.ptr,
                                       idx_dim, idx_block, n_rot, theta_scale, sections, 2, eps, st, nullptr);
        } catch (const std::invalid_argument&) { threw_null_no_pfx = true; }
        check(threw_null_no_pfx, "q4_idx_store_pool_seqs_f16_cow must reject null pool when pfx_blocks == 0");
    }
}

// 9) q4_qsa_score_f16 2-segment CoW addressing: decode_kernel<true>, tiled_kernel<true>, generic_kernel<true>,
//    TC bypass, pure-prefix null suffix, malformed pfx rejection, misaligned prefix/suffix fallback, causal -INFINITY,
//    and padding guard.
void test_qsa_score_f16_cow(std::mt19937& rng, cudaStream_t st) {
    RefExactScoreGuard ref_exact;
    struct CowScoreCase {
        const char* name;
        int rows;
        int max_blocks;
        int pfx_blocks;
        int score_stride;
        int64_t pos;
        int idx_heads;
        int idx_dim;
        int idx_block;
        bool use_at;
        bool force_tc;
    };
    const CowScoreCase cases[] = {
        {"cow_decode_r1_d128",        1, 137,  64, 144,  540, 4, 128, 4, false, false},
        {"cow_decode_r4_d128_at",     4, 259, 127, 264,  510, 4, 128, 4, true,  false},
        {"cow_decode_r16_d128_tc",   16, 517, 200, 528, 1980, 4, 128, 4, false, true},
        {"cow_tiled_r17_d128",       17, 200,  73, 208,  700, 4, 128, 4, false, false},
        {"cow_tiled_r37_tc_byp",     37, 259, 101, 272,  950, 4, 128, 4, true,  true},
        {"cow_generic_r19_d64",      19, 129,  50, 136,  450, 4,  64, 4, false, false},
        {"cow_pure_pfx_r4_null",      4,  64,  64,  72,  200, 4, 128, 4, false, false},
        {"cow_pure_pfx_r37_tc_null", 37,  80,  80,  88,  280, 4, 128, 4, false, true},
    };
    const uint32_t neg_inf_bits = f32_bits(-std::numeric_limits<float>::infinity());
    const uint32_t pad_bits = f32_bits(777.0f);

    for (const CowScoreCase& tc : cases) {
        TcGuard tc_g(tc.force_tc ? 1 : 0);
        auto iq = rand_uniform((size_t) tc.rows * tc.idx_heads * tc.idx_dim, rng, 0.7f);
        auto pool_f32 = rand_uniform((size_t) tc.max_blocks * tc.idx_dim, rng, 0.7f);
        std::vector<uint16_t> pool_f16((size_t) tc.max_blocks * tc.idx_dim);
        std::vector<float> pool_deq((size_t) tc.max_blocks * tc.idx_dim);
        const int64_t nv_max = (tc.pos + tc.rows) / tc.idx_block;
        for (int b = 0; b < tc.max_blocks; ++b) {
            for (int d = 0; d < tc.idx_dim; ++d) {
                const size_t i = (size_t) b * tc.idx_dim + (size_t) d;
                if (b >= nv_max) {
                    pool_f16[i] = 0x7E00u;
                    pool_deq[i] = std::numeric_limits<float>::quiet_NaN();
                } else {
                    pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);
                    pool_deq[i] = strata::quant::fp16_to_fp32(pool_f16[i]);
                }
            }
        }
        const size_t pfx_elems = (size_t) tc.pfx_blocks * tc.idx_dim;
        const size_t sfx_elems = (size_t) (tc.max_blocks - tc.pfx_blocks) * tc.idx_dim;
        std::vector<uint16_t> pfx_h(pool_f16.begin(), pool_f16.begin() + (ptrdiff_t) pfx_elems);
        std::vector<uint16_t> sfx_h(pool_f16.begin() + (ptrdiff_t) pfx_elems, pool_f16.end());

        const std::vector<float> sentinel((size_t) tc.rows * tc.score_stride, 777.0f);
        DevBuf<float> d_iq(iq.size()), d_pool_deq(pool_deq.size());
        DevBuf<uint16_t> d_pool_f16(pool_f16.size()), d_pfx(pfx_elems), d_sfx(sfx_elems);
        DevBuf<float> d_sc_cow(sentinel.size()), d_sc_cow_gen(sentinel.size()),
                      d_sc_mono(sentinel.size()), d_sc_deq(sentinel.size());
        DevBuf<long long> d_at(1);
        d_iq.upload(iq);
        d_pool_deq.upload(pool_deq);
        d_pool_f16.upload(pool_f16);
        d_pfx.upload(pfx_h);
        if (sfx_elems > 0) d_sfx.upload(sfx_h);
        d_sc_cow.upload(sentinel);
        d_sc_cow_gen.upload(sentinel);
        d_sc_mono.upload(sentinel);
        d_sc_deq.upload(sentinel);
        d_at.upload(std::vector<long long>{(long long) tc.pos});

        const long long* at_p = tc.use_at ? d_at.ptr : nullptr;
        const int64_t call_pos = tc.use_at ? 0 : tc.pos;
        QsaKv2Seg pfx{};
        pfx.idx_pool = d_pfx.ptr;
        pfx.pfx_blocks = tc.pfx_blocks;

        {
            TiledGuard cow_fast(true);
            q4_qsa_score_f16(d_iq.ptr, sfx_elems > 0 ? d_sfx.ptr : nullptr, d_sc_cow.ptr, tc.score_stride,
                             tc.max_blocks, tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p,
                             &pfx, /*uniform_committed=*/false);
        }
        {
            TiledGuard cow_gen(false);
            q4_qsa_score_f16(d_iq.ptr, sfx_elems > 0 ? d_sfx.ptr : nullptr, d_sc_cow_gen.ptr, tc.score_stride,
                             tc.max_blocks, tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p,
                             &pfx, /*uniform_committed=*/false);
        }
        {
            TcGuard mono_tc(0);
            TiledGuard mono_gen(false);
            q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_mono.ptr, tc.score_stride, tc.max_blocks,
                             tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p, nullptr, false);
        }
        q4_qsa_score(d_iq.ptr, d_pool_deq.ptr, d_sc_deq.ptr, tc.score_stride, tc.max_blocks,
                     tc.idx_heads, tc.idx_dim, tc.idx_block, call_pos, tc.rows, st, at_p);
        ck(cudaStreamSynchronize(st), "sync qsa_score_f16_cow");

        const auto gc = d_sc_cow.download();
        const auto gg = d_sc_cow_gen.download();
        const auto gm = d_sc_mono.download();
        const auto gd = d_sc_deq.download();
        int bit_mm = 0, fast_vs_gen_mm = 0, pad_mm = 0, causal_mm = 0;
        float max_err = 0.0f;
        for (int t = 0; t < tc.rows; ++t) {
            const int64_t nv = (tc.pos + t + 1) / tc.idx_block;
            for (int b = 0; b < tc.score_stride; ++b) {
                const size_t idx = (size_t) t * tc.score_stride + (size_t) b;
                if (b >= tc.max_blocks) {
                    if (f32_bits(gc[idx]) != pad_bits || f32_bits(gg[idx]) != pad_bits) ++pad_mm;
                    continue;
                }
                if (f32_bits(gc[idx]) != f32_bits(gg[idx])) ++fast_vs_gen_mm;
                if (f32_bits(gc[idx]) != f32_bits(gm[idx])) ++bit_mm;
                if (b >= nv) {
                    if (f32_bits(gc[idx]) != neg_inf_bits) ++causal_mm;
                } else {
                    if (!std::isfinite(gc[idx]) || !std::isfinite(gd[idx])) ++causal_mm;
                    else max_err = std::max(max_err, std::fabs(gc[idx] - gd[idx]));
                }
            }
        }
        std::printf("[9] q4_qsa_score_f16_cow %-24s: bit_mm=%d fast_vs_gen=%d pad=%d causal=%d err_deq=%.2e\n",
                    tc.name, bit_mm, fast_vs_gen_mm, pad_mm, causal_mm, max_err);
        check(fast_vs_gen_mm == 0, "q4_qsa_score_f16_cow fast/tiled<true> not bit-identical to generic<true>");
        check(bit_mm == 0, "q4_qsa_score_f16_cow not bit-identical to monolithic generic FP16");
        check(pad_mm == 0, "q4_qsa_score_f16_cow modified score padding");
        check(causal_mm == 0, "q4_qsa_score_f16_cow causal -INFINITY / finite check failed");
        check(max_err < 1e-4f, "q4_qsa_score_f16_cow diverged from FP32 dequantized reference");
    }

    // Misaligned prefix and/or suffix pool fallback (rows=4 and rows=19).
    for (int rows : {4, 19}) {
        constexpr int max_blocks = 64, pfx_blocks = 29, score_stride = 72, idx_heads = 4, idx_dim = 128, idx_block = 4;
        const int64_t pos = 200;
        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng, 0.7f);
        auto pool_f32 = rand_uniform((size_t) max_blocks * idx_dim, rng, 0.7f);
        std::vector<uint16_t> pool_f16(pool_f32.size());
        std::vector<float> pool_deq(pool_f32.size());
        for (size_t i = 0; i < pool_f32.size(); ++i) {
            pool_f16[i] = f32_to_idx_f16_host(pool_f32[i]);
            pool_deq[i] = strata::quant::fp16_to_fp32(pool_f16[i]);
        }
        const size_t pfx_elems = (size_t) pfx_blocks * idx_dim;
        const size_t sfx_elems = (size_t) (max_blocks - pfx_blocks) * idx_dim;
        DevBuf<float> d_iq(iq.size()), d_pool_deq(pool_deq.size());
        DevBuf<uint16_t> d_pool_f16(pool_f16.size());
        DevBuf<float> d_sc_mono((size_t) rows * score_stride), d_sc_deq((size_t) rows * score_stride);
        d_iq.upload(iq);
        d_pool_deq.upload(pool_deq);
        d_pool_f16.upload(pool_f16);
        {
            TcGuard mono_tc(0);
            TiledGuard mono_gen(false);
            q4_qsa_score_f16(d_iq.ptr, d_pool_f16.ptr, d_sc_mono.ptr, score_stride, max_blocks,
                             idx_heads, idx_dim, idx_block, pos, rows, st, nullptr, nullptr, false);
        }
        q4_qsa_score(d_iq.ptr, d_pool_deq.ptr, d_sc_deq.ptr, score_stride, max_blocks,
                     idx_heads, idx_dim, idx_block, pos, rows, st, nullptr);

        const int offs[3][2] = {{1, 0}, {0, 1}, {1, 1}};
        for (int c = 0; c < 3; ++c) {
            std::vector<uint16_t> pfx_pad(pfx_elems + (size_t) offs[c][0], 0u);
            std::vector<uint16_t> sfx_pad(sfx_elems + (size_t) offs[c][1], 0u);
            std::copy(pool_f16.begin(), pool_f16.begin() + (ptrdiff_t) pfx_elems, pfx_pad.begin() + offs[c][0]);
            std::copy(pool_f16.begin() + (ptrdiff_t) pfx_elems, pool_f16.end(), sfx_pad.begin() + offs[c][1]);
            DevBuf<uint16_t> d_pfx(pfx_pad.size()), d_sfx(sfx_pad.size());
            DevBuf<float> d_sc_cow((size_t) rows * score_stride);
            d_pfx.upload(pfx_pad);
            d_sfx.upload(sfx_pad);
            d_sc_cow.upload(std::vector<float>(d_sc_cow.count, 777.0f));
            QsaKv2Seg pfx{};
            pfx.idx_pool = d_pfx.ptr + offs[c][0];
            pfx.pfx_blocks = pfx_blocks;
            q4_qsa_score_f16(d_iq.ptr, d_sfx.ptr + offs[c][1], d_sc_cow.ptr, score_stride, max_blocks,
                             idx_heads, idx_dim, idx_block, pos, rows, st, nullptr, &pfx, false);
            ck(cudaStreamSynchronize(st), "sync qsa_score_f16_cow misalign");
            const auto gc = d_sc_cow.download();
            const auto gd = d_sc_deq.download();
            const auto gm = d_sc_mono.download();
            float max_err = 0.0f;
            int bit_mm = 0;
            for (int t = 0; t < rows; ++t) {
                for (int b = 0; b < max_blocks; ++b) {
                    const size_t idx = (size_t) t * score_stride + (size_t) b;
                    if (f32_bits(gd[idx]) == neg_inf_bits) {
                        check(f32_bits(gc[idx]) == neg_inf_bits, "CoW misaligned causal -INFINITY mismatch");
                    } else {
                        max_err = std::max(max_err, std::fabs(gc[idx] - gd[idx]));
                        if (std::fabs(gc[idx] - gm[idx]) > 1e-4f) ++bit_mm;
                    }
                }
            }
            check(max_err < 1e-4f && bit_mm == 0, "q4_qsa_score_f16_cow misaligned fallback diverged");
        }
        std::printf("[9] q4_qsa_score_f16_cow misalign_r%d (pfx/sfx/+1/+1): PASS\n", rows);
    }

    // Null suffix rejected when max_blocks > pfx_blocks, and malformed pfx (pfx_blocks > 0, idx_pool == nullptr) rejected.
    {
        DevBuf<float> d_iq(4 * 128), d_sc(64);
        DevBuf<uint16_t> d_pfx(16 * 128);
        QsaKv2Seg pfx{};
        pfx.idx_pool = d_pfx.ptr;
        pfx.pfx_blocks = 16;
        bool threw = false;
        try {
            q4_qsa_score_f16(d_iq.ptr, nullptr, d_sc.ptr, 32, 32, 4, 128, 4, 60, 1, st, nullptr, &pfx, false);
        } catch (const std::invalid_argument&) { threw = true; }
        check(threw, "q4_qsa_score_f16_cow must reject null suffix when max_blocks > pfx_blocks");

        for (int tc_mode : {0, 1}) {
            TcGuard tc_g(tc_mode);
            QsaKv2Seg bad_pfx{};
            bad_pfx.idx_pool = nullptr;
            bad_pfx.pfx_blocks = 16;
            bool threw_bad_pfx = false;
            try {
                q4_qsa_score_f16(d_iq.ptr, d_pfx.ptr, d_sc.ptr, 32, 32, 4, 128, 4, 60, 1, st, nullptr,
                                 &bad_pfx, false);
            } catch (const std::invalid_argument&) { threw_bad_pfx = true; }
            check(threw_bad_pfx,
                  "q4_qsa_score_f16_cow must reject pfx_blocks > 0 with null pfx->idx_pool");
        }
    }
}
#endif  // STRATA_POLY_HAS_KV_COW

// 10) QsaSegSlot multi-sequence FP16 CoW store & score (q4_idx_store_pool_seg / q4_qsa_score_seg with pool_f16=true):
//     heterogeneous pfx_blocks (0 and >0), p < pfx_len, unaligned pfx_len with b < pfx_blocks, b >= pfx_blocks,
//     nv <= top_blocks skip, host row_map + device d_row_map (row_off = 0 and > 0), misaligned +1 uint16 slot, idx_dim=64.
void test_seg_idx_f16_cow(std::mt19937& rng, cudaStream_t st) {
    RefExactScoreGuard ref_exact;
    constexpr int kRing = 32;
    constexpr int idx_block = 4;
    constexpr int n_rot = 32;
    constexpr float theta_scale = 0.91f;
    constexpr int sections = 1;
    constexpr float eps = 1e-6f;
    constexpr uint16_t kPfxCanary = 0xBEEFu;
    constexpr uint16_t kSfxCanary = 0xDEADu;
    constexpr float kRingCanary = -999.0f;
    const uint32_t neg_inf_bits = f32_bits(-std::numeric_limits<float>::infinity());
    const uint32_t pad_bits = f32_bits(777.0f);

    // Part A: q4_idx_store_pool_seg(..., pool_f16=true) for idx_dim=128 (incl. misaligned slot) and idx_dim=64.
    for (int idx_dim : {128, 64}) {
        auto wn = rand_uniform(idx_dim, rng, 0.25f);
        for (float& x : wn) x += 1.0f;
        DevBuf<float> d_wn(wn.size());
        d_wn.upload(wn);

        // 4 contiguous-position slots:
        //  0: non-CoW (pfx_len=0, pfx_blocks=0), rows p=16..19 -> writes sfx[4]
        //  1: CoW aligned (pfx_len=16, pfx_blocks=4), rows p=15 (skip!), 16..19 -> writes sfx[0]
        //  2: CoW unaligned pfx_len=18, pfx_blocks=5, rows p=17 (skip!), 18 (ring), 19 (b=4<5 skip!), 20..23 -> sfx[0]
        //  3: CoW misaligned +1 uint16 (pfx_len=24, pfx_blocks=6), rows p=24..27 -> writes sfx[0]
        constexpr int n_slots = 4;
        const int64_t sl_pfx_len[n_slots] = {0, 16, 18, 24};
        const int32_t sl_pfx_blk[n_slots] = {0, 4, 5, 6};
        const int sl_mis[n_slots] = {0, 0, 0, 1};
        const std::vector<std::vector<int64_t>> sl_pos = {
            {16, 17, 18, 19},
            {15, 16, 17, 18, 19},
            {17, 18, 19, 20, 21, 22, 23},
            {24, 25, 26, 27},
        };
        const int sl_exp_lb[n_slots] = {4, 0, 0, 0};

        std::vector<long long> h_at;
        QsaSegRowMap h_rm{};
        int total_rows = 0;
        for (int s = 0; s < n_slots; ++s) {
            for (int64_t p : sl_pos[(size_t) s]) {
                h_rm.slot[total_rows++] = (uint8_t) s;
                h_at.push_back(p);
                h_at.push_back(p);
            }
        }
        auto kraw = rand_uniform((size_t) total_rows * idx_dim, rng, 0.7f);
        DevBuf<float> d_kraw(kraw.size());
        DevBuf<long long> d_at(h_at.size());
        d_kraw.upload(kraw);
        d_at.upload(h_at);

        for (int use_drm = 0; use_drm < 2; ++use_drm) {
            DevBuf<float> rings[n_slots], rings_ref[n_slots];
            DevBuf<uint16_t> pfx_bufs[n_slots], sfx_bufs[n_slots], ref_pools[n_slots];
            std::vector<QsaSegSlot> h_slots(n_slots);
            for (int s = 0; s < n_slots; ++s) {
                rings[s].alloc((size_t) kRing * idx_dim);
                rings_ref[s].alloc((size_t) kRing * idx_dim);
                const std::vector<float> r_init((size_t) kRing * idx_dim, kRingCanary);
                rings[s].upload(r_init);
                rings_ref[s].upload(r_init);
                const size_t pfx_e = (size_t) std::max(1, sl_pfx_blk[s]) * idx_dim + (size_t) sl_mis[s];
                const size_t sfx_e = (size_t) 8 * idx_dim + (size_t) sl_mis[s];
                pfx_bufs[s].alloc(pfx_e);
                sfx_bufs[s].alloc(sfx_e);
                ref_pools[s].alloc((size_t) 8 * idx_dim);
                pfx_bufs[s].upload(std::vector<uint16_t>(pfx_e, kPfxCanary));
                sfx_bufs[s].upload(std::vector<uint16_t>(sfx_e, kSfxCanary));
                ref_pools[s].upload(std::vector<uint16_t>(ref_pools[s].count, kSfxCanary));
                h_slots[(size_t) s].idx_raw_ring = rings[s].ptr;
                h_slots[(size_t) s].idx_pool = sfx_bufs[s].ptr + sl_mis[s];
                h_slots[(size_t) s].pfx_idx_pool = sl_pfx_blk[s] > 0 ? (pfx_bufs[s].ptr + sl_mis[s]) : nullptr;
                h_slots[(size_t) s].pfx_len = sl_pfx_len[s];
                h_slots[(size_t) s].pfx_blocks = sl_pfx_blk[s];
            }
            DevBuf<QsaSegSlot> d_slots(n_slots);
            d_slots.upload(h_slots);
            DevBuf<QsaSegRowMap> d_rm(1);
            d_rm.upload(std::vector<QsaSegRowMap>{h_rm});

            q4_idx_store_pool_seg(d_kraw.ptr, d_wn.ptr, d_slots.ptr, use_drm ? QsaSegRowMap{} : h_rm, d_at.ptr,
                                  idx_dim, idx_block, n_rot, theta_scale, sections, total_rows, eps, st,
                                  use_drm ? d_rm.ptr : nullptr, /*pool_f16=*/true);

            // Reference monolithic runs on rows >= pfx_len (pool write skipped when b < pfx_blocks, ring STILL updated).
            int row_cursor = 0;
            for (int s = 0; s < n_slots; ++s) {
                const auto& posv = sl_pos[(size_t) s];
                const int m = (int) posv.size();
                int j = 0;
                while (j < m) {
                    if (posv[(size_t) j] < sl_pfx_len[s]) {
                        ++j;
                        continue;
                    }
                    int k = j + 1;
                    while (k < m && posv[(size_t) k] >= sl_pfx_len[s]) ++k;
                    q4_idx_store_pool_f16(d_kraw.ptr + (size_t) (row_cursor + j) * idx_dim, d_wn.ptr,
                                          rings_ref[s].ptr, ref_pools[s].ptr, idx_dim, idx_block, n_rot, theta_scale,
                                          sections, posv[(size_t) j], posv[(size_t) j], k - j, eps, st);
                    j = k;
                }
                row_cursor += m;
            }
            ck(cudaStreamSynchronize(st), "sync seg_idx_store_f16_cow");

            for (int s = 0; s < n_slots; ++s) {
                const auto hp = pfx_bufs[s].download();
                for (uint16_t v : hp) check(v == kPfxCanary, "seg idx store f16 modified prefix canary");

                const auto hs = sfx_bufs[s].download();
                const auto hr = ref_pools[s].download();
                const int exp_lb = sl_exp_lb[s];
                const int ref_b = sl_pfx_blk[s] + exp_lb;
                for (int b = 0; b < 8; ++b) {
                    for (int d = 0; d < idx_dim; ++d) {
                        const uint16_t got_v = hs[(size_t) sl_mis[s] + (size_t) b * idx_dim + (size_t) d];
                        const uint16_t exp_v = (b == exp_lb)
                            ? hr[(size_t) ref_b * idx_dim + (size_t) d]
                            : kSfxCanary;
                        check(got_v == exp_v, "seg idx store f16 suffix mismatch or canary clobbered");
                    }
                }
                const auto rg_got = rings[s].download();
                const auto rg_ref = rings_ref[s].download();
                check(std::memcmp(rg_got.data(), rg_ref.data(), rg_got.size() * sizeof(float)) == 0,
                      "seg idx store f16 raw ring mismatch (skipped row wrote ring or active row missed)");
            }

            // Follow-up batch check on unaligned pfx_len=18, pfx_blocks=5:
            // Batch 1 submits {17 (skip < pfx_len), 18 (ring), 19 (b=4<5 skip pool, STILL write ring[19])}.
            // Batch 2 submits {20, 21, 22, 23} pooling b=5 into sfx[0]; assert ring[19] != kRingCanary and sfx[0] matches.
            {
                auto kraw2 = rand_uniform((size_t) 7 * idx_dim, rng, 0.7f);
                DevBuf<float> d_kraw2(kraw2.size());
                DevBuf<float> dr_seg((size_t) kRing * idx_dim), dr_ref((size_t) kRing * idx_dim);
                DevBuf<uint16_t> dp_pfx((size_t) 5 * idx_dim), dp_sfx((size_t) 8 * idx_dim),
                                 dp_ref((size_t) 8 * idx_dim);
                d_kraw2.upload(kraw2);
                const std::vector<float> r_init((size_t) kRing * idx_dim, kRingCanary);
                dr_seg.upload(r_init);
                dr_ref.upload(r_init);
                dp_pfx.upload(std::vector<uint16_t>(dp_pfx.count, kPfxCanary));
                dp_sfx.upload(std::vector<uint16_t>(dp_sfx.count, kSfxCanary));
                dp_ref.upload(std::vector<uint16_t>(dp_ref.count, kSfxCanary));

                QsaSegSlot sl2{};
                sl2.idx_raw_ring = dr_seg.ptr;
                sl2.idx_pool = dp_sfx.ptr;
                sl2.pfx_idx_pool = dp_pfx.ptr;
                sl2.pfx_len = 18;
                sl2.pfx_blocks = 5;
                DevBuf<QsaSegSlot> d_sl2(1);
                d_sl2.upload(std::vector<QsaSegSlot>{sl2});

                QsaSegRowMap rm1{}, rm2{};
                std::vector<long long> at1 = {17, 17, 18, 18, 19, 19};
                std::vector<long long> at2 = {20, 20, 21, 21, 22, 22, 23, 23};
                DevBuf<long long> d_at1(at1.size()), d_at2(at2.size());
                d_at1.upload(at1);
                d_at2.upload(at2);
                DevBuf<QsaSegRowMap> d_rm1(1), d_rm2(1);
                d_rm1.upload(std::vector<QsaSegRowMap>{rm1});
                d_rm2.upload(std::vector<QsaSegRowMap>{rm2});

                q4_idx_store_pool_seg(d_kraw2.ptr, d_wn.ptr, d_sl2.ptr, use_drm ? QsaSegRowMap{} : rm1, d_at1.ptr,
                                      idx_dim, idx_block, n_rot, theta_scale, sections, 3, eps, st,
                                      use_drm ? d_rm1.ptr : nullptr, /*pool_f16=*/true);
                ck(cudaStreamSynchronize(st), "sync seg_idx_store_f16 follow-up b1");
                const auto r1_got = dr_seg.download();
                for (int d = 0; d < idx_dim; ++d) {
                    check(r1_got[(size_t) 17 * idx_dim + (size_t) d] == kRingCanary,
                          "seg idx store f16 p=17 < pfx_len must not write ring[17]");
                    check(f32_bits(r1_got[(size_t) 19 * idx_dim + (size_t) d]) ==
                          f32_bits(kraw2[(size_t) 2 * idx_dim + (size_t) d]),
                          "seg idx store f16 p=19 >= pfx_len (b<pfx_blocks) must update ring[19]");
                }
                const auto sfx1 = dp_sfx.download();
                for (uint16_t v : sfx1) check(v == kSfxCanary, "seg idx store f16 batch1 must not write suffix");

                q4_idx_store_pool_seg(d_kraw2.ptr + (size_t) 3 * idx_dim, d_wn.ptr, d_sl2.ptr,
                                      use_drm ? QsaSegRowMap{} : rm2, d_at2.ptr,
                                      idx_dim, idx_block, n_rot, theta_scale, sections, 4, eps, st,
                                      use_drm ? d_rm2.ptr : nullptr, /*pool_f16=*/true);
                q4_idx_store_pool_f16(d_kraw2.ptr + (size_t) idx_dim, d_wn.ptr, dr_ref.ptr, dp_ref.ptr,
                                      idx_dim, idx_block, n_rot, theta_scale, sections, 18, 18, 6, eps, st);
                ck(cudaStreamSynchronize(st), "sync seg_idx_store_f16 follow-up b2");
                const auto pfx2 = dp_pfx.download();
                for (uint16_t v : pfx2) check(v == kPfxCanary, "seg idx store f16 follow-up modified prefix");
                const auto sfx2 = dp_sfx.download();
                const auto ref2 = dp_ref.download();
                for (int b = 0; b < 8; ++b) {
                    for (int d = 0; d < idx_dim; ++d) {
                        const uint16_t gv = sfx2[(size_t) b * idx_dim + (size_t) d];
                        const uint16_t ev = (b == 0) ? ref2[(size_t) 5 * idx_dim + (size_t) d] : kSfxCanary;
                        check(gv == ev, "seg idx store f16 follow-up b=5 mismatch or canary clobbered");
                    }
                }
                const auto r2_got = dr_seg.download();
                const auto r2_ref = dr_ref.download();
                check(std::memcmp(r2_got.data(), r2_ref.data(), r2_got.size() * sizeof(float)) == 0,
                      "seg idx store f16 follow-up raw ring mismatch");
            }
            std::printf("[10.A] q4_idx_store_pool_seg(f16) dim=%d drm=%d: PASS\n", idx_dim, use_drm);
        }
    }

    // Part B: q4_qsa_score_seg(..., pool_f16=true) for idx_dim=128 (incl. misaligned +1 uint16 slot) and idx_dim=64.
    for (int idx_dim : {128, 64}) {
        constexpr int n_slots = 5;
        constexpr int max_blocks = 40;
        constexpr int score_stride = 48;
        constexpr int top_blocks = 4;
        constexpr int idx_heads = 4;
        const int32_t sl_pfx_blk[n_slots] = {0, 12, 20, 8, 0};
        const int sl_mis[n_slots] = {0, 0, 0, 1, 0};

        // 6 rows covering all branches: non-CoW, CoW, CoW, misaligned CoW, short (nv <= top_blocks), pure-pfx CoW.
        constexpr int rows = 6;
        const uint8_t row_sid[rows] = {0, 1, 2, 3, 4, 1};
        const int64_t row_pos[rows] = {143, 127, 100, 155, 15, 35};   // nv = {36, 32, 25, 39, 4(skip), 9(<=12 pfx)}

        auto iq = rand_uniform((size_t) rows * idx_heads * idx_dim, rng, 0.7f);
        DevBuf<float> d_iq(iq.size());
        d_iq.upload(iq);
        std::vector<long long> h_at;
        QsaSegRowMap h_rm{};
        for (int t = 0; t < rows; ++t) {
            h_rm.slot[t] = row_sid[t];
            h_at.push_back(row_pos[t]);
            h_at.push_back(row_pos[t]);
        }
        DevBuf<long long> d_at(h_at.size());
        d_at.upload(h_at);

        std::vector<std::vector<uint16_t>> full_pools(n_slots);
        DevBuf<uint16_t> d_full[n_slots], d_pfx[n_slots], d_sfx[n_slots];
        std::vector<QsaSegSlot> h_slots(n_slots);
        for (int s = 0; s < n_slots; ++s) {
            int64_t max_nv = 0;
            for (int t = 0; t < rows; ++t)
                if (row_sid[t] == s) max_nv = std::max(max_nv, (row_pos[t] + 1) / idx_block);
            auto pf32 = rand_uniform((size_t) max_blocks * idx_dim, rng, 0.7f);
            full_pools[(size_t) s].resize(pf32.size());
            for (int b = 0; b < max_blocks; ++b) {
                for (int d = 0; d < idx_dim; ++d) {
                    const size_t i = (size_t) b * idx_dim + (size_t) d;
                    full_pools[(size_t) s][i] = (b >= max_nv) ? 0x7E00u : f32_to_idx_f16_host(pf32[i]);
                }
            }
            const int pb = sl_pfx_blk[s];
            const size_t pfx_e = (size_t) pb * idx_dim;
            const size_t sfx_e = (size_t) (max_blocks - pb) * idx_dim;
            d_full[s].alloc(full_pools[(size_t) s].size());
            d_full[s].upload(full_pools[(size_t) s]);
            if (pb > 0) {
                std::vector<uint16_t> ph(pfx_e + (size_t) sl_mis[s], 0u);
                std::copy(full_pools[(size_t) s].begin(), full_pools[(size_t) s].begin() + (ptrdiff_t) pfx_e,
                          ph.begin() + sl_mis[s]);
                d_pfx[s].alloc(ph.size());
                d_pfx[s].upload(ph);
                h_slots[(size_t) s].pfx_idx_pool = d_pfx[s].ptr + sl_mis[s];
            }
            std::vector<uint16_t> sh(sfx_e + (size_t) sl_mis[s], 0u);
            std::copy(full_pools[(size_t) s].begin() + (ptrdiff_t) pfx_e, full_pools[(size_t) s].end(),
                      sh.begin() + sl_mis[s]);
            d_sfx[s].alloc(sh.size());
            d_sfx[s].upload(sh);
            h_slots[(size_t) s].idx_pool = d_sfx[s].ptr + sl_mis[s];
            h_slots[(size_t) s].pfx_blocks = pb;
        }
        DevBuf<QsaSegSlot> d_slots(n_slots);
        d_slots.upload(h_slots);
        DevBuf<QsaSegRowMap> d_rm(1);
        d_rm.upload(std::vector<QsaSegRowMap>{h_rm});

        const std::vector<float> sentinel((size_t) rows * score_stride, 777.0f);
        DevBuf<float> d_sc_host(sentinel.size()), d_sc_dev(sentinel.size()), d_sc_ref(score_stride);
        d_sc_host.upload(sentinel);
        d_sc_dev.upload(sentinel);

        // Host row_map across all 6 rows.
        q4_qsa_score_seg(d_iq.ptr, d_slots.ptr, h_rm, d_at.ptr, d_sc_host.ptr,
                         score_stride, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, rows, st,
                         nullptr, 0, /*pool_f16=*/true);
        // Device d_row_map chunked into [0..2] (row_off=0) and [3..5] (row_off=3).
        q4_qsa_score_seg(d_iq.ptr, d_slots.ptr, QsaSegRowMap{}, d_at.ptr, d_sc_dev.ptr,
                         score_stride, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, 3, st,
                         d_rm.ptr, 0, /*pool_f16=*/true);
        q4_qsa_score_seg(d_iq.ptr + (size_t) 3 * idx_heads * idx_dim, d_slots.ptr, QsaSegRowMap{},
                         d_at.ptr + 6, d_sc_dev.ptr + (size_t) 3 * score_stride,
                         score_stride, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, 3, st,
                         d_rm.ptr, 3, /*pool_f16=*/true);
        ck(cudaStreamSynchronize(st), "sync seg_qsa_score_f16_cow");

        const auto g_host = d_sc_host.download();
        const auto g_dev = d_sc_dev.download();
        check(std::memcmp(g_host.data(), g_dev.data(), g_host.size() * sizeof(float)) == 0,
              "seg qsa score f16 host row_map vs chunked d_row_map mismatch");

        for (int t = 0; t < rows; ++t) {
            const int s = row_sid[t];
            const int64_t nv = (row_pos[t] + 1) / idx_block;
            if (nv <= top_blocks) {
                for (int b = 0; b < score_stride; ++b)
                    check(f32_bits(g_host[(size_t) t * score_stride + (size_t) b]) == pad_bits,
                          "seg qsa score f16 touched skipped short row");
                continue;
            }
            {
                TcGuard mono_tc(0);
                TiledGuard mono_gen(false);
                q4_qsa_score_f16(d_iq.ptr + (size_t) t * idx_heads * idx_dim, d_full[s].ptr, d_sc_ref.ptr,
                                 score_stride, max_blocks, idx_heads, idx_dim, idx_block, row_pos[t], 1, st);
            }
            ck(cudaStreamSynchronize(st), "sync seg score ref");
            const auto gr = d_sc_ref.download();
            for (int b = 0; b < score_stride; ++b) {
                const uint32_t gb = f32_bits(g_host[(size_t) t * score_stride + (size_t) b]);
                if (b >= max_blocks) {
                    check(gb == pad_bits, "seg qsa score f16 modified padding");
                } else if (b >= nv) {
                    check(gb == neg_inf_bits, "seg qsa score f16 causal -INFINITY mismatch");
                } else if (!sl_mis[s]) {
                    check(gb == f32_bits(gr[(size_t) b]), "seg qsa score f16 not bit-exact vs monolithic");
                } else {
                    const float diff = std::fabs(g_host[(size_t) t * score_stride + (size_t) b] - gr[(size_t) b]);
                    check(diff < 1e-4f, "seg qsa score f16 misaligned slot diverged vs monolithic");
                }
            }
        }
        std::printf("[10.B] q4_qsa_score_seg(f16) dim=%d (host+drm row_off=0/3+misalign+skip+pure_pfx): PASS\n",
                    idx_dim);
    }

    // Validation checks on pool_f16=true.
    {
        DevBuf<float> d_dummy(128), d_sc(64);
        DevBuf<QsaSegSlot> d_slots(1);
        DevBuf<QsaSegRowMap> d_rm(1);
        DevBuf<long long> d_at(2);
        bool t_bad_dim = false, t_bad_blk = false, t_null_kraw = false;
        bool t_bad_stride = false, t_bad_off = false, t_null_sc = false;
        try {
            q4_idx_store_pool_seg(d_dummy.ptr, d_dummy.ptr, d_slots.ptr, QsaSegRowMap{}, d_at.ptr,
                                  48, idx_block, 16, theta_scale, 1, 1, eps, st, nullptr, true);
        } catch (const std::invalid_argument&) { t_bad_dim = true; }
        try {
            q4_idx_store_pool_seg(d_dummy.ptr, d_dummy.ptr, d_slots.ptr, QsaSegRowMap{}, d_at.ptr,
                                  64, kRing, 16, theta_scale, 1, 1, eps, st, nullptr, true);
        } catch (const std::invalid_argument&) { t_bad_blk = true; }
        try {
            q4_idx_store_pool_seg(nullptr, d_dummy.ptr, d_slots.ptr, QsaSegRowMap{}, d_at.ptr,
                                  64, idx_block, 16, theta_scale, 1, 1, eps, st, nullptr, true);
        } catch (const std::invalid_argument&) { t_null_kraw = true; }
        try {
            q4_qsa_score_seg(d_dummy.ptr, d_slots.ptr, QsaSegRowMap{}, d_at.ptr, d_sc.ptr,
                             16, 32, 4, 4, 64, idx_block, 1, st, nullptr, 0, true);
        } catch (const std::invalid_argument&) { t_bad_stride = true; }
        try {
            q4_qsa_score_seg(d_dummy.ptr, d_slots.ptr, QsaSegRowMap{}, d_at.ptr, d_sc.ptr,
                             32, 32, 4, 4, 64, idx_block, 1, st, d_rm.ptr, kQsaSegMaxRows, true);
        } catch (const std::invalid_argument&) { t_bad_off = true; }
        try {
            q4_qsa_score_seg(d_dummy.ptr, d_slots.ptr, QsaSegRowMap{}, d_at.ptr, nullptr,
                             32, 32, 4, 4, 64, idx_block, 1, st, nullptr, 0, true);
        } catch (const std::invalid_argument&) { t_null_sc = true; }
        check(t_bad_dim && t_bad_blk && t_null_kraw && t_bad_stride && t_bad_off && t_null_sc,
              "seg idx f16 validation checks failed");
    }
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
    test_qsa_score_f16_tc(rng, st);
#if defined(STRATA_POLY_HAS_KV_COW)
    test_idx_store_pool_f16_cow(rng, st);
    test_idx_store_pool_seqs_f16_cow(rng, st);
    test_qsa_score_f16_cow(rng, st);
#endif
    test_seg_idx_f16_cow(rng, st);

    ck(cudaStreamDestroy(st), "streamDestroy");
    std::printf("ALL poly_qsa_idx_f16_test checks PASSED\n");
    return 0;
}
