// src/poly/qsa_topk_v2_test.cu - Unit tests, bit-exact parity, CUDA Graph replay, and --bench
// for opt-in STRATA_POLY_QSA_TOPK_V2 (single-launch 1024-thread 11-bit radix q4_qsa_topk_seg v2).
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#include "cuda_hw_topo.hpp"
#include "cuda_sm120_decode_opt_policy.hpp"
#include "qsa_topk_split_cuda.hpp"
#include "qwen4_kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

constexpr int kTopBlocks = 512;
constexpr int kIdxBlock = 4;
constexpr int kLayers = 10;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        std::exit(1);
    }
}

struct TopkV2Guard {
    explicit TopkV2Guard(int mode) { q4_qsa_topk_v2_override(mode); }
    ~TopkV2Guard() { q4_qsa_topk_v2_override(-1); }
};

enum class DistKind {
    ClusteredPos,
    AllEq1,
    AllEqZeroPM,
    AllEqNegTiny,
    TwoValTie,
    NegAndNegInf,
    SingleTopLast,
    Ascending,
    ReverseSorted,
    ExactBin512,
    Exact511Plus1,
    Pass1EarlyExit,
    SubnormNegNanPosInf,
    COUNT
};

const char* dist_name(DistKind d) {
    switch (d) {
        case DistKind::ClusteredPos:        return "clustered_pos";
        case DistKind::AllEq1:              return "all_eq_1";
        case DistKind::AllEqZeroPM:         return "all_eq_pm0";
        case DistKind::AllEqNegTiny:        return "all_eq_neg_tiny";
        case DistKind::TwoValTie:           return "two_val_tie";
        case DistKind::NegAndNegInf:        return "neg_and_neginf";
        case DistKind::SingleTopLast:       return "single_top_last";
        case DistKind::Ascending:           return "ascending";
        case DistKind::ReverseSorted:       return "reverse_sorted";
        case DistKind::ExactBin512:         return "exact_bin_512";
        case DistKind::Exact511Plus1:       return "exact_511_plus_1";
        case DistKind::Pass1EarlyExit:      return "pass1_early_exit";
        case DistKind::SubnormNegNanPosInf: return "subnorm_negnan_posinf";
        default:                            return "unknown";
    }
}

void fill_scores(std::vector<float>& buf, int rows, int stride,
                 const std::vector<int>& nvs, DistKind dist, int top_blocks, uint32_t seed) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> u_pos(10.0f, 25.0f);
    std::uniform_real_distribution<float> u_neg(-50.0f, -0.01f);
    std::uniform_int_distribution<int> coin(0, 1);
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    std::fill(buf.begin(), buf.end(), 0.0f);
    for (int qi = 0; qi < rows; ++qi) {
        float* row = buf.data() + (size_t) qi * (size_t) stride;
        const int nv = nvs[qi];
        if (nv <= 0) continue;
        switch (dist) {
            case DistKind::ClusteredPos:
                for (int b = 0; b < nv; ++b) row[b] = u_pos(rng);
                break;
            case DistKind::AllEq1:
                for (int b = 0; b < nv; ++b) row[b] = 1.0f;
                break;
            case DistKind::AllEqZeroPM:
                for (int b = 0; b < nv; ++b) row[b] = coin(rng) ? 0.0f : -0.0f;
                break;
            case DistKind::AllEqNegTiny:
                for (int b = 0; b < nv; ++b) row[b] = -1e-20f;
                break;
            case DistKind::TwoValTie:
                for (int b = 0; b < nv; ++b) row[b] = (b < nv / 2) ? 5.0f : 5.000001f;
                std::shuffle(row, row + nv, rng);
                break;
            case DistKind::NegAndNegInf: {
                const int masked_start = std::max(0, nv - std::max(1, nv / 3));
                for (int b = 0; b < masked_start; ++b) row[b] = u_neg(rng);
                for (int b = masked_start; b < nv; ++b) row[b] = (b % 17 == 0) ? qnan : neg_inf;
                break;
            }
            case DistKind::SingleTopLast:
                for (int b = 0; b < nv; ++b) row[b] = 2.0f;
                row[nv - 1] = 100.0f;
                break;
            case DistKind::Ascending:
                for (int b = 0; b < nv; ++b) row[b] = 0.001f * (float) b;
                break;
            case DistKind::ReverseSorted:
                for (int b = 0; b < nv; ++b) row[b] = 0.001f * (float) (nv - 1 - b);
                break;
            case DistKind::ExactBin512: {
                for (int b = 0; b < nv; ++b) row[b] = 1.0f;
                const int n_hi = std::min(nv, top_blocks);
                for (int i = 0; i < n_hi; ++i) {
                    const int idx = (int) (((long long) i * nv) / n_hi);
                    row[idx] = 64.0f;
                }
                break;
            }
            case DistKind::Exact511Plus1: {
                for (int b = 0; b < nv; ++b) row[b] = 1.0f;
                const int n_hi = std::min(nv, std::max(0, top_blocks - 1));
                for (int i = 0; i < n_hi; ++i) row[i] = 64.0f;
                if (top_blocks > 0 && nv > top_blocks - 1) row[nv - 1] = 32.0f;
                break;
            }
            case DistKind::Pass1EarlyExit: {
                // All nv elements share top-11 bits (0x600, base float 2.0f = bits 0x40000000u).
                // Exactly top_blocks elements set mid-11 bit 0 (keys 0xc0000400..0xc00007ff) with mixed low-10 bits,
                // so Pass 0 cannot exit (excl0 + cnt0 = nv > top_blocks) and Pass 1 exits via excl1 + cnt1 == top_blocks.
                constexpr uint32_t kBaseBits = 0x40000000u;
                float base_val = 0.0f;
                std::memcpy(&base_val, &kBaseBits, sizeof(base_val));
                for (int b = 0; b < nv; ++b) row[b] = base_val;
                const int n_hi = std::min(nv, std::max(0, top_blocks));
                for (int i = 0; i < n_hi; ++i) {
                    const int idx = (int) (((long long) i * nv) / n_hi);
                    const uint32_t bits = kBaseBits | (1u << 10) | (uint32_t) (i & 1023u);
                    std::memcpy(&row[idx], &bits, sizeof(bits));
                }
                break;
            }
            case DistKind::SubnormNegNanPosInf: {
                static constexpr uint32_t kSpecialBits[] = {
                    0x80000001u,  // -min subnormal
                    0x80000002u,  // negative subnormal
                    0x807fffffu,  // -max subnormal
                    0x00000001u,  // +min subnormal
                    0x007fffffu,  // +max subnormal
                    0x80000000u,  // -0.0f
                    0x00000000u,  // +0.0f
                    0xffc00001u,  // -qNaN
                    0xffffffffu,  // -qNaN (all ones)
                    0x7fc00001u,  // +qNaN
                    0xff800000u,  // -INF
                    0x7f800000u,  // +INF
                    0x8237f430u,  // -1e-37f (tiny finite negative)
                    0xbf800000u,  // -1.0f
                };
                constexpr int kNumSpecial = (int) (sizeof(kSpecialBits) / sizeof(kSpecialBits[0]));
                std::uniform_int_distribution<int> pick(0, kNumSpecial - 1);
                for (int b = 0; b < nv; ++b) {
                    const uint32_t bits = kSpecialBits[(b < kNumSpecial) ? b : pick(rng)];
                    std::memcpy(&row[b], &bits, sizeof(bits));
                }
                std::shuffle(row, row + nv, rng);
                break;
            }
            default:
                break;
        }
    }
}

void test_env_and_defaults() {
    const char* falsy[] = {
        nullptr, "", "0", "2", "-1", "false", "FALSE", "off", "OFF", "no", "NO",
        " 1", "1 ", "01", "10", "true ", " true", "yes1", "onx", "auto"
    };
    for (const char* s : falsy) check(!parse_qsa_topk_v2_env(s), "parse_qsa_topk_v2_env falsy");

    const char* truthy[] = {
        "1", "true", "TRUE", "True", "TrUe", "on", "ON", "On", "oN", "yes", "YES", "Yes", "yEs"
    };
    for (const char* s : truthy) check(parse_qsa_topk_v2_env(s), "parse_qsa_topk_v2_env truthy");

    if (!std::getenv("STRATA_POLY_QSA_TOPK_V2")) {
        check(!qsa_topk_v2_enabled(), "STRATA_POLY_QSA_TOPK_V2 must default OFF when unset");
    }
    {
        TopkV2Guard g(0);
        check(!qsa_topk_v2_enabled(), "override(0) must disable v2");
    }
    {
        TopkV2Guard g(1);
        check(qsa_topk_v2_enabled(), "override(1) must enable v2");
    }
    if (!std::getenv("STRATA_POLY_QSA_TOPK_V2")) {
        check(!qsa_topk_v2_enabled(), "override(-1) must restore default OFF");
    }

    // Live active_cuda_tier_defaults() promotion and env override rollback (zero stale static caching).
    {
        auto set_env_local = [](const char* k, const char* v) {
#if defined(_WIN32)
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        const char* prev_raw = std::getenv("STRATA_POLY_QSA_TOPK_V2");
        const bool had_prev = (prev_raw != nullptr);
        const std::string prev = had_prev ? std::string(prev_raw) : std::string();

        set_env_local("STRATA_POLY_QSA_TOPK_V2", nullptr);
        cuda_detail::CudaTierDefaults d{};
        d.cuda_qsa_topk_v2 = true;
        cuda_detail::set_active_cuda_tier_defaults(d);
        check(qsa_topk_v2_enabled(), "tier default cuda_qsa_topk_v2=true must enable v2 when env is unset");
        set_env_local("STRATA_POLY_QSA_TOPK_V2", "0");
        check(!qsa_topk_v2_enabled(), "live STRATA_POLY_QSA_TOPK_V2=0 must override tier default ON");
        set_env_local("STRATA_POLY_QSA_TOPK_V2", "false");
        check(!qsa_topk_v2_enabled(), "live STRATA_POLY_QSA_TOPK_V2=false must override tier default ON");
        set_env_local("STRATA_POLY_QSA_TOPK_V2", nullptr);
        check(qsa_topk_v2_enabled(), "unsetting STRATA_POLY_QSA_TOPK_V2 must restore tier default ON");
        {
            TopkV2Guard g(0);
            check(!qsa_topk_v2_enabled(), "override(0) must disable v2 even when tier default is ON");
        }
        check(qsa_topk_v2_enabled(), "override(-1) must restore tier default ON");
        cuda_detail::reset_active_cuda_tier_defaults();
        check(!qsa_topk_v2_enabled(), "reset_active_cuda_tier_defaults() must restore default OFF");
        set_env_local("STRATA_POLY_QSA_TOPK_V2", "1");
        check(qsa_topk_v2_enabled(), "live STRATA_POLY_QSA_TOPK_V2=1 must enable v2 on baseline tier");

        if (had_prev) set_env_local("STRATA_POLY_QSA_TOPK_V2", prev.c_str());
        else set_env_local("STRATA_POLY_QSA_TOPK_V2", nullptr);
    }
    std::printf("  PASS env parsing & default/tier checks\n");
}

void test_invalid_arg_fallbacks(cudaStream_t stream) {
    float* d_sc = nullptr;
    int32_t* d_ids = nullptr;
    int32_t* d_cnt = nullptr;
    long long* d_at = nullptr;
    ck(cudaMalloc(&d_sc, 16 * sizeof(float)), "malloc sc");
    ck(cudaMalloc(&d_ids, 16 * sizeof(int32_t)), "malloc ids");
    ck(cudaMalloc(&d_cnt, 4 * sizeof(int32_t)), "malloc cnt");
    ck(cudaMalloc(&d_at, 4 * sizeof(long long)), "malloc at");

    check(!q4_qsa_topk_seg_v2(d_sc, 16, d_ids, 16, d_cnt, 4, 4, d_at, 0, stream), "rows=0 fallback");
    check(!q4_qsa_topk_seg_v2(d_sc, 16, d_ids, 16, d_cnt, 4, 4, d_at, kQsaSegMaxRows + 1, stream), "rows>max fallback");
    check(!q4_qsa_topk_seg_v2(nullptr, 16, d_ids, 16, d_cnt, 4, 4, d_at, 1, stream), "null score fallback");
    check(!q4_qsa_topk_seg_v2(d_sc, 16, nullptr, 16, d_cnt, 4, 4, d_at, 1, stream), "null sel_ids fallback");
    check(!q4_qsa_topk_seg_v2(d_sc, 16, d_ids, 16, nullptr, 4, 4, d_at, 1, stream), "null sel_count fallback");
    check(!q4_qsa_topk_seg_v2(d_sc, 16, d_ids, 16, d_cnt, 4, 4, nullptr, 1, stream), "null at fallback");
    check(!q4_qsa_topk_seg_v2(d_sc, -1, d_ids, 16, d_cnt, 4, 4, d_at, 1, stream), "neg stride fallback");
    check(!q4_qsa_topk_seg_v2(d_sc, 16, d_ids, 0, d_cnt, 4, 4, d_at, 1, stream), "sel_cap=0 fallback");
    check(!q4_qsa_topk_seg_v2(d_sc, 16, d_ids, 16, d_cnt, -1, 4, d_at, 1, stream), "neg top_blocks fallback");
    check(!q4_qsa_topk_seg_v2(d_sc, 16, d_ids, 16, d_cnt, 4, 0, d_at, 1, stream), "idx_block=0 fallback");

    cudaFree(d_sc);
    cudaFree(d_ids);
    cudaFree(d_cnt);
    cudaFree(d_at);
    std::printf("  PASS invalid-argument fallback checks\n");
}

struct ParityCase {
    const char* name;
    int rows;
    int top_blocks;
    int idx_block;
    int stride_pad;
    int sel_cap;
    int score_misalign;
    int out_misalign;
    std::vector<int> nvs;
    std::vector<int> tails;
};

std::vector<ParityCase> make_parity_cases() {
    auto uniform = [](const char* name, int rows, int nv, int tail,
                      int top_blocks = kTopBlocks, int idx_block = kIdxBlock,
                      int sel_cap = 2052, int stride_pad = 0,
                      int score_misalign = 0, int out_misalign = 0) {
        ParityCase c;
        c.name = name;
        c.rows = rows;
        c.top_blocks = top_blocks;
        c.idx_block = idx_block;
        c.stride_pad = stride_pad;
        c.sel_cap = sel_cap;
        c.score_misalign = score_misalign;
        c.out_misalign = out_misalign;
        c.nvs.assign(rows, nv);
        c.tails.assign(rows, tail);
        return c;
    };

    std::vector<ParityCase> cases;
    cases.push_back(uniform("r32_nv520_t0",     32,   520, 0));
    cases.push_back(uniform("r32_nv512_t3",     32,   512, 3));
    cases.push_back(uniform("r32_nv513_t1",     32,   513, 1));
    cases.push_back(uniform("r32_nv2048_t0",    32,  2048, 0));
    cases.push_back(uniform("r32_nv2049_t2",    32,  2049, 2));
    cases.push_back(uniform("r32_nv8192_t3",    32,  8192, 3));
    cases.push_back(uniform("r16_nv16384_t0",   16, 16384, 0));
    cases.push_back(uniform("r8_nv32768_t0",     8, 32768, 0));
    cases.push_back(uniform("r8_nv32769_t3",     8, 32769, 3));
    cases.push_back(uniform("r4_nv100_t2",       4,   100, 2));
    cases.push_back(uniform("r8_unaligned",      8,  8193, 3, kTopBlocks, kIdxBlock, 2051, 2));
    cases.push_back(uniform("r2_nv65537_t1",     2, 65537, 1));

    ParityCase mixed;
    mixed.name = "r12_mixed_nv";
    mixed.nvs = {0, 100, 512, 513, 520, 2048, 2049, 8192, 16384, 32768, 32769, 515};
    mixed.tails = {2, 2, 3, 1, 0, 0, 2, 3, 0, 0, 3, 2};
    mixed.rows = (int) mixed.nvs.size();
    mixed.top_blocks = kTopBlocks;
    mixed.idx_block = kIdxBlock;
    mixed.stride_pad = 0;
    mixed.sel_cap = 2052;
    mixed.score_misalign = 0;
    mixed.out_misalign = 0;
    cases.push_back(mixed);

    ParityCase zero_small;
    zero_small.name = "r4_zero_and_small";
    zero_small.nvs = {0, 0, 1, 0};
    zero_small.tails = {0, 2, 3, 1};
    zero_small.rows = (int) zero_small.nvs.size();
    zero_small.top_blocks = kTopBlocks;
    zero_small.idx_block = kIdxBlock;
    zero_small.stride_pad = 0;
    zero_small.sel_cap = 2052;
    zero_small.score_misalign = 0;
    zero_small.out_misalign = 0;
    cases.push_back(zero_small);

    cases.push_back(uniform("r64_max_rows",     kQsaSegMaxRows, 520, 1));
    cases.push_back(uniform("r4_top0_nv10_t3",  4, 10, 3, 0, kIdxBlock, 16));
    cases.push_back(uniform("r4_nvec0_nv3_t2",  4, 3, 2, 1, kIdxBlock, 16));
    cases.push_back(uniform("r4_idx1_nv900_t0", 4, 900, 0, kTopBlocks, 1, 520));
    cases.push_back(uniform("r4_idx2_nv900_t1", 4, 900, 1, kTopBlocks, 2, 1030));
    cases.push_back(uniform("r4_idx8_nv900_t5", 4, 900, 5, kTopBlocks, 8, 4110));
    cases.push_back(uniform("r4_ptr_misalign",  4, 1029, 2, kTopBlocks, kIdxBlock, 2052, 0, 1, 1));
    return cases;
}

void verify_rows(const ParityCase& c, DistKind dist, int replay,
                 const std::vector<int32_t>& h_ref_cnt, const std::vector<int32_t>& h_ref_ids,
                 const std::vector<int32_t>& h_got_cnt, const std::vector<int32_t>& h_got_ids) {
    for (int qi = 0; qi < c.rows; ++qi) {
        const int rc = h_ref_cnt[qi];
        const int gc = h_got_cnt[qi];
        if (rc != gc) {
            std::fprintf(stderr,
                         "PARITY FAIL case=%s dist=%s replay=%d row=%d (nv=%d tail=%d idx=%d top=%d): sel_count ref=%d got=%d\n",
                         c.name, dist_name(dist), replay, qi, c.nvs[qi], c.tails[qi], c.idx_block, c.top_blocks, rc, gc);
            std::exit(2);
        }
        const int32_t* rp = h_ref_ids.data() + (size_t) qi * (size_t) c.sel_cap;
        const int32_t* gp = h_got_ids.data() + (size_t) qi * (size_t) c.sel_cap;
        for (int j = 0; j < rc; ++j) {
            if (rp[j] != gp[j]) {
                std::fprintf(stderr,
                             "PARITY FAIL case=%s dist=%s replay=%d row=%d (nv=%d tail=%d) idx=%d/%d: ref=%d got=%d\n",
                             c.name, dist_name(dist), replay, qi, c.nvs[qi], c.tails[qi], j, rc, rp[j], gp[j]);
                std::exit(2);
            }
            if (j > 0 && gp[j] <= gp[j - 1]) {
                std::fprintf(stderr,
                             "ORDER FAIL case=%s dist=%s replay=%d row=%d idx=%d/%d: prev=%d cur=%d\n",
                             c.name, dist_name(dist), replay, qi, j, rc, gp[j - 1], gp[j]);
                std::exit(2);
            }
        }
        for (int j = rc; j < c.sel_cap; ++j) {
            if (gp[j] != 0x55555555) {
                std::fprintf(stderr,
                             "OOB WRITE FAIL case=%s dist=%s replay=%d row=%d idx=%d/%d: got=0x%08x\n",
                             c.name, dist_name(dist), replay, qi, j, c.sel_cap, (unsigned) gp[j]);
                std::exit(2);
            }
        }
    }
}

void run_parity(cudaStream_t stream, bool expect_v2) {
    std::printf("=== Parity Verification (legacy override=0 vs v2 override=1) ===\n");
    const auto cases = make_parity_cases();
    size_t max_score_elems = 0;
    size_t max_sel_elems = 0;
    for (const auto& c : cases) {
        int max_nv = 0;
        for (int nv : c.nvs) max_nv = std::max(max_nv, nv);
        const int stride = std::max(1, max_nv + c.stride_pad);
        max_score_elems = std::max(max_score_elems, (size_t) c.rows * (size_t) stride + (size_t) c.score_misalign);
        max_sel_elems = std::max(max_sel_elems, (size_t) c.rows * (size_t) c.sel_cap + (size_t) c.out_misalign);
    }

    float* d_score = nullptr;
    int32_t* d_ref_ids = nullptr;
    int32_t* d_ref_cnt = nullptr;
    int32_t* d_got_ids = nullptr;
    int32_t* d_got_cnt = nullptr;
    long long* d_at = nullptr;

    ck(cudaMalloc(&d_score, max_score_elems * sizeof(float)), "malloc score");
    ck(cudaMalloc(&d_ref_ids, max_sel_elems * sizeof(int32_t)), "malloc ref_ids");
    ck(cudaMalloc(&d_ref_cnt, (size_t) kQsaSegMaxRows * sizeof(int32_t)), "malloc ref_cnt");
    ck(cudaMalloc(&d_got_ids, max_sel_elems * sizeof(int32_t)), "malloc got_ids");
    ck(cudaMalloc(&d_got_cnt, (size_t) kQsaSegMaxRows * sizeof(int32_t)), "malloc got_cnt");
    ck(cudaMalloc(&d_at, (size_t) kQsaSegMaxRows * 2 * sizeof(long long)), "malloc at");

    std::vector<float> h_score;
    std::vector<long long> h_at(kQsaSegMaxRows * 2, 0);
    std::vector<int32_t> h_ref_ids, h_ref_cnt(kQsaSegMaxRows), h_got_ids, h_got_cnt(kQsaSegMaxRows);

    int total_checks = 0;
    for (const auto& c : cases) {
        int max_nv = 0;
        for (int nv : c.nvs) max_nv = std::max(max_nv, nv);
        const int stride = std::max(1, max_nv + c.stride_pad);
        for (int qi = 0; qi < c.rows; ++qi) {
            const int n_kv = c.nvs[qi] * c.idx_block + c.tails[qi];
            h_at[2 * qi] = (long long) (n_kv - 1);
            h_at[2 * qi + 1] = 0;
        }
        ck(cudaMemcpyAsync(d_at, h_at.data(), (size_t) c.rows * 2 * sizeof(long long), cudaMemcpyHostToDevice, stream),
           "H2D at");

        h_score.resize((size_t) c.rows * (size_t) stride);
        const size_t sel_elems = (size_t) c.rows * (size_t) c.sel_cap;
        h_ref_ids.resize(sel_elems);
        h_got_ids.resize(sel_elems);
        float* sc_ptr = d_score + c.score_misalign;
        int32_t* ref_ptr = d_ref_ids + c.out_misalign;
        int32_t* got_ptr = d_got_ids + c.out_misalign;

        for (int di = 0; di < (int) DistKind::COUNT; ++di) {
            const DistKind dist = (DistKind) di;
            fill_scores(h_score, c.rows, stride, c.nvs, dist, c.top_blocks,
                        1337u + (uint32_t) di * 97u + (uint32_t) c.rows * 13u + (uint32_t) c.idx_block * 7u);
            ck(cudaMemcpyAsync(sc_ptr, h_score.data(), h_score.size() * sizeof(float), cudaMemcpyHostToDevice, stream),
               "H2D score");

            {
                TopkV2Guard g(0);
                ck(cudaMemsetAsync(ref_ptr, 0xaa, sel_elems * sizeof(int32_t), stream), "memset ref_ids");
                ck(cudaMemsetAsync(d_ref_cnt, 0xff, (size_t) c.rows * sizeof(int32_t), stream), "memset ref_cnt");
                q4_qsa_topk_seg(sc_ptr, stride, ref_ptr, c.sel_cap, d_ref_cnt,
                                c.top_blocks, c.idx_block, d_at, c.rows, stream);
            }
            ck(cudaMemcpyAsync(h_ref_ids.data(), ref_ptr, sel_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
               "D2H ref_ids");
            ck(cudaMemcpyAsync(h_ref_cnt.data(), d_ref_cnt, (size_t) c.rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
               "D2H ref_cnt");

            {
                TopkV2Guard g(1);
                ck(cudaMemsetAsync(got_ptr, 0x55, sel_elems * sizeof(int32_t), stream), "memset got_ids");
                ck(cudaMemsetAsync(d_got_cnt, 0xee, (size_t) c.rows * sizeof(int32_t), stream), "memset got_cnt");
                q4_qsa_topk_seg(sc_ptr, stride, got_ptr, c.sel_cap, d_got_cnt,
                                c.top_blocks, c.idx_block, d_at, c.rows, stream);
            }
            ck(cudaMemcpyAsync(h_got_ids.data(), got_ptr, sel_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
               "D2H got_ids");
            ck(cudaMemcpyAsync(h_got_cnt.data(), d_got_cnt, (size_t) c.rows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
               "D2H got_cnt");
            ck(cudaStreamSynchronize(stream), "sync parity");

            verify_rows(c, dist, 0, h_ref_cnt, h_ref_ids, h_got_cnt, h_got_ids);
            ++total_checks;
        }
        std::printf("  PASS %-18s (rows=%2d idx=%d top=%d dists=%d)\n",
                    c.name, c.rows, c.idx_block, c.top_blocks, (int) DistKind::COUNT);
    }

    // CUDA Graph capture & 3 replays with mutated d_at (long, longer+tail, short fast-exit).
    {
        constexpr int kRows = 8;
        constexpr int kStride = 32768;
        constexpr int kSelCap = 2052;
        const size_t sc_elems = (size_t) kRows * (size_t) kStride;
        const size_t sel_elems = (size_t) kRows * (size_t) kSelCap;
        const struct { int nv; int tail; DistKind dist; } replays[3] = {
            {8192,  0, DistKind::ClusteredPos},
            {32768, 3, DistKind::TwoValTie},
            {100,   2, DistKind::Exact511Plus1},
        };

        std::vector<float> hg_score(sc_elems);
        std::vector<long long> hg_at(kRows * 2, 0);
        std::vector<int32_t> hr_ids(sel_elems), hr_cnt(kRows), hg_ids(sel_elems), hg_cnt(kRows);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        {
            TopkV2Guard g(1);
            const bool prepared = q4_qsa_topk_v2_prepare(stream);
            check(prepared == expect_v2, "q4_qsa_topk_v2_prepare readiness mismatch before graph capture");
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "begin graph capture");
            q4_qsa_topk_seg(d_score, kStride, d_got_ids, kSelCap, d_got_cnt, kTopBlocks, kIdxBlock, d_at, kRows, stream);
            ck(cudaStreamEndCapture(stream, &graph), "end graph capture");
            ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "instantiate graph");
        }

        for (int rep = 0; rep < 3; ++rep) {
            const int nv = replays[rep].nv;
            const int tail = replays[rep].tail;
            const DistKind dist = replays[rep].dist;
            std::vector<int> nvs(kRows, nv);
            fill_scores(hg_score, kRows, kStride, nvs, dist, kTopBlocks, 9001u + (uint32_t) rep * 17u);
            for (int qi = 0; qi < kRows; ++qi) {
                hg_at[2 * qi] = (long long) (nv * kIdxBlock + tail - 1);
                hg_at[2 * qi + 1] = 0;
            }
            ck(cudaMemcpyAsync(d_score, hg_score.data(), sc_elems * sizeof(float), cudaMemcpyHostToDevice, stream),
               "graph H2D score");
            ck(cudaMemcpyAsync(d_at, hg_at.data(), hg_at.size() * sizeof(long long), cudaMemcpyHostToDevice, stream),
               "graph H2D at");

            {
                TopkV2Guard g(0);
                ck(cudaMemsetAsync(d_ref_ids, 0xaa, sel_elems * sizeof(int32_t), stream), "graph memset ref_ids");
                ck(cudaMemsetAsync(d_ref_cnt, 0xff, (size_t) kRows * sizeof(int32_t), stream), "graph memset ref_cnt");
                q4_qsa_topk_seg(d_score, kStride, d_ref_ids, kSelCap, d_ref_cnt, kTopBlocks, kIdxBlock, d_at, kRows, stream);
            }
            ck(cudaMemsetAsync(d_got_ids, 0x55, sel_elems * sizeof(int32_t), stream), "graph memset got_ids");
            ck(cudaMemsetAsync(d_got_cnt, 0xee, (size_t) kRows * sizeof(int32_t), stream), "graph memset got_cnt");
            ck(cudaGraphLaunch(exec, stream), "graph launch");

            ck(cudaMemcpyAsync(hr_ids.data(), d_ref_ids, sel_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
               "graph D2H ref_ids");
            ck(cudaMemcpyAsync(hr_cnt.data(), d_ref_cnt, (size_t) kRows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
               "graph D2H ref_cnt");
            ck(cudaMemcpyAsync(hg_ids.data(), d_got_ids, sel_elems * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
               "graph D2H got_ids");
            ck(cudaMemcpyAsync(hg_cnt.data(), d_got_cnt, (size_t) kRows * sizeof(int32_t), cudaMemcpyDeviceToHost, stream),
               "graph D2H got_cnt");
            ck(cudaStreamSynchronize(stream), "graph sync");

            ParityCase pc;
            pc.name = "cuda_graph_replay";
            pc.rows = kRows;
            pc.top_blocks = kTopBlocks;
            pc.idx_block = kIdxBlock;
            pc.stride_pad = 0;
            pc.sel_cap = kSelCap;
            pc.score_misalign = 0;
            pc.out_misalign = 0;
            pc.nvs = nvs;
            pc.tails.assign(kRows, tail);
            verify_rows(pc, dist, rep, hr_cnt, hr_ids, hg_cnt, hg_ids);
            ++total_checks;
        }
        ck(cudaGraphExecDestroy(exec), "destroy graph exec");
        ck(cudaGraphDestroy(graph), "destroy graph");
        std::printf("  PASS cuda_graph_replay (prepare=%s, 3 replays across dynamic d_at shapes)\n",
                    expect_v2 ? "true" : "false");
    }

    cudaFree(d_score);
    cudaFree(d_ref_ids);
    cudaFree(d_ref_cnt);
    cudaFree(d_got_ids);
    cudaFree(d_got_cnt);
    cudaFree(d_at);
    std::printf("All %d parity checks PASSED.\n\n", total_checks);
}

__global__ void flush_l2_kernel(uint32_t* p, size_t n, uint32_t v) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) p[i] = v ^ (uint32_t) i;
}

__global__ void touch_scores_kernel(float* p, size_t n) {
    const size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    const size_t stride = (size_t) gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) p[i] = p[i] + 0.0f;
}

float median_ms(std::vector<float>& v) {
    std::sort(v.begin(), v.end());
    const size_t n = v.size();
    if (n == 0) return 0.0f;
    return (n & 1) ? v[n / 2] : 0.5f * (v[n / 2 - 1] + v[n / 2]);
}

struct BenchShape {
    const char* name;
    int rows;
    int nv;
    int n_tail;
    DistKind dist;
};

void run_bench(cudaStream_t stream, int warmup, int reps) {
    const BenchShape shapes[] = {
        {"c16_2k",   32,   540, 0, DistKind::ClusteredPos},
        {"16x32k",   32,  8192, 0, DistKind::ClusteredPos},
        {"8x64k",    16, 16384, 0, DistKind::ClusteredPos},
        {"4x128k",    8, 32768, 0, DistKind::ClusteredPos},
        {"4x128k_eq", 8, 32768, 0, DistKind::AllEq1},
    };
    const size_t flush_bytes = 256ull * 1024ull * 1024ull;
    const size_t flush_n = flush_bytes / sizeof(uint32_t);
    uint32_t* d_flush = nullptr;
    ck(cudaMalloc(&d_flush, flush_bytes), "malloc flush");

    cudaEvent_t e0, e1;
    ck(cudaEventCreate(&e0), "event create e0");
    ck(cudaEventCreate(&e1), "event create e1");

    std::printf("=== Performance Benchmark (10 QSA layers/step, warmup=%d reps=%d) ===\n", warmup, reps);
    for (const auto& sh : shapes) {
        const int stride = ((sh.nv + 3) / 4) * 4;
        const int sel_cap = kTopBlocks * kIdxBlock + 4;
        const size_t layer_elems = (size_t) sh.rows * (size_t) stride;
        const size_t total_elems = (size_t) kLayers * layer_elems;

        float* d_scores = nullptr;
        int32_t* d_sel_ids = nullptr;
        int32_t* d_sel_cnt = nullptr;
        long long* d_at = nullptr;
        ck(cudaMalloc(&d_scores, total_elems * sizeof(float)), "malloc scores");
        ck(cudaMalloc(&d_sel_ids, (size_t) sh.rows * (size_t) sel_cap * sizeof(int32_t)), "malloc sel_ids");
        ck(cudaMalloc(&d_sel_cnt, (size_t) sh.rows * sizeof(int32_t)), "malloc sel_cnt");
        ck(cudaMalloc(&d_at, (size_t) sh.rows * 2 * sizeof(long long)), "malloc at");

        std::vector<int> nvs(sh.rows, sh.nv);
        std::vector<float> h_score(layer_elems);
        for (int l = 0; l < kLayers; ++l) {
            fill_scores(h_score, sh.rows, stride, nvs, sh.dist, kTopBlocks,
                        4242u + (uint32_t) l * 1009u + (uint32_t) sh.nv);
            ck(cudaMemcpy(d_scores + (size_t) l * layer_elems,
                          h_score.data(), layer_elems * sizeof(float), cudaMemcpyHostToDevice),
               "H2D bench score");
        }
        std::vector<long long> h_at(sh.rows * 2, 0);
        for (int qi = 0; qi < sh.rows; ++qi) h_at[2 * qi] = (long long) (sh.nv * kIdxBlock + sh.n_tail - 1);
        ck(cudaMemcpy(d_at, h_at.data(), h_at.size() * sizeof(long long), cudaMemcpyHostToDevice), "H2D bench at");

        std::vector<float> samples(reps);
        auto run_mode = [&](const char* label, bool cold_l2, bool use_graph) {
            std::printf("\n--- %s (rows=%d nv=%d dist=%s) | %s ---\n",
                        sh.name, sh.rows, sh.nv, dist_name(sh.dist), label);
            float base_ms = 0.0f;
            for (int mode = 0; mode <= 1; ++mode) {
                TopkV2Guard g(mode);
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                if (use_graph) {
                    ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal), "bench begin capture");
                    for (int l = 0; l < kLayers; ++l) {
                        q4_qsa_topk_seg(d_scores + (size_t) l * layer_elems, stride,
                                        d_sel_ids, sel_cap, d_sel_cnt, kTopBlocks, kIdxBlock, d_at, sh.rows, stream);
                    }
                    ck(cudaStreamEndCapture(stream, &graph), "bench end capture");
                    ck(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0), "bench instantiate");
                }
                for (int it = 0; it < warmup; ++it) {
                    if (cold_l2) flush_l2_kernel<<<2048, 256, 0, stream>>>(d_flush, flush_n, (uint32_t) it);
                    else touch_scores_kernel<<<512, 256, 0, stream>>>(d_scores, total_elems);
                    if (use_graph) {
                        ck(cudaGraphLaunch(exec, stream), "bench warmup graph");
                    } else {
                        for (int l = 0; l < kLayers; ++l) {
                            q4_qsa_topk_seg(d_scores + (size_t) l * layer_elems, stride,
                                            d_sel_ids, sel_cap, d_sel_cnt, kTopBlocks, kIdxBlock, d_at, sh.rows, stream);
                        }
                    }
                }
                ck(cudaStreamSynchronize(stream), "bench warmup sync");
                for (int it = 0; it < reps; ++it) {
                    if (cold_l2) flush_l2_kernel<<<2048, 256, 0, stream>>>(d_flush, flush_n, (uint32_t) (warmup + it));
                    else touch_scores_kernel<<<512, 256, 0, stream>>>(d_scores, total_elems);
                    ck(cudaEventRecord(e0, stream), "bench e0");
                    if (use_graph) {
                        ck(cudaGraphLaunch(exec, stream), "bench graph");
                    } else {
                        for (int l = 0; l < kLayers; ++l) {
                            q4_qsa_topk_seg(d_scores + (size_t) l * layer_elems, stride,
                                            d_sel_ids, sel_cap, d_sel_cnt, kTopBlocks, kIdxBlock, d_at, sh.rows, stream);
                        }
                    }
                    ck(cudaEventRecord(e1, stream), "bench e1");
                    ck(cudaEventSynchronize(e1), "bench sync");
                    float ms = 0.0f;
                    ck(cudaEventElapsedTime(&ms, e0, e1), "bench elapsed");
                    samples[it] = ms;
                }
                if (use_graph) {
                    ck(cudaGraphExecDestroy(exec), "bench destroy exec");
                    ck(cudaGraphDestroy(graph), "bench destroy graph");
                }
                const float med_ms = median_ms(samples);
                const float us_per_layer = (med_ms * 1000.0f) / (float) kLayers;
                if (mode == 0) base_ms = med_ms;
                const float sp = (med_ms > 0.0f) ? (base_ms / med_ms) : 0.0f;
                std::printf("  %-12s %8.2f us/L  %8.4f ms/10L  %6.2fx\n",
                            mode == 0 ? "legacy" : "v2_1024t_11b", us_per_layer, med_ms, sp);
            }
        };

        run_mode("Graph10L Cold-L2", true, true);
        run_mode("Graph10L L2-hot", false, true);

        cudaFree(d_scores);
        cudaFree(d_sel_ids);
        cudaFree(d_sel_cnt);
        cudaFree(d_at);
    }

    ck(cudaEventDestroy(e0), "event destroy e0");
    ck(cudaEventDestroy(e1), "event destroy e1");
    cudaFree(d_flush);
}

int parse_pos_int_arg(const char* arg, const char* name) {
    if (!arg || !*arg) {
        std::fprintf(stderr, "Invalid %s value: empty string\n", name);
        std::exit(1);
    }
    char* end = nullptr;
    const long v = std::strtol(arg, &end, 10);
    if (end == arg || *end != '\0' || v < 1 || v > 100000) {
        std::fprintf(stderr, "Invalid %s value '%s': expected integer in [1, 100000]\n", name, arg);
        std::exit(1);
    }
    return (int) v;
}

void test_qsa_topk_split_parity(cudaStream_t stream) {
    std::printf("=== Track 5c Multi-CTA Split-Radix Parity (0-bit diffs vs v2 + CUDA Graph) ===\n");
    cuda_qsa_topk_split_override(1);
    check(q4_qsa_topk_split_prepare(stream), "q4_qsa_topk_split_prepare");

    struct SplitCase {
        const char* name;
        int rows;
        std::vector<int> n_kvs;
        int dist_mode;  // 0=random, 1=all-equal (eq_cnt > 4096 overflow), 2=nan/inf/-0.0, 3=ascending ties
    };

    std::vector<SplitCase> cases;
    for (int r : {1, 4, 8, 16, 32}) {
        cases.push_back({"rand_nv2048", r, std::vector<int>(r, 2048), 0});
        cases.push_back({"rand_nv2051", r, std::vector<int>(r, 2051), 0});
        cases.push_back({"rand_nv20000", r, std::vector<int>(r, 20000), 0});
        if (r <= 16) cases.push_back({"rand_nv101753", r, std::vector<int>(r, 101753), 0});
    }
    cases.push_back({"small_0", 4, {0, 0, 0, 0}, 0});
    cases.push_back({"small_1_15", 4, {1, 15, 2048, 2051}, 0});
    cases.push_back({"mixed_8", 8, {0, 1, 15, 2048, 2051, 20000, 101753, 8195}, 0});
    cases.push_back({"hostile_all_equal_ovf", 8, {20000, 20000, 101753, 2048, 0, 2051, 40000, 15}, 1});
    cases.push_back({"hostile_nan_inf_neg0", 8, {20000, 2051, 2048, 101753, 15, 1, 0, 32771}, 2});
    cases.push_back({"hostile_ties", 16, std::vector<int>(16, 20000), 3});

    constexpr int kCap = 2052;
    size_t max_sc_elems = 0;
    for (const auto& c : cases) {
        int max_nv = 0;
        for (int n_kv : c.n_kvs) max_nv = std::max(max_nv, n_kv / kIdxBlock);
        max_sc_elems = std::max(max_sc_elems, (size_t) c.rows * (size_t) std::max(1, max_nv));
    }

    float* d_sc = nullptr;
    int32_t *d_ids_ref = nullptr, *d_ids_got = nullptr, *d_cnt_ref = nullptr, *d_cnt_got = nullptr;
    long long* d_at = nullptr;
    ck(cudaMalloc(&d_sc, max_sc_elems * sizeof(float)), "split sc");
    ck(cudaMalloc(&d_ids_ref, (size_t) 32 * kCap * sizeof(int32_t)), "split ids ref");
    ck(cudaMalloc(&d_ids_got, (size_t) 32 * kCap * sizeof(int32_t)), "split ids got");
    ck(cudaMalloc(&d_cnt_ref, 32 * sizeof(int32_t)), "split cnt ref");
    ck(cudaMalloc(&d_cnt_got, 32 * sizeof(int32_t)), "split cnt got");
    ck(cudaMalloc(&d_at, 64 * sizeof(long long)), "split at");

    // P0 #2 regression check: sel_cap must fit top_blocks * idx_block + (idx_block - 1) = top_blocks * 4 + 3
    // (fail-closed on top_blocks * 4 and top_blocks * 4 + 2; succeeds on exact top_blocks * 4 + 3 with n_tail = 3).
    {
        const int tight_cap = kTopBlocks * kIdxBlock + (kIdxBlock - 1);  // 2051
        const int n_kv_tail3 = 20003;                                     // nv=5000, n_tail=3 -> 2051 outputs
        const int nv_tail3 = n_kv_tail3 / kIdxBlock;
        std::vector<float> h_sc_t((size_t) 4 * (size_t) nv_tail3, 0.25f);
        for (size_t i = 0; i < h_sc_t.size(); ++i) h_sc_t[i] = (float) ((i * 73u + 19u) % 997u) * 0.01f;
        std::vector<long long> h_at_t = {n_kv_tail3 - 1, 0, n_kv_tail3 - 1, 0, n_kv_tail3 - 1, 0, n_kv_tail3 - 1, 0};
        ck(cudaMemcpyAsync(d_sc, h_sc_t.data(), h_sc_t.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "t sc");
        ck(cudaMemcpyAsync(d_at, h_at_t.data(), h_at_t.size() * sizeof(long long), cudaMemcpyHostToDevice, stream), "t at");
        ck(cudaMemsetAsync(d_ids_got, 0x55, (size_t) 4 * (size_t) kCap * sizeof(int32_t), stream), "t ids");
        check(!q4_qsa_topk_seg_split(d_sc, nv_tail3, d_ids_got, kTopBlocks * kIdxBlock, d_cnt_got,
                                     kTopBlocks, kIdxBlock, d_at, 4, stream),
              "split must fail-closed when sel_cap == top_blocks * 4");
        check(!q4_qsa_topk_seg_split(d_sc, nv_tail3, d_ids_got, kTopBlocks * kIdxBlock + 2, d_cnt_got,
                                     kTopBlocks, kIdxBlock, d_at, 4, stream),
              "split must fail-closed when sel_cap == top_blocks * 4 + 2");
        check(q4_qsa_topk_seg_split(d_sc, nv_tail3, d_ids_got, tight_cap, d_cnt_got,
                                    kTopBlocks, kIdxBlock, d_at, 4, stream),
              "split must succeed when sel_cap == top_blocks * 4 + 3");
        // Verify public q4_qsa_topk_seg() entry also routes cleanly when V2=0 and SPLIT=1.
        q4_qsa_topk_v2_override(0);
        q4_qsa_topk_seg(d_sc, nv_tail3, d_ids_ref, tight_cap, d_cnt_ref, kTopBlocks, kIdxBlock, d_at, 4, stream);
        std::vector<int32_t> h_c1(4), h_c2(4), h_i1((size_t) 4 * tight_cap), h_i2((size_t) 4 * tight_cap);
        ck(cudaMemcpyAsync(h_c1.data(), d_cnt_got, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "t c1");
        ck(cudaMemcpyAsync(h_c2.data(), d_cnt_ref, 4 * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "t c2");
        ck(cudaMemcpyAsync(h_i1.data(), d_ids_got, h_i1.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "t i1");
        ck(cudaMemcpyAsync(h_i2.data(), d_ids_ref, h_i2.size() * sizeof(int32_t), cudaMemcpyDeviceToHost, stream), "t i2");
        ck(cudaStreamSynchronize(stream), "t sync");
        check(h_c1 == h_c2 && h_c1[0] == tight_cap && h_i1 == h_i2, "tight sel_cap=2051 exact parity + public dispatch");
    }

    std::mt19937 rng(20261228u);
    std::normal_distribution<float> nd(0.0f, 3.0f);

    for (const auto& c : cases) {
        int max_nv = 1;
        for (int n_kv : c.n_kvs) max_nv = std::max(max_nv, n_kv / kIdxBlock);
        std::vector<float> h_sc((size_t) c.rows * (size_t) max_nv, 0.0f);
        std::vector<long long> h_at((size_t) c.rows * 2u, 0);
        for (int qi = 0; qi < c.rows; ++qi) {
            h_at[2 * qi] = (long long) c.n_kvs[qi] - 1;
            h_at[2 * qi + 1] = 0;
            const int nv = c.n_kvs[qi] / kIdxBlock;
            float* row = h_sc.data() + (size_t) qi * (size_t) max_nv;
            for (int b = 0; b < nv; ++b) {
                if (c.dist_mode == 0) {
                    row[b] = nd(rng);
                } else if (c.dist_mode == 1) {
                    row[b] = 1.25f;
                } else if (c.dist_mode == 2) {
                    const int m = (b + qi) % 7;
                    if (m == 0) row[b] = std::numeric_limits<float>::quiet_NaN();
                    else if (m == 1) row[b] = -std::numeric_limits<float>::infinity();
                    else if (m == 2) row[b] = std::numeric_limits<float>::infinity();
                    else if (m == 3) row[b] = -0.0f;
                    else if (m == 4) row[b] = 0.0f;
                    else row[b] = nd(rng);
                } else {
                    row[b] = (float) ((b * 13 + qi) % 16) * 0.25f;
                }
            }
        }
        ck(cudaMemcpyAsync(d_sc, h_sc.data(), h_sc.size() * sizeof(float), cudaMemcpyHostToDevice, stream), "h2d sc");
        ck(cudaMemcpyAsync(d_at, h_at.data(), h_at.size() * sizeof(long long), cudaMemcpyHostToDevice, stream), "h2d at");
        ck(cudaMemsetAsync(d_ids_ref, 0x55, (size_t) c.rows * kCap * sizeof(int32_t), stream), "m ref");
        ck(cudaMemsetAsync(d_ids_got, 0x55, (size_t) c.rows * kCap * sizeof(int32_t), stream), "m got");
        ck(cudaMemsetAsync(d_cnt_ref, 0, (size_t) c.rows * sizeof(int32_t), stream), "mc ref");
        ck(cudaMemsetAsync(d_cnt_got, 0, (size_t) c.rows * sizeof(int32_t), stream), "mc got");

        // Reference: v2 (split OFF)
        cuda_qsa_topk_split_override(0);
        q4_qsa_topk_v2_override(1);
        check(q4_qsa_topk_seg_v2(d_sc, max_nv, d_ids_ref, kCap, d_cnt_ref, kTopBlocks, kIdxBlock, d_at, c.rows, stream),
              "v2 ref launch");

        // Candidate: split ON
        cuda_qsa_topk_split_override(1);
        check(q4_qsa_topk_seg_split(d_sc, max_nv, d_ids_got, kCap, d_cnt_got, kTopBlocks, kIdxBlock, d_at, c.rows, stream),
              "split launch");

        std::vector<int32_t> h_cnt_ref(c.rows), h_cnt_got(c.rows);
        std::vector<int32_t> h_ids_ref((size_t) c.rows * kCap), h_ids_got((size_t) c.rows * kCap);
        ck(cudaMemcpyAsync(h_cnt_ref.data(), d_cnt_ref, (size_t) c.rows * 4, cudaMemcpyDeviceToHost, stream), "d2h cr");
        ck(cudaMemcpyAsync(h_cnt_got.data(), d_cnt_got, (size_t) c.rows * 4, cudaMemcpyDeviceToHost, stream), "d2h cg");
        ck(cudaMemcpyAsync(h_ids_ref.data(), d_ids_ref, h_ids_ref.size() * 4, cudaMemcpyDeviceToHost, stream), "d2h ir");
        ck(cudaMemcpyAsync(h_ids_got.data(), d_ids_got, h_ids_got.size() * 4, cudaMemcpyDeviceToHost, stream), "d2h ig");
        ck(cudaStreamSynchronize(stream), "split sync");

        if (h_cnt_ref != h_cnt_got || h_ids_ref != h_ids_got) {
            std::fprintf(stderr, "SPLIT PARITY FAIL case=%s rows=%d\n", c.name, c.rows);
            for (int qi = 0; qi < c.rows; ++qi) {
                if (h_cnt_ref[qi] != h_cnt_got[qi]) {
                    std::fprintf(stderr, "  row %d n_kv=%d cnt ref=%d got=%d\n",
                                 qi, c.n_kvs[qi], h_cnt_ref[qi], h_cnt_got[qi]);
                    break;
                }
                for (int j = 0; j < kCap; ++j) {
                    const size_t idx = (size_t) qi * kCap + (size_t) j;
                    if (h_ids_ref[idx] != h_ids_got[idx]) {
                        std::fprintf(stderr, "  row %d n_kv=%d j=%d ref=%d got=%d\n",
                                     qi, c.n_kvs[qi], j, h_ids_ref[idx], h_ids_got[idx]);
                        break;
                    }
                }
            }
            std::exit(2);
        }

        // CUDA Graph capture & replay on mixed_8 and hostile_all_equal_ovf
        if (std::strcmp(c.name, "mixed_8") == 0 || std::strcmp(c.name, "hostile_all_equal_ovf") == 0) {
            ck(cudaMemsetAsync(d_ids_got, 0x55, (size_t) c.rows * kCap * sizeof(int32_t), stream), "mg");
            ck(cudaMemsetAsync(d_cnt_got, 0, (size_t) c.rows * sizeof(int32_t), stream), "mcg");
            cudaGraph_t g = nullptr;
            cudaGraphExec_t ge = nullptr;
            ck(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal), "split cap begin");
            check(q4_qsa_topk_seg_split(d_sc, max_nv, d_ids_got, kCap, d_cnt_got, kTopBlocks, kIdxBlock, d_at, c.rows,
                                        stream),
                  "split graph launch");
            ck(cudaStreamEndCapture(stream, &g), "split cap end");
            ck(cudaGraphInstantiate(&ge, g, 0), "split inst");
            ck(cudaGraphDestroy(g), "split destroy g");
            for (int rep = 0; rep < 2; ++rep) {
                ck(cudaMemsetAsync(d_ids_got, 0x55, (size_t) c.rows * kCap * sizeof(int32_t), stream), "mg2");
                ck(cudaGraphLaunch(ge, stream), "split replay");
                ck(cudaMemcpyAsync(h_cnt_got.data(), d_cnt_got, (size_t) c.rows * 4, cudaMemcpyDeviceToHost, stream), "d2h");
                ck(cudaMemcpyAsync(h_ids_got.data(), d_ids_got, h_ids_got.size() * 4, cudaMemcpyDeviceToHost, stream), "d2h");
                ck(cudaStreamSynchronize(stream), "sync g");
                if (h_cnt_ref != h_cnt_got || h_ids_ref != h_ids_got) {
                    std::fprintf(stderr, "SPLIT GRAPH REPLAY FAIL case=%s rep=%d\n", c.name, rep);
                    std::exit(2);
                }
            }
            ck(cudaGraphExecDestroy(ge), "split destroy ge");
        }
    }

    q4_qsa_topk_v2_override(-1);
    cuda_qsa_topk_split_override(-1);
    q4_qsa_topk_split_release(stream);
    cudaFree(d_sc);
    cudaFree(d_ids_ref);
    cudaFree(d_ids_got);
    cudaFree(d_cnt_ref);
    cudaFree(d_cnt_got);
    cudaFree(d_at);
    std::printf("  PASS Track 5c split-radix (%zu cases + CUDA Graph replay, 0 bit diffs)\n", cases.size());
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    int warmup = 20;
    int reps = 200;
    int bench_pos = 0;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (do_bench && bench_pos == 0) {
            warmup = parse_pos_int_arg(argv[i], "warmup");
            ++bench_pos;
        } else if (do_bench && bench_pos == 1) {
            reps = parse_pos_int_arg(argv[i], "reps");
            ++bench_pos;
        } else {
            std::fprintf(stderr, "Usage: %s [--bench [warmup] [reps]]\n", argv[0]);
            return 1;
        }
    }

    test_env_and_defaults();

    int n_dev = 0;
    if (cudaGetDeviceCount(&n_dev) != cudaSuccess || n_dev <= 0) {
        (void) cudaGetLastError();
        std::printf("poly_qsa_topk_v2_test: no GPU available, skipping\n");
        return 77;
    }

    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, 0), "getDeviceProperties");
    std::printf("Device: %s (sm_%d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 7) {
        std::printf("poly_qsa_topk_v2_test: SM%d%d < SM70, verifying safe fallback only\n", prop.major, prop.minor);
    }

    cudaStream_t stream = nullptr;
    ck(cudaStreamCreate(&stream), "streamCreate");

    test_invalid_arg_fallbacks(stream);
    run_parity(stream, prop.major >= 7);
    if (prop.major >= 7) test_qsa_topk_split_parity(stream);

    if (do_bench) {
        if (prop.major < 7) {
            std::printf("poly_qsa_topk_v2_test: skipping --bench on SM%d%d < SM70\n", prop.major, prop.minor);
        } else {
            run_bench(stream, warmup, reps);
        }
    }

    ck(cudaStreamDestroy(stream), "streamDestroy");
    std::printf("ALL poly_qsa_topk_v2_test checks PASSED\n");
    return 0;
}
#else
int main() { return 77; }
#endif
