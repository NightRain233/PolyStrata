// src/poly/qsa_score_bf16_topk_test.cu - Parity, 2-seg CoW, fail-closed, accuracy, & CUDA Graph
// capture-safety tests for SM80+ BF16 QSA score matrix + vectorized uint32_t/uint64_t Top-K.
#include "qwen4_qsa_score_bf16_topk.hpp"
#include "qwen4_qsa_score_f16acc_ada.hpp"
#include "qwen4_kernels.hpp"
#include "cuda_hw_topo.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <unordered_set>
#include <vector>

using namespace strata::poly;

namespace {

constexpr int IDX_HEADS = 4;
constexpr int IDX_DIM = 128;
constexpr int IDX_BLOCK = 4;
constexpr int TOP_BLOCKS = 512;
constexpr int SEL_CAP_PROD = TOP_BLOCKS * IDX_BLOCK + (IDX_BLOCK - 1);  // 2051 (exact production qsa_sel_cap_)

int g_failures = 0;

#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        if (!(expr)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                     \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

#define CUDA_CHECK(call)                                                                             \
    do {                                                                                             \
        const cudaError_t _e = (call);                                                               \
        if (_e != cudaSuccess) {                                                                     \
            std::fprintf(stderr, "CUDA FAIL %s:%d (%s): %s\n", __FILE__, __LINE__, #call,            \
                         cudaGetErrorString(_e));                                                    \
            std::exit(1);                                                                            \
        }                                                                                            \
    } while (0)

__global__ void cvt_f32_to_f16_clamped_test_kernel(const float* __restrict__ in, uint16_t* __restrict__ out,
                                                   size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < n) {
        const float x = fminf(fmaxf(in[i], -65504.0f), 65504.0f);
        const __half h = __float2half_rn(x);
        out[i] = *reinterpret_cast<const uint16_t*>(&h);
    }
}

bool check_row_contract(const int32_t* ids, int cnt, int64_t p) {
    const int n_kv = static_cast<int>(p + 1);
    const int nv = n_kv / IDX_BLOCK;
    const int n_tail = n_kv - nv * IDX_BLOCK;
    const int expect_cnt = (nv <= TOP_BLOCKS) ? n_kv : (TOP_BLOCKS * IDX_BLOCK + n_tail);
    if (cnt != expect_cnt) return false;
    for (int i = 1; i < cnt; ++i) {
        if (ids[i] <= ids[i - 1]) return false;
    }
    if (cnt > 0 && (ids[0] < 0 || ids[cnt - 1] >= n_kv)) return false;
    if (nv <= TOP_BLOCKS) {
        for (int i = 0; i < cnt; ++i) {
            if (ids[i] != i) return false;
        }
    } else {
        for (int b = 0; b < TOP_BLOCKS; ++b) {
            const int base = ids[b * 4];
            if ((base & 3) != 0) return false;
            if (ids[b * 4 + 1] != base + 1 || ids[b * 4 + 2] != base + 2 || ids[b * 4 + 3] != base + 3) {
                return false;
            }
        }
        for (int k = 0; k < n_tail; ++k) {
            if (ids[TOP_BLOCKS * 4 + k] != nv * 4 + k) return false;
        }
    }
    return true;
}

void test_chunk_planner() {
    static_assert(kQsaScoreBf16TopkU32MaxBlocks == 65536);
    static_assert(kQsaScoreBf16TopkMaxBlocks == 1048576);

    CHECK(q4_qsa_score_bf16_stride(0) == 0);
    CHECK(q4_qsa_score_bf16_stride(1) == 4);
    CHECK(q4_qsa_score_bf16_stride(16384) == 16384);
    CHECK(q4_qsa_score_bf16_stride(16385) == 16388);
    CHECK(q4_qsa_score_bf16_stride(32771) == 32772);
    CHECK(q4_qsa_score_bf16_stride(65535) == 65536);
    CHECK(q4_qsa_score_bf16_stride(65536) == 65536);
    CHECK(q4_qsa_score_bf16_stride(65537) == 65540);
    CHECK(q4_qsa_score_bf16_stride(78592) == 78592);
    CHECK(q4_qsa_score_bf16_stride(1048576) == 1048576);

    constexpr size_t kCap64M = size_t(64) << 20;
    constexpr size_t kAwork96M = size_t(96) << 20;
    constexpr size_t kAwork384M = size_t(384) << 20;

    // 256K with awork (96 MiB & 384 MiB): sustains chunk_rows = 512 (64 MiB score + 16 MiB cand = 80 MiB), u32 keys.
    const auto p256 = plan_q4_qsa_score_bf16_chunk(16384, 65536, kAwork384M, kCap64M);
    CHECK(p256.valid && !p256.use_u64_keys && p256.score_stride == 65536 && p256.parts == 16 && p256.chunk_rows == 512);
    CHECK(p256.score_bytes == (size_t(64) << 20) && p256.cand_bytes == (size_t(16) << 20));
    CHECK(p256.total_bytes <= kAwork96M);

    // 128K & 64K & 16K with awork: scale chunk_rows up to 1024 / 2048 / 4096 while keeping score+cand <= 80 MiB!
    const auto p128 = plan_q4_qsa_score_bf16_chunk(16384, 32768, kAwork384M, kCap64M);
    CHECK(p128.valid && !p128.use_u64_keys && p128.parts == 8 && p128.chunk_rows == 1024 && p128.total_bytes <= kAwork96M);
    const auto p64 = plan_q4_qsa_score_bf16_chunk(16384, 16384, kAwork384M, kCap64M);
    CHECK(p64.valid && !p64.use_u64_keys && p64.parts == 4 && p64.chunk_rows == 2048 && p64.total_bytes <= kAwork96M);
    const auto p16 = plan_q4_qsa_score_bf16_chunk(16384, 4096, kAwork384M, kCap64M);
    CHECK(p16.valid && !p16.use_u64_keys && p16.parts == 1 && p16.cand_bytes == 0u && p16.chunk_rows == 4096);

    const auto p256_96 = plan_q4_qsa_score_bf16_chunk(4096, 65536, kAwork96M, kCap64M);
    CHECK(p256_96.valid && !p256_96.use_u64_keys && p256_96.chunk_rows == 512 && p256_96.total_bytes <= kAwork96M);

    // Tight 64 MiB scratch at 256K: shrinks chunk_rows cleanly to 384 (48 + 12 = 60 MiB <= 64 MiB).
    const auto p256_tight = plan_q4_qsa_score_bf16_chunk(2048, 65536, kCap64M, kCap64M);
    CHECK(p256_tight.valid && !p256_tight.use_u64_keys && p256_tight.chunk_rows == 384 && p256_tight.total_bytes <= kCap64M);

    // Single-partition (<= 4096 blocks): 0 B cand needed!
    const auto p4k = plan_q4_qsa_score_bf16_chunk(512, 4096, size_t(4) << 20, kCap64M);
    CHECK(p4k.valid && !p4k.use_u64_keys && p4k.parts == 1 && p4k.cand_bytes == 0u && p4k.chunk_rows == 512);

    // Non-multiple-of-4 max_blocks = 65535 -> stride 65536, parts = 16, u32 keys.
    const auto p_odd = plan_q4_qsa_score_bf16_chunk(1024, 65535, kAwork96M, kCap64M);
    CHECK(p_odd.valid && !p_odd.use_u64_keys && p_odd.score_stride == 65536 && p_odd.parts == 16 && p_odd.chunk_rows == 512);

    // > 262K (65537 .. 1048576 blocks = up to 4M context): switches cleanly to u64 keys (8 B/cand).
    const auto p65537 = plan_q4_qsa_score_bf16_chunk(4096, 65537, kAwork96M, kCap64M);
    CHECK(p65537.valid && p65537.use_u64_keys && p65537.score_stride == 65540 && p65537.parts == 17);
    CHECK(p65537.chunk_rows == 448 && (p65537.cand_offset % kQsaScoreBf16CandAlign) == 0u);
    CHECK(p65537.cand_bytes == static_cast<size_t>(448) * 17u * 512u * sizeof(uint64_t));
    CHECK(p65537.total_bytes <= kAwork96M);

    const auto p314k = plan_q4_qsa_score_bf16_chunk(4096, 78592, kAwork96M, kCap64M);
    CHECK(p314k.valid && p314k.use_u64_keys && p314k.score_stride == 78592 && p314k.parts == 20);
    CHECK(p314k.chunk_rows == 384 && (p314k.cand_offset % kQsaScoreBf16CandAlign) == 0u);
    CHECK(p314k.cand_bytes == static_cast<size_t>(384) * 20u * 512u * sizeof(uint64_t));
    CHECK(p314k.total_bytes <= kAwork96M);

    const auto p328k = plan_q4_qsa_score_bf16_chunk(4096, 81920, kAwork96M, kCap64M);
    CHECK(p328k.valid && p328k.use_u64_keys && p328k.score_stride == 81920 && p328k.parts == 20);
    CHECK(p328k.chunk_rows == 384 && p328k.total_bytes <= kAwork96M);

    const auto p512k = plan_q4_qsa_score_bf16_chunk(4096, 131072, kAwork384M, kCap64M);
    CHECK(p512k.valid && p512k.use_u64_keys && p512k.score_stride == 131072 && p512k.parts == 32);
    CHECK(p512k.chunk_rows == 256 && p512k.score_bytes == (size_t(64) << 20));
    CHECK(p512k.cand_bytes == (size_t(32) << 20) && p512k.total_bytes <= kAwork384M);

    const auto p1m = plan_q4_qsa_score_bf16_chunk(4096, 262144, kAwork384M, kCap64M);
    CHECK(p1m.valid && p1m.use_u64_keys && p1m.score_stride == 262144 && p1m.parts == 64);
    CHECK(p1m.chunk_rows == 128 && p1m.score_bytes == (size_t(64) << 20));
    CHECK(p1m.cand_bytes == (size_t(32) << 20) && p1m.total_bytes <= kAwork384M);

    const auto p4m = plan_q4_qsa_score_bf16_chunk(4096, 1048576, kAwork384M, kCap64M);
    CHECK(p4m.valid && p4m.use_u64_keys && p4m.score_stride == 1048576 && p4m.parts == 256);
    CHECK(p4m.chunk_rows == 32 && p4m.score_bytes == (size_t(64) << 20));
    CHECK(p4m.cand_bytes == (size_t(32) << 20) && p4m.total_bytes <= kAwork384M);

    // Tight 1-row scratch at 4M (2 MiB score + 1 MiB cand + 256 B align pad): exact boundary check.
    CHECK(!plan_q4_qsa_score_bf16_chunk(64, 1048576, (size_t(3) << 20), kCap64M).valid);
    const auto p4m_1row = plan_q4_qsa_score_bf16_chunk(64, 1048576, (size_t(3) << 20) + kQsaScoreBf16CandAlign, kCap64M);
    CHECK(p4m_1row.valid && p4m_1row.use_u64_keys && p4m_1row.chunk_rows == 1);

    // Fail-closed: max_blocks > 1048576 (>4M), rows <= 0, max_blocks <= 0, tiny scratch.
    CHECK(!plan_q4_qsa_score_bf16_chunk(512, 1048577, kAwork384M, kCap64M).valid);
    CHECK(!plan_q4_qsa_score_bf16_chunk(0, 16384, kAwork96M, kCap64M).valid);
    CHECK(!plan_q4_qsa_score_bf16_chunk(512, 0, kAwork96M, kCap64M).valid);
    CHECK(!plan_q4_qsa_score_bf16_chunk(512, 65536, 1024u, kCap64M).valid);
    CHECK(!plan_q4_qsa_score_bf16_chunk(512, 78592, 1024u, kCap64M).valid);
}

void test_pool_allowed() {
    // Compile-time + runtime verification of all 8 (idx_pool_fp16, pfx_blocks, fp16_tc_allowed) combinations.
    static_assert(q4_qsa_score_bf16_topk_pool_allowed(false, 0, false));
    static_assert(q4_qsa_score_bf16_topk_pool_allowed(false, 0, true));
    static_assert(q4_qsa_score_bf16_topk_pool_allowed(false, 128, false));
    static_assert(q4_qsa_score_bf16_topk_pool_allowed(false, 128, true));
    static_assert(q4_qsa_score_bf16_topk_pool_allowed(true, 0, true));
    static_assert(!q4_qsa_score_bf16_topk_pool_allowed(true, 0, false));
    static_assert(!q4_qsa_score_bf16_topk_pool_allowed(true, 128, true));
    static_assert(!q4_qsa_score_bf16_topk_pool_allowed(true, 128, false));
    static_assert(!q4_qsa_score_bf16_topk_pool_allowed(true, -1, true));
    static_assert(q4_qsa_score_bf16_topk_pool_allowed(false, -1, false));

    for (bool fp16 : {false, true}) {
        for (int pfx : {0, 128}) {
            for (bool tc : {false, true}) {
                const bool expect = !fp16 || (pfx == 0 && tc);
                CHECK(q4_qsa_score_bf16_topk_pool_allowed(fp16, pfx, tc) == expect);
            }
        }
    }
    CHECK(!q4_qsa_score_bf16_topk_pool_allowed(true, -1, true));
    CHECK(q4_qsa_score_bf16_topk_pool_allowed(false, -1, false));

    // Composition with resolve_cuda_idx_pool_fp16_tc_enabled(): explicit STRATA_POLY_IDX_POOL_FP16_TC=0
    // always vetoes BF16 TC on FP16 idx_pool even when tier default + alloc latch are both true.
    using cuda_detail::resolve_cuda_idx_pool_fp16_tc_enabled;
    CHECK(!q4_qsa_score_bf16_topk_pool_allowed(true, 0, resolve_cuda_idx_pool_fp16_tc_enabled("0", true, true)));
    CHECK(q4_qsa_score_bf16_topk_pool_allowed(true, 0, resolve_cuda_idx_pool_fp16_tc_enabled("1", false, false)));
    CHECK(q4_qsa_score_bf16_topk_pool_allowed(true, 0, resolve_cuda_idx_pool_fp16_tc_enabled(nullptr, true, true)));
    CHECK(q4_qsa_score_bf16_topk_pool_allowed(true, 0, resolve_cuda_idx_pool_fp16_tc_enabled(nullptr, false, true)));
    CHECK(!q4_qsa_score_bf16_topk_pool_allowed(true, 0, resolve_cuda_idx_pool_fp16_tc_enabled(nullptr, false, false)));
    CHECK(!q4_qsa_score_bf16_topk_pool_allowed(true, 64, resolve_cuda_idx_pool_fp16_tc_enabled(nullptr, true, true)));
    CHECK(q4_qsa_score_bf16_topk_pool_allowed(false, 64, resolve_cuda_idx_pool_fp16_tc_enabled("0", true, true)));
}

void test_bf16_order_key_exhaustive() {
    // Verify all 65,536 BF16 bit patterns: qNaN/sNaN (+ and -), -inf, +inf, -0.0, +0.0, subnormals, normals.
    std::vector<std::pair<float, uint32_t>> finite_and_inf;
    finite_and_inf.reserve(65536);

    int nan_count = 0;
    for (uint32_t raw = 0; raw < 65536u; ++raw) {
        const uint32_t ord = q4_qsa_bf16_order_u16(raw);
        CHECK(ord >= 1u && ord <= 0xFFFFu);

        // Key must be strictly non-zero even at the worst-case boundary b = 65535 (low16 == 0x0000).
        const uint32_t key_max_b = q4_qsa_block_key_bf16_u32(raw, 65535);
        CHECK(key_max_b != 0u);
        CHECK((key_max_b >> 16) == ord);
        CHECK((key_max_b & 0xFFFFu) == 0u);

        // Tie-breaking: smaller block ID must always produce a strictly larger packed key.
        CHECK(q4_qsa_block_key_bf16_u32(raw, 0) > q4_qsa_block_key_bf16_u32(raw, 1));
        CHECK(q4_qsa_block_key_bf16_u32(raw, 32767) > q4_qsa_block_key_bf16_u32(raw, 32768));
        CHECK(q4_qsa_block_key_bf16_u32(raw, 65534) > key_max_b);

        const uint32_t f32_bits = raw << 16;
        float fv = 0.0f;
        std::memcpy(&fv, &f32_bits, sizeof(fv));
        if (std::isnan(fv)) {
            CHECK(ord == 0x0001u);
            CHECK(key_max_b == 0x00010000u);
            ++nan_count;
        } else {
            finite_and_inf.emplace_back(fv, raw);
        }
    }
    CHECK(nan_count == 254);  // 2 signs x 127 NaN mantissas
    CHECK(q4_qsa_bf16_order_u16(0xFF80u) == 0x007Fu);  // -inf
    CHECK(q4_qsa_bf16_order_u16(0x7F80u) == 0xFF80u);  // +inf
    CHECK(q4_qsa_bf16_order_u16(0x8000u) == 0x8000u);  // -0.0
    CHECK(q4_qsa_bf16_order_u16(0x0000u) == 0x8000u);  // +0.0
    CHECK(q4_qsa_bf16_order_u16(0xFF80u) > 0x0001u);   // -inf strictly above NaN

    // Strict monotonicity across all 65,282 non-NaN BF16 values (including subnormals & +-inf).
    std::sort(finite_and_inf.begin(), finite_and_inf.end(),
              [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
                  return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
              });
    for (size_t i = 1; i < finite_and_inf.size(); ++i) {
        const float f_prev = finite_and_inf[i - 1].first;
        const float f_curr = finite_and_inf[i].first;
        const uint32_t o_prev = q4_qsa_bf16_order_u16(finite_and_inf[i - 1].second);
        const uint32_t o_curr = q4_qsa_bf16_order_u16(finite_and_inf[i].second);
        if (f_prev < f_curr) {
            CHECK(o_prev < o_curr);
        } else {
            // Only -0.0 and +0.0 compare equal in float value.
            CHECK(f_prev == 0.0f && f_curr == 0.0f);
            CHECK(o_prev == o_curr && o_curr == 0x8000u);
        }
    }
    std::printf("  [BF16 order_u16 & block_key_u32 exhaustive 65536] PASS\n");
}

void test_bf16_block_key_u64_exhaustive() {
    // Verify all 65,536 BF16 bit patterns across key block-ID boundaries including 65535 -> 65536 and INT32_MAX.
    constexpr int kTestBlocks[] = {0, 65535, 65536, 81919, 1048575, 0x7FFFFFFF};
    std::vector<std::pair<float, uint32_t>> finite_and_inf;
    finite_and_inf.reserve(65536);

    int nan_count = 0;
    for (uint32_t raw = 0; raw < 65536u; ++raw) {
        const uint32_t ord = q4_qsa_bf16_order_u16(raw);
        uint64_t prev_key = 0ull;
        for (size_t bi = 0; bi < sizeof(kTestBlocks) / sizeof(kTestBlocks[0]); ++bi) {
            const int b = kTestBlocks[bi];
            const uint64_t k = q4_qsa_block_key_bf16_u64(raw, b);
            CHECK(k != 0ull);
            CHECK((k >> 32) == static_cast<uint64_t>(ord));
            CHECK((0xFFFFFFFFu - static_cast<uint32_t>(k & 0xFFFFFFFFull)) == static_cast<uint32_t>(b));
            if (bi > 0) CHECK(prev_key > k);
            prev_key = k;
        }
        // Strict ascending block-ID tie-break across 65535 -> 65536 boundary.
        CHECK(q4_qsa_block_key_bf16_u64(raw, 65535) > q4_qsa_block_key_bf16_u64(raw, 65536));

        const uint32_t f32_bits = raw << 16;
        float fv = 0.0f;
        std::memcpy(&fv, &f32_bits, sizeof(fv));
        if (std::isnan(fv)) {
            CHECK((q4_qsa_block_key_bf16_u64(raw, 0) >> 32) == 0x0001ull);
            CHECK(q4_qsa_block_key_bf16_u64(raw, 0) < q4_qsa_block_key_bf16_u64(0xFF80u, 0x7FFFFFFF));
            ++nan_count;
        } else {
            finite_and_inf.emplace_back(fv, raw);
        }
    }
    CHECK(nan_count == 254);
    CHECK(q4_qsa_block_key_bf16_u64(0x8000u, 65536) == q4_qsa_block_key_bf16_u64(0x0000u, 65536));
    CHECK(q4_qsa_block_key_bf16_u64(0xFF80u, 65536) > q4_qsa_block_key_bf16_u64(0x7FC0u, 0));

    // Strict score monotonicity across all 65,282 non-NaN BF16 values regardless of block ID.
    std::sort(finite_and_inf.begin(), finite_and_inf.end(),
              [](const std::pair<float, uint32_t>& a, const std::pair<float, uint32_t>& b) {
                  return (a.first != b.first) ? (a.first < b.first) : (a.second < b.second);
              });
    for (size_t i = 1; i < finite_and_inf.size(); ++i) {
        const float f_prev = finite_and_inf[i - 1].first;
        const float f_curr = finite_and_inf[i].first;
        const uint32_t r_prev = finite_and_inf[i - 1].second;
        const uint32_t r_curr = finite_and_inf[i].second;
        if (f_prev < f_curr) {
            // Even worst-case block ID (0x7FFFFFFF) with strictly higher score beats b=0 with lower score.
            CHECK(q4_qsa_block_key_bf16_u64(r_prev, 0) < q4_qsa_block_key_bf16_u64(r_curr, 0x7FFFFFFF));
        } else {
            CHECK(f_prev == 0.0f && f_curr == 0.0f);
            CHECK(q4_qsa_block_key_bf16_u64(r_prev, 65536) == q4_qsa_block_key_bf16_u64(r_curr, 65536));
        }
    }
    std::printf("  [BF16 block_key_u64 exhaustive 65536 x 6 block boundaries] PASS\n");
}

void test_policy_and_overrides() {
    cuda_detail::reset_active_cuda_tier_defaults();
    cuda_detail::set_cuda_autotune_override_for_test(-1);
    q4_qsa_score_bf16_topk_set_override(-1);

    CHECK(!q4_qsa_score_bf16_topk_enabled());

    cuda_detail::CudaTierDefaults d{};
    d.cuda_qsa_score_bf16 = true;
    cuda_detail::set_active_cuda_tier_defaults(d);
    cuda_detail::set_cuda_autotune_override_for_test(1);
    CHECK(q4_qsa_score_bf16_topk_enabled());

    // STRATA_CUDA_AUTOTUNE=0 rolls back atomically.
    cuda_detail::set_cuda_autotune_override_for_test(0);
    CHECK(!q4_qsa_score_bf16_topk_enabled());

    // Explicit test overrides win.
    q4_qsa_score_bf16_topk_set_override(1);
    CHECK(q4_qsa_score_bf16_topk_enabled());
    cuda_detail::set_cuda_autotune_override_for_test(1);
    q4_qsa_score_bf16_topk_set_override(0);
    CHECK(!q4_qsa_score_bf16_topk_enabled());

    q4_qsa_score_bf16_topk_set_override(-1);
    cuda_detail::set_cuda_autotune_override_for_test(-1);
    cuda_detail::reset_active_cuda_tier_defaults();
    CHECK(!q4_qsa_score_bf16_topk_enabled());
}

void compute_ref_fp32(const float* d_q, const float* d_pool, const float* d_pfx, int pfx_blocks,
                      float* d_score_f32, int32_t* d_ids_ref, int32_t* d_cnt_ref,
                      int max_blocks, int64_t pos, int rows, cudaStream_t st) {
    // Use production Ada FP16-acc scorer + production q4_qsa_topk_v2 as reference baseline.
    q4_qsa_score_f16acc_ada_override(1);
    q4_qsa_select_v2_override(1);
    const bool sc_ok = (rows > 16)
        ? q4_qsa_score_f16acc_ada_try(d_q, d_pool, d_pfx, pfx_blocks, d_score_f32, max_blocks,
                                      max_blocks, IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, rows, st, nullptr)
        : false;
    if (!sc_ok) {
        // Fallback for rows <= 16: production q4_qsa_score_v2 register scorer.
        QsaKv2Seg seg{};
        seg.idx_pool = d_pfx;
        seg.pfx_blocks = pfx_blocks;
        const bool ok2 = q4_qsa_score_v2(d_q, d_pool, d_score_f32, max_blocks, max_blocks,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, rows, st, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                                         , (pfx_blocks > 0 ? &seg : nullptr)
#endif
                                         );
        CHECK(ok2);
    }
    const bool tk_ok = q4_qsa_topk_v2(d_score_f32, max_blocks, d_ids_ref, SEL_CAP_PROD, d_cnt_ref,
                                      TOP_BLOCKS, IDX_BLOCK, pos, rows, st, nullptr);
    CHECK(tk_ok);
    q4_qsa_score_f16acc_ada_override(-1);
    q4_qsa_select_v2_override(-1);
}

struct OverlapStats {
    double top512_mean = 0.0;
    double top512_min = 100.0;
    double top100_mean = 0.0;
    double top100_min = 100.0;
    double needle_recall = 100.0;
    int contract_errors = 0;
};

OverlapStats evaluate_rows(int rows, int max_blocks, int64_t pos,
                           const std::vector<float>& h_score_ref,
                           const std::vector<int32_t>& ids_ref, const std::vector<int32_t>& cnt_ref,
                           const std::vector<int32_t>& ids_got, const std::vector<int32_t>& cnt_got,
                           const std::vector<int>* planted_needles) {
    OverlapStats st{};
    int active_rows = 0;
    int needle_hits = 0, needle_tot = 0;
    for (int q = 0; q < rows; ++q) {
        const int64_t p = pos + q;
        const int n_kv = static_cast<int>(p + 1);
        const int nv = n_kv / IDX_BLOCK;
        const int32_t* r_ids = ids_ref.data() + static_cast<size_t>(q) * SEL_CAP_PROD;
        const int32_t* g_ids = ids_got.data() + static_cast<size_t>(q) * SEL_CAP_PROD;
        if (!check_row_contract(r_ids, cnt_ref[q], p)) st.contract_errors++;
        if (!check_row_contract(g_ids, cnt_got[q], p)) st.contract_errors++;
        if (nv <= TOP_BLOCKS) {
            if (cnt_ref[q] != cnt_got[q] ||
                std::memcmp(r_ids, g_ids, static_cast<size_t>(cnt_ref[q]) * sizeof(int32_t)) != 0) {
                st.contract_errors++;
            }
            continue;
        }
        active_rows++;
        std::unordered_set<int> set_r, set_g;
        set_r.reserve(TOP_BLOCKS * 2);
        set_g.reserve(TOP_BLOCKS * 2);
        for (int b = 0; b < TOP_BLOCKS; ++b) {
            set_r.insert(r_ids[b * 4] / 4);
            set_g.insert(g_ids[b * 4] / 4);
        }
        int ov = 0;
        for (int blk : set_r) {
            if (set_g.count(blk)) ov++;
        }
        const double pct512 = 100.0 * ov / TOP_BLOCKS;
        st.top512_mean += pct512;
        st.top512_min = std::min(st.top512_min, pct512);

        const float* sc = h_score_ref.data() + static_cast<size_t>(q) * max_blocks;
        std::vector<std::pair<float, int>> ranked;
        ranked.reserve(nv);
        for (int b = 0; b < nv; ++b) ranked.push_back({sc[b], -b});
        std::nth_element(ranked.begin(), ranked.begin() + 100, ranked.end(),
                         [](const auto& a, const auto& b) { return a > b; });
        int h100 = 0;
        for (int i = 0; i < 100; ++i) {
            if (set_g.count(-ranked[i].second)) h100++;
        }
        const double pct100 = 100.0 * h100 / 100.0;
        st.top100_mean += pct100;
        st.top100_min = std::min(st.top100_min, pct100);

        if (planted_needles) {
            for (int nb : *planted_needles) {
                if (nb < nv) {
                    needle_tot++;
                    if (set_g.count(nb)) needle_hits++;
                }
            }
        }
    }
    if (active_rows > 0) {
        st.top512_mean /= active_rows;
        st.top100_mean /= active_rows;
    } else {
        st.top512_mean = 100.0;
        st.top100_mean = 100.0;
    }
    st.needle_recall = (needle_tot > 0) ? (100.0 * needle_hits / needle_tot) : 100.0;
    return st;
}

}  // namespace

int main() {
    test_chunk_planner();
    test_pool_allowed();
    test_bf16_order_key_exhaustive();
    test_bf16_block_key_u64_exhaustive();
#if defined(STRATA_POLY_NO_SM80_CUDA)
    std::printf("poly_qsa_score_bf16_topk_test: SKIP (STRATA_POLY_NO_SM80_CUDA)\n");
    return g_failures ? 1 : 77;
#endif
    test_policy_and_overrides();

    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) {
        std::printf("poly_qsa_score_bf16_topk_test: no CUDA device (host checks PASS, GPU tests skipped)\n");
        return g_failures ? 1 : 77;
    }
    int dev = 0;
    CUDA_CHECK(cudaSetDevice(dev));
    int maj = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev));
    if (maj < 8) {
        std::printf("poly_qsa_score_bf16_topk_test: SM %d < 8 (host checks PASS, GPU tests skipped)\n", maj);
        return g_failures ? 1 : 77;
    }

    cudaStream_t st{};
    CUDA_CHECK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    // ---- 1. Cold CUDA Graph capture safety (must fail closed without poisoning readiness) ----
    q4_qsa_score_bf16_topk_set_override(1);
    {
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        CHECK(!q4_qsa_score_bf16_topk_ready(st));
        cudaGraph_t g_empty = nullptr;
        CUDA_CHECK(cudaStreamEndCapture(st, &g_empty));
        if (g_empty) CUDA_CHECK(cudaGraphDestroy(g_empty));
    }
    // Preload outside capture -> now ready() must be true!
    q4_qsa_score_bf16_topk_preload();
    CHECK(q4_qsa_score_bf16_topk_ready(st));

    // ---- Allocate GPU buffers for up to 81920 blocks (328K) x 64 rows ----
    constexpr int MAX_BLOCKS_U32 = 65536;
    constexpr int MAX_BLOCKS = 81920;
    constexpr int MAX_ROWS = 64;
    constexpr size_t SCRATCH_BYTES = size_t(32) << 20;  // 32 MiB (fits 64 rows x 240 KiB = 15 MiB at 81920 u64!)
    constexpr size_t L2_CAP_BYTES = size_t(64) << 20;

    float* d_q = nullptr;
    float* d_pool = nullptr;
    uint16_t* d_pool_f16 = nullptr;
    float* d_score_ref = nullptr;
    void* d_scratch = nullptr;
    int32_t* d_ids_ref = nullptr;
    int32_t* d_cnt_ref = nullptr;
    int32_t* d_ids_got = nullptr;
    int32_t* d_cnt_got = nullptr;
    int32_t* d_ids_alt = nullptr;
    int32_t* d_cnt_alt = nullptr;

    CUDA_CHECK(cudaMalloc(&d_q, static_cast<size_t>(MAX_ROWS) * IDX_HEADS * IDX_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pool, static_cast<size_t>(MAX_BLOCKS) * IDX_DIM * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_pool_f16, static_cast<size_t>(MAX_BLOCKS) * IDX_DIM * sizeof(uint16_t)));
    CUDA_CHECK(cudaMalloc(&d_score_ref, static_cast<size_t>(MAX_ROWS) * MAX_BLOCKS * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_scratch, SCRATCH_BYTES));
    CUDA_CHECK(cudaMalloc(&d_ids_ref, static_cast<size_t>(MAX_ROWS) * SEL_CAP_PROD * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt_ref, MAX_ROWS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ids_got, static_cast<size_t>(MAX_ROWS) * SEL_CAP_PROD * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt_got, MAX_ROWS * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_ids_alt, static_cast<size_t>(MAX_ROWS) * SEL_CAP_PROD * sizeof(int32_t)));
    CUDA_CHECK(cudaMalloc(&d_cnt_alt, MAX_ROWS * sizeof(int32_t)));

    // ---- 2. Fail-closed runtime guards (> 1048576 blocks, pos overflow, bad args, misalignment, tight scratch) ----
    {
        // nv > kQsaScoreBf16TopkMaxBlocks (1048577 -> >4M safety): MUST fail closed returning false!
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, kQsaScoreBf16TopkMaxBlocks + 1, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, 262100, 32, st));
        // Defensive pos + rows > INT32_MAX - 1 guard: MUST fail closed!
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, kQsaScoreBf16TopkMaxBlocks, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, static_cast<int64_t>(INT32_MAX) - 16, 32, st));
        // Defensive int64 min_sel_cap guard (top_blocks * idx_block = 512 * 4194304 = 2^31 overflows int32): MUST fail closed!
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, 4194304, 65000, 32, st));
        // Wrong top_blocks / idx_heads / idx_dim / idx_block / rows / sel_cap / pos
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, 256,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, 65000, 32, st));
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          8, IDX_DIM, IDX_BLOCK, 65000, 32, st));
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, 64, IDX_BLOCK, 65000, 32, st));
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD - 1, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, 65000, 32, st));
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, -1, 32, st));
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, 65536, 32, st));  // (pos+rows)/4 > max_blocks
        // Misaligned pointers
        CHECK(!q4_qsa_score_bf16_topk_run(d_q + 1, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, 65000, 32, st));
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool + 1, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, 65000, 32, st));
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, static_cast<uint8_t*>(d_scratch) + 4,
                                          SCRATCH_BYTES - 4, L2_CAP_BYTES, d_ids_got, SEL_CAP_PROD, d_cnt_got,
                                          16384, TOP_BLOCKS, IDX_HEADS, IDX_DIM, IDX_BLOCK, 65000, 32, st));
        // Bad 2-seg CoW pointers
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 100, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, 65000, 32, st));
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, nullptr, d_pool, 100, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, 65000, 32, st));
        // Insufficient scratch
        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, 1024u, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, 16384, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, 65000, 32, st));
    }

    // ---- 3. Realistic Gaussian QxK across all depth regimes & non-multiple-of-4 max_blocks ----
    std::mt19937 rng(20260417u);
    std::normal_distribution<float> norm01(0.0f, 1.0f);
    std::vector<float> h_q(static_cast<size_t>(MAX_ROWS) * IDX_HEADS * IDX_DIM);
    std::vector<float> h_pool(static_cast<size_t>(MAX_BLOCKS) * IDX_DIM);
    for (float& x : h_q) x = norm01(rng) * 0.5f;
    for (float& x : h_pool) x = norm01(rng) * 0.5f;

    CUDA_CHECK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    CUDA_CHECK(cudaMemcpyAsync(d_pool, h_pool.data(), h_pool.size() * sizeof(float), cudaMemcpyHostToDevice, st));
    cvt_f32_to_f16_clamped_test_kernel<<<(h_pool.size() + 255) / 256, 256, 0, st>>>(d_pool, d_pool_f16, h_pool.size());
    CUDA_CHECK(cudaStreamSynchronize(st));

    struct Regime {
        const char* name;
        int max_blocks;
        int64_t pos;
        int rows;
    };
    const Regime regimes[] = {
        {"nv<=top_blocks (pos=0)",       512,   0,                         32},
        {"straddle_top_blocks(512->513)", 520,  2032,                      32},
        {"single_pass (nv<=4096)",       4096,  4096 * 4 - 32,             32},
        {"boundary_parts2 (nv=4097)",    4097,  4097 * 4 - 32,             32},
        {"16K_exact (nv=16384)",         16384, 16384 * 4 - 32,            32},
        {"16K_odd (mb=16385)",           16385, 16385 * 4 - 32,            32},
        {"32K_exact (nv=32768)",         32768, 32768 * 4 - 32,            32},
        {"32K_non4 (mb=32771)",          32771, 32771 * 4 - 32,            32},
        {"64K_odd (mb=65535)",           65535, 65535 * 4 - 32,            32},
        {"256K_max (nv=65536, b=65535)", 65536, 65536 * 4 - 64,            64},
        {"u64_boundary_17p (mb=65537)",  65537, 65537 * 4 - 32,            32},
        {"u64_314K (mb=78592, 20p)",     78592, 78592 * 4 - 64,            64},
        {"u64_328K (mb=81920, 20p)",     81920, 81920 * 4 - 64,            64},
    };

    std::vector<float> h_score_ref;
    std::vector<int32_t> h_ids_ref(static_cast<size_t>(MAX_ROWS) * SEL_CAP_PROD);
    std::vector<int32_t> h_cnt_ref(MAX_ROWS);
    std::vector<int32_t> h_ids_got(static_cast<size_t>(MAX_ROWS) * SEL_CAP_PROD);
    std::vector<int32_t> h_cnt_got(MAX_ROWS);
    std::vector<int32_t> h_ids_alt(static_cast<size_t>(MAX_ROWS) * SEL_CAP_PROD);
    std::vector<int32_t> h_cnt_alt(MAX_ROWS);

    for (const auto& tc : regimes) {
        compute_ref_fp32(d_q, d_pool, nullptr, 0, d_score_ref, d_ids_ref, d_cnt_ref,
                         tc.max_blocks, tc.pos, tc.rows, st);
        const bool ok = q4_qsa_score_bf16_topk_run(
            d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
            d_ids_got, SEL_CAP_PROD, d_cnt_got, tc.max_blocks, TOP_BLOCKS,
            IDX_HEADS, IDX_DIM, IDX_BLOCK, tc.pos, tc.rows, st, /*pool_f16=*/false);
        CHECK(ok);
        CUDA_CHECK(cudaStreamSynchronize(st));

        h_score_ref.resize(static_cast<size_t>(tc.rows) * tc.max_blocks);
        CUDA_CHECK(cudaMemcpy(h_score_ref.data(), d_score_ref, h_score_ref.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_ref.data(), d_ids_ref,
                              static_cast<size_t>(tc.rows) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_ref.data(), d_cnt_ref, tc.rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_got.data(), d_ids_got,
                              static_cast<size_t>(tc.rows) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, tc.rows * sizeof(int32_t), cudaMemcpyDeviceToHost));

        const OverlapStats ov = evaluate_rows(tc.rows, tc.max_blocks, tc.pos, h_score_ref,
                                              h_ids_ref, h_cnt_ref, h_ids_got, h_cnt_got, nullptr);
        std::printf("  [%s] Top-512=%.3f%% (min=%.3f%%) Top-100=%.3f%% contract_err=%d\n",
                    tc.name, ov.top512_mean, ov.top512_min, ov.top100_mean, ov.contract_errors);
        CHECK(ov.contract_errors == 0);
        CHECK(ov.top512_mean >= 99.0);
        CHECK(ov.top100_mean == 100.0 && ov.top100_min == 100.0);
    }

    // ---- 4. 2-Segment KV CoW (split + pure-prefix nullptr idx_pool) & pool_f16=true bit-exact parity ----
    {
        const int mb = 16385;
        const int pfx_b = 8192;
        const int64_t pos = static_cast<int64_t>(mb) * IDX_BLOCK - 32;
        const int rows = 32;

        // Baseline single-seg FP32 pool
        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_ref, SEL_CAP_PROD, d_cnt_ref, mb, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, rows, st, false));
        // 2-seg CoW split (pfx = [0..8192), sfx = [8192..16385))
        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool + static_cast<size_t>(pfx_b) * IDX_DIM, d_pool, pfx_b,
                                         d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_got, SEL_CAP_PROD, d_cnt_got, mb, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, rows, st, false));
        // pool_f16 = true (2-seg CoW FP16 pool) -> MUST be 0-bit exact match with FP32 pool!
        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool_f16 + static_cast<size_t>(pfx_b) * IDX_DIM, d_pool_f16, pfx_b,
                                         d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_alt, SEL_CAP_PROD, d_cnt_alt, mb, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, rows, st, true));
        CUDA_CHECK(cudaStreamSynchronize(st));

        CUDA_CHECK(cudaMemcpy(h_ids_ref.data(), d_ids_ref, static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_ref.data(), d_cnt_ref, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_got.data(), d_ids_got, static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_alt.data(), d_ids_alt, static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_alt.data(), d_cnt_alt, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));

        for (int q = 0; q < rows; ++q) {
            CHECK(h_cnt_ref[q] == h_cnt_got[q]);
            CHECK(std::memcmp(h_ids_ref.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                              h_ids_got.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                              static_cast<size_t>(h_cnt_ref[q]) * sizeof(int32_t)) == 0);
            CHECK(h_cnt_ref[q] == h_cnt_alt[q]);
            CHECK(std::memcmp(h_ids_ref.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                              h_ids_alt.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                              static_cast<size_t>(h_cnt_ref[q]) * sizeof(int32_t)) == 0);
        }

        // Pure-prefix CoW (idx_pool == nullptr, conv_blocks <= pfx_blocks)
        const int pfx_mb = 16384;
        const int64_t pfx_pos = static_cast<int64_t>(pfx_mb) * IDX_BLOCK - 32;
        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_ref, SEL_CAP_PROD, d_cnt_ref, pfx_mb, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pfx_pos, rows, st, false));
        CHECK(q4_qsa_score_bf16_topk_run(d_q, nullptr, d_pool, pfx_mb, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_got, SEL_CAP_PROD, d_cnt_got, pfx_mb, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pfx_pos, rows, st, false));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaMemcpy(h_ids_ref.data(), d_ids_ref, static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_ref.data(), d_cnt_ref, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_got.data(), d_ids_got, static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int q = 0; q < rows; ++q) {
            CHECK(h_cnt_ref[q] == h_cnt_got[q]);
            CHECK(std::memcmp(h_ids_ref.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                              h_ids_got.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                              static_cast<size_t>(h_cnt_ref[q]) * sizeof(int32_t)) == 0);
        }
        // ---- 4b. >262K 2-Segment KV CoW (pfx_blocks=65536 split + pool_f16 + pure-prefix nullptr) ----
        {
            const int mb_u64 = 81920;
            const int pfx_u64 = 65536;
            const int64_t pos_u64 = static_cast<int64_t>(mb_u64) * IDX_BLOCK - 32;

            CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                             d_ids_ref, SEL_CAP_PROD, d_cnt_ref, mb_u64, TOP_BLOCKS,
                                             IDX_HEADS, IDX_DIM, IDX_BLOCK, pos_u64, rows, st, false));
            CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool + static_cast<size_t>(pfx_u64) * IDX_DIM, d_pool, pfx_u64,
                                             d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                             d_ids_got, SEL_CAP_PROD, d_cnt_got, mb_u64, TOP_BLOCKS,
                                             IDX_HEADS, IDX_DIM, IDX_BLOCK, pos_u64, rows, st, false));
            CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool_f16 + static_cast<size_t>(pfx_u64) * IDX_DIM, d_pool_f16,
                                             pfx_u64, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                             d_ids_alt, SEL_CAP_PROD, d_cnt_alt, mb_u64, TOP_BLOCKS,
                                             IDX_HEADS, IDX_DIM, IDX_BLOCK, pos_u64, rows, st, true));
            CUDA_CHECK(cudaStreamSynchronize(st));

            CUDA_CHECK(cudaMemcpy(h_ids_ref.data(), d_ids_ref,
                                  static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cnt_ref.data(), d_cnt_ref, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ids_got.data(), d_ids_got,
                                  static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ids_alt.data(), d_ids_alt,
                                  static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cnt_alt.data(), d_cnt_alt, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int q = 0; q < rows; ++q) {
                CHECK(h_cnt_ref[q] == h_cnt_got[q]);
                CHECK(std::memcmp(h_ids_ref.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                                  h_ids_got.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                                  static_cast<size_t>(h_cnt_ref[q]) * sizeof(int32_t)) == 0);
                CHECK(h_cnt_ref[q] == h_cnt_alt[q]);
                CHECK(std::memcmp(h_ids_ref.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                                  h_ids_alt.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                                  static_cast<size_t>(h_cnt_ref[q]) * sizeof(int32_t)) == 0);
            }

            // Pure-prefix CoW at 314K (78592 blocks, idx_pool == nullptr).
            const int pfx_mb_u64 = 78592;
            const int64_t pfx_pos_u64 = static_cast<int64_t>(pfx_mb_u64) * IDX_BLOCK - 32;
            CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                             d_ids_ref, SEL_CAP_PROD, d_cnt_ref, pfx_mb_u64, TOP_BLOCKS,
                                             IDX_HEADS, IDX_DIM, IDX_BLOCK, pfx_pos_u64, rows, st, false));
            CHECK(q4_qsa_score_bf16_topk_run(d_q, nullptr, d_pool, pfx_mb_u64, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                             d_ids_got, SEL_CAP_PROD, d_cnt_got, pfx_mb_u64, TOP_BLOCKS,
                                             IDX_HEADS, IDX_DIM, IDX_BLOCK, pfx_pos_u64, rows, st, false));
            CUDA_CHECK(cudaStreamSynchronize(st));
            CUDA_CHECK(cudaMemcpy(h_ids_ref.data(), d_ids_ref,
                                  static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cnt_ref.data(), d_cnt_ref, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_ids_got.data(), d_ids_got,
                                  static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
            for (int q = 0; q < rows; ++q) {
                CHECK(h_cnt_ref[q] == h_cnt_got[q]);
                CHECK(std::memcmp(h_ids_ref.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                                  h_ids_got.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                                  static_cast<size_t>(h_cnt_ref[q]) * sizeof(int32_t)) == 0);
            }
            std::printf("  [>262K 2-seg CoW (pfx=65536, mb=81920) + pure-prefix (78592) + pool_f16] bit-exact PASS\n");
        }
        std::printf("  [2-seg CoW split + pure-prefix nullptr + pool_f16] bit-exact PASS\n");
    }

    // ---- 5. Heavy-tail attention + 100 planted needles + b=65535 needle + exact-tie zero-query row ----
    {
        std::vector<float> dir_vec(IDX_DIM);
        float dnorm = 0.0f;
        for (float& x : dir_vec) {
            x = norm01(rng);
            dnorm += x * x;
        }
        dnorm = std::sqrt(dnorm);
        for (float& x : dir_vec) x /= dnorm;

        for (int q = 0; q < MAX_ROWS; ++q) {
            for (int h = 0; h < IDX_HEADS; ++h) {
                float* qp = h_q.data() + (static_cast<size_t>(q) * IDX_HEADS + h) * IDX_DIM;
                if (q == 0) {
                    // All-zero query -> exact tie across all 65536 blocks (score=0.0f), forces select_topk_exact_t<u32>
                    // and MUST pick blocks 0..511 strictly ascending!
                    std::fill(qp, qp + IDX_DIM, 0.0f);
                } else {
                    for (int d = 0; d < IDX_DIM; ++d) qp[d] = 1.5f * dir_vec[d] + 0.35f * norm01(rng);
                }
            }
        }
        for (int b = 0; b < MAX_BLOCKS_U32; ++b) {
            float* kp = h_pool.data() + static_cast<size_t>(b) * IDX_DIM;
            const float zipf = 1.0f / std::pow(1.0f + static_cast<float>(b % 4096) * 0.015f, 0.7f);
            const float logn = std::exp(0.55f * norm01(rng)) * 0.30f;
            const float scale = logn + 0.45f * zipf;
            for (int d = 0; d < IDX_DIM; ++d) kp[d] = 0.25f * scale * dir_vec[d] + 0.40f * norm01(rng);
        }
        std::vector<int> needles;
        for (int i = 0; i < 100; ++i) {
            int b = (i == 99) ? 65535 : ((i * 647 + 13) % (MAX_BLOCKS_U32 - 32));
            needles.push_back(b);
            float* kp = h_pool.data() + static_cast<size_t>(b) * IDX_DIM;
            const float boost = (i < 64) ? (4.8f + 0.04f * (64 - i)) : (3.4f + 0.02f * (100 - i));
            for (int d = 0; d < IDX_DIM; ++d) kp[d] = boost * dir_vec[d] + 0.15f * norm01(rng);
        }

        CUDA_CHECK(cudaMemcpyAsync(d_q, h_q.data(), h_q.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pool, h_pool.data(),
                                   static_cast<size_t>(MAX_BLOCKS_U32) * IDX_DIM * sizeof(float),
                                   cudaMemcpyHostToDevice, st));

        const int64_t pos = static_cast<int64_t>(MAX_BLOCKS_U32) * IDX_BLOCK - MAX_ROWS;  // last row hits nv=65536!
        compute_ref_fp32(d_q, d_pool, nullptr, 0, d_score_ref, d_ids_ref, d_cnt_ref,
                         MAX_BLOCKS_U32, pos, MAX_ROWS, st);
        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_got, SEL_CAP_PROD, d_cnt_got, MAX_BLOCKS_U32, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, MAX_ROWS, st, false));
        CUDA_CHECK(cudaStreamSynchronize(st));

        h_score_ref.resize(static_cast<size_t>(MAX_ROWS) * MAX_BLOCKS_U32);
        CUDA_CHECK(cudaMemcpy(h_score_ref.data(), d_score_ref, h_score_ref.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_ref.data(), d_ids_ref,
                              static_cast<size_t>(MAX_ROWS) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_ref.data(), d_cnt_ref, MAX_ROWS * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_got.data(), d_ids_got,
                              static_cast<size_t>(MAX_ROWS) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, MAX_ROWS * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Row 0 (all-equal exact tie): MUST match blocks 0..511 bit-identically with Base_FP32!
        CHECK(h_cnt_ref[0] == h_cnt_got[0]);
        CHECK(std::memcmp(h_ids_ref.data(), h_ids_got.data(),
                          static_cast<size_t>(h_cnt_ref[0]) * sizeof(int32_t)) == 0);
        // Last row (nv=65536, b=65535 is a planted needle!): MUST include token 65535*4+3 = 262143!
        const int last_q = MAX_ROWS - 1;
        CHECK(h_cnt_got[last_q] == TOP_BLOCKS * IDX_BLOCK);
        CHECK(h_ids_got[static_cast<size_t>(last_q) * SEL_CAP_PROD + TOP_BLOCKS * IDX_BLOCK - 1] == 65535 * 4 + 3);

        // Rows 1..63 heavy-tail overlap + 100% planted needle recall
        std::vector<float> sc_sub(h_score_ref.begin() + MAX_BLOCKS_U32, h_score_ref.end());
        std::vector<int32_t> ir_sub(h_ids_ref.begin() + SEL_CAP_PROD, h_ids_ref.end());
        std::vector<int32_t> cr_sub(h_cnt_ref.begin() + 1, h_cnt_ref.end());
        std::vector<int32_t> ig_sub(h_ids_got.begin() + SEL_CAP_PROD, h_ids_got.end());
        std::vector<int32_t> cg_sub(h_cnt_got.begin() + 1, h_cnt_got.end());
        const OverlapStats ov = evaluate_rows(MAX_ROWS - 1, MAX_BLOCKS_U32, pos + 1, sc_sub,
                                              ir_sub, cr_sub, ig_sub, cg_sub, &needles);
        std::printf("  [Heavy-Tail+100Needles+b65535] Top-512=%.3f%% (min=%.3f%%) Top-100=%.3f%% Needles=%.3f%% err=%d\n",
                    ov.top512_mean, ov.top512_min, ov.top100_mean, ov.needle_recall, ov.contract_errors);
        CHECK(ov.contract_errors == 0);
        CHECK(ov.top512_mean >= 99.0);
        CHECK(ov.top100_mean == 100.0 && ov.top100_min == 100.0);
        CHECK(ov.needle_recall == 100.0);
    }

    // ---- 5b. >262K Exact Tie-Break Stress (b=65535/65536 boundary, boundary=400 > 128 forcing select_topk_exact_t<u64>) ----
    {
        constexpr int MB_TIE = 78592;
        constexpr int ROWS_TIE = 32;
        const int64_t pos_tie = static_cast<int64_t>(MB_TIE) * IDX_BLOCK - ROWS_TIE;  // last row hits nv=78592

        // Orthogonal subspaces: dims [0..63] for exact tie test (row 1), dims [64..127] for heavy-tail + needles (rows 2..31).
        std::vector<float> dir2(64);
        float dnorm2 = 0.0f;
        for (float& x : dir2) {
            x = norm01(rng);
            dnorm2 += x * x;
        }
        dnorm2 = std::sqrt(dnorm2);
        for (float& x : dir2) x /= dnorm2;

        for (int q = 0; q < ROWS_TIE; ++q) {
            for (int h = 0; h < IDX_HEADS; ++h) {
                float* qp = h_q.data() + (static_cast<size_t>(q) * IDX_HEADS + h) * IDX_DIM;
                std::fill(qp, qp + IDX_DIM, 0.0f);
                if (q == 0) {
                    // All-zero query -> exact tie across all 78592 blocks (forces select_topk_exact_t<u64> -> blocks 0..511).
                } else if (q == 1) {
                    // Exact binary power-of-two query in dims [0..63], exact zero in dims [64..127].
                    for (int d = 0; d < 64; ++d) qp[d] = 0.125f;
                } else {
                    for (int d = 0; d < 64; ++d) qp[64 + d] = 1.5f * dir2[d] + 0.35f * norm01(rng);
                }
            }
        }
        for (int b = 0; b < MB_TIE; ++b) {
            float* kp = h_pool.data() + static_cast<size_t>(b) * IDX_DIM;
            // Dims [0..63]: 250 top blocks [70000..70249] at +6.0, 400 exact-tied blocks [65324..65723] straddling
            // b=65535/65536 at +3.0 (forcing boundary=400 > 128, keep=262 -> select_topk_exact_t<u64> in merge!),
            // all others at -1.0 (ReLU -> 0.0).
            const float k0 = (b >= 70000 && b < 70250) ? 0.75f
                             : (b >= 65324 && b < 65724) ? 0.375f
                                                         : -0.125f;
            for (int d = 0; d < 64; ++d) kp[d] = k0;

            // Dims [64..127]: heavy-tail Zipf background for rows 2..31.
            const float zipf = 1.0f / std::pow(1.0f + static_cast<float>(b % 4096) * 0.015f, 0.7f);
            const float logn = std::exp(0.55f * norm01(rng)) * 0.30f;
            const float scale = logn + 0.45f * zipf;
            for (int d = 0; d < 64; ++d) kp[64 + d] = 0.25f * scale * dir2[d] + 0.40f * norm01(rng);
        }
        std::vector<int> needles_u64;
        for (int i = 0; i < 100; ++i) {
            int b = (i == 97) ? 65535
                  : (i == 98) ? 65536
                  : (i == 99) ? (MB_TIE - 1)
                              : ((i * 773 + 19) % (MB_TIE - 32));
            needles_u64.push_back(b);
            float* kp = h_pool.data() + static_cast<size_t>(b) * IDX_DIM;
            const float boost = (i < 64) ? (4.8f + 0.04f * (64 - i)) : (3.4f + 0.02f * (100 - i));
            for (int d = 0; d < 64; ++d) kp[64 + d] = boost * dir2[d] + 0.15f * norm01(rng);
        }

        CUDA_CHECK(cudaMemcpyAsync(d_q, h_q.data(), static_cast<size_t>(ROWS_TIE) * IDX_HEADS * IDX_DIM * sizeof(float),
                                   cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pool, h_pool.data(), static_cast<size_t>(MB_TIE) * IDX_DIM * sizeof(float),
                                   cudaMemcpyHostToDevice, st));

        compute_ref_fp32(d_q, d_pool, nullptr, 0, d_score_ref, d_ids_ref, d_cnt_ref,
                         MB_TIE, pos_tie, ROWS_TIE, st);
        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_got, SEL_CAP_PROD, d_cnt_got, MB_TIE, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos_tie, ROWS_TIE, st, false));
        CUDA_CHECK(cudaStreamSynchronize(st));

        h_score_ref.resize(static_cast<size_t>(ROWS_TIE) * MB_TIE);
        CUDA_CHECK(cudaMemcpy(h_score_ref.data(), d_score_ref, h_score_ref.size() * sizeof(float),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_ref.data(), d_ids_ref,
                              static_cast<size_t>(ROWS_TIE) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_ref.data(), d_cnt_ref, ROWS_TIE * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_got.data(), d_ids_got,
                              static_cast<size_t>(ROWS_TIE) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, ROWS_TIE * sizeof(int32_t), cudaMemcpyDeviceToHost));

        // Row 0 (all-zero tie across 78592 blocks): MUST match Base_FP32 bit-identically (blocks 0..511)!
        CHECK(h_cnt_ref[0] == h_cnt_got[0]);
        CHECK(std::memcmp(h_ids_ref.data(), h_ids_got.data(),
                          static_cast<size_t>(h_cnt_ref[0]) * sizeof(int32_t)) == 0);

        // Row 1 (400-way tie crossing b=65535 -> 65536, keep=262): MUST select [65324..65585] U [70000..70249] bit-exact!
        const int32_t* r1_got = h_ids_got.data() + SEL_CAP_PROD;
        const int32_t* r1_ref = h_ids_ref.data() + SEL_CAP_PROD;
        CHECK(h_cnt_got[1] == h_cnt_ref[1]);
        CHECK(std::memcmp(r1_ref, r1_got, static_cast<size_t>(h_cnt_ref[1]) * sizeof(int32_t)) == 0);
        for (int i = 0; i < 262; ++i) {
            CHECK(r1_got[i * 4] == (65324 + i) * 4);
        }
        for (int i = 0; i < 250; ++i) {
            CHECK(r1_got[(262 + i) * 4] == (70000 + i) * 4);
        }

        // Last row (nv=78592, b=78591 is a planted needle!): MUST include token 78591*4+3 = 314367!
        const int last_q = ROWS_TIE - 1;
        CHECK(h_cnt_got[last_q] == TOP_BLOCKS * IDX_BLOCK);
        CHECK(h_ids_got[static_cast<size_t>(last_q) * SEL_CAP_PROD + TOP_BLOCKS * IDX_BLOCK - 1] == (MB_TIE - 1) * 4 + 3);

        // Rows 2..31 heavy-tail overlap + 100% planted needle recall (including b=65535, b=65536, b=78591).
        std::vector<float> sc_sub(h_score_ref.begin() + 2 * MB_TIE, h_score_ref.end());
        std::vector<int32_t> ir_sub(h_ids_ref.begin() + 2 * SEL_CAP_PROD, h_ids_ref.begin() + ROWS_TIE * SEL_CAP_PROD);
        std::vector<int32_t> cr_sub(h_cnt_ref.begin() + 2, h_cnt_ref.begin() + ROWS_TIE);
        std::vector<int32_t> ig_sub(h_ids_got.begin() + 2 * SEL_CAP_PROD, h_ids_got.begin() + ROWS_TIE * SEL_CAP_PROD);
        std::vector<int32_t> cg_sub(h_cnt_got.begin() + 2, h_cnt_got.begin() + ROWS_TIE);
        const OverlapStats ov = evaluate_rows(ROWS_TIE - 2, MB_TIE, pos_tie + 2, sc_sub,
                                              ir_sub, cr_sub, ig_sub, cg_sub, &needles_u64);
        std::printf("  [>262K Exact-Tie(65535/65536)+100Needles+b78591] Top-512=%.3f%% (min=%.3f%%) Top-100=%.3f%% Needles=%.3f%% err=%d\n",
                    ov.top512_mean, ov.top512_min, ov.top100_mean, ov.needle_recall, ov.contract_errors);
        CHECK(ov.contract_errors == 0);
        CHECK(ov.top512_mean >= 99.0);
        CHECK(ov.top100_mean == 100.0 && ov.top100_min == 100.0);
        CHECK(ov.needle_recall == 100.0);
    }

    // ---- 6. Hot CUDA Graph capture + replay parity (bit-exact vs eager, u32 32768 & u64 78592) ----
    for (const int mb : {32768, 78592}) {
        const int rows = 32;
        const int64_t pos = static_cast<int64_t>(mb) * IDX_BLOCK - rows;
        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_ref, SEL_CAP_PROD, d_cnt_ref, mb, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, rows, st, false));
        CUDA_CHECK(cudaStreamSynchronize(st));

        CUDA_CHECK(cudaMemsetAsync(d_ids_got, 0, static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t), st));
        CUDA_CHECK(cudaMemsetAsync(d_cnt_got, 0, rows * sizeof(int32_t), st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CUDA_CHECK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_got, SEL_CAP_PROD, d_cnt_got, mb, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, rows, st, false));
        CUDA_CHECK(cudaStreamEndCapture(st, &graph));
        CUDA_CHECK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
        CUDA_CHECK(cudaGraphLaunch(exec, st));
        CUDA_CHECK(cudaStreamSynchronize(st));
        CUDA_CHECK(cudaGraphExecDestroy(exec));
        CUDA_CHECK(cudaGraphDestroy(graph));

        CUDA_CHECK(cudaMemcpy(h_ids_ref.data(), d_ids_ref, static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_ref.data(), d_cnt_ref, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_ids_got.data(), d_ids_got, static_cast<size_t>(rows) * SEL_CAP_PROD * sizeof(int32_t),
                              cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int q = 0; q < rows; ++q) {
            CHECK(h_cnt_ref[q] == h_cnt_got[q]);
            CHECK(std::memcmp(h_ids_ref.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                              h_ids_got.data() + static_cast<size_t>(q) * SEL_CAP_PROD,
                              static_cast<size_t>(h_cnt_ref[q]) * sizeof(int32_t)) == 0);
        }
        std::printf("  [CUDA Graph capture + replay (mb=%d)] bit-exact PASS\n", mb);
    }

    // ---- 7. Pre-existing sticky CUDA error preservation (fail closed without clobbering) ----
    {
        const int mb = 4096;
        const int rows = 16;
        const int64_t pos = static_cast<int64_t>(mb) * IDX_BLOCK - rows;
        CUDA_CHECK(cudaMemsetAsync(d_cnt_got, 0x5A, rows * sizeof(int32_t), st));
        CUDA_CHECK(cudaStreamSynchronize(st));

        // Inject a benign, thread-local sticky CUDA runtime error without corrupting context.
        const cudaError_t injected = cudaMalloc(nullptr, 16u);
        CHECK(injected == cudaErrorInvalidValue);
        CHECK(cudaPeekAtLastError() == cudaErrorInvalidValue);

        // ready(), preload(), and run() must ALL preserve the sticky error and fail closed.
        CHECK(!q4_qsa_score_bf16_topk_ready(st));
        CHECK(cudaPeekAtLastError() == cudaErrorInvalidValue);

        q4_qsa_score_bf16_topk_preload(st);
        CHECK(cudaPeekAtLastError() == cudaErrorInvalidValue);

        CHECK(!q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                          d_ids_got, SEL_CAP_PROD, d_cnt_got, mb, TOP_BLOCKS,
                                          IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, rows, st, false));
        CHECK(cudaPeekAtLastError() == cudaErrorInvalidValue);

        // Clear the injected error and verify outputs were untouched and normal execution recovers cleanly.
        CHECK(cudaGetLastError() == cudaErrorInvalidValue);
        CHECK(cudaPeekAtLastError() == cudaSuccess);

        CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, rows * sizeof(int32_t), cudaMemcpyDeviceToHost));
        for (int q = 0; q < rows; ++q) {
            CHECK(h_cnt_got[q] == 0x5A5A5A5A);
        }

        CHECK(q4_qsa_score_bf16_topk_ready(st));
        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_got, SEL_CAP_PROD, d_cnt_got, mb, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos, rows, st, false));
        CUDA_CHECK(cudaStreamSynchronize(st));
        std::printf("  [Sticky CUDA error preservation & recovery] PASS\n");
    }

    // ---- 8. 3-level u64 merge tree (c_parts=65 > 64, stride 1 -> 8 -> 64, last_n=1 at b=262144) ----
    {
        constexpr int MB_3LVL = 262145;  // 64 * 4096 + 1 -> c_parts = 65 (3 merge levels with FAN_U64 = 8)
        constexpr int ROWS_3LVL = 4;
        const int64_t pos_3lvl = static_cast<int64_t>(MB_3LVL) * IDX_BLOCK - ROWS_3LVL;

        std::vector<float> h_q3(static_cast<size_t>(ROWS_3LVL) * IDX_HEADS * IDX_DIM, 0.0625f);
        std::vector<float> h_pool3(static_cast<size_t>(MB_3LVL) * IDX_DIM, -0.125f);

        auto plant_block = [&](int b, float k_val) {
            float* kp = h_pool3.data() + static_cast<size_t>(b) * IDX_DIM;
            std::fill(kp, kp + IDX_DIM, k_val);
        };

        // Plant 512 blocks across partitions 0, 7, 8, 32, 63 (all +0.5 except b=262016 at +0.25)
        // plus lone last_n=1 block b=262144 in partition 64 at +1.0 (evicts b=262016 on row q=3!).
        std::vector<int> expect_262144;
        expect_262144.reserve(TOP_BLOCKS);
        for (int b = 100; b < 228; ++b) {
            plant_block(b, 0.5f);
            expect_262144.push_back(b);
        }
        for (int b = 32640; b < 32768; ++b) {
            plant_block(b, 0.5f);
            expect_262144.push_back(b);
        }
        for (int b = 32768; b < 32832; ++b) {
            plant_block(b, 0.5f);
            expect_262144.push_back(b);
        }
        for (int b = 131072; b < 131136; ++b) {
            plant_block(b, 0.5f);
            expect_262144.push_back(b);
        }
        plant_block(262016, 0.25f);
        expect_262144.push_back(262016);
        for (int b = 262017; b < 262144; ++b) {
            plant_block(b, 0.5f);
            expect_262144.push_back(b);
        }
        CHECK(static_cast<int>(expect_262144.size()) == TOP_BLOCKS);

        plant_block(262144, 1.0f);
        std::vector<int> expect_262145;
        expect_262145.reserve(TOP_BLOCKS);
        for (int b : expect_262144) {
            if (b != 262016) expect_262145.push_back(b);
        }
        expect_262145.push_back(262144);
        CHECK(static_cast<int>(expect_262145.size()) == TOP_BLOCKS);

        float* d_pool3 = nullptr;
        CUDA_CHECK(cudaMalloc(&d_pool3, h_pool3.size() * sizeof(float)));
        CUDA_CHECK(cudaMemcpyAsync(d_q, h_q3.data(), h_q3.size() * sizeof(float), cudaMemcpyHostToDevice, st));
        CUDA_CHECK(cudaMemcpyAsync(d_pool3, h_pool3.data(), h_pool3.size() * sizeof(float), cudaMemcpyHostToDevice, st));

        CHECK(q4_qsa_score_bf16_topk_run(d_q, d_pool3, nullptr, 0, d_scratch, SCRATCH_BYTES, L2_CAP_BYTES,
                                         d_ids_got, SEL_CAP_PROD, d_cnt_got, MB_3LVL, TOP_BLOCKS,
                                         IDX_HEADS, IDX_DIM, IDX_BLOCK, pos_3lvl, ROWS_3LVL, st, false));
        CUDA_CHECK(cudaStreamSynchronize(st));

        CUDA_CHECK(cudaMemcpy(h_ids_got.data(), d_ids_got,
                              static_cast<size_t>(ROWS_3LVL) * SEL_CAP_PROD * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaMemcpy(h_cnt_got.data(), d_cnt_got, ROWS_3LVL * sizeof(int32_t), cudaMemcpyDeviceToHost));
        CUDA_CHECK(cudaFree(d_pool3));

        for (int q = 0; q < ROWS_3LVL; ++q) {
            const int64_t p = pos_3lvl + q;
            const int32_t* row_ids = h_ids_got.data() + static_cast<size_t>(q) * SEL_CAP_PROD;
            CHECK(check_row_contract(row_ids, h_cnt_got[q], p));
            const auto& exp = (q == ROWS_3LVL - 1) ? expect_262145 : expect_262144;
            for (int i = 0; i < TOP_BLOCKS; ++i) {
                CHECK(row_ids[i * IDX_BLOCK] == exp[static_cast<size_t>(i)] * IDX_BLOCK);
            }
        }
        std::printf("  [3-level u64 merge tree (c_parts=65, stride 1->8->64, b=262144 last_n=1)] exact PASS\n");
    }

    q4_qsa_score_bf16_topk_set_override(-1);

    CUDA_CHECK(cudaFree(d_q));
    CUDA_CHECK(cudaFree(d_pool));
    CUDA_CHECK(cudaFree(d_pool_f16));
    CUDA_CHECK(cudaFree(d_score_ref));
    CUDA_CHECK(cudaFree(d_scratch));
    CUDA_CHECK(cudaFree(d_ids_ref));
    CUDA_CHECK(cudaFree(d_cnt_ref));
    CUDA_CHECK(cudaFree(d_ids_got));
    CUDA_CHECK(cudaFree(d_cnt_got));
    CUDA_CHECK(cudaFree(d_ids_alt));
    CUDA_CHECK(cudaFree(d_cnt_alt));
    CUDA_CHECK(cudaStreamDestroy(st));

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_qsa_score_bf16_topk_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("poly_qsa_score_bf16_topk_test: PASS\n");
    return 0;
}
