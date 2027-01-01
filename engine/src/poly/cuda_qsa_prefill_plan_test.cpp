// src/poly/cuda_qsa_prefill_plan_test.cpp - Host unit tests for pure decoupled L2-resident
// QSA prefill planner (cuda_qsa_prefill_plan.hpp). Zero GPU required.
#include "cuda_hw_topo.hpp"
#include "cuda_qsa_prefill_plan.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>

using namespace strata::poly;

namespace {

int g_failures = 0;

#define CHECK(expr)                                                                                  \
    do {                                                                                             \
        if (!(expr)) {                                                                               \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr);                     \
            ++g_failures;                                                                            \
        }                                                                                            \
    } while (0)

void test_l2_cap_floats() {
    CHECK(kCudaQsaScoreL2FallbackBytes == (size_t(128) << 20));
    CHECK(kCudaQsaScoreL2CapFloats == (size_t(16) << 20));
    CHECK(cuda_qsa_l2_cap_floats(size_t(128) << 20) == (size_t(16) << 20));  // 128 MiB L2 -> 64 MiB (16 Mi floats)
    CHECK(cuda_qsa_l2_cap_floats(size_t(72) << 20) == (size_t(9) << 20));    // 72 MiB L2 -> 36 MiB (9 Mi floats)
    CHECK(cuda_qsa_l2_cap_floats(size_t(32) << 20) == (size_t(4) << 20));    // 32 MiB L2 -> 16 MiB (4 Mi floats)
    CHECK(cuda_qsa_l2_cap_floats(0u) == (size_t(16) << 20));                 // 0 -> fallback 128 MiB -> 64 MiB
    CHECK(cuda_qsa_l2_cap_floats(4u) == (size_t(1) << 20));                  // tiny non-zero -> 1 Mi float floor
}

void test_awork_floats() {
    constexpr int kStage = 32;
    constexpr int kHead = 16;
    constexpr int kDim = 256;

    CHECK(cuda_qsa_awork_floats(0, kHead, kDim, kStage) == 0u);
    CHECK(cuda_qsa_awork_floats(31, kHead, kDim, kStage) == 0u);
    CHECK(cuda_qsa_awork_floats(-1, kHead, kDim, kStage) == 0u);
    CHECK(cuda_qsa_awork_floats(4096, 0, kDim, kStage) == 0u);
    CHECK(cuda_qsa_awork_floats(4096, kHead, 0, kStage) == 0u);

    // 4096: heads = 4096*16*256 = 16,777,216 -> 16777216 + 8388608 + 1 + 3*4096*16 = 25,362,433
    CHECK(cuda_qsa_awork_floats(4096, kHead, kDim, kStage) == 25362433u);
    // 16384: heads = 67,108,864 -> 67108864 + 33554432 + 1 + 3*16384*16 = 101,449,729
    CHECK(cuda_qsa_awork_floats(16384, kHead, kDim, kStage) == 101449729u);
}

void test_fail_closed_guards() {
    alignas(16) float score_dummy[4] = {};
    alignas(16) float awork_dummy[4] = {};
    constexpr size_t kScore16M = size_t(16) << 20;
    const size_t kAwork4K = cuda_qsa_awork_floats(4096, 16, 256, 32);

    // tier_enabled = false (AUTOTUNE=0 rollback)
    CHECK(!plan_cuda_qsa_decoupled(false, false, false, false, 2048, 54272, 4096, 2051, true,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    // is_recording = true
    CHECK(!plan_cuda_qsa_decoupled(true, true, false, false, 2048, 54272, 4096, 2051, true,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    // has_at = true
    CHECK(!plan_cuda_qsa_decoupled(true, false, true, false, 2048, 54272, 4096, 2051, true,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    // is_hk_rec = true
    CHECK(!plan_cuda_qsa_decoupled(true, false, false, true, 2048, 54272, 4096, 2051, true,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    // n_qsa <= 16
    CHECK(!plan_cuda_qsa_decoupled(true, false, false, false, 16, 54272, 4096, 2051, true,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    CHECK(!plan_cuda_qsa_decoupled(true, false, false, false, 0, 54272, 4096, 2051, true,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    // n_qsa > buf_rows
    CHECK(!plan_cuda_qsa_decoupled(true, false, false, false, 4097, 54272, 4096, 2051, true,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    // max_blocks <= 0 / qsa_sel_cap <= 0 / !sel_ptrs_ok / null score_ptr / score_floats == 0
    CHECK(!plan_cuda_qsa_decoupled(true, false, false, false, 2048, 0, 4096, 2051, true,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    CHECK(!plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 0, true,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    CHECK(!plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 2051, false,
                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    CHECK(!plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 2051, true,
                                   nullptr, kScore16M, awork_dummy, kAwork4K, true)
               .active);
    CHECK(!plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 2051, true,
                                   score_dummy, 0, awork_dummy, kAwork4K, true)
               .active);

    // Unaligned awork_ falls back cleanly to score_ptr (never uses unaligned awork_), aligned down to 32 rows.
    const auto p_unaligned = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 2051, true,
                                                     score_dummy, kScore16M, awork_dummy, kAwork4K, false);
    CHECK(p_unaligned.active);
    CHECK(p_unaligned.score_buf == score_dummy);
    CHECK(p_unaligned.score_cap == kScore16M);
    CHECK(p_unaligned.score_chunk == 288);
    CHECK((p_unaligned.score_chunk % 32) == 0);

    // Null awork_ falls back cleanly to score_ptr
    const auto p_null_aw = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 2051, true,
                                                   score_dummy, kScore16M, nullptr, kAwork4K, true);
    CHECK(p_null_aw.active);
    CHECK(p_null_aw.score_buf == score_dummy);
    CHECK(p_null_aw.score_cap == kScore16M);
    CHECK(p_null_aw.score_chunk == 288);
}

void test_regimes() {
    alignas(16) float score_dummy[4] = {};
    alignas(16) float awork_dummy[4] = {};
    constexpr size_t kScore16M = size_t(16) << 20;   // 16,777,216 floats (64 MiB)
    constexpr size_t kScore128M = size_t(128) << 20; // 134,217,728 floats (512 MiB, e.g. 256K dense_sf)
    const size_t kAwork4K = cuda_qsa_awork_floats(4096, 16, 256, 32);    // 25,362,433 floats (~96.75 MiB)
    const size_t kAwork16K = cuda_qsa_awork_floats(16384, 16, 256, 32);  // 101,449,729 floats (~387 MiB)
    const size_t kCap128M = cuda_qsa_l2_cap_floats(size_t(128) << 20);   // 16 Mi floats (64 MiB)
    const size_t kCap72M = cuda_qsa_l2_cap_floats(size_t(72) << 20);     // 9 Mi floats (36 MiB)
    const size_t kCap32M = cuda_qsa_l2_cap_floats(size_t(32) << 20);     // 4 Mi floats (16 MiB)

    // 1. Single-chunk 4K solo (n_qsa=4096, max_blocks=1024 -> 4 Mi floats):
    //    fits inside both score_floats and L2 cap on 128M, 72M, and 32M L2 -> MUST stay inactive (byte-identical).
    for (size_t cap : {kCap128M, kCap72M, kCap32M}) {
        const auto p_4k = plan_cuda_qsa_decoupled(true, false, false, false, 4096, 1024, 4096, 2051, true,
                                                  score_dummy, kScore16M, awork_dummy, kAwork4K, true, cap);
        CHECK(!p_4k.active);
    }

    // 2. Concurrent 217K cold-suffix (n_qsa=2048, max_blocks=54272, buf_rows=4096):
    //    default 50% of 128 MiB L2 = 16 Mi floats -> fit=309 -> CTA-32 aligned score_chunk=288.
    const auto p_217k = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 2051, true,
                                                score_dummy, kScore16M, awork_dummy, kAwork4K, true);
    CHECK(p_217k.active);
    CHECK(p_217k.score_buf == awork_dummy);
    CHECK(p_217k.score_cap == kCap128M);
    CHECK(p_217k.score_chunk == 288);
    CHECK((p_217k.score_chunk % 32) == 0);
    CHECK(static_cast<size_t>(p_217k.score_chunk) * 54272u <= kCap128M);

    // 3. Concurrent 256K cold-suffix (n_qsa=2048, max_blocks=65536, buf_rows=4096):
    //    128 MiB L2 -> 16 Mi floats -> score_chunk=256; 72 MiB L2 -> 9 Mi -> fit=144 -> 128; 32 MiB L2 -> 4 Mi -> 64.
    const auto p_256k_128 = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 65536, 4096, 2051, true,
                                                    score_dummy, kScore16M, awork_dummy, kAwork4K, true, kCap128M);
    CHECK(p_256k_128.active);
    CHECK(p_256k_128.score_buf == awork_dummy);
    CHECK(p_256k_128.score_cap == kCap128M);
    CHECK(p_256k_128.score_chunk == 256);
    CHECK(static_cast<size_t>(p_256k_128.score_chunk) * 65536u <= kCap128M);

    const auto p_256k_72 = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 65536, 4096, 2051, true,
                                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true, kCap72M);
    CHECK(p_256k_72.active);
    CHECK(p_256k_72.score_cap == kCap72M);
    CHECK(p_256k_72.score_chunk == 128);
    CHECK((p_256k_72.score_chunk % 32) == 0);
    CHECK(static_cast<size_t>(p_256k_72.score_chunk) * 65536u <= kCap72M);

    const auto p_256k_32 = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 65536, 4096, 2051, true,
                                                   score_dummy, kScore16M, awork_dummy, kAwork4K, true, kCap32M);
    CHECK(p_256k_32.active);
    CHECK(p_256k_32.score_cap == kCap32M);
    CHECK(p_256k_32.score_chunk == 64);
    CHECK((p_256k_32.score_chunk % 32) == 0);
    CHECK(static_cast<size_t>(p_256k_32.score_chunk) * 65536u <= kCap32M);

    // 4. Solo 256K (n_qsa=16384, max_blocks=65536, buf_rows=16384, awork_floats=101.4M):
    //    clamps eff_cap to 50% of 128 MiB L2 (64 MiB) -> score_chunk=256.
    const auto p_solo256k = plan_cuda_qsa_decoupled(true, false, false, false, 16384, 65536, 16384, 2051, true,
                                                    score_dummy, kScore16M, awork_dummy, kAwork16K, true);
    CHECK(p_solo256k.active);
    CHECK(p_solo256k.score_buf == awork_dummy);
    CHECK(p_solo256k.score_cap == kCap128M);
    CHECK(p_solo256k.score_chunk == 256);
    CHECK(static_cast<size_t>(p_solo256k.score_chunk) * 65536u <= kCap128M);

    // 5. Large score_floats (e.g. 512 MiB score_ on 256K where n_qsa <= base_q_chunk, yet n_qsa*mb > l2_cap):
    //    MUST still activate L2-resident chunking rather than spilling 512 MiB through L2!
    const auto p_big_sf = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 65536, 4096, 2051, true,
                                                  score_dummy, kScore128M, awork_dummy, kAwork4K, true, kCap128M);
    CHECK(p_big_sf.active);
    CHECK(p_big_sf.score_buf == score_dummy);
    CHECK(p_big_sf.score_cap == kCap128M);
    CHECK(p_big_sf.score_chunk == 256);

    const auto p_big_sf_72 = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 65536, 4096, 2051, true,
                                                     score_dummy, kScore128M, awork_dummy, kAwork4K, true, kCap72M);
    CHECK(p_big_sf_72.active);
    CHECK(p_big_sf_72.score_buf == score_dummy);
    CHECK(p_big_sf_72.score_cap == kCap72M);
    CHECK(p_big_sf_72.score_chunk == 128);

    // 6. CTA-32 alignment boundaries:
    //    (a) fit < 32: keep exact fit (never round down to 0).
    const auto p_fit_lt32 = plan_cuda_qsa_decoupled(true, false, false, false, 128, 140000, 4096, 2051, true,
                                                    score_dummy, kScore16M, awork_dummy, kAwork4K, true, kCap32M);
    CHECK(p_fit_lt32.active);
    CHECK(p_fit_lt32.score_chunk == static_cast<int>(kCap32M / 140000u));  // 29 < 32
    CHECK(p_fit_lt32.score_chunk == 29);

    //    (b) fit >= n_qsa (when score_floats forced chunking but awork + L2 cap fits all n_qsa): exact n_qsa.
    const auto p_fit_ge_n = plan_cuda_qsa_decoupled(true, false, false, false, 100, 65536, 4096, 2051, true,
                                                    score_dummy, size_t(1) << 20, awork_dummy, kAwork4K, true, kCap128M);
    CHECK(p_fit_ge_n.active);
    CHECK(p_fit_ge_n.score_chunk == 100);

    //    (c) 32 <= fit < n_qsa (fit=35, n_qsa=100): rounds down to 32.
    const auto p_fit_35 = plan_cuda_qsa_decoupled(true, false, false, false, 100, 119000, 4096, 2051, true,
                                                  score_dummy, size_t(1) << 20, awork_dummy, kAwork4K, true, kCap32M);
    CHECK(p_fit_35.active);
    CHECK((kCap32M / 119000u) == 35u);
    CHECK(p_fit_35.score_chunk == 32);

    // 7. Extreme max_blocks > l2_cap_floats fallback: falls back to cand_cap when cand_cap >= max_blocks,
    //    and fails closed when cand_cap < max_blocks.
    const int extreme_mb = static_cast<int>(kCap128M + 1024u);
    const auto p_ext_ok = plan_cuda_qsa_decoupled(true, false, false, false, 64, extreme_mb, 16384, 2051, true,
                                                  score_dummy, kScore16M, awork_dummy, kAwork16K, true);
    CHECK(p_ext_ok.active);
    CHECK(p_ext_ok.score_buf == awork_dummy);
    CHECK(p_ext_ok.score_cap == kAwork16K);
    CHECK(p_ext_ok.score_chunk == static_cast<int>(kAwork16K / static_cast<size_t>(extreme_mb)));

    const int impossible_mb = static_cast<int>(kAwork16K + 1u);
    const auto p_ext_fail = plan_cuda_qsa_decoupled(true, false, false, false, 64, impossible_mb, 16384, 2051, true,
                                                    score_dummy, kScore16M, awork_dummy, kAwork16K, true);
    CHECK(!p_ext_fail.active);

    // 8. L2-parameterized caps for Ada sm_89 (with CTA-32 non-final chunk alignment):
    //    - cap_mib == 0 / negative -> kCudaQsaScoreL2CapFloats (64 MiB = 16 Mi floats, 50% of 128 MiB L2)
    //    - cap_mib == 56 (RTX 4090 D 72 MiB L2) -> 14 Mi floats (56 MiB)
    //    - cap_mib == 24 (RTX 4060 Ti 32 MiB L2) -> 6 Mi floats (24 MiB)
    CHECK(cuda_qsa_score_l2_cap_floats(0) == kCudaQsaScoreL2CapFloats);
    CHECK(cuda_qsa_score_l2_cap_floats(-1) == kCudaQsaScoreL2CapFloats);
    const size_t kCap56M = cuda_qsa_score_l2_cap_floats(56);
    const size_t kCap24M = cuda_qsa_score_l2_cap_floats(24);
    CHECK(kCap56M == (size_t(14) << 20));
    CHECK(kCap24M == (size_t(6) << 20));

    // RTX 4090 D (72 MiB L2 -> 56 MiB cap = 14 Mi floats) at 64K / 128K / 212K (n_qsa=2048, buf_rows=2048):
    const size_t kAwork2K = cuda_qsa_awork_floats(2048, 16, 256, 32);
    const auto p4090_64k = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 16384, 2048, 2051, true,
                                                   score_dummy, kScore16M, awork_dummy, kAwork2K, true, kCap56M);
    CHECK(p4090_64k.active && p4090_64k.score_cap == kCap56M && p4090_64k.score_chunk == 896);
    const auto p4090_128k = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 32768, 2048, 2051, true,
                                                    score_dummy, kScore16M, awork_dummy, kAwork2K, true, kCap56M);
    CHECK(p4090_128k.active && p4090_128k.score_cap == kCap56M && p4090_128k.score_chunk == 448);
    const auto p4090_212k = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 2048, 2051, true,
                                                    score_dummy, kScore16M, awork_dummy, kAwork2K, true, kCap56M);
    CHECK(p4090_212k.active && p4090_212k.score_cap == kCap56M && p4090_212k.score_chunk == 256);

    // RTX 4060 Ti (32 MiB L2 -> 24 MiB cap = 6 Mi floats) at 64K / 128K / 212K (n_qsa=2048, buf_rows=2048):
    const auto p4060_64k = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 16384, 2048, 2051, true,
                                                   score_dummy, kScore16M, awork_dummy, kAwork2K, true, kCap24M);
    CHECK(p4060_64k.active && p4060_64k.score_cap == kCap24M && p4060_64k.score_chunk == 384);
    const auto p4060_128k = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 32768, 2048, 2051, true,
                                                    score_dummy, kScore16M, awork_dummy, kAwork2K, true, kCap24M);
    CHECK(p4060_128k.active && p4060_128k.score_cap == kCap24M && p4060_128k.score_chunk == 192);
    const auto p4060_212k = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 2048, 2051, true,
                                                    score_dummy, kScore16M, awork_dummy, kAwork2K, true, kCap24M);
    CHECK(p4060_212k.active && p4060_212k.score_cap == kCap24M && p4060_212k.score_chunk == 96);
}

void test_enable_override_and_tier_gate() {
    cuda_detail::reset_active_cuda_tier_defaults();
    q4_cuda_qsa_decoupled_override(-1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    CHECK(!q4_cuda_qsa_decoupled_enabled());
    CHECK(q4_cuda_qsa_score_l2_cap_floats() == kCudaQsaScoreL2CapFloats);
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(128) << 20) == (size_t(16) << 20));
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(72) << 20) == (size_t(9) << 20));
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(32) << 20) == (size_t(4) << 20));

    cuda_detail::CudaTierDefaults d{};
    d.cuda_qsa_decoupled_prefill = true;
    d.cuda_qsa_score_l2_cap_mib = 56;
    cuda_detail::set_active_cuda_tier_defaults(d);
    CHECK(q4_cuda_qsa_decoupled_enabled());
    CHECK(q4_cuda_qsa_score_l2_cap_floats() == (size_t(14) << 20));
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(72) << 20) == (size_t(14) << 20));

    d.cuda_qsa_score_l2_cap_mib = 24;
    cuda_detail::set_active_cuda_tier_defaults(d);
    CHECK(q4_cuda_qsa_score_l2_cap_floats() == (size_t(6) << 20));
    CHECK(q4_cuda_qsa_score_l2_cap_floats(size_t(32) << 20) == (size_t(6) << 20));

    q4_cuda_qsa_decoupled_override(0);
    CHECK(!q4_cuda_qsa_decoupled_enabled());

    cuda_detail::reset_active_cuda_tier_defaults();
    CHECK(q4_cuda_qsa_score_l2_cap_floats() == kCudaQsaScoreL2CapFloats);
    q4_cuda_qsa_decoupled_override(1);
    CHECK(q4_cuda_qsa_decoupled_enabled());

    q4_cuda_qsa_decoupled_override(-1);
    CHECK(!q4_cuda_qsa_decoupled_enabled());
#else
    CHECK(!q4_cuda_qsa_decoupled_enabled());
    CHECK(q4_cuda_qsa_score_l2_cap_floats() == kCudaQsaScoreL2CapFloats);

    cuda_detail::CudaTierDefaults d{};
    d.cuda_qsa_decoupled_prefill = true;
    d.cuda_qsa_score_l2_cap_mib = 56;
    cuda_detail::set_active_cuda_tier_defaults(d);
    CHECK(!q4_cuda_qsa_decoupled_enabled());
    CHECK(q4_cuda_qsa_score_l2_cap_floats() == kCudaQsaScoreL2CapFloats);
    cuda_detail::reset_active_cuda_tier_defaults();

    q4_cuda_qsa_decoupled_override(1);
    CHECK(!q4_cuda_qsa_decoupled_enabled());

    q4_cuda_qsa_decoupled_override(0);
    CHECK(!q4_cuda_qsa_decoupled_enabled());

    q4_cuda_qsa_decoupled_override(-1);
    CHECK(!q4_cuda_qsa_decoupled_enabled());
#endif
}

}  // namespace

int main() {
    test_l2_cap_floats();
    test_awork_floats();
    test_fail_closed_guards();
    test_regimes();
    test_enable_override_and_tier_gate();

    if (g_failures > 0) {
        std::fprintf(stderr, "poly_cuda_qsa_prefill_plan_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("poly_cuda_qsa_prefill_plan_test: PASS\n");
    return 0;
}
