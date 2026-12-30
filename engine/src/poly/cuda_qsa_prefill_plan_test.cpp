// src/poly/cuda_qsa_prefill_plan_test.cpp - Host unit tests for pure decoupled L2-resident
// QSA prefill planner (cuda_qsa_prefill_plan.hpp). Zero GPU required.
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

    // Unaligned awork_ falls back cleanly to score_ptr (never uses unaligned awork_)
    const auto p_unaligned = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 2051, true,
                                                     score_dummy, kScore16M, awork_dummy, kAwork4K, false);
    CHECK(p_unaligned.active);
    CHECK(p_unaligned.score_buf == score_dummy);
    CHECK(p_unaligned.score_cap == kScore16M);
    CHECK(p_unaligned.score_chunk == static_cast<int>(kScore16M / 54272u));

    // Null awork_ falls back cleanly to score_ptr
    const auto p_null_aw = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 2051, true,
                                                   score_dummy, kScore16M, nullptr, kAwork4K, true);
    CHECK(p_null_aw.active);
    CHECK(p_null_aw.score_buf == score_dummy);
    CHECK(p_null_aw.score_cap == kScore16M);
}

void test_regimes() {
    alignas(16) float score_dummy[4] = {};
    alignas(16) float awork_dummy[4] = {};
    constexpr size_t kScore16M = size_t(16) << 20;  // 16,777,216 floats (64 MiB)
    const size_t kAwork4K = cuda_qsa_awork_floats(4096, 16, 256, 32);    // 25,362,433 floats (~96.75 MiB)
    const size_t kAwork16K = cuda_qsa_awork_floats(16384, 16, 256, 32);  // 101,449,729 floats (~387 MiB)

    // 1. Single-chunk 4K solo (n_qsa=4096, max_blocks=1024, score_floats=16M):
    //    baseline already executes in 1 coupled chunk -> MUST stay inactive (byte-identical).
    const auto p_4k = plan_cuda_qsa_decoupled(true, false, false, false, 4096, 1024, 4096, 2051, true,
                                              score_dummy, kScore16M, awork_dummy, kAwork4K, true);
    CHECK(!p_4k.active);

    // 2. Concurrent 217K cold-suffix (n_qsa=2048, max_blocks=54272, buf_rows=4096):
    //    MUST pick awork_, score_chunk=467, score_chunk * max_blocks <= 104 MiB (kCudaQsaScoreL2CapFloats).
    const auto p_217k = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 54272, 4096, 2051, true,
                                                score_dummy, kScore16M, awork_dummy, kAwork4K, true);
    CHECK(p_217k.active);
    CHECK(p_217k.score_buf == awork_dummy);
    CHECK(p_217k.score_cap == kAwork4K);
    CHECK(p_217k.score_chunk == 467);
    CHECK(static_cast<size_t>(p_217k.score_chunk) * 54272u <= kCudaQsaScoreL2CapFloats);

    // 3. Concurrent 256K cold-suffix (n_qsa=2048, max_blocks=65536, buf_rows=4096):
    //    MUST pick awork_ (25,362,433 = 387 * 65536 + 1 floats), score_chunk=387.
    const auto p_256k = plan_cuda_qsa_decoupled(true, false, false, false, 2048, 65536, 4096, 2051, true,
                                                score_dummy, kScore16M, awork_dummy, kAwork4K, true);
    CHECK(p_256k.active);
    CHECK(p_256k.score_buf == awork_dummy);
    CHECK(p_256k.score_cap == kAwork4K);
    CHECK(p_256k.score_chunk == 387);
    CHECK(static_cast<size_t>(p_256k.score_chunk) * 65536u <= kCudaQsaScoreL2CapFloats);

    // 4. Solo 256K (n_qsa=16384, max_blocks=65536, buf_rows=16384, awork_floats=101.4M):
    //    MUST clamp eff_cap to kCudaQsaScoreL2CapFloats (104 MiB) -> score_chunk=416 (never spills 128 MiB L2).
    const auto p_solo256k = plan_cuda_qsa_decoupled(true, false, false, false, 16384, 65536, 16384, 2051, true,
                                                    score_dummy, kScore16M, awork_dummy, kAwork16K, true);
    CHECK(p_solo256k.active);
    CHECK(p_solo256k.score_buf == awork_dummy);
    CHECK(p_solo256k.score_cap == kCudaQsaScoreL2CapFloats);
    CHECK(p_solo256k.score_chunk == 416);
    CHECK(static_cast<size_t>(p_solo256k.score_chunk) * 65536u <= kCudaQsaScoreL2CapFloats);

    // 5. Extreme max_blocks > l2_cap_floats fallback: falls back to cand_cap when cand_cap >= max_blocks,
    //    and fails closed when cand_cap < max_blocks.
    const int extreme_mb = static_cast<int>(kCudaQsaScoreL2CapFloats + 1024u);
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
}

void test_enable_override_and_tier_gate() {
    cuda_detail::reset_active_cuda_tier_defaults();
    q4_cuda_qsa_decoupled_override(-1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    CHECK(!q4_cuda_qsa_decoupled_enabled());

    cuda_detail::CudaTierDefaults d{};
    d.cuda_qsa_decoupled_prefill = true;
    cuda_detail::set_active_cuda_tier_defaults(d);
    CHECK(q4_cuda_qsa_decoupled_enabled());

    q4_cuda_qsa_decoupled_override(0);
    CHECK(!q4_cuda_qsa_decoupled_enabled());

    cuda_detail::reset_active_cuda_tier_defaults();
    q4_cuda_qsa_decoupled_override(1);
    CHECK(q4_cuda_qsa_decoupled_enabled());

    q4_cuda_qsa_decoupled_override(-1);
    CHECK(!q4_cuda_qsa_decoupled_enabled());
#else
    CHECK(!q4_cuda_qsa_decoupled_enabled());

    cuda_detail::CudaTierDefaults d{};
    d.cuda_qsa_decoupled_prefill = true;
    cuda_detail::set_active_cuda_tier_defaults(d);
    CHECK(!q4_cuda_qsa_decoupled_enabled());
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
