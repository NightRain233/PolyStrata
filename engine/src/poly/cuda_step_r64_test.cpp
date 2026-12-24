// src/poly/cuda_step_r64_test.cpp - Unit tests for opt-in CUDA R=32..64 decode scaling
// (STRATA_POLY_CUDA_STEP_R64, STRATA_POLY_CUDA_GPU_EMBED), Q4GdnSegs::kMax == 64, and PolyMoeGroups 512-slot layout.
#include "cuda_step_r64.hpp"
#include "moe_grouped.hpp"
#include "qwen4_kernels.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

void test_flags_default_off() {
    using namespace strata::poly;
    check(!parse_cuda_flag_env(nullptr), "parse_cuda_flag_env(nullptr) == false");
    check(!parse_cuda_flag_env(""), "parse_cuda_flag_env(\"\") == false");
    check(!parse_cuda_flag_env("0"), "parse_cuda_flag_env(\"0\") == false");
    check(!parse_cuda_flag_env("false"), "parse_cuda_flag_env(\"false\") == false");
    check(parse_cuda_flag_env("1"), "parse_cuda_flag_env(\"1\") == true");

    // When env vars are unset in test environment, both flags must default OFF.
    const char* kStepEnv = "STRATA_POLY_CUDA_STEP_R64";
    const char* kEmbedEnv = "STRATA_POLY_CUDA_GPU_EMBED";
    if (std::getenv(kStepEnv) == nullptr) {
        check(!cuda_step_r64_enabled(), "cuda_step_r64_enabled() defaults false when unset");
    }
    if (std::getenv(kEmbedEnv) == nullptr) {
        check(!cuda_gpu_embed_enabled(), "cuda_gpu_embed_enabled() defaults false when unset");
    }

    cuda_step_r64_override(1);
    cuda_gpu_embed_override(1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(cuda_step_r64_enabled(), "cuda_step_r64_override(1) enables on CUDA");
    check(cuda_gpu_embed_enabled(), "cuda_gpu_embed_override(1) enables on CUDA");
#else
    check(!cuda_step_r64_enabled(), "cuda_step_r64_enabled() always false on HIP/Metal/SYCL");
    check(!cuda_gpu_embed_enabled(), "cuda_gpu_embed_enabled() always false on HIP/Metal/SYCL");
#endif
    cuda_step_r64_override(0);
    cuda_gpu_embed_override(0);
    check(!cuda_step_r64_enabled(), "cuda_step_r64_override(0) disables");
    check(!cuda_gpu_embed_enabled(), "cuda_gpu_embed_override(0) disables");
    cuda_step_r64_override(-1);
    cuda_gpu_embed_override(-1);

    // Companion wide-R CUDA switches: all 3 must be "1" (fail closed on any missing/0/invalid value).
    check(!parse_cuda_step_r64_companions_env(nullptr, nullptr, nullptr), "companions all unset -> false");
    check(!parse_cuda_step_r64_companions_env("1", nullptr, nullptr), "companions only gr_planes_mma -> false");
    check(!parse_cuda_step_r64_companions_env(nullptr, "1", nullptr), "companions only q8p_wide_tc -> false");
    check(!parse_cuda_step_r64_companions_env(nullptr, nullptr, "1"), "companions only bf16_wide_gemv -> false");
    check(!parse_cuda_step_r64_companions_env("1", "1", nullptr), "companions missing bf16_wide_gemv -> false");
    check(!parse_cuda_step_r64_companions_env("1", nullptr, "1"), "companions missing q8p_wide_tc -> false");
    check(!parse_cuda_step_r64_companions_env(nullptr, "1", "1"), "companions missing gr_planes_mma -> false");
    check(!parse_cuda_step_r64_companions_env("0", "1", "1"), "companions gr_planes_mma=0 -> false");
    check(!parse_cuda_step_r64_companions_env("1", "0", "1"), "companions q8p_wide_tc=0 -> false");
    check(!parse_cuda_step_r64_companions_env("1", "1", "0"), "companions bf16_wide_gemv=0 -> false");
    check(!parse_cuda_step_r64_companions_env("1", "1", ""), "companions empty string -> false");
    check(!parse_cuda_step_r64_companions_env("1", "1", "false"), "companions false string -> false");
    check(parse_cuda_step_r64_companions_env("1", "1", "1"), "companions all 3 set to 1 -> true");

    const bool env_all_on =
        parse_cuda_step_r64_companions_env(std::getenv(kCudaStepR64CompanionEnvs[0]),
                                           std::getenv(kCudaStepR64CompanionEnvs[1]),
                                           std::getenv(kCudaStepR64CompanionEnvs[2]));
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(cuda_step_r64_companions_ready() == env_all_on,
          "cuda_step_r64_companions_ready() matches companion env vars on CUDA");
#else
    (void) env_all_on;
    check(!cuda_step_r64_companions_ready(),
          "cuda_step_r64_companions_ready() always false on HIP/Metal/SYCL");
#endif

    cuda_step_r64_companions_override(1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(cuda_step_r64_companions_ready(), "cuda_step_r64_companions_override(1) enables on CUDA");
#else
    check(!cuda_step_r64_companions_ready(), "cuda_step_r64_companions_ready() always false on HIP/Metal/SYCL");
#endif
    cuda_step_r64_companions_override(0);
    check(!cuda_step_r64_companions_ready(), "cuda_step_r64_companions_override(0) disables");
    cuda_step_r64_companions_override(-1);
}

void test_gdn_and_qsa_segs() {
#if !defined(STRATA_GPU_METAL)
    using namespace strata::poly;
    static_assert(Q4GdnSegs::kMax == 64, "Q4GdnSegs::kMax must be 64");
    static_assert(sizeof(Q4GdnSegs) <= 3072, "Q4GdnSegs must fit kernel parameter budget <= 3072 B");
    static_assert(kQsaSegMaxRows == 64, "kQsaSegMaxRows must be 64");

    Q4GdnSegs segs{};
    segs.n_segs = Q4GdnSegs::kMax;
    for (int i = 0; i < Q4GdnSegs::kMax; ++i) {
        segs.first[i] = i;
        segs.rows[i] = 1;
    }
    check(segs.n_segs == 64, "Q4GdnSegs supports 64 concurrent sequences");
    check(segs.first[63] == 63 && segs.rows[63] == 1, "Q4GdnSegs index 63 accessible");
#endif
}

void test_moe_groups_512_slots() {
    using namespace strata::poly;
    static_assert(kPolyMoeMaxGroupSlots == 512, "kPolyMoeMaxGroupSlots must be 512");
    static_assert(sizeof(PolyMoeGroups) <= kPolyMoeGroupBytes, "PolyMoeGroups fits kPolyMoeGroupBytes");
    static_assert(sizeof(PolyMoeGroups::grp_start[0]) >= 2, "grp_start must be >= uint16_t (no uint8_t overflow)");
    static_assert(sizeof(PolyMoeGroups::ent_slot[0]) >= 2, "ent_slot must be >= uint16_t (no uint8_t overflow)");
    static_assert(sizeof(PolyMoeGroups::ent_tok[0]) >= 2, "ent_tok must be >= uint16_t (no uint8_t overflow)");

    PolyMoeGroups grp{};
    grp.n_groups = kPolyMoeMaxGroupSlots;
    for (int i = 0; i < kPolyMoeMaxGroupSlots; ++i) {
        grp.grp_expert[i] = i % 256;
        grp.grp_start[i] = static_cast<uint16_t>(i);
        grp.ent_slot[i] = static_cast<uint16_t>(i);
        grp.ent_tok[i] = static_cast<uint16_t>(i / 8);
    }
    grp.grp_start[kPolyMoeMaxGroupSlots] = static_cast<uint16_t>(kPolyMoeMaxGroupSlots);
    check(grp.grp_start[512] == 512u, "grp_start holds 512 without overflow");
    check(grp.ent_slot[511] == 511u, "ent_slot holds 511 without overflow");
    check(grp.ent_tok[511] == 63u, "ent_tok holds token 63 for R=64 x 8 experts");
}

void test_step_r64_active_and_cap() {
    using namespace strata::poly;

    // Default OFF -> inactive
    check(!compute_cuda_step_r64_active(false, true, false, false, false, 16, 512, 512, 8, 272),
          "inactive when flag disabled");
    // Partial cache / multi-GPU / dump / non-batch / undersized buffers -> inactive
    check(!compute_cuda_step_r64_active(true, false, false, false, false, 16, 512, 512, 8, 272),
          "inactive when !all_cached");
    check(!compute_cuda_step_r64_active(true, true, true, false, false, 16, 512, 512, 8, 272),
          "inactive when split");
    check(!compute_cuda_step_r64_active(true, true, false, true, false, 16, 512, 512, 8, 272),
          "inactive when next_ != nullptr");
    check(!compute_cuda_step_r64_active(true, true, false, false, true, 16, 512, 512, 8, 272),
          "inactive when dump");
    check(!compute_cuda_step_r64_active(true, true, false, false, false, 0, 512, 512, 8, 272),
          "inactive when batch == 0");
    check(!compute_cuda_step_r64_active(true, true, false, false, false, 16, 31, 512, 8, 272),
          "inactive when rows < 32");
    check(!compute_cuda_step_r64_active(true, true, false, false, false, 16, 512, 31, 8, 272),
          "inactive when buf_rows < 32");
    check(!compute_cuda_step_r64_active(true, true, false, false, false, 16, 512, 512, 0, 272),
          "inactive when n_used == 0");
    check(!compute_cuda_step_r64_active(true, true, false, false, false, 16, 512, 512, 8, 255),
          "inactive when card_rows < 32 * n_used");

    // C=16 BMTP (opt_.batch = 16 -> 17 seqs, most_step = 34, card_rows = 272)
    check(compute_cuda_step_r64_active(true, true, false, false, false, 16, 512, 512, 8, 272),
          "active for C=16 BMTP");
    check(compute_cuda_step_r64_cap(512, 512, 8, 272, kPolyMoeMaxGroupSlots, 34, 34) == 34,
          "cap == 34 for C=16 BMTP (covers full R=32 with 0 dropped draft slots)");

    // Exact R=32 boundary (batch = 15, card_rows = 256)
    check(compute_cuda_step_r64_active(true, true, false, false, false, 15, 512, 512, 8, 256),
          "active at exact R=32 boundary");
    check(compute_cuda_step_r64_cap(512, 512, 8, 256, kPolyMoeMaxGroupSlots, 32, 32) == 32,
          "cap == 32 at exact R=32 boundary");

    // C=32 BMTP (opt_.batch = 32 -> 33 seqs, most_step = 66, card_rows = 528)
    check(compute_cuda_step_r64_active(true, true, false, false, false, 32, 512, 512, 8, 528),
          "active for C=32 BMTP");
    check(compute_cuda_step_r64_cap(512, 512, 8, 528, kPolyMoeMaxGroupSlots, 66, 66) == 64,
          "cap == 64 for C=32 BMTP");

    // C=64 AR (opt_.batch = 64 -> 65 seqs, most_step = 65, card_rows = 520)
    check(compute_cuda_step_r64_active(true, true, false, false, false, 64, 512, 512, 8, 520),
          "active for C=64 AR");
    check(compute_cuda_step_r64_cap(512, 512, 8, 520, kPolyMoeMaxGroupSlots, 65, 65) == 64,
          "cap == 64 for C=64 AR");

    // High n_used (16 experts/tok) bounded by kPolyMoeMaxGroupSlots / n_used == 32 -> still active
    check(compute_cuda_step_r64_active(true, true, false, false, false, 32, 512, 512, 16, 1024,
                                       kPolyMoeMaxGroupSlots, 64, 64),
          "active when n_used == 16 (cap == 32)");
    check(compute_cuda_step_r64_cap(512, 512, 16, 1024, kPolyMoeMaxGroupSlots, 64, 64) == 32,
          "cap == 32 when n_used == 16 (512 / 16)");

    // n_used == 20 -> cap == 512 / 20 == 25 < 32 -> must stay inactive so step_rows_alone() never regresses below 31
    check(compute_cuda_step_r64_cap(512, 512, 20, 1024, kPolyMoeMaxGroupSlots, 64, 64) == 25,
          "cap == 25 when n_used == 20 (512 / 20)");
    check(!compute_cuda_step_r64_active(true, true, false, false, false, 32, 512, 512, 20, 1024,
                                        kPolyMoeMaxGroupSlots, 64, 64),
          "inactive when n_used == 20 (cap < 32)");

    // Undersized wlogits_rows or d_picks_rows (< 32) -> must stay inactive
    check(!compute_cuda_step_r64_active(true, true, false, false, false, 16, 512, 512, 8, 272,
                                        kPolyMoeMaxGroupSlots, 17, 34),
          "inactive when wlogits_rows == 17 (< 32)");
    check(!compute_cuda_step_r64_active(true, true, false, false, false, 16, 512, 512, 8, 272,
                                        kPolyMoeMaxGroupSlots, 34, 17),
          "inactive when d_picks_rows == 17 (< 32)");

    // Companion wide-R switches gate: fail closed when companions_ready == false, active when true.
    check(!compute_cuda_step_r64_active(true, true, false, false, false, 16, 512, 512, 8, 272,
                                        kPolyMoeMaxGroupSlots, 34, 34, /*companions_ready=*/false),
          "inactive when companions_ready == false (falls back to 31-row cap)");
    check(compute_cuda_step_r64_active(true, true, false, false, false, 16, 512, 512, 8, 272,
                                       kPolyMoeMaxGroupSlots, 34, 34, /*companions_ready=*/true),
          "active when all 3 companions are ready");

    cuda_step_r64_override(1);
    cuda_step_r64_companions_override(0);
    check(!compute_cuda_step_r64_active(cuda_step_r64_enabled(), true, false, false, false, 16, 512, 512, 8, 272,
                                        kPolyMoeMaxGroupSlots, 34, 34, cuda_step_r64_companions_ready()),
          "inactive when STEP_R64=1 but companions_override(0)");
    cuda_step_r64_companions_override(1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(compute_cuda_step_r64_active(cuda_step_r64_enabled(), true, false, false, false, 16, 512, 512, 8, 272,
                                       kPolyMoeMaxGroupSlots, 34, 34, cuda_step_r64_companions_ready()),
          "active on CUDA when STEP_R64=1 and companions_override(1)");
#else
    check(!compute_cuda_step_r64_active(cuda_step_r64_enabled(), true, false, false, false, 16, 512, 512, 8, 272,
                                        kPolyMoeMaxGroupSlots, 34, 34, cuda_step_r64_companions_ready()),
          "inactive on non-CUDA even with overrides enabled");
#endif
    cuda_step_r64_companions_override(-1);
    cuda_step_r64_override(-1);

    // Individual buffer caps respected
    check(compute_cuda_step_r64_cap(48, 512, 8, 512, kPolyMoeMaxGroupSlots, 64, 64) == 48, "capped by rows");
    check(compute_cuda_step_r64_cap(512, 40, 8, 512, kPolyMoeMaxGroupSlots, 64, 64) == 40, "capped by buf_rows");
    check(compute_cuda_step_r64_cap(512, 512, 8, 512, kPolyMoeMaxGroupSlots, 36, 64) == 36, "capped by wlogits_rows");
    check(compute_cuda_step_r64_cap(512, 512, 8, 512, kPolyMoeMaxGroupSlots, 64, 35) == 35, "capped by d_picks_rows");
}

}  // namespace

int main() {
    test_flags_default_off();
    test_gdn_and_qsa_segs();
    test_moe_groups_512_slots();
    test_step_r64_active_and_cap();
    if (g_fails != 0) {
        std::fprintf(stderr, "poly_cuda_step_r64_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("poly_cuda_step_r64_test: PASS\n");
    return 0;
}
