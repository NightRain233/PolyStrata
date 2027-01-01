// src/poly/cuda_step_r64_test.cpp - Unit tests for opt-in CUDA R=32..64 decode scaling
// (STRATA_POLY_CUDA_STEP_R64 incl. bmtp/2/nobmtp, STRATA_POLY_CUDA_GPU_EMBED,
// STRATA_POLY_CUDA_GDN_RO_WIDE bmtp/3/nobmtp), Q4GdnSegs::kMax == 64, Q4BatchCommitSegs::kMax == 32,
// Q4StepIndirectMeta 256-row layout, and PolyMoeGroups 512-slot layout.
#include "cuda_hw_topo.hpp"
#include "cuda_step_r64.hpp"
#include "gdn_ro_wide_cuda.cuh"
#include "moe_grouped.hpp"
#include "poly_env.hpp"
#include "qwen4_kernels.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace {

int g_checks = 0;
int g_fails = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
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

void test_step_rmax_env_and_wide_cap() {
    using namespace strata::poly;

    static_assert(kCudaStepR64MaxRows == 64, "kCudaStepR64MaxRows must remain 64");
    static_assert(kCudaStepWideMaxRows == 256, "kCudaStepWideMaxRows must be 256");

    check(parse_cuda_step_rmax_env(nullptr) == 64, "rmax nullptr -> 64");
    check(parse_cuda_step_rmax_env("") == 64, "rmax empty -> 64");
    check(parse_cuda_step_rmax_env("0") == 64, "rmax 0 -> 64");
    check(parse_cuda_step_rmax_env("off") == 64, "rmax off -> 64");
    check(parse_cuda_step_rmax_env("false") == 64, "rmax false -> 64");
    check(parse_cuda_step_rmax_env("-16") == 64, "rmax negative -> 64");
    check(parse_cuda_step_rmax_env("32") == 64, "rmax 32 -> 64");
    check(parse_cuda_step_rmax_env("64") == 64, "rmax 64 -> 64");
    check(parse_cuda_step_rmax_env("96") == 96, "rmax 96 -> 96");
    check(parse_cuda_step_rmax_env("128") == 128, "rmax 128 -> 128");
    check(parse_cuda_step_rmax_env("256") == 256, "rmax 256 -> 256");
    check(parse_cuda_step_rmax_env("512") == 256, "rmax 512 clamps -> 256");
    check(parse_cuda_step_rmax_env("128abc") == 64, "rmax trailing junk -> 64");

    // Tri-state resolve_cuda_step_rmax_limit: explicit env overrides tier default; autotune=0 forces 64.
    check(resolve_cuda_step_rmax_limit(nullptr, true, 64) == 64, "resolve rmax baseline -> 64");
    check(resolve_cuda_step_rmax_limit(nullptr, true, 256) == 256, "resolve rmax tier=256 -> 256");
    check(resolve_cuda_step_rmax_limit("", true, 256) == 256, "resolve rmax empty tier=256 -> 256");
    check(resolve_cuda_step_rmax_limit("64", true, 256) == 64, "resolve rmax explicit 64 overrides tier=256");
    check(resolve_cuda_step_rmax_limit("128", true, 256) == 128, "resolve rmax explicit 128 overrides tier=256");
    check(resolve_cuda_step_rmax_limit(nullptr, false, 256) == 64, "resolve rmax autotune=0 forces 64");
    check(resolve_cuda_step_rmax_limit("256", false, 256) == 64, "resolve rmax autotune=0 overrides env 256");

    if (std::getenv("STRATA_POLY_CUDA_STEP_RMAX") == nullptr) {
        check(cuda_step_rmax_limit() == 64, "cuda_step_rmax_limit() defaults to 64 when unset");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
        cuda_step_rmax_override(-1);
        cuda_step_rmax_reset_env_cache_for_test();
        cuda_detail::set_cuda_autotune_override_for_test(1);
        cuda_detail::CudaTierDefaults d96{};
        d96.cuda_step_rmax = 256;
        cuda_detail::set_active_cuda_tier_defaults(d96);
        check(cuda_step_rmax_limit() == 256, "cuda_step_rmax_limit() reads tier default 256");
        cuda_detail::set_cuda_autotune_override_for_test(0);
        check(cuda_step_rmax_limit() == 64, "cuda_step_rmax_limit() rolls back to 64 on autotune=0");
        cuda_detail::set_cuda_autotune_override_for_test(-1);
        cuda_detail::reset_active_cuda_tier_defaults();
        check(cuda_step_rmax_limit() == 64, "cuda_step_rmax_limit() returns to 64 after tier reset");
#endif
    }

    cuda_step_rmax_override(128);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(cuda_step_rmax_limit() == 128, "cuda_step_rmax_override(128) -> 128 on CUDA");
#else
    check(cuda_step_rmax_limit() == 64, "cuda_step_rmax_limit() always 64 on HIP/Metal/SYCL");
#endif
    cuda_step_rmax_override(256);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(cuda_step_rmax_limit() == 256, "cuda_step_rmax_override(256) -> 256 on CUDA");
#else
    check(cuda_step_rmax_limit() == 64, "cuda_step_rmax_limit() always 64 on HIP/Metal/SYCL");
#endif
    cuda_step_rmax_override(512);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(cuda_step_rmax_limit() == 256, "cuda_step_rmax_override(512) clamps to 256 on CUDA");
#else
    check(cuda_step_rmax_limit() == 64, "cuda_step_rmax_limit() always 64 on HIP/Metal/SYCL");
#endif
    cuda_step_rmax_override(0);
    check(cuda_step_rmax_limit() == 64, "cuda_step_rmax_override(0) forces 64");
    cuda_step_rmax_override(32);
    check(cuda_step_rmax_limit() == 64, "cuda_step_rmax_override(32) forces 64");
    cuda_step_rmax_override(-1);

    // Wide cap equals r64 cap whenever rmax_limit <= 64
    check(compute_cuda_step_wide_cap(512, 512, 8, 528, kPolyMoeMaxGroupSlots, 66, 66, 64) ==
              compute_cuda_step_r64_cap(512, 512, 8, 528, kPolyMoeMaxGroupSlots, 66, 66),
          "wide cap matches r64 cap at rmax=64");
    check(compute_cuda_step_wide_cap(512, 512, 8, 1024, 1024, 128, 128, 128) == 128,
          "wide cap == 128 for R=128");
    check(compute_cuda_step_wide_cap(512, 512, 8, 2048, 2048, 256, 256, 256) == 256,
          "wide cap == 256 for R=256");
    check(compute_cuda_step_wide_cap(512, 512, 8, 4096, 4096, 512, 512, 512) == 256,
          "wide cap clamps rmax > 256 to 256");
    check(compute_cuda_step_wide_cap(512, 512, 8, 1024, 2048, 256, 256, 256) == 128,
          "wide cap bounded by card_rows / n_used");
    check(compute_cuda_step_wide_cap(512, 512, 8, 2048, 2048, 160, 256, 256) == 160,
          "wide cap bounded by wlogits_rows");
    check(compute_cuda_step_wide_cap(512, 512, 8, 2048, 2048, 256, 144, 256) == 144,
          "wide cap bounded by d_picks_rows");

#if !defined(STRATA_GPU_METAL)
    static_assert(sizeof(QsaSegRowMap) == 64, "QsaSegRowMap must remain 64 bytes");
    static_assert(Q4StepIndirectMeta::kMaxRows == 256, "Q4StepIndirectMeta::kMaxRows must be 256");
    static_assert(Q4StepIndirectMeta::kMaxSegs == 256, "Q4StepIndirectMeta::kMaxSegs must be 256");
    static_assert(Q4StepIndirectMeta::kRowChunks == 4, "Q4StepIndirectMeta::kRowChunks must be 4");
    static_assert(offsetof(Q4StepIndirectMeta, row_map) == 0, "row_map must stay at offset 0");
    static_assert(sizeof(Q4StepIndirectMeta::gdn_first[0]) == 2, "gdn_first must be uint16_t");

    Q4StepIndirectMeta meta{};
    meta.n_gdn_segs = Q4StepIndirectMeta::kMaxSegs;
    for (int r = 0; r < Q4StepIndirectMeta::kMaxRows; ++r) {
        const uint8_t sid = static_cast<uint8_t>((r * 7 + 3) & 255);
        if (r < kQsaSegMaxRows) meta.row_map.slot[r] = sid;
        meta.row_chunks[r >> 6].slot[r & 63] = sid;
        meta.gdn_first[r] = static_cast<uint16_t>(r);
        meta.gdn_rows[r] = 1;
    }
    check(meta.gdn_first[255] == 255u, "gdn_first[255] holds 255 without uint8_t wrap");
    check(meta.row_chunks[0].slot[0] == meta.row_map.slot[0], "row_chunks[0] matches row_map");
    check(meta.row_chunks[3].slot[63] == static_cast<uint8_t>((255 * 7 + 3) & 255),
          "row_chunks[3].slot[63] holds row 255 seq");
#endif
}

void test_bmtp_r64_tokens_and_budget() {
    using namespace strata::poly;

    // STRATA_POLY_CUDA_STEP_R64 token matrix for step-R64 and batch-MTP R64 cap lift.
    check(parse_cuda_step_r64_env(nullptr) == -1, "parse_cuda_step_r64_env(nullptr) == -1");
    check(parse_cuda_step_r64_env("") == -1, "parse_cuda_step_r64_env(\"\") == -1");
    check(parse_cuda_step_r64_env("1") == 1, "parse_cuda_step_r64_env(\"1\") == 1");
    check(parse_cuda_step_r64_env("2") == 1, "parse_cuda_step_r64_env(\"2\") == 1");
    check(parse_cuda_step_r64_env("bmtp") == 1, "parse_cuda_step_r64_env(\"bmtp\") == 1");
    check(parse_cuda_step_r64_env("BMTP") == 1, "parse_cuda_step_r64_env(\"BMTP\") == 1");
    check(parse_cuda_step_r64_env("nobmtp") == 1, "parse_cuda_step_r64_env(\"nobmtp\") == 1");
    check(parse_cuda_step_r64_env("0") == 0, "parse_cuda_step_r64_env(\"0\") == 0");
    check(parse_cuda_step_r64_env("0,bmtp") == 0, "parse_cuda_step_r64_env(\"0,bmtp\") == 0");
    check(parse_cuda_step_r64_env("false") == 0, "parse_cuda_step_r64_env(\"false\") == 0");

    check(parse_cuda_bmtp_r64_env(nullptr) == -1, "parse_cuda_bmtp_r64_env(nullptr) == -1");
    check(parse_cuda_bmtp_r64_env("") == -1, "parse_cuda_bmtp_r64_env(\"\") == -1");
    check(parse_cuda_bmtp_r64_env("1") == -1, "parse_cuda_bmtp_r64_env(\"1\") == -1 (defer to tier)");
    check(parse_cuda_bmtp_r64_env("2") == 1, "parse_cuda_bmtp_r64_env(\"2\") == 1");
    check(parse_cuda_bmtp_r64_env("bmtp") == 1, "parse_cuda_bmtp_r64_env(\"bmtp\") == 1");
    check(parse_cuda_bmtp_r64_env("BMTP") == 1, "parse_cuda_bmtp_r64_env(\"BMTP\") == 1");
    check(parse_cuda_bmtp_r64_env("0,bmtp") == 1, "parse_cuda_bmtp_r64_env(\"0,bmtp\") == 1");
    check(parse_cuda_bmtp_r64_env("0") == 0, "parse_cuda_bmtp_r64_env(\"0\") == 0");
    check(parse_cuda_bmtp_r64_env("nobmtp") == 0, "parse_cuda_bmtp_r64_env(\"nobmtp\") == 0");
    check(parse_cuda_bmtp_r64_env("NoBmTp") == 0, "parse_cuda_bmtp_r64_env(\"NoBmTp\") == 0");
    check(parse_cuda_bmtp_r64_env("other") == -1, "parse_cuda_bmtp_r64_env(\"other\") == -1");

    const char* raw_step = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_STEP_R64");
    if (raw_step == nullptr) {
        check(!cuda_bmtp_r64_enabled(), "cuda_bmtp_r64_enabled() defaults false when unset");
    }

    cuda_bmtp_r64_override(1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(cuda_bmtp_r64_enabled(), "cuda_bmtp_r64_override(1) enables on CUDA");
#else
    check(!cuda_bmtp_r64_enabled(), "cuda_bmtp_r64_enabled() always false on HIP/Metal/SYCL");
#endif
    cuda_bmtp_r64_override(0);
    check(!cuda_bmtp_r64_enabled(), "cuda_bmtp_r64_override(0) disables");
    cuda_bmtp_r64_override(-1);

    // Default-OFF (cuda_bmtp_r64_active == false, rmax == 64): capped at 32.
    check(compute_bmtp_step_cap(64, false, 64) == 32, "default-OFF step cap == 32 for step_rows_alone=64");
    check(compute_bmtp_step_cap(31, false, 64) == 31, "default-OFF step cap == 31 for step_rows_alone=31");
    check(compute_bmtp_row_budget(64, 32, false) == 0, "default-OFF budget == 0 at active_seqs=32");
    check(compute_bmtp_row_budget(64, 16, false) == 16, "default-OFF budget == 16 at active_seqs=16");
    check(compute_bmtp_row_budget(31, 16, false) == 15, "default-OFF budget == 15 for step_rows_alone=31");

    // Opt-in BMTP R64 (cuda_bmtp_r64_active == true, rmax == 64): lifted up to min(step_rows_alone, 64).
    check(compute_bmtp_step_cap(64, true, 64) == 64, "opt-in step cap == 64 for step_rows_alone=64");
    check(compute_bmtp_step_cap(128, true, 64) == 64, "opt-in step cap clamps to 64 when rmax == 64");
    check(compute_bmtp_row_budget(64, 32, true) == 32, "opt-in budget == 32 for C=32 BMTP (R=64)");
    check(compute_bmtp_row_budget(48, 32, true) == 16, "opt-in budget == 16 for step_rows_alone=48, C=32");
    check(compute_bmtp_row_budget(64, 64, true) == 0, "opt-in budget == 0 for active_seqs=64");
    check(compute_bmtp_row_budget(64, 65, true) == 0, "opt-in budget == 0 for active_seqs=65");

    // Wide RMAX (> 64) precedence: always preserves full step_rows_alone regardless of cuda_bmtp_r64_active.
    check(compute_bmtp_step_cap(128, false, 128) == 128, "rmax=128 preserves step_rows_alone=128 even when BMTP_R64=0");
    check(compute_bmtp_step_cap(128, true, 128) == 128, "rmax=128 preserves step_rows_alone=128 when BMTP_R64=1");
    check(compute_bmtp_row_budget(128, 32, false, 128) == 96, "rmax=128 budget == 96 at active_seqs=32");

    // Combined gating: BMTP R64 requires both cuda_bmtp_r64_enabled() AND cuda_step_r64_active().
    const auto eval_bmtp_active = []() {
        const bool step_active = compute_cuda_step_r64_active(
            cuda_step_r64_enabled(), true, false, false, false, 32, 512, 512, 8, 528,
            kPolyMoeMaxGroupSlots, 66, 66, cuda_step_r64_companions_ready());
        return cuda_bmtp_r64_enabled() && step_active;
    };
    cuda_step_r64_override(1);
    cuda_step_r64_companions_override(1);
    cuda_bmtp_r64_override(0);
    check(!eval_bmtp_active(), "STEP_R64=1 without BMTP_R64 keeps BMTP R64 inactive");
    cuda_step_r64_override(0);
    cuda_bmtp_r64_override(1);
    check(!eval_bmtp_active(), "BMTP_R64=1 without STEP_R64 keeps BMTP R64 inactive");
    cuda_step_r64_override(1);
    cuda_step_r64_companions_override(0);
    check(!eval_bmtp_active(), "BMTP_R64=1 + STEP_R64=1 without companions keeps BMTP R64 inactive");
    cuda_step_r64_companions_override(1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(eval_bmtp_active(), "BMTP_R64=1 + STEP_R64=1 + companions active on CUDA");
    check(compute_bmtp_row_budget(64, 32, eval_bmtp_active()) == 32, "unlocks C=32 BMTP budget=32 on CUDA");
#else
    check(!eval_bmtp_active(), "BMTP_R64 stays inactive on HIP/Metal/SYCL");
#endif
    cuda_bmtp_r64_override(-1);
    cuda_step_r64_companions_override(-1);
    cuda_step_r64_override(-1);
}

void test_bmtp_gdn_ro_tokens_and_step_active() {
    using namespace strata::poly;
    static_assert(SeqStates::kMax == 32, "SeqStates::kMax must be 32");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    static_assert(Q4BatchCommitSegs::kMax == 32, "Q4BatchCommitSegs::kMax must be 32");
#endif

    // STRATA_POLY_CUDA_GDN_RO_WIDE token matrix for bmtp GDN RO verify (isolated from wide=1).
    check(parse_cuda_bmtp_gdn_ro_env(nullptr) == -1, "parse_cuda_bmtp_gdn_ro_env(nullptr) == -1");
    check(parse_cuda_bmtp_gdn_ro_env("") == -1, "parse_cuda_bmtp_gdn_ro_env(\"\") == -1");
    check(parse_cuda_bmtp_gdn_ro_env("1") == -1, "parse_cuda_bmtp_gdn_ro_env(\"1\") == -1 (defer to tier)");
    check(parse_cuda_bmtp_gdn_ro_env("bmtp") == 1, "parse_cuda_bmtp_gdn_ro_env(\"bmtp\") == 1");
    check(parse_cuda_bmtp_gdn_ro_env("BMTP") == 1, "parse_cuda_bmtp_gdn_ro_env(\"BMTP\") == 1");
    check(parse_cuda_bmtp_gdn_ro_env("3") == 1, "parse_cuda_bmtp_gdn_ro_env(\"3\") == 1");
    check(parse_cuda_bmtp_gdn_ro_env("nobmtp") == 0, "parse_cuda_bmtp_gdn_ro_env(\"nobmtp\") == 0");
    check(parse_cuda_bmtp_gdn_ro_env("0") == 0, "parse_cuda_bmtp_gdn_ro_env(\"0\") == 0");
    check(parse_cuda_bmtp_gdn_ro_env("other") == -1, "parse_cuda_bmtp_gdn_ro_env(\"other\") == -1");
    // Isolation: "bmtp" and "3" must NOT enable cuda_gdn_ro_wide (which requires exact "1").
    check(!parse_cuda_gdn_ro_wide_env("bmtp"), "bmtp token keeps gdn_ro_wide false");
    check(!parse_cuda_gdn_ro_wide_env("3"), "3 token keeps gdn_ro_wide false");
    check(parse_cuda_gdn_ro_wide_env("1"), "1 token keeps gdn_ro_wide true");

    if (strata::poly::env::env_str("STRATA_POLY_CUDA_GDN_RO_WIDE") == nullptr) {
        check(!cuda_bmtp_gdn_ro_enabled(), "cuda_bmtp_gdn_ro_enabled() defaults false when unset");
    }

    // Positive step eligibility cases.
    check(compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, false,
                                               1, 1, 32, 64),
          "bmtp_gdn_ro active at n_seqs=1, total_rows=1");
    check(compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, false,
                                               16, 24, 32, 64),
          "bmtp_gdn_ro active at mixed n_seqs=16, total_rows=24");
    check(compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, false,
                                               32, 64, 32, 64),
          "bmtp_gdn_ro active at full C=32 BMTP R=64 boundary");

    // Negative boolean gates (fail closed).
    check(!compute_cuda_bmtp_gdn_ro_step_active(false, true, true, true, false, false, false, false, false,
                                                32, 64, 32, 64),
          "bmtp_gdn_ro inactive when flag_on == false");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, false, true, true, false, false, false, false, false,
                                                32, 64, 32, 64),
          "bmtp_gdn_ro inactive when stash_ready == false");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, false, true, false, false, false, false, false,
                                                32, 64, 32, 64),
          "bmtp_gdn_ro inactive when has_guesses == false");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, false, false, false, false, false, false,
                                                32, 32, 32, 64),
          "bmtp_gdn_ro inactive when any_guess == false");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, true, false, false, false, false,
                                                16, 32, 32, 64),
          "bmtp_gdn_ro inactive when is_multi == true");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, true, false, false, false,
                                                16, 32, 32, 64),
          "bmtp_gdn_ro inactive when split == true");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, true, false, false,
                                                16, 32, 32, 64),
          "bmtp_gdn_ro inactive when has_next == true");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, true, false,
                                                16, 32, 32, 64),
          "bmtp_gdn_ro inactive when has_pass == true");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, true,
                                                16, 32, 32, 64),
          "bmtp_gdn_ro inactive when any_image == true");

    // Sequence & row bounds.
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, false,
                                                0, 2, 32, 64),
          "bmtp_gdn_ro inactive when n_seqs == 0");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, false,
                                                33, 64, 32, 64),
          "bmtp_gdn_ro inactive when n_seqs == 33 (> max_seqs 32)");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, false,
                                                1, 0, 32, 64),
          "bmtp_gdn_ro inactive when total_rows == 0");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, false,
                                                32, 65, 32, 64),
          "bmtp_gdn_ro inactive when total_rows == 65 (> max_rows 64)");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, false,
                                                1, 2, 0, 64),
          "bmtp_gdn_ro inactive when max_seqs == 0");
    check(!compute_cuda_bmtp_gdn_ro_step_active(true, true, true, true, false, false, false, false, false,
                                                1, 2, 32, 0),
          "bmtp_gdn_ro inactive when max_rows == 0");

    // Override checks respecting CUDA vs non-CUDA compilation.
    cuda_bmtp_gdn_ro_override(0);
    check(!compute_cuda_bmtp_gdn_ro_step_active(cuda_bmtp_gdn_ro_enabled(), true, true, true, false, false,
                                                false, false, false, 32, 64, 32, 64),
          "bmtp_gdn_ro inactive with override(0)");
    cuda_bmtp_gdn_ro_override(1);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    check(compute_cuda_bmtp_gdn_ro_step_active(cuda_bmtp_gdn_ro_enabled(), true, true, true, false, false,
                                               false, false, false, 32, 64, 32, 64),
          "bmtp_gdn_ro active on CUDA with override(1)");
#else
    check(!compute_cuda_bmtp_gdn_ro_step_active(cuda_bmtp_gdn_ro_enabled(), true, true, true, false, false,
                                                false, false, false, 32, 64, 32, 64),
          "bmtp_gdn_ro stays inactive on HIP/Metal/SYCL even with override(1)");
#endif
    cuda_bmtp_gdn_ro_override(-1);
}

}  // namespace

int main() {
    test_flags_default_off();
    test_gdn_and_qsa_segs();
    test_moe_groups_512_slots();
    test_step_r64_active_and_cap();
    test_step_rmax_env_and_wide_cap();
    test_bmtp_r64_tokens_and_budget();
    test_bmtp_gdn_ro_tokens_and_step_active();
    if (g_fails != 0) {
        std::fprintf(stderr, "poly_cuda_step_r64_test: %d/%d failure(s)\n", g_fails, g_checks);
        return 1;
    }
    std::printf("poly_cuda_step_r64_test: PASS (%d checks)\n", g_checks);
    return 0;
}
