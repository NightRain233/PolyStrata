// src/poly/cuda_hk_flat_prefill_test.cpp - Host-only unit tests for CudaHkFlatState,
// eligibility matrix, VRAM headroom check, 2-span ring-tail planner, and runtime policy gates.
#include "cuda_hk_flat_prefill.hpp"
#include "cuda_hw_topo.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <stdexcept>
#include <vector>

using namespace strata::poly;

namespace {

int g_checks = 0;
int g_failed = 0;

#define CHECK(expr)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(expr)) {                                                           \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #expr); \
            ++g_failed;                                                          \
        }                                                                        \
    } while (0)

// Compile-time verification of constexpr pure helpers.
static_assert(kCudaHkFlatMinRows == 16);
static_assert(kCudaHkFlatMinRefillRows == 256);
static_assert(kCudaHkFlatRefillRatio == 512);
static_assert(kCudaHkFlatHeadroomMarginBytes == (size_t(1024) << 20));
static_assert(cuda_hk_flat_refill_worthwhile(0, 16));
static_assert(!cuda_hk_flat_refill_worthwhile(250000, 47));
static_assert(!cuda_hk_flat_refill_worthwhile(250000, 255));
static_assert(!cuda_hk_flat_refill_worthwhile(250000, 488));   // 488 * 512 = 249856 < 250000
static_assert(cuda_hk_flat_refill_worthwhile(250000, 489));    // 489 * 512 = 250368 >= 250000
static_assert(cuda_hk_flat_refill_worthwhile(250000, 512));
static_assert(cuda_hk_flat_refill_worthwhile(128000, 4096));
static_assert(resolve_cuda_hk_flat_prefill_enabled(-1, true, true));
static_assert(!resolve_cuda_hk_flat_prefill_enabled(-1, false, true));
static_assert(!resolve_cuda_hk_flat_prefill_enabled(-1, true, false));
static_assert(!resolve_cuda_hk_flat_prefill_enabled(0, true, true));
static_assert(resolve_cuda_hk_flat_prefill_enabled(1, false, false));
static_assert(resolve_cuda_hk_slab_pool_enabled(-1, -1, true, true));
static_assert(!resolve_cuda_hk_slab_pool_enabled(-1, -1, false, true));
static_assert(!resolve_cuda_hk_slab_pool_enabled(-1, -1, true, false));
static_assert(!resolve_cuda_hk_slab_pool_enabled(-1, 0, true, true));
static_assert(resolve_cuda_hk_slab_pool_enabled(-1, 1, false, false));
static_assert(!resolve_cuda_hk_slab_pool_enabled(0, 1, true, true));
static_assert(resolve_cuda_hk_slab_pool_enabled(1, 0, false, false));
static_assert(resolve_cuda_hk_opt_prefill_enabled(-1, -1, true, true));
static_assert(!resolve_cuda_hk_opt_prefill_enabled(-1, -1, false, true));
static_assert(!resolve_cuda_hk_opt_prefill_enabled(-1, -1, true, false));
static_assert(!resolve_cuda_hk_opt_prefill_enabled(-1, 0, true, true));
static_assert(resolve_cuda_hk_opt_prefill_enabled(-1, 1, false, false));
static_assert(!resolve_cuda_hk_opt_prefill_enabled(0, 1, true, true));
static_assert(resolve_cuda_hk_opt_prefill_enabled(1, 0, false, false));
static_assert(cuda_hk_plan_ring_tail(0, 4096, 1024).count == 1);
static_assert(cuda_hk_plan_ring_tail(900, 300, 1024).count == 2);
static_assert(cuda_hk_flat_check_headroom(10, 262144, 288, size_t(4) << 30).ok);

CudaHkFlatEligibilityInput make_valid_input() {
    CudaHkFlatEligibilityInput in{};
    in.tier_enabled = true;
    in.batch_hostkv = true;
    in.nvfp4_kv = true;
    in.recording = false;
    in.has_at = false;
    in.is_qsa = true;
    in.hk_mirror_slot = 0;
    in.mirror_initialized = true;
    in.pos = 0;
    in.n = 4096;
    in.max_context = 262144;
    return in;
}

void test_eligibility_and_tier_gate() {
    CHECK(cuda_hk_flat_eligible(make_valid_input()));

    // Exact min-rows boundary: 15 rejected, 16 accepted.
    {
        auto in = make_valid_input();
        in.n = 15;
        CHECK(!cuda_hk_flat_eligible(in));
        in.n = 16;
        CHECK(cuda_hk_flat_eligible(in));
    }

    // Individual fail-closed flags.
    {
        auto in = make_valid_input();
        in.tier_enabled = false;
        CHECK(!cuda_hk_flat_eligible(in));
    }
    {
        auto in = make_valid_input();
        in.batch_hostkv = false;
        CHECK(!cuda_hk_flat_eligible(in));
    }
    {
        auto in = make_valid_input();
        in.nvfp4_kv = false;
        CHECK(!cuda_hk_flat_eligible(in));
    }
    {
        auto in = make_valid_input();
        in.recording = true;
        CHECK(!cuda_hk_flat_eligible(in));
    }
    {
        auto in = make_valid_input();
        in.has_at = true;
        CHECK(!cuda_hk_flat_eligible(in));
    }
    {
        auto in = make_valid_input();
        in.is_qsa = false;
        CHECK(!cuda_hk_flat_eligible(in));
    }
    {
        auto in = make_valid_input();
        in.hk_mirror_slot = -1;
        CHECK(!cuda_hk_flat_eligible(in));
    }
    {
        auto in = make_valid_input();
        in.mirror_initialized = false;
        CHECK(!cuda_hk_flat_eligible(in));
    }
    {
        auto in = make_valid_input();
        in.pos = -1;
        CHECK(!cuda_hk_flat_eligible(in));
    }
    {
        auto in = make_valid_input();
        in.pos = 262144 - 4096;
        in.n = 4096;
        CHECK(cuda_hk_flat_eligible(in));
        in.pos = 262144 - 4095;
        CHECK(!cuda_hk_flat_eligible(in));
        in.pos = std::numeric_limits<int64_t>::max();
        in.max_context = std::numeric_limits<int64_t>::max();
        in.n = 16;
        CHECK(!cuda_hk_flat_eligible(in));
    }

    // Runtime tier & STRATA_CUDA_AUTOTUNE=0 rollback check.
    using namespace strata::poly::cuda_detail;
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    CudaHwTopo topo96{};
    topo96.sm_major = 12;
    topo96.sm_minor = 0;
    topo96.sm_count = 188;
    topo96.total_vram_bytes = 96 * kGiB;
    topo96.host_ram_bytes = 128 * kGiB;

    CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 40 * kGiB;

    const CudaTierDefaults d96 = cuda_tier_defaults(topo96, ctx_res, /*autotune=*/true);
    CHECK(d96.cuda_batch_hk_flat_prefill);
    CHECK(d96.idx_pool_fp16_tc && !d96.idx_pool_fp16);

    set_cuda_hk_flat_prefill_override_for_test(-1);
    set_cuda_autotune_override_for_test(1);
    set_active_cuda_tier_defaults(d96);
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    // Non-CUDA backends (Metal, SYCL, HIP, GFX906) must keep cuda_hk_flat_prefill_enabled() strictly OFF.
    CHECK(!cuda_hk_flat_prefill_enabled());
    set_cuda_hk_flat_prefill_override_for_test(1);
    CHECK(!cuda_hk_flat_prefill_enabled());
    set_cuda_hk_flat_prefill_override_for_test(-1);
#else
    CHECK(cuda_hk_flat_prefill_enabled());

    // STRATA_CUDA_AUTOTUNE=0 disables atomically even before defaults republish.
    set_cuda_autotune_override_for_test(0);
    CHECK(!cuda_hk_flat_prefill_enabled());

    // Explicit test override(1)/(0).
    set_cuda_hk_flat_prefill_override_for_test(1);
    CHECK(cuda_hk_flat_prefill_enabled());
    set_cuda_hk_flat_prefill_override_for_test(0);
    set_cuda_autotune_override_for_test(1);
    CHECK(!cuda_hk_flat_prefill_enabled());
#endif

    // Non-96g tier (e.g. sm89 24G) keeps cuda_batch_hk_flat_prefill strictly OFF.
    CudaHwTopo topo89{};
    topo89.sm_major = 8;
    topo89.sm_minor = 9;
    topo89.sm_count = 128;
    topo89.total_vram_bytes = 24 * kGiB;
    topo89.host_ram_bytes = 64 * kGiB;
    const CudaTierDefaults d89 = cuda_tier_defaults(topo89, ctx_res, /*autotune=*/true);
    CHECK(!d89.cuda_batch_hk_flat_prefill);
    set_cuda_hk_flat_prefill_override_for_test(-1);
    set_active_cuda_tier_defaults(d89);
    CHECK(!cuda_hk_flat_prefill_enabled());

    set_cuda_autotune_override_for_test(-1);
    reset_active_cuda_tier_defaults();
}

void test_headroom_checker() {
    constexpr size_t kMiB = size_t(1) << 20;
    constexpr size_t kGiB = size_t(1) << 30;
    // Qwen4-35B-A3B: 10 QSA layers x 262144 rows x 2 planes x 288 B = 1,509,949,440 B (~1440 MiB).
    const size_t expected_flat = size_t(10) * size_t(262144) * size_t(2) * size_t(288);
    const size_t expected_req = expected_flat + kCudaHkFlatHeadroomMarginBytes;

    // Exact boundary passes; 1 byte short fails closed (e.g. tight 24G GPU).
    const auto r_exact = cuda_hk_flat_check_headroom(10, 262144, 288, expected_req);
    CHECK(r_exact.ok && r_exact.flat_bytes == expected_flat && r_exact.required_bytes == expected_req);

    const auto r_short = cuda_hk_flat_check_headroom(10, 262144, 288, expected_req - 1);
    CHECK(!r_short.ok && r_short.flat_bytes == expected_flat && r_short.required_bytes == expected_req);

    const auto r_low24g = cuda_hk_flat_check_headroom(10, 262144, 288, 1800 * kMiB);
    CHECK(!r_low24g.ok);

    const auto r_96g = cuda_hk_flat_check_headroom(10, 262144, 288, 50 * kGiB);
    CHECK(r_96g.ok);

    // Invalid / overflow inputs fail closed cleanly without UB.
    CHECK(!cuda_hk_flat_check_headroom(0, 262144, 288, 50 * kGiB).ok);
    CHECK(!cuda_hk_flat_check_headroom(10, 0, 288, 50 * kGiB).ok);
    CHECK(!cuda_hk_flat_check_headroom(10, 262144, 0, 50 * kGiB).ok);
    CHECK(!cuda_hk_flat_check_headroom(10, 262144, std::numeric_limits<size_t>::max(), std::numeric_limits<size_t>::max()).ok);
    CHECK(!cuda_hk_flat_check_headroom(10, std::numeric_limits<int64_t>::max(), 288, std::numeric_limits<size_t>::max()).ok);
}

void test_ring_tail_planner() {
    auto verify_plan = [](int64_t pos, int64_t n, int64_t ring, int expected_spans) {
        const auto p = cuda_hk_plan_ring_tail(pos, n, ring);
        CHECK(p.count == expected_spans);
        const int64_t tail = std::min<int64_t>(n, ring);
        const int64_t start = pos + n - tail;
        int64_t covered = 0;
        std::vector<int64_t> ring_vals(static_cast<size_t>(ring), -1);
        std::vector<int> hits(static_cast<size_t>(ring), 0);
        for (int s = 0; s < p.count; ++s) {
            const auto& sp = p.spans[s];
            CHECK(sp.n_rows > 0);
            covered += sp.n_rows;
            for (int64_t i = 0; i < sp.n_rows; ++i) {
                const int64_t src_r = sp.src_row0 + i;
                const int64_t dst_r = sp.dst_row0 + i;
                CHECK(dst_r >= 0 && dst_r < ring);
                ring_vals[static_cast<size_t>(dst_r)] = src_r;
                hits[static_cast<size_t>(dst_r)] += 1;
            }
        }
        CHECK(covered == tail);
        for (int64_t r = start; r < pos + n; ++r) {
            const size_t slot = static_cast<size_t>(r % ring);
            CHECK(hits[slot] == 1 && ring_vals[slot] == r);
        }
    };

    // Invalid inputs -> 0 spans.
    CHECK(cuda_hk_plan_ring_tail(-1, 100, 1024).count == 0);
    CHECK(cuda_hk_plan_ring_tail(0, 0, 1024).count == 0);
    CHECK(cuda_hk_plan_ring_tail(0, 100, 0).count == 0);
    CHECK(cuda_hk_plan_ring_tail(std::numeric_limits<int64_t>::max(), 10, 1024).count == 0);

    // n < ring, no wrap.
    verify_plan(0, 256, 1024, 1);
    verify_plan(500, 100, 1024, 1);
    verify_plan(1024, 512, 1024, 1);

    // n < ring, wrap.
    verify_plan(900, 300, 1024, 2);
    verify_plan(2000, 200, 1024, 2);

    // n == ring, aligned and unaligned.
    verify_plan(0, 1024, 1024, 1);
    verify_plan(4096, 1024, 1024, 1);
    verify_plan(333, 1024, 1024, 2);

    // n > ring, aligned (no wrap) and unaligned (wrap).
    verify_plan(0, 4096, 1024, 1);
    verify_plan(4096, 4096, 1024, 1);
    verify_plan(1500, 2500, 1024, 2);
    verify_plan(257945, 4096, 1024, 2);
}

void test_state_machine_full_lifecycle() {
    CudaHkFlatState st;
    st.init(/*n_qsa_layers=*/3, /*cap_rows=*/16384);
    CHECK(st.owner_seq() == -1 && st.n_qsa_layers() == 3 && st.cap_rows() == 16384);
    CHECK(!st.layer_ready_for_attend(0, 0, 4096));

    // 1. Cold start (pos == 0) + sequential multi-chunk prefill (kUseDirect, 0 DMA).
    for (int l = 0; l < 3; ++l) {
        const auto r0 = st.prepare_layer(l, /*seq=*/0, /*pos=*/0, /*n=*/4096, /*mirror_covers_pos=*/true);
        CHECK(r0.ok && r0.action == CudaHkFlatAction::kResetAtZero);
        CHECK(!st.layer_ready_for_attend(l, 0, 4096));  // not committed yet
        st.commit_layer(l, 0, 4096);
        CHECK(st.layer_ready_for_attend(l, 0, 4096));
    }
    CHECK(st.owner_seq() == 0);

    for (int l = 0; l < 3; ++l) {
        const auto r1 = st.prepare_layer(l, /*seq=*/0, /*pos=*/4096, /*n=*/4096, /*mirror_covers_pos=*/true);
        CHECK(r1.ok && r1.action == CudaHkFlatAction::kUseDirect);
        st.commit_layer(l, 0, 8192);
        CHECK(st.layer_ready_for_attend(l, 0, 8192));
    }

    // 2. Multi-seq BYIELD interleaved prefill:
    //    seq A (0) chunk 0..1 done -> seq B (1) chunk 0 -> seq A (0) chunk 2 (kRefillPrefix!) ->
    //    seq A (0) chunk 3 (kUseDirect!) -> seq B (1) chunk 1 (kRefillPrefix!).
    for (int l = 0; l < 3; ++l) {
        const auto rb0 = st.prepare_layer(l, /*seq=*/1, /*pos=*/0, /*n=*/2048, /*mirror_covers_pos=*/true);
        CHECK(rb0.ok && rb0.action == CudaHkFlatAction::kResetAtZero);
        st.commit_layer(l, 1, 2048);
        CHECK(st.layer_ready_for_attend(l, 1, 2048));
        CHECK(!st.layer_ready_for_attend(l, 0, 8192));
    }
    CHECK(st.owner_seq() == 1);

    // Switch back to seq 0 at pos=8192 -> MUST trigger kRefillPrefix on every layer!
    for (int l = 0; l < 3; ++l) {
        const auto ra2 = st.prepare_layer(l, /*seq=*/0, /*pos=*/8192, /*n=*/4096, /*mirror_covers_pos=*/true);
        CHECK(ra2.ok && ra2.action == CudaHkFlatAction::kRefillPrefix);
        CHECK(!st.layer_ready_for_attend(l, 0, 12288));
        st.commit_layer(l, 0, 12288);
        CHECK(st.layer_ready_for_attend(l, 0, 12288));
    }
    // Next chunk on seq 0 at pos=12288 -> kUseDirect (0 DMA)!
    for (int l = 0; l < 3; ++l) {
        const auto ra3 = st.prepare_layer(l, /*seq=*/0, /*pos=*/12288, /*n=*/4096, /*mirror_covers_pos=*/true);
        CHECK(ra3.ok && ra3.action == CudaHkFlatAction::kUseDirect);
        st.commit_layer(l, 0, 16384);
        CHECK(st.layer_ready_for_attend(l, 0, 16384));
    }
    // Switch back to seq 1 at pos=2048 -> kRefillPrefix!
    for (int l = 0; l < 3; ++l) {
        const auto rb1 = st.prepare_layer(l, /*seq=*/1, /*pos=*/2048, /*n=*/2048, /*mirror_covers_pos=*/true);
        CHECK(rb1.ok && rb1.action == CudaHkFlatAction::kRefillPrefix);
        st.commit_layer(l, 1, 4096);
        CHECK(st.layer_ready_for_attend(l, 1, 4096));
    }

    // 3. Non-zero start position (pos > 0, partial prefix hit):
    //    - mirror_covers_pos == false MUST fail closed AND call invalidate_all()!
    {
        const auto bad = st.prepare_layer(0, /*seq=*/2, /*pos=*/1024, /*n=*/2048, /*mirror_covers_pos=*/false);
        CHECK(!bad.ok);
        CHECK(st.owner_seq() == -1);
        for (int l = 0; l < 3; ++l) CHECK(st.layer_valid_end(l) == -1);
    }
    //    - mirror_covers_pos == true succeeds with kRefillPrefix.
    {
        const auto ok = st.prepare_layer(0, /*seq=*/2, /*pos=*/1024, /*n=*/2048, /*mirror_covers_pos=*/true);
        CHECK(ok.ok && ok.action == CudaHkFlatAction::kRefillPrefix);
        st.commit_layer(0, 2, 3072);
        CHECK(st.layer_ready_for_attend(0, 2, 3072));
        CHECK(!st.layer_ready_for_attend(1, 2, 3072));  // layer 1 still unhydrated
    }

    // 4. Invalidation on store_hk_seq (per-layer via invalidate_layer; untracked draft slot -1 is no-op!)
    //    and whole-seq invalidation on on_reset / on_copy_seq / on_keep_truncate / on_eval_abort.
    st.invalidate_layer(/*untracked_draft_slot=*/-1, /*seq=*/2);
    st.invalidate_layer(/*other_layer=*/1, /*seq=*/2);
    st.invalidate_layer(/*layer0_other_seq=*/0, /*seq=*/5);
    CHECK(st.owner_seq() == 2 && st.layer_ready_for_attend(0, 2, 3072));  // untouched!

    st.invalidate_layer(/*layer=*/0, /*seq=*/2);
    CHECK(st.owner_seq() == 2 && !st.layer_ready_for_attend(0, 2, 3072));  // layer 0 invalidated, owner kept
    {
        // Resuming layer 0 after invalidate_layer MUST trigger kRefillPrefix!
        const auto r = st.prepare_layer(0, 2, 3072, 1024, /*mirror_covers_pos=*/true);
        CHECK(r.ok && r.action == CudaHkFlatAction::kRefillPrefix);
        st.commit_layer(0, 2, 4096);
        CHECK(st.layer_ready_for_attend(0, 2, 4096));
    }

    st.invalidate_seq(/*other_seq=*/5);
    CHECK(st.owner_seq() == 2 && st.layer_ready_for_attend(0, 2, 4096));  // untouched!

    st.invalidate_seq(/*owner=*/2);
    CHECK(st.owner_seq() == -1 && !st.layer_ready_for_attend(0, 2, 4096));

    // After invalidate_seq, resuming seq 2 at pos=4096 MUST trigger kRefillPrefix (never kUseDirect).
    {
        const auto r = st.prepare_layer(0, 2, 4096, 1024, /*mirror_covers_pos=*/true);
        CHECK(r.ok && r.action == CudaHkFlatAction::kRefillPrefix);
        st.commit_layer(0, 2, 5120);
        CHECK(st.layer_ready_for_attend(0, 2, 5120));
    }
    // invalidate_all (on_eval_abort / kv_layout_changed / sync_hot_ring).
    st.invalidate_all();
    CHECK(st.owner_seq() == -1 && st.layer_valid_end(0) == -1);

    // Bounds & commit_layer mismatch checks.
    CHECK(!st.prepare_layer(-1, 0, 0, 16, true).ok);
    CHECK(!st.prepare_layer(3, 0, 0, 16, true).ok);
    CHECK(!st.prepare_layer(0, -1, 0, 16, true).ok);
    CHECK(!st.prepare_layer(0, 0, 16000, 1024, true).ok);  // exceeds cap_rows=16384
    bool threw = false;
    try {
        st.commit_layer(0, 0, 100);  // owner_seq_ is -1 != 0
    } catch (const std::logic_error&) {
        threw = true;
    }
    CHECK(threw);
}

void test_wave2_warm_resume_refill_guard() {
    CudaHkFlatState st;
    st.init(/*n_qsa_layers=*/2, /*cap_rows=*/262144);

    // 1. Cold start pos=0 with n=16 (kCudaHkFlatMinRows) is allowed (zero PCIe refill).
    {
        const auto r0 = st.prepare_layer(0, /*seq=*/0, /*pos=*/0, /*n=*/16, /*mirror_covers_pos=*/true);
        CHECK(r0.ok && r0.action == CudaHkFlatAction::kResetAtZero);
        st.commit_layer(0, 0, 16);
        const auto r1 = st.prepare_layer(1, /*seq=*/0, /*pos=*/0, /*n=*/16, /*mirror_covers_pos=*/true);
        CHECK(r1.ok && r1.action == CudaHkFlatAction::kResetAtZero);
        st.commit_layer(1, 0, 16);
    }

    // 2. Same-owner sequential continuation with n=16 hits kUseDirect (zero PCIe refill).
    {
        const auto rd = st.prepare_layer(0, /*seq=*/0, /*pos=*/16, /*n=*/16, /*mirror_covers_pos=*/true);
        CHECK(rd.ok && rd.action == CudaHkFlatAction::kUseDirect);
        st.commit_layer(0, 0, 32);
        CHECK(st.owner_seq() == 0 && st.layer_valid_end(0) == 32 && st.layer_valid_end(1) == 16);
    }

    // 3. Wave-2 short warm resume on another seq (pos=250000, n=47) MUST be rejected AND MUST preserve
    //    existing owner_seq_=0 and its layer_valid_end_ intact!
    {
        const auto rej = st.prepare_layer(0, /*seq=*/1, /*pos=*/250000, /*n=*/47, /*mirror_covers_pos=*/true);
        CHECK(!rej.ok);
        CHECK(st.owner_seq() == 0);
        CHECK(st.layer_valid_end(0) == 32 && st.layer_valid_end(1) == 16);
        CHECK(st.layer_ready_for_attend(0, 0, 32));
        // Even with mirror_covers_pos == false, non-worthwhile short refill returns false without invalidating owner.
        const auto rej_nomir = st.prepare_layer(0, /*seq=*/1, /*pos=*/250000, /*n=*/47, /*mirror_covers_pos=*/false);
        CHECK(!rej_nomir.ok);
        CHECK(st.owner_seq() == 0 && st.layer_valid_end(0) == 32);
    }

    // 4. Same-owner non-direct small resume (layer 1 at pos=100000 != 16, n=47) is also rejected without wiping layer 0.
    {
        const auto rej_same = st.prepare_layer(1, /*seq=*/0, /*pos=*/100000, /*n=*/47, /*mirror_covers_pos=*/true);
        CHECK(!rej_same.ok);
        CHECK(st.owner_seq() == 0 && st.layer_valid_end(0) == 32 && st.layer_valid_end(1) == 16);
    }

    // 5. Large amortized refills (pos=128000, n=4096 and pos=250000, n=512) proceed with kRefillPrefix.
    {
        const auto ok_128k = st.prepare_layer(0, /*seq=*/1, /*pos=*/128000, /*n=*/4096, /*mirror_covers_pos=*/true);
        CHECK(ok_128k.ok && ok_128k.action == CudaHkFlatAction::kRefillPrefix);
        CHECK(st.owner_seq() == 1 && st.layer_valid_end(0) == -1 && st.layer_valid_end(1) == -1);
        st.commit_layer(0, 1, 132096);
        CHECK(st.layer_ready_for_attend(0, 1, 132096));

        const auto ok_250k = st.prepare_layer(0, /*seq=*/2, /*pos=*/250000, /*n=*/512, /*mirror_covers_pos=*/true);
        CHECK(ok_250k.ok && ok_250k.action == CudaHkFlatAction::kRefillPrefix);
        CHECK(st.owner_seq() == 2);
        st.commit_layer(0, 2, 250512);
        CHECK(st.layer_ready_for_attend(0, 2, 250512));
    }
}

}  // namespace

int main() {
    test_eligibility_and_tier_gate();
    test_headroom_checker();
    test_ring_tail_planner();
    test_state_machine_full_lifecycle();
    test_wave2_warm_resume_refill_guard();
    if (g_failed != 0) {
        std::fprintf(stderr, "poly_cuda_hk_flat_prefill_test: %d/%d checks FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_cuda_hk_flat_prefill_test: ALL %d CHECKS PASSED\n", g_checks);
    return 0;
}
