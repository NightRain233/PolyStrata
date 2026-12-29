// src/poly/cuda_vmm_inplace_resize_test.cpp - Host-only unit tests for O(delta) in-place
// CUDA VMM expert-cache resize policy and byte-delta math (STRATA_POLY_CUDA_VMM_INPLACE_RESIZE).

#include "cuda_vmm_inplace_resize.hpp"

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace {

using strata::poly::CudaVmmInplaceEligibility;
using strata::poly::CudaVmmInplacePlan;
using strata::poly::CudaVmmInplacePlanInput;
using strata::poly::CudaVmmPostCacheInput;
using strata::poly::CudaVmmResizeAction;
using strata::poly::compute_unprofiled_draft_seed_75p;
using strata::poly::cuda_vmm_inplace_remaining_post_cache_bytes;
using strata::poly::cuda_vmm_inplace_resize_eligible;
using strata::poly::plan_cuda_vmm_inplace_resize;
using strata::poly::resolve_cuda_vmm_inplace_resize;

int g_failures = 0;

void check_impl(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "cuda_vmm_inplace_resize_test:%d: FAILED: %s\n", line, expr);
        ++g_failures;
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)

constexpr size_t kMiB = size_t(1) << 20;
constexpr size_t kGiB = size_t(1) << 30;
constexpr size_t kPiece = 64 * kMiB;
constexpr size_t kGrain = 2 * kMiB;

constexpr CudaVmmInplaceEligibility make_eligible() noexcept {
    CudaVmmInplaceEligibility e{};
    e.enabled = true;
    e.vmm = true;
    e.has_exp = true;
    e.slab_experts = false;
    e.mxfp8_mode_changed = false;
    e.all_cached = false;
    e.freeze_experts = false;
    e.prompt_lent = false;
    e.work_lent = false;
    e.stage_decode_lent = false;
    e.stage_trims = false;
    e.stage_full = 0;
    e.stage_bytes = 0;
    return e;
}

static_assert(cuda_vmm_inplace_resize_eligible(make_eligible()));
static_assert(cuda_vmm_inplace_remaining_post_cache_bytes(
                  CudaVmmPostCacheInput{16 * kMiB, 48 * kMiB, 32 * kMiB, 128 * kMiB, 0, 0, 0, -1, false, false}) ==
              (16 + 48 + 32 + 128) * kMiB);
static_assert(cuda_vmm_inplace_remaining_post_cache_bytes(
                  CudaVmmPostCacheInput{16 * kMiB, 48 * kMiB, 32 * kMiB, 128 * kMiB, 0, 0, 0, -1, true, false}) ==
              (16 + 128) * kMiB);
static_assert(cuda_vmm_inplace_remaining_post_cache_bytes(
                  CudaVmmPostCacheInput{16 * kMiB, 48 * kMiB, 32 * kMiB, 128 * kMiB, 0, 0, 0, -1, true, true}) ==
              16 * kMiB);
static_assert(cuda_vmm_inplace_remaining_post_cache_bytes(
                  CudaVmmPostCacheInput{16 * kMiB, 48 * kMiB, 32 * kMiB, 128 * kMiB, 0, 0, 0, 100, false, false}) ==
              16 * kMiB);

void test_env_resolver() {
    const char* truthy[] = {"1", "on", "ON", "On", "true", "TRUE", "True", "yes", "YES", "Yes"};
    const char* falsy[] = {"0", "off", "OFF", "false", "FALSE", "no", "NO", "2", "auto", " 1", "1 ", "bad"};

    // Unset / empty falls back to tier_default.
    CHECK(!resolve_cuda_vmm_inplace_resize(nullptr, false));
    CHECK(resolve_cuda_vmm_inplace_resize(nullptr, true));
    CHECK(!resolve_cuda_vmm_inplace_resize("", false));
    CHECK(resolve_cuda_vmm_inplace_resize("", true));

    // Explicit truthy forces ON regardless of tier_default.
    for (const char* v : truthy) {
        CHECK(resolve_cuda_vmm_inplace_resize(v, false));
        CHECK(resolve_cuda_vmm_inplace_resize(v, true));
    }

    // Explicit falsy forces OFF regardless of tier_default.
    for (const char* v : falsy) {
        CHECK(!resolve_cuda_vmm_inplace_resize(v, false));
        CHECK(!resolve_cuda_vmm_inplace_resize(v, true));
    }
}

void test_eligibility_truth_table() {
    CHECK(cuda_vmm_inplace_resize_eligible(make_eligible()));

    // Each individual disqualifier flips eligibility to false.
    {
        auto e = make_eligible();
        e.enabled = false;
        CHECK(!cuda_vmm_inplace_resize_eligible(e));
    }
    {
        auto e = make_eligible();
        e.vmm = false;
        CHECK(!cuda_vmm_inplace_resize_eligible(e));
    }
    {
        auto e = make_eligible();
        e.has_exp = false;
        CHECK(!cuda_vmm_inplace_resize_eligible(e));
    }
    {
        auto e = make_eligible();
        e.slab_experts = true;
        CHECK(!cuda_vmm_inplace_resize_eligible(e));
    }
    {
        auto e = make_eligible();
        e.mxfp8_mode_changed = true;
        CHECK(!cuda_vmm_inplace_resize_eligible(e));
    }
    {
        auto e = make_eligible();
        e.all_cached = true;
        CHECK(!cuda_vmm_inplace_resize_eligible(e));
    }
    {
        auto e = make_eligible();
        e.freeze_experts = true;
        CHECK(!cuda_vmm_inplace_resize_eligible(e));
    }
    {
        // Post-turn lent prompt/work/stage_decode buffers MUST remain eligible so multi-turn chat
        // after end_read() still executes O(delta) ShrinkInPlace / GrowInPlace instead of full wipe.
        auto e = make_eligible();
        e.prompt_lent = true;
        CHECK(cuda_vmm_inplace_resize_eligible(e));
        e.work_lent = true;
        CHECK(cuda_vmm_inplace_resize_eligible(e));
        e.stage_decode_lent = true;
        CHECK(cuda_vmm_inplace_resize_eligible(e));
    }
    {
        // stage_trims with stage_full > stage_bytes disqualifies; equal or stage_trims==false stays eligible.
        auto e = make_eligible();
        e.stage_trims = true;
        e.stage_full = 256 * kMiB;
        e.stage_bytes = 128 * kMiB;
        CHECK(!cuda_vmm_inplace_resize_eligible(e));

        e.stage_bytes = 256 * kMiB;
        CHECK(cuda_vmm_inplace_resize_eligible(e));

        e.stage_trims = false;
        e.stage_bytes = 128 * kMiB;
        CHECK(cuda_vmm_inplace_resize_eligible(e));
    }
}

void test_post_cache_gating() {
    CudaVmmPostCacheInput base{};
    base.extra = 16 * kMiB;
    base.graphs = 48 * kMiB;
    base.draft = 32 * kMiB;
    base.batch = 128 * kMiB;   // Win8G --batch step-graph reserve
    base.dmtp = 256 * kMiB;
    base.screen = 160 * kMiB;
    base.stage = 64 * kMiB;
    base.expert_cap = -1;

    // Cold (no solo or batch graphs captured yet): preserves full breakdown.
    {
        auto in = base;
        in.solo_graphs_live = false;
        in.batch_graphs_live = false;
        CHECK(cuda_vmm_inplace_remaining_post_cache_bytes(in) ==
              (16 + 48 + 32 + 128 + 256 + 160 + 64) * kMiB);
    }

    // Solo Turn 1 recorded, --batch not yet run: drops solo graphs+draft (80 MiB),
    // MUST still preserve uncaptured 128 MiB batch step-graph reserve + extra/dmtp/screen/stage.
    {
        auto in = base;
        in.dmtp = 0;     // already pre-allocated
        in.screen = 0;   // already pre-allocated
        in.stage = 0;    // already allocated
        in.solo_graphs_live = true;
        in.batch_graphs_live = false;
        CHECK(cuda_vmm_inplace_remaining_post_cache_bytes(in) == (16 + 128) * kMiB);
    }

    // Batch-only live, solo not live: drops batch (128 MiB), keeps graphs+draft (80 MiB) + extra.
    {
        auto in = base;
        in.dmtp = 0;
        in.screen = 0;
        in.stage = 0;
        in.solo_graphs_live = false;
        in.batch_graphs_live = true;
        CHECK(cuda_vmm_inplace_remaining_post_cache_bytes(in) == (16 + 48 + 32) * kMiB);
    }

    // Both solo and batch graphs live: only extra (and any unallocated dmtp/screen/stage) remain.
    {
        auto in = base;
        in.dmtp = 0;
        in.screen = 0;
        in.stage = 0;
        in.solo_graphs_live = true;
        in.batch_graphs_live = true;
        CHECK(cuda_vmm_inplace_remaining_post_cache_bytes(in) == 16 * kMiB);
    }

    // Explicit expert_cap >= 0: always returns extra only.
    {
        auto in = base;
        in.expert_cap = 0;
        CHECK(cuda_vmm_inplace_remaining_post_cache_bytes(in) == 16 * kMiB);
        in.expert_cap = 512;
        CHECK(cuda_vmm_inplace_remaining_post_cache_bytes(in) == 16 * kMiB);
    }
}

void test_fallback_full_wipe_edges() {
    CudaVmmInplacePlanInput base{};
    base.elig = make_eligible();
    base.held_bytes = 4 * kGiB;
    base.free_bytes = 512 * kMiB;
    base.reserve_bytes = 384 * kMiB;
    base.all_bytes = 12 * kGiB;
    base.arena_reserved_bytes = 8 * kGiB;
    base.piece_bytes = kPiece;
    base.grain_bytes = kGrain;

    // Ineligible -> FallbackFullWipe.
    {
        auto in = base;
        in.elig.enabled = false;
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::FallbackFullWipe);
        CHECK(p.target_bytes == 0 && p.need_shrink_bytes == 0 && p.need_grow_bytes == 0);
    }

    // all_bytes == 0 -> FallbackFullWipe.
    {
        auto in = base;
        in.all_bytes = 0;
        CHECK(plan_cuda_vmm_inplace_resize(in).action == CudaVmmResizeAction::FallbackFullWipe);
    }

    // held_bytes == 0 -> FallbackFullWipe.
    {
        auto in = base;
        in.held_bytes = 0;
        CHECK(plan_cuda_vmm_inplace_resize(in).action == CudaVmmResizeAction::FallbackFullWipe);
    }

    // piece_bytes == 0 -> FallbackFullWipe.
    {
        auto in = base;
        in.piece_bytes = 0;
        CHECK(plan_cuda_vmm_inplace_resize(in).action == CudaVmmResizeAction::FallbackFullWipe);
    }

    // reserve >= avail -> target_bytes == 0 -> FallbackFullWipe.
    {
        auto in = base;
        in.reserve_bytes = 5 * kGiB;
        CHECK(plan_cuda_vmm_inplace_resize(in).action == CudaVmmResizeAction::FallbackFullWipe);
    }

    // target_bytes <= tail_bytes -> FallbackFullWipe.
    {
        auto in = base;
        in.reserve_bytes = in.held_bytes + in.free_bytes - 256;
        CHECK(plan_cuda_vmm_inplace_resize(in).action == CudaVmmResizeAction::FallbackFullWipe);
    }

    // Shrink whose piece-aligned cut would consume the entire arena (or leave < 1 piece) -> FallbackFullWipe.
    {
        auto in = base;
        in.held_bytes = 128 * kMiB;
        in.free_bytes = 0;
        in.reserve_bytes = 100 * kMiB;  // target = 28 MiB -> diff = 100 MiB -> aligned shrink = 128 MiB == held
        CHECK(plan_cuda_vmm_inplace_resize(in).action == CudaVmmResizeAction::FallbackFullWipe);

        in.held_bytes = 112 * kMiB;     // 64 MiB + 48 MiB tail piece
        in.reserve_bytes = 64 * kMiB;   // target = 48 MiB < 64 MiB piece -> shrink_cache would unmap all pieces
        CHECK(plan_cuda_vmm_inplace_resize(in).action == CudaVmmResizeAction::FallbackFullWipe);
    }
}

void test_shrink_grow_noop_and_caps() {
    CudaVmmInplacePlanInput base{};
    base.elig = make_eligible();
    base.held_bytes = 5120 * kMiB;
    base.free_bytes = 464 * kMiB;
    base.reserve_bytes = 464 * kMiB;
    base.all_bytes = 16 * kGiB;
    base.arena_reserved_bytes = 8 * kGiB;
    base.piece_bytes = kPiece;
    base.grain_bytes = kGrain;

    // Exact match -> NoOp.
    {
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(base);
        CHECK(p.action == CudaVmmResizeAction::NoOp);
        CHECK(p.need_shrink_bytes == 0 && p.need_grow_bytes == 0);
        CHECK(p.target_bytes == 5120 * kMiB);
    }

    // Sub-piece shrink (< 64 MiB) -> NoOp.
    {
        auto in = base;
        in.reserve_bytes = (464 + 63) * kMiB;
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::NoOp);
    }

    // Sub-piece grow (< 64 MiB) -> NoOp.
    {
        auto in = base;
        in.free_bytes = (464 + 63) * kMiB;
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::NoOp);
    }

    // Shrink by exact piece boundary (64 MiB) -> ShrinkInPlace(64 MiB).
    {
        auto in = base;
        in.reserve_bytes = (464 + 64) * kMiB;
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::ShrinkInPlace);
        CHECK(p.need_shrink_bytes == 64 * kMiB);
        CHECK(p.target_bytes == (5120 - 64) * kMiB);
        CHECK(p.need_grow_bytes == 0);
    }

    // Shrink by non-multiple (1072 MiB, e.g. Win8G elastic vision 1536 MiB reserve) rounds UP to 64 MiB piece.
    {
        auto in = base;
        in.reserve_bytes = 1536 * kMiB;  // diff = 1072 MiB -> ceil to 64 MiB = 1088 MiB
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::ShrinkInPlace);
        CHECK(p.need_shrink_bytes == 1088 * kMiB);
        CHECK(p.target_bytes == (5120 - 1088) * kMiB);
        CHECK(in.free_bytes + p.need_shrink_bytes >= in.reserve_bytes);
    }

    // Grow restores exact grain-aligned bytes (e.g. non-64-MiB-multiple initial arena 5168 MiB -> 4352 -> 5168 MiB).
    {
        auto in = base;
        in.held_bytes = 4352 * kMiB;
        in.free_bytes = 1280 * kMiB;
        in.reserve_bytes = 464 * kMiB;  // target = 5168 MiB -> diff = 816 MiB (multiple of 2 MiB grain)
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::GrowInPlace);
        CHECK(p.need_grow_bytes == 816 * kMiB);
        CHECK(p.target_bytes == 5168 * kMiB);
        CHECK(p.need_shrink_bytes == 0);
    }

    // Equal-pieces mode aligns grow DOWN to kArenaPiece (64 MiB).
    {
        auto in = base;
        in.equal_pieces = true;
        in.held_bytes = 4352 * kMiB;
        in.free_bytes = 1280 * kMiB;
        in.reserve_bytes = 464 * kMiB;  // diff = 816 MiB -> floor to 64 MiB = 768 MiB
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::GrowInPlace);
        CHECK(p.need_grow_bytes == 768 * kMiB);
        CHECK(p.target_bytes == (4352 + 768) * kMiB);
    }

    // arena_reserved_bytes, stage_pool_cap_bytes, max_vram_cap_bytes, and all_bytes caps are enforced.
    {
        auto in = base;
        in.held_bytes = 4096 * kMiB;
        in.free_bytes = 4096 * kMiB;
        in.reserve_bytes = 384 * kMiB;
        in.arena_reserved_bytes = 4608 * kMiB;
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::GrowInPlace);
        CHECK(p.target_bytes == 4608 * kMiB);
        CHECK(p.need_grow_bytes == 512 * kMiB);
    }
    {
        auto in = base;
        in.held_bytes = 4096 * kMiB;
        in.free_bytes = 4096 * kMiB;
        in.reserve_bytes = 384 * kMiB;
        in.has_stage_pool_cap = true;
        in.stage_pool_cap_bytes = 4352 * kMiB;
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::GrowInPlace);
        CHECK(p.target_bytes == 4352 * kMiB);
    }
    {
        auto in = base;
        in.held_bytes = 4096 * kMiB;
        in.free_bytes = 4096 * kMiB;
        in.reserve_bytes = 384 * kMiB;
        in.has_max_vram_cap = true;
        in.max_vram_cap_bytes = 3584 * kMiB;  // forces shrink below held
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::ShrinkInPlace);
        CHECK(p.need_shrink_bytes == 512 * kMiB);
        CHECK(p.target_bytes == 3584 * kMiB);
    }
    {
        // Reaching all_bytes + tail_bytes when plenty of VRAM is free does not drop the final non-grain tail.
        auto in = base;
        in.held_bytes = 4096 * kMiB;
        in.free_bytes = 2048 * kMiB;
        in.reserve_bytes = 384 * kMiB;
        in.all_bytes = 4200 * kMiB + 512;
        in.arena_reserved_bytes = 8 * kGiB;
        const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
        CHECK(p.action == CudaVmmResizeAction::GrowInPlace);
        CHECK(p.target_bytes == in.all_bytes + in.tail_bytes);
        CHECK(p.need_grow_bytes == in.all_bytes + in.tail_bytes - in.held_bytes);
    }
}

void test_win8g_vision_roundtrip_and_hog() {
    // Simulate Win8G 8 GiB elastic vision cycle:
    // Load left held=5120 MiB, free=464 MiB (384 MiB reserve + 80 MiB post_cache for uncaptured graphs).
    CudaVmmInplacePlanInput s1{};
    s1.elig = make_eligible();
    s1.held_bytes = 5120 * kMiB;
    s1.free_bytes = 464 * kMiB;
    s1.reserve_bytes = (1536 + 80) * kMiB;  // Cold turn 1: graphs not yet captured -> include 80 MiB post_cache
    s1.all_bytes = 16 * kGiB;
    s1.arena_reserved_bytes = 8 * kGiB;
    s1.piece_bytes = kPiece;
    s1.grain_bytes = kGrain;

    const CudaVmmInplacePlan shrink1 = plan_cuda_vmm_inplace_resize(s1);
    CHECK(shrink1.action == CudaVmmResizeAction::ShrinkInPlace);
    CHECK(shrink1.need_shrink_bytes == 1152 * kMiB);
    const size_t after_shrink_held = shrink1.target_bytes;
    const size_t after_shrink_free = s1.free_bytes + shrink1.need_shrink_bytes;
    CHECK(after_shrink_free >= s1.reserve_bytes);

    // Vision runs and exits, freeing all its VRAM -> restore VRAM (-1 -> 384 MiB + 80 MiB post_cache).
    CudaVmmInplacePlanInput g1 = s1;
    g1.held_bytes = after_shrink_held;
    g1.free_bytes = after_shrink_free;
    g1.reserve_bytes = (384 + 80) * kMiB;
    const CudaVmmInplacePlan grow1 = plan_cuda_vmm_inplace_resize(g1);
    CHECK(grow1.action == CudaVmmResizeAction::GrowInPlace);
    CHECK(grow1.target_bytes == s1.held_bytes);  // Exact byte-for-byte pre-vision restoration!

    // Turn 2 after CUDA graphs (80 MiB) are captured in VRAM: free drops from 464 -> 384 MiB, post_cache == 0.
    CudaVmmInplacePlanInput s2 = s1;
    s2.held_bytes = 5120 * kMiB;
    s2.free_bytes = 384 * kMiB;
    s2.reserve_bytes = 1536 * kMiB;  // graphs_live == true -> post_cache == 0 (no 80 MiB double-count)
    const CudaVmmInplacePlan shrink2 = plan_cuda_vmm_inplace_resize(s2);
    CHECK(shrink2.action == CudaVmmResizeAction::ShrinkInPlace);
    CHECK(shrink2.need_shrink_bytes == 1152 * kMiB);

    CudaVmmInplacePlanInput g2 = s2;
    g2.held_bytes = shrink2.target_bytes;
    g2.free_bytes = s2.free_bytes + shrink2.need_shrink_bytes;
    g2.reserve_bytes = 384 * kMiB;  // graphs_live == true -> post_cache == 0
    const CudaVmmInplacePlan grow2 = plan_cuda_vmm_inplace_resize(g2);
    CHECK(grow2.action == CudaVmmResizeAction::GrowInPlace);
    CHECK(grow2.target_bytes == s2.held_bytes);  // Exact restoration with 0 expert loss!

    // External 1 GiB DXGI hog arrives during vision -> live free_bytes drops by 1 GiB -> safe clamped refill.
    CudaVmmInplacePlanInput g_hog = g2;
    g_hog.free_bytes -= 1024 * kMiB;
    const CudaVmmInplacePlan grow_hog = plan_cuda_vmm_inplace_resize(g_hog);
    CHECK(grow_hog.action == CudaVmmResizeAction::GrowInPlace);
    CHECK(grow_hog.need_grow_bytes == 128 * kMiB);
    CHECK(grow_hog.target_bytes == (5120 - 1024) * kMiB);
    CHECK(g_hog.free_bytes - grow_hog.need_grow_bytes >= g_hog.reserve_bytes);

    // Post-cliff recovery: transient external GPU app recorded a stale cliff cap (e.g. 5,372 MiB vs
    // live 7,131 MiB budget) then exited. Resetting stale WDDM cliff state before planning restores
    // full live DXGI headroom (1,759 MiB) instead of leaving cache under-refilled at the stale cap.
    CudaVmmInplacePlanInput g_after_exit = g2;
    g_after_exit.held_bytes = 3968 * kMiB;
    g_after_exit.reserve_bytes = 384 * kMiB;
    // With stale cliff cap left unreset, clamped free_bytes ~= 384 MiB -> NoOp (wedged under-refill!).
    g_after_exit.free_bytes = 384 * kMiB;
    CHECK(plan_cuda_vmm_inplace_resize(g_after_exit).action == CudaVmmResizeAction::NoOp);
    // After reset_wddm_state_after_resize() before clamping, live free_bytes reflects full 1,536 MiB -> GrowInPlace.
    g_after_exit.free_bytes = 1536 * kMiB;
    const CudaVmmInplacePlan grow_recovered = plan_cuda_vmm_inplace_resize(g_after_exit);
    CHECK(grow_recovered.action == CudaVmmResizeAction::GrowInPlace);
    CHECK(grow_recovered.target_bytes == 5120 * kMiB);
    CHECK(grow_recovered.need_grow_bytes == 1152 * kMiB);
}

void test_grow_all_trunk_draft_seeding() {
    // 1,000 trunk experts with values 1..1000; 30% cache (300 slots) shrunk to 23% (230 hottest trunk
    // experts [771..1000]), evicting all 16 unprofiled MTP draft experts. Refill budget = 7% (70 slots).
    constexpr int kTotalTrunk = 1000;
    constexpr int kCachedHot = 230;
    constexpr int kUncachedTrunk = kTotalTrunk - kCachedHot;  // 770
    constexpr int kRefillSlots = 70;
    constexpr int kDraftWarm = 16;

    std::vector<double> all_trunk;
    all_trunk.reserve(kTotalTrunk);
    std::vector<double> uncached_only;
    uncached_only.reserve(kUncachedTrunk);
    for (int i = 1; i <= kTotalTrunk; ++i) {
        all_trunk.push_back(static_cast<double>(i));
        if (i <= kUncachedTrunk) uncached_only.push_back(static_cast<double>(i));
    }

    auto count_restored_draft = [&](double seed) {
        struct Item {
            bool is_draft;
            int e;
            double val;
        };
        std::vector<Item> pool;
        pool.reserve(kUncachedTrunk + kDraftWarm);
        for (int i = 0; i < kUncachedTrunk; ++i) pool.push_back({false, i, uncached_only[(size_t) i]});
        for (int d = 0; d < kDraftWarm; ++d) pool.push_back({true, d, seed});
        std::stable_sort(pool.begin(), pool.end(),
                         [](const Item& a, const Item& b) { return a.val != b.val ? a.val > b.val : a.e < b.e; });
        int draft_taken = 0;
        for (int k = 0; k < kRefillSlots; ++k) {
            if (pool[(size_t) k].is_draft) ++draft_taken;
        }
        return draft_taken;
    };

    // Buggy uncached-only seed (75th percentile of [1..770] = 578) falls below 70-slot cutoff (701) -> 0/16!
    const double uncached_seed = compute_unprofiled_draft_seed_75p(uncached_only);
    CHECK(count_restored_draft(uncached_seed) == 0);

    // Fixed all-trunk seed (75th percentile of [1..1000] = 751) restores all 16/16 unprofiled draft experts!
    const double all_trunk_seed = compute_unprofiled_draft_seed_75p(all_trunk);
    CHECK(all_trunk_seed == 751.0);
    CHECK(count_restored_draft(all_trunk_seed) == kDraftWarm);
}

void test_overflow_safety() {
    CudaVmmInplacePlanInput in{};
    in.elig = make_eligible();
    in.held_bytes = std::numeric_limits<size_t>::max() - 1024;
    in.free_bytes = 1024 * kMiB;
    in.reserve_bytes = 384 * kMiB;
    in.all_bytes = std::numeric_limits<size_t>::max() - 64;
    in.piece_bytes = kPiece;
    in.grain_bytes = kGrain;
    const CudaVmmInplacePlan p = plan_cuda_vmm_inplace_resize(in);
    CHECK(p.action == CudaVmmResizeAction::ShrinkInPlace || p.action == CudaVmmResizeAction::NoOp ||
          p.action == CudaVmmResizeAction::FallbackFullWipe);
}

}  // namespace

int main() {
    test_env_resolver();
    test_eligibility_truth_table();
    test_post_cache_gating();
    test_fallback_full_wipe_edges();
    test_shrink_grow_noop_and_caps();
    test_win8g_vision_roundtrip_and_hog();
    test_grow_all_trunk_draft_seeding();
    test_overflow_safety();

    if (g_failures > 0) {
        std::fprintf(stderr, "cuda_vmm_inplace_resize_test: %d FAILED\n", g_failures);
        return 1;
    }
    std::printf("cuda_vmm_inplace_resize_test: ALL PASSED\n");
    return 0;
}
