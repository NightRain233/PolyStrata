#include "strata/poly/vram_budget.hpp"
#include "stage_lend_decode.hpp"
#include "vram_kv_fallback.hpp"
#include "vram_midgen_poll.hpp"
#include "vram_physical.hpp"
#include "wddm_runtime_floor.hpp"

#include <cstdio>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

constexpr uint64_t MiB = uint64_t(1) << 20;
constexpr uint64_t GiB = uint64_t(1) << 30;

void test_wddm_floor_and_reserve() {
    VramBudgetConfig wddm_cfg{};
    wddm_cfg.wddm_active = true;
    wddm_cfg.reserve_bytes = 256 * MiB;
    wddm_cfg.wddm_floor_bytes = 1 * GiB;

    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 7500 * MiB;
    snap.dxgi_usage_bytes = 6600 * MiB;   // only 900 MiB under budget (< 1 GiB WDDM floor)
    snap.cuda_free_bytes = 1200 * MiB;

    const VramPressureDecision d1 = evaluate_vram_budget(wddm_cfg, snap);
    CHECK(d1.effective_margin_bytes == 1 * GiB);
    CHECK(d1.action == VramPressureAction::ShrinkAndFree);
    CHECK(d1.shrink_target_bytes == 124 * MiB);   // 6600 + 1024 - 7500 = 124 MiB

    // Non-WDDM honors lower 256 MiB reserve without 1 GiB floor.
    VramBudgetConfig linux_cfg = wddm_cfg;
    linux_cfg.wddm_active = false;
    const VramPressureDecision d2 = evaluate_vram_budget(linux_cfg, snap);
    CHECK(d2.effective_margin_bytes == 256 * MiB);
    CHECK(d2.action == VramPressureAction::GrowCache);

    // Explicit reserve above 1 GiB is honored on WDDM.
    VramBudgetConfig large_cfg = wddm_cfg;
    large_cfg.reserve_bytes = 2560 * MiB;
    const VramPressureDecision d3 = evaluate_vram_budget(large_cfg, snap);
    CHECK(d3.effective_margin_bytes == 2560 * MiB);
    CHECK(d3.action == VramPressureAction::ShrinkAndFree);
    CHECK(d3.shrink_target_bytes == 1660 * MiB);  // 6600 + 2560 - 7500 = 1660 MiB
}

void test_dual_dxgi_and_cuda_constraints_with_vpool() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1 * GiB;
    cfg.wddm_floor_bytes = 1 * GiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    // Case 1: DXGI looks fine, but unmapped vpool_ + external alloc pushed cuda_free below 1 GiB.
    VramBudgetSnapshot s1{};
    s1.dxgi_valid = true;
    s1.dxgi_budget_bytes = 7500 * MiB;
    s1.dxgi_usage_bytes = 5500 * MiB;
    s1.cuda_free_bytes = 800 * MiB;
    s1.vpool_bytes = 300 * MiB;
    s1.kv_step_bytes = 32 * MiB;

    const VramPressureDecision d1 = evaluate_vram_budget(cfg, s1);
    CHECK(d1.action == VramPressureAction::ShrinkAndFree);
    CHECK(d1.shrink_target_bytes == 224 * MiB);    // 1024 - 800
    CHECK(d1.vpool_release_bytes == 224 * MiB);    // idle vpool handles cover the whole release

    // Case 2: External hog drops dxgi_budget_bytes below dxgi_usage + 1 GiB while vpool_ is empty.
    VramBudgetSnapshot s2{};
    s2.dxgi_valid = true;
    s2.dxgi_budget_bytes = 5900 * MiB;
    s2.dxgi_usage_bytes = 5200 * MiB;
    s2.cuda_free_bytes = 1100 * MiB;
    s2.vpool_bytes = 0;

    const VramPressureDecision d2 = evaluate_vram_budget(cfg, s2);
    CHECK(d2.action == VramPressureAction::ShrinkAndFree);
    CHECK(d2.shrink_target_bytes == 324 * MiB);    // 5200 + 1024 - 5900 = 324 MiB
    CHECK(d2.vpool_release_bytes == 0);

    // Case 3: cover() extra_need_bytes satisfied by vpool_ without hitting CUDA, while DXGI stays within budget.
    VramBudgetSnapshot s3{};
    s3.dxgi_valid = true;
    s3.dxgi_budget_bytes = 7500 * MiB;
    s3.dxgi_usage_bytes = 6000 * MiB;
    s3.cuda_free_bytes = 1024 * MiB;   // right at 1 GiB floor
    s3.vpool_bytes = 128 * MiB;
    s3.extra_need_bytes = 64 * MiB;

    const VramPressureDecision d3 = evaluate_vram_budget(cfg, s3);
    CHECK(d3.can_cover_need);
    CHECK(d3.action != VramPressureAction::ShrinkAndFree);

    // Case 4: cover() extra_need_bytes breaches DXGI budget even though vpool_ has handles.
    VramBudgetSnapshot s4 = s3;
    s4.dxgi_usage_bytes = 6450 * MiB;  // 6450 + 1024 + 64 = 7538 > 7500
    const VramPressureDecision d4 = evaluate_vram_budget(cfg, s4);
    CHECK(!d4.can_cover_need);
    CHECK(d4.action == VramPressureAction::ShrinkAndFree);
    CHECK(d4.shrink_target_bytes == 38 * MiB);
    CHECK(d4.vpool_release_bytes == 38 * MiB);     // preserves 64 MiB in vpool_ for extra_need_bytes
}

void test_hysteresis_hold_and_grow() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1 * GiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 8000 * MiB;
    snap.dxgi_usage_bytes = 6000 * MiB;
    snap.kv_step_bytes = 32 * MiB;  // slack = 64 MiB
    // keep_with_slack = 1024 + 64 = 1088 MiB
    // With cuda_free = 1120 MiB -> headroom = 32 MiB < 64 MiB hysteresis -> Hold.
    snap.cuda_free_bytes = 1120 * MiB;
    const VramPressureDecision hold = evaluate_vram_budget(cfg, snap);
    CHECK(hold.action == VramPressureAction::Hold);
    CHECK(hold.grow_budget_bytes == 0);

    // With cuda_free = 1200 MiB -> cuda_headroom = 112 MiB, dxgi_headroom = 912 MiB -> GrowCache 112 MiB.
    snap.cuda_free_bytes = 1200 * MiB;
    const VramPressureDecision grow = evaluate_vram_budget(cfg, snap);
    CHECK(grow.action == VramPressureAction::GrowCache);
    CHECK(grow.grow_budget_bytes == 112 * MiB);
}

void test_rate_limiter() {
    VramBudgetRateLimiter lim(120);
    CHECK(lim.should_poll(0, 64 * MiB, false));
    VramBudgetSnapshot s{};
    s.cuda_free_bytes = 1500 * MiB;
    lim.record_poll(100, 64 * MiB, s);

    CHECK(!lim.should_poll(150, 64 * MiB, false));   // within 120 ms and same kv_step
    CHECK(lim.should_poll(220, 64 * MiB, false));    // elapsed == 120 ms
    CHECK(lim.should_poll(150, 96 * MiB, false));    // kv_step grew (new batch sequence joined)
    CHECK(lim.should_poll(150, 64 * MiB, true));     // forced poll
    // a cut of the attention cache shrinks the step and can come within the interval of the poll that found the card full: the
    // engine resets the limiter then (Engine::demote_kv()), and the next poll must go through
    lim.record_poll(1000, 96 * MiB, s);
    CHECK(!lim.should_poll(1050, 64 * MiB, false));  // the step shrank: no new poll within the interval
    lim.reset();
    CHECK(lim.should_poll(1050, 64 * MiB, false));   // after a reset, always
}

void test_kv_step_and_overflow_safety() {
    // Non-pool mode (pg_ == 0): caller passes grain_ (e.g. 2 MiB); unit fallback must never divide by zero.
    const std::vector<KvStepEntry> entries = {
        {256 * 1024, 1},   // seq 0 K
        {256 * 1024, 1},   // seq 0 V
        {256 * 1024, 1},   // seq 1 K
        {256 * 1024, 1},   // seq 1 V
    };
    const size_t step = compute_kv_step_bytes(128, 2 * 1024 * 1024, entries);
    // Each entry: 128 * 256 KiB = 32 MiB -> total across 2 sequences = 128 MiB.
    CHECK(step == 128 * 1024 * 1024);
    CHECK(compute_kv_step_bytes(128, 0, {{1024, 1}}) == 128 * 1024);

    // Saturating math near UINT64_MAX must not wrap.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = std::numeric_limits<uint64_t>::max() - 1024;
    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = std::numeric_limits<uint64_t>::max() - 512;
    snap.dxgi_usage_bytes = std::numeric_limits<uint64_t>::max() - 4096;
    snap.cuda_free_bytes = 100 * MiB;
    snap.extra_need_bytes = 4096;
    const VramPressureDecision ov = evaluate_vram_budget(cfg, snap);
    CHECK(ov.action == VramPressureAction::ShrinkAndFree);
    CHECK(!ov.can_cover_need);
    CHECK(ov.shrink_target_bytes > 0);

    // INT64_MAX rows with per=2 must not overflow signed int64_t addition in ceiling division.
    const size_t huge_kv = compute_kv_step_bytes(std::numeric_limits<int64_t>::max(), 1, {KvStepEntry{1, 2}});
    CHECK(huge_kv == (size_t(1) << 62));
}

void test_separate_grow_reserve_honored_over_shrink_cap() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1024 * MiB;        // ShrinkAndFree floor (e.g. kPoolRuntimeCapMib)
    cfg.grow_reserve_bytes = 2560 * MiB;   // Explicit --vram-reserve-mib 2560
    cfg.wddm_floor_bytes = 1024 * MiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    // 1800 MiB free: above 1024 MiB shrink floor, below 2560 MiB grow reserve -> Hold (must NOT steal reserve).
    VramBudgetSnapshot s1{};
    s1.dxgi_valid = true;
    s1.dxgi_budget_bytes = 7500 * MiB;
    s1.dxgi_usage_bytes = 4600 * MiB;  // 2900 MiB DXGI room
    s1.cuda_free_bytes = 1800 * MiB;
    s1.kv_step_bytes = 32 * MiB;
    const VramPressureDecision d1 = evaluate_vram_budget(cfg, s1);
    CHECK(d1.effective_margin_bytes == 1024 * MiB);
    CHECK(d1.grow_margin_bytes == 2560 * MiB);
    CHECK(d1.action == VramPressureAction::Hold);
    CHECK(d1.grow_budget_bytes == 0);

    // 900 MiB free: below 1024 MiB shrink floor -> ShrinkAndFree by 124 MiB.
    VramBudgetSnapshot s2 = s1;
    s2.cuda_free_bytes = 900 * MiB;
    const VramPressureDecision d2 = evaluate_vram_budget(cfg, s2);
    CHECK(d2.action == VramPressureAction::ShrinkAndFree);
    CHECK(d2.shrink_target_bytes == 124 * MiB);

    // 3000 MiB free and 2900 MiB DXGI room: above 2560 + 64 = 2624 -> GrowCache bounded by min(dxgi, cuda) headroom.
    VramBudgetSnapshot s3 = s1;
    s3.cuda_free_bytes = 3000 * MiB;
    const VramPressureDecision d3 = evaluate_vram_budget(cfg, s3);
    CHECK(d3.action == VramPressureAction::GrowCache);
    CHECK(d3.grow_margin_bytes == 2560 * MiB);
    CHECK(d3.grow_budget_bytes == 276 * MiB);  // 7500 - 4600 - 2624 = 276 MiB
}

void test_small_card_deadband_avoids_false_panic_shrink() {
    // 8 GB GPU (Linux or Windows) with default 256 MiB load reserve -> keep = 128 MiB, shrink floor = 64 MiB.
    // Post-load CUDA graph captures + cuBLAS workspace (~180 MiB) leave ~76 MiB free: must Hold, not ShrinkAndFree.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 64 * MiB;
    cfg.grow_reserve_bytes = 128 * MiB;
    cfg.wddm_floor_bytes = 64 * MiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    VramBudgetSnapshot post_graphs{};
    post_graphs.dxgi_valid = true;
    post_graphs.dxgi_budget_bytes = 7200 * MiB;
    post_graphs.dxgi_usage_bytes = 7100 * MiB;   // 100 MiB DXGI room >= 64 MiB floor
    post_graphs.cuda_free_bytes = 76 * MiB;      // 76 MiB >= 64 MiB floor, < 128 + 64 MiB grow
    post_graphs.kv_step_bytes = 16 * MiB;
    const VramPressureDecision d_hold = evaluate_vram_budget(cfg, post_graphs);
    CHECK(d_hold.action == VramPressureAction::Hold);
    CHECK(d_hold.can_cover_need);

    // Genuine external VRAM hog drops cuda_free to 30 MiB -> ShrinkAndFree must still fire immediately.
    VramBudgetSnapshot hog = post_graphs;
    hog.cuda_free_bytes = 30 * MiB;
    const VramPressureDecision d_shrink = evaluate_vram_budget(cfg, hog);
    CHECK(d_shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_shrink.shrink_target_bytes == 34 * MiB);

    // Genuine WDDM DXGI pressure (usage within 20 MiB of budget) -> ShrinkAndFree must still fire before spill.
    VramBudgetSnapshot wddm_hog = post_graphs;
    wddm_hog.dxgi_usage_bytes = 7180 * MiB;
    const VramPressureDecision d_wddm = evaluate_vram_budget(cfg, wddm_hog);
    CHECK(d_wddm.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_wddm.shrink_target_bytes == 44 * MiB);

    // After external hog exits (300 MiB free and DXGI room) -> GrowCache recovers experts.
    VramBudgetSnapshot recovered = post_graphs;
    recovered.dxgi_usage_bytes = 6800 * MiB;
    recovered.cuda_free_bytes = 300 * MiB;
    const VramPressureDecision d_grow = evaluate_vram_budget(cfg, recovered);
    CHECK(d_grow.action == VramPressureAction::GrowCache);
    CHECK(d_grow.grow_budget_bytes == 140 * MiB);   // 300 - (128 + 2*16) = 140 MiB
}

void test_vpool_claim_step_dxgi_vs_physical() {
    // Issue #534 scenario: 8188 MiB display-less dGPU (e.g. RTX 4060 Laptop with display on iGPU).
    // Windows DXGI reports a 7188 MiB budget; model + dense weights already occupy 3260 MiB (cuda_free = 4928 MiB).
    // With reserve = 256 MiB, default DXGI budget stops at 7188 - 3260 - 256 = 3672 MiB;
    // opt-in physical mode claims up to 4928 - 256 = 4672 MiB (+1000 MiB) while strictly keeping 256 MiB free.
    auto simulate_claim = [](bool ignore_dxgi, uint64_t initial_cuda_free, uint64_t dxgi_budget,
                             uint64_t initial_dxgi_usage, uint64_t margin, uint64_t limit) -> uint64_t {
        constexpr uint64_t kPage = 2 * MiB;
        constexpr uint64_t kStep = 256 * MiB;
        uint64_t pool = 0;
        uint64_t cuda_free = initial_cuda_free;
        uint64_t dxgi_usage = initial_dxgi_usage;
        for (int iter = 0; iter < 128; ++iter) {
            VpoolClaimStepInput in{};
            in.ignore_dxgi_budget = ignore_dxgi;
            in.dxgi_valid = true;
            in.dxgi_budget_bytes = dxgi_budget;
            in.dxgi_usage_bytes = dxgi_usage;
            in.cuda_free_bytes = cuda_free;
            in.margin_bytes = margin;
            in.page_bytes = kPage;
            in.step_bytes = kStep;
            in.current_pool_bytes = pool;
            in.limit_bytes = limit;
            const uint64_t room = compute_vpool_claim_step(in);
            if (room == 0) break;
            CHECK(room <= kStep);
            const uint64_t got = (room / kPage) * kPage;
            CHECK(got >= kPage);
            CHECK(got <= cuda_free);
            pool += got;
            cuda_free -= got;
            dxgi_usage += got;
        }
        // Physical margin invariant must ALWAYS hold in both modes.
        CHECK(cuda_free >= margin);
        CHECK(pool <= limit);
        return pool;
    };

    const uint64_t model_limit = 19374 * MiB;
    const uint64_t dxgi_claimed =
        simulate_claim(/*ignore_dxgi=*/false, 4928 * MiB, 7188 * MiB, 3260 * MiB, 256 * MiB, model_limit);
    // Exact match to Issue #534 log: 7188 - 3260 - 256 = 3672 MiB claimed under DXGI budget.
    CHECK(dxgi_claimed == 3672 * MiB);

    const uint64_t phys_claimed =
        simulate_claim(/*ignore_dxgi=*/true, 4928 * MiB, 7188 * MiB, 3260 * MiB, 256 * MiB, model_limit);
    // Physical mode claims 4928 - 256 = 4672 MiB (+1000 MiB over DXGI), leaving exact 256 MiB physical margin.
    CHECK(phys_claimed == 4672 * MiB);
    CHECK(phys_claimed == dxgi_claimed + 1000 * MiB);

    // Model limit smaller than physical free caps the claim even in physical mode.
    const uint64_t capped_claimed =
        simulate_claim(/*ignore_dxgi=*/true, 4928 * MiB, 7188 * MiB, 3260 * MiB, 256 * MiB, 1024 * MiB);
    CHECK(capped_claimed == 1024 * MiB);

    // Exact page boundary: cuda_free == margin + page returns 0; margin + 2*page returns 2*page.
    VpoolClaimStepInput edge{};
    edge.ignore_dxgi_budget = true;
    edge.cuda_free_bytes = 258 * MiB;   // == margin (256) + page (2)
    edge.margin_bytes = 256 * MiB;
    edge.page_bytes = 2 * MiB;
    edge.step_bytes = 256 * MiB;
    edge.limit_bytes = 4096 * MiB;
    CHECK(compute_vpool_claim_step(edge) == 0);

    edge.cuda_free_bytes = 260 * MiB;   // margin (256) + 4 MiB -> claims 4 MiB, leaves 256 MiB
    CHECK(compute_vpool_claim_step(edge) == 4 * MiB);

    edge.cuda_free_bytes = 256 * MiB;
    CHECK(compute_vpool_claim_step(edge) == 0);

    edge.cuda_free_bytes = 100 * MiB;   // below margin
    CHECK(compute_vpool_claim_step(edge) == 0);

    edge.cuda_free_bytes = 2000 * MiB;
    edge.margin_bytes = std::numeric_limits<uint64_t>::max() - MiB;
    CHECK(compute_vpool_claim_step(edge) == 0);

    edge.margin_bytes = 256 * MiB;
    edge.page_bytes = 0;
    CHECK(compute_vpool_claim_step(edge) == 0);
}

void test_evaluate_vram_budget_ignore_dxgi_physical_mode() {
    // Issue #534 runtime guard: once physical pool fills above DXGI budget (7930 MiB > 7188 MiB),
    // default mode would immediately ShrinkAndFree back to DXGI budget; opt-in physical mode holds
    // while physical cuda_free stays above margin, still shrinks on real physical VRAM pressure,
    // and recovers when physical cuda_free returns.
    VramBudgetConfig default_cfg{};
    default_cfg.wddm_active = true;
    default_cfg.reserve_bytes = 128 * MiB;
    default_cfg.grow_reserve_bytes = 256 * MiB;
    default_cfg.wddm_floor_bytes = 128 * MiB;
    default_cfg.arena_hysteresis_bytes = 64 * MiB;
    default_cfg.ignore_dxgi_budget = false;

    VramBudgetConfig phys_cfg = default_cfg;
    phys_cfg.ignore_dxgi_budget = true;

    VramBudgetSnapshot over_dxgi{};
    over_dxgi.dxgi_valid = true;
    over_dxgi.dxgi_budget_bytes = 7188 * MiB;
    over_dxgi.dxgi_usage_bytes = 7930 * MiB;   // 742 MiB over DXGI budget
    over_dxgi.cuda_free_bytes = 200 * MiB;     // healthy physical headroom (>= 128 MiB shrink floor)
    over_dxgi.kv_step_bytes = 16 * MiB;

    const VramPressureDecision d_def = evaluate_vram_budget(default_cfg, over_dxgi);
    CHECK(d_def.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d_def.can_cover_need);
    CHECK(d_def.shrink_target_bytes == 870 * MiB);   // 7930 + 128 - 7188

    const VramPressureDecision d_phys_hold = evaluate_vram_budget(phys_cfg, over_dxgi);
    CHECK(d_phys_hold.action == VramPressureAction::Hold);
    CHECK(d_phys_hold.can_cover_need);

    // Real physical VRAM pressure (another process takes 120 MiB on the dGPU) still triggers ShrinkAndFree.
    VramBudgetSnapshot phys_pressure = over_dxgi;
    phys_pressure.cuda_free_bytes = 80 * MiB;   // below 128 MiB floor
    const VramPressureDecision d_phys_shrink = evaluate_vram_budget(phys_cfg, phys_pressure);
    CHECK(d_phys_shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d_phys_shrink.can_cover_need);
    CHECK(d_phys_shrink.shrink_target_bytes == 48 * MiB);   // 128 - 80

    // KV growth covered from vpool_ handles succeeds in physical mode even while dxgi_usage > dxgi_budget.
    VramBudgetSnapshot kv_from_pool = over_dxgi;
    kv_from_pool.vpool_bytes = 128 * MiB;
    kv_from_pool.extra_need_bytes = 64 * MiB;
    const VramPressureDecision d_kv_def = evaluate_vram_budget(default_cfg, kv_from_pool);
    CHECK(!d_kv_def.can_cover_need);
    const VramPressureDecision d_kv_phys = evaluate_vram_budget(phys_cfg, kv_from_pool);
    CHECK(d_kv_phys.can_cover_need);
    CHECK(d_kv_phys.action != VramPressureAction::ShrinkAndFree);

    // Physical headroom recovery allows GrowCache even while dxgi_usage remains above dxgi_budget.
    VramBudgetSnapshot phys_recover = over_dxgi;
    phys_recover.cuda_free_bytes = 400 * MiB;   // > 256 + 2*16 + 64 = 352 MiB
    const VramPressureDecision d_phys_grow = evaluate_vram_budget(phys_cfg, phys_recover);
    CHECK(d_phys_grow.action == VramPressureAction::GrowCache);
    CHECK(d_phys_grow.grow_budget_bytes == 112 * MiB);   // 400 - (256 + 32)
}

void test_wddm_vpool_kv_growth_no_dxgi_double_count() {
    // Windows 11 8 GB WDDM scenario (7,131 MiB DXGI budget, 6,620 MiB DXGI usage including 386 MiB of arena_ handles
    // just unmapped into vpool_ without cuMemRelease, 256 MiB runtime shrink reserve, growing KV by 384 MiB):
    // subtracting from_pool = min(386, 384) = 384 MiB leaves ext_more = 0 and spare vpool = 2 MiB -> satisfies
    // can_cover_need without false KvFull, whereas genuine external shortfall (only 128 MiB in vpool_, ext_more =
    // 256 MiB -> 6620 + 256 + 256 = 7132 > 7131) still triggers ShrinkAndFree.
    VramBudgetConfig wcfg{};
    wcfg.wddm_active = true;
    wcfg.reserve_bytes = 256 * MiB;
    wcfg.grow_reserve_bytes = 512 * MiB;
    wcfg.wddm_floor_bytes = 256 * MiB;
    wcfg.arena_hysteresis_bytes = 64 * MiB;

    const uint64_t more_b = 384 * MiB;
    const uint64_t have_b = 386 * MiB;
    const uint64_t from_pool_b = std::min(have_b, more_b);
    VramBudgetSnapshot s_covered{};
    s_covered.dxgi_valid = true;
    s_covered.dxgi_budget_bytes = 7131 * MiB;
    s_covered.dxgi_usage_bytes = 6620 * MiB;
    s_covered.cuda_free_bytes = 1100 * MiB;
    s_covered.vpool_bytes = have_b - from_pool_b;
    s_covered.extra_need_bytes = more_b - from_pool_b;
    const VramPressureDecision d_covered = evaluate_vram_budget(wcfg, s_covered);
    CHECK(d_covered.can_cover_need);
    CHECK(d_covered.action != VramPressureAction::ShrinkAndFree);

    const uint64_t short_have_b = 128 * MiB;
    const uint64_t short_from_b = std::min(short_have_b, more_b);
    VramBudgetSnapshot s_short = s_covered;
    s_short.vpool_bytes = short_have_b - short_from_b;
    s_short.extra_need_bytes = more_b - short_from_b;
    const VramPressureDecision d_short = evaluate_vram_budget(wcfg, s_short);
    CHECK(!d_short.can_cover_need);
    CHECK(d_short.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_short.shrink_target_bytes == 1 * MiB);   // 6620 + 256 + 256 - 7131 = 1 MiB
}

// Issue #579: --vram-pool-physical changed nothing because, under WDDM, cudaMemGetInfo's free figure is capped by the
// DXGI budget too (dxgi_used + cuda_free == 7188 MiB in every log line).  On that RTX 4060 Laptop 8 GB with 3260 MiB
// used, CUDA reads 7188 - 3260 = 3928 MiB free while the card (NVML) has 8188 - 3260 = 4928 MiB.
void test_vram_physical_sizing_free_579() {
    // the switch off (default): sizing_free_bytes() returns CUDA's figure untouched, whatever a reader would say
    CHECK(!vram_physical_on());
    CHECK(sizing_free_bytes(3928 * MiB) == 3928 * MiB);
    CHECK(pick_sizing_free(false, true, 4928 * MiB, 3928 * MiB) == 3928 * MiB);
    // on, and the card answered: its figure; on, but it did not answer: CUDA's
    CHECK(pick_sizing_free(true, true, 4928 * MiB, 3928 * MiB) == 4928 * MiB);
    CHECK(pick_sizing_free(true, false, 0, 3928 * MiB) == 3928 * MiB);

    static bool answer = true;
    vram_physical_reader().store(+[](size_t& f) {
        f = (size_t) (4928 * MiB);
        return answer;
    });
    CHECK(vram_physical_on());
    CHECK(sizing_free_bytes(3928 * MiB) == 4928 * MiB);
    answer = false;
    CHECK(sizing_free_bytes(3928 * MiB) == 3928 * MiB);
    vram_physical_reader().store(nullptr);
    CHECK(!vram_physical_on());

    // The pool's claim with DXGI ignored, fed CUDA's capped figure (the #579 bug) and the card's (the fix).
    auto claim = [](uint64_t free_now) {
        uint64_t pool = 0;
        for (int i = 0; i < 128; ++i) {
            VpoolClaimStepInput in{};
            in.ignore_dxgi_budget = true;
            in.dxgi_valid = true;
            in.dxgi_budget_bytes = 7188 * MiB;
            in.dxgi_usage_bytes = 3260 * MiB + pool;
            in.cuda_free_bytes = free_now - pool;
            in.margin_bytes = 256 * MiB;
            in.page_bytes = 2 * MiB;
            in.step_bytes = 256 * MiB;
            in.current_pool_bytes = pool;
            in.limit_bytes = 19374 * MiB;
            const uint64_t room = compute_vpool_claim_step(in) / (2 * MiB) * (2 * MiB);
            if (room == 0) break;
            pool += room;
        }
        return pool;
    };
    CHECK(claim(3928 * MiB) == 3672 * MiB);   // the #579 log: the same 3672 MiB as under the budget
    CHECK(claim(4928 * MiB) == 4672 * MiB);   // the card's figure: +1000 MiB, 256 MiB still kept free

    // The runtime guard once the cache sits past the budget: CUDA's figure reads ~0 there and would shrink it back;
    // the card's figure (300 MiB really free) holds.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 128 * MiB;
    cfg.grow_reserve_bytes = 256 * MiB;
    cfg.wddm_floor_bytes = 128 * MiB;
    cfg.ignore_dxgi_budget = true;
    VramBudgetSnapshot past{};
    past.dxgi_valid = true;
    past.dxgi_budget_bytes = 7188 * MiB;
    past.dxgi_usage_bytes = 7888 * MiB;
    past.cuda_free_bytes = 0;   // CUDA's figure past the budget
    CHECK(evaluate_vram_budget(cfg, past).action == VramPressureAction::ShrinkAndFree);
    past.cuda_free_bytes = 300 * MiB;   // the card's
    CHECK(evaluate_vram_budget(cfg, past).action == VramPressureAction::Hold);
}

void test_wddm_margin_env_parsing() {
    CHECK(parse_wddm_vram_floor_bytes(nullptr) == kDefaultWddmVramFloorBytes);
    CHECK(parse_wddm_vram_floor_bytes("") == kDefaultWddmVramFloorBytes);
    CHECK(parse_wddm_vram_floor_bytes("512") == 512 * MiB);
    CHECK(parse_wddm_vram_floor_bytes("1024") == 1 * GiB);
    CHECK(parse_wddm_vram_floor_bytes("0") == 0);
    CHECK(parse_wddm_vram_floor_bytes("-128") == 0);
}

void test_stale_dxgi_reclaim_stops_shrink_spiral() {
    // Reproduces WDDM HIP sawtooth (e.g. RX 7800 XT #509 / RX 9070 XT): after vmm_unmap frees 192 MiB,
    // cuda_free increases immediately while DXGI CurrentUsage stays stale at 12042 MiB.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1280 * MiB;
    cfg.wddm_floor_bytes = 1 * GiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    DxgiReclaimTracker tracker;

    VramBudgetSnapshot s0{};
    s0.dxgi_valid = true;
    s0.dxgi_budget_bytes = 13183 * MiB;
    s0.dxgi_usage_bytes = 12042 * MiB;
    s0.cuda_free_bytes = 1361 * MiB;
    s0.pending_dxgi_reclaim_bytes = tracker.observe(s0.dxgi_valid, s0.dxgi_usage_bytes);
    const VramPressureDecision d0 = evaluate_vram_budget(cfg, s0);
    CHECK(d0.action == VramPressureAction::ShrinkAndFree);
    CHECK(d0.shrink_target_bytes == 139 * MiB);  // 12042 + 1280 - 13183

    // Engine shrinks one 192 MiB arena piece.
    tracker.note_reclaim(s0.dxgi_valid, s0.dxgi_usage_bytes, 192 * MiB);

    // Next poll: DXGI stays frozen at 12042 MiB while cuda_free rose to 1553 MiB.
    // Must Hold (no repeat ShrinkAndFree, and no GrowCache while raw DXGI still shows tight usage).
    VramBudgetSnapshot s1 = s0;
    s1.cuda_free_bytes = 1553 * MiB;
    s1.pending_dxgi_reclaim_bytes = tracker.observe(s1.dxgi_valid, s1.dxgi_usage_bytes);
    CHECK(s1.pending_dxgi_reclaim_bytes == 192 * MiB);
    const VramPressureDecision d1 = evaluate_vram_budget(cfg, s1);
    CHECK(d1.action == VramPressureAction::Hold);

    // Real external pressure drops DXGI budget further: must still ShrinkAndFree immediately.
    VramBudgetSnapshot s2 = s1;
    s2.dxgi_budget_bytes = 12900 * MiB;
    const VramPressureDecision d2 = evaluate_vram_budget(cfg, s2);
    CHECK(d2.action == VramPressureAction::ShrinkAndFree);
    CHECK(d2.shrink_target_bytes == 230 * MiB);  // (12042 - 192) + 1280 - 12900

    // Partial DXGI drop retires reflected portion cleanly.
    CHECK(tracker.observe(true, 11942 * MiB) == 92 * MiB);
    // Full drop retires remaining credit.
    CHECK(tracker.observe(true, 11850 * MiB) == 0);

    // Any DXGI increase resets stale credit immediately so new usage is never masked.
    tracker.note_reclaim(true, 12000 * MiB, 256 * MiB);
    CHECK(tracker.observe(true, 12010 * MiB) == 0);

    // Subsequent engine growth deducts pending credit.
    tracker.note_reclaim(true, 12000 * MiB, 256 * MiB);
    tracker.note_alloc(128 * MiB);
    CHECK(tracker.pending_bytes() == 128 * MiB);
    tracker.note_alloc(128 * MiB);
    CHECK(tracker.pending_bytes() == 0);

    // Reclaim 512 MiB then allocate 256 MiB (e.g. cover()/take_prompt()) -> once DXGI drops 256 MiB, pending == 0.
    tracker.reset();
    tracker.note_reclaim(true, 12000 * MiB, 512 * MiB);
    tracker.note_alloc(256 * MiB);
    CHECK(tracker.pending_bytes() == 256 * MiB);
    CHECK(tracker.observe(true, 11744 * MiB) == 0);
}

void test_wddm_margin_override_changes_vmm_decisions() {
    // Explicit STRATA_WDDM_MARGIN_MIB=0 must relax DXGI floor below reserve_bytes on VMM, while
    // explicit STRATA_WDDM_MARGIN_MIB=2048 must enforce a 2048 MiB DXGI floor above reserve_bytes.
    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 8000 * MiB;
    snap.dxgi_usage_bytes = 7850 * MiB;  // dxgi_free = 150 MiB
    snap.cuda_free_bytes = 2500 * MiB;   // cuda_free plenty

    // Default (unset): reserve = 512 MiB -> DXGI 150 < 512 => ShrinkAndFree.
    VramBudgetConfig cfg_def{};
    cfg_def.wddm_active = true;
    cfg_def.reserve_bytes = 512 * MiB;
    cfg_def.grow_reserve_bytes = 1024 * MiB;
    cfg_def.wddm_floor_bytes = 512 * MiB;
    CHECK(evaluate_vram_budget(cfg_def, snap).action == VramPressureAction::ShrinkAndFree);
    CHECK(reclaimable_cache_headroom_bytes(cfg_def, snap, 64 * MiB) == 0);

    // Explicit STRATA_WDDM_MARGIN_MIB=0: relaxes DXGI floor to 0 while keeping CUDA effective/grow margins intact.
    VramBudgetConfig cfg_zero = cfg_def;
    cfg_zero.wddm_floor_override = true;
    cfg_zero.wddm_floor_bytes = parse_wddm_vram_floor_bytes("0");
    const VramPressureDecision d_zero = evaluate_vram_budget(cfg_zero, snap);
    CHECK(d_zero.action == VramPressureAction::GrowCache);
    CHECK(d_zero.effective_margin_bytes == 512 * MiB);
    CHECK(d_zero.grow_margin_bytes == 1024 * MiB);
    CHECK(reclaimable_cache_headroom_bytes(cfg_zero, snap, 64 * MiB) == 86 * MiB);

    // Explicit STRATA_WDDM_MARGIN_MIB=2048: DXGI floor becomes 2048 MiB even when reserve_bytes=512 MiB.
    VramBudgetSnapshot snap_hi{};
    snap_hi.dxgi_valid = true;
    snap_hi.dxgi_budget_bytes = 10000 * MiB;
    snap_hi.dxgi_usage_bytes = 8500 * MiB;  // dxgi_free = 1500 MiB (> 1024 grow_reserve, < 2048 override)
    snap_hi.cuda_free_bytes = 3000 * MiB;
    VramBudgetConfig cfg_hi = cfg_def;
    cfg_hi.wddm_floor_override = true;
    cfg_hi.wddm_floor_bytes = parse_wddm_vram_floor_bytes("2048");
    const VramPressureDecision d_hi = evaluate_vram_budget(cfg_hi, snap_hi);
    CHECK(d_hi.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_hi.shrink_target_bytes == 548 * MiB);  // 8500 + 2048 - 10000
    CHECK(d_hi.effective_margin_bytes == 512 * MiB);
    CHECK(reclaimable_cache_headroom_bytes(cfg_hi, snap_hi, 64 * MiB) == 0);
}

void test_plan_vpool_resize_pre_unmap_and_bounded_reclaim() {
    // 2B: Pre-unmap WDDM snapshot (arena still committed in DXGI CurrentUsage) detects shortfall when raising reserve
    // for elastic vision, whereas an inflated post-unmap DXGI usage would have falsely seen surplus.
    VramBudgetSnapshot pre_unmap{};
    pre_unmap.dxgi_valid = true;
    pre_unmap.dxgi_budget_bytes = 7100 * MiB;
    pre_unmap.dxgi_usage_bytes = 6600 * MiB;  // dxgi_room = 500 MiB (arena committed)
    pre_unmap.cuda_free_bytes = 900 * MiB;
    const VpoolResizePlan p_shrink = plan_vpool_resize(pre_unmap, /*ignore_dxgi=*/false, 1700 * MiB, 2 * MiB, 15000 * MiB);
    CHECK(p_shrink.release_bytes == 1200 * MiB);
    CHECK(p_shrink.claim_cap_bytes == 0);

    // 2A: Lowering reserve back down after vision exits bounds reclaim cap to raw (dxgi_room - target_reserve),
    // ignoring stale pending_dxgi_reclaim_bytes and never passing an uncapped 15 GiB room_cap into WDDM cuMemCreate.
    VramBudgetSnapshot after_vision{};
    after_vision.dxgi_valid = true;
    after_vision.dxgi_budget_bytes = 7100 * MiB;
    after_vision.dxgi_usage_bytes = 5400 * MiB;  // raw dxgi_room = 1700 MiB
    after_vision.pending_dxgi_reclaim_bytes = 600 * MiB;  // stale credit must NOT inflate reclaim cap
    after_vision.cuda_free_bytes = 2500 * MiB;
    const VpoolResizePlan p_reclaim =
        plan_vpool_resize(after_vision, /*ignore_dxgi=*/false, 500 * MiB, 2 * MiB, 15000 * MiB);
    CHECK(p_reclaim.release_bytes == 0);
    CHECK(p_reclaim.claim_cap_bytes == 1200 * MiB);  // min(15000, 1700 - 500)

    // Physical mode (--vram-physical): ignores DXGI and bounds reclaim by cuda_free - target_reserve.
    const VpoolResizePlan p_phys =
        plan_vpool_resize(after_vision, /*ignore_dxgi=*/true, 500 * MiB, 2 * MiB, 15000 * MiB);
    CHECK(p_phys.release_bytes == 0);
    CHECK(p_phys.claim_cap_bytes == 2000 * MiB);  // min(15000, 2500 - 500)
}

void test_reclaimable_headroom_honors_grow_reserve_and_raw_dxgi() {
    // Reproduces #597 hysteresis re-grow churn: pool_on_ shrink floor = 1024 MiB, grow floor = 2048 MiB,
    // free VRAM = 1800 MiB (between 1024 and 2048). Reclaimable headroom for end_read/narrow_stage must be 0,
    // even when stale pending_dxgi_reclaim_bytes is non-zero.
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 1024 * MiB;
    cfg.grow_reserve_bytes = 2048 * MiB;
    cfg.wddm_floor_bytes = 1024 * MiB;

    VramBudgetSnapshot snap{};
    snap.dxgi_valid = true;
    snap.dxgi_budget_bytes = 15000 * MiB;
    snap.dxgi_usage_bytes = 13200 * MiB;
    snap.cuda_free_bytes = 1800 * MiB;
    snap.pending_dxgi_reclaim_bytes = 512 * MiB;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 64 * MiB) == 0);

    // Above grow_reserve_bytes + slack (2048 + 64 = 2112 MiB), only raw headroom above 2112 MiB is reclaimable.
    snap.cuda_free_bytes = 2500 * MiB;
    snap.dxgi_usage_bytes = 12700 * MiB;  // dxgi_free = 2300 MiB -> min(388, 188) = 188 MiB
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 64 * MiB) == 188 * MiB);
}

void test_vpool_post_prompt_expert_cache_recovery_677() {
    // Issue #677 exact Windows RTX 4060 8 GB --vram-pool trace:
    // After a 67K prompt unmaps prompt/stage/carry buffers into vpool_, vpool_ holds 3244 MiB idle while
    // dxgi=6186/6303 MiB and cuda_free=117 MiB (11 MiB below 128 MiB shrink floor).
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 128 * MiB;
    cfg.grow_reserve_bytes = 256 * MiB;
    cfg.wddm_floor_bytes = 128 * MiB;
    cfg.arena_hysteresis_bytes = 64 * MiB;

    VramBudgetSnapshot s_end_read{};
    s_end_read.dxgi_valid = true;
    s_end_read.dxgi_budget_bytes = 6303 * MiB;
    s_end_read.dxgi_usage_bytes = 6186 * MiB;  // includes 3244 MiB idle vpool_
    s_end_read.cuda_free_bytes = 117 * MiB;    // 11 MiB below 128 MiB reserve
    s_end_read.vpool_bytes = 3244 * MiB;
    s_end_read.kv_step_bytes = 16 * MiB;

    // 1. plan_pool_reclaim_headroom() releases only the 11 MiB deficit from idle vpool_ and reclaims the rest.
    const VpoolReclaimPlan p1 = plan_pool_reclaim_headroom(cfg, s_end_read, 64 * MiB);
    CHECK(p1.release_bytes == 11 * MiB);
    CHECK(p1.reclaim_bytes == 3169 * MiB);  // 3244 - 11 - 64

    // 2. Once 12 MiB (2 MiB page-rounded) is released from vpool_, evaluate_vram_budget() must return GrowCache
    //    (not Hold) without double-counting idle vpool_ in dxgi_usage_bytes.
    VramBudgetSnapshot s_after_rel = s_end_read;
    s_after_rel.dxgi_usage_bytes -= 12 * MiB;  // 6174 MiB
    s_after_rel.cuda_free_bytes += 12 * MiB;   // 129 MiB
    s_after_rel.vpool_bytes -= 12 * MiB;       // 3232 MiB
    const VramPressureDecision d_grow = evaluate_vram_budget(cfg, s_after_rel);
    CHECK(d_grow.action == VramPressureAction::GrowCache);
    CHECK(d_grow.grow_budget_bytes == 3073 * MiB);  // (129 + 3232) - (256 + 32) = 3073 MiB

    // 3. After trim_kv() returns another 1055 MiB to vpool_, dxgi_usage stays 6174 MiB but GrowCache sees it.
    VramBudgetSnapshot s_after_trim = s_after_rel;
    s_after_trim.vpool_bytes += 1055 * MiB;    // 4287 MiB
    const VramPressureDecision d_trim = evaluate_vram_budget(cfg, s_after_trim);
    CHECK(d_trim.action == VramPressureAction::GrowCache);
    CHECK(d_trim.grow_budget_bytes == 4128 * MiB);  // (129 + 4287) - (256 + 32) = 4128 MiB

    // 4. After grow_cache() remaps 3073 MiB out of vpool_ into arena_ (vpool=159 MiB, dxgi unchanged),
    //    evaluate_vram_budget() settles at Hold (stable fixed point, zero oscillation).
    VramBudgetSnapshot s_settled = s_after_rel;
    s_settled.vpool_bytes -= 3073 * MiB;       // 159 MiB
    const VramPressureDecision d_settled = evaluate_vram_budget(cfg, s_settled);
    CHECK(d_settled.action == VramPressureAction::Hold);

    // 5. #597 non-regression: severe external DXGI pressure exceeding idle vpool_ returns {0, 0} from
    //    plan_pool_reclaim_headroom() and still triggers ShrinkAndFree in evaluate_vram_budget().
    VramBudgetSnapshot s_severe{};
    s_severe.dxgi_valid = true;
    s_severe.dxgi_budget_bytes = 6303 * MiB;
    s_severe.dxgi_usage_bytes = 6675 * MiB;    // 6675 + 128 - 6303 = 500 MiB over budget
    s_severe.cuda_free_bytes = 200 * MiB;
    s_severe.vpool_bytes = 100 * MiB;          // idle pool cannot cover 500 MiB deficit
    const VpoolReclaimPlan p_severe = plan_pool_reclaim_headroom(cfg, s_severe, 64 * MiB);
    CHECK(p_severe.release_bytes == 0);
    CHECK(p_severe.reclaim_bytes == 0);
    const VramPressureDecision d_severe = evaluate_vram_budget(cfg, s_severe);
    CHECK(d_severe.action == VramPressureAction::ShrinkAndFree);
    CHECK(d_severe.shrink_target_bytes == 500 * MiB);

    // 6. Small pool where releasing deficit leaves <= slack avoids pointless release.
    VramBudgetSnapshot s_tiny = s_end_read;
    s_tiny.vpool_bytes = 50 * MiB;             // 50 - 11 = 39 <= 64 MiB slack
    const VpoolReclaimPlan p_tiny = plan_pool_reclaim_headroom(cfg, s_tiny, 64 * MiB);
    CHECK(p_tiny.release_bytes == 0);
    CHECK(p_tiny.reclaim_bytes == 0);

    // 7. Stale DXGI overrun (raw dxgi_usage > dxgi_budget, cleared only by pending_dxgi_reclaim_bytes) still
    //    subtracts the raw overrun from dxgi_headroom instead of clamping it to 0.
    VramBudgetSnapshot s_stale{};
    s_stale.dxgi_valid = true;
    s_stale.dxgi_budget_bytes = 7000 * MiB;
    s_stale.dxgi_usage_bytes = 7050 * MiB;     // 50 MiB raw overrun
    s_stale.pending_dxgi_reclaim_bytes = 200 * MiB;
    s_stale.cuda_free_bytes = 500 * MiB;
    s_stale.vpool_bytes = 500 * MiB;
    s_stale.kv_step_bytes = 16 * MiB;          // keep_with_slack = 288 MiB
    const VramPressureDecision d_stale = evaluate_vram_budget(cfg, s_stale);
    CHECK(d_stale.action == VramPressureAction::GrowCache);
    // dxgi_effective_grow_usage = 7050 - 500 = 6550; dxgi_headroom = 7000 - (6550 + 288) = 162 MiB.
    CHECK(d_stale.grow_budget_bytes == 162 * MiB);
}

void test_kv_growth_fallback_low_vram_742() {
    VramBudgetConfig cfg{};
    cfg.wddm_active = true;
    cfg.reserve_bytes = 256 * MiB;
    cfg.wddm_floor_bytes = 512 * MiB;

    // 1. --vram-pool holds all `more` bytes (132 MiB needed, 132 MiB already in pool -> ext_more == 0):
    //    mapping already-allocated pool handles takes 0 new VRAM and must succeed even under tight WDDM DXGI.
    VramBudgetSnapshot s_pool{};
    s_pool.dxgi_valid = true;
    s_pool.dxgi_budget_bytes = 3600 * MiB;
    s_pool.dxgi_usage_bytes = 3520 * MiB;   // only 80 MiB below budget (< 256 MiB hard floor)
    s_pool.cuda_free_bytes = 40 * MiB;      // below 64 MiB floor
    s_pool.vpool_bytes = 0;                 // remaining pool after subtracting from_pool
    const VramPressureDecision d_pool = evaluate_vram_budget(cfg, s_pool);
    CHECK(!d_pool.can_cover_need);
    CHECK(kv_growth_fallback_fits(cfg, s_pool, d_pool, 132 * MiB, 132 * MiB, /*pool_on=*/true));
    // Partial pool coverage (ext_more = 44 MiB) still enforces DXGI/CUDA headroom and rejects when tight.
    CHECK(!kv_growth_fallback_fits(cfg, s_pool, d_pool, 132 * MiB, 88 * MiB, /*pool_on=*/true));

    // 2. Non-pool shrink_cache() just freed 300 MiB of experts, but WDDM DXGI usage lags by 300 MiB:
    //    deducting pending_dxgi_reclaim_bytes allows the 88 MiB KV growth instead of false KvFull.
    VramBudgetSnapshot s_lag{};
    s_lag.dxgi_valid = true;
    s_lag.dxgi_budget_bytes = 3600 * MiB;
    s_lag.dxgi_usage_bytes = 3500 * MiB;    // raw DXGI stale: 3500 + 256 + 88 > 3600
    s_lag.pending_dxgi_reclaim_bytes = 300 * MiB;  // effective usage = 3200; 3200 + 256 + 88 = 3544 <= 3600
    s_lag.cuda_free_bytes = 380 * MiB;      // 380 >= 88 + 64
    s_lag.extra_need_bytes = 88 * MiB;
    const VramPressureDecision d_lag = evaluate_vram_budget(cfg, s_lag);
    CHECK(!d_lag.can_cover_need);
    CHECK(kv_growth_fallback_fits(cfg, s_lag, d_lag, 88 * MiB, 0, /*pool_on=*/false));

    // 3. Genuine OOM (even after pending reclaim, effective DXGI exceeds budget): must still reject.
    VramBudgetSnapshot s_oom = s_lag;
    s_oom.pending_dxgi_reclaim_bytes = 50 * MiB;   // effective usage = 3450; 3450 + 256 + 88 > 3600
    CHECK(!kv_growth_fallback_fits(cfg, s_oom, d_lag, 88 * MiB, 0, /*pool_on=*/false));
}

void test_max_vram_disabled_identical_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 1024 * MiB;
    cfg.grow_reserve_bytes = 1024 * MiB;
    cfg.max_vram_bytes = 0;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 4096 * MiB;
    snap.engine_used_bytes = 8192 * MiB;
    snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision grow = evaluate_vram_budget(cfg, snap);
    CHECK(grow.action == VramPressureAction::GrowCache);
    CHECK(grow.can_cover_need);
    CHECK(grow.grow_budget_bytes == 2944 * MiB);

    snap.extra_need_bytes = 3500 * MiB;
    const VramPressureDecision shrink = evaluate_vram_budget(cfg, snap);
    CHECK(shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(!shrink.can_cover_need);
    CHECK(shrink.shrink_target_bytes == 428 * MiB);

    snap.extra_need_bytes = 0;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 256 * MiB) == 2816 * MiB);
}

void test_max_vram_tighter_than_reserve_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 1024 * MiB;
    cfg.grow_reserve_bytes = 1024 * MiB;
    cfg.max_vram_bytes = 6144 * MiB;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 6000 * MiB;
    snap.engine_used_bytes = 5600 * MiB;
    snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision grow = evaluate_vram_budget(cfg, snap);
    CHECK(grow.action == VramPressureAction::GrowCache);
    CHECK(grow.can_cover_need);
    CHECK(grow.grow_budget_bytes == 416 * MiB);

    snap.engine_used_bytes = 6400 * MiB;
    const VramPressureDecision shrink = evaluate_vram_budget(cfg, snap);
    CHECK(shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(!shrink.can_cover_need);
    CHECK(shrink.shrink_target_bytes == 256 * MiB);
}

void test_reserve_tighter_than_max_vram_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 2048 * MiB;
    cfg.grow_reserve_bytes = 2048 * MiB;
    cfg.max_vram_bytes = 10240 * MiB;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 2500 * MiB;
    snap.engine_used_bytes = 4096 * MiB;
    snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision grow = evaluate_vram_budget(cfg, snap);
    CHECK(grow.action == VramPressureAction::GrowCache);
    CHECK(grow.grow_budget_bytes == 324 * MiB);

    snap.extra_need_bytes = 1000 * MiB;
    const VramPressureDecision shrink = evaluate_vram_budget(cfg, snap);
    CHECK(shrink.action == VramPressureAction::ShrinkAndFree);
    CHECK(shrink.shrink_target_bytes == 548 * MiB);
}

void test_mandatory_footprint_exceeds_max_vram_758() {
    const MaxVramCacheCapResult over = clamp_cache_budget_to_max_vram(
        3072 * MiB, 4096 * MiB, 3800 * MiB, 700 * MiB, 0);
    CHECK(over.capped_cache_bytes == 0);
    CHECK(over.mandatory_bytes == 4500 * MiB);
    CHECK(over.clamped);
    CHECK(over.mandatory_exceeds_cap);

    const MaxVramCacheCapResult exact = clamp_cache_budget_to_max_vram(
        1024 * MiB, 4096 * MiB, 3096 * MiB, 1000 * MiB, 0);
    CHECK(exact.capped_cache_bytes == 0);
    CHECK(exact.clamped);
    CHECK(!exact.mandatory_exceeds_cap);

    const MaxVramCacheCapResult sat = clamp_cache_budget_to_max_vram(
        1024 * MiB, 8192 * MiB, std::numeric_limits<uint64_t>::max() - 100, 1000 * MiB, 0);
    CHECK(sat.capped_cache_bytes == 0);
    CHECK(sat.mandatory_bytes == std::numeric_limits<uint64_t>::max());
    CHECK(sat.mandatory_exceeds_cap);

    const MaxVramCacheCapResult pooled = clamp_cache_budget_to_max_vram(
        2048 * MiB, 8192 * MiB, 8192 * MiB, 500 * MiB, 2692 * MiB);
    CHECK(pooled.capped_cache_bytes == 2048 * MiB);
    CHECK(!pooled.clamped);
    CHECK(!pooled.mandatory_exceeds_cap);
}

void test_dynamic_kv_growth_and_vpool_max_vram_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 512 * MiB;
    cfg.grow_reserve_bytes = 512 * MiB;
    cfg.max_vram_bytes = 8192 * MiB;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 4096 * MiB;
    snap.engine_used_bytes = 8000 * MiB;
    snap.extra_need_bytes = 320 * MiB;
    snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision d1 = evaluate_vram_budget(cfg, snap);
    CHECK(d1.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d1.can_cover_need);
    CHECK(d1.shrink_target_bytes == 128 * MiB);
    CHECK(d1.vpool_release_bytes == 0);

    VramBudgetSnapshot pool_snap{};
    pool_snap.cuda_free_bytes = 4096 * MiB;
    pool_snap.engine_used_bytes = 8192 * MiB;
    pool_snap.vpool_bytes = 512 * MiB;
    pool_snap.extra_need_bytes = 256 * MiB;
    pool_snap.kv_step_bytes = 64 * MiB;

    const VramPressureDecision d2 = evaluate_vram_budget(cfg, pool_snap);
    CHECK(d2.can_cover_need);
    CHECK(d2.action == VramPressureAction::GrowCache);
    CHECK(d2.grow_budget_bytes == 384 * MiB);

    pool_snap.extra_need_bytes = 600 * MiB;
    const VramPressureDecision d3 = evaluate_vram_budget(cfg, pool_snap);
    CHECK(d3.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d3.can_cover_need);
    CHECK(d3.shrink_target_bytes == 88 * MiB);
    CHECK(d3.vpool_release_bytes == 0);
}

void test_reclaimable_cache_headroom_max_vram_758() {
    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 512 * MiB;
    cfg.grow_reserve_bytes = 512 * MiB;
    cfg.max_vram_bytes = 6144 * MiB;

    VramBudgetSnapshot snap{};
    snap.cuda_free_bytes = 6000 * MiB;
    snap.engine_used_bytes = 5500 * MiB;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 128 * MiB) == 516 * MiB);

    snap.engine_used_bytes = 7000 * MiB;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 128 * MiB) == 0);

    snap.engine_used_bytes = 2000 * MiB;
    snap.cuda_free_bytes = 900 * MiB;
    CHECK(reclaimable_cache_headroom_bytes(cfg, snap, 128 * MiB) == 260 * MiB);
}

void test_parse_max_vram_mib_strict_758() {
    int out = -1;
    CHECK(parse_max_vram_mib("0", out) && out == 0);
    CHECK(parse_max_vram_mib("8192", out) && out == 8192);
    CHECK(max_vram_mib_to_bytes(8192) == 8192 * MiB);
    CHECK(max_vram_mib_to_bytes(0) == 0);
    CHECK(max_vram_mib_to_bytes(-1) == 0);

    CHECK(!parse_max_vram_mib(nullptr, out));
    CHECK(!parse_max_vram_mib("", out));
    CHECK(!parse_max_vram_mib("-1", out));
    CHECK(!parse_max_vram_mib("-8192", out));
    CHECK(!parse_max_vram_mib("+8192", out));
    CHECK(!parse_max_vram_mib(" 8192", out));
    CHECK(!parse_max_vram_mib("8192mib", out));
    CHECK(!parse_max_vram_mib("abc", out));
    CHECK(!parse_max_vram_mib("99999999999999999999999", out));
}

void test_wddm_8gb_secondary_request_floor_guard() {
    // Unclamped 8 GB WDDM solo (reserve=384 MiB): secondary requests must NOT halve keep/shrink to 192/96 MiB.
    WddmRuntimeMarginInput solo{};
    solo.wddm_small_gpu = true;
    solo.reserve_mib = 384;
    const WddmRuntimeMargins m_solo = compute_wddm_runtime_margins(solo);
    CHECK(m_solo.keep_mib == 384);
    CHECK(m_solo.shrink_mib == 256);

    // Unclamped 8 GB WDDM --batch (reserve=512 MiB): hold 512 keep / 384 shrink floor (128 MiB deadband).
    WddmRuntimeMarginInput batch = solo;
    batch.batch_on = true;
    batch.reserve_mib = 512;
    const WddmRuntimeMargins m_batch = compute_wddm_runtime_margins(batch);
    CHECK(m_batch.keep_mib == 512);
    CHECK(m_batch.shrink_mib == 384);

    // Cliff-clamped 8 GB WDDM (wddm_cliff_cap > 0, already well below raw DXGI budget): compact margin below cliff.
    WddmRuntimeMarginInput cliff_solo = solo;
    cliff_solo.wddm_cliff_cap = 5500 * MiB;
    const WddmRuntimeMargins m_cliff_solo = compute_wddm_runtime_margins(cliff_solo);
    CHECK(m_cliff_solo.keep_mib == 128);
    CHECK(m_cliff_solo.shrink_mib == 96);

    WddmRuntimeMarginInput cliff_batch = batch;
    cliff_batch.wddm_cliff_cap = 5500 * MiB;
    const WddmRuntimeMargins m_cliff_batch = compute_wddm_runtime_margins(cliff_batch);
    CHECK(m_cliff_batch.keep_mib == 192);
    CHECK(m_cliff_batch.shrink_mib == 128);

    // Non-WDDM 8 GB card preserves existing half-reserve deadband (128 keep / 64 shrink).
    WddmRuntimeMarginInput linux_8g{};
    linux_8g.wddm_small_gpu = false;
    linux_8g.reserve_mib = 256;
    const WddmRuntimeMargins m_linux = compute_wddm_runtime_margins(linux_8g);
    CHECK(m_linux.keep_mib == 128);
    CHECK(m_linux.shrink_mib == 64);
}

void test_wait_with_periodic_kick() {
    // 1. Fast path: already done -> 0 ticks, immediate return.
    {
        std::mutex mtx;
        std::condition_variable cv;
        std::atomic<bool> done{true};
        int ticks = 0;
        wait_with_periodic_kick(mtx, cv, done, std::chrono::milliseconds(2), [&]() -> KickTick {
            ++ticks;
            return KickTick::Continue;
        });
        CHECK(ticks == 0);
    }

    // 2. Slow path: ticks run outside mtx while waiting, then stop polling on KickTick::Done.
    {
        std::mutex mtx;
        std::condition_variable cv;
        std::atomic<bool> done{false};
        std::atomic<int> ticks{0};
        bool lock_free_in_tick = true;
        std::thread producer([&] {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(500);
            while (ticks.load(std::memory_order_acquire) < 2 && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(2));
            }
            {
                std::lock_guard<std::mutex> lk(mtx);
                done.store(true, std::memory_order_release);
            }
            cv.notify_all();
        });
        wait_with_periodic_kick(mtx, cv, done, std::chrono::milliseconds(2), [&]() -> KickTick {
            std::unique_lock<std::mutex> probe(mtx, std::try_to_lock);
            if (!probe.owns_lock()) lock_free_in_tick = false;
            const int n = ticks.fetch_add(1, std::memory_order_acq_rel) + 1;
            return n >= 2 ? KickTick::Done : KickTick::Continue;
        });
        producer.join();
        CHECK(lock_free_in_tick);
        CHECK(ticks.load() == 2);
    }

    // 3. Fault path: exception from on_tick aborts wait immediately with mtx unlocked.
    {
        std::mutex mtx;
        std::condition_variable cv;
        std::atomic<bool> done{false};
        bool threw = false;
        try {
            wait_with_periodic_kick(mtx, cv, done, std::chrono::milliseconds(2), [&]() -> KickTick {
                throw std::runtime_error("async gpu fault");
            });
        } catch (const std::runtime_error&) {
            threw = true;
        }
        CHECK(threw);
        std::unique_lock<std::mutex> check_unlocked(mtx, std::try_to_lock);
        CHECK(check_unlocked.owns_lock());
    }
}

void test_wddm_shared_guard_and_linux_uma_cap() {
    // 1. Intentional shared_exp_slabs_ must be subtracted so STRATA_HIP_UMA_SHARED_EXPERTS=1
    //    never triggers a self-destruct feedback loop evicting Dedicated VRAM experts (B6.1).
    {
        WddmSharedGuardInput in{};
        in.shared_used_bytes = 11 * GiB;
        in.intentional_shared_bytes = 10 * GiB;
        in.have_os_mem = true;
        in.os_total_phys_bytes = 32 * GiB;
        in.os_avail_phys_bytes = 2 * GiB;
        CHECK(compute_wddm_shared_guard_tax(in) == 0);  // 11 - 10 = 1 GiB <= 2 GiB baseline
    }

    // 2. Desktop OS RAM pressure without GPU Shared spill must not penalize Dedicated VRAM (M1.2).
    {
        WddmSharedGuardInput in{};
        in.shared_used_bytes = 1536 * MiB;
        in.intentional_shared_bytes = 0;
        in.have_os_mem = true;
        in.os_total_phys_bytes = 32 * GiB;
        in.os_avail_phys_bytes = 1 * GiB;
        CHECK(compute_wddm_shared_guard_tax(in) == 0);
    }

    // 3. Active WDDM Shared spill combines spill excess and OS floor shortfall via std::max, NOT += (M1.2).
    {
        WddmSharedGuardInput in{};
        in.shared_used_bytes = 6 * GiB;  // 4 GiB over 2 GiB baseline
        in.intentional_shared_bytes = 0;
        in.have_os_mem = true;
        in.os_total_phys_bytes = 32 * GiB;
        in.os_avail_phys_bytes = 1536 * MiB;  // 1.5 GiB below 3 GiB floor
        CHECK(compute_wddm_shared_guard_tax(in) == 4 * GiB);

        // When OS shortfall exceeds spill excess during active spill, OS shortfall governs.
        in.shared_used_bytes = 2560 * MiB;    // 512 MiB over baseline
        in.os_avail_phys_bytes = 1 * GiB;     // 2 GiB below 3 GiB floor
        CHECK(compute_wddm_shared_guard_tax(in) == 2 * GiB);
    }

    // 4. Linux AMD iGPU UMA cap preserves large BIOS dedicated VRAM carveouts (M9) while still
    //    clamping GTT oversubscription on small-carveout APUs.
    {
        // 128 GiB APU with 96 GiB BIOS VRAM carveout (80 GiB free) + 32 GiB OS RAM (28 GiB avail):
        // hip_free=90 GiB must NOT be clamped down to 25 GiB.
        CHECK(compute_linux_hip_uma_free_cap(90 * GiB, 28 * GiB, 80 * GiB) == 90 * GiB);

        // 64 GiB APU with 48 GiB BIOS VRAM carveout (40 GiB free) + 16 GiB OS RAM (12 GiB avail):
        CHECK(compute_linux_hip_uma_free_cap(45 * GiB, 12 * GiB, 40 * GiB) == 45 * GiB);

        // 32 GiB APU with 512 MiB carveout (256 MiB free), 20 GiB MemAvailable, 26 GiB GTT reported:
        // os_headroom = min(3 GiB, 20/8=2.5 GiB) = 2.5 GiB -> safe_uma = 17.5 GiB + 256 MiB.
        const uint64_t cap = compute_linux_hip_uma_free_cap(26 * GiB, 20 * GiB, 256 * MiB);
        CHECK(cap == (20 * GiB - (20 * GiB) / 8 + 256 * MiB));

        // MemAvailable == 0 leaves hip_free untouched.
        CHECK(compute_linux_hip_uma_free_cap(40 * GiB, 0, 0) == 40 * GiB);
    }
}

void test_engine_ledger_includes_subsystem_vram_794() {
    constexpr uint64_t kM = uint64_t(1) << 20;
    // Zero subsystem bytes matches existing ledger exactly.
    CHECK(compute_engine_ledger_vram_bytes(3000 * kM, 1000 * kM) == 4000 * kM);
    CHECK(compute_engine_ledger_vram_bytes(3000 * kM, 1000 * kM, 0) == 4000 * kM);

    // Subsystem bytes (BasinKV + DFlash2/DMTP) are included in the ledger and clamp/evaluate on non-DXGI hosts.
    const uint64_t used = compute_engine_ledger_vram_bytes(3000 * kM, 500 * kM, 700 * kM);
    CHECK(used == 4200 * kM);

    const MaxVramCacheCapResult cap = clamp_cache_budget_to_max_vram(
        /*requested_cache_bytes=*/4096 * kM,
        /*max_vram_bytes=*/6144 * kM,
        /*engine_used_bytes=*/used,
        /*post_cache_bytes=*/256 * kM,
        /*vpool_bytes=*/500 * kM);
    // active_used = 4200 - 500 = 3700; mandatory = 3700 + 256 = 3956; room = 6144 - 3956 = 2188 MiB.
    CHECK(cap.mandatory_bytes == 3956 * kM);
    CHECK(cap.capped_cache_bytes == 2188 * kM);
    CHECK(cap.clamped);
    CHECK(!cap.mandatory_exceeds_cap);

    VramBudgetConfig cfg{};
    cfg.reserve_bytes = 512 * kM;
    cfg.grow_reserve_bytes = 512 * kM;
    cfg.max_vram_bytes = 6144 * kM;
    VramBudgetSnapshot snap{};
    snap.dxgi_valid = false;
    snap.cuda_free_bytes = 12000 * kM;
    snap.engine_used_bytes = compute_engine_ledger_vram_bytes(4500 * kM, 0, 1200 * kM);
    snap.extra_need_bytes = 600 * kM;  // 5700 + 600 = 6300 > 6144 by 156 MiB
    const VramPressureDecision d = evaluate_vram_budget(cfg, snap);
    CHECK(d.action == VramPressureAction::ShrinkAndFree);
    CHECK(!d.can_cover_need);
    CHECK(d.shrink_target_bytes == 156 * kM);

    // Saturation check: no wrap-around near UINT64_MAX.
    CHECK(compute_engine_ledger_vram_bytes(std::numeric_limits<uint64_t>::max() - 10, 5, 100) ==
          std::numeric_limits<uint64_t>::max());
}

void test_wddm_cliff_step_and_recovery_818_849() {
    // 1. #818: 22 GB DWM wobble with healthy margin re-baselines peak without triggering cliff rollback.
    {
        WddmCliffStepInput in{};
        in.dxgi_ok = true;
        in.peak_dxgi_budget = 21462 * MiB;
        in.dxgi_budget = 20521 * MiB;
        in.dxgi_usage = 15682 * MiB;
        in.cuda_free = 6164 * MiB;
        in.margin_bytes = 1280 * MiB;
        const WddmCliffStepDecision d = evaluate_wddm_cliff_step(in);
        CHECK(!d.budget_collapsed);
        CHECK(!d.over_margin);
        CHECK(d.next_peak_dxgi_budget == 20521 * MiB);

        // Subsequent normal saturation reports over_margin without false budget_collapsed.
        WddmCliffStepInput sat = in;
        sat.peak_dxgi_budget = d.next_peak_dxgi_budget;
        sat.dxgi_usage = 19250 * MiB;
        sat.cuda_free = 1271 * MiB;
        const WddmCliffStepDecision ds = evaluate_wddm_cliff_step(sat);
        CHECK(ds.over_margin);
        CHECK(!ds.budget_collapsed);
    }

    // 2. #849: 12 GB UE5 transient dip with healthy margin re-baselines, then rebounds cleanly.
    {
        WddmCliffStepInput dip{};
        dip.dxgi_ok = true;
        dip.peak_dxgi_budget = 11227 * MiB;
        dip.dxgi_budget = 7736 * MiB;
        dip.dxgi_usage = 5020 * MiB;
        dip.cuda_free = 6593 * MiB;
        dip.margin_bytes = 512 * MiB;
        const WddmCliffStepDecision dd = evaluate_wddm_cliff_step(dip);
        CHECK(!dd.budget_collapsed);
        CHECK(!dd.over_margin);
        CHECK(dd.next_peak_dxgi_budget == 7736 * MiB);

        WddmCliffStepInput reb = dip;
        reb.peak_dxgi_budget = dd.next_peak_dxgi_budget;
        reb.dxgi_budget = 11227 * MiB;
        const WddmCliffStepDecision dr = evaluate_wddm_cliff_step(reb);
        CHECK(!dr.budget_collapsed);
        CHECK(!dr.over_margin);
        CHECK(dr.next_peak_dxgi_budget == 11227 * MiB);
    }

    // 3. Real 8 GB WDDM cliff triggers rollback, learns cap upon budget rebound, and backs off by cliff_margin.
    {
        WddmCliffStepInput in{};
        in.dxgi_ok = true;
        in.peak_dxgi_budget = 7131 * MiB;
        in.dxgi_budget = 3688 * MiB;
        in.dxgi_usage = 5500 * MiB;
        in.cuda_free = 0;
        in.margin_bytes = 384 * MiB;
        const WddmCliffStepDecision d = evaluate_wddm_cliff_step(in);
        CHECK(d.budget_collapsed);
        CHECK(d.over_margin);
        CHECK(d.next_peak_dxgi_budget == 7131 * MiB);

        WddmCliffRollbackInput rb1{};
        rb1.dxgi_ok = true;
        rb1.budget_collapsed = d.budget_collapsed;
        rb1.peak_dxgi_budget = 7131 * MiB;
        rb1.dxgi_budget = 3688 * MiB;
        rb1.dxgi_usage = 5372 * MiB;
        rb1.cuda_free = 128 * MiB;
        rb1.margin_bytes = 384 * MiB;
        rb1.target_cap_margin = 256 * MiB;
        const WddmCliffRollbackDecision r1 = evaluate_wddm_cliff_rollback(rb1);
        CHECK(!r1.cliff_recovered);
        CHECK(!r1.learned_cliff_cap);
        CHECK(!r1.should_stop);

        WddmCliffRollbackInput rb2 = rb1;
        rb2.dxgi_budget = 7131 * MiB;
        rb2.cuda_free = 1759 * MiB;
        const WddmCliffRollbackDecision r2 = evaluate_wddm_cliff_rollback(rb2);
        CHECK(r2.cliff_recovered);
        CHECK(r2.learned_cliff_cap);
        CHECK(r2.next_cliff_cap == 5372 * MiB);
        CHECK(!r2.should_stop);

        WddmCliffRollbackInput rb3 = rb2;
        rb3.cliff_recovered = true;
        rb3.current_cliff_cap = r2.next_cliff_cap;
        rb3.dxgi_usage = 5116 * MiB;
        rb3.cuda_free = 2015 * MiB;
        const WddmCliffRollbackDecision r3 = evaluate_wddm_cliff_rollback(rb3);
        CHECK(r3.should_stop);
        CHECK(r3.next_cliff_cap == 5372 * MiB);
    }

    // 4. Gradual 2-step collapse (< 256 MiB dip keeps peak, then >= 256 MiB + margin breach triggers cliff).
    {
        WddmCliffStepInput s1{};
        s1.dxgi_ok = true;
        s1.peak_dxgi_budget = 7131 * MiB;
        s1.dxgi_budget = 6950 * MiB;
        s1.dxgi_usage = 5500 * MiB;
        s1.cuda_free = 1450 * MiB;
        s1.margin_bytes = 384 * MiB;
        const WddmCliffStepDecision d1 = evaluate_wddm_cliff_step(s1);
        CHECK(!d1.budget_collapsed);
        CHECK(!d1.over_margin);
        CHECK(d1.next_peak_dxgi_budget == 7131 * MiB);

        WddmCliffStepInput s2 = s1;
        s2.peak_dxgi_budget = d1.next_peak_dxgi_budget;
        s2.dxgi_budget = 3688 * MiB;
        s2.cuda_free = 0;
        const WddmCliffStepDecision d2 = evaluate_wddm_cliff_step(s2);
        CHECK(d2.budget_collapsed);
        CHECK(d2.over_margin);
    }

    // 5. Persistent external app lowers budget into margin: rollback stops once full margin_bytes is restored.
    {
        WddmCliffStepInput in{};
        in.dxgi_ok = true;
        in.peak_dxgi_budget = 11227 * MiB;
        in.dxgi_budget = 7200 * MiB;
        in.dxgi_usage = 7000 * MiB;
        in.cuda_free = 100 * MiB;
        in.margin_bytes = 512 * MiB;
        const WddmCliffStepDecision d = evaluate_wddm_cliff_step(in);
        CHECK(d.budget_collapsed);
        CHECK(d.over_margin);

        WddmCliffRollbackInput rb{};
        rb.dxgi_ok = true;
        rb.budget_collapsed = d.budget_collapsed;
        rb.peak_dxgi_budget = 11227 * MiB;
        rb.dxgi_budget = 7200 * MiB;
        rb.dxgi_usage = 6680 * MiB;
        rb.cuda_free = 520 * MiB;
        rb.margin_bytes = 512 * MiB;
        rb.target_cap_margin = 256 * MiB;
        const WddmCliffRollbackDecision r = evaluate_wddm_cliff_rollback(rb);
        CHECK(r.should_stop);
        CHECK(!r.cliff_recovered);
        CHECK(!r.learned_cliff_cap);
        CHECK(r.next_cliff_cap == 0);
    }

    // 6. !budget_collapsed && over_margin rollback never learns a cliff cap even when cliff_recovered is false,
    //    and requires full margin_bytes (not target_cap_margin) before stopping.
    {
        WddmCliffRollbackInput rb{};
        rb.dxgi_ok = true;
        rb.budget_collapsed = false;
        rb.cliff_recovered = false;
        rb.peak_dxgi_budget = 20521 * MiB;
        rb.dxgi_budget = 20521 * MiB;
        rb.dxgi_usage = 20100 * MiB;  // 421 MiB free: >= target_cap_margin (256 MiB), < margin_bytes (1280 MiB)
        rb.cuda_free = 421 * MiB;
        rb.margin_bytes = 1280 * MiB;
        rb.target_cap_margin = 256 * MiB;
        const WddmCliffRollbackDecision r1 = evaluate_wddm_cliff_rollback(rb);
        CHECK(!r1.learned_cliff_cap);
        CHECK(!r1.cliff_recovered);
        CHECK(r1.next_cliff_cap == 0);
        CHECK(!r1.should_stop);

        // Once full margin_bytes is restored, rollback stops cleanly without learning a cliff cap.
        rb.dxgi_usage = 19200 * MiB;
        rb.cuda_free = 1321 * MiB;
        const WddmCliffRollbackDecision r2 = evaluate_wddm_cliff_rollback(rb);
        CHECK(!r2.learned_cliff_cap);
        CHECK(!r2.cliff_recovered);
        CHECK(r2.next_cliff_cap == 0);
        CHECK(r2.should_stop);
    }

    // 7. Tighter second cliff cap learned at a lower external-app budget pairs cliff_peak_budget with the
    //    active cap so it clears cleanly once raw DXGI budget rebounds back to the original full budget.
    {
        uint64_t cliff_cap = 0;
        uint64_t cliff_peak_b = 0;

        // First cliff at full 11227 MiB budget learns 8000 MiB cap paired with 11227 MiB peak.
        record_wddm_cliff_cap(cliff_cap, cliff_peak_b, 8000 * MiB, 11227 * MiB);
        CHECK(cliff_cap == 8000 * MiB);
        CHECK(cliff_peak_b == 11227 * MiB);
        CHECK(!should_clear_wddm_cliff_cap(true, 11227 * MiB, cliff_cap, cliff_peak_b));

        // External app dips DXGI budget to 7736 MiB and a second cliff tightens cap to 5500 MiB:
        // peak must update to 7736 MiB (not stay pinned at 11227 MiB via std::max).
        record_wddm_cliff_cap(cliff_cap, cliff_peak_b, 5500 * MiB, 7736 * MiB);
        CHECK(cliff_cap == 5500 * MiB);
        CHECK(cliff_peak_b == 7736 * MiB);
        CHECK(!should_clear_wddm_cliff_cap(true, 7736 * MiB, cliff_cap, cliff_peak_b));

        // A looser candidate cap does not replace either the active tighter cap or its paired peak.
        record_wddm_cliff_cap(cliff_cap, cliff_peak_b, 6000 * MiB, 9000 * MiB);
        CHECK(cliff_cap == 5500 * MiB);
        CHECK(cliff_peak_b == 7736 * MiB);

        // Once the external app exits and raw DXGI budget rebounds to 11227 MiB, the 5500 MiB cap clears.
        CHECK(should_clear_wddm_cliff_cap(true, 11227 * MiB, cliff_cap, cliff_peak_b));
    }

    // 7b. #906a: RTX 3080 12 GB display GPU routine DWM trim with healthy margin re-baselines cleanly.
    {
        WddmCliffStepInput in{};
        in.dxgi_ok = true;
        in.peak_dxgi_budget = 11323 * MiB;
        in.dxgi_budget = 10777 * MiB;
        in.dxgi_usage = 8268 * MiB;
        in.cuda_free = 3055 * MiB;
        in.margin_bytes = 1040 * MiB;
        const WddmCliffStepDecision d = evaluate_wddm_cliff_step(in);
        CHECK(!d.budget_collapsed);
        CHECK(!d.over_margin);
        CHECK(d.next_peak_dxgi_budget == 10777 * MiB);
    }

    // 7c. #906b: RTX 5060 8 GB display GPU non-breach trim re-baselines cleanly, while a real follow-on
    //     8 GB cliff at the same usage still triggers rollback and preserves the re-baselined peak.
    {
        WddmCliffStepInput dip{};
        dip.dxgi_ok = true;
        dip.peak_dxgi_budget = 7127 * MiB;
        dip.dxgi_budget = 6558 * MiB;
        dip.dxgi_usage = 4790 * MiB;
        dip.cuda_free = 2337 * MiB;
        dip.margin_bytes = 820 * MiB;
        const WddmCliffStepDecision d1 = evaluate_wddm_cliff_step(dip);
        CHECK(!d1.budget_collapsed);
        CHECK(!d1.over_margin);
        CHECK(d1.next_peak_dxgi_budget == 6558 * MiB);

        WddmCliffStepInput cliff = dip;
        cliff.peak_dxgi_budget = d1.next_peak_dxgi_budget;
        cliff.dxgi_budget = 4600 * MiB;
        cliff.cuda_free = 128 * MiB;
        const WddmCliffStepDecision d2 = evaluate_wddm_cliff_step(cliff);
        CHECK(d2.budget_collapsed);
        CHECK(d2.over_margin);
        CHECK(d2.next_peak_dxgi_budget == 6558 * MiB);
    }

    // 8. Cliff cap recovery and uint64_t overflow safety.
    {
        const uint64_t umax = std::numeric_limits<uint64_t>::max();
        CHECK(!should_clear_wddm_cliff_cap(true, 7131 * MiB, 5372 * MiB, 7131 * MiB));
        CHECK(!should_clear_wddm_cliff_cap(true, 7331 * MiB, 5372 * MiB, 7131 * MiB));
        CHECK(should_clear_wddm_cliff_cap(true, 7387 * MiB, 5372 * MiB, 7131 * MiB));
        CHECK(should_clear_wddm_cliff_cap(true, 11227 * MiB, 5372 * MiB, 7131 * MiB));
        CHECK(!should_clear_wddm_cliff_cap(true, 11227 * MiB, 0, 7131 * MiB));
        CHECK(!should_clear_wddm_cliff_cap(true, 11227 * MiB, 5372 * MiB, 0));
        CHECK(!should_clear_wddm_cliff_cap(false, 11227 * MiB, 5372 * MiB, 7131 * MiB));
        CHECK(!should_clear_wddm_cliff_cap(true, umax, 5372 * MiB, umax - 100 * MiB));
        CHECK(should_clear_wddm_cliff_cap(true, umax, 5372 * MiB, umax - 256 * MiB));

        WddmCliffStepInput ov_step{};
        ov_step.dxgi_ok = true;
        ov_step.peak_dxgi_budget = umax;
        ov_step.dxgi_budget = umax - 1;
        ov_step.dxgi_usage = umax;
        ov_step.cuda_free = umax;
        ov_step.margin_bytes = 512 * MiB;
        const WddmCliffStepDecision ov_d = evaluate_wddm_cliff_step(ov_step);
        CHECK(ov_d.over_margin);

        WddmCliffRollbackInput ov_rb{};
        ov_rb.dxgi_ok = true;
        ov_rb.budget_collapsed = true;
        ov_rb.peak_dxgi_budget = umax;
        ov_rb.dxgi_budget = umax - 1;
        ov_rb.dxgi_usage = umax;
        ov_rb.cuda_free = umax;
        ov_rb.margin_bytes = 512 * MiB;
        ov_rb.target_cap_margin = 256 * MiB;
        const WddmCliffRollbackDecision ov_r = evaluate_wddm_cliff_rollback(ov_rb);
        CHECK(!ov_r.should_stop);
    }
}

void test_wddm_prefill_kick_policy_904() {
    // 1. Env parsing: auto/unset, off/false/no/0, on/true/yes, valid integers, clamping, strict rejections.
    CHECK(parse_wddm_prefill_kick_env(nullptr) == -1);
    CHECK(parse_wddm_prefill_kick_env("") == -1);
    CHECK(parse_wddm_prefill_kick_env("   ") == -1);
    CHECK(parse_wddm_prefill_kick_env("auto") == -1);
    CHECK(parse_wddm_prefill_kick_env("AUTO") == -1);
    CHECK(parse_wddm_prefill_kick_env("  Auto\t") == -1);

    CHECK(parse_wddm_prefill_kick_env("0") == 0);
    CHECK(parse_wddm_prefill_kick_env("off") == 0);
    CHECK(parse_wddm_prefill_kick_env("OFF") == 0);
    CHECK(parse_wddm_prefill_kick_env("false") == 0);
    CHECK(parse_wddm_prefill_kick_env("no") == 0);

    CHECK(parse_wddm_prefill_kick_env("on") == kDefaultWddmPrefillKickMs);
    CHECK(parse_wddm_prefill_kick_env("true") == kDefaultWddmPrefillKickMs);
    CHECK(parse_wddm_prefill_kick_env("yes") == kDefaultWddmPrefillKickMs);
    CHECK(parse_wddm_prefill_kick_env(" YES ") == kDefaultWddmPrefillKickMs);

    CHECK(parse_wddm_prefill_kick_env("1") == 1);
    CHECK(parse_wddm_prefill_kick_env("4") == 4);
    CHECK(parse_wddm_prefill_kick_env("25") == 25);
    CHECK(parse_wddm_prefill_kick_env("  25  ") == 25);
    CHECK(parse_wddm_prefill_kick_env("5000") == kMaxWddmPrefillKickMs);
    CHECK(parse_wddm_prefill_kick_env("999999999999999999999999") == kMaxWddmPrefillKickMs);

    CHECK(parse_wddm_prefill_kick_env("-5") == -1);
    CHECK(parse_wddm_prefill_kick_env("12ms") == -1);
    CHECK(parse_wddm_prefill_kick_env("+4") == -1);
    CHECK(parse_wddm_prefill_kick_env("abc") == -1);

    // 2. Policy resolution across auto, explicit disable, and explicit ms override.
    CHECK(resolve_wddm_prefill_kick_ms({true, false, -1}) == kDefaultWddmPrefillKickMs);
    CHECK(resolve_wddm_prefill_kick_ms({false, false, -1}) == 0);
    CHECK(resolve_wddm_prefill_kick_ms({true, true, -1}) == 0);
    CHECK(resolve_wddm_prefill_kick_ms({true, false, 0}) == 0);
    CHECK(resolve_wddm_prefill_kick_ms({false, true, 12}) == 12);
    CHECK(resolve_wddm_prefill_kick_ms({false, false, 5000}) == kMaxWddmPrefillKickMs);

    // 3. Slow path with poll_interval == 0ms skips on_tick completely and wakes cleanly on notify.
    {
        std::mutex mtx;
        std::condition_variable cv;
        std::atomic<bool> done{false};
        std::atomic<int> ticks{0};
        std::thread producer([&] {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            {
                std::lock_guard<std::mutex> lk(mtx);
                done.store(true, std::memory_order_release);
            }
            cv.notify_all();
        });
        wait_with_periodic_kick(mtx, cv, done, std::chrono::milliseconds(0), [&]() -> KickTick {
            ticks.fetch_add(1, std::memory_order_acq_rel);
            return KickTick::Continue;
        });
        producer.join();
        CHECK(done.load(std::memory_order_acquire));
        CHECK(ticks.load(std::memory_order_acquire) == 0);
    }
}

void test_stage_lend_decode_policy() {
    constexpr size_t kTailPad = 512;
    constexpr size_t kGrain = 2 * MiB;

    // 1. Strict opt-in env parsing: only exact "1" enables it.
    CHECK(!parse_stage_lend_decode_env(nullptr));
    CHECK(!parse_stage_lend_decode_env(""));
    CHECK(!parse_stage_lend_decode_env("0"));
    CHECK(!parse_stage_lend_decode_env("true"));
    CHECK(!parse_stage_lend_decode_env("on"));
    CHECK(!parse_stage_lend_decode_env("10"));
    CHECK(!parse_stage_lend_decode_env(" 1"));
    CHECK(!parse_stage_lend_decode_env("1 "));
    CHECK(!parse_stage_lend_decode_env("2"));
    CHECK(parse_stage_lend_decode_env("1"));

    // 2. Typical 128 MiB narrow staging with ~1.7 MiB expert and 2 MiB VMM grain:
    //    floor_target = 16 MiB, mapped_floor = up_to(16 MiB + 512, 2 MiB) = 18 MiB -> floor_bytes = 18 MiB - 512,
    //    reclaiming 130 MiB - 18 MiB = 112 MiB of VMM pages during decode.
    {
        const size_t one_exp = 1750 * 1024;
        const size_t floor = compute_stage_decode_floor_bytes(128 * MiB, one_exp, kTailPad, kGrain);
        CHECK(floor == 18 * MiB - kTailPad);
        CHECK(floor >= one_exp);
        CHECK(floor < 128 * MiB);
    }

    // 3. Large single expert (> 16 MiB, e.g. 24 MiB): floor scales up to >= one_expert while still reclaiming >= 16 MiB.
    {
        const size_t huge_exp = 24 * MiB;
        const size_t floor = compute_stage_decode_floor_bytes(128 * MiB, huge_exp, kTailPad, kGrain);
        CHECK(floor == 26 * MiB - kTailPad);
        CHECK(floor >= huge_exp);
        CHECK(floor < 128 * MiB);

        // Huge single expert close to stage_narrow (< 16 MiB savings): ineligible (0).
        CHECK(compute_stage_decode_floor_bytes(32 * MiB, 24 * MiB, kTailPad, kGrain) == 0);
        CHECK(compute_stage_decode_floor_bytes(128 * MiB, 120 * MiB, kTailPad, kGrain) == 0);
    }

    // 4. Tiny stage_narrow <= 16 MiB or insufficient (< 16 MiB) savings or invalid/overflowing inputs -> 0.
    CHECK(compute_stage_decode_floor_bytes(16 * MiB, 2 * MiB, kTailPad, kGrain) == 0);
    CHECK(compute_stage_decode_floor_bytes(8 * MiB, 2 * MiB, kTailPad, kGrain) == 0);
    CHECK(compute_stage_decode_floor_bytes(30 * MiB, 2 * MiB, kTailPad, kGrain) == 0);  // mapped 32 - 18 = 14 MiB < 16 MiB
    CHECK(compute_stage_decode_floor_bytes(32 * MiB, 2 * MiB, kTailPad, kGrain) == 18 * MiB - kTailPad);  // 34 - 18 = 16 MiB
    CHECK(compute_stage_decode_floor_bytes(0, 2 * MiB, kTailPad, kGrain) == 0);
    CHECK(compute_stage_decode_floor_bytes(128 * MiB, 0, kTailPad, kGrain) == 0);
    CHECK(compute_stage_decode_floor_bytes(128 * MiB, 2 * MiB, kTailPad, 0) == 0);
    CHECK(compute_stage_decode_floor_bytes(std::numeric_limits<size_t>::max(), 2 * MiB, kTailPad, kGrain) == 0);
    CHECK(compute_stage_decode_floor_bytes(128 * MiB, std::numeric_limits<size_t>::max(), kTailPad, kGrain) == 0);

    // 5. should_lend_stage_on_end_read() eligibility and every lifecycle guard.
    StageLendEndReadInput base{};
    base.allow_refill = true;
    base.stage_lend_decode = true;
    base.vmm = true;
    base.split = false;
    base.all_cached = false;
    base.recording = false;
    base.stage_lent = false;
    base.stage_decode_lent = false;
    base.in_read = false;
    base.has_exp = true;
    base.freeze_experts = false;
    base.card_far = false;
    base.ahead_slots = 0;
    base.stage_decode_floor = 18 * MiB - kTailPad;
    base.stage_mapped = 130 * MiB;
    base.stage_tail_pad = kTailPad;
    base.grain = kGrain;
    CHECK(should_lend_stage_on_end_read(base));

    auto reject_if = [&](auto mutate) {
        StageLendEndReadInput t = base;
        mutate(t);
        CHECK(!should_lend_stage_on_end_read(t));
    };
    reject_if([](StageLendEndReadInput& t) { t.allow_refill = false; });
    reject_if([](StageLendEndReadInput& t) { t.stage_lend_decode = false; });
    reject_if([](StageLendEndReadInput& t) { t.vmm = false; });
    reject_if([](StageLendEndReadInput& t) { t.split = true; });
    reject_if([](StageLendEndReadInput& t) { t.all_cached = true; });
    reject_if([](StageLendEndReadInput& t) { t.recording = true; });
    reject_if([](StageLendEndReadInput& t) { t.stage_lent = true; });
    reject_if([](StageLendEndReadInput& t) { t.stage_decode_lent = true; });
    reject_if([](StageLendEndReadInput& t) { t.in_read = true; });
    reject_if([](StageLendEndReadInput& t) { t.has_exp = false; });
    reject_if([](StageLendEndReadInput& t) { t.freeze_experts = true; });
    reject_if([](StageLendEndReadInput& t) { t.card_far = true; });
    reject_if([](StageLendEndReadInput& t) { t.ahead_slots = 4; });
    reject_if([](StageLendEndReadInput& t) { t.stage_decode_floor = 0; });
    reject_if([](StageLendEndReadInput& t) { t.grain = 0; });
    reject_if([](StageLendEndReadInput& t) { t.stage_mapped = 18 * MiB; });   // already at floor
    reject_if([](StageLendEndReadInput& t) { t.stage_mapped = 16 * MiB; });   // below floor

    // 6. stage_needs_restore_for_bytes(): fast path when not decode-lent, floor-fitting vs overflow when lent.
    const size_t floor_bytes = 18 * MiB - kTailPad;
    CHECK(!stage_needs_restore_for_bytes(/*decode_lent=*/false, floor_bytes, 64 * MiB, kTailPad));
    CHECK(!stage_needs_restore_for_bytes(/*decode_lent=*/true, floor_bytes, 4 * MiB, kTailPad));
    CHECK(!stage_needs_restore_for_bytes(/*decode_lent=*/true, floor_bytes, floor_bytes + kTailPad, kTailPad));
    CHECK(stage_needs_restore_for_bytes(/*decode_lent=*/true, floor_bytes, floor_bytes + kTailPad + 1, kTailPad));
    CHECK(stage_needs_restore_for_bytes(/*decode_lent=*/true, floor_bytes, 64 * MiB, kTailPad));
    // Default tail_pad=0 overload still works cleanly.
    CHECK(!stage_needs_restore_for_bytes(/*decode_lent=*/true, floor_bytes, floor_bytes));
    CHECK(stage_needs_restore_for_bytes(/*decode_lent=*/true, floor_bytes, floor_bytes + 1));

    // 7. split_widen_stage_cut(): Turn 1 lend -> Turn 2 widen -> narrow -> lend must leave stage_cut_ == 0.
    {
        // Normal widen when not decode-lent (decode_restore_bytes == 0): entire shrink goes to wide_cut.
        const WidenStageCutSplit s_plain = split_widen_stage_cut(384 * MiB, 0, /*narrow_restored=*/true);
        CHECK(s_plain.decode_restore_cut == 0);
        CHECK(s_plain.wide_cut == 384 * MiB);

        // Turn 1 lend freed 112 MiB ([18 MiB, 130 MiB)); Turn 2 widens from 18 MiB to 514 MiB (+496 MiB total:
        // 112 MiB decode_restore + 384 MiB wide_extra). Suppose cache shrinks 496 MiB to fund it:
        // only 384 MiB belongs in stage_cut_ (reclaimed by narrow_stage()); the 112 MiB is reclaimed by lend!
        const size_t decode_restore_bytes = 112 * MiB;
        const size_t wide_extra_bytes = 384 * MiB;
        size_t stage_cut = 0;
        const WidenStageCutSplit s_turn2 =
            split_widen_stage_cut(decode_restore_bytes + wide_extra_bytes, decode_restore_bytes,
                                  /*narrow_restored=*/true);
        CHECK(s_turn2.decode_restore_cut == decode_restore_bytes);
        CHECK(s_turn2.wide_cut == wide_extra_bytes);
        stage_cut += s_turn2.wide_cut;

        // narrow_stage() unmaps [130 MiB, 514 MiB) -> frees 384 MiB and regrows cache by 384 MiB -> stage_cut == 0.
        const size_t narrow_grow = std::min(stage_cut, wide_extra_bytes);
        stage_cut -= narrow_grow;
        CHECK(stage_cut == 0);

        // Next lend_stage_for_decode() unmaps [18 MiB, 130 MiB) -> frees 112 MiB -> regrows cache by 112 MiB;
        // stage_cut stays 0 so subsequent decode step_impl() never repeatedly triggers narrow_stage().
        const size_t lend_grow = decode_restore_bytes;
        if (stage_cut > 0 && lend_grow > 0) stage_cut -= std::min(stage_cut, lend_grow);
        CHECK(stage_cut == 0);

        // Partial shrink (free VRAM already covered part of want; shrunk < decode_restore_bytes):
        // wide_cut must saturate to 0, never underflow.
        const WidenStageCutSplit s_partial = split_widen_stage_cut(64 * MiB, 112 * MiB, /*narrow_restored=*/true);
        CHECK(s_partial.decode_restore_cut == 64 * MiB);
        CHECK(s_partial.wide_cut == 0);

        // OOM during [floor, narrow) restore (narrow_restored == false): all shrunk bytes are returned directly
        // on rollback and wide_cut is 0 so zero residual stage_cut_ leaks.
        const WidenStageCutSplit s_oom = split_widen_stage_cut(496 * MiB, 112 * MiB, /*narrow_restored=*/false);
        CHECK(s_oom.decode_restore_cut == 496 * MiB);
        CHECK(s_oom.wide_cut == 0);

        // Defensive deduct in lend_stage_for_decode() if any residual stage_cut_ remained from partial narrow headroom.
        size_t residual_cut = 32 * MiB;
        const size_t actual_lend_grow = 112 * MiB;
        residual_cut -= std::min(residual_cut, actual_lend_grow);
        CHECK(residual_cut == 0);

        // Merged async_return_ reclaim: regular loan_reclaim (384 MiB) + decode_freed (112 MiB) = 496 MiB.
        // If headroom caps grow to 420 MiB (>= 384 MiB loan_reclaim), residual stage_cut_ MUST be 0 (never carry
        // decode_freed remainder into stage_cut_!). If grow < loan_reclaim (e.g. 300 MiB), residual is 84 MiB.
        CHECK(residual_stage_cut_after_merged_reclaim(384 * MiB, 496 * MiB) == 0);
        CHECK(residual_stage_cut_after_merged_reclaim(384 * MiB, 420 * MiB) == 0);
        CHECK(residual_stage_cut_after_merged_reclaim(384 * MiB, 384 * MiB) == 0);
        CHECK(residual_stage_cut_after_merged_reclaim(384 * MiB, 300 * MiB) == 84 * MiB);
        CHECK(residual_stage_cut_after_merged_reclaim(0, 64 * MiB) == 0);
        CHECK(residual_stage_cut_after_merged_reclaim(0, 0) == 0);
    }
}

void test_effective_dxgi_usage_with_claimed() {
    // 1. Direct helper behavior: lagging driver, faster-updated driver, zero claimed, and uint64_t overflow.
    CHECK(effective_dxgi_usage_with_claimed(3978 * MiB, 3978 * MiB, 0) == 3978 * MiB);
    CHECK(effective_dxgi_usage_with_claimed(4020 * MiB, 3978 * MiB, 0) == 4020 * MiB);
    CHECK(effective_dxgi_usage_with_claimed(3978 * MiB, 3978 * MiB, 512 * MiB) == 4490 * MiB);
    CHECK(effective_dxgi_usage_with_claimed(3900 * MiB, 3978 * MiB, 256 * MiB) == 4234 * MiB);
    CHECK(effective_dxgi_usage_with_claimed(4334 * MiB, 3978 * MiB, 256 * MiB) == 4334 * MiB);

    const uint64_t umax = std::numeric_limits<uint64_t>::max();
    CHECK(effective_dxgi_usage_with_claimed(0, umax - 10, 100) == umax);
    CHECK(effective_dxgi_usage_with_claimed(0, 100, umax - 50) == umax);
    CHECK(effective_dxgi_usage_with_claimed(umax, 100, 200) == umax);

    // 2. Multi-step claim simulation matching RTX 5060 Laptop 8 GB WDDM 591.91 overshoot:
    //    dxgi_budget = 6256 MiB, initial usage = 3978 MiB, cuda_free = 3231 MiB.
    //    Covers both startup effective margin (848 MiB = 768 + 80) and post-warmup margin (768 MiB, where
    //    captured graphs are already included in dxgi_usage).
    constexpr uint64_t kBudget = 6256 * MiB;
    constexpr uint64_t kBaseUsage = 3978 * MiB;
    constexpr uint64_t kInitialCudaFree = 3231 * MiB;
    constexpr uint64_t kPage = 2 * MiB;
    constexpr uint64_t kStep = 256 * MiB;

    auto simulate_claim = [&](bool use_guard, bool ignore_dxgi, uint64_t margin, uint64_t initial_pool,
                              uint64_t limit_pool, auto budget_fn, auto usage_fn, auto alloc_cap_fn) -> uint64_t {
        uint64_t claimed = 0;
        uint64_t cuda_free = kInitialCudaFree;
        uint64_t base_usage = kBaseUsage;
        uint64_t prev_eff_usage = kBaseUsage;
        for (int iter = 0; iter < 64; ++iter) {
            const uint64_t budget = budget_fn(iter, claimed);
            const uint64_t queried = usage_fn(iter, claimed);
            if (claimed == 0) base_usage = queried;
            const uint64_t eff_usage =
                use_guard ? effective_dxgi_usage_with_claimed(queried, base_usage, claimed) : queried;
            if (use_guard) CHECK(eff_usage >= prev_eff_usage);
            prev_eff_usage = eff_usage;

            VpoolClaimStepInput in{};
            in.ignore_dxgi_budget = ignore_dxgi;
            in.dxgi_valid = true;
            in.dxgi_budget_bytes = budget;
            in.dxgi_usage_bytes = eff_usage;
            in.cuda_free_bytes = cuda_free;
            in.margin_bytes = margin;
            in.page_bytes = kPage;
            in.step_bytes = kStep;
            in.current_pool_bytes = initial_pool + claimed;
            in.limit_bytes = limit_pool;
            const uint64_t room = compute_vpool_claim_step(in);
            if (room < kPage) break;
            const uint64_t aligned_room = (room / kPage) * kPage;
            const uint64_t got = std::min(aligned_room, alloc_cap_fn(iter, aligned_room));
            claimed += got;
            cuda_free -= got;
            if (got + kPage <= room) break;  // mirrors Engine::vpool_claim_to_budget()
        }
        CHECK(cuda_free >= margin);
        CHECK(initial_pool + claimed <= limit_pool);
        return claimed;
    };
    const auto const_budget = [](int, uint64_t) { return kBudget; };
    const auto frozen_usage = [](int, uint64_t) { return kBaseUsage; };
    const auto full_alloc = [](int, uint64_t r) { return r; };

    // Startup margin (848 MiB): unguarded hits cuda_free floor (2382 MiB); guarded stops at 1430 MiB.
    CHECK(simulate_claim(false, false, 848 * MiB, 0, 16384 * MiB, const_budget, frozen_usage, full_alloc) ==
          2382 * MiB);
    const uint64_t guarded_848 =
        simulate_claim(true, false, 848 * MiB, 0, 16384 * MiB, const_budget, frozen_usage, full_alloc);
    CHECK(guarded_848 == 1430 * MiB);
    CHECK(kBaseUsage + guarded_848 <= kBudget - 848 * MiB);

    // Post-warmup margin (768 MiB): unguarded hits 2462 MiB; guarded stops at 1510 MiB.
    CHECK(simulate_claim(false, false, 768 * MiB, 0, 16384 * MiB, const_budget, frozen_usage, full_alloc) ==
          2462 * MiB);
    const uint64_t guarded_768 =
        simulate_claim(true, false, 768 * MiB, 0, 16384 * MiB, const_budget, frozen_usage, full_alloc);
    CHECK(guarded_768 == 1510 * MiB);
    CHECK(kBaseUsage + guarded_768 <= kBudget - 768 * MiB);

    // Physical mode (--vram-physical) ignores DXGI budget and remains unchanged.
    CHECK(simulate_claim(true, true, 848 * MiB, 0, 16384 * MiB, const_budget, frozen_usage, full_alloc) ==
          2382 * MiB);

    // 3. Partial DXGI lag (driver reports only 50% of claimed bytes per step).
    const auto half_lag_usage = [](int, uint64_t claimed) { return kBaseUsage + claimed / 2; };
    CHECK(simulate_claim(false, false, 768 * MiB, 0, 16384 * MiB, const_budget, half_lag_usage, full_alloc) ==
          2462 * MiB);
    const uint64_t guarded_half =
        simulate_claim(true, false, 768 * MiB, 0, 16384 * MiB, const_budget, half_lag_usage, full_alloc);
    CHECK(guarded_half == 1510 * MiB);
    CHECK(kBaseUsage + guarded_half <= kBudget - 768 * MiB);

    // 4. Mid-loop queried_usage drop after claimed > 0 clamps monotonically to base + claimed.
    const auto drop_usage = [](int iter, uint64_t) { return iter == 0 ? kBaseUsage : kBaseUsage - 500 * MiB; };
    const uint64_t guarded_drop_usage =
        simulate_claim(true, false, 768 * MiB, 0, 16384 * MiB, const_budget, drop_usage, full_alloc);
    CHECK(guarded_drop_usage == 1510 * MiB);
    CHECK(kBaseUsage + guarded_drop_usage <= kBudget - 768 * MiB);

    // 5. Mid-loop dxgi_budget drop stops strictly once eff_usage + margin + page > new_budget.
    const auto drop_budget = [](int iter, uint64_t) { return iter < 2 ? kBudget : 5500 * MiB; };
    const uint64_t guarded_drop_budget =
        simulate_claim(true, false, 768 * MiB, 0, 16384 * MiB, drop_budget, frozen_usage, full_alloc);
    CHECK(guarded_drop_budget == 754 * MiB);
    CHECK(kBaseUsage + guarded_drop_budget <= 5500 * MiB - 768 * MiB);

    // 6. Partial cuMemCreate failure (got_bytes < room) exits cleanly on the failed step and preserves margin.
    const auto partial_alloc = [](int iter, uint64_t r) { return iter == 0 ? 128 * MiB : r; };
    const uint64_t guarded_partial =
        simulate_claim(true, false, 768 * MiB, 0, 16384 * MiB, const_budget, frozen_usage, partial_alloc);
    CHECK(guarded_partial == 128 * MiB);
    CHECK(kBaseUsage + guarded_partial <= kBudget - 768 * MiB);

    // 7. Non-zero initial current_pool_bytes (matching resize_card_cache() limit_pool = vpool_bytes() + add_cap).
    const uint64_t init_pool = 2048 * MiB;
    CHECK(simulate_claim(true, false, 768 * MiB, init_pool, init_pool + 1000 * MiB, const_budget, frozen_usage,
                         full_alloc) == 1000 * MiB);
    const uint64_t dxgi_capped_nonzero =
        simulate_claim(true, false, 768 * MiB, init_pool, init_pool + 2000 * MiB, const_budget, frozen_usage,
                       full_alloc);
    CHECK(dxgi_capped_nonzero == 1510 * MiB);
    CHECK(kBaseUsage + dxgi_capped_nonzero <= kBudget - 768 * MiB);
}

void test_effective_cuda_free_with_claimed() {
    // 1. Direct helper behavior: frozen cudaMemGetInfo, accurate driver update, external drop, underflow, UINT64_MAX.
    CHECK(effective_cuda_free_with_claimed(3179 * MiB, 3179 * MiB, 0) == 3179 * MiB);
    CHECK(effective_cuda_free_with_claimed(3179 * MiB, 3179 * MiB, 256 * MiB) == 2923 * MiB);
    CHECK(effective_cuda_free_with_claimed(3179 * MiB, 3179 * MiB, 512 * MiB) == 2667 * MiB);
    CHECK(effective_cuda_free_with_claimed(2923 * MiB, 3179 * MiB, 256 * MiB) == 2923 * MiB);
    CHECK(effective_cuda_free_with_claimed(2500 * MiB, 3179 * MiB, 256 * MiB) == 2500 * MiB);
    CHECK(effective_cuda_free_with_claimed(3179 * MiB, 3179 * MiB, 4000 * MiB) == 0);
    CHECK(effective_cuda_free_with_claimed(100, std::numeric_limits<uint64_t>::max(), 0) == 100);
    CHECK(effective_cuda_free_with_claimed(100, 50, std::numeric_limits<uint64_t>::max()) == 0);

    // 2. 10-step RTX 5060 Laptop 8 GB WDDM 591.91 DIAG_CLAIM replay:
    //    cudaMemGetInfo stays frozen at 3179 MiB across all 10 cuMemCreate() steps while DXGI usage advances
    //    from 3952 MiB. Even if DXGI budget is high (8000 MiB), effective_cuda_free_with_claimed() stops cleanly
    //    at 2410 MiB (leaving 769 >= 768 MiB margin) instead of overshooting physical free VRAM.
    constexpr uint64_t kBaseFree = 3179 * MiB;
    constexpr uint64_t kBaseUsage = 3952 * MiB;
    constexpr uint64_t kMargin = 768 * MiB;
    constexpr uint64_t kPage = 2 * MiB;
    constexpr uint64_t kStep = 256 * MiB;
    uint64_t claimed = 0;
    uint64_t prev_eff_free = kBaseFree;
    int steps = 0;
    for (; steps < 32; ++steps) {
        const uint64_t eff_free = effective_cuda_free_with_claimed(kBaseFree, kBaseFree, claimed);
        CHECK(eff_free <= prev_eff_free);
        prev_eff_free = eff_free;

        VpoolClaimStepInput in{};
        in.dxgi_valid = true;
        in.dxgi_budget_bytes = 8000 * MiB;
        in.dxgi_usage_bytes = kBaseUsage + claimed;
        in.cuda_free_bytes = eff_free;
        in.margin_bytes = kMargin;
        in.page_bytes = kPage;
        in.step_bytes = kStep;
        in.current_pool_bytes = claimed;
        in.limit_bytes = 16384 * MiB;
        const uint64_t room = compute_vpool_claim_step(in);
        if (room < kPage) break;
        claimed += (room / kPage) * kPage;
    }
    CHECK(steps == 10);
    CHECK(claimed == 2410 * MiB);
    CHECK(kBaseFree - claimed == 769 * MiB);
    CHECK(kBaseFree - claimed >= kMargin);
}

void test_vpool_wddm_cliff_cap_record_and_clear() {
    // Replays RTX 5060 Laptop 8 GB c2_1214_rel_1ghog snap-collapse:
    // raw DXGI budget snapped 7131 -> 6256 MiB when usage crossed 6362 MiB during VRAM 768 claim.
    uint64_t cliff_cap = 0;
    uint64_t cliff_peak_b = 0;
    record_wddm_cliff_cap(cliff_cap, cliff_peak_b, 6256 * MiB, 7131 * MiB);
    CHECK(cliff_cap == 6256 * MiB);
    CHECK(cliff_peak_b == 7131 * MiB);
    CHECK(!should_clear_wddm_cliff_cap(true, 7131 * MiB, cliff_cap, cliff_peak_b));

    auto run_claim = [&](uint64_t raw_budget, uint64_t active_cap) -> uint64_t {
        constexpr uint64_t kBaseUsage = 3952 * MiB;
        constexpr uint64_t kBaseFree = 3179 * MiB;
        constexpr uint64_t kMargin = 768 * MiB;
        constexpr uint64_t kPage = 2 * MiB;
        constexpr uint64_t kStep = 256 * MiB;
        const uint64_t eff_budget = (active_cap > 0) ? std::min(raw_budget, active_cap) : raw_budget;
        uint64_t claimed = 0;
        for (int iter = 0; iter < 32; ++iter) {
            VpoolClaimStepInput in{};
            in.dxgi_valid = true;
            in.dxgi_budget_bytes = eff_budget;
            in.dxgi_usage_bytes = effective_dxgi_usage_with_claimed(kBaseUsage + claimed, kBaseUsage, claimed);
            in.cuda_free_bytes = effective_cuda_free_with_claimed(kBaseFree, kBaseFree, claimed);
            in.margin_bytes = kMargin;
            in.page_bytes = kPage;
            in.step_bytes = kStep;
            in.current_pool_bytes = claimed;
            in.limit_bytes = 16384 * MiB;
            const uint64_t room = compute_vpool_claim_step(in);
            if (room < kPage) break;
            claimed += (room / kPage) * kPage;
        }
        return claimed;
    };

    // Unclamped raw budget (7131 MiB) claims 2410 MiB (usage 6362 MiB > 6256 MiB cliff!).
    CHECK(run_claim(7131 * MiB, 0) == 2410 * MiB);
    // Clamped by learned cliff cap (6256 MiB) stops at 1536 MiB (usage 5488 <= 6256 - 768).
    const uint64_t capped_claimed = run_claim(7131 * MiB, cliff_cap);
    CHECK(capped_claimed == 1536 * MiB);
    CHECK(3952 * MiB + capped_claimed <= 6256 * MiB - 768 * MiB);

    // Clears cleanly once raw DXGI budget rebounds to >= 7131 + 256 = 7387 MiB.
    CHECK(should_clear_wddm_cliff_cap(true, 7400 * MiB, cliff_cap, cliff_peak_b));

    // Snap predicate catches both usage > snapped_budget and usage <= snapped_budget < usage + margin.
    CHECK(should_record_vpool_wddm_cliff_cap(7131 * MiB, 6256 * MiB, 6362 * MiB, 768 * MiB));
    CHECK(should_record_vpool_wddm_cliff_cap(7131 * MiB, 6256 * MiB, 6100 * MiB, 768 * MiB));
    CHECK(!should_record_vpool_wddm_cliff_cap(7131 * MiB, 6256 * MiB, 5400 * MiB, 768 * MiB));
    CHECK(!should_record_vpool_wddm_cliff_cap(7131 * MiB, 7000 * MiB, 6362 * MiB, 768 * MiB));
    CHECK(!should_record_vpool_wddm_cliff_cap(0, 6256 * MiB, 6362 * MiB, 768 * MiB));
    CHECK(!should_record_vpool_wddm_cliff_cap(7131 * MiB, 0, 6362 * MiB, 768 * MiB));
    CHECK(should_record_vpool_wddm_cliff_cap(std::numeric_limits<uint64_t>::max(),
                                             std::numeric_limits<uint64_t>::max() - (300 * MiB),
                                             std::numeric_limits<uint64_t>::max() - 10, 768 * MiB));

    // Anti-clobber: a second claim call observing already-snapped 6256 MiB preserves pre-snap peak 7131 MiB.
    uint64_t claim_budget_b = 0;
    claim_budget_b = std::max<uint64_t>(claim_budget_b, 7131 * MiB);
    claim_budget_b = std::max<uint64_t>(claim_budget_b, 6256 * MiB);
    CHECK(claim_budget_b == 7131 * MiB);

    // Settle window: early non-shrink polls (< 2000 ms) preserve wddm_claim_budget_b_ for delayed WDDM snaps;
    // once elapsed >= settle_ms (or unarmed), healthy polls clear it.
    CHECK(!should_clear_wddm_claim_budget(1000, 1000));
    CHECK(!should_clear_wddm_claim_budget(2999, 1000));
    CHECK(should_clear_wddm_claim_budget(3000, 1000));
    CHECK(should_clear_wddm_claim_budget(5000, 1000));
    CHECK(!should_clear_wddm_claim_budget(900, 1000));
    CHECK(should_clear_wddm_claim_budget(1000, 0));
    CHECK(should_clear_wddm_claim_budget(1000, -1));
    CHECK(should_clear_wddm_claim_budget(1000, 1000, 0));
}

void test_midgen_vram_poll_skip_policy() {
    auto make_eligible = []() {
        MidGenVramPollInput in{};
        in.mid_gen = true;
        in.allow_grow = false;
        in.is_windows = false;
        in.is_wddm = false;
        in.is_uma = false;
        in.all_cached = true;
        in.has_prior_snapshot = true;
        in.last_cuda_free_bytes = 8 * GiB;
        in.reserve_bytes = 512 * MiB;
        in.max_vram_bytes = 0;
        in.cur_kv_mapped_bytes = 2 * GiB;
        in.last_poll_kv_mapped_bytes = 2 * GiB;
        in.cur_kv_step_bytes = 32 * MiB;
        in.last_poll_kv_step_bytes = 32 * MiB;
        in.cur_ledger_bytes = 32 * GiB;
        in.last_poll_ledger_bytes = 32 * GiB;
        in.now_ms = 1500;
        in.last_poll_ms = 1000;
        return in;
    };

    // 1. All conditions satisfied -> skips redundant mid-gen cudaMemGetInfo().
    CHECK(should_skip_midgen_vram_poll(make_eligible()));

    // 2. Refresh cap (5,000 ms) & clock safety.
    {
        auto in = make_eligible();
        in.now_ms = 1000;   // dt == 0
        CHECK(should_skip_midgen_vram_poll(in));
        in.now_ms = 5999;   // dt == 4999 < 5000
        CHECK(should_skip_midgen_vram_poll(in));
        in.now_ms = 6000;   // dt == 5000 >= 5000 -> polls
        CHECK(!should_skip_midgen_vram_poll(in));
        in.now_ms = 9000;   // dt == 8000 -> polls
        CHECK(!should_skip_midgen_vram_poll(in));
        in.now_ms = 999;    // clock rollback -> fail-closed poll
        CHECK(!should_skip_midgen_vram_poll(in));
        in.now_ms = 1500;
        in.last_poll_ms = -1;
        CHECK(!should_skip_midgen_vram_poll(in));
    }

    // 3. KV mapped growth guard (< 64 MiB skips; >= 64 MiB polls immediately; shrink skips).
    {
        auto in = make_eligible();
        in.cur_kv_mapped_bytes = in.last_poll_kv_mapped_bytes + (64 * MiB - 1);
        CHECK(should_skip_midgen_vram_poll(in));
        in.cur_kv_mapped_bytes = in.last_poll_kv_mapped_bytes + 64 * MiB;
        CHECK(!should_skip_midgen_vram_poll(in));
        in.cur_kv_mapped_bytes = in.last_poll_kv_mapped_bytes + 128 * MiB;
        CHECK(!should_skip_midgen_vram_poll(in));
        in.cur_kv_mapped_bytes = in.last_poll_kv_mapped_bytes - 128 * MiB;   // freed KV
        CHECK(should_skip_midgen_vram_poll(in));
    }

    // 4. KV step growth guard (< 64 MiB skips; >= 64 MiB polls immediately; shrink skips).
    {
        auto in = make_eligible();
        in.cur_kv_step_bytes = in.last_poll_kv_step_bytes + (64 * MiB - 1);
        CHECK(should_skip_midgen_vram_poll(in));
        in.cur_kv_step_bytes = in.last_poll_kv_step_bytes + 64 * MiB;
        CHECK(!should_skip_midgen_vram_poll(in));
        in.cur_kv_step_bytes = in.last_poll_kv_step_bytes - 16 * MiB;
        CHECK(should_skip_midgen_vram_poll(in));
    }

    // 5. Free VRAM floor: reserve_bytes + 4 GiB excess safety cushion, overflow-safe.
    {
        auto in = make_eligible();
        in.reserve_bytes = 0;   // floor == 4 GiB
        in.last_cuda_free_bytes = 4 * GiB;
        CHECK(should_skip_midgen_vram_poll(in));
        in.last_cuda_free_bytes = 4 * GiB - 1;
        CHECK(!should_skip_midgen_vram_poll(in));

        in.reserve_bytes = 512 * MiB;   // floor == 4.5 GiB (4608 MiB)
        in.last_cuda_free_bytes = 4 * GiB + 512 * MiB;
        CHECK(should_skip_midgen_vram_poll(in));
        in.last_cuda_free_bytes = 4 * GiB + 512 * MiB - 1;
        CHECK(!should_skip_midgen_vram_poll(in));

        // Large shared-GPU bystander reserve (14 GiB): requires 18 GiB free (>= 4 GiB above reserve),
        // not 28 GiB (2 * reserve).
        in.reserve_bytes = 14 * GiB;
        in.last_cuda_free_bytes = 20 * GiB;   // +6 GiB above reserve -> skips
        CHECK(should_skip_midgen_vram_poll(in));
        in.last_cuda_free_bytes = 18 * GiB;   // exact reserve + 4 GiB -> skips
        CHECK(should_skip_midgen_vram_poll(in));
        in.last_cuda_free_bytes = 18 * GiB - 1;
        CHECK(!should_skip_midgen_vram_poll(in));
        in.last_cuda_free_bytes = 17 * GiB;   // +3 GiB above reserve -> polls
        CHECK(!should_skip_midgen_vram_poll(in));

        // Overflow safety on saturating add.
        in.reserve_bytes = std::numeric_limits<uint64_t>::max();
        in.last_cuda_free_bytes = 96 * GiB;
        CHECK(!should_skip_midgen_vram_poll(in));
        in.reserve_bytes = std::numeric_limits<uint64_t>::max() - (1 * GiB);
        in.last_cuda_free_bytes = 96 * GiB;
        CHECK(!should_skip_midgen_vram_poll(in));
    }

    // 6. Never skips on Windows, WDDM, or Linux AMD HIP UMA integrated GPU.
    {
        auto in = make_eligible();
        in.is_windows = true;
        CHECK(!should_skip_midgen_vram_poll(in));
        in = make_eligible();
        in.is_wddm = true;
        CHECK(!should_skip_midgen_vram_poll(in));
        in.is_windows = true;
        CHECK(!should_skip_midgen_vram_poll(in));
        in = make_eligible();
        in.is_uma = true;
        CHECK(!should_skip_midgen_vram_poll(in));
    }

    // 7. Engine ledger growth guard (< 64 MiB skips; >= 64 MiB polls immediately; shrink skips).
    {
        auto in = make_eligible();
        in.cur_ledger_bytes = in.last_poll_ledger_bytes + (64 * MiB - 1);
        CHECK(should_skip_midgen_vram_poll(in));
        in.cur_ledger_bytes = in.last_poll_ledger_bytes + 64 * MiB;
        CHECK(!should_skip_midgen_vram_poll(in));
        in.cur_ledger_bytes = in.last_poll_ledger_bytes + 128 * MiB;
        CHECK(!should_skip_midgen_vram_poll(in));
        in.cur_ledger_bytes = in.last_poll_ledger_bytes - 256 * MiB;   // freed VRAM
        CHECK(should_skip_midgen_vram_poll(in));
    }

    // 8. --max-vram-mib ceiling guard (0 disables; > 0 requires >= 4 GiB headroom below cap).
    {
        auto in = make_eligible();
        in.cur_ledger_bytes = 32 * GiB;
        in.last_poll_ledger_bytes = 32 * GiB;
        in.max_vram_bytes = 36 * GiB;       // exact 4 GiB headroom below cap -> skips
        CHECK(should_skip_midgen_vram_poll(in));
        in.max_vram_bytes = 40 * GiB;       // 8 GiB headroom below cap -> skips
        CHECK(should_skip_midgen_vram_poll(in));
        in.max_vram_bytes = 36 * GiB - 1;   // 1 byte short of 4 GiB headroom -> polls
        CHECK(!should_skip_midgen_vram_poll(in));
        in.max_vram_bytes = 32 * GiB;       // at cap -> polls
        CHECK(!should_skip_midgen_vram_poll(in));
        in.max_vram_bytes = 30 * GiB;       // over cap -> polls
        CHECK(!should_skip_midgen_vram_poll(in));
    }

    // 9. Never skips when !all_cached (partial-cache streaming / elastic eviction).
    {
        auto in = make_eligible();
        in.all_cached = false;
        CHECK(!should_skip_midgen_vram_poll(in));
    }

    // 10. Never skips when allow_grow == true or mid_gen == false.
    {
        auto in = make_eligible();
        in.allow_grow = true;
        CHECK(!should_skip_midgen_vram_poll(in));
        in = make_eligible();
        in.mid_gen = false;
        CHECK(!should_skip_midgen_vram_poll(in));
        in.allow_grow = true;
        CHECK(!should_skip_midgen_vram_poll(in));
    }

    // 11. Never skips without a prior real snapshot.
    {
        auto in = make_eligible();
        in.has_prior_snapshot = false;
        CHECK(!should_skip_midgen_vram_poll(in));
    }

    // 12. Timeline check: skipped 500 ms checks do not advance last_poll_ms, so t = 5,000 ms refreshes.
    {
        int64_t last_actual_poll_ms = 0;
        int polls = 0;
        int skips = 0;
        for (int64_t t = 500; t <= 10000; t += 500) {
            auto in = make_eligible();
            in.now_ms = t;
            in.last_poll_ms = last_actual_poll_ms;
            if (should_skip_midgen_vram_poll(in)) {
                ++skips;
            } else {
                ++polls;
                last_actual_poll_ms = t;
            }
        }
        CHECK(polls == 2);   // refreshed at t = 5,000 ms and t = 10,000 ms
        CHECK(skips == 18);  // skipped all 9 intermediate 500 ms ticks in each 5 s window
    }
}

void test_wddm_vpool_stepwise_shrink_and_cliff_recovery() {
    constexpr size_t kStep = 128 * static_cast<size_t>(MiB);  // 2 * kArenaPiece (2 * 64 MiB)
    const uint64_t umax = std::numeric_limits<uint64_t>::max();

    // 1. evaluate_wddm_stepwise_recovery(): RTX 4060 Ti 16G snap-back 7,506 -> 15,339 MiB at raw_u = 11,200 MiB.
    {
        const WddmStepwiseRecoveryDecision r = evaluate_wddm_stepwise_recovery(
            /*raw_ok0=*/true, 7506 * MiB, /*raw_ok_now=*/true, 15339 * MiB, 11200 * MiB, 15339 * MiB);
        CHECK(r.recovered);
        CHECK(r.next_raw_b0 == 15339 * MiB);
        CHECK(r.cliff_cap_candidate == 11200 * MiB);
        CHECK(r.cliff_peak_budget == 15339 * MiB);

        // Higher pre-claim peak budget (claim_budget_b > raw_b) is preserved in cliff_peak_budget.
        const WddmStepwiseRecoveryDecision r_hi_claim = evaluate_wddm_stepwise_recovery(
            true, 7506 * MiB, true, 15000 * MiB, 11200 * MiB, 15339 * MiB);
        CHECK(r_hi_claim.recovered);
        CHECK(r_hi_claim.next_raw_b0 == 15000 * MiB);
        CHECK(r_hi_claim.cliff_cap_candidate == 11200 * MiB);
        CHECK(r_hi_claim.cliff_peak_budget == 15339 * MiB);

        // Exact 256 MiB jump triggers; 256 MiB - 1 byte does not trigger.
        const WddmStepwiseRecoveryDecision r_exact = evaluate_wddm_stepwise_recovery(
            true, 7506 * MiB, true, (7506 + 256) * MiB, 11000 * MiB, 0);
        CHECK(r_exact.recovered);
        CHECK(r_exact.next_raw_b0 == (7506 + 256) * MiB);
        CHECK(r_exact.cliff_peak_budget == (7506 + 256) * MiB);

        const WddmStepwiseRecoveryDecision r_small = evaluate_wddm_stepwise_recovery(
            true, 7506 * MiB, true, (7506 + 256) * MiB - 1, 11000 * MiB, 15339 * MiB);
        CHECK(!r_small.recovered);
        CHECK(r_small.next_raw_b0 == 7506 * MiB);
        CHECK(r_small.cliff_cap_candidate == 0);
        CHECK(r_small.cliff_peak_budget == 0);

        // Invalid DXGI reads (raw_ok0 == false, raw_ok_now == false, raw_b == 0) never trigger.
        CHECK(!evaluate_wddm_stepwise_recovery(false, 7506 * MiB, true, 15339 * MiB, 11200 * MiB, 15339 * MiB)
                   .recovered);
        CHECK(!evaluate_wddm_stepwise_recovery(true, 7506 * MiB, false, 15339 * MiB, 11200 * MiB, 15339 * MiB)
                   .recovered);
        CHECK(!evaluate_wddm_stepwise_recovery(true, 7506 * MiB, true, 0, 11200 * MiB, 15339 * MiB).recovered);

        // Unsigned underflow safety when raw_b < raw_b0 (budget drops further during shrink).
        const WddmStepwiseRecoveryDecision r_drop = evaluate_wddm_stepwise_recovery(
            true, 7506 * MiB, true, 6200 * MiB, 11000 * MiB, 15339 * MiB);
        CHECK(!r_drop.recovered);
        CHECK(r_drop.next_raw_b0 == 7506 * MiB);

        // Near-UINT64_MAX safety.
        CHECK(!evaluate_wddm_stepwise_recovery(true, umax - 100 * MiB, true, umax, 11200 * MiB, 0).recovered);
        const WddmStepwiseRecoveryDecision r_umax =
            evaluate_wddm_stepwise_recovery(true, umax - 256 * MiB, true, umax, 11200 * MiB, 0);
        CHECK(r_umax.recovered);
        CHECK(r_umax.next_raw_b0 == umax);
        CHECK(r_umax.cliff_peak_budget == umax);
    }

    // 2. should_run_wddm_stepwise_shrink(): enabled on Win32 CUDA for both direct VMM and --vram-pool.
    {
        CHECK(should_run_wddm_stepwise_shrink(/*is_win32_cuda=*/true, /*slab_experts=*/false,
                                              /*vram_physical=*/false, /*luid_valid=*/true,
                                              /*need_bytes=*/kStep + 1, kStep));
        CHECK(should_run_wddm_stepwise_shrink(true, false, false, true, 8600 * static_cast<size_t>(MiB), kStep));

        // Disabled on non-Win32 / Metal / HIP / SYCL, slab experts, --vram-physical, invalid LUID, small need, 0 step.
        CHECK(!should_run_wddm_stepwise_shrink(false, false, false, true, 8600 * static_cast<size_t>(MiB), kStep));
        CHECK(!should_run_wddm_stepwise_shrink(true, true, false, true, 8600 * static_cast<size_t>(MiB), kStep));
        CHECK(!should_run_wddm_stepwise_shrink(true, false, true, true, 8600 * static_cast<size_t>(MiB), kStep));
        CHECK(!should_run_wddm_stepwise_shrink(true, false, false, false, 8600 * static_cast<size_t>(MiB), kStep));
        CHECK(!should_run_wddm_stepwise_shrink(true, false, false, true, kStep, kStep));
        CHECK(!should_run_wddm_stepwise_shrink(true, false, false, true, 64 * static_cast<size_t>(MiB), kStep));
        CHECK(!should_run_wddm_stepwise_shrink(true, false, false, true, 0, kStep));
        CHECK(!should_run_wddm_stepwise_shrink(true, false, false, true, 8600 * static_cast<size_t>(MiB), 0));
    }

    // 3. should_record_collapsed_vpool_cliff_cap(): suppresses 7,506 MiB clobber when stepwise recovered,
    //    preserves 8G RTX 5060 fallback when DXGI stayed collapsed.
    {
        const bool snap_16g = should_record_vpool_wddm_cliff_cap(15339 * MiB, 7506 * MiB, 11500 * MiB, 128 * MiB);
        CHECK(snap_16g);
        CHECK(!should_record_collapsed_vpool_cliff_cap(true, /*stepwise_recovered=*/true, 384 * static_cast<size_t>(MiB),
                                                       snap_16g));

        const bool snap_8g = should_record_vpool_wddm_cliff_cap(7131 * MiB, 6256 * MiB, 6362 * MiB, 768 * MiB);
        CHECK(snap_8g);
        CHECK(should_record_collapsed_vpool_cliff_cap(true, /*stepwise_recovered=*/false, 896 * static_cast<size_t>(MiB),
                                                      snap_8g));

        // Guard conditions: disabled check, zero released, or false snap predicate all suppress recording.
        CHECK(!should_record_collapsed_vpool_cliff_cap(false, false, 896 * static_cast<size_t>(MiB), snap_8g));
        CHECK(!should_record_collapsed_vpool_cliff_cap(true, false, 0, snap_8g));
        CHECK(!should_record_collapsed_vpool_cliff_cap(true, false, 896 * static_cast<size_t>(MiB), false));
    }

    // 4. End-to-end 16G RTX 4060 Ti --vram-pool WDDM cliff sequence simulation:
    //    DXGI snaps 15,339 -> 7,506 MiB at usage = 11,500 MiB (deficit = 4,122 MiB with 128 MiB reserve).
    //    Stepwise shrink frees 128 MiB per step: after 3 steps (384 MiB, usage 11,116 <= 11,200 MiB cliff),
    //    DXGI snaps back to 15,339 MiB, records true cliff_cap = 11,200 MiB (peak 15,339 MiB), backs off one
    //    more 128 MiB step below the cliff to settle at Hold, and suppresses the 7,506 MiB collapsed fallback.
    {
        VramBudgetConfig cfg{};
        cfg.wddm_active = true;
        cfg.reserve_bytes = 128 * MiB;
        cfg.grow_reserve_bytes = 256 * MiB;
        cfg.wddm_floor_bytes = 128 * MiB;
        cfg.arena_hysteresis_bytes = 64 * MiB;

        const uint64_t claim_budget_b = 15339 * MiB;
        const uint64_t pre_guard_raw_b = 7506 * MiB;
        const uint64_t pre_guard_usage = 11584 * MiB;
        const uint64_t cliff_threshold = 11200 * MiB;
        uint64_t wddm_cliff_cap = 0;
        uint64_t wddm_cliff_peak_b = 0;
        uint64_t raw_b0 = pre_guard_raw_b;
        uint64_t usage = pre_guard_usage;
        uint64_t arena = 8600 * MiB;
        size_t released = 0;
        bool stepwise_recovered = false;

        auto raw_dxgi_budget = [&](uint64_t cur_usage) -> uint64_t {
            return cur_usage <= cliff_threshold ? claim_budget_b : pre_guard_raw_b;
        };
        auto eval_now = [&]() {
            VramBudgetSnapshot s{};
            s.dxgi_valid = true;
            const uint64_t rb = raw_dxgi_budget(usage);
            s.dxgi_budget_bytes = (wddm_cliff_cap > 0) ? std::min(rb, wddm_cliff_cap) : rb;
            s.dxgi_usage_bytes = usage;
            s.cuda_free_bytes = (16000 * MiB > usage) ? (16000 * MiB - usage) : 0;
            return evaluate_vram_budget(cfg, s);
        };

        VramPressureDecision dec = eval_now();
        CHECK(dec.action == VramPressureAction::ShrinkAndFree);
        size_t cur_need = static_cast<size_t>(dec.shrink_target_bytes);
        CHECK(should_run_wddm_stepwise_shrink(true, false, false, true, cur_need, kStep));

        int steps = 0;
        while (cur_need > 0 && arena > 0 && steps < 512) {
            const uint64_t step_b = std::min<uint64_t>(cur_need, kStep);
            arena -= step_b;
            usage -= step_b;
            released += static_cast<size_t>(step_b);
            ++steps;

            const uint64_t raw_b = raw_dxgi_budget(usage);
            const WddmStepwiseRecoveryDecision rec =
                evaluate_wddm_stepwise_recovery(true, raw_b0, true, raw_b, usage, claim_budget_b);
            if (rec.recovered) {
                record_wddm_cliff_cap(wddm_cliff_cap, wddm_cliff_peak_b, rec.cliff_cap_candidate,
                                      rec.cliff_peak_budget);
                stepwise_recovered = true;
                raw_b0 = rec.next_raw_b0;
            }
            dec = eval_now();
            if (dec.action != VramPressureAction::ShrinkAndFree) break;
            cur_need = static_cast<size_t>(dec.shrink_target_bytes);
        }

        // Stopped in 4 steps (512 MiB) instead of evicting 4,206 MiB / 8,600 MiB!
        CHECK(steps == 4);
        CHECK(released == 512 * static_cast<size_t>(MiB));
        CHECK(arena == 8088 * MiB);
        CHECK(stepwise_recovered);
        CHECK(wddm_cliff_cap == 11200 * MiB);
        CHECK(wddm_cliff_peak_b == 15339 * MiB);
        CHECK(dec.action == VramPressureAction::Hold);

        // Post-shrink collapsed fallback MUST NOT clobber 11,200 MiB down to 7,506 MiB.
        const bool snap_pred = should_record_vpool_wddm_cliff_cap(claim_budget_b, pre_guard_raw_b, pre_guard_usage,
                                                                  dec.effective_margin_bytes);
        CHECK(snap_pred);
        CHECK(!should_record_collapsed_vpool_cliff_cap(true, stepwise_recovered, released, snap_pred));
        CHECK(wddm_cliff_cap == 11200 * MiB);
    }

    // 5. Non-recovering 8G RTX 5060 WDDM budget drop (7,131 -> 6,256 MiB under a persistent 1 GiB hog):
    //    DXGI stays at 6,256 MiB throughout stepwise shrink -> stepwise_recovered stays false ->
    //    post-shrink collapsed fallback records 6,256 MiB (peak 7,131 MiB) identically to baseline.
    {
        const uint64_t claim_budget_b = 7131 * MiB;
        const uint64_t pre_guard_raw_b = 6256 * MiB;
        uint64_t wddm_cliff_cap = 0;
        uint64_t wddm_cliff_peak_b = 0;
        uint64_t raw_b0 = pre_guard_raw_b;
        bool stepwise_recovered = false;

        for (int step = 0; step < 7; ++step) {
            const uint64_t usage = (6362 - static_cast<uint64_t>(step + 1) * 128) * MiB;
            const WddmStepwiseRecoveryDecision rec =
                evaluate_wddm_stepwise_recovery(true, raw_b0, true, pre_guard_raw_b, usage, claim_budget_b);
            CHECK(!rec.recovered);
            raw_b0 = rec.next_raw_b0;
        }
        CHECK(!stepwise_recovered);
        const bool snap_pred =
            should_record_vpool_wddm_cliff_cap(claim_budget_b, pre_guard_raw_b, 6362 * MiB, 768 * MiB);
        CHECK(should_record_collapsed_vpool_cliff_cap(true, stepwise_recovered, 896 * static_cast<size_t>(MiB),
                                                      snap_pred));
        record_wddm_cliff_cap(wddm_cliff_cap, wddm_cliff_peak_b, pre_guard_raw_b, claim_budget_b);
        CHECK(wddm_cliff_cap == 6256 * MiB);
        CHECK(wddm_cliff_peak_b == 7131 * MiB);
    }

    // 6. make_room_for_kv() / ensure_vram_for_kv() 64K KV-grow sequence on 16G RTX 4060 Ti --vram-pool:
    //    more = 532 MiB, DXGI snapped 15,339 -> 7,506 MiB, arena = 11.2 GiB (11,468 MiB).
    //    Step 1 moves only need_pool = 532 MiB (64 MiB piece-rounded -> 576 MiB) into vpool_ without releasing it;
    //    Step 2 shrinks arena_ in 128 MiB steps and releases only spare = vpool - more (never stealing `more`),
    //    recovering DXGI to 15,339 MiB after 384 MiB released, recording cliff_cap = 11,344 MiB, refreshing cfg,
    //    and leaving vpool >= more with >10 GiB of expert cache preserved.
    {
        const uint64_t more = 532 * MiB;
        const uint64_t kPiece = 64 * MiB;
        const uint64_t claim_budget_b = 15339 * MiB;
        const uint64_t pre_guard_raw_b = 7506 * MiB;
        const uint64_t cliff_threshold = 11344 * MiB;
        uint64_t arena = 11468 * MiB;  // ~11.2 GiB
        uint64_t vpool = 0;
        uint64_t usage = 11600 * MiB;
        uint64_t wddm_cliff_cap = 0;
        uint64_t wddm_cliff_peak_b = 0;

        auto make_cfg = [&]() {
            VramBudgetConfig c{};
            c.wddm_active = true;
            c.reserve_bytes = (wddm_cliff_cap > 0) ? (96 * MiB) : (256 * MiB);
            c.grow_reserve_bytes = (wddm_cliff_cap > 0) ? (128 * MiB) : (512 * MiB);
            c.wddm_floor_bytes = c.reserve_bytes;
            c.arena_hysteresis_bytes = 64 * MiB;
            return c;
        };
        auto raw_dxgi_budget = [&](uint64_t cur_usage) -> uint64_t {
            return cur_usage <= cliff_threshold ? claim_budget_b : pre_guard_raw_b;
        };

        VramBudgetConfig cfg = make_cfg();
        VramBudgetSnapshot snap{};
        VramPressureDecision dec{};
        auto refresh_pool_budget = [&]() {
            const uint64_t from_pool = std::min(vpool, more);
            const uint64_t rb = raw_dxgi_budget(usage);
            snap = VramBudgetSnapshot{};
            snap.dxgi_valid = true;
            snap.dxgi_budget_bytes = (wddm_cliff_cap > 0) ? std::min(rb, wddm_cliff_cap) : rb;
            snap.dxgi_usage_bytes = usage;
            snap.cuda_free_bytes = (16000 * MiB > usage) ? (16000 * MiB - usage) : 0;
            snap.vpool_bytes = vpool - from_pool;
            snap.extra_need_bytes = more - from_pool;
            dec = evaluate_vram_budget(cfg, snap);
        };
        auto shrink_arena_to_vpool = [&](uint64_t want) -> uint64_t {
            const uint64_t rounded = ((want + kPiece - 1) / kPiece) * kPiece;
            const uint64_t shrunk = std::min(arena, rounded);
            arena -= shrunk;
            vpool += shrunk;
            return shrunk;
        };

        refresh_pool_budget();
        CHECK(dec.action == VramPressureAction::ShrinkAndFree);

        // Step 1: take ONLY need_pool = 532 MiB into vpool_ (never released to OS).
        const uint64_t need_pool = more > vpool ? (more - vpool) : 0;
        CHECK(need_pool == 532 * MiB);
        const uint64_t step1_shrunk = shrink_arena_to_vpool(need_pool);
        CHECK(step1_shrunk == 576 * MiB);
        CHECK(vpool == 576 * MiB && vpool >= more);
        refresh_pool_budget();
        CHECK(snap.extra_need_bytes == 0);
        CHECK(dec.action == VramPressureAction::ShrinkAndFree);

        // Step 1.5: release piece-rounded spare (576 - 532 = 44 MiB) BEFORE shrinking arena_ a second time,
        // with per-step DxgiReclaimTracker credit retired cleanly on zero-lag DXGI.
        DxgiReclaimTracker tracker;
        uint64_t raw_b0 = raw_dxgi_budget(usage);
        size_t kv_step_released = 0;
        bool kv_cliff_recovered = false;
        if (vpool > more) {
            const uint64_t spare_rounded = vpool - more;
            CHECK(spare_rounded == 44 * MiB);
            const bool pre_valid = snap.dxgi_valid;
            const uint64_t pre_usage = snap.dxgi_usage_bytes;
            vpool -= spare_rounded;
            usage -= spare_rounded;
            kv_step_released += static_cast<size_t>(spare_rounded);
            tracker.note_reclaim(pre_valid, pre_usage, spare_rounded);
            CHECK(vpool == more);
            const WddmStepwiseRecoveryDecision rec =
                evaluate_wddm_stepwise_recovery(true, raw_b0, true, raw_dxgi_budget(usage), usage, claim_budget_b);
            CHECK(!rec.recovered);
            refresh_pool_budget();
            CHECK(tracker.observe(snap.dxgi_valid, snap.dxgi_usage_bytes) == 0);
        }

        // Step 2: stepwise pressure relief on arena_, strictly releasing only spare = vpool - more.
        size_t cur_need = static_cast<size_t>(dec.shrink_target_bytes);
        CHECK(should_run_wddm_stepwise_shrink(true, false, false, true, cur_need, kStep));
        int steps = 0;
        while (cur_need > 0 && arena > 0 && steps < 512) {
            const bool pre_valid = snap.dxgi_valid;
            const uint64_t pre_usage = snap.dxgi_usage_bytes;
            const uint64_t shrunk_step = shrink_arena_to_vpool(std::min<uint64_t>(cur_need, kStep));
            if (shrunk_step == 0) break;
            const uint64_t spare_now = vpool > more ? (vpool - more) : 0;
            const uint64_t rel = std::min(shrunk_step, spare_now);
            vpool -= rel;
            usage -= rel;
            kv_step_released += static_cast<size_t>(rel);
            tracker.note_reclaim(pre_valid, pre_usage, rel);
            CHECK(vpool >= more);
            ++steps;

            const uint64_t raw_b = raw_dxgi_budget(usage);
            const WddmStepwiseRecoveryDecision rec =
                evaluate_wddm_stepwise_recovery(true, raw_b0, true, raw_b, usage, claim_budget_b);
            if (rec.recovered) {
                record_wddm_cliff_cap(wddm_cliff_cap, wddm_cliff_peak_b, rec.cliff_cap_candidate,
                                      rec.cliff_peak_budget);
                kv_cliff_recovered = true;
                raw_b0 = rec.next_raw_b0;
                cfg = make_cfg();
            }
            refresh_pool_budget();
            snap.pending_dxgi_reclaim_bytes = tracker.observe(snap.dxgi_valid, snap.dxgi_usage_bytes);
            CHECK(snap.pending_dxgi_reclaim_bytes == 0);  // zero-lag DXGI leaves zero phantom credit
            dec = evaluate_vram_budget(cfg, snap);
            if (dec.action != VramPressureAction::ShrinkAndFree) break;
            cur_need = static_cast<size_t>(dec.shrink_target_bytes);
        }

        CHECK(steps == 3);
        CHECK(kv_step_released == (44 + 384) * static_cast<size_t>(MiB));
        CHECK(kv_cliff_recovered);
        CHECK(wddm_cliff_cap == 11300 * MiB);  // 11600 - 44 - 128 - 128 = 11300 <= 11344
        CHECK(wddm_cliff_peak_b == 15339 * MiB);
        CHECK(vpool == more);
        CHECK(arena == 10508 * MiB);
        CHECK(tracker.pending_bytes() == 0);
        CHECK(dec.action == VramPressureAction::Hold);
        CHECK(kv_growth_fallback_fits(cfg, snap, dec, more, vpool, /*pool_on=*/true));
    }

    // 7. Lagging DXGI DxgiReclaimTracker test (8 GiB RTX 5060 non-recovering 7,131 -> 6,256 MiB):
    //    dxgi_usage stays frozen at 6,362 MiB across all steps while arena starts at 4,096 MiB.
    //    Per-step note_reclaim() + observe() stops at 7 steps (896 MiB, preserving 3,200 MiB of arena)
    //    instead of draining the entire 4,096 MiB cache to 0.
    {
        VramBudgetConfig cfg{};
        cfg.wddm_active = true;
        cfg.reserve_bytes = 768 * MiB;
        cfg.grow_reserve_bytes = 768 * MiB;
        cfg.wddm_floor_bytes = 768 * MiB;
        cfg.arena_hysteresis_bytes = 64 * MiB;

        const uint64_t claim_budget_b = 7131 * MiB;
        const uint64_t frozen_budget = 6256 * MiB;
        const uint64_t frozen_usage = 6362 * MiB;  // deficit = 6362 + 768 - 6256 = 874 MiB
        uint64_t arena = 4096 * MiB;
        uint64_t cuda_free = 1000 * MiB;
        uint64_t raw_b0 = frozen_budget;
        DxgiReclaimTracker tracker;

        auto poll_frozen = [&]() {
            VramBudgetSnapshot s{};
            s.dxgi_valid = true;
            s.dxgi_budget_bytes = frozen_budget;
            s.dxgi_usage_bytes = frozen_usage;  // lags across every step!
            s.cuda_free_bytes = cuda_free;
            s.pending_dxgi_reclaim_bytes = tracker.observe(s.dxgi_valid, s.dxgi_usage_bytes);
            return s;
        };

        VramBudgetSnapshot snap = poll_frozen();
        VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
        CHECK(dec.action == VramPressureAction::ShrinkAndFree);
        CHECK(dec.shrink_target_bytes == 874 * MiB);

        size_t cur_need = static_cast<size_t>(dec.shrink_target_bytes);
        size_t released = 0;
        bool stepwise_recovered = false;
        int steps = 0;
        while (cur_need > 0 && arena > 0 && steps < 512) {
            const bool pre_valid = snap.dxgi_valid;
            const uint64_t pre_usage = snap.dxgi_usage_bytes;
            const uint64_t step_b = std::min<uint64_t>(cur_need, kStep);
            const uint64_t piece_rounded = ((step_b + 64 * MiB - 1) / (64 * MiB)) * (64 * MiB);
            const uint64_t shrunk = std::min(arena, piece_rounded);
            arena -= shrunk;
            cuda_free += shrunk;
            released += static_cast<size_t>(shrunk);
            tracker.note_reclaim(pre_valid, pre_usage, shrunk);
            ++steps;

            const WddmStepwiseRecoveryDecision rec =
                evaluate_wddm_stepwise_recovery(true, raw_b0, true, frozen_budget, frozen_usage, claim_budget_b);
            if (rec.recovered) {
                stepwise_recovered = true;
                raw_b0 = rec.next_raw_b0;
            }
            snap = poll_frozen();
            dec = evaluate_vram_budget(cfg, snap);
            if (dec.action != VramPressureAction::ShrinkAndFree) break;
            cur_need = static_cast<size_t>(dec.shrink_target_bytes);
        }

        CHECK(steps == 7);
        CHECK(released == 896 * static_cast<size_t>(MiB));
        CHECK(arena == 3200 * MiB);  // 4096 - 896 preserved, NOT drained to 0!
        CHECK(tracker.pending_bytes() == 896 * MiB);
        CHECK(!stepwise_recovered);
        CHECK(dec.action == VramPressureAction::Hold);

        // Once DXGI catches up and drops by 896 MiB, pending_reclaim retires cleanly to 0.
        CHECK(tracker.observe(true, frozen_usage - 896 * MiB) == 0);

        // Non-recovering fallback still records collapsed 6,256 MiB cliff cap.
        const bool snap_pred = should_record_vpool_wddm_cliff_cap(claim_budget_b, frozen_budget, frozen_usage,
                                                                  dec.effective_margin_bytes);
        CHECK(should_record_collapsed_vpool_cliff_cap(true, stepwise_recovered, released, snap_pred));
    }

    // 8. Multi-seq kv_reclaim_hook recovery test in mind_card_vram():
    //    Evicting a parked sequence's KV (1 GiB) recovers DXGI 7,506 -> 15,339 MiB at raw_u = 11,100 MiB.
    //    Records true cliff cap 11,100 MiB (peak 15,339 MiB) and suppresses 7,506 MiB collapsed fallback.
    {
        const uint64_t claim_budget_b = 15339 * MiB;
        const uint64_t pre_guard_raw_b = 7506 * MiB;
        const uint64_t pre_guard_usage = 12124 * MiB;
        uint64_t wddm_cliff_cap = 0;
        uint64_t wddm_cliff_peak_b = 0;
        uint64_t kv_raw_b0 = pre_guard_raw_b;
        bool stepwise_recovered = false;

        // Parked sequence evicted 1,024 MiB -> usage drops 12,124 -> 11,100 MiB, DXGI snaps back to 15,339 MiB.
        const WddmStepwiseRecoveryDecision rec = evaluate_wddm_stepwise_recovery(
            /*raw_ok0=*/true, kv_raw_b0, /*raw_ok_now=*/true, 15339 * MiB, 11100 * MiB, claim_budget_b);
        CHECK(rec.recovered);
        record_wddm_cliff_cap(wddm_cliff_cap, wddm_cliff_peak_b, rec.cliff_cap_candidate, rec.cliff_peak_budget);
        stepwise_recovered = true;
        kv_raw_b0 = rec.next_raw_b0;

        CHECK(wddm_cliff_cap == 11100 * MiB);
        CHECK(wddm_cliff_peak_b == 15339 * MiB);
        CHECK(kv_raw_b0 == 15339 * MiB);
        // Post-shrink collapsed fallback MUST NOT overwrite 11,100 MiB down to 7,506 MiB.
        const bool snap_pred = should_record_vpool_wddm_cliff_cap(claim_budget_b, pre_guard_raw_b, pre_guard_usage,
                                                                  128 * MiB);
        CHECK(snap_pred);
        CHECK(!should_record_collapsed_vpool_cliff_cap(true, stepwise_recovered, 1024 * static_cast<size_t>(MiB),
                                                       snap_pred));
        CHECK(wddm_cliff_cap == 11100 * MiB);
    }

    // 9. --vram-physical invariance: ensure_vram_for_kv() and mind_card_vram() never enter WDDM stepwise split.
    {
        CHECK(!should_run_wddm_stepwise_shrink(/*is_win32_cuda=*/true, /*slab_experts=*/false,
                                               /*vram_physical=*/true, /*luid_valid=*/true,
                                               532 * static_cast<size_t>(MiB), kStep));
        CHECK(!should_run_wddm_stepwise_shrink(true, false, true, true, 8600 * static_cast<size_t>(MiB), kStep));
        CHECK(!should_run_wddm_stepwise_shrink(true, false, true, true, kStep + 1, kStep));
    }
}

void test_cap_explicit_reserve_runtime_shrink_mib() {
    // 1. Non-explicit reserve: unchanged regardless of reserve_mib, pool_claimed, or OS.
    CHECK(cap_explicit_reserve_runtime_shrink_mib(1600, 3200, /*explicit_reserve=*/false, false, true) == 1600);
    CHECK(cap_explicit_reserve_runtime_shrink_mib(1600, 3200, /*explicit_reserve=*/false, true, true) == 1600);
    CHECK(cap_explicit_reserve_runtime_shrink_mib(900, 1800, /*explicit_reserve=*/false, true, false) == 900);

    // 2. Explicit < 2048 MiB without pool: unchanged.
    CHECK(cap_explicit_reserve_runtime_shrink_mib(768, 1536, /*explicit_reserve=*/true, /*pool_claimed=*/false, true) ==
          768);
    CHECK(cap_explicit_reserve_runtime_shrink_mib(1020, 2040, /*explicit_reserve=*/true, /*pool_claimed=*/false,
                                                  false) == 1020);

    // 3. Explicit < 2048 MiB with pool: preserves legacy cap (1024 Win32 / 512 non-Win32).
    CHECK(cap_explicit_reserve_runtime_shrink_mib(1200, 2047, /*explicit_reserve=*/true, /*pool_claimed=*/true,
                                                  /*is_win32=*/true) == 1024);
    CHECK(cap_explicit_reserve_runtime_shrink_mib(768, 1536, /*explicit_reserve=*/true, /*pool_claimed=*/true,
                                                  /*is_win32=*/true) == 768);
    CHECK(cap_explicit_reserve_runtime_shrink_mib(1200, 2047, /*explicit_reserve=*/true, /*pool_claimed=*/true,
                                                  /*is_win32=*/false) == 512);
    CHECK(cap_explicit_reserve_runtime_shrink_mib(384, 768, /*explicit_reserve=*/true, /*pool_claimed=*/true,
                                                  /*is_win32=*/false) == 384);

    // 4. Explicit >= 2048 MiB (e.g. 2048, 3200, 3800 for Vision/Omni companion sidecars):
    //    caps runtime shrink_mib at 512 MiB both with and without --vram-pool while keep_mib stays full reserve.
    for (int res_mib : {2048, 3200, 3800}) {
        for (bool pool : {false, true}) {
            for (bool win32 : {false, true}) {
                WddmRuntimeMarginInput in{};
                in.wddm_small_gpu = win32;
                in.pool_claimed = pool;
                in.explicit_reserve = true;
                in.reserve_mib = res_mib;
                const WddmRuntimeMargins m = compute_wddm_runtime_margins(in);
                CHECK(m.keep_mib == res_mib);
                const int capped_shrink =
                    cap_explicit_reserve_runtime_shrink_mib(m.shrink_mib, res_mib, true, pool, win32);
                CHECK(capped_shrink == 512);
                // Verify WDDM default floor scales down cleanly to 512 MiB alongside shrink_mib.
                const uint64_t reserve_bytes = static_cast<uint64_t>(capped_shrink) << 20;
                const uint64_t wddm_floor = std::min<uint64_t>(reserve_bytes, kDefaultWddmVramFloorBytes);
                CHECK(wddm_floor == 512 * MiB);
            }
        }
    }
    // Lower shrink_mib (< 512) under explicit >= 2048 is never raised.
    CHECK(cap_explicit_reserve_runtime_shrink_mib(256, 3200, true, false, true) == 256);
}

void test_clamp_free_bytes_to_cap_p0a() {
    // cap == 0: passthrough untouched regardless of used_bytes.
    CHECK(clamp_free_bytes_to_cap(static_cast<size_t>(48 * GiB), 0, 30 * GiB) == static_cast<size_t>(48 * GiB));
    // active_used > cap -> 0.
    CHECK(clamp_free_bytes_to_cap(static_cast<size_t>(48 * GiB), 31000 * MiB, 31500 * MiB) == 0);
    // vpool subtraction reduces active_used.
    CHECK(clamp_free_bytes_to_cap(static_cast<size_t>(48 * GiB), 24 * GiB, 20 * GiB, 4 * GiB) ==
          static_cast<size_t>(8 * GiB));
    // vpool > used saturates active_used to 0.
    CHECK(clamp_free_bytes_to_cap(static_cast<size_t>(48 * GiB), 24 * GiB, 2 * GiB, 4 * GiB) ==
          static_cast<size_t>(24 * GiB));
    // free_b tighter than cap_free keeps free_b.
    CHECK(clamp_free_bytes_to_cap(static_cast<size_t>(512 * MiB), 24 * GiB, 2 * GiB) ==
          static_cast<size_t>(512 * MiB));
    // uint64_t saturation: max cap with zero usage never wraps.
    CHECK(clamp_free_bytes_to_cap(static_cast<size_t>(512 * MiB), std::numeric_limits<uint64_t>::max(), 0) ==
          static_cast<size_t>(512 * MiB));
}

void test_effective_max_vram_budget_bytes_p0a() {
    CHECK(max_vram_cuda_overhead_bytes(0, true) == 0);
    CHECK(max_vram_cuda_overhead_bytes(31000 * MiB, false) == 0);
    CHECK(max_vram_cuda_overhead_bytes(8 * GiB, true) == 0);
    CHECK(max_vram_cuda_overhead_bytes(12 * GiB, true) == 512 * MiB);
    CHECK(max_vram_cuda_overhead_bytes(23 * GiB, true) == 512 * MiB);
    CHECK(max_vram_cuda_overhead_bytes(24 * GiB, true) == 768 * MiB);
    CHECK(max_vram_cuda_overhead_bytes(31000 * MiB, true) == 768 * MiB);

    CHECK(effective_max_vram_budget_bytes(0, 768 * MiB, true) == 0);
    CHECK(effective_max_vram_budget_bytes(0, 768 * MiB, false) == 0);
    CHECK(effective_max_vram_budget_bytes(31000 * MiB, 768 * MiB, false) == 30232 * MiB);
    CHECK(effective_max_vram_budget_bytes(8 * GiB, 256 * MiB, true) == 7936 * MiB);
    CHECK(effective_max_vram_budget_bytes(16 * GiB, 512 * MiB, true) == 15360 * MiB);
    CHECK(effective_max_vram_budget_bytes(31000 * MiB, 768 * MiB, true) == 29464 * MiB);
    // Hostile tiny cap and overflowing reserve both saturate to 0 cleanly.
    CHECK(effective_max_vram_budget_bytes(100 * MiB, 256 * MiB, true) == 0);
    CHECK(effective_max_vram_budget_bytes(16 * GiB, std::numeric_limits<uint64_t>::max(), true) == 0);
}

void test_vram_cap_registry_p0a() {
    int owner_a = 0, owner_b = 0, owner_c = 0, owner_d = 0;

    CHECK(!vram_cap_active());
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 0) == static_cast<size_t>(50 * GiB));

    // Invalid update / absent unregister / zero delta are safe no-ops with zero mutex activation.
    update_vram_cap(nullptr, 0, 4 * GiB, 0);
    unregister_vram_cap(&owner_a);
    adjust_vram_cap_dev(2, static_cast<int64_t>(1 * GiB));
    CHECK(!vram_cap_active());

    // Single value snapshot on dev=2 isolates dev=0 bystander and clamps wildcard dev=-1.
    update_vram_cap(&owner_a, 2, 29464 * MiB, 25464 * MiB);  // 4000 MiB remaining
    CHECK(vram_cap_active());
    CHECK(vram_cap_count().load(std::memory_order_relaxed) == 1);
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == static_cast<size_t>(4000 * MiB));
    CHECK(vram_cap_free_bytes(static_cast<size_t>(2 * GiB), 2) == static_cast<size_t>(2 * GiB));
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 0) == static_cast<size_t>(50 * GiB));
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), -1) == static_cast<size_t>(4000 * MiB));

    // Idempotent upsert updates in place without count drift.
    update_vram_cap(&owner_a, 2, 29464 * MiB, 26464 * MiB);  // 3000 MiB remaining
    CHECK(vram_cap_count().load(std::memory_order_relaxed) == 1);
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == static_cast<size_t>(3000 * MiB));

    // adjust_vram_cap_dev applies positive/negative deltas only to matching dev, saturating at 0 and UINT64_MAX.
    adjust_vram_cap_dev(2, static_cast<int64_t>(500 * MiB));  // ledger = 26964 -> 2500 MiB free
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == static_cast<size_t>(2500 * MiB));
    adjust_vram_cap_dev(0, static_cast<int64_t>(10 * GiB));   // bystander dev=0 does not touch dev=2
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == static_cast<size_t>(2500 * MiB));
    adjust_vram_cap_dev(2, -static_cast<int64_t>(1000 * MiB));  // ledger = 25964 -> 3500 MiB free
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == static_cast<size_t>(3500 * MiB));
    adjust_vram_cap_dev(2, std::numeric_limits<int64_t>::min());  // saturates ledger to 0 -> full cap free
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == static_cast<size_t>(29464 * MiB));
    update_vram_cap(&owner_a, 2, 29464 * MiB, std::numeric_limits<uint64_t>::max() - 10);
    adjust_vram_cap_dev(2, 1000);  // saturates ledger to UINT64_MAX -> 0 free
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == 0);

    // Reset owner_a to 3 GiB free, add owner_b on dev=2 (2 GiB free) and owner_d on dev=0 (10 GiB free).
    update_vram_cap(&owner_a, 2, 10 * GiB, 7 * GiB);
    update_vram_cap(&owner_b, 2, 10 * GiB, 8 * GiB);
    update_vram_cap(&owner_d, 0, 20 * GiB, 10 * GiB);
    CHECK(vram_cap_count().load(std::memory_order_relaxed) == 3);
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == static_cast<size_t>(2 * GiB));
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 0) == static_cast<size_t>(10 * GiB));
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), -1) == static_cast<size_t>(2 * GiB));

    // Registered hostile tiny cap (eff_cap_bytes == 0) always clamps matching queries to 0 (never disabled).
    update_vram_cap(&owner_c, 2, 0, 0);
    CHECK(vram_cap_count().load(std::memory_order_relaxed) == 4);
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == 0);
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 0) == static_cast<size_t>(10 * GiB));
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), -1) == 0);

    // Cleanup and repeated unregister idempotency.
    unregister_vram_cap(&owner_a);
    unregister_vram_cap(&owner_a);
    unregister_vram_cap(&owner_b);
    unregister_vram_cap(&owner_c);
    unregister_vram_cap(&owner_d);
    CHECK(!vram_cap_active());
    CHECK(vram_cap_count().load(std::memory_order_relaxed) == 0);
    CHECK(vram_cap_free_bytes(static_cast<size_t>(50 * GiB), 2) == static_cast<size_t>(50 * GiB));
}

}  // namespace

int main() {
    test_wddm_floor_and_reserve();
    test_dual_dxgi_and_cuda_constraints_with_vpool();
    test_hysteresis_hold_and_grow();
    test_rate_limiter();
    test_kv_step_and_overflow_safety();
    test_separate_grow_reserve_honored_over_shrink_cap();
    test_small_card_deadband_avoids_false_panic_shrink();
    test_vpool_claim_step_dxgi_vs_physical();
    test_evaluate_vram_budget_ignore_dxgi_physical_mode();
    test_wddm_vpool_kv_growth_no_dxgi_double_count();
    test_vram_physical_sizing_free_579();
    test_wddm_margin_env_parsing();
    test_stale_dxgi_reclaim_stops_shrink_spiral();
    test_wddm_margin_override_changes_vmm_decisions();
    test_plan_vpool_resize_pre_unmap_and_bounded_reclaim();
    test_reclaimable_headroom_honors_grow_reserve_and_raw_dxgi();
    test_vpool_post_prompt_expert_cache_recovery_677();
    test_kv_growth_fallback_low_vram_742();
    test_max_vram_disabled_identical_758();
    test_max_vram_tighter_than_reserve_758();
    test_reserve_tighter_than_max_vram_758();
    test_mandatory_footprint_exceeds_max_vram_758();
    test_dynamic_kv_growth_and_vpool_max_vram_758();
    test_reclaimable_cache_headroom_max_vram_758();
    test_parse_max_vram_mib_strict_758();
    test_engine_ledger_includes_subsystem_vram_794();
    test_wddm_8gb_secondary_request_floor_guard();
    test_wait_with_periodic_kick();
    test_wddm_shared_guard_and_linux_uma_cap();
    test_wddm_cliff_step_and_recovery_818_849();
    test_wddm_prefill_kick_policy_904();
    test_stage_lend_decode_policy();
    test_effective_dxgi_usage_with_claimed();
    test_effective_cuda_free_with_claimed();
    test_vpool_wddm_cliff_cap_record_and_clear();
    test_midgen_vram_poll_skip_policy();
    test_wddm_vpool_stepwise_shrink_and_cliff_recovery();
    test_cap_explicit_reserve_runtime_shrink_mib();
    test_clamp_free_bytes_to_cap_p0a();
    test_effective_max_vram_budget_bytes_p0a();
    test_vram_cap_registry_p0a();
    if (failed) {
        std::fprintf(stderr, "poly_vram_budget_test: %d failed\n", failed);
        return 1;
    }
    std::printf("poly_vram_budget_test: ok\n");
    return 0;
}
