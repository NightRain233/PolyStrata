// metal/poly_tests/df2_head_slice_parity.cpp - Unit, GPU L1 parity, and optional cold-SLC
// microbenchmark (--bench / --bench-only) for the dynamic 2-segment contiguous-offset Qwen4
// DFlash2 LM head slice (0 B extra VRAM, +0 env switches).
#include "test_utils.hpp"
#include "dense_a10.hpp"
#include "df2_head_slice_policy.hpp"
#include "dflash2_a10_test.hpp"
#include "dflash2_poly.hpp"
#include "hw_topo.hpp"
#include "repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/fp16.hpp"

#include <algorithm>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr int kTopBlocks = 64;
constexpr int kTopK = 16;

int g_fail = 0;

void check_cond(bool cond, const char* expr, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL df2_head_slice_parity.cpp:%d: %s\n", line, expr);
        ++g_fail;
    }
}

#define CHECK(x) check_cond((x), #x, __LINE__)

inline uint64_t splitmix64(uint64_t& x) noexcept {
    uint64_t z = (x += 0x9e3779b97f4a7c15ULL);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

inline uint32_t f32_bits(float v) noexcept {
    uint32_t b = 0;
    std::memcpy(&b, &v, sizeof(b));
    return b;
}

// ============================================================================
// 1. CPU Policy & Monotonic Per-Session State Machine Tests (all Macs)
// ============================================================================

void test_policy_and_state_machine() {
    // Exact Qwen4 contiguous layout constants and specs
    {
        const auto s0 = md::df2_head_slice_spec(md::kTierEnCode);
        const auto s1 = md::df2_head_slice_spec(md::kTierEnZh);
        const auto s2 = md::df2_head_slice_spec(md::kTierFull);
        const auto s9 = md::df2_head_slice_spec(99);
        CHECK(s0.tier == 0 && s0.n0 == 95744 && s0.v_tail == 247776 && s0.n1 == 544);
        CHECK(s1.tier == 1 && s1.n0 == 148480 && s1.v_tail == 247776 && s1.n1 == 544);
        CHECK(s2.tier == 2 && s2.n0 == 248320 && s2.v_tail == 248320 && s2.n1 == 0);
        CHECK(s9.tier == 2 && s9.n0 == 248320 && s9.v_tail == 248320 && s9.n1 == 0);
        CHECK((s0.n0 % 32) == 0 && (s1.n0 % 32) == 0 && (s0.v_tail % 32) == 0 && (s0.n1 % 32) == 0);
        CHECK(s0.n1 > 512 && s0.n1 <= 4096);

        // 64-row TG-aligned screen slice specs (superset [247744, 248320) covering [247776, 248320))
        const auto sc0 = md::df2_screen_slice_spec(md::kTierEnCode);
        const auto sc1 = md::df2_screen_slice_spec(md::kTierEnZh);
        const auto sc2 = md::df2_screen_slice_spec(md::kTierFull);
        const auto sc9 = md::df2_screen_slice_spec(99);
        CHECK(sc0.tier == 0 && sc0.n0 == 95744 && sc0.v_tail == 247744 && sc0.n1 == 576);
        CHECK(sc1.tier == 1 && sc1.n0 == 148480 && sc1.v_tail == 247744 && sc1.n1 == 576);
        CHECK(sc2.tier == 2 && sc2.n0 == 248320 && sc2.v_tail == 248320 && sc2.n1 == 0);
        CHECK(sc9.tier == 2 && sc9.n0 == 248320 && sc9.v_tail == 248320 && sc9.n1 == 0);
        CHECK((sc0.n0 % 64) == 0 && (sc1.n0 % 64) == 0 && (sc0.v_tail % 64) == 0 && (sc0.n1 % 64) == 0);
        CHECK(sc0.v_tail <= s0.v_tail && sc0.v_tail + sc0.n1 == md::kDf2SliceQwen4Vocab);
    }

    // Exact band boundaries and sentinel rejection
    {
        CHECK(!md::df2_tok_in_han_band(-1));
        CHECK(!md::df2_tok_in_han_band(0));
        CHECK(!md::df2_tok_in_han_band(95743));
        CHECK(md::df2_tok_in_han_band(95744));
        CHECK(md::df2_tok_in_han_band(100000));
        CHECK(md::df2_tok_in_han_band(148479));
        CHECK(!md::df2_tok_in_han_band(148480));
        CHECK(!md::df2_tok_in_han_band(248320));

        CHECK(!md::df2_tok_in_multi_band(-1));
        CHECK(!md::df2_tok_in_multi_band(148479));
        CHECK(md::df2_tok_in_multi_band(148480));
        CHECK(md::df2_tok_in_multi_band(220497));
        CHECK(md::df2_tok_in_multi_band(247775));
        CHECK(!md::df2_tok_in_multi_band(247776));
        CHECK(!md::df2_tok_in_multi_band(248077));
        CHECK(!md::df2_tok_in_multi_band(248319));
        CHECK(!md::df2_tok_in_multi_band(248320));
        CHECK(!md::df2_tok_in_multi_band(INT32_MAX));
    }

    // EN/Code + control/tail tokens stay Tier 0
    {
        md::Df2SlotSliceState st;
        CHECK(st.tier == 0);
        for (int i = 0; i < 100; ++i) {
            st.observe_anchor((i * 997) % 95744);
            CHECK(st.tier == 0);
        }
        // Tail / control tokens (247776..248319) are always in seg1 -> never escalate
        for (int t = 247776; t < 248320; t += 17) {
            st.observe_anchor(t);
            CHECK(st.tier == 0);
        }
    }

    // Monotonic per-session latch (Tier 0 -> Tier 1): Chinese prompt or Han anchor escalates
    // immediately to kTierEnZh and MUST remain kTierEnZh across 200+ consecutive English/ASCII
    // `<think>` anchors (no mid-session downgrade), resetting only at explicit session `reset()`.
    {
        for (int32_t han_tok : {95744, 100000, 148479}) {
            md::Df2SlotSliceState st;
            st.observe_anchor(han_tok);
            CHECK(st.tier == md::kTierEnZh);
            for (int step = 0; step < 200; ++step) {
                st.observe_anchor(42 + (step & 15));
                CHECK(st.tier == md::kTierEnZh);
            }
            st.reset();
            CHECK(st.tier == md::kTierEnCode);
        }

        // Chinese prompt followed by 200 English `<think>` decode anchors stays latched at Tier 1.
        std::vector<int32_t> zh_prompt = {10, 20, 102345, 110000, 30};
        md::Df2SlotSliceState st;
        st.observe_prompt(zh_prompt.data(), int64_t(zh_prompt.size()));
        CHECK(st.tier == md::kTierEnZh);
        for (int step = 0; step < 200; ++step) {
            st.observe_anchor(500 + step);
            CHECK(st.tier == md::kTierEnZh);
        }
        st.reset();
        CHECK(st.tier == md::kTierEnCode);
    }

    // Single rare multi-band token does NOT escalate Tier 0 -> Tier 1 or Tier 2;
    // 2nd multi-band token within 32 steps DOES escalate to Tier 2 and stays latched at
    // kTierFull across 200+ consecutive English/Han anchors until explicit `reset()`.
    {
        md::Df2SlotSliceState st;
        st.observe_anchor(220497);
        CHECK(st.tier == md::kTierEnCode);
        // 30 EN tokens later (still inside 32-step window), 2nd multi hit triggers Tier 2
        for (int i = 0; i < 30; ++i) {
            st.observe_anchor(100 + i);
            CHECK(st.tier == md::kTierEnCode);
        }
        st.observe_anchor(180000);
        CHECK(st.tier == md::kTierFull);

        // 200 consecutive English and Han anchors MUST NOT downgrade Tier 2 mid-session
        for (int step = 0; step < 200; ++step) {
            st.observe_anchor((step % 5 == 0) ? 100000 : 55);
            CHECK(st.tier == md::kTierFull);
        }
        st.reset();
        CHECK(st.tier == md::kTierEnCode);
    }

    // Two isolated multi-band tokens separated by >= 32 clean EN steps never trigger Tier 2
    {
        md::Df2SlotSliceState st;
        st.observe_anchor(220497);
        CHECK(st.tier == md::kTierEnCode);
        for (int i = 0; i < 32; ++i) st.observe_anchor(50);
        st.observe_anchor(220497);
        CHECK(st.tier == md::kTierEnCode);
        for (int i = 0; i < 40; ++i) st.observe_anchor(50);
        st.observe_anchor(180000);
        CHECK(st.tier == md::kTierEnCode);
    }

    // Prompt pre-scan (observe_prompt)
    {
        // Pure EN short & long prompt -> Tier 0
        std::vector<int32_t> en_long(2000, 1234);
        md::Df2SlotSliceState st;
        st.observe_prompt(en_long.data(), 100);
        CHECK(st.tier == 0);
        st.observe_prompt(en_long.data(), int64_t(en_long.size()));
        CHECK(st.tier == 0);

        // Han token in tail-512 -> Tier 1
        std::vector<int32_t> zh_tail = en_long;
        zh_tail[1900] = 110000;
        st.reset();
        st.observe_prompt(zh_tail.data(), int64_t(zh_tail.size()));
        CHECK(st.tier == 1);

        // Han token in sampled early prefix (> 512 from end) -> Tier 1
        std::vector<int32_t> zh_early = en_long;
        for (int i = 0; i < 64; ++i) zh_early[size_t(i)] = 105000;
        st.reset();
        st.observe_prompt(zh_early.data(), int64_t(zh_early.size()));
        CHECK(st.tier == 1);

        // Single rare multi-band token in tail-64 -> stays Tier 0
        std::vector<int32_t> single_multi(200, 500);
        single_multi[195] = 220497;
        st.reset();
        st.observe_prompt(single_multi.data(), int64_t(single_multi.size()));
        CHECK(st.tier == 0);

        // 2 multi-band tokens in tail-64 -> Tier 2
        single_multi[196] = 200000;
        st.reset();
        st.observe_prompt(single_multi.data(), int64_t(single_multi.size()));
        CHECK(st.tier == 2);

        // >= 3 multi-band tokens AND >= 2% overall outside tail-64 -> Tier 2
        std::vector<int32_t> multi_dense(200, 500);
        for (int i = 0; i < 6; ++i) multi_dense[size_t(i * 10)] = 175000 + i;  // 6/200 = 3% >= 2%, all before tail-64
        st.reset();
        st.observe_prompt(multi_dense.data(), int64_t(multi_dense.size()));
        CHECK(st.tier == 2);

        // Monotonic idempotency: subsequent EN prompt chunk does not downgrade ZH Tier 1;
        // subsequent multilingual chunk escalates to Tier 2 and stays Tier 2 across trailing ASCII.
        st.reset();
        st.observe_prompt(zh_tail.data(), int64_t(zh_tail.size()));
        CHECK(st.tier == md::kTierEnZh);
        st.observe_prompt(en_long.data(), 256);
        CHECK(st.tier == md::kTierEnZh);
        st.observe_prompt(multi_dense.data(), int64_t(multi_dense.size()));
        CHECK(st.tier == md::kTierFull);
        st.observe_prompt(en_long.data(), 256);
        CHECK(st.tier == md::kTierFull);
    }

    // Co-read multi-slot mixed batch simulation (mirrors Engine::co_read_begins waves)
    {
        md::Df2SliceTracker<p::DFlash2Drafter::kMaxBatchSlots> tr;
        const std::vector<int32_t> en_toks(128, 321);
        const std::vector<int32_t> zh_toks = {42, 100, 102000, 105000, 55};
        const std::vector<int32_t> multi_toks = {42, 180000, 180001, 55};

        // Wave 1: lead slot 0 (EN) + co slots 1 (EN), 2 (ZH), 3 (EN)
        const int slots_0123[4] = {0, 1, 2, 3};
        tr.observe_prompt(0, en_toks.data(), int64_t(en_toks.size()));
        tr.observe_prompt(1, en_toks.data(), int64_t(en_toks.size()));
        tr.observe_prompt(2, zh_toks.data(), int64_t(zh_toks.size()));
        tr.observe_prompt(3, en_toks.data(), int64_t(en_toks.size()));
        CHECK(tr.slot_tier(0) == md::kTierEnCode);
        CHECK(tr.slot_tier(1) == md::kTierEnCode);
        CHECK(tr.slot_tier(2) == md::kTierEnZh);
        CHECK(tr.slot_tier(3) == md::kTierEnCode);
        CHECK(tr.batch_tier(slots_0123, 4) == md::kTierEnZh);

        // Wave 2 (drain_co_read_waves style: lead has n==0, slot 2 receives pure ASCII continuation)
        tr.observe_prompt(0, nullptr, 0);
        tr.observe_prompt(2, en_toks.data(), int64_t(en_toks.size()));
        CHECK(tr.slot_tier(2) == md::kTierEnZh);
        CHECK(tr.batch_tier(slots_0123, 4) == md::kTierEnZh);

        // When Chinese slot 2 exits the active slot list, batch_tier drops immediately to kTierEnCode
        const int slots_013[3] = {0, 1, 3};
        CHECK(tr.batch_tier(slots_013, 3) == md::kTierEnCode);
        CHECK(tr.batch_tier(slots_0123, 4) == md::kTierEnZh);

        // Slot 2 completes and resets -> batch drops immediately to Tier 0 (kTierEnCode)
        tr.reset_slot(2);
        CHECK(tr.slot_tier(2) == md::kTierEnCode);
        CHECK(tr.batch_tier(slots_0123, 4) == md::kTierEnCode);

        // Adding a multilingual co-read slot 4 escalates active batch to kTierFull
        const int slots_01234[5] = {0, 1, 2, 3, 4};
        tr.observe_prompt(4, multi_toks.data(), int64_t(multi_toks.size()));
        CHECK(tr.slot_tier(4) == md::kTierFull);
        CHECK(tr.batch_tier(slots_01234, 5) == md::kTierFull);

        // Null / zero / out-of-range inputs safely no-op and fail-closed on queries
        tr.observe_prompt(0, nullptr, 10);
        tr.observe_prompt(0, multi_toks.data(), 0);
        tr.observe_prompt(-1, multi_toks.data(), int64_t(multi_toks.size()));
        tr.observe_prompt(p::DFlash2Drafter::kMaxBatchSlots, multi_toks.data(), int64_t(multi_toks.size()));
        CHECK(tr.slot_tier(0) == md::kTierEnCode);
        CHECK(tr.slot_tier(-1) == md::kTierFull);
        CHECK(tr.slot_tier(p::DFlash2Drafter::kMaxBatchSlots) == md::kTierFull);
        const int bad_oob[2] = {0, p::DFlash2Drafter::kMaxBatchSlots};
        const int bad_neg[2] = {-1, 0};
        CHECK(tr.batch_tier(bad_oob, 2) == md::kTierFull);
        CHECK(tr.batch_tier(bad_neg, 2) == md::kTierFull);
    }

    // Multi-slot Df2SliceTracker lifecycle, batch max aggregation, and hostile inputs
    {
        md::Df2SliceTracker<p::DFlash2Drafter::kMaxBatchSlots> tr;
        const int slots_012[3] = {0, 1, 2};
        const int slots_02[2] = {0, 2};
        const int slots_023[3] = {0, 2, 3};

        CHECK(tr.batch_tier(slots_012, 3) == 0);
        tr.observe_anchor(1, 100000);  // slot 1 -> Tier 1
        CHECK(tr.slot_tier(0) == 0);
        CHECK(tr.slot_tier(1) == 1);
        CHECK(tr.batch_tier(slots_012, 3) == 1);
        // Instant drop back to Tier 0 when ZH slot 1 leaves active batch
        CHECK(tr.batch_tier(slots_02, 2) == 0);

        tr.observe_anchor(3, 190000);
        tr.observe_anchor(3, 190001);  // slot 3 -> Tier 2
        CHECK(tr.batch_tier(slots_023, 3) == 2);

        // copy_slot and reset_slot isolation
        tr.copy_slot(1, 4);
        CHECK(tr.slot_tier(4) == 1);
        tr.reset_slot(4);
        CHECK(tr.slot_tier(4) == 0);
        CHECK(tr.slot_tier(1) == 1);

        // Hostile inputs (no crash, fail-closed on invalid queries, neutral on invalid tokens)
        tr.observe_anchor(0, -1);
        tr.observe_anchor(0, 248320);
        tr.observe_anchor(0, INT32_MAX);
        CHECK(tr.slot_tier(0) == 0);
        int32_t dummy[4] = {100000, 180000, 180001, 100};
        tr.observe_prompt(0, nullptr, 100);
        tr.observe_prompt(0, dummy, 0);
        tr.observe_prompt(0, dummy, -5);
        tr.observe_prompt(-1, dummy, 4);
        tr.observe_prompt(999, dummy, 4);
        tr.observe_anchor(-1, 100000);
        tr.observe_anchor(999, 100000);
        tr.copy_slot(-1, 0);
        tr.copy_slot(0, 999);
        tr.reset_slot(-1);
        tr.reset_slot(999);
        CHECK(tr.slot_tier(0) == 0);
        CHECK(tr.slot_tier(-1) == 2);
        CHECK(tr.slot_tier(999) == 2);
        CHECK(tr.batch_tier(nullptr, 0) == 2);
        CHECK(tr.batch_tier(slots_02, 0) == 2);
        const int bad_slots[2] = {0, 999};
        CHECK(tr.batch_tier(bad_slots, 2) == 2);

        tr.reset_all();
        CHECK(tr.slot_tier(1) == 0);
        CHECK(tr.slot_tier(3) == 0);
    }

    // Override hook & --no-metal-optimize rollback
    {
        const bool prev_opt = g::metal::optimize();
        struct Guard {
            bool prev_opt;
            ~Guard() {
                md::df2_head_slice_2seg_set_override(-1);
                md::df2_screen_slice_set_override(-1);
                md::set_metal_force_m3_override_for_test(-1);
                g::metal::set_optimize(prev_opt);
            }
        } guard{prev_opt};

        g::metal::set_optimize(true);
        md::set_metal_force_m3_override_for_test(0);
        md::df2_head_slice_2seg_set_override(1);
        CHECK(md::df2_head_slice_2seg_flag_on());
        CHECK(md::df2_head_slice_2seg_enabled());
        g::metal::set_optimize(false);
        CHECK(md::df2_head_slice_2seg_flag_on());
        CHECK(!md::df2_head_slice_2seg_enabled());
        g::metal::set_optimize(true);
        md::df2_head_slice_2seg_set_override(0);
        CHECK(!md::df2_head_slice_2seg_flag_on());
        CHECK(!md::df2_head_slice_2seg_enabled());
        md::df2_head_slice_2seg_set_override(-1);

        // Screen slice override & --no-metal-optimize / FORCE_M3 rollback
        md::df2_screen_slice_set_override(1);
        CHECK(md::df2_screen_slice_flag_on());
        CHECK(md::df2_screen_slice_enabled());
        g::metal::set_optimize(false);
        CHECK(md::df2_screen_slice_flag_on());
        CHECK(!md::df2_screen_slice_enabled());
        g::metal::set_optimize(true);
        md::set_metal_force_m3_override_for_test(1);
        CHECK(md::df2_screen_slice_flag_on());
        CHECK(!md::df2_screen_slice_enabled());
        md::set_metal_force_m3_override_for_test(0);
        md::df2_screen_slice_set_override(0);
        CHECK(!md::df2_screen_slice_flag_on());
        CHECK(!md::df2_screen_slice_enabled());
        md::df2_screen_slice_set_override(-1);
    }

    std::printf("PASS test_policy_and_state_machine\n");
}

void test_drafter_slice_lifecycle() {
    p::DFlash2Drafter dr;
    const std::vector<int32_t> zh_toks = {42, 100, 102000, 105000, 55};
    const std::vector<int32_t> multi_toks = {42, 180000, 180001, 55};

    CHECK(dr.slot_slice_tier_for_test(0) == md::kTierEnCode);
    CHECK(dr.slot_slice_tier_for_test(3) == md::kTierEnCode);
    CHECK(dr.slot_slice_tier_for_test(-1) == md::kTierFull);
    CHECK(dr.slot_slice_tier_for_test(p::DFlash2Drafter::kMaxBatchSlots) == md::kTierFull);

    // Prompt observation sets per-slot language tier.
    dr.observe_prompt_tokens(3, zh_toks.data(), int64_t(zh_toks.size()));
    dr.observe_prompt_tokens(0, multi_toks.data(), int64_t(multi_toks.size()));
    CHECK(dr.slot_slice_tier_for_test(3) == md::kTierEnZh);
    CHECK(dr.slot_slice_tier_for_test(0) == md::kTierFull);

    // Mid-prefill KV-ring resyncs (`reset_slot` / `reset`) MUST preserve observed language tiers.
    dr.reset_slot(3);
    dr.reset_slot(0);
    dr.reset();
    CHECK(dr.slot_slice_tier_for_test(3) == md::kTierEnZh);
    CHECK(dr.slot_slice_tier_for_test(0) == md::kTierFull);

    // Deferred co-read retargeting transfers tier from `from` to `to` and clears `from`.
    dr.copy_slot_slice_tier(3, 5);
    dr.reset_slot(5);
    dr.reset_slot(3);
    dr.reset_slice_tier(3);
    CHECK(dr.slot_slice_tier_for_test(5) == md::kTierEnZh);
    CHECK(dr.slot_slice_tier_for_test(3) == md::kTierEnCode);
    CHECK(dr.slot_slice_tier_for_test(0) == md::kTierFull);

    // True per-slot reset clears only the targeted slot.
    dr.reset_slice_tier(5);
    CHECK(dr.slot_slice_tier_for_test(5) == md::kTierEnCode);
    CHECK(dr.slot_slice_tier_for_test(0) == md::kTierFull);

    // Global reset (`slot < 0`) clears all slots.
    dr.observe_prompt_tokens(2, zh_toks.data(), int64_t(zh_toks.size()));
    CHECK(dr.slot_slice_tier_for_test(2) == md::kTierEnZh);
    dr.reset_slice_tier(-1);
    CHECK(dr.slot_slice_tier_for_test(0) == md::kTierEnCode);
    CHECK(dr.slot_slice_tier_for_test(2) == md::kTierEnCode);
    CHECK(dr.slot_slice_tier_for_test(5) == md::kTierEnCode);

    // Anchor-driven Tier 0 -> Tier 1 -> Full escalation under active df2_screen_slice override.
    {
        const bool prev_opt = g::metal::optimize();
        struct Guard {
            bool prev_opt;
            ~Guard() {
                md::df2_screen_slice_set_override(-1);
                md::set_metal_force_m3_override_for_test(-1);
                g::metal::set_optimize(prev_opt);
            }
        } guard{prev_opt};

        g::metal::set_optimize(true);
        md::set_metal_force_m3_override_for_test(0);
        md::df2_screen_slice_set_override(1);
        CHECK(md::df2_screen_slice_enabled());

        CHECK(dr.slot_slice_tier_for_test(1) == md::kTierEnCode);
        dr.observe_anchor_token(1, 512);
        CHECK(dr.slot_slice_tier_for_test(1) == md::kTierEnCode);
        // Tail control token inside [247744, 248320) keeps Tier 0
        dr.observe_anchor_token(1, md::kDf2SliceQwen4MaskTok);
        CHECK(dr.slot_slice_tier_for_test(1) == md::kTierEnCode);
        // Han token escalates Tier 0 -> Tier 1 monotonically
        dr.observe_anchor_token(1, 100000);
        CHECK(dr.slot_slice_tier_for_test(1) == md::kTierEnZh);
        // 2x multi-band tokens escalate Tier 1 -> Full monotonically
        dr.observe_anchor_token(1, 180000);
        CHECK(dr.slot_slice_tier_for_test(1) == md::kTierEnZh);
        dr.observe_anchor_token(1, 180001);
        CHECK(dr.slot_slice_tier_for_test(1) == md::kTierFull);
        dr.reset_slice_tier(1);
        CHECK(dr.slot_slice_tier_for_test(1) == md::kTierEnCode);
    }

    std::printf("PASS test_drafter_slice_lifecycle\n");
}

// ============================================================================
// 2a. Metal GPU L1 Parity: df2_topk_part_vec4_2seg + df2_topk_merge_b64 vs CPU
// ============================================================================

void test_topk_2seg_parity(g::Stream s) {
    struct TierCase {
        const char* tag;
        int n0;
        int n1;
        int v_tail;
    };
    const TierCase tiers[] = {
        {"tier0_95744_544",  md::kDf2SliceTier0HeadRows, md::kDf2SliceTailRows, md::kDf2SliceTailStart},
        {"tier1_148480_544", md::kDf2SliceTier1HeadRows, md::kDf2SliceTailRows, md::kDf2SliceTailStart},
    };
    const int row_counts[] = {1, 7, 16, 32, 64};

    uint64_t rng = 0x51a7c0de12345678ULL;
    const float neg_inf = -std::numeric_limits<float>::infinity();
    const float qnan = std::numeric_limits<float>::quiet_NaN();

    for (const auto& tc : tiers) {
        for (int rows : row_counts) {
            std::vector<float> h_seg0(size_t(rows) * size_t(tc.n0));
            std::vector<float> h_seg1(size_t(rows) * size_t(tc.n1));

            for (int r = 0; r < rows; ++r) {
                float* r0 = h_seg0.data() + size_t(r) * size_t(tc.n0);
                float* r1 = h_seg1.data() + size_t(r) * size_t(tc.n1);
                for (int i = 0; i < tc.n0; ++i) {
                    const uint64_t u = splitmix64(rng);
                    r0[i] = float(int32_t(u & 0xffffu) - 32768) * 1e-3f;
                }
                for (int i = 0; i < tc.n1; ++i) {
                    const uint64_t u = splitmix64(rng);
                    r1[i] = float(int32_t(u & 0xffffu) - 32768) * 1e-3f;
                }

                // Adversarial per-row cases
                if (r == 0) {
                    // seg0 top-1 + seg1 mixed in top-16
                    r0[17] = 95.0f;
                    r0[tc.n0 - 1] = 88.5f;
                    r1[300] = 91.25f;
                    r1[tc.n1 - 1] = 84.0f;
                } else if (r == 1) {
                    // seg1 wins top-1, top-2, top-3 (control tokens in tail)
                    r1[268] = 200.0f;  // 248044
                    r1[301] = 199.5f;  // 248077
                    r1[0] = 198.0f;    // 247776
                    r0[0] = 150.0f;
                } else if (r == 2) {
                    // Cross-segment ties: seg0 global ID < seg1 global ID MUST win tie
                    r0[123] = 100.0f;
                    r0[50000] = 100.0f;
                    r1[42] = 100.0f;
                    r1[5] = 100.0f;
                    r1[200] = 100.0f;
                    r0[tc.n0 - 7] = 100.0f;
                } else if (r == 3) {
                    // NaN, -INF, +0.0f, -0.0f across both segments
                    r0[10] = qnan;
                    r0[11] = neg_inf;
                    r0[12] = +0.0f;
                    r0[13] = -0.0f;
                    r1[10] = qnan;
                    r1[11] = neg_inf;
                    r1[12] = 77.0f;
                    r1[13] = +0.0f;
                    r0[80000] = 77.0f;
                } else if (r == 4) {
                    // All -INF / NaN in seg0; only 5 valid entries in seg1 (< kTopK)
                    std::fill(r0, r0 + tc.n0, neg_inf);
                    r0[0] = qnan;
                    std::fill(r1, r1 + tc.n1, neg_inf);
                    r1[7] = 3.0f;
                    r1[19] = 5.0f;
                    r1[100] = 5.0f;
                    r1[500] = -2.0f;
                    r1[543] = 1.0f;
                } else if (r == 5) {
                    // All -INF in seg1; mixed valid in seg0
                    std::fill(r1, r1 + tc.n1, neg_inf);
                    r1[0] = qnan;
                    r0[tc.n0 - 1] = 42.0f;
                } else {
                    // Scattered peaks in both seg0 and seg1
                    r0[(r * 1337) % tc.n0] = 60.0f + float(r & 7);
                    r1[(r * 37) % tc.n1] = 61.0f + float((r + 3) & 7);
                }
            }

            Buffer d_seg0(h_seg0);
            Buffer d_seg1(h_seg1);
            const size_t scratch_b = size_t(rows) * size_t(kTopBlocks) * size_t(kTopK) * 2u * sizeof(uint32_t);
            const size_t out_b = size_t(rows) * size_t(kTopK) * sizeof(float);
            Buffer d_scratch(scratch_b);
            Buffer d_val(out_b);
            Buffer d_tok(out_b);
            ck(g::memset_device(d_val.ptr, 0xFF, out_b));
            ck(g::memset_device(d_tok.ptr, 0xFF, out_b));

            md::df2_test_topk_2seg(d_seg0.as(), tc.n0, d_seg1.as(), tc.n1, tc.v_tail,
                                   rows, d_scratch.ptr, d_val.as(), d_tok.as<int32_t>(), s);
            ck(g::stream_synchronize(s));

            const auto gv = d_val.read<float>(size_t(rows) * size_t(kTopK));
            const auto gt = d_tok.read<int32_t>(size_t(rows) * size_t(kTopK));

            // Exact CPU oracle for every row
            std::vector<std::pair<float, int32_t>> cand;
            cand.reserve(size_t(tc.n0 + tc.n1));
            int mm = 0;
            for (int r = 0; r < rows; ++r) {
                cand.clear();
                const float* r0 = h_seg0.data() + size_t(r) * size_t(tc.n0);
                const float* r1 = h_seg1.data() + size_t(r) * size_t(tc.n1);
                for (int i = 0; i < tc.n0; ++i) {
                    if (r0[i] > neg_inf) cand.emplace_back(r0[i], i);
                }
                for (int i = 0; i < tc.n1; ++i) {
                    if (r1[i] > neg_inf) cand.emplace_back(r1[i], tc.v_tail + i);
                }
                const int take = std::min<int>(kTopK, int(cand.size()));
                std::partial_sort(cand.begin(), cand.begin() + take, cand.end(),
                                  [](const auto& a, const auto& b) {
                                      return a.first > b.first || (a.first == b.first && a.second < b.second);
                                  });
                for (int k = 0; k < kTopK; ++k) {
                    const float ev = (k < take) ? cand[size_t(k)].first : neg_inf;
                    const int32_t et = (k < take) ? cand[size_t(k)].second : 0;
                    const size_t idx = size_t(r) * size_t(kTopK) + size_t(k);
                    if (f32_bits(gv[idx]) != f32_bits(ev) || gt[idx] != et) {
                        if (mm < 4) {
                            std::fprintf(stderr,
                                         "FAIL topk_2seg %s rows=%d r=%d k=%d: got=(%.6g [0x%08x], %d) exp=(%.6g [0x%08x], %d)\n",
                                         tc.tag, rows, r, k,
                                         gv[idx], f32_bits(gv[idx]), gt[idx],
                                         ev, f32_bits(ev), et);
                        }
                        ++mm;
                    }
                }
            }
            CHECK(mm == 0);
        }
    }

    // Arg validation checks
    {
        Buffer d_a(64 * sizeof(float));
        Buffer d_b(64 * sizeof(float));
        Buffer d_sc(size_t(kTopBlocks) * size_t(kTopK) * 2u * sizeof(uint32_t));
        Buffer d_v(kTopK * sizeof(float));
        Buffer d_t(kTopK * sizeof(int32_t));
        auto expect_throws = [&](auto&& fn) {
            bool threw = false;
            try {
                fn();
            } catch (const std::invalid_argument&) {
                threw = true;
            }
            CHECK(threw);
        };
        expect_throws([&] { md::df2_test_topk_2seg(nullptr, 64, d_b.as(), 64, 64, 1, d_sc.ptr, d_v.as(), d_t.as<int32_t>(), s); });
        expect_throws([&] { md::df2_test_topk_2seg(d_a.as(), 0, d_b.as(), 64, 64, 1, d_sc.ptr, d_v.as(), d_t.as<int32_t>(), s); });
        expect_throws([&] { md::df2_test_topk_2seg(d_a.as(), 64, d_b.as(), 0, 64, 1, d_sc.ptr, d_v.as(), d_t.as<int32_t>(), s); });
        expect_throws([&] { md::df2_test_topk_2seg(d_a.as(), 64, d_b.as(), 64, 32, 1, d_sc.ptr, d_v.as(), d_t.as<int32_t>(), s); });
        expect_throws([&] { md::df2_test_topk_2seg(d_a.as(), 64, d_b.as(), 64, 64, 0, d_sc.ptr, d_v.as(), d_t.as<int32_t>(), s); });
    }

    std::printf("PASS test_topk_2seg_parity\n");
}

// ============================================================================
// Synthetic valid Q6_K [248320 x 2048] generator (fast, deterministic, rich)
// ============================================================================

void fill_synthetic_q6k_weights(void* dev_w, int ni, int no_full) {
    const int nb = ni / 256;
    const size_t blk_bytes = 210ULL;
    const size_t row_bytes = size_t(nb) * blk_bytes;
    const size_t total_bytes = size_t(no_full) * row_bytes;

    // 256 unique valid Q6_K superblock templates
    constexpr int kProtos = 256;
    std::vector<uint8_t> protos(size_t(kProtos) * blk_bytes);
    uint64_t rng = 0x20260417abcdef01ULL;
    for (int p_i = 0; p_i < kProtos; ++p_i) {
        uint8_t* blk = protos.data() + size_t(p_i) * blk_bytes;
        for (int i = 0; i < 192; ++i) {
            blk[i] = static_cast<uint8_t>(splitmix64(rng) & 0xffu);
        }
        for (int i = 0; i < 16; ++i) {
            const int sc = int(splitmix64(rng) % 25ULL) - 12;  // [-12, 12]
            blk[192 + i] = static_cast<uint8_t>(static_cast<int8_t>(sc));
        }
        const float d_val = 0.004f + 0.0001f * float(p_i & 31);
        const uint16_t d16 = strata::quant::fp32_to_fp16(d_val);
        blk[208] = static_cast<uint8_t>(d16 & 0xffu);
        blk[209] = static_cast<uint8_t>(d16 >> 8u);
    }

    uint8_t* dst = static_cast<uint8_t*>(g::host_view(dev_w));
    std::vector<uint8_t> staging;
    const bool use_hv = (dst != nullptr);
    if (!use_hv) {
        staging.resize(total_bytes);
        dst = staging.data();
    }

    for (int r = 0; r < no_full; ++r) {
        uint8_t* row = dst + size_t(r) * row_bytes;
        // Boost selected rows in seg0, mid-band, and seg1 so both segments actively win top-16.
        const bool boost =
            (r == 17 || r == 1024 || r == 50000 || r == 95743 ||
             r == 95744 || r == 120000 || r == 148479 ||
             r == 247776 || r == 248044 || r == 248077 || r == 248319);
        const float scale_mult = boost ? 6.0f : (0.75f + 0.001f * float(r & 255));
        for (int b = 0; b < nb; ++b) {
            const int pid = (r * 7 + b * 31) & (kProtos - 1);
            uint8_t* out_blk = row + size_t(b) * blk_bytes;
            std::memcpy(out_blk, protos.data() + size_t(pid) * blk_bytes, blk_bytes);
            const uint16_t d16 = strata::quant::fp32_to_fp16(0.005f * scale_mult * (1.0f + 0.05f * float(b)));
            out_blk[208] = static_cast<uint8_t>(d16 & 0xffu);
            out_blk[209] = static_cast<uint8_t>(d16 >> 8u);
        }
    }

    if (!use_hv) {
        ck(g::memcpy_sync(dev_w, staging.data(), total_bytes, g::kHostToDevice));
    }
}

void run_q6_n8_chunked(const void* w_n8, const uint16_t* xh, float* y,
                       int ni, int no, int rows, int max_direct_rows, g::Stream s) {
    if (rows <= max_direct_rows) {
        p::planar_q6_n8_gemm_f16(w_n8, xh, y, ni, no, rows, s, false);
        return;
    }
    for (int r0 = 0; r0 < rows; r0 += max_direct_rows) {
        const int rc = std::min(max_direct_rows, rows - r0);
        p::planar_q6_n8_gemm_f16(w_n8, xh + size_t(r0) * size_t(ni),
                                 y + size_t(r0) * size_t(no), ni, no, rc, s, false);
    }
}

// ============================================================================
// 2b. Full Q6_K_N8 2-Segment GEMM + TopK Parity (bit-exact vs Full 248,320)
// ============================================================================

void test_q6k_n8_2seg_gemm_and_topk_parity(g::Stream s, Buffer& dw_n8, Buffer& dx_h, int ni, int no_full) {
    const int max_rows = 256;
    const int max_direct_rows =
        p::metal_step_r256_enabled() ? 256 : (p::metal_step_r64_enabled() ? 64 : 32);

    const int row_cases[] = {1, 7, 16, 32, 64, 128, 256};
    const uint8_t tiers[] = {md::kTierEnZh, md::kTierEnCode};  // Tier 1 first so we can progressively mask y_full!

    Buffer y_full(size_t(max_rows) * size_t(no_full) * sizeof(float));
    Buffer y_2seg(size_t(max_rows) * size_t(md::kDf2SliceTier1HeadRows + md::kDf2SliceTailRows) * sizeof(float));
    Buffer d_scratch(size_t(max_rows) * size_t(kTopBlocks) * size_t(kTopK) * 2u * sizeof(uint32_t));
    Buffer d_val_ref(size_t(max_rows) * size_t(kTopK) * sizeof(float));
    Buffer d_tok_ref(size_t(max_rows) * size_t(kTopK) * sizeof(int32_t));
    Buffer d_val_2seg(size_t(max_rows) * size_t(kTopK) * sizeof(float));
    Buffer d_tok_2seg(size_t(max_rows) * size_t(kTopK) * sizeof(int32_t));

    const void* const w_seg1 =
        static_cast<const uint8_t*>(dw_n8.ptr) + size_t(md::kDf2SliceTailStart) * size_t(ni / 256) * 210ULL;
    const uint16_t* const xh_ptr = static_cast<const uint16_t*>(dx_h.ptr);
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int rows : row_cases) {
        // Compute Full 248,320 Q6_K_N8 GEMM once for this row count.
        ck(g::memset_async(y_full.ptr, 0xFF, size_t(rows) * size_t(no_full) * sizeof(float), s));
        run_q6_n8_chunked(dw_n8.ptr, xh_ptr, y_full.as(), ni, no_full, rows, max_direct_rows, s);
        ck(g::stream_synchronize(s));

        // Direct UMA view (or fallback host copy) for masking [n0, 247776) -> -INFINITY.
        float* hv_full = static_cast<float*>(g::host_view(y_full.ptr));
        std::vector<float> host_full;
        if (!hv_full) {
            host_full = y_full.read<float>(size_t(rows) * size_t(no_full));
            hv_full = host_full.data();
        }

        for (uint8_t tier : tiers) {
            const auto spec = md::df2_head_slice_spec(tier);
            float* const y_seg1 = y_2seg.as() + size_t(rows) * size_t(spec.n0);

            // Candidate: 2-segment Q6_K_N8 GEMM in ParallelScope + df2_topk_part_vec4_2seg + df2_topk_merge_b64
            ck(g::memset_async(y_2seg.ptr, 0xFF, size_t(rows) * size_t(spec.n0 + spec.n1) * sizeof(float), s));
            ck(g::memset_async(d_val_2seg.ptr, 0xFF, size_t(rows) * size_t(kTopK) * sizeof(float), s));
            ck(g::memset_async(d_tok_2seg.ptr, 0xFF, size_t(rows) * size_t(kTopK) * sizeof(int32_t), s));
            if (rows <= max_direct_rows) {
                g::metal::ParallelScope par(s, true);
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, xh_ptr, y_2seg.as(), ni, spec.n0, rows, s, false);
                p::planar_q6_n8_gemm_f16(w_seg1, xh_ptr, y_seg1, ni, spec.n1, rows, s, false);
            } else {
                for (int r0 = 0; r0 < rows; r0 += max_direct_rows) {
                    const int rc = std::min(max_direct_rows, rows - r0);
                    g::metal::ParallelScope par(s, true);
                    p::planar_q6_n8_gemm_f16(dw_n8.ptr, xh_ptr + size_t(r0) * size_t(ni),
                                             y_2seg.as() + size_t(r0) * size_t(spec.n0), ni, spec.n0, rc, s, false);
                    p::planar_q6_n8_gemm_f16(w_seg1, xh_ptr + size_t(r0) * size_t(ni),
                                             y_seg1 + size_t(r0) * size_t(spec.n1), ni, spec.n1, rc, s, false);
                }
            }
            md::df2_test_topk_2seg(y_2seg.as(), spec.n0, y_seg1, spec.n1, spec.v_tail,
                                   rows, d_scratch.ptr, d_val_2seg.as(), d_tok_2seg.as<int32_t>(), s);
            ck(g::stream_synchronize(s));

            // Mask full logits outside [0, spec.n0) U [spec.v_tail, no_full) to -INFINITY, then run reference vec4 TopK.
            for (int r = 0; r < rows; ++r) {
                float* row = hv_full + size_t(r) * size_t(no_full);
                std::fill(row + spec.n0, row + spec.v_tail, neg_inf);
            }
            if (!host_full.empty()) {
                y_full.put(host_full.data(), size_t(rows) * size_t(no_full) * sizeof(float));
            }
            ck(g::memset_async(d_val_ref.ptr, 0xFF, size_t(rows) * size_t(kTopK) * sizeof(float), s));
            ck(g::memset_async(d_tok_ref.ptr, 0xFF, size_t(rows) * size_t(kTopK) * sizeof(int32_t), s));
            md::df2_test_topk_raw(y_full.as(), no_full, 0, rows, nullptr,
                                  d_scratch.ptr, d_val_ref.as(), d_tok_ref.as<int32_t>(), true, s);
            ck(g::stream_synchronize(s));

            const auto rv = d_val_ref.read<float>(size_t(rows) * size_t(kTopK));
            const auto rt = d_tok_ref.read<int32_t>(size_t(rows) * size_t(kTopK));
            const auto gv = d_val_2seg.read<float>(size_t(rows) * size_t(kTopK));
            const auto gt = d_tok_2seg.read<int32_t>(size_t(rows) * size_t(kTopK));

            float max_abs = 0.0f;
            int mm = 0;
            for (size_t i = 0; i < rv.size(); ++i) {
                const float d = std::fabs(gv[i] - rv[i]);
                if (d > max_abs) max_abs = d;
                if (f32_bits(gv[i]) != f32_bits(rv[i]) || gt[i] != rt[i]) {
                    if (mm < 4) {
                        std::fprintf(stderr,
                                     "FAIL q6k_n8_2seg tier=%u rows=%d idx=%zu: got=(%.6g [0x%08x], %d) ref=(%.6g [0x%08x], %d)\n",
                                     unsigned(tier), rows, i,
                                     gv[i], f32_bits(gv[i]), gt[i],
                                     rv[i], f32_bits(rv[i]), rt[i]);
                    }
                    ++mm;
                }
            }
            CHECK(mm == 0);
            CHECK(max_abs == 0.0f);
            std::printf("PASS q6k_n8_2seg tier=%u rows=%3d (n0=%d+n1=%d): bit-exact max_abs=%.1f\n",
                        unsigned(tier), rows, spec.n0, spec.n1, double(max_abs));
        }
    }
}

// ============================================================================
// 2c. Full Q6_K_N16 2-Segment GEMM + TopK Parity (Apple10 Metal 4 MPP only)
// ============================================================================

void test_q6k_n16_2seg_gemm_and_topk_parity(g::Stream s, Buffer& dw_buf, Buffer& dx_h, int ni, int no_full) {
    if (!p::metal_planar_pack_a10_available()) {
        std::printf("SKIP test_q6k_n16_2seg_gemm_and_topk_parity (requires Apple10 Metal 4 MPP)\n");
        return;
    }

    // Reuse `dw_buf` in place (0 extra 417 MiB weight allocation) by re-populating raw Q6_K and repacking to N16.
    fill_synthetic_q6k_weights(dw_buf.ptr, ni, no_full);
    p::repack_q6_k_to_n16_inplace_gpu(dw_buf.ptr, ni, no_full, s);
    ck(g::stream_synchronize(s));

    const int max_rows = 32;
    const int row_cases[] = {1, 7, 16, 32};
    const uint8_t tiers[] = {md::kTierEnZh, md::kTierEnCode};

    Buffer y_full(size_t(max_rows) * size_t(no_full) * sizeof(float));
    Buffer y_2seg(size_t(max_rows) * size_t(md::kDf2SliceTier1HeadRows + md::kDf2SliceTailRows) * sizeof(float));
    Buffer d_scratch(size_t(max_rows) * size_t(kTopBlocks) * size_t(kTopK) * 2u * sizeof(uint32_t));
    Buffer d_val_ref(size_t(max_rows) * size_t(kTopK) * sizeof(float));
    Buffer d_tok_ref(size_t(max_rows) * size_t(kTopK) * sizeof(int32_t));
    Buffer d_val_2seg(size_t(max_rows) * size_t(kTopK) * sizeof(float));
    Buffer d_tok_2seg(size_t(max_rows) * size_t(kTopK) * sizeof(int32_t));

    const void* const w_seg1 =
        static_cast<const uint8_t*>(dw_buf.ptr) + size_t(md::kDf2SliceTailStart) * size_t(ni / 256) * 210ULL;
    const uint16_t* const xh_ptr = static_cast<const uint16_t*>(dx_h.ptr);
    const float neg_inf = -std::numeric_limits<float>::infinity();

    for (int rows : row_cases) {
        ck(g::memset_async(y_full.ptr, 0xFF, size_t(rows) * size_t(no_full) * sizeof(float), s));
        p::planar_q6_n16_gemm_f16(dw_buf.ptr, xh_ptr, y_full.as(), ni, no_full, rows, s, false);
        ck(g::stream_synchronize(s));

        float* hv_full = static_cast<float*>(g::host_view(y_full.ptr));
        std::vector<float> host_full;
        if (!hv_full) {
            host_full = y_full.read<float>(size_t(rows) * size_t(no_full));
            hv_full = host_full.data();
        }

        for (uint8_t tier : tiers) {
            const auto spec = md::df2_head_slice_spec(tier);
            float* const y_seg1 = y_2seg.as() + size_t(rows) * size_t(spec.n0);

            ck(g::memset_async(y_2seg.ptr, 0xFF, size_t(rows) * size_t(spec.n0 + spec.n1) * sizeof(float), s));
            ck(g::memset_async(d_val_2seg.ptr, 0xFF, size_t(rows) * size_t(kTopK) * sizeof(float), s));
            ck(g::memset_async(d_tok_2seg.ptr, 0xFF, size_t(rows) * size_t(kTopK) * sizeof(int32_t), s));
            {
                g::metal::ParallelScope par(s, true);
                p::planar_q6_n16_gemm_f16(dw_buf.ptr, xh_ptr, y_2seg.as(), ni, spec.n0, rows, s, false);
                p::planar_q6_n16_gemm_f16(w_seg1, xh_ptr, y_seg1, ni, spec.n1, rows, s, false);
            }
            md::df2_test_topk_2seg(y_2seg.as(), spec.n0, y_seg1, spec.n1, spec.v_tail,
                                   rows, d_scratch.ptr, d_val_2seg.as(), d_tok_2seg.as<int32_t>(), s);
            ck(g::stream_synchronize(s));

            for (int r = 0; r < rows; ++r) {
                float* row = hv_full + size_t(r) * size_t(no_full);
                std::fill(row + spec.n0, row + spec.v_tail, neg_inf);
            }
            if (!host_full.empty()) {
                y_full.put(host_full.data(), size_t(rows) * size_t(no_full) * sizeof(float));
            }
            ck(g::memset_async(d_val_ref.ptr, 0xFF, size_t(rows) * size_t(kTopK) * sizeof(float), s));
            ck(g::memset_async(d_tok_ref.ptr, 0xFF, size_t(rows) * size_t(kTopK) * sizeof(int32_t), s));
            md::df2_test_topk_raw(y_full.as(), no_full, 0, rows, nullptr,
                                  d_scratch.ptr, d_val_ref.as(), d_tok_ref.as<int32_t>(), true, s);
            ck(g::stream_synchronize(s));

            const auto rv = d_val_ref.read<float>(size_t(rows) * size_t(kTopK));
            const auto rt = d_tok_ref.read<int32_t>(size_t(rows) * size_t(kTopK));
            const auto gv = d_val_2seg.read<float>(size_t(rows) * size_t(kTopK));
            const auto gt = d_tok_2seg.read<int32_t>(size_t(rows) * size_t(kTopK));

            float max_abs = 0.0f;
            int mm = 0;
            for (size_t i = 0; i < rv.size(); ++i) {
                const float d = std::fabs(gv[i] - rv[i]);
                if (d > max_abs) max_abs = d;
                if (f32_bits(gv[i]) != f32_bits(rv[i]) || gt[i] != rt[i]) {
                    if (mm < 4) {
                        std::fprintf(stderr,
                                     "FAIL q6k_n16_2seg tier=%u rows=%d idx=%zu: got=(%.6g [0x%08x], %d) ref=(%.6g [0x%08x], %d)\n",
                                     unsigned(tier), rows, i,
                                     gv[i], f32_bits(gv[i]), gt[i],
                                     rv[i], f32_bits(rv[i]), rt[i]);
                    }
                    ++mm;
                }
            }
            CHECK(mm == 0);
            CHECK(max_abs == 0.0f);
            std::printf("PASS q6k_n16_2seg tier=%u rows=%3d (n0=%d+n1=%d): bit-exact max_abs=%.1f\n",
                        unsigned(tier), rows, spec.n0, spec.n1, double(max_abs));
        }
    }
}

// ============================================================================
// 3. Optional --bench Mode (cold-SLC flushed Full vs Tier 1 vs Tier 0)
// ============================================================================

void run_cold_slc_benchmark(g::Stream s, Buffer& dw_n8, Buffer& dx_h, int ni, int no_full) {
    using Clock = std::chrono::steady_clock;
    constexpr size_t kSlcFlushBytes = size_t(256) << 20;  // 256 MiB cold-SLC flush buffer
    constexpr int kWarmup = 2;
    constexpr int kIters = 9;
    const int row_cases[] = {7, 8, 12, 16, 24, 32, 48, 64, 128, 241, 256};
    const int max_rows = 256;
    const int max_direct_rows =
        p::metal_step_r256_enabled() ? 256 : (p::metal_step_r64_enabled() ? 64 : 32);

    Buffer slc_flush(kSlcFlushBytes);
    Buffer y_buf(size_t(max_rows) * size_t(no_full) * sizeof(float));
    Buffer d_scratch(size_t(max_rows) * size_t(kTopBlocks) * size_t(kTopK) * 2u * sizeof(uint32_t));
    Buffer d_val(size_t(max_rows) * size_t(kTopK) * sizeof(float));
    Buffer d_tok(size_t(max_rows) * size_t(kTopK) * sizeof(int32_t));

    const void* const w_seg1 =
        static_cast<const uint8_t*>(dw_n8.ptr) + size_t(md::kDf2SliceTailStart) * size_t(ni / 256) * 210ULL;
    const uint16_t* const xh_ptr = static_cast<const uint16_t*>(dx_h.ptr);
    const size_t row_w_bytes = size_t(ni / 256) * 210ULL;

    auto flush_slc = [&](int tag) {
        ck(g::memset_async(slc_flush.ptr, tag & 0xff, kSlcFlushBytes, s));
        ck(g::stream_synchronize(s));
    };

    auto time_median_ms = [&](auto&& fn, int tag_base) -> double {
        for (int w = 0; w < kWarmup; ++w) {
            flush_slc(tag_base + w);
            fn();
            ck(g::stream_synchronize(s));
        }
        std::vector<double> samples;
        samples.reserve(kIters);
        for (int it = 0; it < kIters; ++it) {
            flush_slc(tag_base + 16 + it);
            const auto t0 = Clock::now();
            fn();
            ck(g::stream_synchronize(s));
            samples.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
        }
        std::sort(samples.begin(), samples.end());
        return samples[samples.size() / 2];
    };

    std::printf("\n=== Cold-SLC Q6_K_N8 Head GEMM + TopK Benchmark (ni=%d, no_full=%d, flush=256 MiB, max_direct=%d) ===\n",
                ni, no_full, max_direct_rows);
    std::printf("%4s | %16s | %25s | %25s\n",
                "R", "Full 248K (GB/s)", "Tier1 149K (GB/s, spdup)", "Tier0 96K (GB/s, spdup)");
    std::printf("-----+------------------+---------------------------+---------------------------\n");

    const auto sp1 = md::df2_head_slice_spec(md::kTierEnZh);
    const auto sp0 = md::df2_head_slice_spec(md::kTierEnCode);

    for (int rows : row_cases) {
        const double ms_full = time_median_ms([&] {
            run_q6_n8_chunked(dw_n8.ptr, xh_ptr, y_buf.as(), ni, no_full, rows, max_direct_rows, s);
            md::df2_test_topk_raw(y_buf.as(), no_full, 0, rows, nullptr,
                                  d_scratch.ptr, d_val.as(), d_tok.as<int32_t>(), true, s);
        }, rows * 3 + 1);

        auto run_tier = [&](const md::Df2HeadSliceSpec& sp) {
            float* const y_seg1 = y_buf.as() + size_t(rows) * size_t(sp.n0);
            if (rows <= max_direct_rows) {
                g::metal::ParallelScope par(s, true);
                p::planar_q6_n8_gemm_f16(dw_n8.ptr, xh_ptr, y_buf.as(), ni, sp.n0, rows, s, false);
                p::planar_q6_n8_gemm_f16(w_seg1, xh_ptr, y_seg1, ni, sp.n1, rows, s, false);
            } else {
                for (int r0 = 0; r0 < rows; r0 += max_direct_rows) {
                    const int rc = std::min(max_direct_rows, rows - r0);
                    g::metal::ParallelScope par(s, true);
                    p::planar_q6_n8_gemm_f16(dw_n8.ptr, xh_ptr + size_t(r0) * size_t(ni),
                                             y_buf.as() + size_t(r0) * size_t(sp.n0), ni, sp.n0, rc, s, false);
                    p::planar_q6_n8_gemm_f16(w_seg1, xh_ptr + size_t(r0) * size_t(ni),
                                             y_seg1 + size_t(r0) * size_t(sp.n1), ni, sp.n1, rc, s, false);
                }
            }
            md::df2_test_topk_2seg(y_buf.as(), sp.n0, y_seg1, sp.n1, sp.v_tail,
                                   rows, d_scratch.ptr, d_val.as(), d_tok.as<int32_t>(), s);
        };

        const double ms_t1 = time_median_ms([&] { run_tier(sp1); }, rows * 3 + 2);
        const double ms_t0 = time_median_ms([&] { run_tier(sp0); }, rows * 3 + 3);

        auto eff_gbps = [&](int n_vocab_eff, double ms) -> double {
            const double bytes = double(size_t(n_vocab_eff) * row_w_bytes) +
                                 double(size_t(rows) * size_t(ni) * sizeof(uint16_t)) +
                                 2.0 * double(size_t(rows) * size_t(n_vocab_eff) * sizeof(float));
            return (ms > 0.0) ? (bytes / (ms * 1e6)) : 0.0;
        };

        const double bw_full = eff_gbps(no_full, ms_full);
        const double bw_t1 = eff_gbps(sp1.n0 + sp1.n1, ms_t1);
        const double bw_t0 = eff_gbps(sp0.n0 + sp0.n1, ms_t0);
        const double sp_t1 = (ms_t1 > 0.0) ? ((ms_full / ms_t1 - 1.0) * 100.0) : 0.0;
        const double sp_t0 = (ms_t0 > 0.0) ? ((ms_full / ms_t0 - 1.0) * 100.0) : 0.0;

        std::printf("%4d | %6.3f ms (%5.0f) | %6.3f ms (%5.0f, %+6.1f%%) | %6.3f ms (%5.0f, %+6.1f%%)\n",
                    rows, ms_full, bw_full, ms_t1, bw_t1, sp_t1, ms_t0, bw_t0, sp_t0);
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) {
            do_bench = true;
        } else if (std::strcmp(argv[i], "--bench-only") == 0) {
            do_bench = true;
            bench_only = true;
        }
    }

    if (!bench_only) {
        test_policy_and_state_machine();
        test_drafter_slice_lifecycle();
    }

    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    if (!bench_only) {
        test_topk_2seg_parity(s);
    }

    const int ni = 2048;
    const int no_full = md::kDf2SliceQwen4Vocab;
    const int max_rows = 256;
    const size_t w_bytes = size_t(no_full) * size_t(ni / 256) * 210ULL;

    Buffer dw_n8(w_bytes);
    fill_synthetic_q6k_weights(dw_n8.ptr, ni, no_full);
    p::repack_q6_k_to_n8_inplace_gpu(dw_n8.ptr, ni, no_full, s);

    std::vector<uint16_t> h_xh(size_t(max_rows) * size_t(ni));
    uint64_t rng = 0xdeadbeefcafebabeULL;
    for (size_t i = 0; i < h_xh.size(); ++i) {
        const float xf = float(int32_t(splitmix64(rng) & 0x3fffu) - 8192) * 1e-4f;
        h_xh[i] = strata::quant::fp32_to_fp16(xf);
    }
    Buffer dx_h(h_xh.size() * sizeof(uint16_t));
    dx_h.put(h_xh.data(), h_xh.size() * sizeof(uint16_t));
    ck(g::stream_synchronize(s));

    if (!bench_only) {
        test_q6k_n8_2seg_gemm_and_topk_parity(s, dw_n8, dx_h, ni, no_full);
    }
    if (do_bench) {
        run_cold_slc_benchmark(s, dw_n8, dx_h, ni, no_full);
    }
    if (!bench_only) {
        test_q6k_n16_2seg_gemm_and_topk_parity(s, dw_n8, dx_h, ni, no_full);
    }

    ck(g::stream_destroy(s));

    if (g_fail != 0) {
        std::fprintf(stderr, "poly_df2_head_slice_parity: FAIL (%d checks failed)\n", g_fail);
        return 1;
    }
    std::printf("poly_df2_head_slice_parity: PASS\n");
    return 0;
}
