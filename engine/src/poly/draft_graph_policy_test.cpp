// No GPU or model required: strict opt-in parsing, bell pre-arm truth table, and DraftGraphKey ordering/mismatch.
#include "draft_graph_policy.hpp"

#include <cstdio>
#include <map>

using namespace strata::poly;

int main() {
    int bad = 0;
    const auto check = [&](bool ok, const char* why) {
        if (!ok) {
            std::fprintf(stderr, "FAIL: %s\n", why);
            ++bad;
        }
    };

    // 1. Strict opt-in flag parsing ("1" only).
    check(draft_graph_flag_on("1"), "literal '1' enables flag");
    const char* disabled[] = {nullptr, "", "0", "2", "true", "TRUE", "yes", "01", "10", " 1", "1 ", "1suffix"};
    for (const char* s : disabled)
        check(!draft_graph_flag_on(s), "unset, 0, and non-literal values must stay OFF");

    // 2. should_prearm_bell_card() complete fail-closed truth table (independent of STRATA_POLY_FULL_GRAPH).
    BellPrearmInputs ok_bp{};
    ok_bp.bell_prearm_flag = true;
    ok_bp.card = true;
    ok_bp.replay = true;
    ok_bp.bell = true;
    ok_bp.card_route_supported = true;
    ok_bp.dump = false;
    ok_bp.cuda_or_hip = true;
    ok_bp.has_slots = true;
    ok_bp.has_zslots = true;
    ok_bp.has_bell = true;
    ok_bp.bell_chunk_ready = true;
    ok_bp.bell_defer_ready = true;
    ok_bp.has_route_filter = false;
    check(should_prearm_bell_card(ok_bp), "all valid CUDA/HIP bell pre-arm inputs pass");

    {
        BellPrearmInputs b = ok_bp; b.bell_prearm_flag = false;
        check(!should_prearm_bell_card(b), "default-OFF when STRATA_POLY_BELL_PREARM unset/0");
    }
    {
        BellPrearmInputs b = ok_bp; b.card = false;
        check(!should_prearm_bell_card(b), "blocked when card_moe(n) did not succeed");
    }
    {
        BellPrearmInputs b = ok_bp; b.replay = false;
        check(!should_prearm_bell_card(b), "blocked when replay is false");
    }
    {
        BellPrearmInputs b = ok_bp; b.bell = false;
        check(!should_prearm_bell_card(b), "bell helper requires bell == true");
    }
    {
        BellPrearmInputs b = ok_bp; b.card_route_supported = false;
        check(!should_prearm_bell_card(b), "blocked when architecture does not guarantee card routing");
    }
    {
        BellPrearmInputs b = ok_bp; b.dump = true;
        check(!should_prearm_bell_card(b), "blocked when opt_.dump is true");
    }
    {
        BellPrearmInputs b = ok_bp; b.cuda_or_hip = false;
        check(!should_prearm_bell_card(b), "blocked on Metal/SYCL");
    }
    {
        BellPrearmInputs b = ok_bp; b.has_slots = false;
        check(!should_prearm_bell_card(b), "blocked when d_slots_/d_ids_/d_wts_ missing");
    }
    {
        BellPrearmInputs b = ok_bp; b.has_zslots = false;
        check(!should_prearm_bell_card(b), "blocked when d_zslots_ is null");
    }
    {
        BellPrearmInputs b = ok_bp; b.has_bell = false;
        check(!should_prearm_bell_card(b), "blocked when h_bell_/d_bell_seq_/ev_bell_ missing");
    }
    {
        BellPrearmInputs b = ok_bp; b.bell_chunk_ready = false;
        check(!should_prearm_bell_card(b), "blocked when dual-bell buffers are not ready");
    }
    {
        BellPrearmInputs b = ok_bp; b.bell_defer_ready = false;
        check(!should_prearm_bell_card(b), "blocked when deferred bell host buffers are not ready");
    }
    {
        BellPrearmInputs b = ok_bp; b.has_route_filter = true;
        check(!should_prearm_bell_card(b), "blocked when skip_weight > 0 or route_top > 0");
    }

    // 3. should_use_draft_graph() eligibility truth table.
    DraftGraphEligibility ok_dg{};
    ok_dg.draft_graph_flag = true;
    ok_dg.failed = false;
    ok_dg.cuda_or_hip = true;
    ok_dg.graphs_enabled = true;
    ok_dg.recording = false;
    ok_dg.dump = false;
    ok_dg.split = false;
    ok_dg.prompt_scratch = false;
    check(should_use_draft_graph(ok_dg), "all valid draft_graph inputs pass");

    { DraftGraphEligibility d = ok_dg; d.draft_graph_flag = false; check(!should_use_draft_graph(d), "draft_graph default-OFF"); }
    { DraftGraphEligibility d = ok_dg; d.failed = true; check(!should_use_draft_graph(d), "draft_graph stays off after failure"); }
    { DraftGraphEligibility d = ok_dg; d.cuda_or_hip = false; check(!should_use_draft_graph(d), "draft_graph disabled on Metal/SYCL"); }
    { DraftGraphEligibility d = ok_dg; d.graphs_enabled = false; check(!should_use_draft_graph(d), "draft_graph respects --no-graphs"); }
    { DraftGraphEligibility d = ok_dg; d.recording = true; check(!should_use_draft_graph(d), "draft_graph never nests capture"); }
    { DraftGraphEligibility d = ok_dg; d.dump = true; check(!should_use_draft_graph(d), "draft_graph disabled when dump"); }
    { DraftGraphEligibility d = ok_dg; d.split = true; check(!should_use_draft_graph(d), "draft_graph disabled when split_"); }
    { DraftGraphEligibility d = ok_dg; d.prompt_scratch = true; check(!should_use_draft_graph(d), "draft_graph disabled in prompt scratch layout"); }

    // 4. DraftHeadMode classification precedence (matches Qwen4::draft_step() exact order).
    check(classify_draft_head_mode(true, false, true, true) == kDraftHeadNone, "mtp_screen_active takes highest precedence");
    check(classify_draft_head_mode(false, true, true, true) == kDraftHeadNone, "head2 takes precedence over q4/curated");
    check(classify_draft_head_mode(false, false, true, true) == kDraftHeadQ4, "mtp_head_q4 takes precedence over curated");
    check(classify_draft_head_mode(false, false, false, true) == kDraftHeadCurated, "mtp_dvocab selects curated mode");
    check(classify_draft_head_mode(false, false, false, false) == kDraftHeadFull, "fallback selects full output head");

    // 5. DraftGraphKey equality, strict weak ordering, and single-field mismatch detection.
    DraftGraphKey base{};
    base.stage = kDraftStageTail;
    base.router_to_host = true;
    base.copy_router_to_host = true;
    base.fuse_sh_gate = true;
    base.moe_sum_later = false;
    base.has_dmtp = false;
    base.head_mode = kDraftHeadCurated;
    base.head_rows = 32768;
    base.curated_sub = false;
    base.output_scale_ne1 = false;
    base.hc = 4;
    base.own_ptr = 0x100000ULL;

    const DraftGraphKey copy = base;
    check(base == copy && !(base != copy), "identical DraftGraphKey compares equal");
    check(!(base < copy) && !(copy < base), "identical DraftGraphKey irreflexive under operator<");

    const auto check_differs = [&](const DraftGraphKey& other, const char* field) {
        check(base != other && !(base == other), field);
        check((base < other) != (other < base), field);
    };
    { DraftGraphKey k = base; k.stage = kDraftStagePreMoe; check_differs(k, "stage mismatch"); }
    { DraftGraphKey k = base; k.stage = kDraftStageShared; check_differs(k, "shared stage mismatch"); }
    { DraftGraphKey k = base; k.router_to_host = !k.router_to_host; check_differs(k, "router_to_host mismatch"); }
    { DraftGraphKey k = base; k.copy_router_to_host = !k.copy_router_to_host; check_differs(k, "copy_router_to_host mismatch"); }
    { DraftGraphKey k = base; k.fuse_sh_gate = !k.fuse_sh_gate; check_differs(k, "fuse_sh_gate mismatch"); }
    { DraftGraphKey k = base; k.moe_sum_later = !k.moe_sum_later; check_differs(k, "moe_sum_later mismatch"); }
    { DraftGraphKey k = base; k.has_dmtp = !k.has_dmtp; check_differs(k, "has_dmtp mismatch"); }
    { DraftGraphKey k = base; k.head_mode = kDraftHeadFull; check_differs(k, "head_mode mismatch"); }
    { DraftGraphKey k = base; k.head_rows = 65536; check_differs(k, "head_rows mismatch"); }
    { DraftGraphKey k = base; k.curated_sub = !k.curated_sub; check_differs(k, "curated_sub mismatch"); }
    { DraftGraphKey k = base; k.output_scale_ne1 = !k.output_scale_ne1; check_differs(k, "output_scale_ne1 mismatch"); }
    { DraftGraphKey k = base; k.hc = 2; check_differs(k, "hc mismatch"); }
    { DraftGraphKey k = base; k.own_ptr = 0x200000ULL; check_differs(k, "own_ptr (per-sequence hn_) mismatch"); }

    // 6. Verify DraftGraphKey works cleanly inside std::map across distinct stages & sequences.
    std::map<DraftGraphKey, int> m;
    DraftGraphKey k_pre{};
    k_pre.stage = kDraftStagePreMoe;
    k_pre.router_to_host = true;
    k_pre.copy_router_to_host = true;
    k_pre.hc = 4;
    DraftGraphKey k_sh{};
    k_sh.stage = kDraftStageShared;
    k_sh.fuse_sh_gate = true;
    k_sh.hc = 4;
    DraftGraphKey k_tail_seq0 = base;
    DraftGraphKey k_tail_seq1 = base;
    k_tail_seq1.own_ptr = 0x200000ULL;
    m[k_pre] = 1;
    m[k_sh] = 2;
    m[k_tail_seq0] = 3;
    m[k_tail_seq1] = 4;
    check(m.size() == 4, "all four distinct draft graph keys coexist in std::map");
    check(m[k_pre] == 1 && m[k_sh] == 2 && m[k_tail_seq0] == 3 && m[k_tail_seq1] == 4, "map lookup exact");

    std::printf("poly_draft_graph_policy_test: %s\n", bad ? "FAIL" : "PASS");
    return bad ? 1 : 0;
}
