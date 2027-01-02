// src/poly/suffix_tree_test.cpp - Standalone host unit tests for ContextSuffixAutomaton (suffix_tree.hpp).
#include "suffix_tree.hpp"

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

using strata::poly::ContextSuffixAutomaton;

int g_checks = 0;
int g_failed = 0;

void check(bool cond, const char* msg) {
    ++g_checks;
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

struct ProposeResult {
    int k1 = 0;
    int match1 = 0;
    std::array<int32_t, 32> out1{};
    int k2 = 0;
    int match2 = 0;
    std::array<int32_t, 32> out2{};
    int k_single = 0;
    int match_single = 0;
    std::array<int32_t, 32> out_single{};
};

ProposeResult query_sam(const ContextSuffixAutomaton& sam, int max_k = 16) {
    ProposeResult r{};
    r.k_single = sam.propose(max_k, r.out_single.data(), &r.match_single);
    r.k1 = sam.propose_two(max_k, r.out1.data(), r.match1, max_k, r.out2.data(), r.k2, r.match2);
    return r;
}

bool propose_equal(const ProposeResult& a, const ProposeResult& b) {
    if (a.k_single != b.k_single || a.match_single != b.match_single) return false;
    for (int i = 0; i < a.k_single; ++i) {
        if (a.out_single[static_cast<size_t>(i)] != b.out_single[static_cast<size_t>(i)]) return false;
    }
    if (a.k1 != b.k1 || a.match1 != b.match1 || a.k2 != b.k2 || a.match2 != b.match2) return false;
    for (int i = 0; i < a.k1; ++i) {
        if (a.out1[static_cast<size_t>(i)] != b.out1[static_cast<size_t>(i)]) return false;
    }
    for (int i = 0; i < a.k2; ++i) {
        if (a.out2[static_cast<size_t>(i)] != b.out2[static_cast<size_t>(i)]) return false;
    }
    return true;
}

ContextSuffixAutomaton build_fresh(const int32_t* seq, size_t n) {
    ContextSuffixAutomaton ref;
    if (seq && n > 0u) ref.feed(seq, static_cast<int>(n));
    return ref;
}

ContextSuffixAutomaton build_fresh_with_next(const int32_t* seq, size_t n, int32_t next_tok) {
    ContextSuffixAutomaton ref;
    if (seq && n > 0u) ref.feed(seq, static_cast<int>(n));
    ref.push(next_tok);
    return ref;
}

uint32_t next_lcg(uint32_t& state) {
    state = state * 1664525u + 1013904223u;
    return state;
}

// 1. Idempotent sync_to_with_next repeated calls (post_all_copy + next-round top-of-loop pattern).
void test_idempotent_sync_to_with_next() {
    std::vector<int32_t> held;
    // Construct two earlier occurrences of motif {10, 11, 12, 13, 14} with distinct continuations
    // so both propose() and propose_two() return non-empty proposals.
    const std::vector<int32_t> motif = {10, 11, 12, 13, 14};
    held.insert(held.end(), motif.begin(), motif.end());
    held.insert(held.end(), {201, 202, 203, 204, 205});
    uint32_t rng = 12345u;
    for (int i = 0; i < 200; ++i) held.push_back(1000 + static_cast<int32_t>(next_lcg(rng) % 500u));
    held.insert(held.end(), motif.begin(), motif.end());
    held.insert(held.end(), {301, 302, 303, 304, 305});
    for (int i = 0; i < 200; ++i) held.push_back(2000 + static_cast<int32_t>(next_lcg(rng) % 500u));
    // End with first 4 tokens of motif in held, and 5th token as next_tok.
    held.insert(held.end(), {10, 11, 12, 13});
    const int32_t next_tok = 14;

    ContextSuffixAutomaton sam;
    sam.sync_to_with_next(held.data(), static_cast<int>(held.size()), next_tok);
    check(sam.rebuild_count() == 0u, "idempotent: initial sync has 0 rebuilds");
    check(!sam.truncated(), "idempotent: short sequence not truncated");
    check(sam.logical_size() == static_cast<int64_t>(held.size() + 1u), "idempotent: logical_size exact");
    check(sam.size() == static_cast<int64_t>(held.size() + 1u), "idempotent: size exact");

    const ContextSuffixAutomaton ref = build_fresh_with_next(held.data(), held.size(), next_tok);
    const ProposeResult ref_res = query_sam(ref);
    check(ref_res.k_single >= 5 && ref_res.match_single == 5 && ref_res.out_single[0] == 301,
          "idempotent: reference primary proposal non-empty and freshest");
    check(ref_res.k2 >= 5 && ref_res.out2[0] == 201, "idempotent: reference secondary proposal non-empty");

    for (int rep = 0; rep < 10; ++rep) {
        sam.sync_to_with_next(held.data(), static_cast<int>(held.size()), next_tok);
        check(sam.rebuild_count() == 0u, "idempotent: repeated call causes 0 rebuilds");
        check(sam.logical_size() == static_cast<int64_t>(held.size() + 1u),
              "idempotent: repeated call preserves logical_size");
        check(propose_equal(query_sam(sam), ref_res), "idempotent: bit-exact propose/propose_two parity");
    }

    // Also verify propose_after parity.
    const std::array<int32_t, 2> draft = {301, 302};
    std::array<int32_t, 8> pa_sam{}, pa_ref{};
    int pm_sam = 0, pm_ref = 0;
    const int pk_sam = sam.propose_after(draft.data(), 2, 8, pa_sam.data(), &pm_sam);
    const int pk_ref = ref.propose_after(draft.data(), 2, 8, pa_ref.data(), &pm_ref);
    check(pk_sam == pk_ref && pm_sam == pm_ref && pk_sam >= 3 &&
              std::memcmp(pa_sam.data(), pa_ref.data(), static_cast<size_t>(pk_sam) * sizeof(int32_t)) == 0,
          "idempotent: propose_after bit-exact parity");
}

// 2. Multi-step incremental forward advance (delta = 0, 1, 2, 5 accepted tokens per round).
void test_incremental_forward_advance() {
    std::vector<int32_t> held;
    // Populate prompt with repeated code-like motifs having primary & secondary continuations.
    const std::vector<int32_t> block_a = {50, 51, 52, 53, 54, 55, 56, 57, 58, 59};
    const std::vector<int32_t> block_b = {50, 51, 52, 53, 54, 65, 66, 67, 68, 69};
    held.insert(held.end(), block_a.begin(), block_a.end());
    held.insert(held.end(), {900, 901, 902, 903});
    held.insert(held.end(), block_b.begin(), block_b.end());
    held.insert(held.end(), {910, 911, 912, 913});
    held.insert(held.end(), block_a.begin(), block_a.end());
    held.insert(held.end(), {920, 921, 922, 923});

    // Future stream to draw accepted tokens from, re-triggering motifs repeatedly.
    const std::vector<int32_t> future = {
        50, 51, 52, 53, 54, 55, 56, 57, 920, 921,
        50, 51, 52, 53, 54, 65, 66, 67, 910, 911,
        50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
        900, 901, 902, 903, 50, 51, 52, 53, 54, 70,
    };
    const std::vector<int> deltas = {0, 1, 2, 5, 0, 1, 5, 2, 1, 0, 2, 5, 1, 0, 5, 1, 2};

    size_t cursor = 0u;
    int32_t next_tok = future[cursor++];

    ContextSuffixAutomaton sam;
    sam.sync_to_with_next(held.data(), static_cast<int>(held.size()), next_tok);

    int nonempty_propose = 0;
    int nonempty_propose_two = 0;
    bool all_parity = true;

    for (int delta : deltas) {
        if (delta > 0) {
            held.push_back(next_tok);
            for (int k = 1; k < delta; ++k) {
                held.push_back(future[cursor++ % future.size()]);
            }
            next_tok = future[cursor++ % future.size()];
        }

        // First sync (advance or delta=0 repeat) + immediate post_all_copy-style repeat.
        sam.sync_to_with_next(held.data(), static_cast<int>(held.size()), next_tok);
        sam.sync_to_with_next(held.data(), static_cast<int>(held.size()), next_tok);

        const ContextSuffixAutomaton ref = build_fresh_with_next(held.data(), held.size(), next_tok);
        const ProposeResult r_sam = query_sam(sam);
        const ProposeResult r_ref = query_sam(ref);

        if (sam.logical_size() != static_cast<int64_t>(held.size() + 1u) || !propose_equal(r_sam, r_ref)) {
            all_parity = false;
        }
        if (r_sam.k_single > 0) ++nonempty_propose;
        if (r_sam.k2 > 0) ++nonempty_propose_two;
    }

    check(sam.rebuild_count() == 0u, "forward_advance: 0 rebuilds across delta={0,1,2,5}");
    check(all_parity, "forward_advance: exact propose/propose_two parity on every step");
    check(nonempty_propose > 0, "forward_advance: exercised non-empty propose() matches");
    check(nonempty_propose_two > 0, "forward_advance: exercised non-empty propose_two() secondary matches");
}

// 3. Long-context recall & truncation:
//    (3a) Fresh 200K (<= kFreshFeedMax = 262,142) preserves full recall at offset 10,000 with 0 rebuilds.
//    (3b) Truly truncated 270K (> kFreshFeedMax) -> 270,200 keeps trailing kKeepTail with 0 rebuilds across 200 steps.
void test_truncated_long_context() {
    // 3a: Fresh 200K retains all 200,000 tokens (base_offset_ == 0) and advances 100 steps with 0 rebuilds.
    {
        constexpr size_t kN200 = 200000u;
        constexpr size_t kSteps200 = 100u;
        constexpr size_t kEarlyOff = 10000u;
        std::vector<int32_t> seq(kN200 + kSteps200 + 2u);
        uint32_t rng = 0x20000001u;
        for (size_t i = 0; i < seq.size(); ++i) {
            seq[i] = static_cast<int32_t>(next_lcg(rng) % 65536u);
        }

        const std::array<int32_t, 8> early_motif1 = {71001, 71002, 71003, 71004, 71005, 71006, 71007, 71008};
        const std::array<int32_t, 4> early_cont1 = {81001, 81002, 81003, 81004};
        const std::array<int32_t, 8> early_motif2 = {72001, 72002, 72003, 72004, 72005, 72006, 72007, 72008};
        const std::array<int32_t, 4> early_cont2 = {82001, 82002, 82003, 82004};
        for (size_t i = 0; i < early_motif1.size(); ++i) seq[kEarlyOff + i] = early_motif1[i];
        for (size_t i = 0; i < early_cont1.size(); ++i) seq[kEarlyOff + early_motif1.size() + i] = early_cont1[i];
        for (size_t i = 0; i < early_motif2.size(); ++i) seq[kEarlyOff + 500u + i] = early_motif2[i];
        for (size_t i = 0; i < early_cont2.size(); ++i) {
            seq[kEarlyOff + 500u + early_motif2.size() + i] = early_cont2[i];
        }
        // Plant motif1 ending at kN200 (index 199,999) and distinct motif2 ending at kN200 + kSteps200 (200,099)
        // so both checkpoints uniquely recall the early offset ~10,000 tokens.
        for (size_t i = 0; i < early_motif1.size(); ++i) seq[kN200 - early_motif1.size() + i] = early_motif1[i];
        for (size_t i = 0; i < early_motif2.size(); ++i) {
            seq[kN200 + kSteps200 - early_motif2.size() + i] = early_motif2[i];
        }

        // sync_to at 200K -> 200,100
        ContextSuffixAutomaton sam_st;
        sam_st.sync_to(seq.data(), static_cast<int>(kN200));
        check(sam_st.rebuild_count() == 0u && !sam_st.truncated() &&
                  sam_st.size() == static_cast<int64_t>(kN200) &&
                  sam_st.logical_size() == static_cast<int64_t>(kN200),
              "fresh_200k sync_to: preserves all 200,000 tokens without truncation or rebuild");
        const ContextSuffixAutomaton ref_200 = build_fresh(seq.data(), kN200);
        const ProposeResult r_init = query_sam(sam_st, 4);
        check(r_init.k_single == 4 && r_init.match_single == 8 &&
                  r_init.out_single[0] == early_cont1[0] && r_init.out_single[3] == early_cont1[3] &&
                  propose_equal(r_init, query_sam(ref_200, 4)),
              "fresh_200k sync_to: recalls early motif at offset 10,000 identically to fresh feed()");

        bool st_ok = true;
        for (size_t step = 1u; step <= kSteps200; ++step) {
            const size_t n = kN200 + step;
            sam_st.sync_to(seq.data(), static_cast<int>(n));
            sam_st.sync_to(seq.data(), static_cast<int>(n));
            if (sam_st.logical_size() != static_cast<int64_t>(n) || sam_st.size() != static_cast<int64_t>(n)) {
                st_ok = false;
            }
        }
        const ContextSuffixAutomaton ref_200_end = build_fresh(seq.data(), kN200 + kSteps200);
        const ProposeResult r_end = query_sam(sam_st, 4);
        check(st_ok && sam_st.rebuild_count() == 0u && !sam_st.truncated(),
              "fresh_200k sync_to: 0 rebuilds and untruncated across 100 incremental steps");
        check(r_end.k_single == 4 && r_end.match_single == 8 &&
                  r_end.out_single[0] == early_cont2[0] && r_end.out_single[3] == early_cont2[3] &&
                  propose_equal(r_end, query_sam(ref_200_end, 4)),
              "fresh_200k sync_to: still recalls offset 10,500 after 100 steps with exact feed() parity");

        // sync_to_with_next at 200K (n = 199,999, next = seq[199,999]) -> 200,100
        ContextSuffixAutomaton sam_nx;
        sam_nx.sync_to_with_next(seq.data(), static_cast<int>(kN200 - 1u), seq[kN200 - 1u]);
        check(sam_nx.rebuild_count() == 0u && !sam_nx.truncated() &&
                  sam_nx.size() == static_cast<int64_t>(kN200) &&
                  sam_nx.logical_size() == static_cast<int64_t>(kN200),
              "fresh_200k sync_to_with_next: preserves all 200,000 tokens without truncation or rebuild");
        check(propose_equal(query_sam(sam_nx, 4), query_sam(ref_200, 4)),
              "fresh_200k sync_to_with_next: initial recall at offset 10,000 matches fresh feed()");

        bool nx_ok = true;
        for (size_t step = 0u; step <= kSteps200; ++step) {
            const size_t n = (kN200 - 1u) + step;
            sam_nx.sync_to_with_next(seq.data(), static_cast<int>(n), seq[n]);
            sam_nx.sync_to_with_next(seq.data(), static_cast<int>(n), seq[n]);
            if (sam_nx.logical_size() != static_cast<int64_t>(n + 1u) ||
                sam_nx.size() != static_cast<int64_t>(n + 1u)) {
                nx_ok = false;
            }
        }
        const ProposeResult r_nx_end = query_sam(sam_nx, 4);
        check(nx_ok && sam_nx.rebuild_count() == 0u && !sam_nx.truncated(),
              "fresh_200k sync_to_with_next: 0 rebuilds and untruncated across 100 incremental steps");
        check(r_nx_end.k_single == 4 && r_nx_end.match_single == 8 &&
                  r_nx_end.out_single[0] == early_cont2[0] && r_nx_end.out_single[3] == early_cont2[3] &&
                  propose_equal(r_nx_end, query_sam(ref_200_end, 4)),
              "fresh_200k sync_to_with_next: recalls offset 10,500 after 100 steps with exact feed() parity");
    }

    // 3b: Truly truncated 270K (> kFreshFeedMax = 262,142) -> 270,200.
    {
        constexpr size_t kStartN = 270000u;
        constexpr size_t kSteps = 200u;
        constexpr size_t kTotalLen = kStartN + kSteps + 4u;

        std::vector<int32_t> seq(kTotalLen);
        uint32_t rng = 0x9e3779b9u;
        for (size_t i = 0; i < kTotalLen; ++i) {
            seq[i] = static_cast<int32_t>(next_lcg(rng) % 65536u);
        }

        // Plant a unique motif + continuation well inside the retained tail (> 270200 - 131072 = 139128).
        const std::array<int32_t, 8> motif = {77001, 77002, 77003, 77004, 77005, 77006, 77007, 77008};
        const std::array<int32_t, 4> cont = {88001, 88002, 88003, 88004};
        constexpr size_t kPlantAt = 260000u;
        for (size_t i = 0; i < motif.size(); ++i) seq[kPlantAt + i] = motif[i];
        for (size_t i = 0; i < cont.size(); ++i) seq[kPlantAt + motif.size() + i] = cont[i];
        for (size_t i = 0; i < motif.size(); ++i) seq[kStartN + kSteps - motif.size() + i] = motif[i];

        const std::array<int32_t, 8> motif2 = {79001, 79002, 79003, 79004, 79005, 79006, 79007, 79008};
        const std::array<int32_t, 4> cont2 = {89001, 89002, 89003, 89004};
        constexpr size_t kPlant2At = 261000u;
        for (size_t i = 0; i < motif2.size(); ++i) seq[kPlant2At + i] = motif2[i];
        for (size_t i = 0; i < cont2.size(); ++i) seq[kPlant2At + motif2.size() + i] = cont2[i];
        std::vector<int32_t> seq_next = seq;
        for (size_t i = 0; i < motif2.size(); ++i) seq_next[kStartN + kSteps + 1u - motif2.size() + i] = motif2[i];

        // sync_to across 270,000 -> 270,200 exercising both delta=1 and delta>1 (1, 2, 5, 3) + idempotent repeats.
        {
            ContextSuffixAutomaton sam;
            sam.sync_to(seq.data(), static_cast<int>(kStartN));
            check(sam.rebuild_count() == 0u && sam.truncated(),
                  "truncated_270k sync_to: initial build truncated with 0 rebuilds");
            check(sam.logical_size() == static_cast<int64_t>(kStartN), "truncated_270k sync_to: initial logical_size");
            check(sam.size() == static_cast<int64_t>(ContextSuffixAutomaton::kKeepTail),
                  "truncated_270k sync_to: initial retained size == kKeepTail");

            const std::array<size_t, 4> step_pattern = {1u, 2u, 5u, 3u};
            size_t cur = kStartN;
            size_t pat_i = 0u;
            bool logical_ok = true;
            while (cur < kStartN + kSteps) {
                const size_t adv = std::min(step_pattern[pat_i++ % step_pattern.size()], (kStartN + kSteps) - cur);
                cur += adv;
                sam.sync_to(seq.data(), static_cast<int>(cur));
                sam.sync_to(seq.data(), static_cast<int>(cur));
                if (sam.logical_size() != static_cast<int64_t>(cur)) logical_ok = false;
            }
            check(logical_ok && sam.rebuild_count() == 0u && sam.truncated(),
                  "truncated_270k sync_to: 0 rebuilds and exact logical_size across delta=1 & delta>1 to 270,200");

            const size_t base = kStartN - ContextSuffixAutomaton::kKeepTail;
            const ContextSuffixAutomaton ref_exact = build_fresh(seq.data() + base, (kStartN + kSteps) - base);
            ContextSuffixAutomaton ref_direct;
            ref_direct.sync_to(seq.data(), static_cast<int>(kStartN + kSteps));

            const ProposeResult r_sam = query_sam(sam, 4);
            const ProposeResult r_exact = query_sam(ref_exact, 4);
            const ProposeResult r_direct = query_sam(ref_direct, 4);
            check(r_sam.k_single == 4 && r_sam.match_single == 8 &&
                      r_sam.out_single[0] == cont[0] && r_sam.out_single[3] == cont[3],
                  "truncated_270k sync_to: proposes expected continuation inside retained tail");
            check(propose_equal(r_sam, r_exact), "truncated_270k sync_to: exact parity with retained-slice fresh SAM");
            check(propose_equal(r_sam, r_direct), "truncated_270k sync_to: exact parity with direct fresh sync_to");
        }

        // sync_to_with_next across 270,000 -> 270,200 (idempotent repeat at every step).
        {
            ContextSuffixAutomaton sam;
            sam.sync_to_with_next(seq_next.data(), static_cast<int>(kStartN), seq_next[kStartN]);
            check(sam.rebuild_count() == 0u && sam.truncated(),
                  "truncated_270k sync_to_with_next: initial build truncated with 0 rebuilds");
            check(sam.logical_size() == static_cast<int64_t>(kStartN + 1u),
                  "truncated_270k sync_to_with_next: initial logical_size");
            check(sam.size() == static_cast<int64_t>(ContextSuffixAutomaton::kKeepTail),
                  "truncated_270k sync_to_with_next: initial retained size == kKeepTail");

            bool logical_ok = true;
            for (size_t step = 0u; step <= kSteps; ++step) {
                const size_t n = kStartN + step;
                sam.sync_to_with_next(seq_next.data(), static_cast<int>(n), seq_next[n]);
                sam.sync_to_with_next(seq_next.data(), static_cast<int>(n), seq_next[n]);
                if (sam.logical_size() != static_cast<int64_t>(n + 1u)) logical_ok = false;
            }
            check(logical_ok && sam.rebuild_count() == 0u && sam.truncated(),
                  "truncated_270k sync_to_with_next: 0 rebuilds and exact logical_size across 200 truncated steps");

            const size_t base = (kStartN + 1u) - ContextSuffixAutomaton::kKeepTail;
            const ContextSuffixAutomaton ref_exact =
                build_fresh(seq_next.data() + base, (kStartN + kSteps + 1u) - base);
            ContextSuffixAutomaton ref_direct;
            ref_direct.sync_to_with_next(seq_next.data(), static_cast<int>(kStartN + kSteps),
                                         seq_next[kStartN + kSteps]);

            const ProposeResult r_sam = query_sam(sam, 4);
            const ProposeResult r_exact = query_sam(ref_exact, 4);
            const ProposeResult r_direct = query_sam(ref_direct, 4);
            check(r_sam.k_single == 4 && r_sam.match_single == 8 &&
                      r_sam.out_single[0] == cont2[0] && r_sam.out_single[3] == cont2[3],
                  "truncated_270k sync_to_with_next: proposes expected continuation inside retained tail");
            check(propose_equal(r_sam, r_exact),
                  "truncated_270k sync_to_with_next: exact parity with retained-slice fresh SAM");
            check(propose_equal(r_sam, r_direct),
                  "truncated_270k sync_to_with_next: exact parity with direct fresh sync_to_with_next");
        }
    }
}

// 4. Sliding compaction boundary (push past kMaxStates = 524,288 states), including a second slide
//    triggered mid-feed() inside sync_to_with_next Case 2 while base_offset_ > 0.
void test_sliding_compaction_boundary() {
    ContextSuffixAutomaton sam;
    std::vector<int32_t> stream;
    stream.reserve(700000u);

    uint32_t rng = 0x13579bdfu;
    bool slid = false;
    // Push pseudo-random tokens over alphabet 64 (~1.6-1.8 states/token) until push() triggers first slide.
    for (size_t i = 0; i < 550000u; ++i) {
        const int32_t tok = static_cast<int32_t>(next_lcg(rng) % 64u);
        stream.push_back(tok);
        sam.push(tok);
        if (sam.rebuild_count() > 0u) {
            slid = true;
            break;
        }
    }

    check(slid, "sliding_compaction: crossed kMaxStates boundary and triggered first slide");
    check(sam.rebuild_count() == 1u && sam.truncated(), "sliding_compaction: exactly 1 rebuild and truncated on slide");
    check(sam.logical_size() == static_cast<int64_t>(stream.size()),
          "sliding_compaction: logical_size exact immediately after first slide");
    check(sam.size() == static_cast<int64_t>(ContextSuffixAutomaton::kKeepTail + 1u),
          "sliding_compaction: retained size == kKeepTail + 1 immediately after first slide");

    const size_t first_base = static_cast<size_t>(sam.logical_size() - sam.size());
    check(first_base > 0u, "sliding_compaction: first_base > 0 after first slide");

    // Verify immediate idempotent sync_to_with_next right after slide causes 0 rebuilds.
    sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
    check(sam.rebuild_count() == 1u, "sliding_compaction: idempotent sync_to_with_next right after slide -> 0 rebuilds");

    // Pick a distinctive 10-token motif + 4-token continuation already inside the retained tail,
    // then advance 50 steps via sync_to_with_next (both +1 and +3 jumps, with idempotent repeats).
    const size_t slide_len = stream.size();
    const size_t motif_pos = slide_len - 500u;
    std::vector<int32_t> motif(stream.begin() + static_cast<std::ptrdiff_t>(motif_pos),
                               stream.begin() + static_cast<std::ptrdiff_t>(motif_pos + 10u));
    std::vector<int32_t> expected_cont(stream.begin() + static_cast<std::ptrdiff_t>(motif_pos + 10u),
                                       stream.begin() + static_cast<std::ptrdiff_t>(motif_pos + 14u));

    bool post_logical_ok = true;
    for (int step = 0; step < 40; ++step) {
        const int advance = (step % 5 == 0) ? 3 : 1;
        for (int a = 0; a < advance; ++a) {
            stream.push_back(10000 + static_cast<int32_t>(next_lcg(rng) % 5000u));
        }
        sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
        sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
        if (sam.logical_size() != static_cast<int64_t>(stream.size())) post_logical_ok = false;
    }

    for (int32_t tk : motif) {
        stream.push_back(tk);
        sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
        sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
        if (sam.logical_size() != static_cast<int64_t>(stream.size())) post_logical_ok = false;
    }

    check(post_logical_ok, "sliding_compaction: logical_size exact across 50 post-slide sync_to_with_next steps");
    check(sam.rebuild_count() == 1u, "sliding_compaction: 0 additional rebuilds after first slide");

    const size_t base1 = static_cast<size_t>(sam.logical_size() - sam.size());
    const ContextSuffixAutomaton ref_slice1 = build_fresh(stream.data() + base1, static_cast<size_t>(sam.size()));
    const ProposeResult r_sam1 = query_sam(sam, 4);
    const ProposeResult r_ref1 = query_sam(ref_slice1, 4);
    check(r_sam1.k_single == 4 && r_sam1.match_single >= 10 &&
              r_sam1.out_single[0] == expected_cont[0] && r_sam1.out_single[3] == expected_cont[3],
          "sliding_compaction: propose() recovers motif continuation inside retained tail");
    check(propose_equal(r_sam1, r_ref1), "sliding_compaction: exact parity with fresh SAM on retained slice");

    // Second slide: trigger compaction mid-feed() inside sync_to_with_next Case 2 while base_offset_ > 0,
    // proving old_base + dropped accumulates accurately across multi-slide lifetimes.
    bool slid_second = false;
    constexpr size_t kChunk = 2048u;
    for (int batch = 0; batch < 250; ++batch) {
        for (size_t i = 0; i < kChunk; ++i) {
            stream.push_back(static_cast<int32_t>(next_lcg(rng) % 64u));
        }
        sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
        if (sam.rebuild_count() >= 2u) {
            slid_second = true;
            break;
        }
    }
    check(slid_second && sam.rebuild_count() == 2u,
          "sliding_compaction_2nd: triggered second slide mid-feed() inside sync_to_with_next Case 2");
    check(sam.logical_size() == static_cast<int64_t>(stream.size()),
          "sliding_compaction_2nd: logical_size exact after mid-feed() slide with old_base > 0");
    const size_t second_base = static_cast<size_t>(sam.logical_size() - sam.size());
    check(second_base > first_base,
          "sliding_compaction_2nd: base_offset_ accumulated strictly past first_base (old_base + dropped)");

    // Idempotent repeat + 20 post-2nd-slide steps ending on a motif inside the new retained window must
    // incur 0 additional rebuilds (would fail memcmp and rebuild if old_base + dropped were off by even 1!).
    sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
    const size_t motif2_pos = stream.size() - 600u;
    std::vector<int32_t> motif2(stream.begin() + static_cast<std::ptrdiff_t>(motif2_pos),
                                stream.begin() + static_cast<std::ptrdiff_t>(motif2_pos + 10u));
    std::vector<int32_t> cont2(stream.begin() + static_cast<std::ptrdiff_t>(motif2_pos + 10u),
                               stream.begin() + static_cast<std::ptrdiff_t>(motif2_pos + 14u));
    bool post2_ok = true;
    for (int step = 0; step < 10; ++step) {
        stream.push_back(20000 + static_cast<int32_t>(next_lcg(rng) % 5000u));
        sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
        sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
        if (sam.logical_size() != static_cast<int64_t>(stream.size())) post2_ok = false;
    }
    for (int32_t tk : motif2) {
        stream.push_back(tk);
        sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
        sam.sync_to_with_next(stream.data(), static_cast<int>(stream.size() - 1u), stream.back());
        if (sam.logical_size() != static_cast<int64_t>(stream.size())) post2_ok = false;
    }
    check(post2_ok && sam.rebuild_count() == 2u,
          "sliding_compaction_2nd: 0 additional rebuilds across 20 post-2nd-slide sync_to_with_next steps");
    const ContextSuffixAutomaton ref_slice2 = build_fresh(stream.data() + second_base, static_cast<size_t>(sam.size()));
    const ProposeResult r_sam2 = query_sam(sam, 4);
    check(r_sam2.k_single == 4 && r_sam2.match_single >= 10 &&
              r_sam2.out_single[0] == cont2[0] && r_sam2.out_single[3] == cont2[3] &&
              propose_equal(r_sam2, query_sam(ref_slice2, 4)),
          "sliding_compaction_2nd: propose() matches retained slice after accumulated base_offset_");
}

// 5. Hostile / rollback / mutation / large-jump / boundary cases.
void test_hostile_rollback_and_mutations() {
    // 5a: n == 0 / seq == nullptr / n < 0 / (nullptr, +5) / shrinking from logical_size() > 1 to null.
    {
        ContextSuffixAutomaton sam;
        const int32_t dummy = 777;
        sam.sync_to_with_next(nullptr, 0, 42);
        check(sam.rebuild_count() == 0u && sam.logical_size() == 1 && sam.size() == 1,
              "null_n0: initial sync_to_with_next(nullptr, 0, 42)");

        sam.sync_to_with_next(nullptr, 0, 42);
        sam.sync_to_with_next(nullptr, 5, 42);
        sam.sync_to_with_next(&dummy, 0, 42);
        sam.sync_to_with_next(&dummy, -5, 42);
        check(sam.rebuild_count() == 0u && sam.logical_size() == 1 && sam.size() == 1,
              "null_n0: idempotent repeats with null/n<=0/(nullptr,+5) cause 0 rebuilds");

        // Changing next_tok must trigger rebuild and update stored token to 99.
        sam.sync_to_with_next(nullptr, 0, 99);
        check(sam.rebuild_count() == 1u && sam.logical_size() == 1 && sam.size() == 1,
              "null_n0: changed next_tok triggers rebuild");

        // Advance from {99} -> {99, 7}: hits Case 2 with 0 additional rebuilds ONLY if tokens_[0] == 99.
        const std::vector<int32_t> s1 = {99};
        sam.sync_to_with_next(s1.data(), 1, 7);
        check(sam.rebuild_count() == 1u && sam.logical_size() == 2,
              "null_n0: tokens_[0] updated to 99 (incremental advance incurs 0 rebuilds)");

        // Extend to {99, 7, 8, 99} + next=7 -> should propose {8, 99} with match_len == 2.
        const std::vector<int32_t> s2 = {99, 7, 8, 99};
        sam.sync_to_with_next(s2.data(), static_cast<int>(s2.size()), 7);
        check(sam.rebuild_count() == 1u && sam.logical_size() == 5,
              "null_n0: multi-token advance after rebuild incurs 0 rebuilds");
        int32_t out[4] = {};
        int mlen = 0;
        const int k = sam.propose(4, out, &mlen);
        check(k == 2 && mlen == 2 && out[0] == 8 && out[1] == 99 &&
                  propose_equal(query_sam(sam, 4), query_sam(build_fresh_with_next(s2.data(), s2.size(), 7), 4)),
              "null_n0: propose reflects updated first token 99");

        // Call sync_to_with_next(nullptr, 0, 42) from logical_size() > 1: must rebuild and shrink to {42}.
        sam.sync_to_with_next(nullptr, 0, 42);
        check(sam.rebuild_count() == 2u && sam.logical_size() == 1 && sam.size() == 1,
              "null_n0: sync_to_with_next(nullptr, 0, 42) from logical_size()>1 rebuilds to len 1");
        sam.sync_to_with_next(nullptr, 5, 42);
        check(sam.rebuild_count() == 2u && sam.logical_size() == 1 && sam.size() == 1,
              "null_n0: subsequent (nullptr, +5, 42) is idempotent with 0 rebuilds");

        // sync_to with null/n<=0 resets cleanly.
        sam.sync_to(nullptr, 0);
        check(sam.size() == 0 && sam.logical_size() == 0 && sam.rebuild_count() == 2u,
              "null_n0: sync_to(nullptr, 0) resets without counting as rebuild");
        sam.sync_to(s2.data(), 4);
        sam.sync_to(s2.data(), -1);
        check(sam.size() == 0 && sam.logical_size() == 0, "null_n0: sync_to(ptr, -1) resets cleanly");
    }

    // 5b: Same n with modified next_tok (think_budget / grammar override), both short and truly truncated (270K).
    {
        std::vector<int32_t> held = {1, 2, 3, 4, 100, 101, 102, 1, 2, 3, 5, 200, 201, 202, 9, 9, 1, 2, 3};
        ContextSuffixAutomaton sam;
        sam.sync_to_with_next(held.data(), static_cast<int>(held.size()), 4);
        check(sam.rebuild_count() == 0u, "override_next: initial sync 0 rebuilds");
        const ProposeResult r_a = query_sam(sam, 3);
        check(r_a.k_single == 3 && r_a.out_single[0] == 100, "override_next: next=4 proposes 100..");

        sam.sync_to_with_next(held.data(), static_cast<int>(held.size()), 5);
        check(sam.rebuild_count() == 1u && sam.logical_size() == static_cast<int64_t>(held.size() + 1u),
              "override_next: changed next_tok triggers rebuild");
        const ContextSuffixAutomaton ref_b = build_fresh_with_next(held.data(), held.size(), 5);
        const ProposeResult r_b = query_sam(sam, 3);
        check(r_b.k_single == 3 && r_b.out_single[0] == 200 && propose_equal(r_b, query_sam(ref_b, 3)),
              "override_next: changed next_tok switches proposal and matches fresh SAM");

        // Truly truncated override check (n = 270,000 > kFreshFeedMax).
        constexpr size_t kBigN = 270000u;
        std::vector<int32_t> big(kBigN);
        for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<int32_t>((i * 31u + 7u) % 4096u);
        const std::array<int32_t, 6> p_a = {5001, 5002, 5003, 5004, 6001, 6002};
        const std::array<int32_t, 6> p_b = {5001, 5002, 5003, 5005, 7001, 7002};
        for (size_t i = 0; i < p_a.size(); ++i) big[260000u + i] = p_a[i];
        for (size_t i = 0; i < p_b.size(); ++i) big[261000u + i] = p_b[i];
        big[kBigN - 3u] = 5001;
        big[kBigN - 2u] = 5002;
        big[kBigN - 1u] = 5003;

        ContextSuffixAutomaton big_sam;
        big_sam.sync_to_with_next(big.data(), static_cast<int>(big.size()), 5004);
        check(big_sam.rebuild_count() == 0u && big_sam.truncated(),
              "override_next_trunc: initial sync truncated with 0 rebuilds");
        big_sam.sync_to_with_next(big.data(), static_cast<int>(big.size()), 5005);
        check(big_sam.rebuild_count() == 1u && big_sam.truncated() &&
                  big_sam.logical_size() == static_cast<int64_t>(kBigN + 1u),
              "override_next_trunc: changed next_tok under truncation triggers rebuild");
        ContextSuffixAutomaton big_ref;
        big_ref.sync_to_with_next(big.data(), static_cast<int>(big.size()), 5005);
        const ProposeResult rb_sam = query_sam(big_sam, 2);
        check(rb_sam.k_single == 2 && rb_sam.out_single[0] == 7001 &&
                  propose_equal(rb_sam, query_sam(big_ref, 2)),
              "override_next_trunc: exact parity after truncated next_tok override");
    }

    // 5c: Mid-prefix mutation at base_offset_ + 17 while keeping last 64 tokens identical (zero false positive).
    {
        // Short (base_offset_ == 0):
        // Place 4-token motif {40001, 40002, 40003, 40004} at indices 13..16, followed by mutated token at index 17
        // and sentinel 41112 at index 18. Tail of seq_a/seq_b ends with {40001, 40002, 40003} (proposes 40004,
        // mutated_17, 41112), and seq_c appends 40004 so tail ends with {40001, 40002, 40003, 40004} (proposes
        // mutated_17, 41112) — guaranteeing non-vacuous propose() checks on BOTH Case 1 and Case 2!
        std::vector<int32_t> seq_a(256u);
        uint32_t rng = 0xabcdef01u;
        for (size_t i = 0; i < seq_a.size(); ++i) seq_a[i] = static_cast<int32_t>(next_lcg(rng) % 10000u);
        seq_a[13] = 40001;
        seq_a[14] = 40002;
        seq_a[15] = 40003;
        seq_a[16] = 40004;
        seq_a[17] = 41111;
        seq_a[18] = 41112;
        seq_a[253] = 40001;
        seq_a[254] = 40002;
        seq_a[255] = 40003;

        std::vector<int32_t> seq_b = seq_a;
        seq_b[17] = 42222;  // mutate at base_offset_ + 17 while keeping last 64 tokens bit-identical

        // Case 1 rejection (same length) with sync_to_with_next.
        ContextSuffixAutomaton sam;
        sam.sync_to_with_next(seq_a.data(), 255, seq_a[255]);
        check(sam.rebuild_count() == 0u, "mid_prefix_mut: initial sync 0 rebuilds");
        const ProposeResult ra = query_sam(sam, 3);
        check(ra.k_single == 3 && ra.out_single[0] == 40004 && ra.out_single[1] == 41111,
              "mid_prefix_mut: initial proposes {40004, seq_a[17], 41112}");

        sam.sync_to_with_next(seq_b.data(), 255, seq_b[255]);
        check(sam.rebuild_count() == 1u, "mid_prefix_mut: Case 1 detects mutation at idx 17 and rebuilds");
        const ContextSuffixAutomaton ref_b = build_fresh_with_next(seq_b.data(), 255u, seq_b[255]);
        const ProposeResult r_b = query_sam(sam, 3);
        check(r_b.k_single == 3 && r_b.out_single[0] == 40004 && r_b.out_single[1] == 42222 &&
                  propose_equal(r_b, query_sam(ref_b, 3)),
              "mid_prefix_mut: Case 1 rebuild matches fresh seq_b with non-empty proposal");

        // Case 2 rejection (forward advance +1 with mutation at idx 17; last 64 of seq_b identical, next=40004).
        std::vector<int32_t> seq_c = seq_b;
        seq_c[17] = 43333;
        seq_c.push_back(40004);
        sam.sync_to_with_next(seq_c.data(), 256, seq_c[256]);
        check(sam.rebuild_count() == 2u, "mid_prefix_mut: Case 2 detects mutation at idx 17 and rebuilds");
        const ContextSuffixAutomaton ref_c = build_fresh_with_next(seq_c.data(), 256u, seq_c[256]);
        const ProposeResult r_c = query_sam(sam, 2);
        check(r_c.k_single == 2 && r_c.match_single == 4 && r_c.out_single[0] == 43333 &&
                  r_c.out_single[1] == 41112 && propose_equal(r_c, query_sam(ref_c, 2)),
              "mid_prefix_mut: Case 2 rebuild non-vacuously proposes seq_c[17]=43333 and matches fresh seq_c");

        // sync_to rejection with mutation at idx 17.
        ContextSuffixAutomaton sam_st;
        sam_st.sync_to(seq_a.data(), 256);
        sam_st.sync_to(seq_b.data(), 256);
        const ProposeResult r_st = query_sam(sam_st, 3);
        check(sam_st.rebuild_count() == 1u && r_st.k_single == 3 && r_st.out_single[1] == 42222 &&
                  propose_equal(r_st, query_sam(build_fresh(seq_b.data(), 256u), 3)),
              "mid_prefix_mut: sync_to detects mutation at idx 17 and matches fresh seq_b");

        // Truly truncated (base_offset_ > 0, n = 270,000 > kFreshFeedMax): mutate at base_offset_ + 17.
        constexpr size_t kN = 270000u;
        constexpr size_t kBaseNext = (kN + 1u) - ContextSuffixAutomaton::kKeepTail;
        std::vector<int32_t> t_a(kN + 2u);
        for (size_t i = 0; i < t_a.size(); ++i) t_a[i] = static_cast<int32_t>(next_lcg(rng) % 30000u);
        t_a[kBaseNext + 13u] = 61001;
        t_a[kBaseNext + 14u] = 61002;
        t_a[kBaseNext + 15u] = 61003;
        t_a[kBaseNext + 16u] = 61004;
        t_a[kBaseNext + 17u] = 62111;
        t_a[kBaseNext + 18u] = 62112;
        t_a[kN - 2u] = 61001;
        t_a[kN - 1u] = 61002;
        t_a[kN] = 61003;

        std::vector<int32_t> t_b = t_a;
        t_b[kBaseNext + 17u] = 63222;  // mutate at base_offset_ + 17 while keeping last 64 identical

        ContextSuffixAutomaton tsam;
        tsam.sync_to_with_next(t_a.data(), static_cast<int>(kN), t_a[kN]);
        const ProposeResult tra = query_sam(tsam, 3);
        check(tsam.rebuild_count() == 0u && tsam.truncated() && tra.k_single == 3 &&
                  tra.out_single[0] == 61004 && tra.out_single[1] == 62111,
              "mid_prefix_mut_trunc: initial truncated sync proposes {61004, t_a[base+17], 62112}");

        tsam.sync_to_with_next(t_b.data(), static_cast<int>(kN), t_b[kN]);
        check(tsam.rebuild_count() == 1u && tsam.truncated(),
              "mid_prefix_mut_trunc: Case 1 detects mutation at base_offset_+17 and rebuilds");
        ContextSuffixAutomaton tref_b;
        tref_b.sync_to_with_next(t_b.data(), static_cast<int>(kN), t_b[kN]);
        const ProposeResult tr_b = query_sam(tsam, 3);
        check(tr_b.k_single == 3 && tr_b.out_single[0] == 61004 && tr_b.out_single[1] == 63222 &&
                  propose_equal(tr_b, query_sam(tref_b, 3)),
              "mid_prefix_mut_trunc: Case 1 rebuild matches fresh t_b");

        // Case 2 forward advance (+1 with next=61004) + mutation at base_offset_ + 17 under truncation.
        std::vector<int32_t> t_c = t_b;
        t_c[kBaseNext + 17u] = 64333;
        t_c[kN + 1u] = 61004;
        tsam.sync_to_with_next(t_c.data(), static_cast<int>(kN + 1u), t_c[kN + 1u]);
        check(tsam.rebuild_count() == 2u && tsam.truncated(),
              "mid_prefix_mut_trunc: Case 2 detects mutation at base_offset_+17 and rebuilds");
        ContextSuffixAutomaton tref_c;
        tref_c.sync_to_with_next(t_c.data(), static_cast<int>(kN + 1u), t_c[kN + 1u]);
        const ProposeResult tr_c = query_sam(tsam, 2);
        check(tr_c.k_single == 2 && tr_c.match_single == 4 && tr_c.out_single[0] == 64333 &&
                  tr_c.out_single[1] == 62112 && propose_equal(tr_c, query_sam(tref_c, 2)),
              "mid_prefix_mut_trunc: Case 2 rebuild non-vacuously proposes t_c[base+17]=64333 and matches fresh t_c");

        // Truncated sync_to mutation at base_offset_ + 17.
        constexpr size_t kBaseSync = kN - ContextSuffixAutomaton::kKeepTail;
        std::vector<int32_t> ts_a = t_a;
        ts_a[kBaseSync + 14u] = 65001;
        ts_a[kBaseSync + 15u] = 65002;
        ts_a[kBaseSync + 16u] = 65003;
        ts_a[kBaseSync + 17u] = 65111;
        ts_a[kN - 3u] = 65001;
        ts_a[kN - 2u] = 65002;
        ts_a[kN - 1u] = 65003;
        std::vector<int32_t> ts_b = ts_a;
        ts_b[kBaseSync + 17u] = 65222;
        ContextSuffixAutomaton tsam_st;
        tsam_st.sync_to(ts_a.data(), static_cast<int>(kN));
        tsam_st.sync_to(ts_b.data(), static_cast<int>(kN));
        ContextSuffixAutomaton tref_st;
        tref_st.sync_to(ts_b.data(), static_cast<int>(kN));
        const ProposeResult tr_st = query_sam(tsam_st, 2);
        check(tsam_st.rebuild_count() == 1u && tsam_st.truncated() && tr_st.k_single >= 1 &&
                  tr_st.out_single[0] == 65222 && propose_equal(tr_st, query_sam(tref_st, 2)),
              "mid_prefix_mut_trunc: sync_to detects mutation at base_offset_+17 and matches fresh");
    }

    // 5d: Sequence rollback (n shrinks by 1 and by 50), short and truly truncated (270K).
    {
        std::vector<int32_t> seq(520u);
        uint32_t rng = 0x2468ace0u;
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = static_cast<int32_t>(next_lcg(rng) % 16u);

        ContextSuffixAutomaton sam;
        sam.sync_to_with_next(seq.data(), 500, seq[500]);
        check(sam.rebuild_count() == 0u && sam.logical_size() == 501, "rollback: initial sync len 501");

        sam.sync_to_with_next(seq.data(), 499, seq[499]);
        check(sam.rebuild_count() == 1u && sam.logical_size() == 500 &&
                  propose_equal(query_sam(sam), query_sam(build_fresh_with_next(seq.data(), 499u, seq[499]))),
              "rollback: shrink by 1 rebuilds with exact parity");

        sam.sync_to_with_next(seq.data(), 449, seq[449]);
        check(sam.rebuild_count() == 2u && sam.logical_size() == 450 &&
                  propose_equal(query_sam(sam), query_sam(build_fresh_with_next(seq.data(), 449u, seq[449]))),
              "rollback: shrink by 50 rebuilds with exact parity");

        ContextSuffixAutomaton sam_st;
        sam_st.sync_to(seq.data(), 500);
        sam_st.sync_to(seq.data(), 499);
        check(sam_st.rebuild_count() == 1u && sam_st.logical_size() == 499 &&
                  propose_equal(query_sam(sam_st), query_sam(build_fresh(seq.data(), 499u))),
              "rollback sync_to: shrink by 1 rebuilds with exact parity");
        sam_st.sync_to(seq.data(), 449);
        check(sam_st.rebuild_count() == 2u && sam_st.logical_size() == 449 &&
                  propose_equal(query_sam(sam_st), query_sam(build_fresh(seq.data(), 449u))),
              "rollback sync_to: shrink by 50 rebuilds with exact parity");

        // Truly truncated rollback: 270,000 -> 269,999 -> 269,949.
        constexpr size_t kBigN = 270000u;
        std::vector<int32_t> big(kBigN + 2u);
        for (size_t i = 0; i < big.size(); ++i) big[i] = static_cast<int32_t>(next_lcg(rng) % 16u);
        ContextSuffixAutomaton bsam;
        bsam.sync_to_with_next(big.data(), static_cast<int>(kBigN), big[kBigN]);
        check(bsam.truncated() && bsam.rebuild_count() == 0u, "rollback_trunc: initial 270K truncated");
        bsam.sync_to_with_next(big.data(), static_cast<int>(kBigN - 1u), big[kBigN - 1u]);
        ContextSuffixAutomaton bref1;
        bref1.sync_to_with_next(big.data(), static_cast<int>(kBigN - 1u), big[kBigN - 1u]);
        check(bsam.rebuild_count() == 1u && bsam.truncated() && bsam.logical_size() == static_cast<int64_t>(kBigN) &&
                  propose_equal(query_sam(bsam), query_sam(bref1)),
              "rollback_trunc: shrink by 1 rebuilds with exact parity");
        bsam.sync_to_with_next(big.data(), static_cast<int>(kBigN - 51u), big[kBigN - 51u]);
        ContextSuffixAutomaton bref2;
        bref2.sync_to_with_next(big.data(), static_cast<int>(kBigN - 51u), big[kBigN - 51u]);
        check(bsam.rebuild_count() == 2u && bsam.truncated() &&
                  bsam.logical_size() == static_cast<int64_t>(kBigN - 50u) &&
                  propose_equal(query_sam(bsam), query_sam(bref2)),
              "rollback_trunc: shrink by 50 rebuilds with exact parity");
    }

    // 5e: Incremental 1K -> 200K (0 rebuilds), large jump 1K -> 300K (1 rebuild), and exact Case 2 boundary
    //     delta == kKeepTail - 1 vs delta == kKeepTail from a truncated state.
    {
        constexpr size_t kInitN = 1000u;
        constexpr size_t kMid200K = 200000u;
        constexpr size_t kJump300K = 300000u;
        constexpr size_t kExtra = 20u;
        std::vector<int32_t> seq(kJump300K + kExtra + 2u);
        uint32_t rng = 0x55aa55aau;
        for (size_t i = 0; i < seq.size(); ++i) seq[i] = static_cast<int32_t>(next_lcg(rng) % 4096u);

        const std::array<int32_t, 6> m = {91001, 91002, 91003, 91004, 91005, 91006};
        const std::array<int32_t, 3> c = {92001, 92002, 92003};
        for (size_t i = 0; i < m.size(); ++i) seq[kJump300K - 500u + i] = m[i];
        for (size_t i = 0; i < c.size(); ++i) seq[kJump300K - 500u + m.size() + i] = c[i];
        for (size_t i = 0; i < m.size(); ++i) seq[kJump300K + kExtra + 1u - m.size() + i] = m[i];

        // 1K -> 200K incremental advance (cur_n + delta <= kFreshFeedMax): 0 rebuilds, keeps all 200K tokens.
        ContextSuffixAutomaton sam_200;
        sam_200.sync_to_with_next(seq.data(), static_cast<int>(kInitN - 1u), seq[kInitN - 1u]);
        sam_200.sync_to_with_next(seq.data(), static_cast<int>(kMid200K - 1u), seq[kMid200K - 1u]);
        check(sam_200.rebuild_count() == 0u && !sam_200.truncated() &&
                  sam_200.size() == static_cast<int64_t>(kMid200K) &&
                  sam_200.logical_size() == static_cast<int64_t>(kMid200K),
              "jump_1k_to_200k sync_to_with_next: cur_n+delta<=kFreshFeedMax feeds incrementally with 0 rebuilds");

        ContextSuffixAutomaton sam_200_st;
        sam_200_st.sync_to(seq.data(), static_cast<int>(kInitN));
        sam_200_st.sync_to(seq.data(), static_cast<int>(kMid200K));
        check(sam_200_st.rebuild_count() == 0u && !sam_200_st.truncated() &&
                  sam_200_st.size() == static_cast<int64_t>(kMid200K) &&
                  sam_200_st.logical_size() == static_cast<int64_t>(kMid200K),
              "jump_1k_to_200k sync_to: cur_n+delta<=kFreshFeedMax feeds incrementally with 0 rebuilds");

        // 1K -> 300K large jump (delta >= kKeepTail && cur_n + delta > kFreshFeedMax): rebuilds directly to kKeepTail.
        ContextSuffixAutomaton sam;
        sam.sync_to_with_next(seq.data(), static_cast<int>(kInitN), seq[kInitN]);
        check(sam.rebuild_count() == 0u, "large_jump: initial sync 0 rebuilds");

        sam.sync_to_with_next(seq.data(), static_cast<int>(kJump300K), seq[kJump300K]);
        check(sam.rebuild_count() == 1u && sam.truncated() &&
                  sam.logical_size() == static_cast<int64_t>(kJump300K + 1u) &&
                  sam.size() == static_cast<int64_t>(ContextSuffixAutomaton::kKeepTail),
              "large_jump: 1K -> 300K rebuilds tail directly to kKeepTail");

        bool inc_ok = true;
        for (size_t s = 1u; s <= kExtra; ++s) {
            const size_t n = kJump300K + s;
            sam.sync_to_with_next(seq.data(), static_cast<int>(n), seq[n]);
            sam.sync_to_with_next(seq.data(), static_cast<int>(n), seq[n]);
            if (sam.logical_size() != static_cast<int64_t>(n + 1u)) inc_ok = false;
        }
        check(inc_ok && sam.rebuild_count() == 1u,
              "large_jump: continues incrementally for 20 steps with 0 additional rebuilds");
        const ProposeResult r_sam = query_sam(sam, 3);
        check(r_sam.k_single == 3 && r_sam.match_single == 6 && r_sam.out_single[0] == c[0] &&
                  r_sam.out_single[2] == c[2],
              "large_jump: propose() works accurately after large jump + incremental steps");

        // sync_to 1K -> 300K large jump:
        ContextSuffixAutomaton sam_st;
        sam_st.sync_to(seq.data(), static_cast<int>(kInitN));
        sam_st.sync_to(seq.data(), static_cast<int>(kJump300K));
        check(sam_st.rebuild_count() == 1u && sam_st.truncated() &&
                  sam_st.logical_size() == static_cast<int64_t>(kJump300K) &&
                  sam_st.size() == static_cast<int64_t>(ContextSuffixAutomaton::kKeepTail),
              "large_jump sync_to: 1K -> 300K rebuilds tail directly to kKeepTail");
        for (size_t s = 1u; s <= kExtra + 1u; ++s) {
            sam_st.sync_to(seq.data(), static_cast<int>(kJump300K + s));
            sam_st.sync_to(seq.data(), static_cast<int>(kJump300K + s));
        }
        check(sam_st.rebuild_count() == 1u && sam_st.logical_size() == static_cast<int64_t>(kJump300K + kExtra + 1u),
              "large_jump sync_to: continues incrementally with 0 additional rebuilds");

        // Case 2 exact boundary from truncated state (cur_n == kKeepTail = 131,072):
        // Use a low-entropy periodic sequence so 262,143 tokens stays well under kMaxStates - 4 states:
        //   delta == kKeepTail - 1 (cur_n + delta == kFreshFeedMax + 1) -> takes Case 2 incremental path (0 rebuilds).
        //   delta == kKeepTail     (cur_n + delta == kFreshFeedMax + 2) -> takes Case 3 rebuild (1 rebuild).
        constexpr size_t kBndStart = 270000u;
        constexpr size_t kDeltaMax = ContextSuffixAutomaton::kKeepTail;
        std::vector<int32_t> low_ent(kBndStart + kDeltaMax + 2u);
        for (size_t i = 0; i < low_ent.size(); ++i) low_ent[i] = static_cast<int32_t>(i % 7u);

        ContextSuffixAutomaton sam_bnd_ok;
        sam_bnd_ok.sync_to_with_next(low_ent.data(), static_cast<int>(kBndStart), low_ent[kBndStart]);
        sam_bnd_ok.sync_to_with_next(low_ent.data(), static_cast<int>(kBndStart + kDeltaMax - 1u),
                                     low_ent[kBndStart + kDeltaMax - 1u]);
        check(sam_bnd_ok.rebuild_count() == 0u && sam_bnd_ok.truncated() &&
                  sam_bnd_ok.size() == static_cast<int64_t>(ContextSuffixAutomaton::kKeepTail + kDeltaMax - 1u) &&
                  sam_bnd_ok.logical_size() == static_cast<int64_t>(kBndStart + kDeltaMax),
              "case2_boundary: delta == kKeepTail - 1 takes incremental path with 0 rebuilds");

        ContextSuffixAutomaton sam_bnd_rb;
        sam_bnd_rb.sync_to_with_next(low_ent.data(), static_cast<int>(kBndStart), low_ent[kBndStart]);
        sam_bnd_rb.sync_to_with_next(low_ent.data(), static_cast<int>(kBndStart + kDeltaMax),
                                     low_ent[kBndStart + kDeltaMax]);
        check(sam_bnd_rb.rebuild_count() == 1u && sam_bnd_rb.truncated() &&
                  sam_bnd_rb.size() == static_cast<int64_t>(ContextSuffixAutomaton::kKeepTail) &&
                  sam_bnd_rb.logical_size() == static_cast<int64_t>(kBndStart + kDeltaMax + 1u),
              "case2_boundary: delta == kKeepTail takes Case 3 rebuild");

        // 5f: clear_stats() resets rebuild_count_ without disturbing automaton state.
        const int64_t saved_logical = sam.logical_size();
        const int64_t saved_size = sam.size();
        sam.clear_stats();
        check(sam.rebuild_count() == 0u && sam.rehash_count() == 0u &&
                  sam.logical_size() == saved_logical && sam.size() == saved_size,
              "clear_stats: resets rebuild_count and rehash_count only");
    }
}

// 6. Bulk prompt restore skips intermediate edge-table rehashes and preserves exact proposals.
void test_bulk_restore_skips_rehashes() {
    std::vector<int32_t> prompt;
    prompt.reserve(65536u);
    for (int i = 0; i < 16384; ++i) {
        // High-branching root/token transitions force extra_pool_ overflow across the 64K restore.
        prompt.push_back(10 + i);
        prompt.push_back(1);
        prompt.push_back(2);
        prompt.push_back(3);
    }

    ContextSuffixAutomaton bulk;
    bulk.feed(prompt.data(), static_cast<int>(prompt.size()));
    check(bulk.rehash_count() <= 1u, "bulk_restore: 64K prompt feed performs at most 1 edge-table rehash");

    // Verify exact proposals match a token-by-token reference build across boundary offsets.
    ContextSuffixAutomaton step_by_step;
    for (int32_t tok : prompt) step_by_step.push(tok);
    for (size_t off : {size_t(0), size_t(1022), size_t(32768)}) {
        bulk.feed(prompt.data() + off, 16);
        step_by_step.feed(prompt.data() + off, 16);
        check(propose_equal(query_sam(bulk, 16), query_sam(step_by_step, 16)),
              "bulk_restore: exact proposal parity vs incremental push");
    }
}

// 7. Draft-prefix recovery recovers historical continuations even when left-context suffix missed.
void test_draft_prefix_recovery() {
    std::vector<int32_t> hist;
    // Earlier block: [500, 100, 101, 102, 103, 104, 105, 106, 107]
    hist.insert(hist.end(), {500, 100, 101, 102, 103, 104, 105, 106, 107});
    for (int i = 0; i < 120; ++i) hist.push_back(3000 + i);
    // Current tail has shifted left context [999, 100]: propose() sees match_len == 1 (< 2) -> misses!
    hist.push_back(999);
    hist.push_back(100);

    ContextSuffixAutomaton sam;
    sam.feed(hist.data(), static_cast<int>(hist.size()));
    int m_plain = 0;
    std::array<int32_t, 16> out_plain{};
    const int k_plain = sam.propose(8, out_plain.data(), &m_plain);
    check(k_plain == 0 && m_plain == 0, "draft_prefix_recovery: plain propose misses on 1-token shifted tail");

    // Neural draft agrees on first 3 tokens [101, 102, 103] and diverges at 4th token (777 vs 104).
    const std::array<int32_t, 5> draft = {101, 102, 103, 777, 888};
    std::array<int32_t, 16> rec{};
    int rec_match = 0, rec_agree = 0;
    const int rec_k = sam.propose_via_draft_prefix(100, draft.data(), static_cast<int>(draft.size()),
                                                   12, rec.data(), &rec_match, &rec_agree);
    check(rec_agree == 3 && rec_match == 4 && rec_k >= 7,
          "draft_prefix_recovery: recovers shifted historical match via 3-token draft prefix");
    check(rec[0] == 101 && rec[1] == 102 && rec[2] == 103 && rec[3] == 104 && rec[4] == 105 && rec[5] == 106,
          "draft_prefix_recovery: exact recovered continuation tokens after anchor");

    // Short draft (< 3 agreeing tokens) must fail closed.
    const std::array<int32_t, 4> short_draft = {101, 102, 777, 888};
    const int rec_short = sam.propose_via_draft_prefix(100, short_draft.data(), 4, 12, rec.data(), &rec_match, &rec_agree);
    check(rec_short == 0 && rec_match == 0 && rec_agree == 0,
          "draft_prefix_recovery: rejects < 3 agreeing draft tokens");

    // Left-context off-by-one regression checks:
    // (a) 1-token-shifted tail [20, 30, 999, 100] must yield left_bonus == 0 (rec_match == 4, not 6).
    {
        std::vector<int32_t> h = {10, 20, 30, 100, 101, 102, 103, 104, 105};
        for (int i = 0; i < 64; ++i) h.push_back(4000 + i);
        h.insert(h.end(), {20, 30, 999, 100});
        ContextSuffixAutomaton s2;
        s2.feed(h.data(), static_cast<int>(h.size()));
        int m2 = 0, a2 = 0;
        const int k2 = s2.propose_via_draft_prefix(100, draft.data(), static_cast<int>(draft.size()),
                                                   12, rec.data(), &m2, &a2);
        check(k2 >= 5 && a2 == 3 && m2 == 4,
              "draft_prefix_recovery: 1-shifted tail [20,30,999,100] gets left_bonus == 0");
    }
    // (b) 3-token matching left context [10, 20, 30, 100] must yield left_bonus == 3 (rec_match == 7).
    {
        std::vector<int32_t> h = {10, 20, 30, 100, 101, 102, 103, 104, 105};
        for (int i = 0; i < 64; ++i) h.push_back(5000 + i);
        h.insert(h.end(), {10, 20, 30, 100});
        ContextSuffixAutomaton s3;
        s3.feed(h.data(), static_cast<int>(h.size()));
        int m3 = 0, a3 = 0;
        const int k3 = s3.propose_via_draft_prefix(100, draft.data(), static_cast<int>(draft.size()),
                                                   12, rec.data(), &m3, &a3);
        check(k3 >= 5 && a3 == 3 && m3 == 7,
              "draft_prefix_recovery: 3-token matching left context [10,20,30,100] gets left_bonus == 3");
    }
}

// 8. Root direct-table boundary tokens (0, kRootDirectCap-1, kRootDirectCap, high vocab, negative IDs) + resets.
void test_root_direct_boundaries_and_resets() {
    const int32_t cap = static_cast<int32_t>(ContextSuffixAutomaton::kRootDirectCap);
    // Mix low direct-table tokens, exact boundary tokens (cap-1, cap), high vocab (>150K), and negative IDs.
    std::vector<int32_t> seq = {
        0, cap - 1, cap, 151644, -7, 42, 43, 44, 45, 46,
        cap, 151644, -7, 100, 101, 102, 103,
        0, cap - 1, cap, 200, 201, 202,
        -1, -2, -3, -4, -5, -6, cap + 1, cap + 2, cap + 3, cap + 4, cap + 5, cap + 6,
        cap, 151644, -7,
    };

    ContextSuffixAutomaton sam;
    // Reuse across multiple resets so generation-stamped root entries are exercised without leaking stale edges.
    for (int round = 0; round < 4; ++round) {
        sam.reset();
        std::vector<int32_t> noise = {0, 1, 2, 3, cap - 1, cap, 151644, -7, 999, 998};
        sam.feed(noise.data(), static_cast<int>(noise.size()));
    }
    sam.reset();
    sam.feed(seq.data(), static_cast<int>(seq.size()));

    std::array<int32_t, 8> out{};
    int mlen = 0;
    const int k = sam.propose(8, out.data(), &mlen);
    check(mlen == 3 && k >= 4 && out[0] == 100 && out[1] == 101 && out[2] == 102 && out[3] == 103,
          "root_boundaries: exact match across [cap, 151644, -7] spanning direct & hash root edges");

    // propose_after and propose_via_draft_prefix anchored at both cap-1 (direct) and cap (hash fallback).
    const std::array<int32_t, 4> d_hi = {151644, -7, 100, 101};
    int rm = 0, ra = 0;
    const int rk = sam.propose_via_draft_prefix(cap, d_hi.data(), 4, 8, out.data(), &rm, &ra);
    check(ra == 4 && rk >= 6 && out[4] == 102 && out[5] == 103,
          "root_boundaries: propose_via_draft_prefix anchored at kRootDirectCap (hash fallback)");

    const std::array<int32_t, 3> d_lo = {cap, 200, 201};
    const int rk2 = sam.propose_via_draft_prefix(cap - 1, d_lo.data(), 3, 8, out.data(), &rm, &ra);
    check(ra == 3 && rk2 >= 4 && out[3] == 202,
          "root_boundaries: propose_via_draft_prefix anchored at kRootDirectCap-1 (direct table)");
}

}  // namespace

int main() {
    test_idempotent_sync_to_with_next();
    test_incremental_forward_advance();
    test_truncated_long_context();
    test_sliding_compaction_boundary();
    test_hostile_rollback_and_mutations();
    test_bulk_restore_skips_rehashes();
    test_draft_prefix_recovery();
    test_root_direct_boundaries_and_resets();
    if (g_failed != 0) {
        std::fprintf(stderr, "poly_suffix_tree_test: %d of %d checks failed\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_suffix_tree_test: %d checks passed\n", g_checks);
    return 0;
}
