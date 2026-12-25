// src/poly/bco_chunk_test.cpp - host-only tests for BCO piece chunking (bco_chunk.hpp)
// and two-stage cold/partial-warm shared-prefix BCO split planning (bco_cold_split.hpp).
#include "bco_chunk.hpp"
#include "bco_cold_split.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <numeric>
#include <set>
#include <unordered_map>
#include <vector>

namespace {

struct MockCoRead {
    int seq = 0;
    const int32_t* tokens = nullptr;
    int n = 0;
    int64_t start_pos = 0;
};

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "bco_chunk_test:%d: FAILED: %s\n", line, what);
    ++failures;
}
#define CHECK(x) check((x), #x, __LINE__)

struct StreamSpec {
    int seq = 0;
    int64_t start_pos = 0;
    std::vector<int32_t> tokens;
};

struct DrainStats {
    int pieces = 0;
    int full_pieces = 0;
    int non_final_underfull = 0;
    bool co_done = false;
    int64_t lead_read = 0;
};

// Simulates the full lead + follower chunked drain loop with strict per-piece invariant checks.
DrainStats simulate_drain(const std::vector<int32_t>& lead_toks,
                          const std::vector<StreamSpec>& followers,
                          int64_t piece_budget,
                          int64_t max_read,
                          int stop_after_pieces = -1) {
    const int64_t eff_budget = std::min(piece_budget, max_read);

    std::vector<MockCoRead> co_rem;
    co_rem.reserve(followers.size());
    std::unordered_map<int, int64_t> expected_pos;
    std::unordered_map<int, std::vector<int32_t>> received;
    for (const auto& f : followers) {
        co_rem.push_back({f.seq, f.tokens.data(), static_cast<int>(f.tokens.size()), f.start_pos});
        expected_pos[f.seq] = f.start_pos;
        received[f.seq] = {};
    }

    int64_t lead_pos = 0;
    const int64_t lead_total = static_cast<int64_t>(lead_toks.size());
    std::vector<int32_t> lead_received;
    lead_received.reserve(lead_toks.size());

    DrainStats st;
    std::vector<MockCoRead> co_piece;
    std::vector<size_t> co_idx;

    int guard = 0;
    while (lead_pos < lead_total || !co_rem.empty()) {
        CHECK(++guard <= 100000);
        if (guard > 100000) break;

        const int64_t lead_avail = std::min<int64_t>(lead_total - lead_pos, max_read);
        int64_t total_rem_before = (lead_total - lead_pos);
        for (const auto& c : co_rem) total_rem_before += c.n;

        int64_t m_lead = -1;
        strata::poly::plan_bco_piece(lead_avail, co_rem, piece_budget, max_read, m_lead, co_piece, co_idx);

        CHECK(m_lead >= 0 && m_lead <= lead_avail);
        if (lead_avail > 0) CHECK(m_lead >= 1);
        if (lead_avail == 0 && !co_rem.empty()) CHECK(!co_piece.empty());
        CHECK(co_piece.size() == co_idx.size());

        int64_t co_sum = 0;
        std::set<int> seen_seqs;
        for (size_t j = 0; j < co_piece.size(); ++j) {
            const MockCoRead& p = co_piece[j];
            const size_t k = co_idx[j];
            CHECK(k < co_rem.size());
            CHECK(p.n >= 1);
            CHECK(p.seq == co_rem[k].seq);
            CHECK(p.tokens == co_rem[k].tokens);
            CHECK(p.start_pos == co_rem[k].start_pos);
            CHECK(seen_seqs.insert(p.seq).second);
            CHECK(p.start_pos == expected_pos[p.seq]);

            received[p.seq].insert(received[p.seq].end(), p.tokens, p.tokens + p.n);
            expected_pos[p.seq] += p.n;
            co_sum += p.n;
        }

        const int64_t piece_total = m_lead + co_sum;
        CHECK(piece_total >= 1);
        CHECK(piece_total <= eff_budget);
        CHECK(piece_total <= max_read);

        if (piece_total == eff_budget) ++st.full_pieces;
        if (total_rem_before >= eff_budget && piece_total < eff_budget) ++st.non_final_underfull;

        for (int64_t t = 0; t < m_lead; ++t) {
            lead_received.push_back(lead_toks[static_cast<size_t>(lead_pos + t)]);
        }
        lead_pos += m_lead;
        st.lead_read = lead_pos;

        if (!co_piece.empty()) {
            strata::poly::commit_bco_piece(co_rem, co_piece, co_idx);
            if (co_rem.empty()) st.co_done = true;
        }

        ++st.pieces;
        if (stop_after_pieces > 0 && st.pieces >= stop_after_pieces) {
            if (!co_rem.empty()) CHECK(!st.co_done);
            return st;
        }
    }

    CHECK(lead_received == lead_toks);
    CHECK(co_rem.empty());
    if (!followers.empty()) CHECK(st.co_done);
    for (const auto& f : followers) {
        CHECK(received[f.seq] == f.tokens);
        CHECK(expected_pos[f.seq] == f.start_pos + static_cast<int64_t>(f.tokens.size()));
    }
    return st;
}

std::vector<int32_t> make_tokens(int32_t base, size_t n) {
    std::vector<int32_t> v(n);
    std::iota(v.begin(), v.end(), base);
    return v;
}

void test_equal_length_lead_and_7_followers() {
    const std::vector<int32_t> lead = make_tokens(10000, 1000);
    std::vector<StreamSpec> followers;
    for (int s = 1; s <= 7; ++s) {
        // Mix zero and non-zero shared-prefix start_pos values.
        const int64_t sp = (s % 2 == 0) ? 256 : 0;
        followers.push_back({s, sp, make_tokens(s * 100000, 1000)});
    }

    const DrainStats s512 = simulate_drain(lead, followers, /*piece_budget=*/512, /*max_read=*/8192);
    CHECK(s512.co_done);
    CHECK(s512.non_final_underfull == 0);
    // 8000 total tokens / 512 = 15 full pieces + 1 remainder piece of 320.
    CHECK(s512.pieces == 16);
    CHECK(s512.full_pieces == 15);

    const DrainStats s1024 = simulate_drain(lead, followers, /*piece_budget=*/1024, /*max_read=*/8192);
    CHECK(s1024.co_done);
    CHECK(s1024.non_final_underfull == 0);
    // 8000 total tokens / 1024 = 7 full pieces + 1 remainder piece of 832.
    CHECK(s1024.pieces == 8);
    CHECK(s1024.full_pieces == 7);
}

void test_asymmetric_short_lead_long_followers() {
    const std::vector<int32_t> lead = make_tokens(1, 50);
    std::vector<StreamSpec> followers = {
        {1, 0, make_tokens(10000, 2000)},
        {2, 128, make_tokens(20000, 2000)},
        {3, 0, make_tokens(30000, 2000)},
    };
    const DrainStats st = simulate_drain(lead, followers, /*piece_budget=*/512, /*max_read=*/8192);
    CHECK(st.co_done);
    CHECK(st.non_final_underfull == 0);
    // 6050 / 512 = 11 full + 1 remainder of 418.
    CHECK(st.pieces == 12);
    CHECK(st.full_pieces == 11);
}

void test_asymmetric_long_lead_short_followers() {
    const std::vector<int32_t> lead = make_tokens(1, 4000);
    std::vector<StreamSpec> followers = {
        {1, 0, make_tokens(10000, 30)},
        {2, 64, make_tokens(20000, 30)},
        {3, 0, make_tokens(30000, 30)},
    };
    // Verify Pass 2 top-up on piece 1 specifically: lead gets topped up to 512 - 90 = 422.
    std::vector<MockCoRead> co_rem;
    for (const auto& f : followers) {
        co_rem.push_back({f.seq, f.tokens.data(), static_cast<int>(f.tokens.size()), f.start_pos});
    }
    int64_t m_lead = 0;
    std::vector<MockCoRead> co_piece;
    std::vector<size_t> co_idx;
    strata::poly::plan_bco_piece(4000, co_rem, /*piece_budget=*/512, /*max_read=*/8192, m_lead, co_piece, co_idx);
    CHECK(m_lead == 422);
    CHECK(co_piece.size() == 3);
    CHECK(co_piece[0].n == 30 && co_piece[1].n == 30 && co_piece[2].n == 30);

    const DrainStats st = simulate_drain(lead, followers, /*piece_budget=*/512, /*max_read=*/8192);
    CHECK(st.co_done);
    CHECK(st.non_final_underfull == 0);
    // 4090 / 512 = 7 full + 1 remainder of 506.
    CHECK(st.pieces == 8);
    CHECK(st.full_pieces == 7);
}

void test_asymmetric_mixed_followers_pass2_topup() {
    // Lead finishes in pass 1, follower 1 is long, follower 2 is short -> Pass 2 tops up follower 1.
    const std::vector<int32_t> lead = make_tokens(1, 50);
    std::vector<StreamSpec> followers = {
        {1, 0, make_tokens(10000, 1000)},
        {2, 0, make_tokens(20000, 20)},
        {3, 32, make_tokens(30000, 15)},
    };
    const DrainStats st = simulate_drain(lead, followers, /*piece_budget=*/512, /*max_read=*/8192);
    CHECK(st.co_done);
    CHECK(st.non_final_underfull == 0);
    // 1085 / 512 = 2 full + 1 remainder of 61.
    CHECK(st.pieces == 3);
    CHECK(st.full_pieces == 2);
}

void test_lead_at_last_zero_lead_avail() {
    const std::vector<int32_t> empty_lead;
    std::vector<StreamSpec> followers = {
        {1, 100, make_tokens(1000, 900)},
        {2, 200, make_tokens(2000, 700)},
        {3, 0, make_tokens(3000, 1200)},
    };
    const DrainStats st = simulate_drain(empty_lead, followers, /*piece_budget=*/512, /*max_read=*/8192);
    CHECK(st.co_done);
    CHECK(st.lead_read == 0);
    CHECK(st.non_final_underfull == 0);
    // 2800 / 512 = 5 full + 1 remainder of 240.
    CHECK(st.pieces == 6);
    CHECK(st.full_pieces == 5);
}

void test_tiny_budgets() {
    // budget = 1 with lead + 8 followers: lead drains 1 tok/piece, then followers drain 1 tok/piece.
    {
        const std::vector<int32_t> lead = make_tokens(1, 5);
        std::vector<StreamSpec> followers;
        for (int s = 1; s <= 8; ++s) followers.push_back({s, 0, make_tokens(s * 100, 4)});
        const DrainStats st = simulate_drain(lead, followers, /*piece_budget=*/1, /*max_read=*/8192);
        CHECK(st.co_done);
        CHECK(st.pieces == 5 + 8 * 4);
        CHECK(st.non_final_underfull == 0);
    }

    // budget = 3 with lead + 8 followers: strict progress, <= 3 tok/piece, no n == 0 entries.
    {
        const std::vector<int32_t> lead = make_tokens(1, 11);
        std::vector<StreamSpec> followers;
        for (int s = 1; s <= 8; ++s) followers.push_back({s, 10, make_tokens(s * 100, 7)});
        const DrainStats st = simulate_drain(lead, followers, /*piece_budget=*/3, /*max_read=*/8192);
        CHECK(st.co_done);
        CHECK(st.non_final_underfull == 0);
        // 11 + 56 = 67 -> ceil(67 / 3) = 23 pieces (22 full + 1 remainder of 1).
        CHECK(st.pieces == 23);
        CHECK(st.full_pieces == 22);
    }

    // budget = 1 with lead_avail = 0 and 4 followers.
    {
        const std::vector<int32_t> empty_lead;
        std::vector<StreamSpec> followers;
        for (int s = 1; s <= 4; ++s) followers.push_back({s, 5, make_tokens(s * 100, 3)});
        const DrainStats st = simulate_drain(empty_lead, followers, /*piece_budget=*/1, /*max_read=*/8192);
        CHECK(st.co_done);
        CHECK(st.pieces == 12);
    }
}

void test_budget_exceeds_max_read() {
    const std::vector<int32_t> lead = make_tokens(1, 1200);
    std::vector<StreamSpec> followers = {
        {1, 0, make_tokens(10000, 1200)},
        {2, 0, make_tokens(20000, 1200)},
    };
    const DrainStats st = simulate_drain(lead, followers, /*piece_budget=*/4096, /*max_read=*/1024);
    CHECK(st.co_done);
    CHECK(st.non_final_underfull == 0);
    // 3600 / 1024 = 3 full + 1 remainder of 528.
    CHECK(st.pieces == 4);
    CHECK(st.full_pieces == 3);
}

void test_mid_drain_abort_leaves_co_done_false() {
    const std::vector<int32_t> lead = make_tokens(1, 1000);
    std::vector<StreamSpec> followers = {
        {1, 0, make_tokens(10000, 1000)},
        {2, 0, make_tokens(20000, 1000)},
        {3, 0, make_tokens(30000, 1000)},
    };
    // Stop after 2 pieces (1024 of 4000 tokens read): co_rem still non-empty -> co_done MUST be false.
    const DrainStats partial =
        simulate_drain(lead, followers, /*piece_budget=*/512, /*max_read=*/8192, /*stop_after_pieces=*/2);
    CHECK(partial.pieces == 2);
    CHECK(!partial.co_done);

    // Direct check on co_rem state after 2 pieces:
    std::vector<MockCoRead> co_rem;
    for (const auto& f : followers) {
        co_rem.push_back({f.seq, f.tokens.data(), static_cast<int>(f.tokens.size()), f.start_pos});
    }
    int64_t lead_rem = 1000;
    bool co_done = false;
    for (int step = 0; step < 2; ++step) {
        int64_t m_lead = 0;
        std::vector<MockCoRead> co_piece;
        std::vector<size_t> co_idx;
        strata::poly::plan_bco_piece(lead_rem, co_rem, /*piece_budget=*/512, /*max_read=*/8192, m_lead, co_piece,
                                     co_idx);
        lead_rem -= m_lead;
        strata::poly::commit_bco_piece(co_rem, co_piece, co_idx);
        if (co_rem.empty()) co_done = true;
    }
    CHECK(!co_rem.empty());
    CHECK(!co_done);
    CHECK(co_rem.size() == 3);
    for (const auto& c : co_rem) {
        CHECK(c.start_pos == 256);
        CHECK(c.n == 744);
    }

    // Zero-lead (r.resume == n) mid-drain abort: drain_co_only returns false after partial pieces,
    // leaving co_done == false, co_rem cleared on cancel, and preventing entry into decode.
    {
        const std::vector<int32_t> empty_lead;
        const DrainStats zero_lead_partial =
            simulate_drain(empty_lead, followers, /*piece_budget=*/512, /*max_read=*/8192, /*stop_after_pieces=*/2);
        CHECK(zero_lead_partial.lead_read == 0);
        CHECK(zero_lead_partial.pieces == 2);
        CHECK(!zero_lead_partial.co_done);

        std::vector<MockCoRead> z_rem;
        for (const auto& f : followers) {
            z_rem.push_back({f.seq, f.tokens.data(), static_cast<int>(f.tokens.size()), f.start_pos});
        }
        bool z_co_done = false;
        bool z_aborted = false;
        int z_pieces = 0;
        auto drain_co_only_abort = [&](int fail_on_piece) -> bool {
            std::vector<MockCoRead> z_piece;
            std::vector<size_t> z_idx;
            while (!z_rem.empty()) {
                int64_t dummy_lead = 0;
                strata::poly::plan_bco_piece(0, z_rem, /*piece_budget=*/512, /*max_read=*/8192, dummy_lead, z_piece,
                                             z_idx);
                CHECK(dummy_lead == 0);
                CHECK(!z_piece.empty());
                if (++z_pieces == fail_on_piece) {
                    z_rem.clear();
                    z_co_done = false;
                    return false;
                }
                strata::poly::commit_bco_piece(z_rem, z_piece, z_idx);
                if (z_rem.empty()) z_co_done = true;
            }
            return true;
        };
        if (!drain_co_only_abort(/*fail_on_piece=*/2)) {
            z_aborted = true;
            z_co_done = false;
        }
        CHECK(z_aborted);
        CHECK(!z_co_done);
        CHECK(z_rem.empty());
        CHECK(z_pieces == 2);
    }
}

void test_degenerate_inputs() {
    std::vector<MockCoRead> co_rem;
    int64_t m_lead = 99;
    std::vector<MockCoRead> co_piece = {{1, nullptr, 5, 0}};
    std::vector<size_t> co_idx = {0};

    // Empty streams.
    strata::poly::plan_bco_piece(0, co_rem, 512, 8192, m_lead, co_piece, co_idx);
    CHECK(m_lead == 0 && co_piece.empty() && co_idx.empty());

    // Zero / negative budget.
    const std::vector<int32_t> tok = make_tokens(1, 10);
    co_rem = {{1, tok.data(), 10, 0}};
    strata::poly::plan_bco_piece(10, co_rem, 0, 8192, m_lead, co_piece, co_idx);
    CHECK(m_lead == 0 && co_piece.empty() && co_idx.empty());
    strata::poly::plan_bco_piece(10, co_rem, 512, 0, m_lead, co_piece, co_idx);
    CHECK(m_lead == 0 && co_piece.empty() && co_idx.empty());

    // Zero-length follower mixed with valid follower.
    co_rem = {{1, tok.data(), 0, 0}, {2, tok.data(), 10, 0}};
    strata::poly::plan_bco_piece(0, co_rem, 6, 8192, m_lead, co_piece, co_idx);
    CHECK(m_lead == 0 && co_piece.size() == 1 && co_piece[0].seq == 2 && co_piece[0].n == 6 && co_idx[0] == 1);
    strata::poly::commit_bco_piece(co_rem, co_piece, co_idx);
    CHECK(co_rem.size() == 1 && co_rem[0].seq == 2 && co_rem[0].n == 4 && co_rem[0].start_pos == 6);
}

// Mirrors Session::generate() + between() under req_no_preempt=1 (4096-token budget):
// counting committed follower tokens in `done_total = lead_done + co_done_toks` prevents
// Zeno decay to piece_max_tokens=1 once lead finishes while followers still remain.
void test_no_preempt_total_token_accounting() {
    auto run_case = [](int64_t lead_n, int n_followers, int64_t follower_n, int64_t max_read) {
        const std::vector<int32_t> lead = make_tokens(1, static_cast<size_t>(lead_n));
        std::vector<StreamSpec> followers;
        std::vector<MockCoRead> co_rem;
        for (int s = 1; s <= n_followers; ++s) {
            followers.push_back({s, 0, make_tokens(s * 100000, static_cast<size_t>(follower_n))});
        }
        for (const auto& f : followers) {
            co_rem.push_back({f.seq, f.tokens.data(), static_cast<int>(f.tokens.size()), f.start_pos});
        }

        int64_t lead_done = 0;
        int64_t co_done_toks = 0;
        int64_t piece_max = 4096;
        int pieces = 0;
        int decode_bursts = 0;
        std::vector<MockCoRead> co_piece;
        std::vector<size_t> co_idx;

        while (lead_done < lead_n || !co_rem.empty()) {
            CHECK(++pieces <= 64);
            if (pieces > 64) break;
            // piece_max must never decay to 1 while >1 token remains.
            CHECK(piece_max >= 512);
            int64_t m_lead = 0;
            strata::poly::plan_bco_piece(std::min<int64_t>(lead_n - lead_done, max_read), co_rem, piece_max, max_read,
                                         m_lead, co_piece, co_idx);
            lead_done += m_lead;
            if (!co_piece.empty()) {
                strata::poly::commit_bco_piece(co_rem, co_piece, co_idx);
                for (const auto& cp : co_piece) co_done_toks += cp.n;
            }
            const bool more_prefill = lead_done < lead_n || !co_rem.empty();
            if (more_prefill) {
                const int64_t done_total = lead_done + co_done_toks;
                if (done_total >= 4096) ++decode_bursts;
                piece_max = (done_total < 4096) ? (4096 - done_total) : 512;
            }
        }
        CHECK(lead_done == lead_n);
        CHECK(co_rem.empty());
        CHECK(co_done_toks == static_cast<int64_t>(n_followers) * follower_n);
        CHECK(decode_bursts >= 1);
    };

    // Short lead (500) + 7 long followers (1000 each) with max_read = 8192:
    // Piece 1 consumes 4096 total -> transitions straight to 512-tok pieces with decode yields.
    run_case(/*lead_n=*/500, /*n_followers=*/7, /*follower_n=*/1000, /*max_read=*/8192);
    // Capped max_read = 2048 < 4096: 2x2048 hits 4096 cleanly, then 512-tok pieces.
    run_case(/*lead_n=*/500, /*n_followers=*/7, /*follower_n=*/1000, /*max_read=*/2048);
}

std::vector<int32_t> concat_tokens(const std::vector<int32_t>& a, const std::vector<int32_t>& b) {
    std::vector<int32_t> out;
    out.reserve(a.size() + b.size());
    out.insert(out.end(), a.begin(), a.end());
    out.insert(out.end(), b.begin(), b.end());
    return out;
}

void test_cold_split_env_parser() {
    using strata::poly::parse_bco_cold_prefix_split_env;
    // Falsy / default-OFF values
    CHECK(!parse_bco_cold_prefix_split_env(nullptr));
    CHECK(!parse_bco_cold_prefix_split_env(""));
    CHECK(!parse_bco_cold_prefix_split_env("   \t\r\n"));
    CHECK(!parse_bco_cold_prefix_split_env("0"));
    CHECK(!parse_bco_cold_prefix_split_env(" 0 "));
    CHECK(!parse_bco_cold_prefix_split_env("off"));
    CHECK(!parse_bco_cold_prefix_split_env("OFF"));
    CHECK(!parse_bco_cold_prefix_split_env("false"));
    CHECK(!parse_bco_cold_prefix_split_env("False"));
    CHECK(!parse_bco_cold_prefix_split_env("no"));
    CHECK(!parse_bco_cold_prefix_split_env("NO"));
    CHECK(!parse_bco_cold_prefix_split_env("2"));
    CHECK(!parse_bco_cold_prefix_split_env("true1"));
    CHECK(!parse_bco_cold_prefix_split_env("on_please"));
    CHECK(!parse_bco_cold_prefix_split_env("auto"));

    // Truthy values (case-insensitive + ASCII whitespace trim)
    CHECK(parse_bco_cold_prefix_split_env("1"));
    CHECK(parse_bco_cold_prefix_split_env(" 1\t"));
    CHECK(parse_bco_cold_prefix_split_env("\n1\r"));
    CHECK(parse_bco_cold_prefix_split_env("on"));
    CHECK(parse_bco_cold_prefix_split_env("ON"));
    CHECK(parse_bco_cold_prefix_split_env("  On  "));
    CHECK(parse_bco_cold_prefix_split_env("true"));
    CHECK(parse_bco_cold_prefix_split_env("TRUE"));
    CHECK(parse_bco_cold_prefix_split_env("\tTrUe\n"));
    CHECK(parse_bco_cold_prefix_split_env("yes"));
    CHECK(parse_bco_cold_prefix_split_env("YES"));
    CHECK(parse_bco_cold_prefix_split_env("\v\fYeS "));
}

void test_cold_split_stage2_lead_reserve() {
    using strata::poly::bco_stage2_lead_reserve;
    CHECK(bco_stage2_lead_reserve(0, 8192, INT64_MAX) == 0);
    CHECK(bco_stage2_lead_reserve(-5, 8192, INT64_MAX) == 0);
    CHECK(bco_stage2_lead_reserve(100, 0, INT64_MAX) == 0);
    CHECK(bco_stage2_lead_reserve(115, 8192, INT64_MAX) == 115);
    CHECK(bco_stage2_lead_reserve(115, 8192, 0) == 115);
    CHECK(bco_stage2_lead_reserve(1000, 8192, 512) == 512);
    // Long lead suffix >= max_read reserves half max_read so followers can still coalesce.
    CHECK(bco_stage2_lead_reserve(12000, 8192, INT64_MAX) == 4096);
    CHECK(bco_stage2_lead_reserve(8192, 8192, 8192) == 4096);
    CHECK(bco_stage2_lead_reserve(12000, 8192, 0) == 4096);
    // Bounded first_most < max_read stays untouched.
    CHECK(bco_stage2_lead_reserve(12000, 8192, 512) == 512);
}

void test_cold_split_planner() {
    using strata::poly::BcoColdCandidate;
    using strata::poly::BcoColdSplitPlan;
    using strata::poly::plan_bco_cold_prefix_split;

    // 1. Cold 4-way 16K on Apple9-style max_read = 8192
    {
        const auto pfx = make_tokens(1, 16384);
        const auto lead = concat_tokens(pfx, make_tokens(500000, 116));
        const auto f1 = concat_tokens(pfx, make_tokens(600000, 100));
        const auto f2 = concat_tokens(pfx, make_tokens(700000, 150));
        const auto f3 = concat_tokens(pfx, make_tokens(800000, 200));
        const std::vector<BcoColdCandidate> cands = {
            {f1.data(), static_cast<int64_t>(f1.size())},
            {f2.data(), static_cast<int64_t>(f2.size())},
            {f3.data(), static_cast<int64_t>(f3.size())},
        };
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), /*lead_resumed=*/0, cands,
            /*max_read=*/8192, /*lead_first_most=*/INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 16384);
        CHECK(plan.shared_followers == 3);
        CHECK(plan.saved_tokens == 16384 * 3);
    }

    // 2. Cold 4-way 4K on Apple10-style max_read = 65536
    {
        const auto pfx = make_tokens(10, 4096);
        const auto lead = concat_tokens(pfx, make_tokens(100000, 104));
        const auto f1 = concat_tokens(pfx, make_tokens(200000, 80));
        const auto f2 = concat_tokens(pfx, make_tokens(300000, 96));
        const auto f3 = concat_tokens(pfx, make_tokens(400000, 120));
        const std::vector<BcoColdCandidate> cands = {
            {f1.data(), static_cast<int64_t>(f1.size())},
            {f2.data(), static_cast<int64_t>(f2.size())},
            {f3.data(), static_cast<int64_t>(f3.size())},
        };
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), /*lead_resumed=*/0, cands,
            /*max_read=*/65536, /*lead_first_most=*/INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 4096);
        CHECK(plan.shared_followers == 3);
        CHECK(plan.saved_tokens == 4096 * 3);
    }

    // 3. Non-aligned 14703 -> 14700 rounding with align = 4
    {
        const auto pfx = make_tokens(100, 14703);
        const auto lead = concat_tokens(pfx, make_tokens(500000, 50));
        const auto f1 = concat_tokens(pfx, make_tokens(600000, 60));
        const auto f2 = concat_tokens(pfx, make_tokens(700000, 70));
        const std::vector<BcoColdCandidate> cands = {
            {f1.data(), static_cast<int64_t>(f1.size())},
            {f2.data(), static_cast<int64_t>(f2.size())},
        };
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
            /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 14700);
        CHECK(plan.shared_followers == 2);
        CHECK(plan.saved_tokens == 14700 * 2);
    }

    // 4. Partial warm lead_resumed = 4096 -> split_at = 16384
    {
        const auto pfx = make_tokens(1, 16384);
        const auto lead = concat_tokens(pfx, make_tokens(500000, 120));
        const auto f1 = concat_tokens(pfx, make_tokens(600000, 110));
        const auto f2 = concat_tokens(pfx, make_tokens(700000, 130));
        const auto f3 = concat_tokens(pfx, make_tokens(800000, 140));
        const std::vector<BcoColdCandidate> cands = {
            {f1.data(), static_cast<int64_t>(f1.size())},
            {f2.data(), static_cast<int64_t>(f2.size())},
            {f3.data(), static_cast<int64_t>(f3.size())},
        };
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), /*lead_resumed=*/4096, cands,
            /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 16384);
        CHECK(plan.shared_followers == 3);
        CHECK(plan.saved_tokens == (16384 - 4096) * 3);
    }

    // 5. Mixed shared + unrelated follower
    {
        const auto pfx = make_tokens(1, 2048);
        const auto lead = concat_tokens(pfx, make_tokens(500000, 80));
        const auto unrel = make_tokens(900000, 300);
        const auto f1 = concat_tokens(pfx, make_tokens(600000, 90));
        const auto f2 = concat_tokens(pfx, make_tokens(700000, 100));
        const std::vector<BcoColdCandidate> cands = {
            {unrel.data(), static_cast<int64_t>(unrel.size())},
            {f1.data(), static_cast<int64_t>(f1.size())},
            {f2.data(), static_cast<int64_t>(f2.size())},
        };
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
            /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 2048);
        CHECK(plan.shared_followers == 2);
        CHECK(plan.saved_tokens == 2048 * 2);
    }

    // 6. Multi-tier LCP: maximizes saved tokens, and tie-breaks on larger split_at
    {
        const auto p1000 = make_tokens(1, 1000);
        const auto p2000 = concat_tokens(p1000, make_tokens(20000, 1000));
        const auto lead = concat_tokens(p2000, make_tokens(500000, 40));
        const auto deep_f = concat_tokens(p2000, make_tokens(600000, 40));
        const auto mid_f1 = concat_tokens(p1000, make_tokens(700000, 40));
        const auto mid_f2 = concat_tokens(p1000, make_tokens(800000, 40));
        // 3 followers at 1000 -> saved 3000 > 1 follower at 2000 -> saved 2000
        {
            const std::vector<BcoColdCandidate> cands = {
                {deep_f.data(), static_cast<int64_t>(deep_f.size())},
                {mid_f1.data(), static_cast<int64_t>(mid_f1.size())},
                {mid_f2.data(), static_cast<int64_t>(mid_f2.size())},
            };
            const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
                lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
                /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
            CHECK(plan.split_at == 1000);
            CHECK(plan.shared_followers == 3);
            CHECK(plan.saved_tokens == 3000);
        }
        // Tie: 2 followers at 1000 -> saved 2000 == 1 follower at 2000 -> saved 2000 -> larger split_at (2000) wins!
        {
            const std::vector<BcoColdCandidate> cands = {
                {mid_f1.data(), static_cast<int64_t>(mid_f1.size())},
                {deep_f.data(), static_cast<int64_t>(deep_f.size())},
            };
            const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
                lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
                /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
            CHECK(plan.split_at == 2000);
            CHECK(plan.shared_followers == 1);
            CHECK(plan.saved_tokens == 2000);
        }
    }

    // 7. Exact-duplicate-only batch -> split_at == 0
    {
        const auto lead = make_tokens(1, 2048);
        const auto dup1 = lead;
        const auto dup2 = lead;
        const std::vector<BcoColdCandidate> cands = {
            {dup1.data(), static_cast<int64_t>(dup1.size())},
            {dup2.data(), static_cast<int64_t>(dup2.size())},
        };
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
            /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 0 && plan.saved_tokens == 0 && plan.shared_followers == 0);
    }

    // 8. Below min_gain or below min_prefix_len -> split_at == 0
    {
        const auto pfx = make_tokens(1, 500);
        const auto lead = concat_tokens(pfx, make_tokens(500000, 100));
        const auto f1 = concat_tokens(pfx, make_tokens(600000, 100));
        const std::vector<BcoColdCandidate> cands = {{f1.data(), static_cast<int64_t>(f1.size())}};
        // lead_resumed = 300 -> gain = 200 < 256
        const BcoColdSplitPlan low_gain = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), /*lead_resumed=*/300, cands,
            /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68, /*min_gain=*/256);
        CHECK(low_gain.split_at == 0);
        // min_prefix_len = 512 > 500
        const BcoColdSplitPlan low_abs = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), /*lead_resumed=*/0, cands,
            /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/512, /*min_gain=*/256);
        CHECK(low_abs.split_at == 0);
    }

    // 9. Long lead suffix reserves half max_read so short followers still coalesce
    {
        const auto pfx = make_tokens(1, 16384);
        const auto lead = concat_tokens(pfx, make_tokens(500000, 12000));
        const auto f1 = concat_tokens(pfx, make_tokens(600000, 200));
        const auto f2 = concat_tokens(pfx, make_tokens(700000, 200));
        const auto f3 = concat_tokens(pfx, make_tokens(800000, 200));
        const std::vector<BcoColdCandidate> cands = {
            {f1.data(), static_cast<int64_t>(f1.size())},
            {f2.data(), static_cast<int64_t>(f2.size())},
            {f3.data(), static_cast<int64_t>(f3.size())},
        };
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
            /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 16384);
        CHECK(plan.shared_followers == 3);
        CHECK(plan.saved_tokens == 16384 * 3);
    }

    // 10. split_at == lead_len - 1 when lead and follower differ only on the last token
    {
        const auto pfx = make_tokens(1, 512);
        auto lead = pfx;
        lead.push_back(999001);
        auto f1 = pfx;
        f1.push_back(999002);
        const std::vector<BcoColdCandidate> cands = {{f1.data(), static_cast<int64_t>(f1.size())}};
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
            /*max_read=*/256, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 512);
        CHECK(plan.split_at == static_cast<int64_t>(lead.size()) - 1);
        CHECK(plan.shared_followers == 1);
        CHECK(plan.saved_tokens == 512);
    }

    // 11. Follower suffixes exceeding remaining max_read budget -> returns empty plan
    {
        const auto pfx = make_tokens(1, 1024);
        const auto lead = concat_tokens(pfx, make_tokens(500000, 200));
        const auto f1 = concat_tokens(pfx, make_tokens(600000, 400));
        const std::vector<BcoColdCandidate> cands = {{f1.data(), static_cast<int64_t>(f1.size())}};
        // max_read=256: lead_rem=199 -> lead_budget=199; f1 suffix_n=399 -> 199+399 > 256 -> 0 fit
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
            /*max_read=*/256, INT64_MAX, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 0 && plan.shared_followers == 0);
    }

    // 12. Stage-1 planned first_most upper bound preserved when Stage-2 first_most grows (e.g. active decode
    //     finishes during Stage 1): max_read=2048, lead n=5120, follower shares [0, 2048) with suffix_n=1200,
    //     Stage-1 first_most=512 -> Stage-2 first_most=2048.
    {
        const auto pfx = make_tokens(1, 2048);
        const auto lead = concat_tokens(pfx, make_tokens(500000, 5120 - 2048));
        const auto f1 = concat_tokens(pfx, make_tokens(600000, 1201));  // suffix_n = 1200
        const std::vector<BcoColdCandidate> cands = {{f1.data(), static_cast<int64_t>(f1.size())}};
        const int64_t max_read = 2048;
        const int64_t planned_first_most = 512;
        const int64_t stage2_unbounded_first_most = 2048;
        const BcoColdSplitPlan plan = plan_bco_cold_prefix_split(
            lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
            max_read, planned_first_most, /*kv_cow_align=*/4, /*min_prefix_len=*/68);
        CHECK(plan.split_at == 2048);
        CHECK(plan.shared_followers == 1);
        CHECK(plan.saved_tokens == 2048);

        const int64_t lead_rem = static_cast<int64_t>(lead.size()) - 1 - plan.split_at;  // 3071
        const int64_t suffix_n = static_cast<int64_t>(f1.size()) - 1 - plan.split_at;    // 1200
        // Without capping by planned_first_most, Stage-2 lead reserve would jump to 1024 and drop f1 (1024+1200 > 2048).
        const int64_t uncapped_reserve =
            strata::poly::bco_stage2_lead_reserve(lead_rem, max_read, stage2_unbounded_first_most);
        CHECK(uncapped_reserve == 1024 && uncapped_reserve + suffix_n > max_read);
        // Preserving min(stage2_first_most, planned_first_most) keeps lead_reserve == 512 so 512 + 1200 <= 2048!
        const int64_t stage2_first_most = std::min<int64_t>(stage2_unbounded_first_most, planned_first_most);
        const int64_t capped_reserve = strata::poly::bco_stage2_lead_reserve(lead_rem, max_read, stage2_first_most);
        CHECK(capped_reserve == 512 && capped_reserve + suffix_n <= max_read);
    }
}

}  // namespace

int main() {
    test_equal_length_lead_and_7_followers();
    test_asymmetric_short_lead_long_followers();
    test_asymmetric_long_lead_short_followers();
    test_asymmetric_mixed_followers_pass2_topup();
    test_lead_at_last_zero_lead_avail();
    test_tiny_budgets();
    test_budget_exceeds_max_read();
    test_mid_drain_abort_leaves_co_done_false();
    test_degenerate_inputs();
    test_no_preempt_total_token_accounting();
    test_cold_split_env_parser();
    test_cold_split_stage2_lead_reserve();
    test_cold_split_planner();
    if (failures) {
        std::fprintf(stderr, "bco_chunk_test: %d FAILED\n", failures);
        return 1;
    }
    std::printf("bco_chunk_test: all tests passed\n");
    return 0;
}
