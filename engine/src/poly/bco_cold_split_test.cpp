// src/poly/bco_cold_split_test.cpp - host-only unit tests for two-stage cold BCO split planner (bco_cold_split.hpp).
#include "bco_cold_split.hpp"

#include <algorithm>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

using strata::poly::bco_allow_cold_fallback;
using strata::poly::bco_stage2_lead_reserve;
using strata::poly::BcoColdCandidate;
using strata::poly::BcoColdSplitPlan;
using strata::poly::parse_bco_cold_prefix_split_env;
using strata::poly::plan_bco_cold_prefix_split;

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "bco_cold_split_test:%d: FAILED: %s\n", line, what);
    ++g_failures;
}
#define CHECK(x) check_impl((x), #x, __LINE__)

// Builds a deterministic token sequence of length `len` sharing `[0, shared)` with `prefix_tag`
// and diverging at `[shared, len)` with a unique `suffix_tag`.
std::vector<int32_t> make_seq(int64_t len, int64_t shared, int32_t prefix_tag, int32_t suffix_tag) {
    std::vector<int32_t> ids(static_cast<size_t>(len));
    const int64_t lim = std::min<int64_t>(len, shared);
    for (int64_t i = 0; i < lim; ++i) {
        ids[static_cast<size_t>(i)] = prefix_tag * 1000000 + static_cast<int32_t>(i);
    }
    for (int64_t i = lim; i < len; ++i) {
        ids[static_cast<size_t>(i)] = suffix_tag * 1000000 + static_cast<int32_t>(i);
    }
    return ids;
}

struct Stage2SimResult {
    size_t attached = 0;
    int64_t wave1_lead_m = 0;
    int64_t wave1_co_sum = 0;
    int64_t wave2_lead_m = 0;
    int lead_waves = 0;
    bool ok = false;
};

// Mirrors serve()'s attach_bco_followers(..., /*is_split_stage=*/true) and Session::generate()'s
// Stage-2 read loop (main.cpp:1850-1855) to verify end-to-end row budgets, forward progress, and
// exact token coverage with zero drops or double-feeds.
Stage2SimResult simulate_stage2(const std::vector<int32_t>& lead_ids,
                                const std::vector<std::vector<int32_t>>& cand_seqs,
                                int64_t split_at,
                                int64_t max_read,
                                int64_t first_most,
                                int64_t piece_most,
                                int64_t co_row_budget = -1) {
    Stage2SimResult res{};
    const int64_t lead_len = static_cast<int64_t>(lead_ids.size());
    const int64_t lead_rem = std::max<int64_t>(0, lead_len - 1 - split_at);
    const int64_t eff_co_budget = co_row_budget > 0 ? std::min<int64_t>(co_row_budget, max_read) : max_read;
    int64_t co_rows = bco_stage2_lead_reserve(lead_rem, max_read, first_most);

    struct CoEntry {
        size_t cand_idx = 0;
        int64_t start_pos = 0;
        int64_t n = 0;
    };
    std::vector<CoEntry> co_read;
    for (size_t j = 0; j < cand_seqs.size(); ++j) {
        const auto& c = cand_seqs[j];
        if (c == lead_ids) continue;
        int64_t lcp = 0;
        const int64_t lim = std::min<int64_t>(split_at, static_cast<int64_t>(c.size()));
        while (lcp < lim && lead_ids[static_cast<size_t>(lcp)] == c[static_cast<size_t>(lcp)]) ++lcp;
        if (split_at <= 0 || lcp != split_at || static_cast<int64_t>(c.size()) < split_at + 1) continue;
        const int64_t suffix_n = static_cast<int64_t>(c.size()) - split_at - 1;
        if (suffix_n < 0 || co_rows + suffix_n > eff_co_budget) continue;
        co_rows += suffix_n;
        ++res.attached;
        if (suffix_n > 0) {
            co_read.push_back({j, split_at, suffix_n});
        }
    }

    // Stage 1 already read [0, split_at) of Lead and forked it to every attached follower.
    std::vector<int32_t> lead_fed(lead_ids.begin(), lead_ids.begin() + static_cast<std::ptrdiff_t>(split_at));
    std::vector<std::vector<int32_t>> co_fed(co_read.size());
    std::vector<size_t> co_cand_idx(co_read.size());
    for (size_t k = 0; k < co_read.size(); ++k) {
        co_cand_idx[k] = co_read[k].cand_idx;
        const auto& c = cand_seqs[co_cand_idx[k]];
        co_fed[k].assign(c.begin(), c.begin() + static_cast<std::ptrdiff_t>(split_at));
    }

    const int64_t most = piece_most > 0 ? piece_most : INT64_MAX;
    bool co_done = co_read.empty();
    for (int64_t i = split_at; i < lead_len;) {
        const bool last = (i == lead_len - 1);
        if (!last) {
            const int64_t text_run = (lead_len - 1) - i;
            int64_t m = std::min<int64_t>({text_run, max_read, most});
            int64_t co_sum = 0;
            if (!co_read.empty()) {
                for (const CoEntry& cr : co_read) co_sum += cr.n;
                const int64_t max_lead = std::max<int64_t>(0, max_read - co_sum);
                if (m > max_lead) m = max_lead;
                CHECK(m >= 1);
                CHECK(m + co_sum <= max_read);
                CHECK(m + co_sum <= eff_co_budget);
            }
            CHECK(m >= 1);
            if (res.lead_waves == 0) {
                res.wave1_lead_m = m;
                res.wave1_co_sum = co_sum;
                CHECK(m + co_sum <= eff_co_budget);
            }
            ++res.lead_waves;
            if (res.lead_waves == 2) res.wave2_lead_m = m;
            for (int64_t t = 0; t < m; ++t) {
                lead_fed.push_back(lead_ids[static_cast<size_t>(i + t)]);
            }
            if (!co_read.empty()) {
                for (size_t k = 0; k < co_read.size(); ++k) {
                    const auto& c = cand_seqs[co_read[k].cand_idx];
                    for (int64_t t = 0; t < co_read[k].n; ++t) {
                        co_fed[k].push_back(c[static_cast<size_t>(co_read[k].start_pos + t)]);
                    }
                }
                co_done = true;
                co_read.clear();
            }
            i += m;
        } else {
            if (!co_read.empty()) {
                int64_t co_sum = 0;
                for (const CoEntry& cr : co_read) co_sum += cr.n;
                CHECK(co_sum <= max_read);
                CHECK(co_sum <= eff_co_budget);
                res.wave1_lead_m = 0;
                res.wave1_co_sum = co_sum;
                for (size_t k = 0; k < co_read.size(); ++k) {
                    const auto& c = cand_seqs[co_read[k].cand_idx];
                    for (int64_t t = 0; t < co_read[k].n; ++t) {
                        co_fed[k].push_back(c[static_cast<size_t>(co_read[k].start_pos + t)]);
                    }
                }
                co_done = true;
                co_read.clear();
            }
            lead_fed.push_back(lead_ids[static_cast<size_t>(i)]);
            ++i;
        }
    }

    bool all_match = co_done && (lead_fed == lead_ids);
    for (size_t k = 0; k < co_fed.size(); ++k) {
        const auto& c = cand_seqs[co_cand_idx[k]];
        const bool eq = (static_cast<int64_t>(co_fed[k].size()) == static_cast<int64_t>(c.size()) - 1) &&
                        std::equal(co_fed[k].begin(), co_fed[k].end(), c.begin());
        if (!eq) all_match = false;
    }
    res.ok = all_match;
    return res;
}

void test_env_parser() {
    CHECK(!parse_bco_cold_prefix_split_env(nullptr));
    CHECK(!parse_bco_cold_prefix_split_env(""));
    CHECK(!parse_bco_cold_prefix_split_env("   \t\r\n\v\f"));
    CHECK(!parse_bco_cold_prefix_split_env("0"));
    CHECK(!parse_bco_cold_prefix_split_env("false"));
    CHECK(!parse_bco_cold_prefix_split_env("FALSE"));
    CHECK(!parse_bco_cold_prefix_split_env("off"));
    CHECK(!parse_bco_cold_prefix_split_env("OFF"));
    CHECK(!parse_bco_cold_prefix_split_env("no"));
    CHECK(!parse_bco_cold_prefix_split_env("NO"));
    CHECK(!parse_bco_cold_prefix_split_env("2"));
    CHECK(!parse_bco_cold_prefix_split_env("10"));
    CHECK(!parse_bco_cold_prefix_split_env("truee"));
    CHECK(!parse_bco_cold_prefix_split_env("yes!"));
    CHECK(!parse_bco_cold_prefix_split_env("on1"));

    CHECK(parse_bco_cold_prefix_split_env("1"));
    CHECK(parse_bco_cold_prefix_split_env(" 1 "));
    CHECK(parse_bco_cold_prefix_split_env("\t1\r\n"));
    CHECK(parse_bco_cold_prefix_split_env("on"));
    CHECK(parse_bco_cold_prefix_split_env("ON"));
    CHECK(parse_bco_cold_prefix_split_env("On"));
    CHECK(parse_bco_cold_prefix_split_env("  on\v"));
    CHECK(parse_bco_cold_prefix_split_env("true"));
    CHECK(parse_bco_cold_prefix_split_env("TRUE"));
    CHECK(parse_bco_cold_prefix_split_env("True"));
    CHECK(parse_bco_cold_prefix_split_env("\tTrUe\f"));
    CHECK(parse_bco_cold_prefix_split_env("yes"));
    CHECK(parse_bco_cold_prefix_split_env("YES"));
    CHECK(parse_bco_cold_prefix_split_env("Yes"));
    CHECK(parse_bco_cold_prefix_split_env("  yEs  "));
}

void test_allow_cold_fallback() {
    // fork_pos <= 0 always allows cold fallback regardless of lcp.
    CHECK(bco_allow_cold_fallback(0, 0));
    CHECK(bco_allow_cold_fallback(0, 4096));
    CHECK(bco_allow_cold_fallback(-1, 4096));

    // fork_pos > 0 guards against cold downgrade when lcp >= min_prefix_guard.
    CHECK(bco_allow_cold_fallback(4150, 0));
    CHECK(bco_allow_cold_fallback(4150, 255));
    CHECK(!bco_allow_cold_fallback(4150, 256));
    CHECK(!bco_allow_cold_fallback(4150, 4096));
    CHECK(!bco_allow_cold_fallback(1, 256));

    // Custom min_prefix_guard.
    CHECK(bco_allow_cold_fallback(4150, 1023, 1024));
    CHECK(!bco_allow_cold_fallback(4150, 1024, 1024));
    CHECK(!bco_allow_cold_fallback(4150, 2048, 1024));
}

void test_stage2_lead_reserve_edges() {
    // Zero / negative lead_rem or max_read -> 0.
    CHECK(bco_stage2_lead_reserve(0, 8192, 8192) == 0);
    CHECK(bco_stage2_lead_reserve(-1, 8192, 8192) == 0);
    CHECK(bco_stage2_lead_reserve(-1000, 8192, INT64_MAX) == 0);
    CHECK(bco_stage2_lead_reserve(5500, 0, 8192) == 0);
    CHECK(bco_stage2_lead_reserve(5500, -8192, 8192) == 0);
    CHECK(bco_stage2_lead_reserve(0, 0, 0) == 0);
    CHECK(bco_stage2_lead_reserve(-5, -5, -5) == 0);

    // Full-wave budget (first_most <= 0 || first_most >= max_read): reserves minimum 1 row for Lead.
    CHECK(bco_stage2_lead_reserve(1, 1, 1) == 1);
    CHECK(bco_stage2_lead_reserve(100, 1, 0) == 1);
    CHECK(bco_stage2_lead_reserve(100, 1, -1) == 1);
    CHECK(bco_stage2_lead_reserve(5499, 8192, 8192) == 1);
    CHECK(bco_stage2_lead_reserve(5499, 8192, 8193) == 1);
    CHECK(bco_stage2_lead_reserve(5499, 8192, INT64_MAX) == 1);
    CHECK(bco_stage2_lead_reserve(5499, 8192, 0) == 1);
    CHECK(bco_stage2_lead_reserve(5499, 8192, -4096) == 1);
    CHECK(bco_stage2_lead_reserve(16384, 8192, 8192) == 1);
    CHECK(bco_stage2_lead_reserve(INT64_MAX, 8192, INT64_MAX) == 1);

    // Fair-capped budget (0 < first_most < max_read): preserves min(lead_rem, first_most) (byte-identical to baseline).
    for (int64_t fm : {int64_t{256}, int64_t{512}, int64_t{2048}, int64_t{6000}}) {
        CHECK(bco_stage2_lead_reserve(5903, 8192, fm) == std::min<int64_t>(5903, fm));
        CHECK(bco_stage2_lead_reserve(100, 8192, fm) == 100);
        CHECK(bco_stage2_lead_reserve(fm, 8192, fm) == fm);
        CHECK(bco_stage2_lead_reserve(fm + 1, 8192, fm) == fm);
    }

    // max_read == 1 with lead_rem > 0: reserve == 1, so suffix_n == 0 fits and suffix_n >= 1 is rejected;
    // plan_bco_cold_prefix_split() rejects max_read < 2 outright.
    {
        const int64_t r = bco_stage2_lead_reserve(100, /*max_read=*/1, /*first_most=*/1);
        CHECK(r == 1);
        CHECK(r + 0 <= 1);
        CHECK(r + 1 > 1);

        const auto lead = make_seq(600, 512, 1, 2);
        const auto cand = make_seq(513, 512, 1, 3);  // suffix_n == 0 at sp=512
        const std::vector<BcoColdCandidate> cands = {{cand.data(), static_cast<int64_t>(cand.size())}};
        const BcoColdSplitPlan plan =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
                                       /*max_read=*/1, /*lead_first_most=*/1, /*kv_cow_align=*/1,
                                       /*min_prefix_len=*/256);
        CHECK(plan.split_at == 0 && plan.shared_followers == 0 && plan.saved_tokens == 0);
    }
}

void test_2x32k_metal_long_suffix() {
    // 2x32K Metal case: lead_len=34471, cand_len=34493, shared=28971
    // => lead_rem=5499, suffix_n=5521, max_read=8192 (lead_rem + suffix_n = 11020 > 8192).
    const auto lead = make_seq(34471, 28971, 1, 2);
    const auto cand = make_seq(34493, 28971, 1, 3);
    const std::vector<BcoColdCandidate> cands = {{cand.data(), static_cast<int64_t>(cand.size())}};

    const BcoColdSplitPlan plan =
        plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), /*lead_resumed=*/0, cands,
                                   /*max_read=*/8192, /*lead_first_most=*/INT64_MAX, /*kv_cow_align=*/1,
                                   /*min_prefix_len=*/256);
    CHECK(plan.split_at == 28971);
    CHECK(plan.shared_followers == 1);
    CHECK(plan.saved_tokens == 28971);

    const Stage2SimResult sim =
        simulate_stage2(lead, {cand}, plan.split_at, /*max_read=*/8192, INT64_MAX, INT64_MAX);
    CHECK(sim.ok);
    CHECK(sim.attached == 1);
    CHECK(sim.wave1_lead_m == 2671);
    CHECK(sim.wave1_co_sum == 5521);
    CHECK(sim.wave1_lead_m + sim.wave1_co_sum == 8192);
    CHECK(sim.wave2_lead_m == 2828);
    CHECK(sim.lead_waves == 2);

    // Full-wave boundary inputs (first_most == max_read, first_most <= 0) also unlock 2x32K.
    for (int64_t fm : {int64_t{8192}, int64_t{0}, int64_t{-1}}) {
        const BcoColdSplitPlan p =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
                                       /*max_read=*/8192, fm, /*kv_cow_align=*/1, /*min_prefix_len=*/256);
        CHECK(p.split_at == 28971 && p.shared_followers == 1 && p.saved_tokens == 28971);
    }

    // Sub-max_read first_most=2048 reserves min(5499, 2048) = 2048:
    //   - Uncapped co_row_budget=8192 (non-fair piece slice): 2048 + 5521 = 7569 <= 8192 fits in 3 Lead waves.
    //   - Fair-capped co_row_budget=2048 (active writer): 2048 + 5521 > 2048 rejects follower, keeping Wave 1 <= 2048.
    const BcoColdSplitPlan plan_capped =
        plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
                                   /*max_read=*/8192, /*lead_first_most=*/2048, /*kv_cow_align=*/1,
                                   /*min_prefix_len=*/256);
    CHECK(plan_capped.split_at == 28971 && plan_capped.shared_followers == 1 && plan_capped.saved_tokens == 28971);
    const Stage2SimResult sim_capped =
        simulate_stage2(lead, {cand}, plan_capped.split_at, /*max_read=*/8192, /*first_most=*/2048,
                        /*piece_most=*/2048, /*co_row_budget=*/8192);
    CHECK(sim_capped.ok);
    CHECK(sim_capped.attached == 1);
    CHECK(sim_capped.wave1_lead_m == 2048);
    CHECK(sim_capped.wave1_co_sum == 5521);
    CHECK(sim_capped.wave2_lead_m == 2048);
    CHECK(sim_capped.lead_waves == 3);  // 2048 + 2048 + 1403 == 5499

    const Stage2SimResult sim_fair_2048 =
        simulate_stage2(lead, {cand}, plan_capped.split_at, /*max_read=*/8192, /*first_most=*/2048,
                        /*piece_most=*/2048, /*co_row_budget=*/2048);
    CHECK(sim_fair_2048.ok);
    CHECK(sim_fair_2048.attached == 0);
    CHECK(sim_fair_2048.wave1_lead_m == 2048);
    CHECK(sim_fair_2048.wave1_co_sum == 0);
    CHECK(sim_fair_2048.wave1_lead_m + sim_fair_2048.wave1_co_sum == 2048);

    // Sub-max_read first_most=6000 reserves min(5499, 6000) = 5499; 5499 + 5521 > 8192 rejects (baseline parity).
    const BcoColdSplitPlan plan_6000 =
        plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
                                   /*max_read=*/8192, /*lead_first_most=*/6000, /*kv_cow_align=*/1,
                                   /*min_prefix_len=*/256);
    CHECK(plan_6000.split_at == 0 && plan_6000.shared_followers == 0 && plan_6000.saved_tokens == 0);
}

void test_fair_capped_active_writer_budget() {
    // Active-writer fairness (bco_fair_capped: co_row_budget = first_most < max_read = 8192).
    // Preserving min(lead_rem, first_most) guarantees Wave 1 never exceeds co_row_budget.
    constexpr int64_t kMaxRead = 8192;
    constexpr int64_t kShared = 1024;

    // 1. Exact reviewer regression case & sweep across first_most in {256, 512, 2048, 6000}:
    //    lead_rem = 5903, suffix_n = first_most - 1 (e.g. 255 for first_most = 256):
    //    must NOT admit follower (reserve + suffix_n > co_row_budget), and Wave 1 obeys m + co_sum <= co_row_budget.
    for (int64_t fm : {int64_t{256}, int64_t{512}, int64_t{2048}, int64_t{6000}}) {
        const int64_t lead_rem = 5903;
        const int64_t expected_reserve = std::min<int64_t>(lead_rem, fm);
        CHECK(bco_stage2_lead_reserve(lead_rem, kMaxRead, fm) == expected_reserve);

        const auto lead = make_seq(kShared + lead_rem + 1, kShared, 1, 2);
        const auto cand = make_seq(kShared + (fm - 1) + 1, kShared, 1, 3);
        const Stage2SimResult sim =
            simulate_stage2(lead, {cand}, kShared, kMaxRead, /*first_most=*/fm, /*piece_most=*/fm,
                            /*co_row_budget=*/fm);
        CHECK(sim.ok);
        CHECK(sim.attached == 0);
        CHECK(sim.wave1_lead_m == expected_reserve);
        CHECK(sim.wave1_co_sum == 0);
        CHECK(sim.wave1_lead_m + sim.wave1_co_sum <= fm);

        // 2. Exact fit under fair cap: lead_rem = 100, suffix_n = fm - 100 (e.g. 156 for fm = 256)
        //    => 100 + (fm - 100) == fm <= co_row_budget -> admitted, Wave 1 executes exactly fm tokens.
        const int64_t fit_suffix = fm - 100;
        const auto lead_short = make_seq(kShared + 100 + 1, kShared, 1, 2);
        const auto cand_fit = make_seq(kShared + fit_suffix + 1, kShared, 1, 3);
        const std::vector<BcoColdCandidate> cands_fit = {
            {cand_fit.data(), static_cast<int64_t>(cand_fit.size())},
        };
        const BcoColdSplitPlan plan_fit =
            plan_bco_cold_prefix_split(lead_short.data(), static_cast<int64_t>(lead_short.size()), 0, cands_fit,
                                       kMaxRead, /*lead_first_most=*/fm, /*kv_cow_align=*/64,
                                       /*min_prefix_len=*/256);
        CHECK(plan_fit.split_at == kShared && plan_fit.shared_followers == 1 && plan_fit.saved_tokens == kShared);

        const Stage2SimResult sim_fit =
            simulate_stage2(lead_short, {cand_fit}, kShared, kMaxRead, /*first_most=*/fm, /*piece_most=*/fm,
                            /*co_row_budget=*/fm);
        CHECK(sim_fit.ok);
        CHECK(sim_fit.attached == 1);
        CHECK(sim_fit.wave1_lead_m == 100);
        CHECK(sim_fit.wave1_co_sum == fit_suffix);
        CHECK(sim_fit.wave1_lead_m + sim_fit.wave1_co_sum == fm);
        CHECK(sim_fit.lead_waves == 1);

        // 3. Off-by-one overflow under fair cap: lead_rem = 100, suffix_n = fm - 99 -> rejected.
        const auto cand_over = make_seq(kShared + (fit_suffix + 1) + 1, kShared, 1, 4);
        const Stage2SimResult sim_over =
            simulate_stage2(lead_short, {cand_over}, kShared, kMaxRead, /*first_most=*/fm, /*piece_most=*/fm,
                            /*co_row_budget=*/fm);
        CHECK(sim_over.ok);
        CHECK(sim_over.attached == 0);
        CHECK(sim_over.wave1_lead_m == 100);
        CHECK(sim_over.wave1_co_sum == 0);
        CHECK(sim_over.wave1_lead_m + sim_over.wave1_co_sum <= fm);
    }

    // 4. lead_rem == 0 under fair cap fm = 256: suffix_n == 256 fits, suffix_n == 257 rejected.
    {
        const auto lead_zero = make_seq(kShared + 1, kShared, 1, 2);
        const auto cand_256 = make_seq(kShared + 256 + 1, kShared, 1, 3);
        const Stage2SimResult sim_256 =
            simulate_stage2(lead_zero, {cand_256}, kShared, kMaxRead, /*first_most=*/256, /*piece_most=*/256,
                            /*co_row_budget=*/256);
        CHECK(sim_256.ok);
        CHECK(sim_256.attached == 1);
        CHECK(sim_256.wave1_lead_m == 0);
        CHECK(sim_256.wave1_co_sum == 256);

        const auto cand_257 = make_seq(kShared + 257 + 1, kShared, 1, 4);
        const Stage2SimResult sim_257 =
            simulate_stage2(lead_zero, {cand_257}, kShared, kMaxRead, /*first_most=*/256, /*piece_most=*/256,
                            /*co_row_budget=*/256);
        CHECK(sim_257.ok);
        CHECK(sim_257.attached == 0);
        CHECK(sim_257.wave1_co_sum == 0);
    }
}

void test_2x8k_single_wave() {
    // 2x8K case: lead_rem=1671, suffix_n=1133, max_read=8192 -> packs completely in Wave 1.
    constexpr int64_t kShared = 6520;
    const auto lead = make_seq(kShared + 1671 + 1, kShared, 1, 2);
    const auto cand = make_seq(kShared + 1133 + 1, kShared, 1, 3);
    const std::vector<BcoColdCandidate> cands = {{cand.data(), static_cast<int64_t>(cand.size())}};

    const BcoColdSplitPlan plan =
        plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
                                   /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/1, /*min_prefix_len=*/256);
    CHECK(plan.split_at == kShared);
    CHECK(plan.shared_followers == 1);
    CHECK(plan.saved_tokens == kShared);

    const Stage2SimResult sim = simulate_stage2(lead, {cand}, plan.split_at, 8192, INT64_MAX, INT64_MAX);
    CHECK(sim.ok);
    CHECK(sim.attached == 1);
    CHECK(sim.wave1_lead_m == 1671);
    CHECK(sim.wave1_co_sum == 1133);
    CHECK(sim.wave1_lead_m + sim.wave1_co_sum == 2804);
    CHECK(sim.lead_waves == 1);
}

void test_c4_multi_follower() {
    // C=4 case: lead_rem=5500, 3 followers with suffix_n=2500 each, max_read=8192
    // => 1 + 7500 = 7501 <= 8192 admits all 3 followers; Wave 1 m = 692, Wave 2 = 4808.
    constexpr int64_t kShared = 28971;
    const auto lead = make_seq(kShared + 5500 + 1, kShared, 1, 2);
    const auto f1 = make_seq(kShared + 2500 + 1, kShared, 1, 3);
    const auto f2 = make_seq(kShared + 2500 + 1, kShared, 1, 4);
    const auto f3 = make_seq(kShared + 2500 + 1, kShared, 1, 5);
    const std::vector<BcoColdCandidate> cands = {
        {f1.data(), static_cast<int64_t>(f1.size())},
        {f2.data(), static_cast<int64_t>(f2.size())},
        {f3.data(), static_cast<int64_t>(f3.size())},
    };

    const BcoColdSplitPlan plan =
        plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands,
                                   /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/1, /*min_prefix_len=*/256);
    CHECK(plan.split_at == kShared);
    CHECK(plan.shared_followers == 3);
    CHECK(plan.saved_tokens == kShared * 3);

    const Stage2SimResult sim = simulate_stage2(lead, {f1, f2, f3}, plan.split_at, 8192, INT64_MAX, INT64_MAX);
    CHECK(sim.ok);
    CHECK(sim.attached == 3);
    CHECK(sim.wave1_co_sum == 7500);
    CHECK(sim.wave1_lead_m == 692);
    CHECK(sim.wave1_lead_m + sim.wave1_co_sum == 8192);
    CHECK(sim.wave2_lead_m == 4808);
    CHECK(sim.lead_waves == 2);

    // Adding a 4th follower (suffix_n=2500) would require 1 + 10000 > 8192 -> still admits 3, rejects 4th.
    const auto f4 = make_seq(kShared + 2500 + 1, kShared, 1, 6);
    std::vector<BcoColdCandidate> cands4 = cands;
    cands4.push_back({f4.data(), static_cast<int64_t>(f4.size())});
    const BcoColdSplitPlan plan4 =
        plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands4,
                                   /*max_read=*/8192, INT64_MAX, /*kv_cow_align=*/1, /*min_prefix_len=*/256);
    CHECK(plan4.split_at == kShared);
    CHECK(plan4.shared_followers == 3);
    CHECK(plan4.saved_tokens == kShared * 3);
}

void test_budget_boundaries_and_fail_closed() {
    constexpr int64_t kMaxRead = 8192;
    constexpr int64_t kShared = 1024;

    // 1. Exact boundary suffix_n == max_read - 1 with lead_rem > 0 -> admitted (1 + 8191 == 8192).
    {
        const auto lead = make_seq(kShared + 500 + 1, kShared, 1, 2);
        const auto cand = make_seq(kShared + (kMaxRead - 1) + 1, kShared, 1, 3);
        const std::vector<BcoColdCandidate> cands = {{cand.data(), static_cast<int64_t>(cand.size())}};
        const BcoColdSplitPlan plan =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands, kMaxRead,
                                       INT64_MAX, 1, 256);
        CHECK(plan.split_at == kShared);
        CHECK(plan.shared_followers == 1);
        CHECK(plan.saved_tokens == kShared);

        const Stage2SimResult sim = simulate_stage2(lead, {cand}, plan.split_at, kMaxRead, INT64_MAX, INT64_MAX);
        CHECK(sim.ok);
        CHECK(sim.attached == 1);
        CHECK(sim.wave1_lead_m == 1);
        CHECK(sim.wave1_co_sum == kMaxRead - 1);
        CHECK(sim.wave2_lead_m == 499);
        CHECK(sim.lead_waves == 2);
    }

    // 2. Fail-closed overflow: suffix_n == max_read and suffix_n == 10000 > max_read (lead_rem > 0) -> rejected.
    for (int64_t overflow_suffix : {kMaxRead, int64_t{10000}}) {
        const auto lead = make_seq(kShared + 500 + 1, kShared, 1, 2);
        const auto cand = make_seq(kShared + overflow_suffix + 1, kShared, 1, 3);
        const std::vector<BcoColdCandidate> cands = {{cand.data(), static_cast<int64_t>(cand.size())}};
        const BcoColdSplitPlan plan =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands, kMaxRead,
                                       INT64_MAX, 1, 256);
        CHECK(plan.split_at == 0);
        CHECK(plan.shared_followers == 0);
        CHECK(plan.saved_tokens == 0);
    }

    // 3. lead_rem == 0 (sp == lead_len - 1): reserve == 0 -> suffix_n == max_read admitted, max_read + 1 rejected.
    {
        CHECK(bco_stage2_lead_reserve(0, kMaxRead, kMaxRead) == 0);
        const auto lead = make_seq(kShared + 1, kShared, 1, 2);  // lead_len - 1 == kShared -> lead_rem == 0
        const auto cand_fit = make_seq(kShared + kMaxRead + 1, kShared, 1, 3);
        const std::vector<BcoColdCandidate> cands_fit = {
            {cand_fit.data(), static_cast<int64_t>(cand_fit.size())},
        };
        const BcoColdSplitPlan plan_fit =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands_fit, kMaxRead,
                                       INT64_MAX, 64, 256);
        CHECK(plan_fit.split_at == kShared);
        CHECK(plan_fit.shared_followers == 1);
        CHECK(plan_fit.saved_tokens == kShared);

        const Stage2SimResult sim_fit =
            simulate_stage2(lead, {cand_fit}, plan_fit.split_at, kMaxRead, INT64_MAX, INT64_MAX);
        CHECK(sim_fit.ok);
        CHECK(sim_fit.attached == 1);
        CHECK(sim_fit.wave1_lead_m == 0);
        CHECK(sim_fit.wave1_co_sum == kMaxRead);
        CHECK(sim_fit.lead_waves == 0);

        const auto cand_over = make_seq(kShared + kMaxRead + 2, kShared, 1, 4);  // suffix_n == max_read + 1
        const std::vector<BcoColdCandidate> cands_over = {
            {cand_over.data(), static_cast<int64_t>(cand_over.size())},
        };
        const BcoColdSplitPlan plan_over =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands_over, kMaxRead,
                                       INT64_MAX, 64, 256);
        CHECK(plan_over.split_at == 0);
        CHECK(plan_over.shared_followers == 0);
        CHECK(plan_over.saved_tokens == 0);
    }
}

void test_duplicates_alignment_tiebreak_and_guards() {
    // 1. Exact duplicate skipping vs same-length candidate differing only in final token.
    {
        const auto lead = make_seq(1025, 1024, 1, 2);
        const std::vector<int32_t> exact_dup = lead;
        std::vector<int32_t> last_tok_diff = lead;
        last_tok_diff.back() += 777;

        const std::vector<BcoColdCandidate> dup_only = {
            {exact_dup.data(), static_cast<int64_t>(exact_dup.size())},
        };
        const BcoColdSplitPlan p_dup =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, dup_only, 8192,
                                       INT64_MAX, 64, 256);
        CHECK(p_dup.split_at == 0 && p_dup.shared_followers == 0 && p_dup.saved_tokens == 0);

        const std::vector<BcoColdCandidate> with_diff = {
            {exact_dup.data(), static_cast<int64_t>(exact_dup.size())},
            {last_tok_diff.data(), static_cast<int64_t>(last_tok_diff.size())},
        };
        const BcoColdSplitPlan p_diff =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, with_diff, 8192,
                                       INT64_MAX, 64, 256);
        CHECK(p_diff.split_at == 1024);
        CHECK(p_diff.shared_followers == 1);
        CHECK(p_diff.saved_tokens == 1024);
    }

    // 2. kv_cow_align rounding down to aligned boundary, sub-alignment rejection, and <= 0 clamp to 1.
    {
        const auto lead = make_seq(2000, 1000, 1, 2);
        const auto cand = make_seq(2100, 1000, 1, 3);
        const std::vector<BcoColdCandidate> cands = {{cand.data(), static_cast<int64_t>(cand.size())}};

        const BcoColdSplitPlan p_align =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands, 8192,
                                       INT64_MAX, /*kv_cow_align=*/256, /*min_prefix_len=*/256);
        CHECK(p_align.split_at == 768);  // (1000 / 256) * 256
        CHECK(p_align.shared_followers == 1);
        CHECK(p_align.saved_tokens == 768);

        const BcoColdSplitPlan p_zero_align =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands, 8192,
                                       INT64_MAX, /*kv_cow_align=*/0, /*min_prefix_len=*/256);
        CHECK(p_zero_align.split_at == 1000);
        CHECK(p_zero_align.shared_followers == 1);
        CHECK(p_zero_align.saved_tokens == 1000);

        const auto short_lead = make_seq(500, 255, 1, 2);
        const auto short_cand = make_seq(500, 255, 1, 3);
        const std::vector<BcoColdCandidate> short_cands = {
            {short_cand.data(), static_cast<int64_t>(short_cand.size())},
        };
        const BcoColdSplitPlan p_sub_align =
            plan_bco_cold_prefix_split(short_lead.data(), static_cast<int64_t>(short_lead.size()), 0, short_cands,
                                       8192, INT64_MAX, /*kv_cow_align=*/256, /*min_prefix_len=*/1, /*min_gain=*/1);
        CHECK(p_sub_align.split_at == 0 && p_sub_align.shared_followers == 0 && p_sub_align.saved_tokens == 0);
    }

    // 3. Tie-breaking on larger split_at (independent of candidate ordering) + partial-warm lead_resumed.
    {
        const auto lead = make_seq(4096, 2048, 1, 2);
        const auto cand_a = make_seq(3000, 2048, 1, 3);  // shares 2048
        const auto cand_b = make_seq(3000, 1024, 1, 4);  // shares 1024
        // At sp=1024: 2 followers -> saved = 2048; at sp=2048: 1 follower -> saved = 2048 -> prefer sp=2048.
        const std::vector<BcoColdCandidate> order_ab = {
            {cand_a.data(), static_cast<int64_t>(cand_a.size())},
            {cand_b.data(), static_cast<int64_t>(cand_b.size())},
        };
        const std::vector<BcoColdCandidate> order_ba = {
            {cand_b.data(), static_cast<int64_t>(cand_b.size())},
            {cand_a.data(), static_cast<int64_t>(cand_a.size())},
        };
        const BcoColdSplitPlan pab =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, order_ab, 8192,
                                       INT64_MAX, 64, 256);
        const BcoColdSplitPlan pba =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, order_ba, 8192,
                                       INT64_MAX, 64, 256);
        CHECK(pab.split_at == 2048 && pab.shared_followers == 1 && pab.saved_tokens == 2048);
        CHECK(pba.split_at == 2048 && pba.shared_followers == 1 && pba.saved_tokens == 2048);

        // Strictly larger saved_tokens beats larger split_at: sp=1536 x 2 = 3072 > sp=2048 x 1 = 2048.
        const auto cand_c = make_seq(3000, 1536, 1, 5);
        const std::vector<BcoColdCandidate> cands_ac = {
            {cand_a.data(), static_cast<int64_t>(cand_a.size())},
            {cand_c.data(), static_cast<int64_t>(cand_c.size())},
        };
        const BcoColdSplitPlan pac =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), 0, cands_ac, 8192,
                                       INT64_MAX, 64, 256);
        CHECK(pac.split_at == 1536 && pac.shared_followers == 2 && pac.saved_tokens == 3072);

        // Partial-warm lead_resumed = 512:
        //   sp=1024 -> (1024 - 512) * 2 = 1024; sp=1536 -> (1536 - 512) * 1 = 1024 -> tie breaks to 1536.
        const std::vector<BcoColdCandidate> cands_bc = {
            {cand_b.data(), static_cast<int64_t>(cand_b.size())},
            {cand_c.data(), static_cast<int64_t>(cand_c.size())},
        };
        const BcoColdSplitPlan p_warm =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), /*lead_resumed=*/512,
                                       cands_bc, 8192, INT64_MAX, 64, 256);
        CHECK(p_warm.split_at == 1536 && p_warm.shared_followers == 1 && p_warm.saved_tokens == 1024);

        // min_gain rejection: lead_resumed = 1800, cand_a alcp = 2048 -> gain = 248 < 256.
        const std::vector<BcoColdCandidate> cands_a_only = {
            {cand_a.data(), static_cast<int64_t>(cand_a.size())},
        };
        const BcoColdSplitPlan p_low_gain =
            plan_bco_cold_prefix_split(lead.data(), static_cast<int64_t>(lead.size()), /*lead_resumed=*/1800,
                                       cands_a_only, 8192, INT64_MAX, 64, 256, /*min_gain=*/256);
        CHECK(p_low_gain.split_at == 0 && p_low_gain.shared_followers == 0 && p_low_gain.saved_tokens == 0);
    }

    // 4. Invalid / defensive inputs return empty plan cleanly.
    {
        const auto lead = make_seq(1024, 512, 1, 2);
        const auto cand = make_seq(1024, 512, 1, 3);
        const std::vector<BcoColdCandidate> cands = {{cand.data(), static_cast<int64_t>(cand.size())}};

        auto is_empty = [](const BcoColdSplitPlan& p) {
            return p.split_at == 0 && p.saved_tokens == 0 && p.shared_followers == 0;
        };
        CHECK(is_empty(plan_bco_cold_prefix_split(nullptr, 1024, 0, cands, 8192, INT64_MAX, 1, 256)));
        CHECK(is_empty(plan_bco_cold_prefix_split(lead.data(), 1, 0, cands, 8192, INT64_MAX, 1, 1)));
        CHECK(is_empty(plan_bco_cold_prefix_split(lead.data(), 1024, -1, cands, 8192, INT64_MAX, 1, 256)));
        CHECK(is_empty(plan_bco_cold_prefix_split(lead.data(), 1024, 1023, cands, 8192, INT64_MAX, 1, 256)));
        CHECK(is_empty(plan_bco_cold_prefix_split(lead.data(), 1024, 0, {}, 8192, INT64_MAX, 1, 256)));
        CHECK(is_empty(plan_bco_cold_prefix_split(lead.data(), 1024, 0, {{nullptr, 1024}, {cand.data(), 1}}, 8192,
                                                  INT64_MAX, 1, 1)));
        CHECK(is_empty(plan_bco_cold_prefix_split(lead.data(), 1024, 0, cands, 8192, INT64_MAX, 1,
                                                  /*min_prefix_len=*/600)));
    }
}

}  // namespace

int main() {
    test_env_parser();
    test_allow_cold_fallback();
    test_stage2_lead_reserve_edges();
    test_2x32k_metal_long_suffix();
    test_fair_capped_active_writer_budget();
    test_2x8k_single_wave();
    test_c4_multi_follower();
    test_budget_boundaries_and_fail_closed();
    test_duplicates_alignment_tiebreak_and_guards();
    if (g_failures != 0) {
        std::fprintf(stderr, "bco_cold_split_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("bco_cold_split_test: PASS\n");
    return 0;
}
