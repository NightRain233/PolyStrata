// src/poly/solo_df2_leviathan_test.cpp - host-only tests for solo DFlash2 + Leviathan helpers.
#include "solo_df2_leviathan.hpp"

#include <cstdint>
#include <cstdio>
#include <vector>

using strata::poly::parse_leviathan_dcut_env;
using strata::poly::run_solo_df2_leviathan_verify;
using strata::poly::should_use_solo_dcut;
using strata::poly::SoloDf2LeviathanResult;

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "solo_df2_leviathan_test:%d: FAILED: %s\n", line, what);
    ++failures;
}
#define CHECK(x) check((x), #x, __LINE__)

void test_parse_leviathan_dcut_env() {
    // Default OFF: nullptr, empty, whitespace-only.
    CHECK(!parse_leviathan_dcut_env(nullptr));
    CHECK(!parse_leviathan_dcut_env(""));
    CHECK(!parse_leviathan_dcut_env("   "));
    CHECK(!parse_leviathan_dcut_env("\t\r\n"));

    // Explicit disable / unrecognized / long strings stay OFF.
    CHECK(!parse_leviathan_dcut_env("0"));
    CHECK(!parse_leviathan_dcut_env("off"));
    CHECK(!parse_leviathan_dcut_env("OFF"));
    CHECK(!parse_leviathan_dcut_env("Off"));
    CHECK(!parse_leviathan_dcut_env("false"));
    CHECK(!parse_leviathan_dcut_env("FALSE"));
    CHECK(!parse_leviathan_dcut_env("False"));
    CHECK(!parse_leviathan_dcut_env("no"));
    CHECK(!parse_leviathan_dcut_env("NO"));
    CHECK(!parse_leviathan_dcut_env("No"));
    CHECK(!parse_leviathan_dcut_env(" 0 "));
    CHECK(!parse_leviathan_dcut_env("\tOFF\n"));
    CHECK(!parse_leviathan_dcut_env("  false "));
    CHECK(!parse_leviathan_dcut_env("2"));
    CHECK(!parse_leviathan_dcut_env("01"));
    CHECK(!parse_leviathan_dcut_env("on1"));
    CHECK(!parse_leviathan_dcut_env("truthy"));
    CHECK(!parse_leviathan_dcut_env("0123456789abcdef0123456789"));

    // Explicit opt-in values (case-insensitive, optional surrounding ASCII whitespace).
    CHECK(parse_leviathan_dcut_env("1"));
    CHECK(parse_leviathan_dcut_env(" 1 "));
    CHECK(parse_leviathan_dcut_env("\t1\n"));
    CHECK(parse_leviathan_dcut_env("on"));
    CHECK(parse_leviathan_dcut_env("ON"));
    CHECK(parse_leviathan_dcut_env("On"));
    CHECK(parse_leviathan_dcut_env("true"));
    CHECK(parse_leviathan_dcut_env("True"));
    CHECK(parse_leviathan_dcut_env("TRUE"));
    CHECK(parse_leviathan_dcut_env("yes"));
    CHECK(parse_leviathan_dcut_env("Yes"));
    CHECK(parse_leviathan_dcut_env("YES"));
    CHECK(parse_leviathan_dcut_env("  true "));
}

void test_should_use_solo_dcut() {
    // Exhaustive truth-table verification over all 32 boolean combinations.
    for (int g = 0; g <= 1; ++g) {
        for (int dmtp = 0; dmtp <= 1; ++dmtp) {
            for (int lev = 0; lev <= 1; ++lev) {
                for (int dcut = 0; dcut <= 1; ++dcut) {
                    for (int lev_dcut = 0; lev_dcut <= 1; ++lev_dcut) {
                        const bool expected =
                            (g != 0) && (dmtp == 0) && (dcut != 0) && ((lev == 0) || (lev_dcut != 0));
                        CHECK(should_use_solo_dcut(g != 0, dmtp != 0, lev != 0, dcut != 0, lev_dcut != 0) == expected);
                    }
                }
            }
        }
    }

    // Explicit scenario checks.
    // Default T=0 (use_leviathan=false) must be identical regardless of STRATA_POLY_LEVIATHAN_DCUT.
    CHECK(should_use_solo_dcut(true, false, false, true, true));
    CHECK(should_use_solo_dcut(true, false, false, true, false));
    // 1-shot DFlash2 + Leviathan D-cut is opt-in (disabled by default when leviathan_dcut_enabled=false).
    CHECK(should_use_solo_dcut(true, false, true, true, true));
    CHECK(!should_use_solo_dcut(true, false, true, true, false));
    // DMTP, non-at-once MTP, or global STRATA_DCUT=0 always disable D-cut.
    CHECK(!should_use_solo_dcut(true, true, true, true, true));
    CHECK(!should_use_solo_dcut(false, false, true, true, true));
    CHECK(!should_use_solo_dcut(true, false, true, false, true));
}

struct MockStep {
    bool accepted = false;
    int32_t tok_out = 0;
};

void test_verify_case1_reject_at_0() {
    const int32_t w[4] = {10, 20, 30, 40};
    std::vector<int32_t> held = {10};
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    std::vector<int> verified_rows;
    int bonus_calls = 0;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(row == 0 && draft_tok == 20);
            CHECK(held == std::vector<int32_t>{10});
            verified_rows.push_back(row);
            tok_out = 99;
            return false;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return true;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int, bool&) {
            ++bonus_calls;
            return 77;
        });

    CHECK(r.next_token == 99);
    CHECK(r.kept_n == 1);
    CHECK(r.right == 0);
    CHECK(r.acc_step == 0);
    CHECK(r.more);
    CHECK(!r.any_override);
    CHECK(held == std::vector<int32_t>{10});
    CHECK(emitted == std::vector<int32_t>{99});
    CHECK(observed == std::vector<int32_t>{99});
    CHECK(verified_rows == std::vector<int>{0});
    CHECK(bonus_calls == 0);
}

void test_verify_case2_accept_0_reject_1() {
    const int32_t w[4] = {10, 20, 30, 40};
    const MockStep steps[2] = {{true, 20}, {false, 88}};
    std::vector<int32_t> held = {10};
    std::vector<std::vector<int32_t>> held_seen;
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    int bonus_calls = 0;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(draft_tok == w[row + 1]);
            held_seen.push_back(held);
            tok_out = steps[row].tok_out;
            return steps[row].accepted;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return true;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int, bool&) {
            ++bonus_calls;
            return 77;
        });

    CHECK(r.next_token == 88);
    CHECK(r.kept_n == 2);
    CHECK(r.right == 1);
    CHECK(r.acc_step == 1);
    CHECK(r.more);
    CHECK(!r.any_override);
    CHECK(held == (std::vector<int32_t>{10, 20}));
    CHECK(held_seen.size() == 2);
    CHECK(held_seen[0] == std::vector<int32_t>{10});
    CHECK(held_seen[1] == (std::vector<int32_t>{10, 20}));
    CHECK(emitted == (std::vector<int32_t>{20, 88}));
    CHECK(observed == (std::vector<int32_t>{20, 88}));
    CHECK(bonus_calls == 0);
}

void test_verify_case3_accept_all_plus_bonus() {
    const int32_t w[4] = {10, 20, 30, 40};
    std::vector<int32_t> held = {10};
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    std::vector<int32_t> held_at_bonus;
    int bonus_calls = 0;
    int bonus_row = -1;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(draft_tok == w[row + 1]);
            tok_out = draft_tok;
            return true;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return true;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int row, bool&) {
            ++bonus_calls;
            bonus_row = row;
            held_at_bonus = held;
            // pick_row() observes the bonus token internally; run_solo_df2_leviathan_verify must not double-observe.
            observed.push_back(77);
            return 77;
        });

    CHECK(r.next_token == 77);
    CHECK(r.kept_n == 4);
    CHECK(r.right == 3);
    CHECK(r.acc_step == 3);
    CHECK(r.more);
    CHECK(!r.any_override);
    CHECK(held == (std::vector<int32_t>{10, 20, 30, 40}));
    CHECK(held_at_bonus == (std::vector<int32_t>{10, 20, 30, 40}));
    CHECK(emitted == (std::vector<int32_t>{20, 30, 40, 77}));
    CHECK(observed == (std::vector<int32_t>{20, 30, 40, 77}));
    CHECK(bonus_calls == 1);
    CHECK(bonus_row == 3);
}

void test_verify_case4_accept_eos_no_double_count() {
    constexpr int32_t kEos = 2;
    // Subcase 4a: accept j=0 & hit EOS (more=false).
    {
        const int32_t w[4] = {10, kEos, 30, 40};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        std::vector<int32_t> observed;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [](int32_t&) { return false; },
            [&](int row, int32_t draft_tok, int32_t& tok_out) {
                CHECK(row == 0);
                tok_out = draft_tok;
                return true;
            },
            [&](int32_t tok) { observed.push_back(tok); },
            [&](int32_t tok) {
                emitted.push_back(tok);
                return tok != kEos;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == kEos);
        CHECK(r.kept_n == 1);
        CHECK(r.right == 1);
        CHECK(r.acc_step == 1);
        CHECK(!r.more);
        CHECK(held == std::vector<int32_t>{10});
        CHECK(emitted == std::vector<int32_t>{kEos});
        CHECK(observed == std::vector<int32_t>{kEos});
        CHECK(bonus_calls == 0);
    }

    // Subcase 4b: accept j=0, j=1, then final draft j=2 hits EOS (more=false): must NOT call bonus or push EOS.
    {
        const int32_t w[4] = {10, 20, 30, kEos};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [](int32_t&) { return false; },
            [&](int, int32_t draft_tok, int32_t& tok_out) {
                tok_out = draft_tok;
                return true;
            },
            [](int32_t) {},
            [&](int32_t tok) {
                emitted.push_back(tok);
                return tok != kEos;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == kEos);
        CHECK(r.kept_n == 3);
        CHECK(r.right == 3);
        CHECK(r.acc_step == 3);
        CHECK(!r.more);
        CHECK(held == (std::vector<int32_t>{10, 20, 30}));
        CHECK(emitted == (std::vector<int32_t>{20, 30, kEos}));
        CHECK(bonus_calls == 0);
    }
}

void test_verify_case5_forced_tokens() {
    // Subcase 5a: forced token at j=0 matches draft w[1], then j=1 accepted by verify, j=2 rejected.
    {
        const int32_t w[4] = {10, 20, 30, 40};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        std::vector<int32_t> observed;
        std::vector<int> verified_rows;
        int forced_calls = 0;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [&](int32_t& forced) {
                if (forced_calls++ == 0) {
                    forced = 20;
                    return true;
                }
                return false;
            },
            [&](int row, int32_t draft_tok, int32_t& tok_out) {
                verified_rows.push_back(row);
                if (row == 1) {
                    tok_out = draft_tok;
                    return true;
                }
                tok_out = 66;
                return false;
            },
            [&](int32_t tok) { observed.push_back(tok); },
            [&](int32_t tok) {
                emitted.push_back(tok);
                return true;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == 66);
        CHECK(r.kept_n == 3);
        CHECK(r.right == 2);
        CHECK(r.acc_step == 2);
        CHECK(r.more);
        CHECK(r.any_override);
        CHECK(held == (std::vector<int32_t>{10, 20, 30}));
        CHECK(emitted == (std::vector<int32_t>{20, 30, 66}));
        CHECK(observed == (std::vector<int32_t>{20, 30, 66}));
        CHECK(verified_rows == (std::vector<int>{1, 2}));
        CHECK(bonus_calls == 0);
    }

    // Subcase 5b: forced token matches draft AND hits EOS/max_new (more=false).
    {
        constexpr int32_t kEos = 2;
        const int32_t w[4] = {10, kEos, 30, 40};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        std::vector<int32_t> observed;
        int verify_calls = 0;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [](int32_t& forced) {
                forced = kEos;
                return true;
            },
            [&](int, int32_t, int32_t&) {
                ++verify_calls;
                return false;
            },
            [&](int32_t tok) { observed.push_back(tok); },
            [&](int32_t tok) {
                emitted.push_back(tok);
                return tok != kEos;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == kEos);
        CHECK(r.kept_n == 1);
        CHECK(r.right == 1);
        CHECK(r.acc_step == 1);
        CHECK(!r.more);
        CHECK(r.any_override);
        CHECK(held == std::vector<int32_t>{10});
        CHECK(emitted == std::vector<int32_t>{kEos});
        CHECK(observed == std::vector<int32_t>{kEos});
        CHECK(verify_calls == 0);
        CHECK(bonus_calls == 0);
    }

    // Subcase 5c: forced token mismatches draft at j=0.
    {
        const int32_t w[4] = {10, 20, 30, 40};
        std::vector<int32_t> held = {10};
        std::vector<int32_t> emitted;
        std::vector<int32_t> observed;
        int verify_calls = 0;
        int bonus_calls = 0;

        const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
            w, 4,
            [](int32_t& forced) {
                forced = 55;
                return true;
            },
            [&](int, int32_t, int32_t&) {
                ++verify_calls;
                return true;
            },
            [&](int32_t tok) { observed.push_back(tok); },
            [&](int32_t tok) {
                emitted.push_back(tok);
                return true;
            },
            [&](int32_t tok) { held.push_back(tok); },
            [&](int, bool&) {
                ++bonus_calls;
                return 77;
            });

        CHECK(r.next_token == 55);
        CHECK(r.kept_n == 1);
        CHECK(r.right == 0);
        CHECK(r.acc_step == 0);
        CHECK(r.more);
        CHECK(r.any_override);
        CHECK(held == std::vector<int32_t>{10});
        CHECK(emitted == std::vector<int32_t>{55});
        CHECK(observed == std::vector<int32_t>{55});
        CHECK(verify_calls == 0);
        CHECK(bonus_calls == 0);
    }
}

void test_verify_case6_bonus_hits_eos() {
    constexpr int32_t kEos = 2;
    const int32_t w[4] = {10, 20, 30, 40};
    std::vector<int32_t> held = {10};
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    int bonus_calls = 0;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(draft_tok == w[row + 1]);
            tok_out = draft_tok;
            return true;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return tok != kEos;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int row, bool&) {
            ++bonus_calls;
            CHECK(row == 3);
            observed.push_back(kEos);
            return kEos;
        });

    CHECK(r.next_token == kEos);
    CHECK(r.kept_n == 4);
    CHECK(r.right == 3);
    CHECK(r.acc_step == 3);
    CHECK(!r.more);
    CHECK(!r.any_override);
    CHECK(held == (std::vector<int32_t>{10, 20, 30, 40}));
    CHECK(emitted == (std::vector<int32_t>{20, 30, 40, kEos}));
    CHECK(observed == (std::vector<int32_t>{20, 30, 40, kEos}));
    CHECK(bonus_calls == 1);
}

void test_verify_case7_reject_hits_eos() {
    constexpr int32_t kEos = 2;
    const int32_t w[4] = {10, 20, 30, 40};
    std::vector<int32_t> held = {10};
    std::vector<int32_t> emitted;
    std::vector<int32_t> observed;
    int bonus_calls = 0;

    const SoloDf2LeviathanResult r = run_solo_df2_leviathan_verify(
        w, 4,
        [](int32_t&) { return false; },
        [&](int row, int32_t draft_tok, int32_t& tok_out) {
            CHECK(row == 0 && draft_tok == 20);
            tok_out = kEos;
            return false;
        },
        [&](int32_t tok) { observed.push_back(tok); },
        [&](int32_t tok) {
            emitted.push_back(tok);
            return tok != kEos;
        },
        [&](int32_t tok) { held.push_back(tok); },
        [&](int, bool&) {
            ++bonus_calls;
            return 77;
        });

    CHECK(r.next_token == kEos);
    CHECK(r.kept_n == 1);
    CHECK(r.right == 0);
    CHECK(r.acc_step == 0);
    CHECK(!r.more);
    CHECK(!r.any_override);
    CHECK(held == std::vector<int32_t>{10});
    CHECK(emitted == std::vector<int32_t>{kEos});
    CHECK(observed == std::vector<int32_t>{kEos});
    CHECK(bonus_calls == 0);
}

}  // namespace

int main() {
    test_parse_leviathan_dcut_env();
    test_should_use_solo_dcut();
    test_verify_case1_reject_at_0();
    test_verify_case2_accept_0_reject_1();
    test_verify_case3_accept_all_plus_bonus();
    test_verify_case4_accept_eos_no_double_count();
    test_verify_case5_forced_tokens();
    test_verify_case6_bonus_hits_eos();
    test_verify_case7_reject_hits_eos();
    if (failures != 0) {
        std::fprintf(stderr, "solo_df2_leviathan_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("solo_df2_leviathan_test: OK\n");
    return 0;
}
