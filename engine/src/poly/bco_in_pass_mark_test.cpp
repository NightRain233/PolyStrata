// src/poly/bco_in_pass_mark_test.cpp - host-only unit tests for bco_in_pass_mark.hpp.
#include "bco_in_pass_mark.hpp"

#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::poly::bco_in_pass_mark_eligible;
using strata::poly::bco_in_pass_mark_enabled;
using strata::poly::bco_in_pass_mark_tri_env;
using strata::poly::BcoInPassMarkInputs;
using strata::poly::BcoPlanResult;
using strata::poly::kBcoInPassMarkMaxAllRows;
using strata::poly::parse_bco_in_pass_mark_env;
using strata::poly::parse_bco_in_pass_mark_tri_env;
using strata::poly::plan_bco_read_packs;

namespace {

int g_failures = 0;

void check_impl(bool ok, const char* expr, int line) {
    if (ok) return;
    std::fprintf(stderr, "bco_in_pass_mark_test:%d: FAILED: %s\n", line, expr);
    ++g_failures;
}
#define CHECK(x) check_impl((x), #x, __LINE__)

void set_var(const char* name, const char* val) {
#if defined(_WIN32)
    _putenv_s(name, val ? val : "");
#else
    if (val) setenv(name, val, 1);
    else unsetenv(name);
#endif
}

struct ScopedVar {
    std::string key;
    bool had = false;
    std::string old_val;

    explicit ScopedVar(const char* k) : key(k) {
        if (const char* v = std::getenv(key.c_str())) {
            had = true;
            old_val = v;
        }
        set_var(key.c_str(), nullptr);
    }
    void set(const char* v) const { set_var(key.c_str(), v); }
    ~ScopedVar() { set_var(key.c_str(), had ? old_val.c_str() : nullptr); }
};

void test_env_parsing() {
    // Compile-time constexpr checks.
    static_assert(kBcoInPassMarkMaxAllRows == 512);
    static_assert(!parse_bco_in_pass_mark_env(nullptr));
    static_assert(!parse_bco_in_pass_mark_env(""));
    static_assert(!parse_bco_in_pass_mark_env("   "));
    static_assert(!parse_bco_in_pass_mark_env("0"));
    static_assert(!parse_bco_in_pass_mark_env("1"));
    static_assert(!parse_bco_in_pass_mark_env("false"));
    static_assert(!parse_bco_in_pass_mark_env("off"));
    static_assert(!parse_bco_in_pass_mark_env("no"));
    static_assert(!parse_bco_in_pass_mark_env("true"));
    static_assert(!parse_bco_in_pass_mark_env("on"));
    static_assert(!parse_bco_in_pass_mark_env("yes"));
    static_assert(!parse_bco_in_pass_mark_env("3"));
    static_assert(!parse_bco_in_pass_mark_env("20"));
    static_assert(!parse_bco_in_pass_mark_env("bco1"));
    static_assert(parse_bco_in_pass_mark_env("2"));
    static_assert(parse_bco_in_pass_mark_env(" 2 "));
    static_assert(parse_bco_in_pass_mark_env("bco"));
    static_assert(parse_bco_in_pass_mark_env("BCO"));
    static_assert(parse_bco_in_pass_mark_env(" \tBco\n "));
    // Tri-state constexpr checks: unset/empty/whitespace -> -1, "2"/"bco" -> 1, other non-empty -> 0.
    static_assert(parse_bco_in_pass_mark_tri_env(nullptr) == -1);
    static_assert(parse_bco_in_pass_mark_tri_env("") == -1);
    static_assert(parse_bco_in_pass_mark_tri_env("   \t\r\n") == -1);
    static_assert(parse_bco_in_pass_mark_tri_env("0") == 0);
    static_assert(parse_bco_in_pass_mark_tri_env("1") == 0);
    static_assert(parse_bco_in_pass_mark_tri_env("off") == 0);
    static_assert(parse_bco_in_pass_mark_tri_env("false") == 0);
    static_assert(parse_bco_in_pass_mark_tri_env("2") == 1);
    static_assert(parse_bco_in_pass_mark_tri_env(" 2 ") == 1);
    static_assert(parse_bco_in_pass_mark_tri_env("bco") == 1);
    static_assert(parse_bco_in_pass_mark_tri_env("BCO") == 1);
    static_assert(parse_bco_in_pass_mark_tri_env(" \tBco\n ") == 1);

    // Live process env checks via STRATA_POLY_IN_PASS_MARK.
    ScopedVar sv("STRATA_POLY_IN_PASS_MARK");
    CHECK(bco_in_pass_mark_tri_env() == -1);
    CHECK(!bco_in_pass_mark_enabled());

    for (const char* unset_val : {"", " ", "\t\r\n"}) {
        sv.set(unset_val);
        CHECK(bco_in_pass_mark_tri_env() == -1);
        CHECK(!bco_in_pass_mark_enabled());
    }
    for (const char* off_val : {"0", "1", "false", "FALSE", "off", "OFF", "no", "NO",
                                "true", "TRUE", "on", "ON", "yes", "YES", "3", "20", "bco1", "1bco", "2x"}) {
        sv.set(off_val);
        CHECK(bco_in_pass_mark_tri_env() == 0);
        CHECK(!bco_in_pass_mark_enabled());
    }
    for (const char* on_val : {"2", " 2 ", "\t2\n", "bco", "BCO", "Bco", " bco ", "\tBCO\r\n"}) {
        sv.set(on_val);
        CHECK(bco_in_pass_mark_tri_env() == 1);
        CHECK(bco_in_pass_mark_enabled());
    }
    sv.set(nullptr);
    CHECK(bco_in_pass_mark_tri_env() == -1);
    CHECK(!bco_in_pass_mark_enabled());
}

void test_eligibility_predicate() {
    constexpr BcoInPassMarkInputs kDefaultOff{};
    static_assert(!bco_in_pass_mark_eligible(kDefaultOff));

    constexpr BcoInPassMarkInputs kValid{
        /*enabled=*/true,
        /*n_co=*/3,
        /*n_marks=*/1,
        /*all_rows=*/116,
        /*call_max_rows=*/512,
        /*has_next=*/false,
        /*all_cached=*/true,
        /*suppress_in_pass_for_agg=*/false,
        /*cuda_agg_bco=*/false,
        /*metal_agg_bco=*/false,
        /*dump=*/false,
        /*split=*/false,
        /*pass=*/false,
        /*block_pass=*/false,
        /*read_groups=*/false,
    };
    static_assert(bco_in_pass_mark_eligible(kValid));
    CHECK(bco_in_pass_mark_eligible(kValid));

    // Boundary all_rows PASS cases: 1, 116, 471, 512.
    for (int rows : {1, 116, 471, 512}) {
        auto in = kValid;
        in.all_rows = rows;
        in.call_max_rows = 512;
        CHECK(bco_in_pass_mark_eligible(in));
    }

    // Boundary all_rows REJECT cases: <= 0, 513, 1911.
    for (int rows : {-1, 0, 513, 1911}) {
        auto in = kValid;
        in.all_rows = rows;
        in.call_max_rows = 4096;
        CHECK(!bco_in_pass_mark_eligible(in));
    }

    // all_rows > call_max_rows and non-positive call_max_rows REJECT.
    {
        auto in = kValid;
        in.all_rows = 256;
        in.call_max_rows = 255;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.all_rows = 116;
        in.call_max_rows = 0;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.all_rows = 116;
        in.call_max_rows = -1;
        CHECK(!bco_in_pass_mark_eligible(in));
    }

    // Every single guard tested independently.
    {
        auto in = kValid;
        in.enabled = false;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    for (int nco : {-1, 0}) {
        auto in = kValid;
        in.n_co = nco;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    for (int nm : {-1, 0, 2, 3}) {
        auto in = kValid;
        in.n_marks = nm;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.has_next = true;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.all_cached = false;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.suppress_in_pass_for_agg = true;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.cuda_agg_bco = true;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.metal_agg_bco = true;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.dump = true;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.split = true;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.pass = true;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.block_pass = true;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
    {
        auto in = kValid;
        in.read_groups = true;
        CHECK(!bco_in_pass_mark_eligible(in));
    }
}

void test_pack_merging_invariants() {
    auto make_inputs = [](bool enabled, int n_co, int n_marks, int all_rows, int call_max_rows) {
        BcoInPassMarkInputs in{};
        in.enabled = enabled;
        in.n_co = n_co;
        in.n_marks = n_marks;
        in.all_rows = all_rows;
        in.call_max_rows = call_max_rows;
        in.all_cached = true;
        return in;
    };

    // 1. Eligible steady-state BCO (all_rows = 116 <= 512): merged Call 0 + 3 followers -> single pack (n_packs == 1).
    {
        const std::vector<int> co_ns = {30, 30, 25};
        const bool allow = bco_in_pass_mark_eligible(make_inputs(true, 3, 1, 116, 512));
        CHECK(allow);
        const BcoPlanResult plan = plan_bco_read_packs(31, {26}, co_ns, 512, allow, false, true);
        CHECK(plan.calls.size() == 4);
        CHECK(plan.calls[0].at == 0);
        CHECK(plan.calls[0].m == 31);
        CHECK(plan.calls[0].mark == -1);
        CHECK(plan.calls[0].in_pass_mark == 0);
        CHECK(plan.calls[0].in_pass_row == 26);
        for (size_t i = 1; i < plan.calls.size(); ++i) {
            CHECK(plan.calls[i].mark == -1);
            CHECK(plan.calls[i].in_pass_mark == -1);
            CHECK(plan.calls[i].in_pass_row == 0);
        }
        CHECK(plan.packs.size() == 1);
        CHECK(plan.packs[0].first == 0);
        CHECK(plan.packs[0].n == 4);
        CHECK(plan.packs[0].at == 0);
        CHECK(plan.packs[0].m == 116);
    }

    // 2. Disabled (default OFF): mark splits Call 0 and forces n_packs == 2.
    {
        const std::vector<int> co_ns = {30, 30, 25};
        const bool allow = bco_in_pass_mark_eligible(make_inputs(false, 3, 1, 116, 512));
        CHECK(!allow);
        const BcoPlanResult plan = plan_bco_read_packs(31, {26}, co_ns, 512, allow, false, true);
        CHECK(plan.calls.size() == 5);
        CHECK(plan.calls[0].at == 0);
        CHECK(plan.calls[0].m == 26);
        CHECK(plan.calls[0].mark == 0);
        CHECK(plan.calls[0].in_pass_mark == -1);
        CHECK(plan.calls[0].in_pass_row == 0);
        CHECK(plan.packs.size() == 2);
        CHECK(plan.packs[0].n == 1 && plan.packs[0].m == 26);
        CHECK(plan.packs[1].n == 4 && plan.packs[1].m == 90);
    }

    // 3. Large BCO batch (64x4K, all_rows == 1911 > 512): rejected by cap -> n_packs == 2.
    {
        std::vector<int> co_ns(63, 30);
        co_ns.back() = 20;  // 31 + 62*30 + 20 = 1911
        const bool allow = bco_in_pass_mark_eligible(make_inputs(true, 63, 1, 1911, 2048));
        CHECK(!allow);
        const BcoPlanResult plan = plan_bco_read_packs(31, {26}, co_ns, 2048, allow, false, true);
        CHECK(plan.calls[0].mark == 0);
        CHECK(plan.calls[0].in_pass_mark == -1);
        CHECK(plan.packs.size() == 2);
        CHECK(plan.packs[0].n == 1 && plan.packs[0].m == 26);
        CHECK(plan.packs[1].n == 64 && plan.packs[1].m == 1885);
    }

    // 4. Exact cap boundary: all_rows == 512 merges to 1 pack; all_rows == 513 stays 2 packs.
    {
        const std::vector<int> co_512(16, 30);  // 32 + 16*30 = 512
        const bool allow_512 = bco_in_pass_mark_eligible(make_inputs(true, 16, 1, 512, 1024));
        CHECK(allow_512);
        const BcoPlanResult p512 = plan_bco_read_packs(32, {26}, co_512, 1024, allow_512, false, true);
        CHECK(p512.packs.size() == 1 && p512.packs[0].m == 512);
        CHECK(p512.calls[0].mark == -1 && p512.calls[0].in_pass_mark == 0 && p512.calls[0].in_pass_row == 26);

        const std::vector<int> co_513(16, 30);  // 33 + 16*30 = 513
        const bool allow_513 = bco_in_pass_mark_eligible(make_inputs(true, 16, 1, 513, 1024));
        CHECK(!allow_513);
        const BcoPlanResult p513 = plan_bco_read_packs(33, {26}, co_513, 1024, allow_513, false, true);
        CHECK(p513.packs.size() == 2 && p513.packs[0].m == 26 && p513.packs[1].m == 487);
    }

    // 5. Architecture refuses supports_in_pass_mark: falls back cleanly to 2 packs.
    {
        const std::vector<int> co_ns = {30, 30, 25};
        const bool allow = bco_in_pass_mark_eligible(make_inputs(true, 3, 1, 116, 512));
        CHECK(allow);
        const BcoPlanResult plan = plan_bco_read_packs(31, {26}, co_ns, 512, allow, false, false);
        CHECK(plan.calls[0].mark == 0 && plan.calls[0].in_pass_mark == -1);
        CHECK(plan.packs.size() == 2);
    }

    // 6. Agg-BCO active: disallowed and preserves single-call packs (pk.n == 1).
    {
        auto in = make_inputs(true, 3, 1, 116, 512);
        in.metal_agg_bco = true;
        const bool allow = bco_in_pass_mark_eligible(in);
        CHECK(!allow);
        const BcoPlanResult plan = plan_bco_read_packs(31, {26}, {30, 30, 25}, 512, allow, true, true);
        CHECK(plan.packs.size() == 5);
        for (const auto& pk : plan.packs) CHECK(pk.n == 1);
    }
}

}  // namespace

int main() {
    test_env_parsing();
    test_eligibility_predicate();
    test_pack_merging_invariants();
    if (g_failures != 0) {
        std::fprintf(stderr, "bco_in_pass_mark_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("bco_in_pass_mark_test: PASS\n");
    return 0;
}
