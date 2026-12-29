// src/poly/read_card_moe_policy_test.cpp - Standalone unit tests for read_card_moe_policy.hpp.
// No GPU or model required.

#include "read_card_moe_policy.hpp"

#include <cstdio>
#include <limits>

namespace {

int g_fail = 0;
int g_pass = 0;

void check(bool cond, const char* msg, int line) {
    if (!cond) {
        std::fprintf(stderr, "FAIL read_card_moe_policy_test.cpp:%d: %s\n", line, msg);
        ++g_fail;
    } else {
        ++g_pass;
    }
}

#define CHECK(expr) check((expr), #expr, __LINE__)

void test_read_card_moe_policy() {
    using strata::poly::ReadCardMoePolicyInput;
    using strata::poly::should_use_read_card_moe;

    // Default-constructed inputs must fail closed.
    constexpr ReadCardMoePolicyInput def{};
    static_assert(!should_use_read_card_moe(def));
    CHECK(!should_use_read_card_moe(def));

    constexpr ReadCardMoePolicyInput ok{
        /*all_cached=*/true,
        /*bell=*/false,
        /*dump=*/false,
        /*prefill_bias=*/false,
        /*skip_weight=*/0.0f,
        /*route_top=*/0,
        /*backend_enabled=*/true,
        /*n=*/26,
        /*moe_stage_min_rows=*/32,
    };
    static_assert(should_use_read_card_moe(ok));
    CHECK(should_use_read_card_moe(ok));

    // Row-count boundaries for moe_stage_min_rows = 32.
    {
        ReadCardMoePolicyInput in = ok;
        in.n = -1;
        CHECK(!should_use_read_card_moe(in));
        in.n = 0;
        CHECK(!should_use_read_card_moe(in));
        in.n = 1;
        CHECK(should_use_read_card_moe(in));
        in.n = 16;
        CHECK(should_use_read_card_moe(in));
        in.n = 26;
        CHECK(should_use_read_card_moe(in));
        in.n = 31;
        CHECK(should_use_read_card_moe(in));
        in.n = 32;
        CHECK(!should_use_read_card_moe(in));
        in.n = 33;
        CHECK(!should_use_read_card_moe(in));
        in.n = 1024;
        CHECK(!should_use_read_card_moe(in));
    }

    // Custom moe_stage_min_rows thresholds.
    {
        ReadCardMoePolicyInput in = ok;
        in.moe_stage_min_rows = 17;
        in.n = 16;
        CHECK(should_use_read_card_moe(in));
        in.n = 17;
        CHECK(!should_use_read_card_moe(in));

        in.moe_stage_min_rows = 1;
        in.n = 1;
        CHECK(!should_use_read_card_moe(in));
        in.n = 0;
        CHECK(!should_use_read_card_moe(in));

        in.moe_stage_min_rows = 0;
        in.n = 1;
        CHECK(!should_use_read_card_moe(in));

        in.moe_stage_min_rows = -4;
        in.n = 1;
        CHECK(!should_use_read_card_moe(in));
    }

    // skip_weight boundaries: !(in.skip_weight > 0.0f) allows <= 0.0f and NaN, rejects > 0.0f.
    {
        ReadCardMoePolicyInput in = ok;
        in.skip_weight = 0.0f;
        CHECK(should_use_read_card_moe(in));
        in.skip_weight = -0.0f;
        CHECK(should_use_read_card_moe(in));
        in.skip_weight = -0.1f;
        CHECK(should_use_read_card_moe(in));
        in.skip_weight = -std::numeric_limits<float>::infinity();
        CHECK(should_use_read_card_moe(in));
        in.skip_weight = std::numeric_limits<float>::quiet_NaN();
        CHECK(should_use_read_card_moe(in));
        in.skip_weight = std::numeric_limits<float>::denorm_min();
        CHECK(!should_use_read_card_moe(in));
        in.skip_weight = 1e-6f;
        CHECK(!should_use_read_card_moe(in));
        in.skip_weight = 0.05f;
        CHECK(!should_use_read_card_moe(in));
        in.skip_weight = 1.0f;
        CHECK(!should_use_read_card_moe(in));
        in.skip_weight = std::numeric_limits<float>::infinity();
        CHECK(!should_use_read_card_moe(in));
    }

    // route_top boundaries: must be strictly 0.
    {
        ReadCardMoePolicyInput in = ok;
        in.route_top = 0;
        CHECK(should_use_read_card_moe(in));
        in.route_top = 1;
        CHECK(!should_use_read_card_moe(in));
        in.route_top = 4;
        CHECK(!should_use_read_card_moe(in));
        in.route_top = -1;
        CHECK(!should_use_read_card_moe(in));
    }

    // Independent boolean gate toggles.
    {
        ReadCardMoePolicyInput in = ok;
        in.backend_enabled = false;
        CHECK(!should_use_read_card_moe(in));
    }
    {
        ReadCardMoePolicyInput in = ok;
        in.all_cached = false;
        CHECK(!should_use_read_card_moe(in));
    }
    {
        ReadCardMoePolicyInput in = ok;
        in.bell = true;
        CHECK(!should_use_read_card_moe(in));
    }
    {
        ReadCardMoePolicyInput in = ok;
        in.dump = true;
        CHECK(!should_use_read_card_moe(in));
    }
    {
        ReadCardMoePolicyInput in = ok;
        in.prefill_bias = true;
        CHECK(!should_use_read_card_moe(in));
    }
}

void test_step_card_prearm_policy() {
    using strata::poly::StepCardPrearmInput;
    using strata::poly::should_prearm_step_card_moe;

    // Default-constructed inputs must fail closed.
    constexpr StepCardPrearmInput def{};
    static_assert(!should_prearm_step_card_moe(def));
    CHECK(!should_prearm_step_card_moe(def));

    constexpr StepCardPrearmInput ok{
        /*full_graph=*/true,
        /*card=*/true,
        /*whole_eligible=*/true,
        /*bell=*/false,
        /*card_route_supported=*/true,
    };
    static_assert(should_prearm_step_card_moe(ok));
    CHECK(should_prearm_step_card_moe(ok));

    // Toggle every flag independently from the valid baseline.
    {
        StepCardPrearmInput in = ok;
        in.full_graph = false;
        CHECK(!should_prearm_step_card_moe(in));
    }
    {
        StepCardPrearmInput in = ok;
        in.card = false;
        CHECK(!should_prearm_step_card_moe(in));
    }
    {
        StepCardPrearmInput in = ok;
        in.whole_eligible = false;
        CHECK(!should_prearm_step_card_moe(in));
    }
    {
        StepCardPrearmInput in = ok;
        in.bell = true;
        CHECK(!should_prearm_step_card_moe(in));
    }
    {
        StepCardPrearmInput in = ok;
        in.card_route_supported = false;
        CHECK(!should_prearm_step_card_moe(in));
    }

    // Exhaustive 32-case truth table over all 5 boolean inputs.
    for (int mask = 0; mask < 32; ++mask) {
        const StepCardPrearmInput in{
            /*full_graph=*/(mask & 1) != 0,
            /*card=*/(mask & 2) != 0,
            /*whole_eligible=*/(mask & 4) != 0,
            /*bell=*/(mask & 8) != 0,
            /*card_route_supported=*/(mask & 16) != 0,
        };
        const bool expected = in.full_graph && in.card && in.whole_eligible && !in.bell && in.card_route_supported;
        CHECK(should_prearm_step_card_moe(in) == expected);
    }
}

}  // namespace

int main() {
    test_read_card_moe_policy();
    test_step_card_prearm_policy();
    if (g_fail > 0) {
        std::fprintf(stderr, "read_card_moe_policy_test: %d FAILED, %d passed\n", g_fail, g_pass);
        return 1;
    }
    std::printf("read_card_moe_policy_test: all %d checks passed\n", g_pass);
    return 0;
}
