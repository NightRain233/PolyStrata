#pragma once

// src/poly/read_card_moe_policy.hpp - Pure policy helpers for:
// 1) All-cached GPU-routed MoE (moe_card()) on short non-batched read() tails in Engine::layer() / Engine::layer_pack().
// 2) Pre-arming Layer::card = 1 in Engine::step() / Engine::step_batch() when full-graph replay is active.
//
// Zero engine or GPU dependencies so the decision logic can be unit-tested standalone across all backends.

namespace strata::poly {

struct ReadCardMoePolicyInput {
    bool all_cached = false;
    bool bell = false;
    bool dump = false;
    bool prefill_bias = false;
    float skip_weight = 0.0f;
    int route_top = 0;
    bool backend_enabled = false;
    int n = 0;
    int moe_stage_min_rows = 32;
};

constexpr bool should_use_read_card_moe(const ReadCardMoePolicyInput& in) noexcept {
    return in.backend_enabled && in.all_cached && !in.bell && !in.dump && !in.prefill_bias &&
           !(in.skip_weight > 0.0f) && in.route_top == 0 && in.n >= 1 && in.n < in.moe_stage_min_rows;
}

struct StepCardPrearmInput {
    bool full_graph = false;
    bool card = false;
    bool whole_eligible = false;
    bool bell = false;
    bool card_route_supported = false;
};

constexpr bool should_prearm_step_card_moe(const StepCardPrearmInput& in) noexcept {
    return in.full_graph && in.card && in.whole_eligible && !in.bell && in.card_route_supported;
}

}  // namespace strata::poly
