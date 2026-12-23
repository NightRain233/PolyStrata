// Host-only policy and key types for opt-in GPU doorbell pre-arming and Qwen4 draft_step() CUDA/HIP graphs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <tuple>

namespace strata::poly {

// Strict explicit opt-in flag parser: enabled iff value is literal "1".
constexpr bool draft_graph_flag_on(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

// Inputs controlling whether Engine::run() may pre-arm Layer::card = 1 on Token 0 under bell_ == true.
struct BellPrearmInputs {
    bool bell_prearm_flag = false;      // STRATA_POLY_BELL_PREARM=1
    bool card = false;                  // n < moe_stage_min_rows() && card_moe(n) already succeeded
    bool replay = false;                // graphs enabled, can_record(n), !dump, !prompt_scratch_
    bool bell = false;                  // bell_on(n) active for this call
    bool card_route_supported = false;  // architecture guarantees route_card() succeeds
    bool dump = false;                  // opt_.dump
    bool cuda_or_hip = false;           // CUDA/HIP backend only (never Metal/SYCL)
    bool has_slots = false;             // d_slots_, d_ids_, d_wts_ (and d_use_ when !block_pass_) ready
    bool has_zslots = false;            // d_zslots_ and zero_slot_ allocated (populated by card_moe(n))
    bool has_bell = false;              // h_bell_, d_bell_seq_, ev_bell_ allocated
    bool bell_chunk_ready = true;       // dual-bell buffers ready when bell_chunk_rows_ splits n
    bool bell_defer_ready = true;       // deferred doorbell host buffers ready when bell_defer_ is active
    bool has_route_filter = false;      // opt_.skip_weight > 0 || opt_.route_top > 0
};

// Fail-closed gate for pre-arming Layer::card = 1 under bell_ == true (eliminating Token-0 throwaway graphs).
constexpr bool should_prearm_bell_card(const BellPrearmInputs& in) noexcept {
    return in.bell_prearm_flag && in.card && in.replay && in.bell &&
           in.card_route_supported && !in.dump && in.cuda_or_hip && in.has_slots && in.has_zslots &&
           in.has_bell && in.bell_chunk_ready && in.bell_defer_ready && !in.has_route_filter;
}

// Eligibility inputs for capturing position/token-independent non-MoE segments of Qwen4::draft_step().
struct DraftGraphEligibility {
    bool draft_graph_flag = false;  // STRATA_POLY_DRAFT_GRAPH=1
    bool failed = false;            // latched true on any prior capture/instantiate failure
    bool cuda_or_hip = false;       // CUDA/HIP backend only (never Metal/SYCL)
    bool graphs_enabled = false;    // opt_.graphs (respects --no-graphs)
    bool recording = false;         // must not nest inside an active stream capture
    bool dump = false;              // opt_.dump
    bool split = false;             // multi-GPU split_
    bool prompt_scratch = false;    // scratch buffers in prompt layout instead of decode layout
};

constexpr bool should_use_draft_graph(const DraftGraphEligibility& in) noexcept {
    return in.draft_graph_flag && !in.failed && in.cuda_or_hip && in.graphs_enabled &&
           !in.recording && !in.dump && !in.split && !in.prompt_scratch;
}

// Stage tag inside Qwen4::draft_step(): pre-MoE, shared expert, or post-MoE tail.
enum DraftGraphStage : int {
    kDraftStagePreMoe = 0,
    kDraftStageShared = 1,
    kDraftStageTail = 2,
};

// Active draft head projection mode in Qwen4::draft_step() (matching exact ungraphed precedence).
enum DraftHeadMode : int {
    kDraftHeadNone = 0,     // mtp_screen_active_ || head2_
    kDraftHeadQ4 = 1,       // mtp_head_q4_
    kDraftHeadCurated = 2,  // mtp_dvocab_
    kDraftHeadFull = 3,     // shared output.weight with Engine::draft_rows()
};

constexpr DraftHeadMode classify_draft_head_mode(bool mtp_screen_active, bool head2,
                                                 bool has_head_q4, bool has_dvocab) noexcept {
    if (mtp_screen_active || head2) return kDraftHeadNone;
    if (has_head_q4) return kDraftHeadQ4;
    if (has_dvocab) return kDraftHeadCurated;
    return kDraftHeadFull;
}

// Cache key for Qwen4::draft_step() CUDA/HIP graphs; any field difference triggers a clean miss & recapture.
struct DraftGraphKey {
    int stage = kDraftStagePreMoe;
    bool router_to_host = false;       // router_rows_to_host(1)
    bool copy_router_to_host = false;  // effective copy2(rl_, h_rl_, ..., xn_, h_x_, ...) in pre-MoE stage
    bool fuse_sh_gate = false;         // fuse_sh_gate(L, n_layer_, 1)
    bool moe_sum_later = false;        // moe_sum_later(1)
    bool has_dmtp = false;             // dmtp_ && d_dmtp_h_mtp_
    int head_mode = kDraftHeadNone;    // DraftHeadMode
    int head_rows = 0;                 // active head output row count (0 when kDraftHeadNone)
    bool curated_sub = false;          // head_mode == kDraftHeadCurated && mtp_head_sub_ != nullptr
    bool output_scale_ne1 = false;     // output_.scale != 1.0f
    int hc = 0;                        // hc_ (hyper-connection stream count)
    uint64_t own_ptr = 0;              // target sequence's hn_ + hc_dim_ address (non-zero for tail stage)

    constexpr auto tie_fields() const noexcept {
        return std::tie(stage, router_to_host, copy_router_to_host, fuse_sh_gate, moe_sum_later,
                        has_dmtp, head_mode, head_rows, curated_sub, output_scale_ne1, hc, own_ptr);
    }
    constexpr bool operator==(const DraftGraphKey& o) const noexcept { return tie_fields() == o.tie_fields(); }
    constexpr bool operator!=(const DraftGraphKey& o) const noexcept { return !(*this == o); }
    constexpr bool operator<(const DraftGraphKey& o) const noexcept { return tie_fields() < o.tie_fields(); }
};

constexpr size_t kDraftGraphMaxEntries = 64;

}  // namespace strata::poly
