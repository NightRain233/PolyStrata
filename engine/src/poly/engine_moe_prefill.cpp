// src/poly/engine_moe_prefill.cpp - Engine batched MoE prefill execution (moe_rows),
// Metal aggregated MoE prefill (moe_rows_agg), and CUDA/HIP aggregated MoE prefill
// (cuda_moe_rows_agg and its host/VRAM buffer lifecycle).
#include "engine_internal.hpp"
#include "decision.hpp"
#include "mmq.hpp"
#include "nvfp4_down_scatter_policy.hpp"
#include "nvfp4_swiglu_fuse_policy.hpp"
#include "phase_prof.hpp"
#include "runtime.hpp"
#include "vram_physical.hpp"
#include "strata/poly/cold_budget.hpp"
#include "strata/poly/kernels.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include "cuda_agg_route_scatter.hpp"
#include "cuda_hw_topo.hpp"
#include "moe_mxfp8.hpp"
#include "prefill_i8_ws_tma_sm120.hpp"
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
#include "dense_tc.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "moe_iq2_tc.hpp"
#include "moe_iq3s_tc.hpp"
#include "moe_kquant_tc.hpp"
#include "moe_q6k_q80_tc.hpp"
#endif
#endif
#if defined(STRATA_POLY_HIP_F16_WMMA)
#include "mmq_hip_wmma.hpp"
#include "qwen4_kernels.hpp"
#if defined(__linux__)
#include "npu_xdna_linear.hpp"
#endif
#endif
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#include "strata/poly/metal_repack.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/a10_16g_policy.hpp"
#include "../../metal/src/poly/gr_mpp_i8.hpp"
#include "../../metal/src/poly/moe_a10_b64.hpp"
#include "../../metal/src/poly/moe_i8.hpp"
#include "../../metal/src/poly/moe_mpp.hpp"
#include "../../metal/src/poly/moe_mpp_a10.hpp"
#include "../../metal/src/poly/quantized.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <bit>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <memory>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace strata::poly {
using namespace engine_detail;

int Engine::moe_stage_min_rows() const {
#if defined(STRATA_GPU_METAL)
    // Partial-cache Metal prompts of 17..31 tokens exceed kMetalBellMaxRows (16) and fall below kStageRows (32),
    // which otherwise bypasses both the GPU doorbell and batched moe_rows() into pure CPU Engine::moe().
    // When all_cached() and autotune is enabled, close the analogous [card_max + 1 .. 31] dead zone where
    // card_moe(n) refuses n > card_max. Keep step(), window() and block passes at kStageRows.
    if (!in_step_ && !windowed_ && !block_pass_) {
        if (!all_cached()) return kMetalBellMaxRows + 1;
        if (n_used_ > 0 && metal_detail::metal_autotune_enabled()) {
            const int card_max = std::max(1, card_rows() / n_used_);
            if (card_max + 1 < kStageRows) return card_max + 1;
        }
    }
#elif defined(STRATA_USE_HIP)
    // On HIP, all-cached multi-slot speculative verify stays on moe_card() + whole-step HIP graph across R = 1..64
    // (using DP4A poly_moe_fused for low R and GPU-grouped FP16 WMMA moe_card for higher R).
    if (in_step_ && all_cached()) {
        return 65;
    }
#elif !defined(STRATA_GPU_SYCL)
    // Opt-in CUDA R=32..64 all-cached single-GPU decode (STRATA_POLY_CUDA_STEP_R64=1): keep step() on moe_card()
    // + whole-step CUDA Graph up to cuda_step_r64_cap(), avoiding any CPU-MoE dead zone above cap.
    if (in_step_ && cuda_step_r64_active()) {
        return cuda_step_r64_cap() + 1;
    }
#endif
    return kStageRows;
}

bool Engine::batched(const Layer& L, int n) const {
    // Aggregation routes even the last short pack after its layer head.
    if (agg_layer_head_) return true;
    return mmq_ && L.mmq && n >= moe_stage_min_rows();
}

void Engine::moe_rows(Layer& L, int il, int n) {
#if defined(STRATA_GPU_METAL)
    struct MetalDirectI8XnBorrowGuard {
        const float* xn;
        ~MetalDirectI8XnBorrowGuard() {
            if (xn) strata::poly::metal_detail::dense_i8_clear_prequant_for_x(xn);
        }
    } metal_xn_borrow_guard{xn_};
#endif
    finish_async_loan_return(true);
    if (prompt_lent_ || work_lent_)
        throw std::logic_error("a prompt's experts with their buffers lent to the expert cache");
    if (stage_decode_lent_ && n >= kStageRows && !all_cached() && moe_tiles_ && !recording_)
        restore_stage_from_decode();
#if defined(STRATA_GPU_METAL)
    metal_prompt_active_ = true;
    if (!all_cached() && moe_tiles_) ensure_stage();
#endif
    const int rr = n * n_used_;
    if (soft_mmap_ && host_min_free_bytes_ && !all_cached()) {
        // A long prefill can fault in many GiB before it returns to the server's pressure poll.
        // Leave room for this layer's distinct experts. Only sacrifice hot pages below the floor itself.
        const size_t layer_bytes = saturating_mul_sz((size_t) std::min(n_expert_, rr), L.gu2() + L.d_bytes);
        trim_soft_budget(saturating_add_sz(host_min_free_bytes_, layer_bytes));
    }
    const size_t cap = (size_t) rows_ * n_used_;
    const bool pbias = prefill_bias_active(n);
    const bool ahead = moe_rows_ahead(n);
    // STRATA_POLY_STAGE_RING: the staged rounds go through the buffer's two halves in turn, each copied on the upload
    // stream once the half is free and multiplied once it has arrived, so that the copy of a round goes on under the
    // multiplication of the one before it, the next layer's first rounds' under this layer's last.
    int ring_n = 0;
#if defined(STRATA_GPU_METAL)
    struct FfnXhClear {
        Engine& e;
        ~FfnXhClear() {
            e.ffn_xh_ = nullptr;
            e.ffn_xh_layer_ = -1;
            e.ffn_xh_rows_ = 0;
            e.ffn_xh_recorded_ = false;
        }
    } ffn_xh_clear{*this};
    const bool split_ok = false;
    const bool ring_ok = stage_ring_enabled() && ring_plan_for(L, &ring_n);
    const bool metal_ring = ring_ok && stage_ && gpu::host_view(stage_) != nullptr;
    const bool ring = metal_ring || (opt_.stage_ring && (ahead || split_ok) && ring_ok);
#else
    const bool split_ok = Mmq::split_exact((int) L.gu_type, L.mixed() ? n_ff_exp_ : 2 * n_ff_exp_) &&
                          (!L.mixed() || Mmq::split_exact((int) L.u_type, n_ff_exp_)) &&
                          Mmq::split_exact((int) L.d_type, n_embd_);
    const bool metal_ring = false;
    const bool ring = opt_.stage_ring && (ahead || split_ok) && ring_plan(&ring_n);
#endif
    unsigned ring_base = ring_seq_;   // (a call that finds its experts in the halves keeps their places: below)
    const auto ring_copy = [&](Layer& LL, const int32_t* ex, int m, unsigned slot, bool alone = false) {
#if defined(STRATA_GPU_METAL)
        if (metal_ring) {
            ring_stage(LL, ex, m, st_, alone, slot);
            return;
        }
#endif
        if (ring_next_il_ >= 0) {
            for (int k = 0; k < ring_next_rounds_; ++k) {
                if (slot == ((ring_next_base_ + (unsigned) k) & 1u)) {
                    ring_next_il_ = -1;
                    break;
                }
            }
        }
        if (!ahead && ev_free_) ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_slot_free_[slot], 0), "expert staging");
        ring_stage(LL, ex, m, up_, alone, slot);
        ck(cudaEventRecord((cudaEvent_t) ev_slot_ready_[slot], cs(up_)), "expert staging");
    };
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    const SmePrefillEnv sme_env = read_sme_prefill_env();
    const bool sme_eligible =
        sme_prefill_eligible_for(sme_env, n, pbias, ahead, (int) L.gu_type, (int) L.u_type, (int) L.d_type);
    const bool spare = !sme_eligible && !ahead && (metal_ring ? opt_.cpu_share > 0 : opt_.cpu_share != 0) && !all_cached();   // the CPU may take some (below)
#else
    const bool spare = !ahead && (metal_ring ? opt_.cpu_share > 0 : opt_.cpu_share != 0) && !all_cached();   // the CPU may take some (below)
#endif
    // The layer's tables.  tok and place: a row's token, and its place among that token's experts.  bounds: each
    // expert's first row.  rel: the same for the experts of a staging round, counted from the round's first row.
    // w: the weight of each place.  row_w: the down-scaled weight in grouped-row order for fused NVFP4 scatter-add.
    int32_t* tok = h_tab_;
    int32_t* place = tok + cap;
    int32_t* bounds = place + cap;
    int32_t* rel = bounds + n_expert_ + 1;
    float* w = (float*) (rel + 2 * n_expert_ + 2);
    float* row_w = w + cap;
    int32_t* cb = (int32_t*) (row_w + cap);   // per class: the cached experts' first rows, in the order of the slots
    // STRATA_POLY_STAGED_TILES: per size class and round, the staged experts' first rows (tb), and the same counted
    // from the round's first row (tb + n_tile * tile_row)
    int32_t* tb = cb + kClasses * ((size_t) n_expert_ + 1);
#if defined(STRATA_GPU_METAL)
    std::optional<SameX> moe_same;
    if (quantize_once()) moe_same.emplace(*this);
#endif
    router_scores(L, n);
    // Routed on the card, a batch hands the host its picks: the host took longer to route a batch of 1,024 tokens
    // than the card took for its experts.
    const bool on_card = route_card(il, n, d_ids_, d_wts_);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906)
    {
        const int gt = (int) L.gu_type, dt = (int) L.d_type;
        const int64_t ff = n_ff_exp_, ff2 = 2 * ff;
        const bool guard = half_sum_guard_ && Mmq::half_sums(dt);
        const bool gpu_pruned = (opt_.gpu_route_top > 0 || opt_.gpu_skip_weight > 0.f);
        const ExpertScales es = expert_scales(L, d_ex_);
        const bool needs_ex = (es.gate != nullptr || es.up != nullptr);
        int32_t* const d_tok_w = tab_;
        int32_t* const d_place_w = d_tok_w ? (d_tok_w + cap) : nullptr;
        int32_t* const d_bounds_w = d_place_w ? (d_place_w + cap) : nullptr;
        int32_t* const d_rel_w = d_bounds_w ? (d_bounds_w + n_expert_ + 1) : nullptr;
        float* const d_w_w = d_rel_w ? (float*) (d_rel_w + 2 * n_expert_ + 2) : nullptr;
        float* const d_row_w_w = d_w_w ? (d_w_w + cap) : nullptr;
        const bool gu_or_hx_ok = (gu_ != nullptr && ((uintptr_t) gu_ % 16 == 0)) ||
                                 (ff > 0 && (ff % 64) == 0 && hx_ != nullptr && ((uintptr_t) hx_ % 16 == 0));
        const bool has_tab_ptrs = (tab_ != nullptr && d_bounds_w != nullptr && d_tok_w != nullptr &&
                                   d_row_w_w != nullptr && gu_or_hx_ok && mq_ != nullptr && mq2_ != nullptr &&
                                   ((uintptr_t) mq2_ % 4 == 0) && (!needs_ex || d_ex_ != nullptr) &&
                                   (L.h_s_down.empty() || L.s_down.p != nullptr) && d_ids_ != nullptr &&
                                   d_wts_ != nullptr && n_ff_exp_ > 0);
        const bool grp_pre = nvfp4_gpu_group_eligible(
            nvfp4_gpu_group_enabled(), nvfp4_down_scatter_enabled(), nvfp4_swiglu_fuse_enabled(), Mmq::nvfp4_fast(),
            layer_all_cached(L), on_card, opt_.dump, pool_ != nullptr, L.mixed(), gelu_, situ_beta_, pbias, L.mxfp8_slots,
            moe_sum_later(n), gpu_pruned, recording_, n_expert_, rr, cap, fo_ != nullptr, has_tab_ptrs, guard,
            Mmq::nvfp4(gt, n_embd_), Mmq::nvfp4(dt, ff), Mmq::reads_by_index(gt, n_embd_), /*slots_valid=*/true);
        if (grp_pre && (int) L.slot.size() == n_expert_) {
            const auto snap_matches = [&](const Layer& LL) noexcept {
                return LL.d_all_slot_at != nullptr && LL.all_slot0 != nullptr &&
                       LL.h_all_slot_snap.size() == (size_t) n_expert_ &&
                       std::memcmp(LL.h_all_slot_snap.data(), LL.slot.data(),
                                   (size_t) n_expert_ * sizeof(uint8_t*)) == 0;
            };
            bool slots_valid = snap_matches(L);
            if (!slots_valid && L.gu2() % 16 == 0) {
                if (!d_all_slot_at_pool_ && !layers_.empty() && il >= 0 && (size_t) il < layers_.size()) {
                    // Non-throwing fallback if not already pre-allocated during load().
                    const size_t n_pool_layers = layers_.size();
                    d_all_slot_at_pool_ =
                        (int64_t*) try_dmalloc(n_pool_layers * (size_t) n_expert_ * sizeof(int64_t));
                    if (d_all_slot_at_pool_) {
                        all_slot_at_pool_layers_ = n_pool_layers;
                        all_slot_at_pool_dirty_ = true;
                    }
                }
                if (d_all_slot_at_pool_ && all_slot_at_pool_dirty_ &&
                    all_slot_at_pool_layers_ == layers_.size() && il >= 0 && (size_t) il < layers_.size()) {
                    // Batch-upload all resident MoE layers' slot offsets in one H2D transfer, committing layer
                    // snapshots only after h2d() succeeds so a failed transfer never leaves stale metadata.
                    const size_t n_pool_layers = all_slot_at_pool_layers_;
                    std::vector<int64_t> all_offs(n_pool_layers * (size_t) n_expert_, 0);
                    std::vector<std::pair<size_t, const uint8_t*>> staged;
                    staged.reserve(n_pool_layers);
                    for (size_t jl = 0; jl < n_pool_layers; ++jl) {
                        const Layer& LL = layers_[jl];
                        if (!LL.moe || (int) LL.slot.size() != n_expert_ || (LL.gu2() % 16 != 0)) continue;
                        const uint8_t* s0 = nullptr;
                        bool ok = true;
                        for (int e = 0; e < n_expert_; ++e) {
                            const uint8_t* p = LL.slot[(size_t) e];
                            if (!p || ((uintptr_t) p % 16 != 0)) {
                                ok = false;
                                break;
                            }
                            if (!s0 || (uintptr_t) p < (uintptr_t) s0) s0 = p;
                        }
                        if (!ok || !s0) continue;
                        const uintptr_t base_a = (uintptr_t) s0;
                        int64_t* const dst_off = all_offs.data() + jl * (size_t) n_expert_;
                        for (int e = 0; e < n_expert_; ++e) {
                            const uintptr_t delta = (uintptr_t) LL.slot[(size_t) e] - base_a;
                            if (delta > (uintptr_t) INT64_MAX || (delta % 16 != 0)) {
                                ok = false;
                                break;
                            }
                            dst_off[e] = (int64_t) delta;
                        }
                        if (ok) staged.emplace_back(jl, s0);
                    }
                    if (!staged.empty()) {
                        h2d(d_all_slot_at_pool_, all_offs.data(), all_offs.size() * sizeof(int64_t));
                        const uintptr_t pool_lo = reinterpret_cast<uintptr_t>(d_all_slot_at_pool_);
                        const uintptr_t pool_hi =
                            reinterpret_cast<uintptr_t>(d_all_slot_at_pool_ + n_pool_layers * (size_t) n_expert_);
                        for (size_t jl = 0; jl < n_pool_layers; ++jl) {
                            Layer& LL = layers_[jl];
                            const uintptr_t cur = reinterpret_cast<uintptr_t>(LL.d_all_slot_at);
                            if (cur >= pool_lo && cur < pool_hi) {
                                LL.d_all_slot_at = nullptr;
                                LL.all_slot0 = nullptr;
                                LL.h_all_slot_snap.clear();
                            }
                        }
                        for (const auto& [jl, s0] : staged) {
                            Layer& LL = layers_[jl];
                            LL.d_all_slot_at = d_all_slot_at_pool_ + jl * (size_t) n_expert_;
                            LL.all_slot0 = s0;
                            LL.h_all_slot_snap = LL.slot;
                        }
                    }
                    all_slot_at_pool_dirty_ = false;
                    slots_valid = snap_matches(L);
                }
                if (!slots_valid) {
                    const uint8_t* s0 = nullptr;
                    bool ok = true;
                    for (int e = 0; e < n_expert_; ++e) {
                        const uint8_t* p = L.slot[(size_t) e];
                        if (!p || ((uintptr_t) p % 16 != 0)) {
                            ok = false;
                            break;
                        }
                        if (!s0 || (uintptr_t) p < (uintptr_t) s0) s0 = p;
                    }
                    if (ok && s0 != nullptr) {
                        std::vector<int64_t> offs((size_t) n_expert_);
                        const uintptr_t base_a = (uintptr_t) s0;
                        for (int e = 0; e < n_expert_; ++e) {
                            const uintptr_t delta = (uintptr_t) L.slot[(size_t) e] - base_a;
                            if (delta > (uintptr_t) INT64_MAX || (delta % 16 != 0)) {
                                ok = false;
                                break;
                            }
                            offs[(size_t) e] = (int64_t) delta;
                        }
                        if (ok) {
                            int64_t* dst_at = L.d_all_slot_at;
                            if (!dst_at) {
                                if (d_all_slot_at_pool_ && il >= 0 && (size_t) il < all_slot_at_pool_layers_) {
                                    dst_at = d_all_slot_at_pool_ + (size_t) il * (size_t) n_expert_;
                                } else {
                                    dst_at = (int64_t*) try_dmalloc((size_t) n_expert_ * sizeof(int64_t));
                                }
                            }
                            if (dst_at) {
                                h2d(dst_at, offs.data(), (size_t) n_expert_ * sizeof(int64_t));
                                L.d_all_slot_at = dst_at;
                                L.all_slot0 = s0;
                                L.h_all_slot_snap = L.slot;
                                slots_valid = true;
                            }
                        }
                    }
                }
            }
            if (slots_valid) {
                const size_t cap_tiles = (size_t) n_expert_ + (cap + 63u) / 64u;
                if (!d_moe_grp_offsets_ || !d_moe_grp_tiles_ || !d_moe_grp_ntiles_ || moe_grp_tiles_cap_ < cap_tiles) {
                    const auto align256 = [](size_t x) noexcept { return (x + 255u) / 256u * 256u; };
                    const size_t off_bytes = align256((size_t) n_expert_ * sizeof(int32_t));
                    const size_t tile_bytes = align256(cap_tiles * sizeof(uint32_t));
                    const size_t total_grp_bytes = off_bytes + tile_bytes + 256u;
                    uint8_t* const grp_base = (uint8_t*) try_dmalloc(total_grp_bytes);
                    if (grp_base) {
                        d_moe_grp_offsets_ = (int32_t*) grp_base;
                        d_moe_grp_tiles_ = (uint32_t*) (grp_base + off_bytes);
                        d_moe_grp_ntiles_ = (int32_t*) (grp_base + off_bytes + tile_bytes);
                        moe_grp_tiles_cap_ = cap_tiles;
                    }
                }
                const int max_tiles = std::min(rr, n_expert_ + (rr + 63) / 64);
                if (d_moe_grp_offsets_ && d_moe_grp_tiles_ && d_moe_grp_ntiles_ &&
                    max_tiles > 0 && max_tiles <= 65535 && (size_t) max_tiles <= moe_grp_tiles_cap_) {
                    const bool use_flat_swiglu =
                        (ff > 0 && (ff % 64) == 0 && hx_ != nullptr && ((uintptr_t) hx_ % 16 == 0));
                    const bool use_sm120_128 =
                        use_flat_swiglu && n >= 128 && Mmq::nvfp4_sm120_active() &&
                        ((uintptr_t) mq_ % 16 == 0) && ((uintptr_t) mq2_ % 16 == 0);
                    moe_shared(L, il, n);
                    ProfNExpertScope prof_moe_scope(n_expert_, n_used_, n);
                    const float* const d_s_down = (!L.h_s_down.empty() && L.s_down.p) ? fp(L.s_down) : nullptr;
                    const float limit = clamp_exp_[(size_t) il];
                    if (use_sm120_128) {
                        const int max_tiles_128 = std::min(rr, n_expert_ + (rr + 127) / 128);
                        if (!Mmq::nvfp4_group_route_128(d_ids_, d_wts_, d_s_down, n_expert_, n_used_, n, d_bounds_w,
                                                        d_moe_grp_offsets_, d_tok_w, d_row_w_w, nullptr,
                                                        d_moe_grp_tiles_, d_moe_grp_ntiles_, max_tiles_128, st_)) {
                            throw std::logic_error("moe_rows: nvfp4_group_route_128 failed for eligible NVFP4 layer");
                        }
                        if (!(has_bf16_xn(n) &&
                              Mmq::quantize_planar_bf16(reinterpret_cast<const uint16_t*>(xn_), nullptr, mq_, gt,
                                                        n_embd_, n_embd_, n, st_))) {
                            flush_bf16_xn();
                            if (!Mmq::quantize_planar(xn_, nullptr, mq_, gt, n_embd_, n_embd_, n, st_)) {
                                throw std::logic_error("moe_rows: quantize_planar(xn) failed for eligible NVFP4 layer");
                            }
                        }
                        if ((ff % 64) == 0 && (ff & 7) == 0 && !opt_.dump) {
                            uint16_t* const hx_bf16 = reinterpret_cast<uint16_t*>(hx_);
                            if (!mmq_->mul_at_flat_swiglu_128_bf16(
                                    L.all_slot0, L.d_all_slot_at, gt, ff, n_embd_, mq_, d_bounds_w, d_moe_grp_tiles_,
                                    d_moe_grp_ntiles_, max_tiles_128, n, hx_bf16, ff, limit, 1.0f, 1.0f, es.gate,
                                    es.up, st_, d_tok_w, /*at_aligned16=*/true)) {
                                throw std::logic_error(
                                    "moe_rows: mul_at_flat_swiglu_128_bf16 failed for eligible NVFP4 GU+SwiGLU projection");
                            }
                            if (!Mmq::quantize_planar_bf16(hx_bf16, nullptr, mq2_, dt, ff, ff, rr, st_)) {
                                throw std::logic_error(
                                    "moe_rows: quantize_planar_bf16(hx) failed for eligible NVFP4 layer");
                            }
                        } else {
                            if (!mmq_->mul_at_flat_swiglu_128(
                                    L.all_slot0, L.d_all_slot_at, gt, ff, n_embd_, mq_, d_bounds_w, d_moe_grp_tiles_,
                                    d_moe_grp_ntiles_, max_tiles_128, n, hx_, ff, limit, 1.0f, 1.0f, es.gate, es.up,
                                    st_, d_tok_w, /*at_aligned16=*/true)) {
                                throw std::logic_error(
                                    "moe_rows: mul_at_flat_swiglu_128 failed for eligible NVFP4 GU+SwiGLU projection");
                            }
                            if (!Mmq::quantize_planar(hx_, nullptr, mq2_, dt, ff, ff, rr, st_)) {
                                throw std::logic_error("moe_rows: quantize_planar(hx) failed for eligible NVFP4 layer");
                            }
                        }
                        if (!mmq_->mul_at_scatter_flat_128(
                                L.all_slot0 + L.gu2(), L.d_all_slot_at, dt, n_embd_, ff, mq2_, d_bounds_w,
                                d_moe_grp_tiles_, d_moe_grp_ntiles_, max_tiles_128, d_tok_w, d_row_w_w, rr, fo_,
                                n_embd_, st_, nullptr, /*at_aligned16=*/true)) {
                            throw std::logic_error(
                                "moe_rows: mul_at_scatter_flat_128 failed for eligible NVFP4 down projection");
                        }
                    } else {
                        if (!Mmq::nvfp4_group_route(d_ids_, d_wts_, d_s_down, n_expert_, n_used_, n, d_bounds_w,
                                                    d_moe_grp_offsets_, d_tok_w, d_row_w_w,
                                                    (!use_flat_swiglu && needs_ex) ? d_ex_ : nullptr, d_moe_grp_tiles_,
                                                    d_moe_grp_ntiles_, max_tiles, st_)) {
                            throw std::logic_error("moe_rows: nvfp4_group_route failed for eligible NVFP4 layer");
                        }
                        if (!(has_bf16_xn(n) &&
                              Mmq::quantize_bf16(reinterpret_cast<const uint16_t*>(xn_), nullptr, mq_, gt,
                                                 n_embd_, n_embd_, n, st_))) {
                            flush_bf16_xn();
                            Mmq::quantize(xn_, nullptr, mq_, gt, n_embd_, n_embd_, n, st_);
                        }
                        bool q64_done = false;
                        if (use_flat_swiglu && nvfp4_ada::active() && Mmq::nvfp4(gt, n_embd_) && Mmq::nvfp4(dt, ff) &&
                            hx_ != nullptr && ((L.gu2() & 15u) == 0u) &&
                            (static_cast<size_t>(rr) * static_cast<size_t>(ff) * sizeof(float)) >=
                                nvfp4_ada::q64_xq_bytes(rr, ff) &&
                            nvfp4_ada::nvfp4_ada_q64_eligible(ff, n_embd_, reinterpret_cast<uintptr_t>(L.all_slot0),
                                                              reinterpret_cast<uintptr_t>(mq_),
                                                              reinterpret_cast<uintptr_t>(hx_), true)) {
                            if (nvfp4_ada::mul_at_flat_swiglu_q64(L.all_slot0, L.d_all_slot_at, ff, n_embd_, mq_,
                                                                  d_bounds_w, d_moe_grp_tiles_, d_moe_grp_ntiles_,
                                                                  max_tiles, n, rr, hx_, limit, 1.0f, 1.0f, es.gate,
                                                                  es.up, st_, d_tok_w, /*at_aligned16=*/true)) {
                                if (!nvfp4_ada::mul_at_scatter_flat_q64(
                                        L.all_slot0 + L.gu2(), L.d_all_slot_at, n_embd_, ff, hx_, d_bounds_w,
                                        d_moe_grp_tiles_, d_moe_grp_ntiles_, max_tiles, d_tok_w, d_row_w_w, rr, fo_,
                                        n_embd_, st_, nullptr, /*at_aligned16=*/true)) {
                                    throw std::runtime_error(
                                        "Engine::moe_rows: mul_at_scatter_flat_q64 unexpectedly failed after Q64 GU");
                                }
                                q64_done = true;
                            }
                        }
                        if (!q64_done) {
                            if (use_flat_swiglu) {
                                if (!mmq_->mul_at_flat_swiglu(L.all_slot0, L.d_all_slot_at, gt, ff, n_embd_, mq_,
                                                              d_bounds_w, d_moe_grp_tiles_, d_moe_grp_ntiles_, max_tiles,
                                                              n, hx_, ff, limit, 1.0f, 1.0f, es.gate, es.up, st_,
                                                              d_tok_w, true)) {
                                    throw std::logic_error("moe_rows: mul_at_flat_swiglu failed for eligible NVFP4 layer");
                                }
                                Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rr, st_);
                            } else {
                                if (!mmq_->mul_at_flat(L.all_slot0, L.d_all_slot_at, gt, ff2, n_embd_, mq_, d_bounds_w,
                                                       d_moe_grp_tiles_, d_moe_grp_ntiles_, max_tiles, nullptr, n, gu_,
                                                       ff2, st_, d_tok_w, true)) {
                                    throw std::logic_error("moe_rows: mul_at_flat failed for eligible NVFP4 GU projection");
                                }
                                if (!Mmq::swiglu_nvfp4(gu_, mq2_, dt, n_ff_exp_, rr, limit, 1.0f, 1.0f,
                                                       needs_ex ? d_ex_ : nullptr, es.gate, es.up, st_)) {
                                    throw std::logic_error("moe_rows: swiglu_nvfp4 failed for eligible NVFP4 layer");
                                }
                            }
                            if (!mmq_->mul_at_scatter_flat(L.all_slot0 + L.gu2(), L.d_all_slot_at, dt, n_embd_, ff, mq2_,
                                                           d_bounds_w, d_moe_grp_tiles_, d_moe_grp_ntiles_, max_tiles,
                                                           d_tok_w, d_row_w_w, rr, fo_, n_embd_, st_, nullptr, true)) {
                                throw std::logic_error("moe_rows: mul_at_scatter_flat failed for eligible NVFP4 layer");
                            }
                        }
                    }
                    stats_.batch_cached += rr;
                    stats_.gpu_experts += rr;
                    if (ev_free_) ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
                    if (!ring && opt_.stage_ring && ev_slot_free_[0] && ev_slot_free_[1]) {
                        ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[0], cs(st_)), "expert staging");
                        ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[1], cs(st_)), "expert staging");
                    }
                    return;
                }
            }
        }
        if (prompt_layout_trimmed_) ensure_untrimmed_prompt_buffers();
    }
#endif
#if defined(STRATA_GPU_METAL)
    bool shared_done = false;
    if (all_cached() && on_card && d_slots_ && !opt_.dump && !L.mixed() && !gelu_ && situ_beta_ <= 0.f &&
        L.h_s_gate.empty() && L.h_s_up.empty() && L.h_s_down.empty() &&
        ((!L.planar_moe_n16 && opt_.metal_optimize && poly::metal_moe_a10_b64_enabled() && n >= kStageRows && n <= 64 &&
          poly::metal_moe_a10_b64_fits((int) L.gu_type, (int) L.d_type, n_expert_, n_used_,
                                       n_embd_, n_ff_exp_, n, L.planar_q6_n8)) ||
         metal_moe_mpp_a10_ready_for((int) L.gu_type, (int) L.d_type, n_expert_, n_embd_, n_ff_exp_,
                                     L.planar_q6_n8, L.planar_moe_n16) ||
         (!L.planar_q6_n8 && !L.planar_moe_n16 &&
          metal_moe_mpp_ready_for((int) L.gu_type, (int) L.d_type, n_expert_, n_embd_, n_ff_exp_)))) {
        const bool include_draft =
            draft_ && (size_t) n_layer_ < layers_.size() && layers_[(size_t) n_layer_].moe;
        const size_t slot_layers = include_draft ? layers_.size() : (size_t) n_layer_;
        bool layer_nonnull = il >= 0 && (size_t) il < slot_layers && (int) L.slot.size() == n_expert_;
        for (int e = 0; e < n_expert_ && layer_nonnull; ++e) layer_nonnull = L.slot[(size_t) e] != nullptr;
        if (layer_nonnull) {
            bool slots_ok = h_slots_.size() == slot_layers * (size_t) n_expert_ && !slots_table_dirty_;
            if (!slots_ok && h_slots_.size() == slot_layers * (size_t) n_expert_) {
                slots_ok = true;
                for (int jl = lo_; jl < hi_ && slots_ok; ++jl) {
                    const Layer& LL = layers_[(size_t) jl];
                    for (int e = 0; e < n_expert_ && slots_ok && LL.moe; ++e)
                        slots_ok = h_slots_[(size_t) jl * n_expert_ + (size_t) e] == LL.slot[(size_t) e];
                }
                if (include_draft && slots_ok) {
                    const Layer& LL = layers_[(size_t) n_layer_];
                    for (int e = 0; e < n_expert_ && slots_ok; ++e)
                        slots_ok = h_slots_[(size_t) n_layer_ * n_expert_ + (size_t) e] == LL.slot[(size_t) e];
                }
            }
            if (!slots_ok) {
                h_slots_.assign(slot_layers * (size_t) n_expert_, nullptr);
                for (int jl = lo_; jl < hi_; ++jl) {
                    if (!layers_[(size_t) jl].moe) continue;
                    std::copy(layers_[(size_t) jl].slot.begin(), layers_[(size_t) jl].slot.end(),
                              h_slots_.begin() + (ptrdiff_t) jl * n_expert_);
                }
                if (include_draft) {
                    const Layer& LL = layers_[(size_t) n_layer_];
                    std::copy(LL.slot.begin(), LL.slot.end(), h_slots_.begin() + (ptrdiff_t) n_layer_ * n_expert_);
                }
                h2d(d_slots_, h_slots_.data(), h_slots_.size() * sizeof(void*));
                upload_metal_layer_d_slots(include_draft);
                sync_st("expert slots");
                slots_moved();
                ck(gpu::metal::register_indirect(d_slots_, h_slots_.data(), h_slots_.size()), "expert dependencies");
                register_metal_layer_d_slots(include_draft);
                if (!d_zslots_) slots_table_dirty_ = false;
            }
            const bool try_b64 = !L.planar_moe_n16 && opt_.metal_optimize &&
                                 poly::metal_moe_a10_b64_enabled() && n >= kStageRows && n <= 64;
            MetalDeferredMoeCombine* defer_mc = nullptr;
            if (!try_b64 &&
                metal_moe_mpp_a10_can_defer_combine((int) L.gu_type, (int) L.d_type, L.gu_bytes, L.gu2(),
                                                    n_expert_, n_used_, n_embd_, n_ff_exp_, n,
                                                    L.planar_q6_n8, L.planar_moe_n16, st_)) {
                defer_mc = metal_begin_defer_moe_combine(L, il, n);
            }
            moe_shared(L, il, n);
            moe_same.reset();
            shared_done = true;
            const void* const ffn_xh_in =
                (ffn_xh_ != nullptr && ffn_xh_layer_ == il && ffn_xh_rows_ == n &&
                 ffn_xh_recorded_ == recording_)
                    ? ffn_xh_
                    : nullptr;
            ProfNExpertScope prof_moe_scope(n_expert_, n_used_, n);
            // The MPP path routes on the card without a host sync, so it skips the host use_ / prompt_use_ /
            // prompt_rows_ counts the paths below keep.  It needs all_cached(): no eviction decisions this run read
            // them; only a later --profile save sees fewer prompt picks.
            if (!defer_mc && try_b64 &&
                poly::metal_moe_a10_b64_run(layer_d_slots(il), (int) L.gu_type, (int) L.d_type,
                                            L.gu_bytes, L.gu2(), n_expert_, n_used_,
                                            n_embd_, n_ff_exp_, n, clamp_exp_[(size_t) il],
                                            xn_, d_ids_, d_wts_, fo_, st_,
                                            /*add_to_out=*/true, L.planar_q6_n8,
                                            /*xn_h_pre=*/ffn_xh_in)) {
                stats_.batch_cached += rr;
                stats_.gpu_experts += rr;
                return;
            }
            if (metal_moe_mpp_a10_run(layer_d_slots(il), (int) L.gu_type, (int) L.d_type,
                                      L.gu_bytes, L.gu2(), n_expert_, n_used_, n_embd_, n_ff_exp_, n,
                                      clamp_exp_[(size_t) il], xn_, d_ids_, d_wts_, fo_, st_,
                                      /*xn_h_pre=*/ffn_xh_in, /*add_to_out=*/true,
                                      L.planar_q6_n8, L.planar_moe_n16, defer_mc)) {
                stats_.batch_cached += rr;
                stats_.gpu_experts += rr;
                return;
            }
            if (defer_mc) {
                metal_cancel_defer_moe_combine(il, n);
                if (metal_moe_mpp_a10_run(layer_d_slots(il), (int) L.gu_type, (int) L.d_type,
                                          L.gu_bytes, L.gu2(), n_expert_, n_used_, n_embd_, n_ff_exp_, n,
                                          clamp_exp_[(size_t) il], xn_, d_ids_, d_wts_, fo_, st_,
                                          /*xn_h_pre=*/ffn_xh_in, /*add_to_out=*/true,
                                          L.planar_q6_n8, L.planar_moe_n16, nullptr)) {
                    stats_.batch_cached += rr;
                    stats_.gpu_experts += rr;
                    return;
                }
            }
            if (L.planar_moe_n16) {
                metal_planar_moe_n16_abort_unsupported("moe_rows(moe_mpp_a10_run failed)", L.slot[0]);
            }
            if (L.planar_q6_n8) {
                metal_planar_q6_n8_abort_unsupported("moe_rows(moe_mpp_a10_run failed)", L.slot[0] + L.gu2());
            }
            ensure_metal_moe_mmq_buffers(n);
            bool combined = false;
            if (metal_moe_mpp_run(layer_d_slots(il), (int) L.gu_type, (int) L.d_type,
                                  L.gu_bytes, L.gu2(), n_expert_, n_used_, n_embd_, n_ff_exp_, n,
                                  clamp_exp_[(size_t) il], xn_, d_ids_, dx_, st_, d_wts_, fo_, &combined)) {
                stats_.batch_cached += rr;
                stats_.gpu_experts += rr;
                if (!combined) moe_sum(dx_, d_wts_, fo_, n_embd_, n_used_, n, st_);
                return;
            }
        }
    }
    if (L.planar_moe_n16) {
        metal_planar_moe_n16_abort_unsupported("moe_rows(non-a10 fallback)",
                                               L.slot.empty() ? nullptr : L.slot[0]);
    }
    ensure_metal_moe_mmq_buffers(n);
#endif
    flush_bf16_xn();
    if (on_card) {
        copy2(d_ids_, h_ids_, rr, d_wts_, w, rr, st_);
        if (spare) copy2(xn_, h_x_, n * n_embd_, nullptr, nullptr, 0, st_);
    } else if (spare) {
        copy2(rl_, h_rl_, n * n_expert_, xn_, h_x_, n * n_embd_, st_);
    } else {
        ck(cudaMemcpyAsync(h_rl_, rl_, (size_t) n * n_expert_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "router");
    }
    ck(cudaEventRecord((cudaEvent_t) ev_, cs(st_)), "router");

#if defined(STRATA_GPU_METAL)
    if (!shared_done) moe_shared(L, il, n);
    moe_same.reset();
#elif defined(STRATA_POLY_HIP_F16_WMMA)
    SideJoinGuard sh_guard{*this, false};
    const float* defer_sh_gate = nullptr;
    bool sh_launched_async = false;
#if defined(__linux__)
    XdnaLinearEngine* sh_npu_eng = nullptr;
    bool sh_launched_npu = false;
#endif
    {
        const bool reuse_xn = (!recording_ && hip_xn_f16_rows_ == n && hip_xn_f16_stride_ >= n_embd_);
        const int x_str = reuse_xn ? hip_xn_f16_stride_ : hip_xn_f16_target_stride(n);
        if (!recording_ && side_st_ && ev_side_fork_ && ev_side_done_ &&
            n >= kStageRows && all_cached() && !opt_.dump && !L.mixed() && !gelu_ && situ_beta_ <= 0.f &&
            !moe_sum_later(n) && !prompt_lent_ && !work_lent_ &&
            g_ && u_ && h_ && fo_ && ((reinterpret_cast<uintptr_t>(h_) & 15u) == 0u) &&
            n_ff_shexp_ > 0 && (n_ff_shexp_ & 3) == 0 &&
            L.sh_gate.p && L.sh_up.p && L.sh_down.p &&
            L.sh_gate.scale == 1.0f && L.sh_up.scale == 1.0f && L.sh_down.scale == 1.0f &&
            L.sh_gate.n_in == n_embd_ && L.sh_up.n_in == n_embd_ &&
            L.sh_gate.n_out == n_ff_shexp_ && L.sh_up.n_out == n_ff_shexp_ &&
            L.sh_down.n_in == n_ff_shexp_ && L.sh_down.n_out == n_embd_ &&
            hip_f16_wmma_moe_pair_takes((int) L.gu_type, n_embd_) &&
            hip_f16_wmma_moe_down_takes((int) L.d_type, n_ff_exp_) &&
            hip_f16_wmma_dense_takes((int) L.sh_gate.type, L.sh_gate.n_out, L.sh_gate.n_in) &&
            hip_f16_wmma_dense_takes((int) L.sh_up.type, L.sh_up.n_out, L.sh_up.n_in) &&
            hip_f16_wmma_dense_takes((int) L.sh_down.type, L.sh_down.n_out, L.sh_down.n_in) &&
            mqx_ != nullptr && (size_t) n * (size_t) x_str * sizeof(uint16_t) <= mqx_bytes_ &&
            q4_hip_claim_async_shexp(this, n, &defer_sh_gate)) {
            if (!reuse_xn) {
                invalidate_mqx();
                hip_f32_to_f16_rows(xn_, mqx_, n, n_embd_, n_embd_, st_, nullptr, x_str);
                hip_xn_f16_rows_ = n;
                hip_xn_f16_stride_ = x_str;
            }
            const float lim = clamp_shexp_[(size_t) il];
            const float clamp_v = (std::isfinite(lim) && lim > 0.f) ? lim : 0.f;
            side_fork();
            sh_guard.active = true;
#if defined(__linux__)
            sh_npu_eng = npu_xdna_find_engine(this);
            if (sh_npu_eng != nullptr && sh_npu_eng->has_shexp(il) &&
                n >= XdnaLinearEngine::kMinRows && n <= XdnaLinearEngine::kMPad &&
                sh_npu_eng->submit_shexp(il, mqx_, n, x_str, clamp_v, side_st_)) {
                sh_launched_npu = true;
                sh_launched_async = true;
            } else
#endif
            {
                if (!hip_f16_wmma_dense((int) L.sh_gate.type, L.sh_gate.p, L.sh_gate.n_out, L.sh_gate.n_in,
                                        mqx_, n, g_, L.sh_gate.n_out, side_st_, x_str) ||
                    !hip_f16_wmma_dense((int) L.sh_up.type, L.sh_up.p, L.sh_up.n_out, L.sh_up.n_in,
                                        mqx_, n, u_, L.sh_up.n_out, side_st_, x_str)) {
                    throw std::logic_error("moe_rows: async shared expert gate/up launch failed");
                }
                hip_swiglu_clamp_f16(g_, u_, h_, (size_t) n * (size_t) n_ff_shexp_, clamp_v, side_st_);
                if (!hip_f16_wmma_dense((int) L.sh_down.type, L.sh_down.p, L.sh_down.n_out, L.sh_down.n_in,
                                        h_, n, fo_, L.sh_down.n_out, side_st_)) {
                    throw std::logic_error("moe_rows: async shared expert down launch failed");
                }
                sh_launched_async = true;
            }
        }
    }
    if (!sh_launched_async) moe_shared(L, il, n);
#else
    moe_shared(L, il, n);
#endif
    ProfNExpertScope prof_moe_rows_scope(n_expert_, n_used_, n);

    // read() takes a layer's calls one after the other, so the buffer may hold this layer's experts from the
    // call before (staged_).  The ones copied ahead do not depend on the routing and are this call's too.  A
    // later round is this call's only if it routes to the same experts, and waiting to see means nothing is
    // copied ahead meanwhile.  That pays when the card gets to the routing in under half the time the copy
    // ahead takes: most of that copy then holds the card up.
    //
    // A small call on its own copies only the experts it routes to.  With another launch's experts the batched
    // kernels would split its sums another way, so it cannot take what a call before it left.  In a read of
    // several calls it copies ahead as the others do, and the copy is theirs too.
    if (ahead) plan_ahead(L, il);
    const int n_ahead = ahead ? (int) L.ahead.size() : 0;
    // Under a freeze the staging decisions are the measured times', and those are the machine's, not the
    // request's: a frozen answer takes the staging as it finds it, which is what the first token saw.
    // A layer's next call, in a read of several, finds its experts where the call before left them, as `mine` does for the
    // one buffer: when that call copied them all ahead (its rounds are the ahead rounds and no others) and they are the
    // same, nothing is copied and the rounds keep their halves.
    const bool ring_mine = ring && n_ahead > 0 && ring_il_ == il && ring_ahead_.size() == (size_t) n_ahead &&
                           std::equal(L.ahead.begin(), L.ahead.begin() + n_ahead, ring_ahead_.begin());
    if (ring_mine) ring_base = ring_held_base_;
    // STRATA_POLY_STAGE_NEXT: the last call of the layer before copied this layer's rounds into the halves as its own
    // rounds left them (card() below); they are this call's when they are the same
    const bool ring_next_mine = ring && !ring_mine && n_ahead > 0 && ring_next_il_ == il &&
                                ring_next_ahead_.size() == (size_t) n_ahead &&
                                std::equal(L.ahead.begin(), L.ahead.begin() + n_ahead, ring_next_ahead_.begin());
    if (ring_next_mine) ring_base = ring_next_base_;
    if (ring_next_il_ == il) ring_next_il_ = -1;   // taken, or a copy the up stream orders before this call's own
    const bool ring_have = ring_mine || ring_next_mine;
    const bool mine = !ring && ahead && staged_il_ == il &&
                      (staged_ == L.ahead || (freeze_experts_ ? true : 2 * route_ms_ < ahead_ms_));
    const bool early = n_ahead > 0 && !mine;
    if (mine && next_up_il_ == il) {   // the layer before copied them on the upload stream (next_copy())
        ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
        next_up_il_ = -1;
    }
    // --stage-next without the ring: the next MoE layer of the read, whose experts that go ahead this layer's last call
    // copies (next_copy()); without a pinned copy of them, gathered meanwhile (next_gather())
    int next_j = -1;
    if (opt_.stage_next && !opt_.stage_ring && !ring && ahead && next_read_ && up_ && ev_ahead_ && ev_free_) {
        int j = il + 1;
        while (j < hi_ && !layers_[(size_t) j].moe) ++j;
        if (j < hi_) next_j = j;
        const int b = j & 1;
        if (next_j >= 0 && mirror_of_.empty() && bulk_pin_empty() && next_il_[b] != j) {
            Layer& LJ = layers_[(size_t) j];
            plan_ahead(LJ, j);
            if (!LJ.ahead.empty()) {
                next_join(b);
                const size_t need = stage_bytes_ + 256 + kTail;
                if (next_pin_bytes_ < need || !next_pin_[0] || !next_pin_[1]) {
                    drop_next_gather();
                    for (int k = 0; k < 2; ++k) {
                        if (next_ev_[k]) ck(cudaEventSynchronize((cudaEvent_t) next_ev_[k]), "expert staging");
                        hfree(next_pin_[k]);
                        next_pin_[k] = nullptr;
                    }
                    next_pin_bytes_ = 0;
                    for (int k = 0; k < 2; ++k) {
                        next_pin_[k] = (uint8_t*) hmalloc(need, "pinned memory");
                        if (!next_ev_[k]) {
                            cudaEvent_t ev = nullptr;
                            ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cudaEventCreate");
                            next_ev_[k] = ev;
                        }
                    }
                    next_pin_bytes_ = need;
                }
                next_ex_[b].assign(LJ.ahead.begin(), LJ.ahead.end());
                next_gather(b, j);
            }
        }
    }
    int n_early = 0;   // the ring's rounds copied already
#if defined(STRATA_GPU_METAL)
    if (metal_ring) {
        // Metal async double-buffered staging: kick off missing L.ahead halves in the background ONLY into
        // halves that do not already hold another round of this same layer `il` (preserving hot pack-to-pack
        // resident hits when n_round >= 3).
        if (n_ahead > 0) {
            const int m_chunk[2] = {std::min(ring_n, n_ahead), std::max(0, std::min(ring_n, n_ahead - ring_n))};
            const int32_t* p_chunk[2] = {L.ahead.data(), L.ahead.data() + ring_n};
            bool chunk_present[2] = {false, false};
            bool slot_used[2] = {mstage_half_[0].il == il, mstage_half_[1].il == il};
            for (int c = 0; c < 2; ++c) {
                if (m_chunk[c] <= 0) continue;
                for (int s = 0; s < 2; ++s) {
                    if (mstage_half_[s].matches(il, p_chunk[c], m_chunk[c])) {
                        chunk_present[c] = true;
                        slot_used[s] = true;
                        break;
                    }
                }
            }
            bool submitted = false;
            for (int c = 0; c < 2; ++c) {
                if (m_chunk[c] <= 0 || chunk_present[c]) continue;
                const int dst_slot = !slot_used[0] ? 0 : (!slot_used[1] ? 1 : -1);
                if (dst_slot < 0) break;
                if (!submitted) {
                    ck(gpu::metal::submit(cs(st_)), "expert staging");
                    submitted = true;
                }
                metal_stage_launch(L, il, p_chunk[c], m_chunk[c], (unsigned) dst_slot);
                slot_used[dst_slot] = true;
            }
        }
    } else
#endif
    if (early && ring) {
        for (int c = 0; c * ring_n < n_ahead; ++c, ++n_early)
            if (!ring_have)
                ring_copy(L, L.ahead.data() + (size_t) c * ring_n, std::min(ring_n, n_ahead - c * ring_n),
                          (ring_base + (unsigned) c) & 1u, false);
    } else if (early) {
        const Clock::time_point t = Clock::now();
        // the buffer is free once the layer before has read it
        ck(cudaStreamWaitEvent(cs(up_), (cudaEvent_t) ev_free_, 0), "expert staging");
        stage(L, L.ahead.data(), n_ahead, up_);
        ck(cudaEventRecord((cudaEvent_t) ev_ahead_, cs(up_)), "expert staging");
        if (!freeze_experts_) {   // the measured times are the machine's, not the request's: keep them out of a freeze
            ahead_ms_ = ms_since(t);
            // out already: how long before is not known until a call waits for it
            route_ms_ = cudaEventQuery((cudaEvent_t) ev_) == cudaSuccess ? 0 : ahead_ms_;
        }
    }

    const Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
    if (ahead && !early && !freeze_experts_) route_ms_ = ms_since(t0);
    stats_.route_wait_ms += ms_since(t0);

    const size_t cb_row = (size_t) n_expert_ + 1;
    const int32_t* d_tok = tab_;
    const int32_t* d_place = d_tok + cap;
    const int32_t* d_bounds = d_place + cap;
    const int32_t* d_rel = d_bounds + n_expert_ + 1;
    const float* d_w = (const float*) (d_rel + 2 * n_expert_ + 2);
    const float* d_row_w = d_w + cap;
    const int32_t* d_cb = (const int32_t*) (d_row_w + cap);
    const int32_t* d_tb = d_cb + kClasses * cb_row;

    // A token's routing is a softmax over every expert and a search for the largest few.  On one thread it was
    // 0.9 s of the 2.4 s a 7,709-token prompt took with 40 layers of 256 experts, so the host's threads take a
    // stretch of tokens each.
    const int parts = on_card ? 0 : std::min(workers_->threads(), (n + kStageRows - 1) / kStageRows);
    if (on_card) std::copy(h_ids_, h_ids_ + rr, ids_.begin());
    if (parts > 0 && pbias && prefill_bias_tmp_.size() < (size_t) parts * (size_t) n_expert_)
        prefill_bias_tmp_.resize((size_t) parts * (size_t) n_expert_);
    if (parts > 0) workers_->run(parts, [&](int p) {
        float* tmp = route_tmp_.data() + (size_t) p * 2 * n_expert_;
        float* bbuf = pbias ? prefill_bias_tmp_.data() + (size_t) p * n_expert_ : nullptr;
        const int end = (int) ((int64_t) n * (p + 1) / parts);
        for (int t = (int) ((int64_t) n * p / parts); t < end; ++t) {
            const float* sc = h_rl_ + (size_t) t * n_expert_;
            const int32_t tok = tok_ ? tok_[t] : -1;
            int32_t* id = ids_.data() + (size_t) t * n_used_;
            float* wt = w + (size_t) t * n_used_;
            if (pbias) route_prefill_cached(L, il, sc, tok, opt_.prefill_cache_bias, id, wt, tmp, bbuf);
            else route(il, sc, tok, id, wt, tmp);
        }
    });
    // Invariant: when route_card() == true, d_ids_/d_wts_ were copied into host ids_/w above and are
    // never read again; every downstream GPU consumer (placement, tab_/d_w, moe_sum) uses host-pruned ids_/w.
    int64_t prefill_pruned = 0;
    const float pf_skip = !block_pass_ ? effective_prefill_skip_weight(pbias) : 0.f;
    if (pf_skip > 0.f && !all_cached()) {
        prefill_pruned = prune_prefill_tail_cold(L, il, n, ids_.data(), w, pf_skip);
        stats_.tail_experts += prefill_pruned;
    }
    count_.assign((size_t) n_expert_, 0);
    for (int i = 0; i < rr; ++i) {
        const int32_t id = ids_[(size_t) i];
        if (id < 0 || id >= n_expert_) continue;
        ++count_[(size_t) id];
        ++use_[(size_t) il * n_expert_ + (size_t) id];
        if (pool_) prompt_use_[(size_t) il * n_expert_ + (size_t) id] += 1.f;
    }
    if (pool_ && il == first_moe_layer()) prompt_rows_ += n;
    // The CPU computes some of the routed experts outside VRAM while the others are copied: the ones the fewest
    // tokens chose, whose copy costs as much as any other's and which cost the CPU about as much as their tokens.
    int n_spare = 0, n_cpu = 0;
    const int size = std::clamp((int) std::bit_width((unsigned) n) - 6, 0, 4);   // which of share_
    on_cpu_.assign((size_t) n_expert_, 0);
    if (spare) {
        spare_.clear();
        // under the RAM budget, the ones in kept_, pool_, or cold_lut only: the card gets the others through the staging buffer
        const uint8_t* kept = kept_.empty() ? nullptr : kept_.data() + (size_t) il * n_expert_;
        for (int e = 0; e < n_expert_; ++e)
            if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] &&
                ((!stage_uncached_ && !pool_ && opt_.ram_experts_mib < 0 && !bounded_pinned_) || (kept && kept[e]) ||
                 pool_has(il, e) || has_cold_lut(il, e) || bulk_pin_has(il, e)))
                spare_.push_back(e);
        std::stable_sort(spare_.begin(), spare_.end(),
                         [&](int32_t a, int32_t b) { return count_[(size_t) a] < count_[(size_t) b]; });
        n_spare = (int) spare_.size();
        const double s = opt_.cpu_share > 0 ? std::min(opt_.cpu_share, 1.f)
                                             : stable_decision_read ? 0.5 : share_[size];
        n_cpu = (int) std::lround(s * n_spare);
        for (int j = 0; j < n_cpu; ++j) on_cpu_[(size_t) spare_[(size_t) j]] = 1;
    }
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    bool sme_active = false;
    int sme_cpu_rows = 0;
    const float* sme_xn_host = nullptr;
    if (sme_eligible) {
        sme_xn_host = static_cast<const float*>(gpu::host_view(xn_));
        if (sme_xn_host) {
            sme_cpu_rows = select_sme_prefill_experts(L, il, sme_env, rr, n_ahead);
            if (!sme_experts_.empty()) {
                sme_active = true;
                sme_off_.assign((size_t) n_expert_, 0);
                sme_cur_.assign((size_t) n_expert_, 0);
                int off = 0;
                for (const int32_t e : sme_experts_) {
                    sme_off_[(size_t) e] = off;
                    sme_cur_[(size_t) e] = off;
                    off += count_[(size_t) e];
                }
                sme_tok_rows_.resize((size_t) off);
                sme_tok_weights_.resize((size_t) off);
            }
        }
    }
    const auto gpu_count = [&](int32_t e) -> int {
        return (sme_active && on_sme_[(size_t) e]) ? 0 : count_[(size_t) e];
    };
#endif
    // The cached experts that have rows, class after class and a class's in the order of the slots (chan_ has
    // every cached expert in that order); the experts already on their way; then the others that have rows.
    chan_.clear();
    for (int e = 0; e < n_expert_; ++e)
        if (L.slot[(size_t) e]) chan_.push_back(e);
    std::sort(chan_.begin(), chan_.end(),
              [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
    const int n_chan = (int) chan_.size();
    group_.clear();
    for (int c = 0; c < kClasses; ++c)
        for (const int32_t e : chan_)
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
            if (gpu_count(e) > 0 && tile_class(gpu_count(e)) == c) group_.push_back(e);
#else
            if (count_[(size_t) e] > 0 && tile_class(count_[(size_t) e]) == c) group_.push_back(e);
#endif
    const int n_cached = (int) group_.size();
    group_.insert(group_.end(), L.ahead.begin(), L.ahead.begin() + n_ahead);
    sent_.assign((size_t) n_expert_, 0);
    for (int j = 0; j < n_ahead; ++j) sent_[(size_t) L.ahead[(size_t) j]] = 1;
    const size_t post_ahead_off = group_.size();
    for (int e = 0; e < n_expert_; ++e)
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
        if (gpu_count(e) > 0 && !L.slot[(size_t) e] && !sent_[(size_t) e] && !on_cpu_[(size_t) e])
#else
        if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] && !sent_[(size_t) e] && !on_cpu_[(size_t) e])
#endif
            group_.push_back(e);
    if (!bulk_pin_empty() && group_.size() > post_ahead_off)
        sort_bulk_pin_experts(il, group_.data() + post_ahead_off, group_.data() + group_.size());
    const int n_group = (int) group_.size();
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    auto rows_of = [&](int g) { return gpu_count(group_[(size_t) g]); };
#else
    auto rows_of = [&](int g) { return count_[(size_t) group_[(size_t) g]]; };
#endif

    const size_t gu2 = L.gu2(), step = L.gu_step;   // a slot's down is gu2 in; staged experts are step apart
    // a round is what the staging buffer holds at a time; round_ has the first group of each, and the end
    const int per_round = ring ? ring_n : (int) (stage_bytes_ / (step + L.d_bytes));
    round_.assign(1, n_cached);
    if (n_ahead > 0 && ring) {   // a half each: the rounds copied ahead are the first
        for (int a = 0; a < n_ahead; a += ring_n) round_.push_back(n_cached + std::min(a + ring_n, n_ahead));
    } else if (n_ahead > 0) {
        round_.push_back(n_cached + n_ahead);
    }
    while (round_.back() < n_group) round_.push_back(std::min(round_.back() + per_round, n_group));
    const int n_round = (int) round_.size() - 1;
    const int n_tile = (int) staged_tiles_.size() + 1;   // the size classes of a round's experts
    const size_t tile_row = (size_t) 2 * n_expert_ + 2;
    const auto tile_of = [&](int rows) {
        int t = 0;
        while (t < n_tile - 1 && rows > staged_tiles_[(size_t) t]) ++t;
        return t;
    };
    std::fill(first_.begin(), first_.end(), 0);
    int at = 0;
    for (int g = 0; g < n_cached; ++g) {
        bounds[g] = at;
        first_[(size_t) group_[(size_t) g]] = at;
        at += rows_of(g);
    }
    bounds[n_cached] = at;
    round_row_.assign((size_t) n_round + 1, 0);
    if (n_tile == 1) {
        for (int g = n_cached; g < n_group; ++g) {
            bounds[g] = at;
            first_[(size_t) group_[(size_t) g]] = at;
            at += rows_of(g);
        }
        bounds[n_group] = at;
        for (int r = 0; r <= n_round; ++r) round_row_[(size_t) r] = bounds[round_[(size_t) r]];
    } else {
        // A round's rows lie class after class, and a class has bounds in which the other classes' experts have none
        // (as the cached experts' cb below), so that a launch's tile is as wide as its class's largest expert needs.
        // A row's product does not depend on the tile it is in, so the results are one launch's (within rounding
        // where MMQ uses stream-k).
        for (int r = 0; r < n_round; ++r) {
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            round_row_[(size_t) r] = at;
            for (int k = 0; k < n_tile; ++k) {
                int32_t* ta = tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                int32_t* tr = ta + (size_t) n_tile * tile_row;
                for (int j = 0; j < m; ++j) {
                    ta[j] = at;
                    tr[j] = at - round_row_[(size_t) r];
                    if (tile_of(rows_of(g0 + j)) == k) {
                        first_[(size_t) group_[(size_t) (g0 + j)]] = at;
                        at += rows_of(g0 + j);
                    }
                }
                ta[m] = at;
                tr[m] = at - round_row_[(size_t) r];
            }
        }
        round_row_[(size_t) n_round] = at;
        bounds[n_group] = at;
    }
    const int rg = at;   // the card's rows
    host_.clear();
    const ExpertScales es = expert_scales(L, d_ex_);
    for (int i = 0; i < rr; ++i) {
        const int32_t id = ids_[(size_t) i];
        if (id < 0 || id >= n_expert_) {
            w[i] = 0.f;
            continue;
        }
        const size_t e = (size_t) id;
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
        const float raw_w = w[i];
#endif
        if (!L.h_s_down.empty()) w[i] *= L.h_s_down[e];   // NVFP4's down scale goes on the weight (ExpertScales)
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
        if (sme_active && on_sme_[e]) {
            const int pos = sme_cur_[e]++;
            sme_tok_rows_[(size_t) pos] = i / n_used_;
            sme_tok_weights_[(size_t) pos] = raw_w;
            w[i] = 0.f;
            continue;
        }
#endif
        if (on_cpu_[e]) {   // by token, as cpu_experts() takes them, and nothing of it in the card's sum
            const float gs = es.gate ? L.h_s_gate[e] : 1.f, us = es.up ? L.h_s_up[e] : 1.f;
            if (const uint8_t* p = pool_has(il, (int) e))
                host_.push_back({p, p + L.gu_bytes, p + L.gu2(), w[i], i / n_used_, gs, us});
            else if (const uint8_t* m = mirror(il, (int) e))
                host_.push_back({m, m + L.gu_bytes, m + L.gu2(), w[i], i / n_used_, gs, us});
            else if (const uint8_t* bg = bulk_pin_gu(il, (int) e))
                host_.push_back({bg, bg + L.gu_bytes, bulk_pin_d(il, (int) e), w[i], i / n_used_, gs, us});
            else {
                host_.push_back({L.exp_gate + e * L.gu_stride, L.exp_up + e * L.u_stride, L.exp_down + e * L.d_bytes,
                                 w[i], i / n_used_, gs, us});
                clear_host_dropped(il, e);
            }
            if (cold_lut_active() && attach_cold_lut(il, (int) e, host_.back())) ++stats_.tmac_cpu_experts;
            w[i] = 0.f;
            continue;
        }
        const int row = first_[e]++;
        tok[row] = i / n_used_;
        place[row] = i;
        row_w[row] = w[i];
        h_ex_[row] = (int32_t) e;
    }
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    if (sme_active) {
        sme_jobs_.clear();
        sme_jobs_.reserve(sme_experts_.size());
        const size_t gu_row_b = L.gu_bytes / (size_t) n_ff_exp_;
        const size_t u_row_b = L.u_bytes / (size_t) n_ff_exp_;
        const size_t d_row_b = L.d_bytes / (size_t) n_embd_;
        for (const int32_t e : sme_experts_) {
            const size_t ue = (size_t) e;
            const uint8_t *wg = nullptr, *wu = nullptr, *wd = nullptr;
            if (L.slot[ue]) {
                const uint8_t* base = static_cast<const uint8_t*>(gpu::host_view(L.slot[ue]));
                wg = base;
                wu = base + L.gu_bytes;
                wd = base + L.gu2();
            } else if (const uint8_t* p = pool_has(il, e)) {
                wg = p;
                wu = p + L.gu_bytes;
                wd = p + L.gu2();
            } else if (const uint8_t* m = mirror(il, e)) {
                wg = m;
                wu = m + L.gu_bytes;
                wd = m + L.gu2();
            } else if ((!stage_uncached_ && !pool_ && opt_.ram_experts_mib < 0 && !bounded_pinned_) ||
                       (!kept_.empty() && kept_[(size_t) il * n_expert_ + ue])) {
                wg = L.exp_gate + ue * L.gu_stride;
                wu = L.exp_up + ue * L.u_stride;
                wd = L.exp_down + ue * L.d_bytes;
                clear_host_dropped(il, ue);
            }
            SmeExpertJob job{};
            job.expert_id = e;
            job.w_gate = wg;
            job.w_up = wu;
            job.w_down = wd;
            job.gu_type = (int) L.gu_type;
            job.u_type = (int) L.u_type;
            job.d_type = (int) L.d_type;
            job.gu_row_bytes = gu_row_b;
            job.u_row_bytes = u_row_b;
            job.d_row_bytes = d_row_b;
            job.tok_rows = sme_tok_rows_.data() + sme_off_[ue];
            job.tok_weights = sme_tok_weights_.data() + sme_off_[ue];
            job.m_rows = count_[ue];
            job.gate_scale = L.h_s_gate.empty() ? 1.0f : L.h_s_gate[ue];
            job.up_scale = L.h_s_up.empty() ? 1.0f : L.h_s_up[ue];
            job.down_scale = L.h_s_down.empty() ? 1.0f : L.h_s_down[ue];
            sme_jobs_.push_back(job);
        }
    }
#endif
    for (int r = 0; n_tile == 1 && r < n_round; ++r)
        for (int g = round_[(size_t) r]; g <= round_[(size_t) r + 1]; ++g)
            rel[g - n_cached + r] = bounds[g] - bounds[round_[(size_t) r]];
    // A class's launch runs over every cached expert of a run of slots, and the others must have no rows in it:
    // cb has, for each class, where an expert's rows start when only that class's experts have any.
    for (int c = 0, at = 0; c < kClasses; ++c) {
        int32_t* b = cb + (size_t) c * cb_row;
        for (int j = 0; j < n_chan; ++j) {
            b[j] = at;
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
            const int rows = gpu_count(chan_[(size_t) j]);
#else
            const int rows = count_[(size_t) chan_[(size_t) j]];
#endif
            if (rows > 0 && tile_class(rows) == c) at += rows;
        }
        b[n_chan] = at;
    }
    const size_t n_tab =
        4 * cap + 3 * (size_t) n_expert_ + 3 + kClasses * cb_row + 2 * n_tile * tile_row * (n_tile > 1);
    const int n_ex = (es.gate || es.up) && rg > 0 ? rg : 0;
    // A read of several calls copies each layer's experts outside the cache ahead (up_), and a copy of the tables
    // would wait behind them: there a kernel reads them from pinned memory.  A call alone keeps the copy.
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    if (rg > 0 || !sme_active)
#endif
    {
        if (kernel_tables_ && opt_.stage_ahead > 0 && shared_ahead_) {
            copy2(h_tab_, tab_, (int) n_tab, h_ex_, d_ex_, n_ex, st_);
        } else {
            ck(cudaMemcpyAsync(tab_, h_tab_, n_tab * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)), "expert rows");
            if (n_ex > 0)
                ck(cudaMemcpyAsync(d_ex_, h_ex_, (size_t) n_ex * sizeof(int32_t), cudaMemcpyHostToDevice, cs(st_)),
                   "expert rows");
        }
    }

    const int rc = bounds[n_cached];   // the rows of the cached experts
    stats_.batch_cached += rc;
    stats_.batch_staged += rg - rc;
    if (opt_.prefill_prefetch && n_round > 0 && !host_pages_dropped_.load(std::memory_order_relaxed) && !ring) {
        // Mirror card()'s round staging order so we prefetch the exact next round card() will actually stage.
        // When early==true, round 0 was already staged ahead; still prefetch round 1 when n_round > 1.
        int pf_kept = -1;
        for (int r = 0; r < n_round && mine && pf_kept < 0; ++r) {
            const auto first = group_.begin() + round_[(size_t) r], last = group_.begin() + round_[(size_t) r + 1];
            if ((size_t) (last - first) == staged_.size() && std::equal(first, last, staged_.begin()))
                pf_kept = r;
        }
        const int pf_from = mine && pf_kept < 0 ? 1 : 0;
        for (int turn = 0; turn < n_round; ++turn) {
            const int r = pf_kept < 0 ? (turn + pf_from) % n_round : turn == 0 ? pf_kept : turn - (turn <= pf_kept ? 1 : 0);
            if (r == pf_kept || (early && r == 0)) continue;
            if (round_row_[(size_t) r + 1] <= round_row_[(size_t) r]) continue;
            const int g0 = round_[(size_t) r], m = std::min(round_[(size_t) r + 1] - g0, 64);
            if (m > 0) prefetch_expert_pages(L, group_.data() + g0, m);
            break;
        }
    }

    const float limit = clamp_exp_[(size_t) il];
    const int gt = (int) L.gu_type, ut = (int) L.u_type, dt = (int) L.d_type;
    const bool guard = half_sum_guard_ && Mmq::half_sums(dt);   // the down rows keep their sums in halves
    const int64_t ff = n_ff_exp_, ff2 = 2 * ff;
    // swiglu's rows quantized for down as they are made, where down takes them as int8 (the same numbers, and
    // neither the floats between the two kernels nor a launch: a 2,048-token batch of LFM2.5 writes and reads 50 MB)
    const bool fused = !gelu_ && situ_beta_ <= 0 && !guard && Mmq::int8(dt, ff);
    const bool nvfp4_fuse_on = nvfp4_swiglu_fuse_enabled();
    const bool nvfp4_down = nvfp4_fuse_on && !guard && Mmq::nvfp4(dt, ff);
    // A mixed layer multiplies gate and up apart, n_ff rows each, up's into the second half of a row: its rows
    // quantized for up's type too, since quantize() writes them for the matrix type they meet.
    const int64_t gu_rows = L.mixed() ? ff : ff2;
    // Gate and up read each token's row once for every expert it chose: where the product can read rows by index,
    // the call's n rows are quantized once and each expert's rows read by token, where they were quantized once an
    // expert (rg rows), 8 times the work for Qwen3.6.
    const bool by_token = Mmq::reads_by_index(gt, n_embd_) && (!L.mixed() || Mmq::reads_by_index(ut, n_embd_));
    const int32_t* tok_of = by_token ? d_tok : nullptr;
    const int64_t q_rows = by_token ? n : rg;
    const auto up_mul = [&](const uint8_t* w, size_t stride, int m, const int32_t* bounds, int64_t most) {
        if (L.mixed())
            mmq_->mul(w + L.gu_bytes, ut, ff, n_embd_, stride, m, mqu_, bounds, iota_, q_rows, most, gu_ + ff, ff2, st_,
                      tok_of);
    };
    // expert_tiles_ / metal_mul_at_: the cached experts' slots as offsets from the lowest one (or absolute GPU
    // addresses across segmented Metal slabs), for a launch a class (Mmq::mul_at())
    const uint8_t* slot0 = nullptr;
#if defined(STRATA_GPU_METAL)
    const bool metal_slab_at = !metal_slabs_.empty();
    bool by_at = metal_mul_at_ && d_slot_at_ && h_slot_at_ && (metal_slab_at || (exp_ && exp_at_ > 0)) &&
                 n_cached > 0 && !L.mixed() && mm_rows_active(n_embd_) && mm_rows_active(ff);
#else
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_SYCL)
    const bool iq3s_tc_on = moe_iq3s_tc::enabled() && moe_iq3s_tc::device_supported();
    const bool iq3s_tc_gu_layer = iq3s_tc_on && !L.mixed() && L.u_bytes == L.gu_bytes && fused && by_token &&
                                  !es.gate && !es.up && !es.ids && rc > 0 && gt == 21 && ut == 21;
    const bool iq3s_tc_dn_layer = iq3s_tc_on && !L.mixed() && fused && rc > 0 && dt == 21;
    const bool iq3s_tc_layer = iq3s_tc_gu_layer || iq3s_tc_dn_layer;
    const bool kquant_tc_on = moe_kquant_tc::enabled() && moe_kquant_tc::device_supported();
    const bool kquant_tc_ext_on = kquant_tc_on && moe_kquant_tc::ext_enabled();
    const bool kquant_tc_gu_layer = kquant_tc_on && !L.mixed() && L.u_bytes == L.gu_bytes && gu2 == 2 * L.gu_bytes &&
                                    fused && by_token && Mmq::int8(gt, n_embd_) && !L.ungated && !L.sqrelu &&
                                    !es.gate && !es.up && !es.ids && rc > 0 &&
                                    ((gt == 12 && ut == 12) || (gt == 13 && ut == 13) ||
                                     (kquant_tc_ext_on && gt == 23 && ut == 23));
    const bool kquant_tc_dn_layer = kquant_tc_on && !L.mixed() && fused && n_cpu == 0 && prefill_pruned == 0 &&
                                    rg == rc && rc > 0 && !guard && !moe_sum_later(n) && fo_ != nullptr &&
                                    (dt == 13 || dt == 14 || (kquant_tc_ext_on && (dt == 12 || dt == 23)));
    const bool kquant_tc_layer = kquant_tc_gu_layer || kquant_tc_dn_layer;
    const bool iq2_tc_on = moe_iq2_tc::enabled() && moe_iq2_tc::device_supported();
    const bool iq2_tc_gu_layer = iq2_tc_on && !L.mixed() && L.u_bytes == L.gu_bytes && gu2 == 2 * L.gu_bytes &&
                                 fused && by_token && Mmq::int8(gt, n_embd_) && !L.ungated && !L.sqrelu &&
                                 !es.gate && !es.up && !es.ids && rc > 0 &&
                                 ((gt == 17 && ut == 17) || (gt == 22 && ut == 22) || (gt == 18 && ut == 18));
    const bool iq2_tc_dn_layer = iq2_tc_on && !L.mixed() && fused && n_cpu == 0 && prefill_pruned == 0 &&
                                 rg == rc && rc > 0 && !guard && !moe_sum_later(n) && fo_ != nullptr &&
                                 (dt == 17 || dt == 18 || dt == 22);
    const bool iq2_tc_layer = iq2_tc_gu_layer || iq2_tc_dn_layer;
    const bool q6k_q80_tc_on = moe_q6k_q80_tc::enabled() && moe_q6k_q80_tc::device_supported();
    const bool q80_tc_on = q6k_q80_tc_on && moe_q6k_q80_tc::device_supported_q8_0();
    const bool q6k_q80_tc_gu_layer = q6k_q80_tc_on && !L.mixed() && L.u_bytes == L.gu_bytes && gu2 == 2 * L.gu_bytes &&
                                     fused && by_token && Mmq::int8(gt, n_embd_) && !L.ungated && !L.sqrelu &&
                                     !es.gate && !es.up && !es.ids && rc > 0 &&
                                     ((gt == 14 && ut == 14) || (q80_tc_on && gt == 8 && ut == 8));
    const bool q6k_q80_tc_dn_layer = q80_tc_on && !L.mixed() && fused && n_cpu == 0 && prefill_pruned == 0 &&
                                     rg == rc && rc > 0 && !guard && !moe_sum_later(n) && fo_ != nullptr &&
                                     dt == 8;
    const bool q6k_q80_tc_layer = q6k_q80_tc_gu_layer || q6k_q80_tc_dn_layer;
#else
    constexpr bool iq3s_tc_gu_layer = false;
    constexpr bool iq3s_tc_dn_layer = false;
    constexpr bool iq3s_tc_layer = false;
    constexpr bool kquant_tc_gu_layer = false;
    constexpr bool kquant_tc_dn_layer = false;
    constexpr bool kquant_tc_layer = false;
    constexpr bool iq2_tc_gu_layer = false;
    constexpr bool iq2_tc_dn_layer = false;
    constexpr bool iq2_tc_layer = false;
    constexpr bool q6k_q80_tc_gu_layer = false;
    constexpr bool q6k_q80_tc_dn_layer = false;
    constexpr bool q6k_q80_tc_layer = false;
#endif
    const bool nv4_at = Mmq::nvfp4_fast();
    const auto takes_at = [&](int t, int64_t cols) { return Mmq::int8(t, cols) || (nv4_at && Mmq::nvfp4(t, cols)); };
    bool by_at = d_slot_at_ && (expert_tiles_ || iq3s_tc_layer || kquant_tc_layer || iq2_tc_layer || q6k_q80_tc_layer) &&
                 n_cached > 0 && !L.mixed() && takes_at(gt, n_embd_) && takes_at(dt, ff);
#endif
    if (by_at) {
#if defined(STRATA_GPU_METAL)
        const size_t need_bytes = std::max(L.slot_bytes, gu2 + L.d_bytes);
        if (metal_slab_at) {
            by_at = (need_bytes > 0) && (gu2 % 16 == 0);
            for (int g = 0; g < n_cached && by_at; ++g) {
                const uint8_t* p = L.slot[(size_t) group_[(size_t) g]];
                if (!p || ((uintptr_t) p % 16 != 0) || !metal_ptr_in_slabs(p, need_bytes)) {
                    by_at = false;
                    break;
                }
                h_slot_at_[g] = (int64_t) (uintptr_t) p;
                h_slot_at_[n_cached + g] = (int64_t) (uintptr_t) (p + gu2);
            }
            if (by_at) copy2(h_slot_at_, d_slot_at_, 4 * n_cached, nullptr, nullptr, 0, st_);
        } else
#endif
        {
#if defined(STRATA_GPU_METAL)
            const uintptr_t exp_lo = (uintptr_t) exp_;
#endif
            for (int g = 0; g < n_cached; ++g) {
                const uint8_t* p = L.slot[(size_t) group_[(size_t) g]];
#if defined(STRATA_GPU_METAL)
                const uintptr_t pa = (uintptr_t) p;
                if (!p || need_bytes == 0 || pa < exp_lo || (size_t) (pa - exp_lo) > exp_at_ ||
                    exp_at_ - (size_t) (pa - exp_lo) < need_bytes) {
                    by_at = false;
                    break;
                }
#endif
                if (!slot0 || (uintptr_t) p < (uintptr_t) slot0) slot0 = p;
            }
            by_at = by_at && slot0 != nullptr && ((uintptr_t) slot0 % 16 == 0) && (gu2 % 16 == 0);
            if (by_at) {
                const uintptr_t s0 = (uintptr_t) slot0;
                for (int g = 0; g < n_cached; ++g) {
                    const uint8_t* p = L.slot[(size_t) group_[(size_t) g]];
                    const uintptr_t pa = (uintptr_t) p;
                    if (!p || pa < s0) {
                        by_at = false;
                        break;
                    }
                    const uintptr_t delta = pa - s0;
                    if (delta > (uintptr_t) INT64_MAX) {
                        by_at = false;
                        break;
                    }
                    const int64_t off = (int64_t) delta;
                    h_slot_at_[g] = off;
                    by_at = by_at && (off >= 0) && (off % 16 == 0);
#if defined(STRATA_GPU_METAL)
                    by_at = by_at && ((size_t) (s0 - exp_lo) + (size_t) off + need_bytes <= exp_at_);
#endif
                }
            }
            // by a kernel that reads them from pinned memory, as the tables: a copy would wait behind the experts the
            // copy engine is taking to the card, and the cached experts' launches behind it
            if (by_at) copy2(h_slot_at_, d_slot_at_, 2 * n_cached, nullptr, nullptr, 0, st_);
        }
    }
#if defined(STRATA_POLY_HIP_F16_WMMA)
    bool f16_moe = by_at && d_f16_tiles_ && n_cpu == 0 && prefill_pruned == 0 && rg == rc && rc > 0 &&
                   !L.mixed() && !gelu_ && situ_beta_ <= 0 && !es.gate && !es.up && !es.ids &&
                   hip_f16_wmma_moe_pair_takes(gt, n_embd_) && hip_f16_wmma_moe_down_takes(dt, (int) ff) &&
                   (size_t) n * (size_t) n_embd_ * sizeof(uint16_t) <= Mmq::q8_bytes((int64_t) rr, n_embd_);
    int n_f16_tiles = 0;
    if (f16_moe) {
        for (int g = 0; g < n_cached; ++g) {
            const int cnt = bounds[g + 1] - bounds[g];
            for (int tb = 0; tb * 128 < cnt; ++tb) {
                if (n_f16_tiles < f16_tiles_cap_)
                    h_f16_tiles_[n_f16_tiles++] = (uint32_t) g | ((uint32_t) tb << 16);
                else
                    f16_moe = false;
            }
        }
        if (f16_moe && n_f16_tiles > 0) {
            copy2(h_f16_tiles_, d_f16_tiles_, n_f16_tiles, nullptr, nullptr, 0, st_);
        } else {
            f16_moe = false;
        }
    }
#endif
    // STRATA_SYCL_MOE_HALF=1: the down products' sums as halves into dx_ and moe_sum_half() over them (a change of bits,
    // half of dx_'s bytes written and read), where every row is the card's
#if defined(STRATA_GPU_SYCL)
    const bool dxh = !by_at && !L.mixed() && n_cpu == 0 && !guard && Mmq::half_fits(dt, n_embd_, ff);
#endif
    // the cached experts lie class after class in group_: a launch for each class with rows, over all of its experts
    const auto mul_at = [&](const uint8_t* w, int at_off, int g0, int t, int64_t w_rows, int64_t w_cols, int m,
                            const void* xq, const int32_t* ids, int64_t total, int most, float* dst, int64_t ld,
                            const int32_t* from) {
        mmq_->mul_at(w, d_slot_at_ + at_off, t, w_rows, w_cols, m, xq, d_bounds + g0, ids, total, most, dst, ld, st_, from, /*at_aligned16=*/true);
    };
    const auto each_class_at = [&](auto&& launch) {
        for (int g0 = 0; g0 < n_cached;) {
            const int c = tile_class(rows_of(g0));
            int g1 = g0, most = 0;
            for (; g1 < n_cached && tile_class(rows_of(g1)) == c; ++g1) most = std::max(most, rows_of(g1));
            launch(g0, g1 - g0, most);
            g0 = g1;
        }
    };
    const bool use_nvfp4_scatter = nvfp4_moe_rows_scatter_eligible(
        nvfp4_down_scatter_enabled(), by_at, guard, n_cpu, prefill_pruned, rg, rc, L.mixed(),
        moe_sum_later(n), Mmq::nvfp4(dt, ff), fo_ != nullptr);
    [[maybe_unused]] bool nvfp4_scatter_done = false;
    [[maybe_unused]] bool tc_scatter_done = false;
    int holds = -1;   // the round in the buffer when this call is done
    // The card's part.  With the CPU's beside it, the rows of its experts' places are left at nothing.
    const auto card = [&] {
        std::vector<char> ring_sent;
        const auto round_rows = [&](int r) { return round_row_[(size_t) r + 1] - round_row_[(size_t) r]; };
        if (ring && !metal_ring) {
            ring_sent.assign((size_t) n_round, 0);
            for (int c = 0; c < n_early && c < n_round; ++c) ring_sent[(size_t) c] = 1;
            for (int c = n_early; c < std::min(2, n_round); ++c)
                if (round_rows(c) > 0) {
                    ring_copy(L, group_.data() + round_[(size_t) c], round_[(size_t) c + 1] - round_[(size_t) c],
                              (ring_base + (unsigned) c) & 1u, n_cpu > 0);
                    ring_sent[(size_t) c] = 1;
                }
        }
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
        // When sme_active && rg > 0 or prefill_pruned > 0, moe_sum() multiplies w[i]==0.0f by dx_[i],
        // so zero dx_ to stay NaN-safe; when rg == 0, moe_sum() is skipped and dx_ is never read.
        if (n_cpu > 0 || (sme_active && rg > 0) || prefill_pruned > 0)
#else
        if (n_cpu > 0 || prefill_pruned > 0)
#endif
            ck(cudaMemsetAsync(dx_, 0, (size_t) rr * n_embd_ * sizeof(float), cs(st_)), "expert rows");
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        const bool mxfp8_cached =
            L.mxfp8_slots && n_cached > 0 && n_cached <= moe_mxfp8::kMaxExperts && !(situ_beta_ > 0) &&
            mxfp8_blk_off_ != nullptr && mxfp8_blobs_ != nullptr && h_mxfp8_blobs_ != nullptr;
        if (mxfp8_cached) {
            for (int g = 0; g < n_cached; ++g)
                h_mxfp8_blobs_[g] = (unsigned long long) (uintptr_t) L.slot[(size_t) group_[(size_t) g]];
            copy2(h_mxfp8_blobs_, mxfp8_blobs_, 2 * n_cached, nullptr, nullptr, 0, st_);
            moe_mxfp8::plan_blocks(d_bounds, n_cached, mxfp8_blk_off_, st_);
            moe_mxfp8::quantize_act_f32(xn_, n, n_embd_, n_embd_, mq_, st_);
            const int64_t blocks = moe_mxfp8::max_prefill_blocks(rc, n_cached);
            moe_mxfp8::PrefillArgs gu{};
            gu.blobs = mxfp8_blobs_;
            gu.w_off = 0;
            gu.w_rows = ff2;
            gu.w_cols = n_embd_;
            gu.n = n_cached;
            gu.act = mq_;
            gu.act_rows = n;
            gu.bounds = d_bounds;
            gu.blk_off = mxfp8_blk_off_;
            gu.blocks = blocks;
            gu.ids = d_tok;
            gu.dst = hx_;
            gu.ld_dst = ff;
            gu.swiglu = true;
            gu.gelu = gelu_;
            gu.clamp_limit = limit;
            moe_mxfp8::run_prefill(gu, st_);
            if (rc > 0) {
                moe_mxfp8::quantize_act_f32(hx_, rc, ff, ff, mq2_, st_);
                moe_mxfp8::PrefillArgs dn{};
                dn.blobs = mxfp8_blobs_;
                dn.w_off = 2 * L.mxfp8_gu_bytes;
                dn.w_rows = n_embd_;
                dn.w_cols = ff;
                dn.n = n_cached;
                dn.act = mq2_;
                dn.act_rows = rc;
                dn.bounds = d_bounds;
                dn.blk_off = mxfp8_blk_off_;
                dn.blocks = blocks;
                dn.dst_ids = d_place;
                dn.dst = dx_;
                dn.ld_dst = n_embd_;
                dn.swiglu = false;
                moe_mxfp8::run_prefill(dn, st_);
            }
            // If staged Q8_0 experts follow, quantize xn_ into mq_ for MMQ now.
            if (rg > rc) Mmq::quantize(xn_, tok_of ? nullptr : d_tok, mq_, gt, n_embd_, n_embd_, q_rows, st_);
        } else
#endif
        {
#if defined(STRATA_POLY_HIP_F16_WMMA)
        if (f16_moe) {
            const void* x_f16_src = mq_;
            int x_f16_stride = n_embd_;
            if (!recording_ && hip_xn_f16_rows_ == n && mqx_) {
                x_f16_src = mqx_;
                x_f16_stride = hip_xn_f16_stride_ > 0 ? hip_xn_f16_stride_ : n_embd_;
            } else {
                hip_f32_to_f16_rows(xn_, mq_, n, n_embd_, n_embd_, st_);
            }
            const float f16_clamp = (std::isfinite(limit) && limit > 0.0f) ? limit : 0.0f;
            if (hip_f16_wmma_moe_pair(gt, slot0, d_slot_at_, L.gu_bytes, (int) ff, n_embd_, x_f16_src,
                                      d_f16_tiles_, n_f16_tiles, d_bounds, d_tok, hx_, f16_clamp, st_,
                                      x_f16_stride) &&
                hip_f16_wmma_moe_down(dt, slot0, d_slot_at_, gu2, n_embd_, (int) ff, hx_,
                                      d_f16_tiles_, n_f16_tiles, d_bounds, d_place, dx_, true, st_)) {
                ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
                return;
            }
            f16_moe = false;
        }
        sh_guard.join();
#endif
        if (rg > 0) Mmq::quantize(xn_, tok_of ? nullptr : d_tok, mq_, gt, n_embd_, n_embd_, q_rows, st_);
        if (rg > 0 && L.mixed()) Mmq::quantize(xn_, tok_of ? nullptr : d_tok, mqu_, ut, n_embd_, n_embd_, q_rows, st_);

        // The cached experts whose slots lie one behind the other are the matrices of one launch, as the experts of
        // a staging round are; a launch for each class that has rows among them.  The cache is filled a layer's
        // experts side by side, so that is the whole layer until experts trade slots (follow()).  A launch for each
        // expert was a sixth of a long prompt's time in a model with 256 experts a layer.
        auto slot_of = [&](int j) { return L.slot[(size_t) chan_[(size_t) j]]; };
        runs_.clear();
        for (int j = 0; j < n_chan;) {
            int m = 1, most[kClasses] = {}, first_c[kClasses], last_c[kClasses];
            for (int c = 0; c < kClasses; ++c) { first_c[c] = j + n_chan; last_c[c] = -1; }
            while (j + m < n_chan && slot_of(j + m) == slot_of(j + m - 1) + L.slot_bytes) ++m;
            for (int i = j; i < j + m; ++i) {
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
                const int rows = gpu_count(chan_[(size_t) i]);
#else
                const int rows = count_[(size_t) chan_[(size_t) i]];
#endif
                if (rows > 0) {
                    const int c = tile_class(rows);
                    most[c] = std::max(most[c], rows);
                    first_c[c] = std::min(first_c[c], i);
                    last_c[c] = std::max(last_c[c], i);
                }
            }
            for (int c = 0; c < kClasses; ++c) {
                if (most[c] <= 0) continue;
#if defined(STRATA_GPU_METAL)
                if (opt_.metal_optimize) {
                    runs_.push_back({c, first_c[c], last_c[c] - first_c[c] + 1, most[c]});
                    continue;
                }
#endif
                runs_.push_back({c, j, m, most[c]});
            }
            j += m;
        }
        // SYCL: gate_up's products go through swiglu in its kernel, its halves into mq2_ as swiglu_clamp_i8_rows()
        // writes them (the same bits), where every row is the card's and there are no expert scales
#if defined(STRATA_GPU_SYCL)
        const bool swi = fused && !by_at && !L.mixed() && !tok_of && n_cpu == 0 && rc == rg && rc > 0 && !es.gate &&
                         !es.up && Mmq::swiglu_fits(gt, gu_rows, n_embd_);
#else
        constexpr bool swi = false;
#endif
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
        bool iq3s_tc_gu_done = false;
        bool iq3s_tc_dn_done = false;
        bool kquant_tc_dn_done = false;
        moe_iq3s_tc::Args iq3s_tc_args{};
        if (by_at && iq3s_tc_layer) {
            iq3s_tc_args.slot0 = slot0;
            iq3s_tc_args.slot_at = d_slot_at_;
            iq3s_tc_args.bounds = d_bounds;
            iq3s_tc_args.tok_ids = d_tok;
            iq3s_tc_args.place_ids = d_place;
            iq3s_tc_args.row_w = d_row_w;
            iq3s_tc_args.xq = mq_;
            iq3s_tc_args.hq = mq2_;
            iq3s_tc_args.out = dx_;
            iq3s_tc_args.scratch = gu_;
            iq3s_tc_args.scratch_bytes = gu_ ? (size_t) rr * (size_t) ff2 * sizeof(float) : 0;
            iq3s_tc_args.gu_bytes = L.gu_bytes;
            iq3s_tc_args.d_bytes = L.d_bytes;
            iq3s_tc_args.down_off = gu2;
            iq3s_tc_args.n_cached = n_cached;
            iq3s_tc_args.rc = rc;
            iq3s_tc_args.q_rows = q_rows;
            iq3s_tc_args.acc_rows = n;
            iq3s_tc_args.n_embd = n_embd_;
            iq3s_tc_args.n_ff = (int) ff;
            iq3s_tc_args.gu_type = gt;
            iq3s_tc_args.u_type = ut;
            iq3s_tc_args.d_type = dt;
            iq3s_tc_args.clamp_limit = limit;
            if (iq3s_tc_gu_layer) iq3s_tc_gu_done = moe_iq3s_tc::run_gu(iq3s_tc_args, st_, /*plan_groups=*/true);
        }
        bool kquant_tc_gu_done = false;
        moe_kquant_tc::Args kquant_tc_args{};
        if (by_at && kquant_tc_layer) {
            kquant_tc_args.slot0 = slot0;
            kquant_tc_args.slot_at = d_slot_at_;
            kquant_tc_args.bounds = d_bounds;
            kquant_tc_args.tok_ids = d_tok;
            kquant_tc_args.row_w = d_row_w;
            kquant_tc_args.xq = mq_;
            kquant_tc_args.hq = mq2_;
            kquant_tc_args.out = fo_;
            kquant_tc_args.scratch = gu_;
            kquant_tc_args.scratch_bytes = gu_ ? (size_t) rr * (size_t) ff2 * sizeof(float) : 0;
            kquant_tc_args.gu_bytes = L.gu_bytes;
            kquant_tc_args.d_bytes = L.d_bytes;
            kquant_tc_args.down_off = gu2;
            kquant_tc_args.n_cached = n_cached;
            kquant_tc_args.rc = rc;
            kquant_tc_args.q_rows = q_rows;
            kquant_tc_args.acc_rows = n;
            kquant_tc_args.n_embd = n_embd_;
            kquant_tc_args.n_ff = (int) ff;
            kquant_tc_args.gu_type = gt;
            kquant_tc_args.u_type = ut;
            kquant_tc_args.d_type = dt;
            kquant_tc_args.clamp_limit = limit;
            if (!iq3s_tc_gu_done && kquant_tc_gu_layer && gu_ != nullptr && mq_ != nullptr && mq2_ != nullptr &&
                kquant_tc_args.scratch_bytes >= moe_kquant_tc::required_scratch_bytes(n_cached, rc)) {
                kquant_tc_gu_done = moe_kquant_tc::run_gu(kquant_tc_args, st_, /*plan_groups=*/true);
            }
        }
        bool iq2_tc_gu_done = false;
        moe_iq2_tc::Args iq2_tc_args{};
        if (by_at && iq2_tc_layer) {
            iq2_tc_args.slot0 = slot0;
            iq2_tc_args.slot_at = d_slot_at_;
            iq2_tc_args.bounds = d_bounds;
            iq2_tc_args.tok_ids = d_tok;
            iq2_tc_args.row_w = d_row_w;
            iq2_tc_args.xq = mq_;
            iq2_tc_args.hq = mq2_;
            iq2_tc_args.out = fo_;
            iq2_tc_args.scratch = gu_;
            iq2_tc_args.scratch_bytes = gu_ ? (size_t) rr * (size_t) ff2 * sizeof(float) : 0;
            iq2_tc_args.gu_bytes = L.gu_bytes;
            iq2_tc_args.d_bytes = L.d_bytes;
            iq2_tc_args.down_off = gu2;
            iq2_tc_args.n_cached = n_cached;
            iq2_tc_args.rc = rc;
            iq2_tc_args.q_rows = q_rows;
            iq2_tc_args.acc_rows = n;
            iq2_tc_args.n_embd = n_embd_;
            iq2_tc_args.n_ff = (int) ff;
            iq2_tc_args.gu_type = gt;
            iq2_tc_args.u_type = ut;
            iq2_tc_args.d_type = dt;
            iq2_tc_args.clamp_limit = limit;
            if (!iq3s_tc_gu_done && !kquant_tc_gu_done && iq2_tc_gu_layer && gu_ != nullptr && mq_ != nullptr &&
                mq2_ != nullptr && iq2_tc_args.scratch_bytes >= moe_iq2_tc::required_scratch_bytes(n_cached, rc)) {
                iq2_tc_gu_done = moe_iq2_tc::run_gu(iq2_tc_args, st_, /*plan_groups=*/true);
            }
        }
        bool q6k_q80_tc_gu_done = false;
        moe_q6k_q80_tc::Args q6k_q80_tc_args{};
        if (by_at && q6k_q80_tc_layer) {
            q6k_q80_tc_args.slot0 = slot0;
            q6k_q80_tc_args.slot_at = d_slot_at_;
            q6k_q80_tc_args.bounds = d_bounds;
            q6k_q80_tc_args.tok_ids = d_tok;
            q6k_q80_tc_args.row_w = d_row_w;
            q6k_q80_tc_args.xq = mq_;
            q6k_q80_tc_args.hq = mq2_;
            q6k_q80_tc_args.out = fo_;
            q6k_q80_tc_args.scratch = gu_;
            q6k_q80_tc_args.scratch_bytes = gu_ ? (size_t) rr * (size_t) ff2 * sizeof(float) : 0;
            q6k_q80_tc_args.gu_bytes = L.gu_bytes;
            q6k_q80_tc_args.d_bytes = L.d_bytes;
            q6k_q80_tc_args.down_off = gu2;
            q6k_q80_tc_args.n_cached = n_cached;
            q6k_q80_tc_args.rc = rc;
            q6k_q80_tc_args.q_rows = q_rows;
            q6k_q80_tc_args.acc_rows = n;
            q6k_q80_tc_args.n_embd = n_embd_;
            q6k_q80_tc_args.n_ff = (int) ff;
            q6k_q80_tc_args.gu_type = gt;
            q6k_q80_tc_args.u_type = ut;
            q6k_q80_tc_args.d_type = dt;
            q6k_q80_tc_args.clamp_limit = limit;
            if (!iq3s_tc_gu_done && !kquant_tc_gu_done && !iq2_tc_gu_done && q6k_q80_tc_gu_layer && gu_ != nullptr &&
                mq_ != nullptr && mq2_ != nullptr &&
                q6k_q80_tc_args.scratch_bytes >= moe_q6k_q80_tc::required_scratch_bytes(n_cached, rc)) {
                q6k_q80_tc_gu_done = moe_q6k_q80_tc::run_gu(q6k_q80_tc_args, st_, /*plan_groups=*/true);
            }
        }
#else
        constexpr bool iq3s_tc_gu_done = false;
        constexpr bool iq3s_tc_dn_done = false;
        constexpr bool kquant_tc_dn_done = false;
        constexpr bool kquant_tc_gu_done = false;
        constexpr bool iq2_tc_gu_done = false;
        constexpr bool q6k_q80_tc_gu_done = false;
#endif
        if (by_at) {
            if (!iq3s_tc_gu_done && !kquant_tc_gu_done && !iq2_tc_gu_done && !q6k_q80_tc_gu_done) each_class_at([&](int g0, int m, int most) {
#if defined(STRATA_GPU_METAL)
                const uint8_t* w_gu_at = metal_slab_at ? nullptr : slot0;
#else
                const uint8_t* w_gu_at = slot0;
#endif
                mul_at(w_gu_at, g0, g0, gt, gu_rows, n_embd_, m, mq_, iota_, q_rows, most, gu_, ff2, tok_of);
            });
        } else {
            for (const Run& r : runs_) {
#if defined(STRATA_GPU_SYCL)
                if (swi) {
                    mmq_->mul_swiglu(slot_of(r.j), gt, gu_rows, n_embd_, L.slot_bytes, r.m, mq_,
                                     d_cb + (size_t) r.c * cb_row + r.j, iota_, q_rows, r.most, mq2_, rc, limit, st_);
                    continue;
                }
#endif
                mmq_->mul(slot_of(r.j), gt, gu_rows, n_embd_, L.slot_bytes, r.m, mq_, d_cb + (size_t) r.c * cb_row + r.j,
                          iota_, q_rows, r.most, gu_, ff2, st_, tok_of);
                up_mul(slot_of(r.j), L.slot_bytes, r.m, d_cb + (size_t) r.c * cb_row + r.j, r.most);
            }
        }
        if (!iq3s_tc_gu_done && !kquant_tc_gu_done && !iq2_tc_gu_done && !q6k_q80_tc_gu_done && rc > 0 && !swi) {
            if (fused) {
                swiglu_clamp_i8_rows(gu_, mq2_, n_ff_exp_, rc, limit, st_, &es);
            } else if (nvfp4_swiglu_fuse_eligible(nvfp4_fuse_on, nvfp4_down, n_ff_exp_, rc, gelu_, situ_beta_) &&
                       Mmq::swiglu_nvfp4(gu_, mq2_, dt, n_ff_exp_, rc, limit, 1.0f, 1.0f, es.ids, es.gate, es.up,
                                         st_)) {
                // Fused SwiGLU + clamp -> NVFP4-x2 activation quantization directly into mq2_ (skips hx_ round-trip).
            } else {
                bool act_half = false;
                if (!guard) {
                    if (situ_beta_ > 0) act_half = situ_half_rows(gu_, mq2_, n_ff_exp_, rc, situ_beta_, situ_lb_, st_, &es);
                    else if (gelu_) act_half = geglu_half_rows(gu_, mq2_, n_ff_exp_, rc, st_, &es);
                    else act_half = swiglu_clamp_half_rows(gu_, mq2_, n_ff_exp_, rc, limit, st_, &es);
                }
                if (!act_half) {
                    if (situ_beta_ > 0) situ_rows(gu_, hx_, n_ff_exp_, rc, situ_beta_, situ_lb_, st_, nullptr, &es);
                    else if (gelu_) geglu_rows(gu_, hx_, n_ff_exp_, rc, st_, &es);
                    else swiglu_clamp_rows(gu_, hx_, n_ff_exp_, rc, limit, st_, &es);
                    if (guard) guard_half_sums(hx_, ff, n_ff_exp_, rc, hf_, st_);
                    Mmq::quantize(hx_, nullptr, mq2_, dt, ff, ff, rc, st_);
                }
            }
        }
        if (by_at) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            if (iq3s_tc_dn_layer) {
                // Prefer direct fused weighted scatter into fo_ when resident with zero CPU rows/pruning;
                // otherwise reuse GroupDesc (or replan) into dx_ for moe_sum().
                if (!use_nvfp4_scatter && n_cpu == 0 && prefill_pruned == 0 && rg == rc && !guard &&
                    !moe_sum_later(n) && fo_ != nullptr && d_tok != nullptr && d_row_w != nullptr) {
                    iq3s_tc_args.out = fo_;
                    if (moe_iq3s_tc::dn_scatter_ok(iq3s_tc_args)) {
                        tc_scatter_done = moe_iq3s_tc::run_dn_scatter(iq3s_tc_args, st_, /*plan_groups=*/!iq3s_tc_gu_done);
                        iq3s_tc_dn_done = tc_scatter_done;
                    }
                }
                if (!iq3s_tc_dn_done) {
                    iq3s_tc_args.out = dx_;
                    iq3s_tc_dn_done = moe_iq3s_tc::run_dn(iq3s_tc_args, st_, /*plan_groups=*/!iq3s_tc_gu_done);
                }
            }
            if (!iq3s_tc_dn_done && !tc_scatter_done && !use_nvfp4_scatter && kquant_tc_dn_layer &&
                rc == rr && d_place != nullptr && dx_ != nullptr) {
                kquant_tc_args.place_ids = d_place;
                kquant_tc_args.out = dx_;
                kquant_tc_args.acc_rows = rc;
                if (moe_kquant_tc::dn_ok(kquant_tc_args)) {
                    const bool dn_plan_groups = !kquant_tc_gu_done || moe_kquant_tc::uses_128_tile(n_cached, rc);
                    kquant_tc_dn_done = moe_kquant_tc::run_dn(kquant_tc_args, st_, dn_plan_groups);
                }
            }
            if (!iq3s_tc_dn_done && !kquant_tc_dn_done && !tc_scatter_done && !use_nvfp4_scatter && iq2_tc_dn_layer &&
                d_tok != nullptr && d_row_w != nullptr && moe_iq2_tc::dn_scatter_ok(iq2_tc_args)) {
                const bool dn_plan_groups = !iq2_tc_gu_done || moe_iq2_tc::uses_128_tile(n_cached, rc);
                tc_scatter_done = moe_iq2_tc::run_dn_scatter(iq2_tc_args, st_, dn_plan_groups);
            }
            if (!iq3s_tc_dn_done && !kquant_tc_dn_done && !tc_scatter_done && !use_nvfp4_scatter &&
                q6k_q80_tc_dn_layer && d_tok != nullptr && d_row_w != nullptr &&
                moe_q6k_q80_tc::dn_scatter_ok(q6k_q80_tc_args)) {
                tc_scatter_done =
                    moe_q6k_q80_tc::run_dn_scatter(q6k_q80_tc_args, st_, /*plan_groups=*/!q6k_q80_tc_gu_done);
            }
#endif
            if (!iq3s_tc_dn_done && !kquant_tc_dn_done && !tc_scatter_done) {
                if (use_nvfp4_scatter) {
                    each_class_at([&](int g0, int m, int most) {
#if defined(STRATA_GPU_METAL)
                        const uint8_t* w_dn_at = metal_slab_at ? nullptr : (slot0 + gu2);
                        const int dn_at_off = metal_slab_at ? (n_cached + g0) : g0;
#else
                        const uint8_t* w_dn_at = slot0 + gu2;
                        const int dn_at_off = g0;
#endif
                        if (!mmq_->mul_at_scatter(w_dn_at, d_slot_at_ + dn_at_off, dt, n_embd_, ff, m, mq2_,
                                                  d_bounds + g0, d_tok, d_row_w, rc, most, fo_, n_embd_, st_, nullptr, /*at_aligned16=*/true))
                            throw std::logic_error(
                                "moe_rows: mul_at_scatter failed for eligible NVFP4 down projection");
                    });
                    nvfp4_scatter_done = true;
                } else {
                    each_class_at([&](int g0, int m, int most) {
#if defined(STRATA_GPU_METAL)
                        const uint8_t* w_dn_at = metal_slab_at ? nullptr : (slot0 + gu2);
                        const int dn_at_off = metal_slab_at ? (n_cached + g0) : g0;
#else
                        const uint8_t* w_dn_at = slot0 + gu2;
                        const int dn_at_off = g0;
#endif
                        mul_at(w_dn_at, dn_at_off, g0, dt, n_embd_, ff, m, mq2_, d_place, rc, most, dx_, n_embd_,
                               nullptr);
                    });
                }
            }
        } else {
            for (const Run& r : runs_) {
#if defined(STRATA_GPU_SYCL)
                if (dxh) {
                    mmq_->mul_half(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_,
                                   d_cb + (size_t) r.c * cb_row + r.j, d_place, rc, r.most, dx_, n_embd_, st_);
                    continue;
                }
#endif
                mmq_->mul(slot_of(r.j) + gu2, dt, n_embd_, ff, L.slot_bytes, r.m, mq2_,
                          d_cb + (size_t) r.c * cb_row + r.j, d_place, rc, r.most, dx_, n_embd_, st_);
            }
        }
        if (guard && rc > 0) scale_rows(dx_, n_embd_, n_embd_, rc, d_place, hf_, false, st_);
        }

#if defined(STRATA_GPU_METAL)
        if (metal_ring) {
            holds = -1;
            struct RingStep {
                int r;
                unsigned slot;
                bool needs_stage;
            };
            int hit_round[2] = {-1, -1};
            std::vector<int> round_slot((size_t) n_round, -1);
            for (int s = 0; s < 2; ++s) {
                if (mstage_half_[s].il != il) continue;
                for (int r = 0; r < n_round; ++r) {
                    if (round_slot[(size_t) r] >= 0) continue;
                    const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
                    if (mstage_half_[s].matches(il, group_.data() + g0, m)) {
                        hit_round[s] = r;
                        round_slot[(size_t) r] = s;
                        break;
                    }
                }
            }
            std::vector<RingStep> order;
            order.reserve((size_t) n_round);
            // 1. Schedule resident / already-in-flight rounds first (smaller row count first frees its half
            //    earlier so the longer resident round overlaps async staging of the next cold round).
            int res_slots[2], n_res = 0;
            for (int s = 0; s < 2; ++s) {
                if (hit_round[s] >= 0 && round_rows(hit_round[s]) > 0) res_slots[n_res++] = s;
            }
            if (n_res == 2 && round_rows(hit_round[res_slots[1]]) < round_rows(hit_round[res_slots[0]])) {
                std::swap(res_slots[0], res_slots[1]);
            }
            for (int i = 0; i < n_res; ++i) {
                const int s = res_slots[i];
                order.push_back({hit_round[s], (unsigned) s, false});
            }
            // 2. Schedule remaining non-resident rounds with rows > 0, alternating halves.
            unsigned next_slot = (n_res == 2) ? (unsigned) res_slots[0]
                                 : (n_res == 1) ? (unsigned) (1 - res_slots[0])
                                                : 0u;
            for (int r = 0; r < n_round; ++r) {
                if (round_slot[(size_t) r] >= 0 || round_rows(r) <= 0) continue;
                order.push_back({r, next_slot, true});
                next_slot ^= 1u;
            }
            // 3. Kick off the first non-resident round for each half that has no prior resident round blocking it,
            //    and submit cached-expert GPU compute immediately so background staging overlaps GPU execution.
            bool launched_any = false;
            for (unsigned s = 0; s < 2; ++s) {
                for (const RingStep& st : order) {
                    if (st.slot != s) continue;
                    if (st.needs_stage) {
                        const int g0 = round_[(size_t) st.r], m = round_[(size_t) st.r + 1] - g0;
                        if (!launched_any) {
                            ck(gpu::metal::submit(cs(st_)), "expert staging");
                            launched_any = true;
                        }
                        metal_stage_launch(L, il, group_.data() + g0, m, s);
                    }
                    break;
                }
            }
            if (!launched_any && !order.empty() && rc > 0) {
                ck(gpu::metal::submit(cs(st_)), "expert staging");
            }
            // 4. Execute each round in order; right after encoding & submitting round `idx` on `slot`, launch
            //    async staging for the next round targeting `slot` (waiting on ev_slot_free_[slot]).
            bool next_layer_launched = false;
            for (size_t idx = 0; idx < order.size(); ++idx) {
                const int r = order[idx].r;
                const unsigned slot = order[idx].slot;
                const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
                const size_t down_at = pad((size_t) m * step);
                const int r0 = round_row_[(size_t) r], rows = round_row_[(size_t) r + 1] - r0;
                const uint8_t* const sb = stage_ + (size_t) slot * ring_stride_;
                metal_stage_wait(slot);
                int most = 0;
                for (int g = g0; g < g0 + m; ++g) most = std::max(most, rows_of(g));
                const auto each_class = [&](auto&& launch) {
                    if (n_tile == 1) return launch(0, most);
                    for (int k = 0; k < n_tile; ++k) {
                        int top = 0;
                        for (int g = g0; g < g0 + m; ++g)
                            if (tile_of(rows_of(g)) == k) top = std::max(top, rows_of(g));
                        if (top > 0) launch(k, top);
                    }
                };
                each_class([&](int k, int top) {
                    const int32_t* b =
                        n_tile == 1 ? d_bounds + g0 : d_tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                    mmq_->mul(sb, gt, gu_rows, n_embd_, step, m, mq_, b, iota_, q_rows, top, gu_, ff2, st_, tok_of);
                    up_mul(sb, step, m, b, top);
                });
                ExpertScales er = es;
                if (er.ids) er.ids += r0;
                if (fused) {
                    swiglu_clamp_i8_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, limit, st_, &er);
                } else {
                    bool act_half = false;
                    if (!guard) {
                        if (situ_beta_ > 0)
                            act_half = situ_half_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, situ_beta_,
                                                      situ_lb_, st_, &er);
                        else if (gelu_)
                            act_half = geglu_half_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, st_, &er);
                        else
                            act_half = swiglu_clamp_half_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, limit,
                                                              st_, &er);
                    }
                    if (!act_half) {
                        if (situ_beta_ > 0)
                            situ_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, situ_beta_,
                                      situ_lb_, st_, nullptr, &er);
                        else if (gelu_)
                            geglu_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, st_, &er);
                        else
                            swiglu_clamp_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, limit,
                                              st_, &er);
                        if (guard) guard_half_sums(hx_ + (size_t) r0 * ff, ff, n_ff_exp_, rows, hf_ + r0, st_);
                        Mmq::quantize(hx_ + (size_t) r0 * ff, nullptr, mq2_, dt, ff, ff, rows, st_);
                    }
                }
                each_class([&](int k, int top) {
                    const int32_t* b = (n_tile == 1 ? d_rel + (g0 - n_cached + r)
                                                    : d_tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r));
                    mmq_->mul(sb + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_,
                              n_embd_, st_);
                });
                if (guard) scale_rows(dx_, n_embd_, n_embd_, rows, d_place + r0, hf_ + r0, false, st_);
                ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[slot], cs(st_)), "expert staging");
                mstage_ev_recorded_[slot] = true;
                ck(gpu::metal::submit(cs(st_)), "expert staging");
                bool slot_reused = false;
                for (size_t nxt = idx + 1; nxt < order.size(); ++nxt) {
                    if (order[nxt].slot == slot) {
                        const int nr = order[nxt].r;
                        const int ng0 = round_[(size_t) nr], nm = round_[(size_t) nr + 1] - ng0;
                        metal_stage_launch(L, il, group_.data() + ng0, nm, slot);
                        slot_reused = true;
                        break;
                    }
                }
#if defined(STRATA_HAS_METAL_SME)
                const bool skip_cross_layer = sme_active;
#else
                const bool skip_cross_layer = false;
#endif
                if (!slot_reused && idx + 1 < order.size() && !next_layer_launched && read_next_moe_il_ >= 0 &&
                    !skip_cross_layer && ahead) {
                    Layer& Lnext = layers_[(size_t) read_next_moe_il_];
                    plan_ahead(Lnext, read_next_moe_il_);
                    int ring_n_next = 0;
                    if (ring_plan_for(Lnext, &ring_n_next)) {
                        const int m0 = std::min(ring_n_next, (int) Lnext.ahead.size());
                        if (m0 > 0 && !mstage_half_[slot].matches(read_next_moe_il_, Lnext.ahead.data(), m0)) {
                            metal_stage_launch(Lnext, read_next_moe_il_, Lnext.ahead.data(), m0, slot);
                        }
                        next_layer_launched = true;
                    }
                }
            }
            // 5. Cross-layer pre-staging on the last pack of layer `il`: overlap next MoE layer's Round 0 into the
            //    inactive half `1 - order.back().slot` while GPU finishes this layer's final round + next layer head.
#if defined(STRATA_HAS_METAL_SME)
            const bool skip_cross_layer = sme_active;
#else
            const bool skip_cross_layer = false;
#endif
            if (!next_layer_launched && read_next_moe_il_ >= 0 && !skip_cross_layer && !order.empty() && ahead) {
                const unsigned other = order.back().slot ^ 1u;
                Layer& Lnext = layers_[(size_t) read_next_moe_il_];
                plan_ahead(Lnext, read_next_moe_il_);
                int ring_n_next = 0;
                if (ring_plan_for(Lnext, &ring_n_next)) {
                    const int m0 = std::min(ring_n_next, (int) Lnext.ahead.size());
                    if (m0 > 0 && !mstage_half_[other].matches(read_next_moe_il_, Lnext.ahead.data(), m0)) {
                        metal_stage_launch(Lnext, read_next_moe_il_, Lnext.ahead.data(), m0, other);
                    }
                }
            }
            ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
            return;
        }
#endif

        // The round the buffer holds goes first and is not copied.  If it holds none of this call's, the experts
        // that go ahead are copied last, so the next call finds them.  The order does not change a round's launches.
        int kept = -1;
        for (int r = 0; r < n_round && mine && kept < 0; ++r) {
            const auto first = group_.begin() + round_[(size_t) r], last = group_.begin() + round_[(size_t) r + 1];
            if ((size_t) (last - first) == staged_.size() && std::equal(first, last, staged_.begin())) kept = r;
        }
        const int from = mine && kept < 0 ? 1 : 0;
        holds = ring ? -1 : early ? 0 : kept;
        // The ring: the rounds whose copy is enqueued.  Those of the first two rounds that were not copied before the
        // routing went at the top of card() so up_ overlaps with the cached experts' launches on st_, and each round's
        // multiplications are followed by the copy of the round two on, into the half it has just left.
        // STRATA_POLY_STAGE_NEXT: the last call of this layer in a read goes on into the next MoE layer's rounds, the
        // ones copied ahead of its routing (plan_ahead() does not depend on it): round k of that layer is "round
        // n_round + k" of this one, copied into the half this call's round n_round + k - 2 leaves, or at once where
        // that half is free already.  The bus then copies the next layer's experts while this one multiplies and
        // the next one's attention runs, where it waited for the host to reach the next layer.  Only where every
        // round of both layers is one copied ahead, so no later round of either takes a half the other holds.
        Layer* LN = nullptr;
        int nx_il = -1, nx_n = 0, nx_rounds = 0;
        if (ring && !metal_ring && opt_.stage_next && ring_next_read_ && ring_next_il_ < 0 && n_early == n_round && n_round <= 2) {
            int j = il + 1;
            while (j < hi_ && !layers_[(size_t) j].moe) ++j;
            if (j < hi_) {
                Layer& LJ = layers_[(size_t) j];
                plan_ahead(LJ, j);
                int outside = 0;
                for (int e = 0; e < n_expert_; ++e) outside += LJ.slot[(size_t) e] ? 0 : 1;
                const int nj = (int) LJ.ahead.size(), rj = (nj + ring_n - 1) / ring_n;
                // a round of the next layer into a half this layer's later calls read only after the last of them
                const bool safe = ring_last_call_ || (n_round == 1 && rj == 1);
                if (nj > 0 && nj == outside && rj <= 2 && safe) {
                    LN = &LJ;
                    nx_il = j;
                    nx_n = nj;
                    nx_rounds = rj;
                }
            }
        }
        const auto next_copy = [&](int k) {   // the next layer's round k
            const int a = k * ring_n;
            ring_copy(*LN, LN->ahead.data() + a, std::min(ring_n, nx_n - a),
                      (ring_base + (unsigned) (n_round + k)) & 1u, n_cpu > 0);
        };
        const auto ring_after = [&](int r) {
            if (round_rows(r) > 0)
                ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[(ring_base + (unsigned) r) & 1u], cs(st_)), "expert staging");
            const int nx = r + 2;
            if (nx < n_round && round_rows(nx) > 0 && !ring_sent[(size_t) nx]) {
                ring_copy(L, group_.data() + round_[(size_t) nx], round_[(size_t) nx + 1] - round_[(size_t) nx],
                          (ring_base + (unsigned) nx) & 1u, n_cpu > 0);
                ring_sent[(size_t) nx] = 1;
            }
            if (LN && nx >= n_round && nx - n_round < nx_rounds) next_copy(nx - n_round);
        };
        if (LN)   // the next layer's rounds whose half no round of this call takes
            for (int k = 0; k < nx_rounds && n_round + k - 2 < 0; ++k) next_copy(k);
        for (int turn = 0; turn < n_round; ++turn) {
            const int r = kept < 0 ? (turn + from) % n_round : turn == 0 ? kept : turn - (turn <= kept ? 1 : 0);
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            const size_t down_at = pad((size_t) m * step);
            const int r0 = round_row_[(size_t) r], rows = round_row_[(size_t) r + 1] - r0;
            const unsigned slot = (ring_base + (unsigned) r) & 1u;
            const uint8_t* const sb = stage_ + (ring ? (size_t) slot * ring_stride_ : 0);   // this round's staged experts
#if defined(STRATA_GPU_METAL)
            if (metal_ring) {
                if (rows == 0) continue;
                if (!ring_sent[(size_t) r]) {
                    // Flush any prior uncommitted GPU work (e.g. cached experts) so GPU executes while CPU fills this half.
                    ck(gpu::metal::submit(cs(st_)), "expert staging");
                    ring_copy(L, group_.data() + g0, m, slot, n_cpu > 0);
                    ring_sent[(size_t) r] = 1;
                }
            } else
#endif
            if (ring) {
                if (rows > 0) ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_slot_ready_[slot], 0), "expert staging");
            } else if (r == kept) {
                // the buffer has it
            } else if (r == 0 && early) {
                ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_ahead_, 0), "expert staging");
            } else if (rows > 0) {
                stage(L, group_.data() + g0, m, st_, n_cpu > 0);
                holds = r;
            }
            if (rows == 0) {   // nothing routed to the experts that go ahead
                if (ring) ring_after(r);
                continue;
            }
            int most = 0;
            for (int g = g0; g < g0 + m; ++g) most = std::max(most, rows_of(g));
            // with size classes, a launch for each class that has rows in the round, as wide a tile as its experts need
            const auto each_class = [&](auto&& launch) {
                if (n_tile == 1) return launch(0, most);
                for (int k = 0; k < n_tile; ++k) {
                    int top = 0;
                    for (int g = g0; g < g0 + m; ++g)
                        if (tile_of(rows_of(g)) == k) top = std::max(top, rows_of(g));
                    if (top > 0) launch(k, top);
                }
            };
            each_class([&](int k, int top) {
                const int32_t* b = n_tile == 1 ? d_bounds + g0 : d_tb + (size_t) k * tile_row + (size_t) (g0 - n_cached + r);
                mmq_->mul(sb, gt, gu_rows, n_embd_, step, m, mq_, b, iota_, q_rows, top, gu_, ff2, st_, tok_of);
                up_mul(sb, step, m, b, top);
            });
            ExpertScales er = es;
            if (er.ids) er.ids += r0;
            if (fused) {
                swiglu_clamp_i8_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, limit, st_, &er);
            } else if (nvfp4_swiglu_fuse_eligible(nvfp4_fuse_on, nvfp4_down, n_ff_exp_, rows, gelu_, situ_beta_) &&
                       Mmq::swiglu_nvfp4(gu_ + (size_t) r0 * ff2, mq2_, dt, n_ff_exp_, rows, limit, 1.0f, 1.0f,
                                         er.ids, er.gate, er.up, st_)) {
                // Fused SwiGLU + clamp -> NVFP4-x2 activation quantization directly into mq2_ (skips hx_ round-trip).
            } else {
                bool act_half = false;
                if (!guard) {
                    if (situ_beta_ > 0)
                        act_half = situ_half_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, situ_beta_, situ_lb_, st_, &er);
                    else if (gelu_)
                        act_half = geglu_half_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, st_, &er);
                    else
                        act_half = swiglu_clamp_half_rows(gu_ + (size_t) r0 * ff2, mq2_, n_ff_exp_, rows, limit, st_, &er);
                }
                if (!act_half) {
                    if (situ_beta_ > 0)
                        situ_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, situ_beta_, situ_lb_, st_, nullptr,
                                  &er);
                    else if (gelu_) geglu_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, st_, &er);
                    else swiglu_clamp_rows(gu_ + (size_t) r0 * ff2, hx_ + (size_t) r0 * ff, n_ff_exp_, rows, limit, st_, &er);
                    if (guard) guard_half_sums(hx_ + (size_t) r0 * ff, ff, n_ff_exp_, rows, hf_ + r0, st_);
                    Mmq::quantize(hx_ + (size_t) r0 * ff, nullptr, mq2_, dt, ff, ff, rows, st_);
                }
            }
            each_class([&](int k, int top) {
                const int32_t* b = (n_tile == 1 ? d_rel + (g0 - n_cached + r)
                                                : d_tb + (size_t) (n_tile + k) * tile_row + (size_t) (g0 - n_cached + r));
#if defined(STRATA_GPU_SYCL)
                if (dxh) {
                    mmq_->mul_half(sb + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_,
                                   n_embd_, st_);
                    return;
                }
#endif
                mmq_->mul(sb + down_at, dt, n_embd_, ff, L.d_bytes, m, mq2_, b, d_place + r0, rows, top, dx_, n_embd_,
                          st_);
            });
            if (guard) scale_rows(dx_, n_embd_, n_embd_, rows, d_place + r0, hf_ + r0, false, st_);
#if defined(STRATA_GPU_METAL)
            if (metal_ring) {
                ck(gpu::metal::submit(cs(st_)), "expert staging");
                ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[slot], cs(st_)), "expert staging");
            } else
#endif
            if (ring) ring_after(r);
        }
        if (LN) {   // the next layer's call finds its rounds in the halves (moe_rows(): ring_next_mine)
            ring_next_il_ = nx_il;
            ring_next_ahead_.assign(LN->ahead.begin(), LN->ahead.end());
            ring_next_base_ = ring_base + (unsigned) n_round;
            ring_next_rounds_ = nx_rounds;
        }
        if (ring) {   // whatever the call copied is in before anything else reads or writes the buffer
            const bool all_ahead = n_ahead > 0 && n_round == n_early;
            // (with the next layer's rounds on their way into a half of this one's, the halves are not this layer's)
            if (all_ahead && (ring_next_il_ < 0 || n_round + ring_next_rounds_ <= 2)) {
                ring_il_ = il;
                ring_ahead_.assign(L.ahead.begin(), L.ahead.begin() + n_ahead);
                ring_held_base_ = ring_base;
            } else if (n_round > 0 || n_ahead > 0) {
                ring_il_ = -1;
            }
            ring_seq_ = ring_base + (unsigned) n_round;
            if (!metal_ring && (n_round > 0 || ring_have || LN)) {
                for (int h = 0; h < 2; ++h) {   // (not the next layer's halves: its call waits for them, STRATA_POLY_STAGE_NEXT)
                    bool next = false;
                    for (int k = 0; k < (ring_next_il_ >= 0 ? ring_next_rounds_ : 0); ++k)
                        next = next || (unsigned) h == ((ring_next_base_ + (unsigned) k) & 1u);
                    if (!next) ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_slot_ready_[h], 0), "expert staging");
                }
            }
        }
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
        if (!ring && (opt_.stage_ring || metal_stage_ring_) && ev_slot_free_[0] && ev_slot_free_[1]) {
            ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[0], cs(st_)), "expert staging");
            ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[1], cs(st_)), "expert staging");
        }
    };
#if defined(STRATA_GPU_METAL) && defined(STRATA_HAS_METAL_SME)
    if (sme_active) {
        card();
        if (rg > 0) moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
        // Commit GPU MoE command buffer immediately without blocking CPU so Apple Silicon GPU runs GPU experts
        // concurrently with CPU SME2.
        ck(gpu::metal::submit(cs(st_)), "sme gpu submit");

        if (!h_cpu_) h_cpu_ = (float*) hmalloc((size_t) rows_ * (size_t) n_embd_ * sizeof(float), "pinned memory");
        float* h_cpu_host = static_cast<float*>(gpu::host_view(h_cpu_));
        if (!h_cpu_host) h_cpu_host = h_cpu_;
        std::memset(h_cpu_host, 0, (size_t) n * (size_t) n_embd_ * sizeof(float));
        if (!sme_runner_) sme_runner_ = std::make_unique<SmePrefillRunner>();
        const Clock::time_point sme_t0 = Clock::now();
        const size_t expert_buf_need = L.gu2() + L.d_bytes;
        const bool any_streamed = std::any_of(sme_jobs_.begin(), sme_jobs_.end(),
                                              [](const SmeExpertJob& j) { return j.w_gate == nullptr; });
        if (!any_streamed) {
            sme_runner_->run_experts(sme_jobs_.data(), (int) sme_jobs_.size(), sme_xn_host, n, n_embd_, n_ff_exp_,
                                     limit, gelu_, situ_beta_, situ_lb_, h_cpu_host, sme_env.fp32);
        } else {
            for (SmeExpertJob& job : sme_jobs_) {
                if (!job.w_gate) {
                    if (sme_expert_buf_.size() < expert_buf_need) sme_expert_buf_.resize(expert_buf_need);
                    const size_t ue = (size_t) job.expert_id;
                    const bool use_uncached = stage_expert_uncached(il, ue);
                    uint8_t* const buf = sme_expert_buf_.data();
                    bool touched_mmap = false;
                    const auto load_mat = [&](uint8_t* dst, const uint8_t* src, size_t bytes) {
                        if (!read_file(dst, src, bytes, /*copy=*/false, /*uncached=*/use_uncached)) {
                            std::memcpy(dst, src, bytes);
                            touched_mmap = true;
                        }
                    };
                    load_mat(buf, L.exp_gate + ue * L.gu_stride, L.gu_bytes);
                    load_mat(buf + L.gu_bytes, L.exp_up + ue * L.u_stride, L.u_bytes);
                    load_mat(buf + L.gu2(), L.exp_down + ue * L.d_bytes, L.d_bytes);
                    if (touched_mmap) clear_host_dropped(il, ue);
                    job.w_gate = buf;
                    job.w_up = buf + L.gu_bytes;
                    job.w_down = buf + L.gu2();
                }
                sme_runner_->run_experts(&job, 1, sme_xn_host, n, n_embd_, n_ff_exp_,
                                         limit, gelu_, situ_beta_, situ_lb_, h_cpu_host, sme_env.fp32);
            }
        }
        stats_.cpu_ms += ms_since(sme_t0);
        stats_.gpu_experts += rg;
        stats_.cpu_experts += sme_cpu_rows;

        std::atomic_thread_fence(std::memory_order_release);
        moe_add(n);
        if (ahead && holds >= 0) {
            staged_.assign(group_.begin() + round_[(size_t) holds], group_.begin() + round_[(size_t) holds + 1]);
            staged_il_ = il;
        }
        return;
    }
#endif
    if (n_cpu == 0) {
        card();
    } else {   // the card's part on a thread of its own, and the CPU's on the workers
#if defined(STRATA_GPU_METAL)
        if (!stagers_) stagers_ = std::make_unique<Workers>(metal_stagers_);
#else
        if (!stagers_) stagers_ = std::make_unique<Workers>(4);   // one thread copied slower than the bus
#endif
        Clock::time_point done;
        Behind behind;
        const Clock::time_point start = Clock::now();
        behind.go([&] {
            cudaSetDevice(device_);   // a thread starts on card 0
            card();
            sync_st("expert staging");
            done = Clock::now();
        });
        cpu_experts(*workers_, host_.data(), (int) host_.size(), n, gt, ut, dt, n_embd_, n_ff_exp_, h_x_, limit, gelu_,
                    h_cpu_, nullptr, nullptr, nullptr, situ_beta_, situ_lb_);
        const double cpu = ms_since(start);
        behind.wait();
        const double gpu = std::chrono::duration<double, std::milli>(done - start).count();
        stats_.cpu_ms += cpu;
        stats_.cpu_experts += (int64_t) host_.size();
        // the share that would have had both done at once, if each one's time grows with its share
        if (opt_.cpu_share < 0 && n_cpu < n_spare && !freeze_experts_ && !stable_decision_read) {
            const double s = (double) n_cpu / n_spare, c = cpu / s, g = gpu / (1 - s);
            share_[size] = std::clamp(0.5 * share_[size] + 0.5 * g / (c + g), 0.05, 0.95);
        }
    }
#if defined(STRATA_GPU_SYCL)
    if (dxh) moe_sum_half(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
    else moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
#elif defined(STRATA_POLY_HIP_F16_WMMA)
    sh_guard.join();
    const uint16_t* sh_npu_tiled = nullptr;
#if defined(__linux__)
    if (sh_launched_npu) {
        sh_npu_tiled = sh_npu_eng->wait_shexp();
        if (!sh_npu_tiled) {
            // Unlikely NPU runtime failure: compute shared expert on GPU as fallback.
            moe_shared(L, il, n);
        }
    }
#endif
    if (f16_moe && n_cpu == 0 && prefill_pruned == 0 &&
        q4_hip_try_defer_moe_f16(this, n, d_w, sh_npu_tiled)) {
        // MoE FP16 combine + shared-expert sigmoid gate deferred into Qwen4::layer_tail / next layer's hc_attn.
    } else if (f16_moe) {
#if defined(__linux__)
        if (sh_npu_tiled != nullptr) {
            hip_npu_unpack_c_bf16_to_f32(sh_npu_tiled, fo_, n, n_embd_, n_embd_, 0, st_);
        }
#endif
        const float* fused_sg = q4_hip_take_deferred_sh_gate(this, n);
        if (!fused_sg) fused_sg = defer_sh_gate;
        hip_moe_sum_f16(dx_, d_w, fo_, n_embd_, n_used_, n, st_, fused_sg);
    } else {
#if defined(__linux__)
        if (sh_npu_tiled != nullptr) {
            hip_npu_unpack_c_bf16_to_f32(sh_npu_tiled, fo_, n, n_embd_, n_embd_, 0, st_);
        }
#endif
        const float* pending_sg = q4_hip_take_deferred_sh_gate(this, n);
        if (!pending_sg) pending_sg = defer_sh_gate;
        if (pending_sg) mul_sigmoid(fo_, pending_sg, n_embd_, n, 1, true, st_);
        moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
    }
#else
    if (!nvfp4_scatter_done && !tc_scatter_done) moe_sum(dx_, d_w, fo_, n_embd_, n_used_, n, st_);
#endif
    if (n_cpu > 0) moe_add(n);
    if (ahead && holds >= 0) {
        staged_.assign(group_.begin() + round_[(size_t) holds], group_.begin() + round_[(size_t) holds + 1]);
        staged_il_ = il;
    }
    if (next_j >= 0 && ring_last_call_) next_copy(il, next_j);
}

#if defined(STRATA_GPU_METAL)
size_t Engine::agg_buffers_bytes() const noexcept {
    if (agg_rows_ <= 0 && agg_tab_bytes_ == 0 && agg_cpu_rows_ <= 0 && agg_work_bytes_ == 0) return 0;
    size_t total = 0;
    if (agg_h_xq_) total += (size_t) agg_rows_ * (size_t) n_embd_ * 2;
    if (agg_fo_) total += (size_t) agg_rows_ * (size_t) n_embd_ * sizeof(float);
    if (agg_tail_) total += (size_t) agg_rows_ * (size_t) agg_tail_floats_ * sizeof(float);
    if (agg_h_rl_) total += (size_t) agg_rows_ * (size_t) n_expert_ * sizeof(float);
    if (agg_h_tab_) total += agg_tab_bytes_;
    if (agg_h_cpu_) total += (size_t) agg_cpu_rows_ * (size_t) n_embd_ * sizeof(float);
    if (agg_work_) total += agg_work_bytes_;
    return total;
}

void Engine::free_agg_work() noexcept {
    if (agg_work_) {
        const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), agg_work_);
        if (it != dev_allocs_.end()) dev_allocs_.erase(it);
        untrack_dev_alloc(agg_work_);
        (void) cudaFree(agg_work_);
    }
    agg_work_ = nullptr;
    agg_work_bytes_ = 0;
    agg_rr_cap_ = 0;
    agg_work_tried_ = false;
    agg_gu_ = nullptr;
    agg_hx_ = nullptr;
    agg_dx_ = nullptr;
    agg_mq_ = nullptr;
    agg_mq2_ = nullptr;
    agg_iota_ = nullptr;
}

void Engine::free_agg_buffers() noexcept {
    const auto free_dev = [&](void* p) {
        if (!p) return;
        const auto it = std::find(dev_allocs_.begin(), dev_allocs_.end(), p);
        if (it != dev_allocs_.end()) dev_allocs_.erase(it);
        untrack_dev_alloc(p);
        (void) cudaFree(p);
    };
    const auto free_host = [&](void* p) {
        if (!p) return;
        const auto it = std::find(host_allocs_.begin(), host_allocs_.end(), p);
        if (it != host_allocs_.end()) host_allocs_.erase(it);
        (void) cudaFreeHost(p);
    };
    free_agg_work();
    free_host(agg_h_xq_);
    free_dev(agg_fo_);
    free_dev(agg_tail_);
    free_host(agg_h_rl_);
    free_host(agg_h_tab_);
    free_host(agg_h_cpu_);
    agg_h_xq_ = nullptr;
    agg_d_xq_ = nullptr;
    agg_fo_ = nullptr;
    agg_tail_ = nullptr;
    agg_h_rl_ = nullptr;
    agg_d_rl_ = nullptr;
    agg_h_tab_ = nullptr;
    agg_d_tab_ = nullptr;
    agg_h_cpu_ = nullptr;
    agg_d_cpu_ = nullptr;
    agg_rows_ = 0;
    agg_tab_bytes_ = 0;
    agg_tail_floats_ = 0;
    agg_cpu_rows_ = 0;
}

void Engine::ensure_agg_buffers(int win_rows, int tail_floats) {
    metal_prompt_active_ = true;
    const int want_rows = std::min(agg_max_window(), std::max(1024, ((win_rows + 1023) / 1024) * 1024));
    const int base_rr_cap = std::max(1, rows_ * std::max(1, n_used_));
    const size_t rr_cap = (size_t) base_rr_cap;
    const size_t rr_all = (size_t) want_rows * (size_t) std::max(1, n_used_);
    const size_t max_sb = std::max<size_t>(1, 2 * ((rr_all + rr_cap - 1) / rr_cap) + (size_t) n_expert_ + 16);
    const size_t want_tab_bytes =
        rr_all * 5 * sizeof(int32_t) +
        (rr_all + max_sb) * sizeof(int32_t) +
        ((size_t) n_expert_ + max_sb * 2) * sizeof(int32_t) +
        ((size_t) n_expert_ + max_sb) * 2 * sizeof(int64_t) +
        ((size_t) n_expert_ + max_sb) * 2 * sizeof(uint64_t) +
        ((size_t) n_expert_ + max_sb + rr_all / 64 + 1) * 2 * sizeof(int32_t) +
        max_sb * 2048;
    const int want_tail = std::max(0, tail_floats);

    const auto align256 = [](size_t b) noexcept -> size_t {
        return (b + 255u) & ~size_t(255u);
    };
    const auto wide_work_layout = [&](int rr, size_t out_off[6]) noexcept -> size_t {
        const size_t urr = (size_t) std::max(1, rr);
        const size_t sz[6] = {
            urr * 2u * (size_t) n_ff_exp_ * sizeof(float),
            urr * (size_t) n_ff_exp_ * sizeof(float),
            urr * (size_t) n_embd_ * sizeof(float),
            Mmq::q8_bytes((int64_t) urr, n_embd_),
            Mmq::q8_bytes((int64_t) urr, n_ff_exp_),
            (urr + (size_t) Mmq::kIdsTail) * sizeof(int32_t),
        };
        size_t total = 0;
        for (int i = 0; i < 6; ++i) {
            out_off[i] = total;
            total += align256(sz[i]);
        }
        return total;
    };
    const auto try_alloc_agg_work = [&]() {
        if (agg_work_ != nullptr || agg_work_tried_) return;
        if (!metal_detail::metal_autotune_enabled()) return;
        if (!all_cached() || half_sum_guard_ || !moe_tiles_ || n_embd_ <= 0 || n_ff_exp_ <= 0) return;
        const uint64_t total_ram = metal_host_total_bytes();
        if (total_ram < (uint64_t(32) << 30)) return;
        agg_work_tried_ = true;
        size_t probe_off[6];
        const size_t probe_bytes = wide_work_layout(base_rr_cap, probe_off);
        const size_t bytes_per_row = (probe_bytes + (size_t) base_rr_cap - 1u) / (size_t) base_rr_cap;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            cudaGetLastError();
            return;
        }
        const size_t avail = std::min(free_b, metal_host_headroom());
        const int want_rr = compute_metal_agg_rr_cap(base_rr_cap, agg_rows_, std::max(1, n_used_),
                                                     total_ram, avail, true, bytes_per_row);
        if (want_rr <= base_rr_cap) return;
        size_t off[6];
        const size_t work_bytes = wide_work_layout(want_rr, off);
        try {
            agg_work_ = dmalloc(work_bytes, "moe_agg wide workspace");
            agg_work_bytes_ = work_bytes;
            agg_rr_cap_ = want_rr;
            uint8_t* const base = static_cast<uint8_t*>(agg_work_);
            agg_gu_ = reinterpret_cast<float*>(base + off[0]);
            agg_hx_ = reinterpret_cast<float*>(base + off[1]);
            agg_dx_ = reinterpret_cast<float*>(base + off[2]);
            agg_mq_ = base + off[3];
            agg_mq2_ = base + off[4];
            agg_iota_ = reinterpret_cast<int32_t*>(base + off[5]);
            const size_t ids = (size_t) want_rr + (size_t) Mmq::kIdsTail;
            std::vector<int32_t> ramp(ids);
            std::iota(ramp.begin(), ramp.end(), 0);
            h2d(agg_iota_, ramp.data(), ids * sizeof(int32_t));
            sync_st("moe_agg iota");
        } catch (...) {
            free_agg_work();
            agg_work_tried_ = true;
        }
    };

    if (agg_rows_ >= want_rows && agg_tab_bytes_ >= want_tab_bytes && agg_tail_floats_ >= want_tail &&
        agg_h_xq_ && agg_d_xq_ && agg_fo_ && agg_h_rl_ && agg_d_rl_ && agg_h_tab_ && agg_d_tab_ &&
        (want_tail == 0 || agg_tail_)) {
        try_alloc_agg_work();
        return;
    }
    if ((agg_rows_ > 0 || agg_cpu_rows_ > 0 || agg_work_ != nullptr) && st_)
        ck(cudaStreamSynchronize(cs(st_)), "moe_agg realloc");
    free_agg_buffers();
    {
        size_t total_want_bytes = 0;
        total_want_bytes = saturating_add_sz(total_want_bytes, (size_t) want_rows * (size_t) n_embd_ * 2);
        total_want_bytes = saturating_add_sz(total_want_bytes, (size_t) want_rows * (size_t) n_embd_ * sizeof(float));
        if (want_tail > 0) {
            total_want_bytes =
                saturating_add_sz(total_want_bytes, (size_t) want_rows * (size_t) want_tail * sizeof(float));
        }
        total_want_bytes = saturating_add_sz(total_want_bytes, (size_t) want_rows * (size_t) n_expert_ * sizeof(float));
        total_want_bytes = saturating_add_sz(total_want_bytes, want_tab_bytes);
        metal_proactive_prompt_headroom(total_want_bytes);
    }
    try {
        agg_h_xq_ = (uint8_t*) hmalloc((size_t) want_rows * (size_t) n_embd_ * 2, "moe_agg fp16 inputs");
        void* d_xq = nullptr;
        ck(cudaHostGetDevicePointer(&d_xq, agg_h_xq_, 0), "moe_agg fp16 inputs");
        if (!d_xq) throw std::runtime_error("moe_agg: null device pointer for fp16 inputs");
        agg_d_xq_ = (uint8_t*) d_xq;
        agg_fo_ = (float*) dmalloc((size_t) want_rows * (size_t) n_embd_ * sizeof(float), "moe_agg outputs");
        if (want_tail > 0) {
            agg_tail_ = (float*) dmalloc((size_t) want_rows * (size_t) want_tail * sizeof(float), "moe_agg tail state");
        }
        agg_h_rl_ = (float*) hmalloc((size_t) want_rows * (size_t) n_expert_ * sizeof(float), "moe_agg router logits");
        void* d_rl = nullptr;
        ck(cudaHostGetDevicePointer(&d_rl, agg_h_rl_, 0), "moe_agg router logits");
        if (!d_rl) throw std::runtime_error("moe_agg: null device pointer for router logits");
        agg_d_rl_ = (float*) d_rl;
        agg_h_tab_ = (uint8_t*) hmalloc(want_tab_bytes, "moe_agg sub-batch tables");
        void* d_tab = nullptr;
        ck(cudaHostGetDevicePointer(&d_tab, agg_h_tab_, 0), "moe_agg sub-batch tables");
        if (!d_tab) throw std::runtime_error("moe_agg: null device pointer for sub-batch tables");
        agg_d_tab_ = (uint8_t*) d_tab;
        agg_rows_ = want_rows;
        agg_tab_bytes_ = want_tab_bytes;
        agg_tail_floats_ = want_tail;
        metal_register_slab_indirect();
    } catch (...) {
        free_agg_buffers();
        throw;
    }
    try_alloc_agg_work();
}

void Engine::ensure_agg_cpu_buffer(int win_rows) {
    const uint64_t total_ram = metal_host_total_bytes();
    const int gran = (opt_.metal_balanced && total_ram > 0 && total_ram <= kMetalSmallRamBytes) ? 1024 : 2048;
    const int want_rows = std::min(agg_max_window(), std::max(gran, ((win_rows + gran - 1) / gran) * gran));
    if (agg_cpu_rows_ >= want_rows && agg_h_cpu_ && agg_d_cpu_) return;
    if (agg_cpu_rows_ > 0 && st_) ck(cudaStreamSynchronize(cs(st_)), "moe_agg cpu realloc");
    const auto free_cpu_host = [&]() noexcept {
        if (!agg_h_cpu_) return;
        const auto it = std::find(host_allocs_.begin(), host_allocs_.end(), (void*) agg_h_cpu_);
        if (it != host_allocs_.end()) host_allocs_.erase(it);
        (void) cudaFreeHost(agg_h_cpu_);
        agg_h_cpu_ = nullptr;
        agg_d_cpu_ = nullptr;
        agg_cpu_rows_ = 0;
    };
    free_cpu_host();
    metal_proactive_prompt_headroom((size_t) want_rows * (size_t) n_embd_ * sizeof(float));
    try {
        agg_h_cpu_ = (float*) hmalloc((size_t) want_rows * (size_t) n_embd_ * sizeof(float), "moe_agg cpu out");
        void* d_cpu = nullptr;
        ck(cudaHostGetDevicePointer(&d_cpu, agg_h_cpu_, 0), "moe_agg cpu out");
        if (!d_cpu) throw std::runtime_error("moe_agg: null device pointer for cpu out");
        agg_d_cpu_ = (float*) d_cpu;
        agg_cpu_rows_ = want_rows;
    } catch (...) {
        free_cpu_host();
        throw;
    }
}

void Engine::moe_rows_agg(Layer& L, int il, int n, int next_moe_il, int mid_tokens) {
#if defined(STRATA_GPU_METAL)
    if (L.planar_moe_n16) {
        metal_planar_moe_n16_abort_unsupported("moe_rows_agg", L.slot.empty() ? nullptr : L.slot[0]);
    }
#endif
    if (prompt_lent_ || work_lent_)
        throw std::logic_error("a prompt's experts with their buffers lent to the expert cache");
    metal_prompt_active_ = true;
    if (!all_cached() && moe_tiles_) ensure_stage();

    const int rr_all = n * n_used_;
    const bool pbias = prefill_bias_active(n);
    const bool ahead = moe_rows_ahead(n);
    int ring_n = 0;
    bool ring_ok = stage_ring_enabled() && ring_plan_for(L, &ring_n);
    bool metal_ring = ring_ok && stage_ && gpu::host_view(stage_) != nullptr;

    agg_ids_.resize((size_t) rr_all);
    agg_wts_.resize((size_t) rr_all);
    const auto route_range = [&](int t_begin, int t_end) {
        const int span = t_end - t_begin;
        if (span <= 0) return;
        const int parts = std::min(workers_->threads(), (span + kStageRows - 1) / kStageRows);
        if (parts <= 0) return;
        workers_->run(parts, [&](int p) {
            float* tmp = route_tmp_.data() + (size_t) p * 2 * n_expert_;
            std::vector<float> local_bias;
            float* bbuf = nullptr;
            if (pbias) {
                if (prefill_bias_tmp_.size() >= (size_t) parts * (size_t) n_expert_)
                    bbuf = prefill_bias_tmp_.data() + (size_t) p * n_expert_;
                else {
                    local_bias.resize((size_t) n_expert_);
                    bbuf = local_bias.data();
                }
            }
            const int end = t_begin + (int) ((int64_t) span * (p + 1) / parts);
            for (int t = t_begin + (int) ((int64_t) span * p / parts); t < end; ++t) {
                const float* sc = agg_h_rl_ + (size_t) t * n_expert_;
                const int32_t tok = tok_ ? tok_[t] : -1;
                int32_t* id = agg_ids_.data() + (size_t) t * n_used_;
                float* wt = agg_wts_.data() + (size_t) t * n_used_;
                if (pbias) route_prefill_cached(L, il, sc, tok, opt_.prefill_cache_bias, id, wt, tmp, bbuf);
                else route(il, sc, tok, id, wt, tmp);
            }
        });
    };
    if (mid_tokens > 0 && mid_tokens < n && ev_agg_mid_) {
        const Clock::time_point t0 = Clock::now();
        ck(cudaEventSynchronize((cudaEvent_t) ev_agg_mid_), "router mid");
        stats_.route_wait_ms += ms_since(t0);
        std::atomic_thread_fence(std::memory_order_acquire);
        route_range(0, mid_tokens);

        const Clock::time_point t1 = Clock::now();
        ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
        stats_.route_wait_ms += ms_since(t1);
        std::atomic_thread_fence(std::memory_order_acquire);
        route_range(mid_tokens, n);
    } else {
        const Clock::time_point t0 = Clock::now();
        ck(cudaEventSynchronize((cudaEvent_t) ev_), "router");
        stats_.route_wait_ms += ms_since(t0);
        std::atomic_thread_fence(std::memory_order_acquire);
        route_range(0, n);
    }

    const float pf_skip = !block_pass_ ? effective_prefill_skip_weight(pbias) : 0.f;
    if (pf_skip > 0.f && !all_cached()) {
        const int64_t prefill_pruned = prune_prefill_tail_cold(L, il, n, agg_ids_.data(), agg_wts_.data(), pf_skip);
        stats_.tail_experts += prefill_pruned;
    }

    count_.assign((size_t) n_expert_, 0);
    int rg_all = 0;
    int rc_all = 0;
    for (int i = 0; i < rr_all; ++i) {
        const int32_t id = agg_ids_[(size_t) i];
        if (id < 0 || id >= n_expert_) continue;
        ++count_[(size_t) id];
        ++use_[(size_t) il * n_expert_ + (size_t) id];
        if (pool_) prompt_use_[(size_t) il * n_expert_ + (size_t) id] += 1.f;
        ++rg_all;
        if (L.slot[(size_t) id]) ++rc_all;
    }
    if (pool_ && il == first_moe_layer()) prompt_rows_ += n;

    agg_exp_off_.assign((size_t) n_expert_, 0);
    agg_exp_cnt_.assign((size_t) n_expert_, 0);
    {
        int off = 0;
        for (int e = 0; e < n_expert_; ++e) {
            agg_exp_off_[(size_t) e] = off;
            off += count_[(size_t) e];
        }
    }
    agg_row_tok_.resize((size_t) rg_all);
    agg_row_w_.resize((size_t) rg_all);
    for (int t = 0; t < n; ++t) {
        const int base = t * n_used_;
        for (int k = 0; k < n_used_; ++k) {
            const int32_t id = agg_ids_[(size_t) (base + k)];
            if (id < 0 || id >= n_expert_) continue;
            float wt = agg_wts_[(size_t) (base + k)];
            if (!L.h_s_down.empty()) wt *= L.h_s_down[(size_t) id];
            const int pos = agg_exp_off_[(size_t) id] + agg_exp_cnt_[(size_t) id]++;
            agg_row_tok_[(size_t) pos] = t;
            agg_row_w_[(size_t) pos] = wt;
        }
    }

    if ((int) agg_tok_mark_.size() < n) {
        agg_tok_mark_.assign((size_t) n, 0u);
        agg_tok_pos_.assign((size_t) n, 0);
        agg_tok_epoch_ = 0u;
    }

    const float limit = clamp_exp_[(size_t) il];
    const int gt = (int) L.gu_type, ut = (int) L.u_type, dt = (int) L.d_type;
    const bool guard = half_sum_guard_ && Mmq::half_sums(dt);
    const int64_t ff = n_ff_exp_, ff2 = 2 * ff;
    const int64_t gu_rows = L.mixed() ? ff : ff2;
    const size_t gu2 = L.gu2(), step = L.gu_step;
    const ExpertScales es = expert_scales(L, nullptr);
    const bool need_ex = (es.gate != nullptr || es.up != nullptr);
    const size_t dq_max = metal_detail::dq_store_max_bytes();
    const bool moe_dq_fits = ff > 0 && n_embd_ > 0 &&
        uint64_t(ff2) * uint64_t(n_embd_) * 2ULL <= dq_max &&
        uint64_t(n_embd_) * uint64_t(ff) * 2ULL <= dq_max;
    const int eff_dq_cfg = default_metal_moe_dq_min_rows(
        metal_moe_dq_min_rows_, metal_moe_dq_explicit_, all_cached(),
        metal_host_total_bytes(), metal_detail::is_apple10_gen17(metal_detail::hw_topo()),
        metal_detail::metal_autotune_enabled(), n);
    // Clamp effective threshold to kDqRows (128) so 1..127 never splits experts out of batched poly_mm without poly_dq.
    int moe_dq_min_rows = 0;
    if (!L.mixed() && eff_dq_cfg > 0 && mm_rows_active(n_embd_) && mm_rows_active(ff)) {
        if (metal_moe_dq_explicit_ || (moe_dq_fits && metal_detail::mm_gemm_ready())) {
            moe_dq_min_rows = std::max(eff_dq_cfg, 128);
        }
    }
    const bool moe_i8_on =
        !guard &&
        metal_detail::metal_moe_i8_can_run(gt, dt, gu_rows, n_embd_, ff, L.mixed()) &&
        mm_rows_active(n_embd_) && mm_rows_active(ff);

    const int base_rr_cap = std::max(1, rows_ * std::max(1, n_used_));
    bool use_wide = (all_cached() && agg_work_ != nullptr && agg_rr_cap_ > base_rr_cap && !L.mixed() && !guard);
    int rr_cap = use_wide ? agg_rr_cap_ : base_rr_cap;
    if (use_wide && moe_i8_on) {
        // Leave enough room in dq_store for INT8 weights + scales (both gu and down) when STRATA_METAL_MOE_I8 is active.
        rr_cap = compute_metal_moe_i8_rr_cap(rr_cap, base_rr_cap, dq_max, n_embd_, ff, gu_rows);
    }
    if (!use_wide) {
        const size_t cache_before_mmq = metal_cache_bytes_;
        ensure_metal_moe_mmq_buffers(n);
        if (metal_cache_bytes_ != cache_before_mmq) {
            ring_n = 0;
            ring_ok = stage_ring_enabled() && ring_plan_for(L, &ring_n);
            metal_ring = ring_ok && stage_ && gpu::host_view(stage_) != nullptr;
        }
        if (metal_moe_mmq_total_ > 0) {
            const int mmq_cap = metal_moe_mmq_cap_rows_.load(std::memory_order_acquire);
            if (mmq_cap > 0) {
                rr_cap = std::min(rr_cap, std::max(1, mmq_cap * std::max(1, n_used_)));
            }
        }
    }
    float* sub_gu = use_wide ? agg_gu_ : gu_;
    float* sub_hx = use_wide ? agg_hx_ : hx_;
    float* sub_dx = use_wide ? agg_dx_ : dx_;
    void* sub_mq = use_wide ? agg_mq_ : mq_;
    void* sub_mq2 = use_wide ? agg_mq2_ : mq2_;
    int32_t* sub_iota = use_wide ? agg_iota_ : iota_;

    size_t tab_pos = 0;
    int sub_enqueued = 0;
    const auto alloc_tab = [&]<typename T>(size_t cnt) -> std::pair<T*, T*> {
        const size_t align = std::max<size_t>(16, alignof(T));
        const size_t aligned = (tab_pos + align - 1) & ~(align - 1);
        const size_t bytes = std::max<size_t>(1, cnt) * sizeof(T);
        if (aligned + bytes > agg_tab_bytes_)
            throw std::logic_error("moe_rows_agg: agg_h_tab_ overflow");
        tab_pos = aligned + bytes;
        return {reinterpret_cast<T*>(agg_h_tab_ + aligned),
                reinterpret_cast<T*>(agg_d_tab_ + aligned)};
    };

    const auto run_subbatch = [&](const uint8_t* w_gu, const uint8_t* w_down, size_t w_gu_stride, size_t w_down_stride,
                                  bool use_by_at, const int32_t* sub_ex, const int* slice_off, const int* slice_len,
                                  const int64_t* sub_at_off, int m_sub, int sub_rows, bool use_dq = false,
                                  const uint8_t* const* sub_w_gu = nullptr,
                                  const uint8_t* const* sub_w_down = nullptr,
                                  const int64_t* sub_at_down = nullptr) {
        if (m_sub <= 0 || sub_rows <= 0) return;
        const bool ptr_table = use_by_at && (w_gu == nullptr);
        const bool moe_i8_try = use_dq && moe_i8_on;
        const bool dq = use_dq && moe_dq_min_rows > 0 && !L.mixed() &&
                        (!moe_i8_try || *std::max_element(slice_len, slice_len + m_sub) >= moe_dq_min_rows);
        const bool mpp_tg_try =
            !moe_i8_try && !dq && !L.mixed() && !need_ex && !gelu_ && situ_beta_ <= 0.f && !guard &&
            (!sub_w_gu || sub_w_down) && m_sub > 0 && m_sub <= 65535 &&
            metal_detail::metal_moe_mpp_tg_subbatch_ready(gt, dt, n_embd_, n_ff_exp_);
        int mpp_n_tiles = 0;
        if (mpp_tg_try) {
            for (int j = 0; j < m_sub; ++j) {
                if (slice_len[j] > 0) mpp_n_tiles += (slice_len[j] + 63) / 64;
            }
        }
        const bool mpp_tg_active = mpp_tg_try && mpp_n_tiles > 0;
        const bool need_d_at = use_by_at && (!dq || moe_i8_try);
        const bool need_d_ptrs = moe_i8_try && sub_w_gu != nullptr;
        const size_t mpp_tg_bytes = mpp_tg_active
            ? (size_t) m_sub * 2u * sizeof(uint64_t) +
              (size_t) mpp_n_tiles * 2u * sizeof(int32_t) +
              16u + 256u
            : 0u;
        const size_t need_bytes =
            (size_t) sub_rows * (need_ex ? 5u : 4u) * sizeof(int32_t) +
            (size_t) (sub_rows + 1) * sizeof(int32_t) +
            (size_t) (m_sub + 1) * sizeof(int32_t) +
            (need_d_at ? (ptr_table ? 2u : 1u) * (size_t) m_sub * sizeof(int64_t) : 0u) +
            (need_d_ptrs ? (size_t) m_sub * 2u * sizeof(uint64_t) : 0u) +
            mpp_tg_bytes +
            256u;
        if (tab_pos + need_bytes > agg_tab_bytes_) {
            ck(cudaStreamSynchronize(cs(st_)), "moe_agg tab flush");
            tab_pos = 0;
        }
        auto [h_sub_tok, d_sub_tok] = alloc_tab.template operator()<int32_t>((size_t) sub_rows);
        auto [h_sub_bounds, d_sub_bounds] = alloc_tab.template operator()<int32_t>((size_t) m_sub + 1);
        int32_t* h_sub_ex = nullptr;
        int32_t* d_sub_ex = nullptr;
        if (need_ex) {
            auto p = alloc_tab.template operator()<int32_t>((size_t) sub_rows);
            h_sub_ex = p.first;
            d_sub_ex = p.second;
        }
        int64_t* h_sub_at = nullptr;
        int64_t* d_sub_at = nullptr;
        int64_t* h_sub_at_down = nullptr;
        int64_t* d_sub_at_down = nullptr;
        if (need_d_at) {
            auto p = alloc_tab.template operator()<int64_t>((size_t) m_sub);
            h_sub_at = p.first;
            d_sub_at = p.second;
            if (ptr_table) {
                auto pd = alloc_tab.template operator()<int64_t>((size_t) m_sub);
                h_sub_at_down = pd.first;
                d_sub_at_down = pd.second;
            }
        }
        uint64_t* h_sub_w_gu = nullptr;
        uint64_t* d_sub_w_gu = nullptr;
        uint64_t* h_sub_w_down = nullptr;
        uint64_t* d_sub_w_down = nullptr;
        if (need_d_ptrs) {
            auto pg = alloc_tab.template operator()<uint64_t>((size_t) m_sub);
            h_sub_w_gu = pg.first;
            d_sub_w_gu = pg.second;
            if (sub_w_down) {
                auto pd = alloc_tab.template operator()<uint64_t>((size_t) m_sub);
                h_sub_w_down = pd.first;
                d_sub_w_down = pd.second;
            }
        }
        uint64_t* h_mpp_gu_ptrs = nullptr;
        uint64_t* d_mpp_gu_ptrs = nullptr;
        uint64_t* h_mpp_dn_ptrs = nullptr;
        uint64_t* d_mpp_dn_ptrs = nullptr;
        int32_t* h_mpp_tiles = nullptr;
        int32_t* d_mpp_tiles = nullptr;
        uint32_t* h_mpp_meta = nullptr;
        uint32_t* d_mpp_meta = nullptr;
        std::vector<const uint8_t*> mpp_h_gu_ptrs;
        std::vector<const uint8_t*> mpp_h_dn_ptrs;
        if (mpp_tg_active) {
            auto pg = alloc_tab.template operator()<uint64_t>((size_t) m_sub);
            h_mpp_gu_ptrs = pg.first;
            d_mpp_gu_ptrs = pg.second;
            auto pd = alloc_tab.template operator()<uint64_t>((size_t) m_sub);
            h_mpp_dn_ptrs = pd.first;
            d_mpp_dn_ptrs = pd.second;
            auto pt = alloc_tab.template operator()<int32_t>((size_t) mpp_n_tiles * 2u);
            h_mpp_tiles = pt.first;
            d_mpp_tiles = pt.second;
            auto pm = alloc_tab.template operator()<uint32_t>(1u);
            h_mpp_meta = pm.first;
            d_mpp_meta = pm.second;
            mpp_h_gu_ptrs.assign((size_t) m_sub, nullptr);
            mpp_h_dn_ptrs.assign((size_t) m_sub, nullptr);
        }

        ++agg_tok_epoch_;
        if (agg_tok_epoch_ == 0u) {
            std::fill(agg_tok_mark_.begin(), agg_tok_mark_.end(), 0u);
            agg_tok_epoch_ = 1u;
        }
        const uint32_t epoch = agg_tok_epoch_;
        agg_csr_tok_.clear();
        agg_csr_cnt_.clear();

        int row = 0;
        int most_sub = 0;
        int sub_n_tok = 0;
        int mpp_tile_idx = 0;
        std::vector<const uint8_t*> ptr_table_h_gu;
        std::vector<const uint8_t*> ptr_table_h_down;
        if (ptr_table && moe_i8_try) {
            ptr_table_h_gu.resize((size_t) m_sub);
            ptr_table_h_down.resize((size_t) m_sub);
        }
        for (int j = 0; j < m_sub; ++j) {
            h_sub_bounds[j] = row;
            if (need_d_at) {
                h_sub_at[j] = sub_at_off[j];
                if (h_sub_at_down) h_sub_at_down[j] = sub_at_down[j];
            }
            if (ptr_table && moe_i8_try) {
                ptr_table_h_gu[(size_t) j] = reinterpret_cast<const uint8_t*>((uintptr_t) sub_at_off[j]);
                ptr_table_h_down[(size_t) j] = reinterpret_cast<const uint8_t*>((uintptr_t) sub_at_down[j]);
            }
            if (need_d_ptrs) {
                h_sub_w_gu[j] = reinterpret_cast<uint64_t>(sub_w_gu[j]);
                if (h_sub_w_down) h_sub_w_down[j] = reinterpret_cast<uint64_t>(sub_w_down[j]);
            }
            const int off = slice_off[j];
            const int len = slice_len[j];
            if (mpp_tg_active) {
                if (len > 0) {
                    const uint8_t* gp =
                        sub_w_gu ? sub_w_gu[j]
                                 : (ptr_table ? reinterpret_cast<const uint8_t*>((uintptr_t) sub_at_off[j])
                                              : (use_by_at ? (w_gu + sub_at_off[j]) : (w_gu + (size_t) j * w_gu_stride)));
                    const uint8_t* dp =
                        sub_w_down ? sub_w_down[j]
                                   : (ptr_table ? reinterpret_cast<const uint8_t*>((uintptr_t) sub_at_down[j])
                                                : (use_by_at ? (w_down + sub_at_off[j]) : (w_down + (size_t) j * w_down_stride)));
                    mpp_h_gu_ptrs[(size_t) j] = gp;
                    mpp_h_dn_ptrs[(size_t) j] = dp;
                    h_mpp_gu_ptrs[j] = reinterpret_cast<uint64_t>(gp);
                    h_mpp_dn_ptrs[j] = reinterpret_cast<uint64_t>(dp);
                    for (int tile_off = 0; tile_off < len; tile_off += 64) {
                        const int r = std::min(64, len - tile_off);
                        h_mpp_tiles[2 * mpp_tile_idx] = static_cast<int32_t>(uint32_t(j) | (uint32_t(r) << 16u));
                        h_mpp_tiles[2 * mpp_tile_idx + 1] = row + tile_off;
                        ++mpp_tile_idx;
                    }
                } else {
                    h_mpp_gu_ptrs[j] = 0;
                    h_mpp_dn_ptrs[j] = 0;
                }
            }
            most_sub = std::max(most_sub, len);
            for (int k = 0; k < len; ++k) {
                const int32_t t = agg_row_tok_[(size_t) (off + k)];
                h_sub_tok[row] = t;
                if (need_ex) h_sub_ex[row] = sub_ex[j];
                if (agg_tok_mark_[(size_t) t] != epoch) {
                    agg_tok_mark_[(size_t) t] = epoch;
                    agg_tok_pos_[(size_t) t] = sub_n_tok;
                    agg_csr_tok_.push_back(t);
                    agg_csr_cnt_.push_back(1);
                    ++sub_n_tok;
                } else {
                    ++agg_csr_cnt_[(size_t) agg_tok_pos_[(size_t) t]];
                }
                ++row;
            }
        }
        h_sub_bounds[m_sub] = row;
        if (mpp_tg_active) h_mpp_meta[0] = static_cast<uint32_t>(mpp_tile_idx);

        auto [h_tok_ids, d_tok_ids] = alloc_tab.template operator()<int32_t>((size_t) sub_n_tok);
        auto [h_tok_off, d_tok_off] = alloc_tab.template operator()<int32_t>((size_t) sub_n_tok + 1);
        auto [h_gather_row, d_gather_row] = alloc_tab.template operator()<int32_t>((size_t) sub_rows);
        auto [h_gather_w, d_gather_w] = alloc_tab.template operator()<float>((size_t) sub_rows);

        agg_csr_cur_.resize((size_t) sub_n_tok);
        int csr_off = 0;
        for (int i = 0; i < sub_n_tok; ++i) {
            h_tok_ids[i] = agg_csr_tok_[(size_t) i];
            h_tok_off[i] = csr_off;
            agg_csr_cur_[(size_t) i] = csr_off;
            csr_off += agg_csr_cnt_[(size_t) i];
        }
        h_tok_off[sub_n_tok] = csr_off;

        row = 0;
        for (int j = 0; j < m_sub; ++j) {
            const int off = slice_off[j];
            const int len = slice_len[j];
            for (int k = 0; k < len; ++k, ++row) {
                const int32_t t = agg_row_tok_[(size_t) (off + k)];
                const int ti = agg_tok_pos_[(size_t) t];
                const int p = agg_csr_cur_[(size_t) ti]++;
                h_gather_row[p] = row;
                h_gather_w[p] = agg_row_w_[(size_t) (off + k)];
            }
        }

        std::atomic_thread_fence(std::memory_order_release);

        bool gu_i8_done = false;
        if (moe_i8_try) {
            metal_detail::MoeI8GuParams gp{};
            gp.w_base = ptr_table ? nullptr : w_gu;
            gp.d_at = (use_by_at && !ptr_table) ? d_sub_at : nullptr;
            gp.d_ptrs = need_d_ptrs ? d_sub_w_gu : (ptr_table ? reinterpret_cast<const uint64_t*>(d_sub_at) : nullptr);
            gp.h_ptrs = need_d_ptrs ? sub_w_gu : (ptr_table ? ptr_table_h_gu.data() : nullptr);
            gp.w_stride = w_gu_stride;
            gp.type = gt;
            gp.nr = gu_rows;
            gp.nc = n_embd_;
            gp.src_x_f16 = agg_d_xq_;
            gp.d_tok_ids = d_sub_tok;
            gp.n_tok = n;
            gp.d_bounds = d_sub_bounds;
            gp.h_slice_len = slice_len;
            gp.m_sub = m_sub;
            gp.sub_rows = sub_rows;
            gp.y = sub_gu;
            gp.ld = ff2;
            gp.stream = st_;
            gu_i8_done = metal_detail::metal_moe_i8_gu(gp);
        }
#if defined(STRATA_GPU_METAL)
        metal_detail::ScopedSuppressPersistentWCache suppress_wcache;
#endif
        bool mpp_tg_done = false;
        if (!gu_i8_done) {
            gather_half(agg_d_xq_, d_sub_tok, sub_mq, n_embd_, sub_rows, n, st_);

            if (mpp_tg_active && mpp_tile_idx > 0) {
                metal_detail::MoeMppTgSubbatchParams tp{};
                tp.d_gu_ptrs = d_mpp_gu_ptrs;
                tp.d_dn_ptrs = d_mpp_dn_ptrs;
                tp.h_gu_ptrs = mpp_h_gu_ptrs.data();
                tp.h_dn_ptrs = mpp_h_dn_ptrs.data();
                tp.up_off = L.gu_bytes;
                tp.down_off = 0;
                tp.gu_type = gt;
                tp.d_type = dt;
                tp.n_embd = n_embd_;
                tp.n_ff = n_ff_exp_;
                tp.m_sub = m_sub;
                tp.sub_rows = sub_rows;
                tp.n_tiles = mpp_tile_idx;
                tp.clamp_limit = limit;
                tp.x_f16 = sub_mq;
                tp.hs_f16 = sub_mq2;
                tp.dx_f32 = sub_dx;
                tp.d_tiles = d_mpp_tiles;
                tp.d_meta = d_mpp_meta;
                tp.stream = st_;
                mpp_tg_done = metal_detail::metal_moe_mpp_tg_subbatch(tp);
            }
            if (!mpp_tg_done) {
                if (dq || sub_w_gu != nullptr) {
                    for (int j = 0; j < m_sub; ++j) {
                        const int len = slice_len[j];
                        if (len <= 0) continue;
                        const int row_j = h_sub_bounds[j];
                        const uint8_t* w_j =
                            sub_w_gu ? sub_w_gu[j]
                                     : (ptr_table ? reinterpret_cast<const uint8_t*>((uintptr_t) sub_at_off[j])
                                                  : (use_by_at ? (w_gu + sub_at_off[j]) : (w_gu + (size_t) j * w_gu_stride)));
                        mmq_->mul(w_j, gt, gu_rows, n_embd_, 0, 1,
                                  static_cast<const uint8_t*>(sub_mq) + (size_t) row_j * (size_t) n_embd_ * 2,
                                  nullptr, nullptr, len, len, sub_gu + (size_t) row_j * (size_t) ff2, ff2, st_, nullptr);
                    }
                } else if (use_by_at) {
                    mmq_->mul_at(w_gu, d_sub_at, gt, gu_rows, n_embd_, m_sub, sub_mq, d_sub_bounds, sub_iota, sub_rows, most_sub,
                                 sub_gu, ff2, st_, nullptr);
                } else {
                    mmq_->mul(w_gu, gt, gu_rows, n_embd_, w_gu_stride, m_sub, sub_mq, d_sub_bounds, sub_iota, sub_rows, most_sub,
                              sub_gu, ff2, st_, nullptr);
                    if (L.mixed()) {
                        mmq_->mul(w_gu + L.gu_bytes, ut, ff, n_embd_, w_gu_stride, m_sub, sub_mq, d_sub_bounds, sub_iota, sub_rows,
                                  most_sub, sub_gu + ff, ff2, st_, nullptr);
                    }
                }
            }
        }

        if (!mpp_tg_done) {
            const auto try_i8_down = [&](bool fused) {
                metal_detail::MoeI8DownParams dp{};
                dp.w_base = ptr_table ? nullptr : w_down;
                dp.d_at = (use_by_at && !ptr_table) ? d_sub_at : nullptr;
                dp.d_ptrs = need_d_ptrs ? d_sub_w_down
                                        : (ptr_table ? reinterpret_cast<const uint64_t*>(d_sub_at_down) : nullptr);
                dp.h_ptrs = need_d_ptrs ? sub_w_down : (ptr_table ? ptr_table_h_down.data() : nullptr);
                dp.w_stride = w_down_stride;
                dp.type = dt;
                dp.nr = n_embd_;
                dp.nc = ff;
                dp.gu_f32 = fused ? sub_gu : nullptr;
                dp.clamp_limit = fused ? limit : 0.0f;
                dp.src_f16 = fused ? nullptr : sub_mq2;
                dp.d_bounds = d_sub_bounds;
                dp.h_slice_len = slice_len;
                dp.m_sub = m_sub;
                dp.sub_rows = sub_rows;
                dp.y = sub_dx;
                dp.ld = n_embd_;
                dp.stream = st_;
                return metal_detail::metal_moe_i8_down(dp);
            };
            const bool fused_swiglu_down_ok = moe_i8_try && !need_ex && !gelu_ && situ_beta_ <= 0;
            if (!fused_swiglu_down_ok || !try_i8_down(true)) {
                metal_detail::ScopedSuppressDenseI8 suppress_i8(
                    moe_i8_try && metal_detail::metal_moe_i8_mode() == metal_detail::MoeI8Mode::GuOnly);
                ExpertScales er = es;
                er.ids = need_ex ? d_sub_ex : nullptr;
                bool act_half = false;
                if (!guard) {
                    if (situ_beta_ > 0)
                        act_half = situ_half_rows(sub_gu, sub_mq2, n_ff_exp_, sub_rows, situ_beta_, situ_lb_, st_, &er);
                    else if (gelu_)
                        act_half = geglu_half_rows(sub_gu, sub_mq2, n_ff_exp_, sub_rows, st_, &er);
                    else
                        act_half = swiglu_clamp_half_rows(sub_gu, sub_mq2, n_ff_exp_, sub_rows, limit, st_, &er);
                }
                if (!act_half) {
                    if (situ_beta_ > 0)
                        situ_rows(sub_gu, sub_hx, n_ff_exp_, sub_rows, situ_beta_, situ_lb_, st_, nullptr, &er);
                    else if (gelu_)
                        geglu_rows(sub_gu, sub_hx, n_ff_exp_, sub_rows, st_, &er);
                    else
                        swiglu_clamp_rows(sub_gu, sub_hx, n_ff_exp_, sub_rows, limit, st_, &er);
                    if (guard) guard_half_sums(sub_hx, ff, n_ff_exp_, sub_rows, hf_, st_);
                    Mmq::quantize(sub_hx, nullptr, sub_mq2, dt, ff, ff, sub_rows, st_);
                }
                const bool down_i8_done = moe_i8_try && !fused_swiglu_down_ok && act_half && try_i8_down(false);
                if (!down_i8_done) {
                    if (dq || sub_w_down != nullptr) {
                        for (int j = 0; j < m_sub; ++j) {
                            const int len = slice_len[j];
                            if (len <= 0) continue;
                            const int row_j = h_sub_bounds[j];
                            const uint8_t* wd_j =
                                sub_w_down ? sub_w_down[j]
                                           : (ptr_table ? reinterpret_cast<const uint8_t*>((uintptr_t) sub_at_down[j])
                                                        : (use_by_at ? (w_down + sub_at_off[j]) : (w_down + (size_t) j * w_down_stride)));
                            mmq_->mul(wd_j, dt, n_embd_, ff, 0, 1,
                                      static_cast<const uint8_t*>(sub_mq2) + (size_t) row_j * (size_t) ff * 2,
                                      nullptr, nullptr, len, len, sub_dx + (size_t) row_j * (size_t) n_embd_, n_embd_, st_, nullptr);
                        }
                    } else if (use_by_at) {
                        mmq_->mul_at(w_down, ptr_table ? d_sub_at_down : d_sub_at, dt, n_embd_, ff, m_sub, sub_mq2,
                                     d_sub_bounds, sub_iota, sub_rows, most_sub, sub_dx, n_embd_, st_, nullptr);
                    } else {
                        mmq_->mul(w_down, dt, n_embd_, ff, w_down_stride, m_sub, sub_mq2, d_sub_bounds, sub_iota, sub_rows, most_sub,
                                  sub_dx, n_embd_, st_, nullptr);
                    }
                }
            }
            if (guard) scale_rows(sub_dx, n_embd_, n_embd_, sub_rows, sub_iota, hf_, false, st_);
        }

        moe_gather_add(sub_dx, d_tok_ids, d_tok_off, d_gather_row, d_gather_w, agg_fo_, n_embd_, sub_n_tok, sub_rows, n,
                       st_);
        ++sub_enqueued;
        if (!recording_ && (sub_enqueued == 1 || (sub_enqueued % 4) == 0)) {
            ck(gpu::metal::submit(cs(st_)), "moe_agg subbatch");
        }
    };

    // Cold expert round planning (pure CPU metadata; needed ahead of SME2 split and GPU cold execution).
    int n_round = 0;
    const auto build_cold_rounds = [&]() {
        if (ahead) plan_ahead(L, il);
        const int n_ahead = ahead ? (int) L.ahead.size() : 0;
        group_.clear();
        group_.insert(group_.end(), L.ahead.begin(), L.ahead.begin() + n_ahead);
        sent_.assign((size_t) n_expert_, 0);
        for (int j = 0; j < n_ahead; ++j) sent_[(size_t) L.ahead[(size_t) j]] = 1;
        for (int e = 0; e < n_expert_; ++e)
            if (count_[(size_t) e] > 0 && !L.slot[(size_t) e] && !sent_[(size_t) e])
                group_.push_back(e);
        const int n_group = (int) group_.size();
        const int per_round = metal_ring ? ring_n : (int) (stage_bytes_ / (step + L.d_bytes));
        if (n_group > 0 && per_round <= 0)
            throw std::logic_error("moe_rows_agg: staging buffer holds no experts");
        round_.assign(1, 0);
        if (n_ahead > 0 && metal_ring) {
            for (int a = 0; a < n_ahead; a += ring_n)
                round_.push_back(std::min(a + ring_n, n_ahead));
        } else if (n_ahead > 0) {
            round_.push_back(n_ahead);
        }
        while (round_.back() < n_group)
            round_.push_back(std::min(round_.back() + per_round, n_group));
        n_round = (int) round_.size() - 1;
    };
    build_cold_rounds();

    const auto round_rows = [&](int r) {
        int sum = 0;
        const int g0 = round_[(size_t) r], g1 = round_[(size_t) r + 1];
        for (int g = g0; g < g1; ++g) sum += count_[(size_t) group_[(size_t) g]];
        return sum;
    };

#if defined(STRATA_HAS_METAL_SME)
    bool use_agg_sme = false;
    int sme_cpu_rows = 0;
    bool sme_bandit_measure = false;
    int sme_bandit_arm = 0;
    const char* sh_env = std::getenv("STRATA_POLY_SME_SHARE");
    const char* mr_env = std::getenv("STRATA_POLY_SME_MIN_ROWS");
    const metal_detail::MetalHwTopo& hw = metal_detail::hw_topo();
    const bool small_gpu_skip_bandit =
        (!hw.is_apple10 && hw.gpu_cores > 0 && hw.gpu_cores <= 16) ||
        metal_detail::is_apple10_stream_base_tier(hw);
    const SmePrefillEnv sme_env = read_sme_prefill_env();
    // Keep default --moe-agg GPU-only unless STRATA_METAL_SME_LONG=1 or explicit STRATA_POLY_SME_PREFILL is set.
    const bool sme_opt_in = (!sme_env.auto_mode || sme_env.long_prefill);
    const bool sme_agg_eligible =
        sme_opt_in && rg_all > 0 && agg_h_xq_ != nullptr &&
        sme_prefill_eligible_for(sme_env, n, pbias, ahead, gt, ut, dt);
    if (sme_agg_eligible) {
        float sme_share = sme_env.share;
        const bool sme_auto_long_share = (sme_env.auto_mode && sme_env.long_prefill && !(sh_env && *sh_env));
        const int min_r = (!sme_auto_long_share && sme_share >= 0.999f)
                              ? 1
                              : ((sme_env.auto_mode && !(mr_env && *mr_env)) ? std::max(sme_env.min_rows, 32)
                                                                             : sme_env.min_rows);
        const auto is_resident = [&](int e) -> bool {
            return (L.slot[(size_t) e] && gpu::host_view(L.slot[(size_t) e]) != nullptr) ||
                   pool_has(il, e) != nullptr || mirror(il, e) != nullptr;
        };
        const auto populate_sme_cand = [&]() {
            on_sme_.assign((size_t) n_expert_, 0);
            sme_cand_.clear();
            sme_experts_.clear();
            sme_cpu_rows = 0;
            const bool can_stage_cold_sme = (metal_ring && n_round > 0 && n_round <= 2);
            const auto can_read_agg = [&](int e) -> bool {
                if (is_resident(e)) return true;
                if (L.slot[(size_t) e]) return false;
                return can_stage_cold_sme;
            };
            for (int e = 0; e < n_expert_; ++e) {
                if (count_[(size_t) e] < min_r) continue;
                if (!can_read_agg(e)) continue;
                sme_cand_.push_back(e);
            }
        };
        const auto pick_sme_experts = [&](float share) {
            const int target_rows = share >= 0.999f ? rg_all : (int) (share * (float) rg_all);
            if (target_rows <= 0 || sme_cand_.empty()) return;
            std::stable_sort(sme_cand_.begin(), sme_cand_.end(), [&](int32_t a, int32_t b) {
                const bool ar = is_resident(a);
                const bool br = is_resident(b);
                if (ar != br) return ar;
                return count_[(size_t) a] > count_[(size_t) b];
            });
            for (const int32_t e : sme_cand_) {
                if (sme_cpu_rows >= target_rows) break;
                on_sme_[(size_t) e] = 1;
                sme_experts_.push_back(e);
                sme_cpu_rows += count_[(size_t) e];
            }
        };
        populate_sme_cand();
        if (sme_auto_long_share) {
            // Skip bandit sync stalls on small-core non-Apple10 GPUs and apple10-m5-16g (8c M5);
            // keep bandit for explicit SME_LONG on >16-core / other Apple10 GPUs.
            if (!small_gpu_skip_bandit && metal_detail::metal_autotune_enabled() && !sme_cand_.empty() &&
                (int) (0.30f * (float) rg_all) > 0) {
                const auto pick = sme_share_bandit_.pick();
                sme_bandit_arm = pick.arm;
                sme_bandit_measure = pick.measure;
                sme_share = (pick.arm == 1) ? 0.30f : 0.0f;
            } else {
                sme_share = 0.30f;
            }
        }
        pick_sme_experts(sme_share);
        if (sme_cpu_rows > 0) {
            const size_t cache_before_cpu = metal_cache_bytes_;
            ensure_agg_cpu_buffer(n);
            if (metal_cache_bytes_ != cache_before_cpu) {
                // Proactive headroom shrink evicted expert slabs: refresh wide/MMQ pointers, stage ring,
                // cold round plan, and SME selection before dispatch so no evicted expert is dropped.
                if (use_wide && (!all_cached() || agg_work_ == nullptr)) {
                    use_wide = false;
                    rr_cap = base_rr_cap;
                    ensure_metal_moe_mmq_buffers(n);
                    if (metal_moe_mmq_total_ > 0) {
                        const int mmq_cap = metal_moe_mmq_cap_rows_.load(std::memory_order_acquire);
                        if (mmq_cap > 0) {
                            rr_cap = std::min(rr_cap, std::max(1, mmq_cap * std::max(1, n_used_)));
                        }
                    }
                    sub_gu = gu_;
                    sub_hx = hx_;
                    sub_dx = dx_;
                    sub_mq = mq_;
                    sub_mq2 = mq2_;
                    sub_iota = iota_;
                }
                if (!all_cached() && mmq_) ensure_stage();
                ring_n = 0;
                ring_ok = stage_ring_enabled() && ring_plan_for(L, &ring_n);
                metal_ring = ring_ok && stage_ && gpu::host_view(stage_) != nullptr;
                build_cold_rounds();
                populate_sme_cand();
                pick_sme_experts(sme_share);
            }
            use_agg_sme = (sme_cpu_rows > 0);
            if (!use_agg_sme) sme_bandit_measure = false;
        }
    }
#endif

    const auto eff_cnt = [&](int32_t e) -> int {
        if (e < 0 || e >= n_expert_) return 0;
#if defined(STRATA_HAS_METAL_SME)
        if (use_agg_sme && on_sme_[(size_t) e]) return 0;
#endif
        return count_[(size_t) e];
    };
    int gpu_cached_total = 0;
    {
        int gpu_cached = 0;
        int gpu_staged = 0;
        for (int e = 0; e < n_expert_; ++e) {
            const int c = eff_cnt(e);
            if (c <= 0) continue;
            if (L.slot[(size_t) e]) gpu_cached += c;
            else gpu_staged += c;
        }
        gpu_cached_total = gpu_cached;
        stats_.batch_cached += gpu_cached;
        stats_.batch_staged += gpu_staged;
    }

    // In-situ online EMA bandit for MOE_DQ vs poly_mm on >=16-core all-cached GPUs when not explicitly overridden.
    metal_detail::OnlineBanditPick moe_dq_pick{};
    if (!moe_i8_on && !metal_moe_dq_explicit_ && moe_dq_min_rows == 0 && all_cached() && !L.mixed() &&
        rr_cap >= 512 && moe_dq_fits &&
        mm_rows_active(n_embd_) && mm_rows_active(ff) && metal_detail::mm_gemm_ready()) {
        for (int e = 0; e < n_expert_; ++e) {
            if (!L.slot[(size_t) e] || eff_cnt(e) < 512) continue;
            moe_dq_pick = metal_detail::pick_moe_dq(moe_dq_bandit_, gt, dt, n_expert_, n_embd_, n_ff_exp_);
            moe_dq_min_rows = moe_dq_pick.arm == 1 ? 512 : 0;
            break;
        }
    }

    const int hot_min_rows = moe_i8_on ? metal_detail::metal_moe_i8_min_rows() : moe_dq_min_rows;
    const auto run_chunked_single = [&](const uint8_t* w_gu, const uint8_t* w_down, size_t w_gu_stride,
                                        size_t w_down_stride, int32_t e, bool use_dq = false) {
        const int total_e = count_[(size_t) e];
        const int base_off = agg_exp_off_[(size_t) e];
        for (int done = 0; done < total_e;) {
            const int chunk = std::min(rr_cap, total_e - done);
            const int32_t ex1[1] = {e};
            const int off1[1] = {base_off + done};
            const int len1[1] = {chunk};
            run_subbatch(w_gu, w_down, w_gu_stride, w_down_stride, false, ex1, off1, len1, nullptr, 1, chunk,
                         use_dq && hot_min_rows > 0 && chunk >= hot_min_rows);
            done += chunk;
        }
    };

    const auto run_cached_pass = [&]() -> bool {
        chan_.clear();
        for (int e = 0; e < n_expert_; ++e)
            if (L.slot[(size_t) e] && eff_cnt(e) > 0) chan_.push_back(e);
        if (chan_.empty()) return false;

        const bool metal_slab_at = !metal_slabs_.empty();
        const uint8_t* slot0 = nullptr;
        bool by_at = (metal_slab_at || (exp_ && exp_at_ > 0)) && !L.mixed();
        if (by_at) {
            const size_t need_bytes = std::max(L.slot_bytes, gu2 + L.d_bytes);
            if (metal_slab_at) {
                by_at = (need_bytes > 0) && (gu2 % 16 == 0);
                for (const int32_t e : chan_) {
                    const uint8_t* p = L.slot[(size_t) e];
                    if (!p || ((uintptr_t) p % 16 != 0) || !metal_ptr_in_slabs(p, need_bytes)) {
                        by_at = false;
                        break;
                    }
                }
            } else {
                const uintptr_t exp_lo = (uintptr_t) exp_;
                for (const int32_t e : chan_) {
                    const uint8_t* p = L.slot[(size_t) e];
                    const uintptr_t pa = (uintptr_t) p;
                    if (!p || need_bytes == 0 || pa < exp_lo || (size_t) (pa - exp_lo) > exp_at_ ||
                        exp_at_ - (size_t) (pa - exp_lo) < need_bytes) {
                        by_at = false;
                        break;
                    }
                    if (!slot0 || p < slot0) slot0 = p;
                }
                by_at = by_at && slot0 != nullptr && ((uintptr_t) slot0 % 16 == 0) && (gu2 % 16 == 0);
                if (by_at) {
                    for (const int32_t e : chan_) {
                        const uint8_t* p = L.slot[(size_t) e];
                        if (p < slot0) {
                            by_at = false;
                            break;
                        }
                        const int64_t off = (int64_t) (p - slot0);
                        if (off < 0 || (off % 16) != 0 || (size_t) (slot0 - exp_) + (size_t) off + need_bytes > exp_at_) {
                            by_at = false;
                            break;
                        }
                    }
                }
            }
        }

        if (by_at) {
            std::sort(chan_.begin(), chan_.end(), [&](int32_t a, int32_t b) {
                const int ca = count_[(size_t) a], cb = count_[(size_t) b];
                return ca != cb ? ca < cb : a < b;
            });
            const auto row_bucket = [&](int c) {
                if (hot_min_rows > 0 && c >= hot_min_rows) return 3;
                return c <= 16 ? 0 : (c <= 32 ? 1 : 2);
            };
            const int n_chan = (int) chan_.size();
            for (int i = 0; i < n_chan;) {
                const int32_t e0 = chan_[(size_t) i];
                const int c0 = count_[(size_t) e0];
                if (c0 > rr_cap) {
                    const uint8_t* p = L.slot[(size_t) e0];
                    run_chunked_single(p, p + gu2, L.slot_bytes, L.slot_bytes, e0,
                                       hot_min_rows > 0 && c0 >= hot_min_rows);
                    ++i;
                    continue;
                }
                const int b0 = row_bucket(c0);
                int j = i;
                int sub_rows = 0;
                while (j < n_chan) {
                    const int cj = count_[(size_t) chan_[(size_t) j]];
                    if (row_bucket(cj) != b0 || sub_rows + cj > rr_cap) break;
                    sub_rows += cj;
                    ++j;
                }
                const int m_sub = j - i;
                agg_sub_ex_.resize((size_t) m_sub);
                agg_sub_off_.resize((size_t) m_sub);
                agg_sub_len_.resize((size_t) m_sub);
                agg_sub_at_.resize((size_t) (metal_slab_at ? 2 * m_sub : m_sub));
                for (int k = 0; k < m_sub; ++k) {
                    const int32_t ek = chan_[(size_t) (i + k)];
                    agg_sub_ex_[(size_t) k] = ek;
                    agg_sub_off_[(size_t) k] = agg_exp_off_[(size_t) ek];
                    agg_sub_len_[(size_t) k] = count_[(size_t) ek];
                    if (metal_slab_at) {
                        const uint8_t* p = L.slot[(size_t) ek];
                        agg_sub_at_[(size_t) k] = (int64_t) (uintptr_t) p;
                        agg_sub_at_[(size_t) (m_sub + k)] = (int64_t) (uintptr_t) (p + gu2);
                    } else {
                        agg_sub_at_[(size_t) k] = (int64_t) (L.slot[(size_t) ek] - slot0);
                    }
                }
                if (metal_slab_at) {
                    run_subbatch(nullptr, nullptr, 0, 0, true, agg_sub_ex_.data(), agg_sub_off_.data(),
                                 agg_sub_len_.data(), agg_sub_at_.data(), m_sub, sub_rows, b0 == 3, nullptr, nullptr,
                                 agg_sub_at_.data() + m_sub);
                } else {
                    run_subbatch(slot0, slot0 + gu2, 0, 0, true, agg_sub_ex_.data(), agg_sub_off_.data(),
                                 agg_sub_len_.data(), agg_sub_at_.data(), m_sub, sub_rows, b0 == 3);
                }
                i = j;
            }
        } else {
            std::sort(chan_.begin(), chan_.end(),
                      [&](int32_t a, int32_t b) { return L.slot[(size_t) a] < L.slot[(size_t) b]; });
            const int n_chan = (int) chan_.size();
            const auto small_cached_cnt = [&](int32_t e) {
                const int c = count_[(size_t) e];
                return (hot_min_rows > 0 && c >= hot_min_rows) ? 0 : c;
            };
            for (int j0 = 0; j0 < n_chan;) {
                int j1 = j0 + 1;
                while (j1 < n_chan &&
                       L.slot[(size_t) chan_[(size_t) j1]] == L.slot[(size_t) chan_[(size_t) (j1 - 1)]] + L.slot_bytes) {
                    ++j1;
                }
                for (int a = j0; a < j1;) {
                    const int32_t ea = chan_[(size_t) a];
                    const int ca = small_cached_cnt(ea);
                    if (ca == 0) {
                        ++a;
                        continue;
                    }
                    if (ca > rr_cap) {
                        const uint8_t* p = L.slot[(size_t) ea];
                        run_chunked_single(p, p + gu2, L.slot_bytes, L.slot_bytes, ea);
                        ++a;
                        continue;
                    }
                    int b = a;
                    int sub_rows = 0;
                    int last_nz = a;
                    while (b < j1) {
                        const int cb = small_cached_cnt(chan_[(size_t) b]);
                        if (cb > 0 && sub_rows + cb > rr_cap) break;
                        if (cb > 0) {
                            sub_rows += cb;
                            last_nz = b;
                        }
                        ++b;
                    }
                    const int m_sub = last_nz - a + 1;
                    agg_sub_ex_.resize((size_t) m_sub);
                    agg_sub_off_.resize((size_t) m_sub);
                    agg_sub_len_.resize((size_t) m_sub);
                    for (int k = 0; k < m_sub; ++k) {
                        const int32_t ek = chan_[(size_t) (a + k)];
                        agg_sub_ex_[(size_t) k] = ek;
                        agg_sub_off_[(size_t) k] = agg_exp_off_[(size_t) ek];
                        agg_sub_len_[(size_t) k] = small_cached_cnt(ek);
                    }
                    const uint8_t* base = L.slot[(size_t) ea];
                    run_subbatch(base, base + gu2, L.slot_bytes, L.slot_bytes, false, agg_sub_ex_.data(),
                                 agg_sub_off_.data(), agg_sub_len_.data(), nullptr, m_sub, sub_rows);
                    a = last_nz + 1;
                }
                j0 = j1;
            }
            if (hot_min_rows > 0) {
                std::vector<int32_t> hot_ex;
                for (int i = 0; i < n_chan; ++i) {
                    const int32_t ek = chan_[(size_t) i];
                    if (count_[(size_t) ek] >= hot_min_rows) hot_ex.push_back(ek);
                }
                if (moe_i8_on && hot_ex.size() > 1) {
                    std::sort(hot_ex.begin(), hot_ex.end(), [&](int32_t a, int32_t b) {
                        const int ca = count_[(size_t) a], cb = count_[(size_t) b];
                        return ca != cb ? ca > cb : a < b;
                    });
                }
                std::vector<const uint8_t*> dq_w_gu;
                std::vector<const uint8_t*> dq_w_down;
                agg_sub_ex_.clear();
                agg_sub_off_.clear();
                agg_sub_len_.clear();
                int sub_rows = 0;
                const auto flush_dq = [&]() {
                    if (sub_rows <= 0) return;
                    run_subbatch(nullptr, nullptr, 0, 0, false, agg_sub_ex_.data(), agg_sub_off_.data(),
                                 agg_sub_len_.data(), nullptr, (int) agg_sub_ex_.size(), sub_rows, true,
                                 dq_w_gu.data(), dq_w_down.data());
                    agg_sub_ex_.clear();
                    agg_sub_off_.clear();
                    agg_sub_len_.clear();
                    dq_w_gu.clear();
                    dq_w_down.clear();
                    sub_rows = 0;
                };
                for (const int32_t ek : hot_ex) {
                    const int ck = count_[(size_t) ek];
                    const uint8_t* p = L.slot[(size_t) ek];
                    if (ck > rr_cap) {
                        flush_dq();
                        run_chunked_single(p, p + gu2, L.slot_bytes, L.slot_bytes, ek, true);
                        continue;
                    }
                    if (sub_rows + ck > rr_cap) flush_dq();
                    agg_sub_ex_.push_back(ek);
                    agg_sub_off_.push_back(agg_exp_off_[(size_t) ek]);
                    agg_sub_len_.push_back(ck);
                    dq_w_gu.push_back(p);
                    dq_w_down.push_back(p + gu2);
                    sub_rows += ck;
                }
                flush_dq();
            }
        }
        return true;
    };

    const auto run_cold_round = [&](const uint8_t* sb, int g0, int m) {
        const size_t down_at = pad((size_t) m * step);
        const auto small_cold_cnt = [&](int32_t e) {
            const int c = eff_cnt(e);
            return (hot_min_rows > 0 && c >= hot_min_rows) ? 0 : c;
        };
        // Pass 1: pack all < hot_min_rows experts contiguously without fragmentation.
        for (int j = 0; j < m;) {
            const int32_t e0 = group_[(size_t) (g0 + j)];
            const int c0 = small_cold_cnt(e0);
            if (c0 == 0) {
                ++j;
                continue;
            }
            if (c0 > rr_cap) {
                run_chunked_single(sb + (size_t) j * step, sb + down_at + (size_t) j * L.d_bytes,
                                   step, L.d_bytes, e0);
                ++j;
                continue;
            }
            int j1 = j;
            int sub_rows = 0;
            int last_nz = j;
            while (j1 < m) {
                const int cnt = small_cold_cnt(group_[(size_t) (g0 + j1)]);
                if (cnt > 0 && sub_rows + cnt > rr_cap) break;
                if (cnt > 0) {
                    sub_rows += cnt;
                    last_nz = j1;
                }
                ++j1;
            }
            const int m_sub = last_nz - j + 1;
            agg_sub_ex_.resize((size_t) m_sub);
            agg_sub_off_.resize((size_t) m_sub);
            agg_sub_len_.resize((size_t) m_sub);
            for (int k = 0; k < m_sub; ++k) {
                const int32_t ek = group_[(size_t) (g0 + j + k)];
                agg_sub_ex_[(size_t) k] = ek;
                agg_sub_off_[(size_t) k] = agg_exp_off_[(size_t) ek];
                agg_sub_len_[(size_t) k] = small_cold_cnt(ek);
            }
            run_subbatch(sb + (size_t) j * step, sb + down_at + (size_t) j * L.d_bytes,
                         step, L.d_bytes, false, agg_sub_ex_.data(), agg_sub_off_.data(), agg_sub_len_.data(),
                         nullptr, m_sub, sub_rows);
            j = last_nz + 1;
        }
        // Pass 2: pack all >= hot_min_rows experts into rr_cap-sized use_dq sub-batches.
        if (hot_min_rows > 0) {
            struct HotCold {
                int32_t e;
                int cnt;
                int j;
            };
            std::vector<HotCold> hot_cold;
            for (int j = 0; j < m; ++j) {
                const int32_t ek = group_[(size_t) (g0 + j)];
                const int ck = eff_cnt(ek);
                if (ck >= hot_min_rows) hot_cold.push_back({ek, ck, j});
            }
            if (moe_i8_on && hot_cold.size() > 1) {
                std::sort(hot_cold.begin(), hot_cold.end(), [](const HotCold& a, const HotCold& b) {
                    return a.cnt != b.cnt ? a.cnt > b.cnt : a.e < b.e;
                });
            }
            std::vector<const uint8_t*> dq_w_gu;
            std::vector<const uint8_t*> dq_w_down;
            agg_sub_ex_.clear();
            agg_sub_off_.clear();
            agg_sub_len_.clear();
            int sub_rows = 0;
            const auto flush_dq = [&]() {
                if (sub_rows <= 0) return;
                run_subbatch(nullptr, nullptr, 0, 0, false, agg_sub_ex_.data(), agg_sub_off_.data(),
                             agg_sub_len_.data(), nullptr, (int) agg_sub_ex_.size(), sub_rows, true,
                             dq_w_gu.data(), dq_w_down.data());
                agg_sub_ex_.clear();
                agg_sub_off_.clear();
                agg_sub_len_.clear();
                dq_w_gu.clear();
                dq_w_down.clear();
                sub_rows = 0;
            };
            for (const HotCold& hc : hot_cold) {
                const int32_t ek = hc.e;
                const int ck = hc.cnt;
                const uint8_t* w_gu_j = sb + (size_t) hc.j * step;
                const uint8_t* w_down_j = sb + down_at + (size_t) hc.j * L.d_bytes;
                if (ck > rr_cap) {
                    flush_dq();
                    run_chunked_single(w_gu_j, w_down_j, step, L.d_bytes, ek, true);
                    continue;
                }
                if (sub_rows + ck > rr_cap) flush_dq();
                agg_sub_ex_.push_back(ek);
                agg_sub_off_.push_back(agg_exp_off_[(size_t) ek]);
                agg_sub_len_.push_back(ck);
                dq_w_gu.push_back(w_gu_j);
                dq_w_down.push_back(w_down_j);
                sub_rows += ck;
            }
            flush_dq();
        }
    };

    struct RingStep {
        int r;
        unsigned slot;
        bool needs_stage;
    };
    const auto build_ring_order = [&](bool use_eff_cnt = false) -> std::vector<RingStep> {
        const auto step_rows = [&](int r) {
            if (!use_eff_cnt) return round_rows(r);
            int sum = 0;
            const int g0 = round_[(size_t) r], g1 = round_[(size_t) r + 1];
            for (int g = g0; g < g1; ++g) sum += eff_cnt(group_[(size_t) g]);
            return sum;
        };
        int hit_round[2] = {-1, -1};
        std::vector<int> round_slot((size_t) n_round, -1);
        for (int s = 0; s < 2; ++s) {
            if (mstage_half_[s].il != il) continue;
            for (int r = 0; r < n_round; ++r) {
                if (round_slot[(size_t) r] >= 0) continue;
                const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
                if (mstage_half_[s].matches(il, group_.data() + g0, m)) {
                    hit_round[s] = r;
                    round_slot[(size_t) r] = s;
                    break;
                }
            }
        }
        std::vector<RingStep> order;
        order.reserve((size_t) n_round);
        int res_slots[2], n_res = 0;
        for (int s = 0; s < 2; ++s) {
            if (hit_round[s] >= 0 && step_rows(hit_round[s]) > 0) res_slots[n_res++] = s;
        }
        if (n_res == 2 && step_rows(hit_round[res_slots[1]]) < step_rows(hit_round[res_slots[0]])) {
            std::swap(res_slots[0], res_slots[1]);
        }
        for (int i = 0; i < n_res; ++i) {
            const int s = res_slots[i];
            order.push_back({hit_round[s], (unsigned) s, false});
        }
        unsigned next_slot = (n_res == 2) ? (unsigned) res_slots[0]
                             : (n_res == 1) ? (unsigned) (1 - res_slots[0])
                                            : 0u;
        for (int r = 0; r < n_round; ++r) {
            if (round_slot[(size_t) r] >= 0 || step_rows(r) <= 0) continue;
            order.push_back({r, next_slot, true});
            next_slot ^= 1u;
        }
        return order;
    };

    const auto exec_cached_pass = [&]() -> bool {
        if (moe_dq_pick.measure) {
            ck(cudaStreamSynchronize(cs(st_)), "moe_dq_bandit pre-sync");
            const Clock::time_point t0 = Clock::now();
            const bool ran = run_cached_pass();
            ck(cudaStreamSynchronize(cs(st_)), "moe_dq_bandit post-sync");
            if (ran) {
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                moe_dq_bandit_.record(moe_dq_pick.arm, ms / double(std::max(1, gpu_cached_total)));
            }
            return ran;
        }
        return run_cached_pass();
    };

#if defined(STRATA_HAS_METAL_SME)
    struct SmeBanditTimer {
        Engine* self = nullptr;
        bool active = false;
        int arm = 0;
        int rg = 1;
        Clock::time_point t0{};
        void start() {
            if (!active) return;
            ck(cudaStreamSynchronize(cs(self->st_)), "sme_share_bandit pre-sync");
            t0 = Clock::now();
        }
        ~SmeBanditTimer() {
            if (!active || std::uncaught_exceptions() > 0) return;
            if (cudaStreamSynchronize(cs(self->st_)) == cudaSuccess) {
                const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
                self->sme_share_bandit_.record(arm, ms / double(std::max(1, rg)));
            }
        }
    } sme_bandit_timer{this, sme_bandit_measure, sme_bandit_arm, rg_all};
    sme_bandit_timer.start();

    if (use_agg_sme) {
        // Partition SME2 experts into immediately resident jobs (zero disk I/O / zero stage wait) vs cold staged experts.
        const size_t gu_row_b = L.gu_bytes / (size_t) n_ff_exp_;
        const size_t u_row_b = L.u_bytes / (size_t) n_ff_exp_;
        const size_t d_row_b = L.d_bytes / (size_t) n_embd_;
        const uint8_t* kept_row = kept_.empty() ? nullptr : kept_.data() + (size_t) il * n_expert_;
        const bool allow_mapped_all = (!stage_uncached_ && !pool_ && opt_.ram_experts_mib < 0 && !bounded_pinned_);
        const auto make_sme_job = [&](int32_t e, const uint8_t* wg, const uint8_t* wu, const uint8_t* wd) {
            const size_t ue = (size_t) e;
            SmeExpertJob job{};
            job.expert_id = e;
            job.w_gate = wg;
            job.w_up = wu;
            job.w_down = wd;
            job.gu_type = gt;
            job.u_type = ut;
            job.d_type = dt;
            job.gu_row_bytes = gu_row_b;
            job.u_row_bytes = u_row_b;
            job.d_row_bytes = d_row_b;
            job.tok_rows = agg_row_tok_.data() + agg_exp_off_[ue];
            job.tok_weights = agg_row_w_.data() + agg_exp_off_[ue];
            job.m_rows = count_[ue];
            job.gate_scale = L.h_s_gate.empty() ? 1.0f : L.h_s_gate[ue];
            job.up_scale = L.h_s_up.empty() ? 1.0f : L.h_s_up[ue];
            job.down_scale = 1.0f; // agg_row_w_ already multiplied L.h_s_down[ue]
            return job;
        };

        sme_jobs_.clear();
        sme_jobs_.reserve(sme_experts_.size());
        std::vector<int32_t> cold_sme_experts;
        for (const int32_t e : sme_experts_) {
            const size_t ue = (size_t) e;
            const uint8_t *wg = nullptr, *wu = nullptr, *wd = nullptr;
            if (const uint8_t* base = L.slot[ue] ? static_cast<const uint8_t*>(gpu::host_view(L.slot[ue])) : nullptr) {
                wg = base;
                wu = base + L.gu_bytes;
                wd = base + L.gu2();
            } else if (const uint8_t* p = pool_has(il, e)) {
                wg = p;
                wu = p + L.gu_bytes;
                wd = p + L.gu2();
            } else if (const uint8_t* m = mirror(il, e)) {
                wg = m;
                wu = m + L.gu_bytes;
                wd = m + L.gu2();
            } else if ((allow_mapped_all || (kept_row && kept_row[ue])) &&
                       L.exp_gate && L.exp_up && L.exp_down) {
                wg = L.exp_gate + ue * L.gu_stride;
                wu = L.exp_up + ue * L.u_stride;
                wd = L.exp_down + ue * L.d_bytes;
                clear_host_dropped(il, ue);
            }
            if (wg) {
                sme_jobs_.push_back(make_sme_job(e, wg, wu, wd));
            } else {
                cold_sme_experts.push_back(e);
            }
        }

        // Step 1: Kick off GPU cached pass + async cold staging immediately (no metal_stage_wait).
        std::vector<RingStep> order;
        if (metal_ring && n_round > 0) {
            order = build_ring_order(cold_sme_experts.empty());
        }
        const bool any_gpu_work = exec_cached_pass();
        bool submitted_gpu = false;
        if (metal_ring && !order.empty()) {
            for (unsigned s = 0; s < 2; ++s) {
                for (const RingStep& st : order) {
                    if (st.slot != s) continue;
                    if (st.needs_stage) {
                        const int g0 = round_[(size_t) st.r], m = round_[(size_t) st.r + 1] - g0;
                        if (!submitted_gpu) {
                            ck(gpu::metal::submit(cs(st_)), "moe_agg sme gpu submit");
                            submitted_gpu = true;
                        }
                        metal_stage_launch(L, il, group_.data() + g0, m, s);
                    }
                    break;
                }
            }
        }
        if (any_gpu_work && !submitted_gpu) {
            ck(gpu::metal::submit(cs(st_)), "moe_agg sme gpu submit");
            submitted_gpu = true;
        }

        // Step 2: Run all resident SME2 jobs on CPU concurrently with GPU cached pass and async NVMe staging.
        std::memset(agg_h_cpu_, 0, (size_t) n * (size_t) n_embd_ * sizeof(float));
        if (!sme_runner_) sme_runner_ = std::make_unique<SmePrefillRunner>();
        const __fp16* const xq_f16 = reinterpret_cast<const __fp16*>(agg_h_xq_);
        double sme_cpu_ms = 0.0;
        if (!sme_jobs_.empty()) {
            const Clock::time_point sme_t0 = Clock::now();
            sme_runner_->run_experts_f16(sme_jobs_.data(), (int) sme_jobs_.size(), xq_f16, n, n_embd_, n_ff_exp_,
                                         limit, gelu_, situ_beta_, situ_lb_, agg_h_cpu_, sme_env.fp32);
            sme_cpu_ms += ms_since(sme_t0);
        }

        // Step 3: Drain cold rounds in order, streaming to GPU (and running staged cold SME2 jobs if any).
        if (cold_sme_experts.empty()) {
            if (metal_ring) {
                bool next_layer_launched = false;
                for (size_t idx = 0; idx < order.size(); ++idx) {
                    const int r = order[idx].r;
                    const unsigned slot = order[idx].slot;
                    const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
                    const uint8_t* const sb = stage_ + (size_t) slot * ring_stride_;
                    metal_stage_wait(slot);
                    int gpu_round_rows = 0;
                    for (int g = g0; g < g0 + m; ++g) gpu_round_rows += eff_cnt(group_[(size_t) g]);
                    if (gpu_round_rows > 0) {
                        run_cold_round(sb, g0, m);
                        ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[slot], cs(st_)), "expert staging");
                        mstage_ev_recorded_[slot] = true;
                        ck(gpu::metal::submit(cs(st_)), "expert staging");
                    }
                    bool slot_reused = false;
                    for (size_t nxt = idx + 1; nxt < order.size(); ++nxt) {
                        if (order[nxt].slot == slot) {
                            const int nr = order[nxt].r;
                            const int ng0 = round_[(size_t) nr], nm = round_[(size_t) nr + 1] - ng0;
                            metal_stage_launch(L, il, group_.data() + ng0, nm, slot);
                            slot_reused = true;
                            break;
                        }
                    }
                    if (!slot_reused && idx + 1 < order.size() && !next_layer_launched && next_moe_il >= 0 && ahead) {
                        Layer& Lnext = layers_[(size_t) next_moe_il];
                        plan_ahead(Lnext, next_moe_il);
                        int ring_n_next = 0;
                        if (ring_plan_for(Lnext, &ring_n_next)) {
                            const int m0 = std::min(ring_n_next, (int) Lnext.ahead.size());
                            if (m0 > 0 && !mstage_half_[slot].matches(next_moe_il, Lnext.ahead.data(), m0)) {
                                metal_stage_launch(Lnext, next_moe_il, Lnext.ahead.data(), m0, slot);
                            }
                            next_layer_launched = true;
                        }
                    }
                }
                if (!next_layer_launched && next_moe_il >= 0 && ahead) {
                    const unsigned target_slot = order.empty() ? 0u : (order.back().slot ^ 1u);
                    Layer& Lnext = layers_[(size_t) next_moe_il];
                    plan_ahead(Lnext, next_moe_il);
                    int ring_n_next = 0;
                    if (ring_plan_for(Lnext, &ring_n_next)) {
                        const int m0 = std::min(ring_n_next, (int) Lnext.ahead.size());
                        if (m0 > 0 && !mstage_half_[target_slot].matches(next_moe_il, Lnext.ahead.data(), m0)) {
                            if (order.empty() && any_gpu_work && !submitted_gpu) {
                                ck(gpu::metal::submit(cs(st_)), "expert staging");
                                submitted_gpu = true;
                            }
                            metal_stage_launch(Lnext, next_moe_il, Lnext.ahead.data(), m0, target_slot);
                        }
                    }
                }
            } else {
                for (int r = 0; r < n_round; ++r) {
                    const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
                    int gpu_round_rows = 0;
                    for (int g = g0; g < g0 + m; ++g) gpu_round_rows += eff_cnt(group_[(size_t) g]);
                    if (gpu_round_rows <= 0) continue;
                    stage(L, group_.data() + g0, m, st_);
                    run_cold_round(stage_, g0, m);
                }
                if (n_round > 0) {
                    staged_il_ = -1;
                    ring_il_ = -1;
                }
            }
        } else {
            // metal_ring && n_round <= 2: wait each half, immediately submit GPU cold round, then run cold SME2 jobs.
            struct StagedHostPtr {
                const uint8_t* wg = nullptr;
                const uint8_t* wu = nullptr;
                const uint8_t* wd = nullptr;
            };
            std::vector<StagedHostPtr> staged_ptrs((size_t) n_expert_);
            bool slot_gpu_used[2] = {false, false};
            for (const RingStep& st : order) {
                metal_stage_wait(st.slot);
                const int g0 = round_[(size_t) st.r], m = round_[(size_t) st.r + 1] - g0;
                const uint8_t* const h_sb =
                    static_cast<const uint8_t*>(gpu::host_view(stage_)) + (size_t) st.slot * ring_stride_;
                const size_t down_at = pad((size_t) m * step);
                for (int j = 0; j < m; ++j) {
                    const int32_t e = group_[(size_t) (g0 + j)];
                    if (e >= 0 && e < n_expert_) {
                        staged_ptrs[(size_t) e] = {h_sb + (size_t) j * step,
                                                   h_sb + (size_t) j * step + L.gu_bytes,
                                                   h_sb + down_at + (size_t) j * L.d_bytes};
                    }
                }
                int gpu_round_rows = 0;
                for (int g = g0; g < g0 + m; ++g) gpu_round_rows += eff_cnt(group_[(size_t) g]);
                if (gpu_round_rows > 0) {
                    const uint8_t* const sb = stage_ + (size_t) st.slot * ring_stride_;
                    run_cold_round(sb, g0, m);
                    ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[st.slot], cs(st_)), "expert staging");
                    mstage_ev_recorded_[st.slot] = true;
                    slot_gpu_used[st.slot] = true;
                    ck(gpu::metal::submit(cs(st_)), "moe_agg sme gpu submit");
                }
            }

            sme_jobs_.clear();
            sme_jobs_.reserve(cold_sme_experts.size());
            bool need_fallback_loop = false;
            for (const int32_t e : cold_sme_experts) {
                const StagedHostPtr& sp = staged_ptrs[(size_t) e];
                if (!sp.wg) need_fallback_loop = true;
                sme_jobs_.push_back(make_sme_job(e, sp.wg, sp.wu, sp.wd));
            }
            const Clock::time_point sme_t0 = Clock::now();
            if (!need_fallback_loop) {
                sme_runner_->run_experts_f16(sme_jobs_.data(), (int) sme_jobs_.size(), xq_f16, n, n_embd_, n_ff_exp_,
                                             limit, gelu_, situ_beta_, situ_lb_, agg_h_cpu_, sme_env.fp32);
            } else {
                const size_t expert_buf_need = L.gu2() + L.d_bytes;
                for (SmeExpertJob& job : sme_jobs_) {
                    if (!job.w_gate) {
                        if (sme_expert_buf_.size() < expert_buf_need) sme_expert_buf_.resize(expert_buf_need);
                        const size_t ue = (size_t) job.expert_id;
                        const bool use_uncached = stage_expert_uncached(il, ue);
                        uint8_t* const buf = sme_expert_buf_.data();
                        bool touched_mmap = false;
                        const auto load_mat = [&](uint8_t* dst, const uint8_t* src, size_t bytes) {
                            if (!read_file(dst, src, bytes, /*copy=*/false, /*uncached=*/use_uncached)) {
                                std::memcpy(dst, src, bytes);
                                touched_mmap = true;
                            }
                        };
                        load_mat(buf, L.exp_gate + ue * L.gu_stride, L.gu_bytes);
                        load_mat(buf + L.gu_bytes, L.exp_up + ue * L.u_stride, L.u_bytes);
                        load_mat(buf + L.gu2(), L.exp_down + ue * L.d_bytes, L.d_bytes);
                        if (touched_mmap) clear_host_dropped(il, ue);
                        job.w_gate = buf;
                        job.w_up = buf + L.gu_bytes;
                        job.w_down = buf + L.gu2();
                    }
                    sme_runner_->run_experts_f16(&job, 1, xq_f16, n, n_embd_, n_ff_exp_,
                                                 limit, gelu_, situ_beta_, situ_lb_, agg_h_cpu_, sme_env.fp32);
                }
            }
            sme_cpu_ms += ms_since(sme_t0);

            // Only after CPU finishes reading stage_, launch next-layer pre-staging on a safe slot.
            if (metal_ring && next_moe_il >= 0 && ahead) {
                const unsigned target_slot =
                    !slot_gpu_used[0] ? 0u
                                      : (!slot_gpu_used[1] ? 1u : (order.empty() ? 0u : order.front().slot));
                Layer& Lnext = layers_[(size_t) next_moe_il];
                plan_ahead(Lnext, next_moe_il);
                int ring_n_next = 0;
                if (ring_plan_for(Lnext, &ring_n_next)) {
                    const int m0 = std::min(ring_n_next, (int) Lnext.ahead.size());
                    if (m0 > 0 && !mstage_half_[target_slot].matches(next_moe_il, Lnext.ahead.data(), m0)) {
                        metal_stage_launch(Lnext, next_moe_il, Lnext.ahead.data(), m0, target_slot);
                    }
                }
            }
        }

        // Step 4: Record stats, publish CPU SME2 output to GPU, and merge onto agg_fo_.
        stats_.cpu_ms += sme_cpu_ms;
        stats_.gpu_experts += (rg_all - sme_cpu_rows);
        stats_.cpu_experts += sme_cpu_rows;
        std::atomic_thread_fence(std::memory_order_release);
        axpy(agg_d_cpu_, 1.0f, agg_fo_, n * n_embd_, true, st_);
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
        return;
    }
#endif

    // GPU-only path: 1. Cached experts pass, 2. Cold experts pass.
    stats_.gpu_experts += rg_all;
    (void) exec_cached_pass();

    if (metal_ring) {
        std::vector<RingStep> order = build_ring_order();
        bool launched_any = false;
        for (unsigned s = 0; s < 2; ++s) {
            for (const RingStep& st : order) {
                if (st.slot != s) continue;
                if (st.needs_stage) {
                    const int g0 = round_[(size_t) st.r], m = round_[(size_t) st.r + 1] - g0;
                    if (!launched_any) {
                        ck(gpu::metal::submit(cs(st_)), "expert staging");
                        launched_any = true;
                    }
                    metal_stage_launch(L, il, group_.data() + g0, m, s);
                }
                break;
            }
        }
        if (!launched_any && !order.empty() && rc_all > 0) {
            ck(gpu::metal::submit(cs(st_)), "expert staging");
        }
        bool next_layer_launched = false;
        for (size_t idx = 0; idx < order.size(); ++idx) {
            const int r = order[idx].r;
            const unsigned slot = order[idx].slot;
            const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
            const uint8_t* const sb = stage_ + (size_t) slot * ring_stride_;
            metal_stage_wait(slot);
            run_cold_round(sb, g0, m);
            ck(cudaEventRecord((cudaEvent_t) ev_slot_free_[slot], cs(st_)), "expert staging");
            mstage_ev_recorded_[slot] = true;
            ck(gpu::metal::submit(cs(st_)), "expert staging");
            bool slot_reused = false;
            for (size_t nxt = idx + 1; nxt < order.size(); ++nxt) {
                if (order[nxt].slot == slot) {
                    const int nr = order[nxt].r;
                    const int ng0 = round_[(size_t) nr], nm = round_[(size_t) nr + 1] - ng0;
                    metal_stage_launch(L, il, group_.data() + ng0, nm, slot);
                    slot_reused = true;
                    break;
                }
            }
            if (!slot_reused && idx + 1 < order.size() && !next_layer_launched && next_moe_il >= 0 && ahead) {
                Layer& Lnext = layers_[(size_t) next_moe_il];
                plan_ahead(Lnext, next_moe_il);
                int ring_n_next = 0;
                if (ring_plan_for(Lnext, &ring_n_next)) {
                    const int m0 = std::min(ring_n_next, (int) Lnext.ahead.size());
                    if (m0 > 0 && !mstage_half_[slot].matches(next_moe_il, Lnext.ahead.data(), m0)) {
                        metal_stage_launch(Lnext, next_moe_il, Lnext.ahead.data(), m0, slot);
                    }
                    next_layer_launched = true;
                }
            }
        }
        if (!next_layer_launched && next_moe_il >= 0 && ahead) {
            const unsigned target_slot = order.empty() ? 0u : (order.back().slot ^ 1u);
            Layer& Lnext = layers_[(size_t) next_moe_il];
            plan_ahead(Lnext, next_moe_il);
            int ring_n_next = 0;
            if (ring_plan_for(Lnext, &ring_n_next)) {
                const int m0 = std::min(ring_n_next, (int) Lnext.ahead.size());
                if (m0 > 0 && !mstage_half_[target_slot].matches(next_moe_il, Lnext.ahead.data(), m0)) {
                    if (order.empty() && rc_all > 0) {
                        ck(gpu::metal::submit(cs(st_)), "expert staging");
                    }
                    metal_stage_launch(Lnext, next_moe_il, Lnext.ahead.data(), m0, target_slot);
                }
            }
        }
        ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
        return;
    }

    // Non-ring fallback (e.g. --stage-ring 0)
    for (int r = 0; r < n_round; ++r) {
        if (round_rows(r) <= 0) continue;
        const int g0 = round_[(size_t) r], m = round_[(size_t) r + 1] - g0;
        stage(L, group_.data() + g0, m, st_);
        run_cold_round(stage_, g0, m);
    }
    staged_il_ = -1;
    ring_il_ = -1;
    ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "expert staging");
}
#elif !defined(STRATA_GPU_SYCL)
namespace engine_detail {

int resolve_cuda_agg_win_outer_cap(int ring_stage, bool* env_explicit) noexcept {
    const int max_cap = ring_stage > 0 ? kCudaAggWinOuterRingMax : kCudaAggWinOuterMax;
    if (const char* v = env::env_nonempty_str("STRATA_POLY_CUDA_AGG_WIN_OUTER")) {
        if (env_explicit) *env_explicit = true;
        return parse_cuda_agg_win_outer(v, max_cap);
    }
    if (env_explicit) *env_explicit = false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int def = cuda_detail::active_cuda_tier_defaults().cuda_agg_win_outer;
    if (def <= 0) return 0;
    return std::clamp(def, kCudaAggWinOuterMin, max_cap);
#else
    return 0;
#endif
}

}  // namespace engine_detail

bool Engine::cuda_agg_layers_ok() const {
    const int lim = std::min(hi_, n_layer_);
    bool any_moe = false;
    for (int il = lo_; il < lim; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        any_moe = true;
        if (!L.mmq || L.mixed() || L.mxfp8_slots) return false;
        const bool gu_ok = Mmq::int8((int) L.gu_type, n_embd_) || Mmq::nvfp4((int) L.gu_type, n_embd_);
        const bool d_ok = Mmq::int8((int) L.d_type, n_ff_exp_) || Mmq::nvfp4((int) L.d_type, n_ff_exp_);
        if (!gu_ok || !d_ok) return false;
        if (!Mmq::reads_by_index((int) L.gu_type, n_embd_)) return false;
        if (half_sum_guard_ && Mmq::half_sums((int) L.d_type)) return false;
    }
    return any_moe;
}

bool Engine::cuda_agg_direct_quant_ok() const {
    const int lim = std::min(hi_, n_layer_);
    bool any_moe = false;
    for (int il = lo_; il < lim; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (!L.moe) continue;
        any_moe = true;
        if (!Mmq::supports_quantize_slice((int) L.gu_type, n_embd_)) return false;
    }
    return any_moe;
}

bool Engine::cuda_agg_ring_nonblocking_stage() const noexcept {
    return cuda_agg_ring_stage_eligible(!mirror_of_.empty() || !bulk_pin_empty(),
                                        resolve_cuda_agg_async_stage(), aside_ != nullptr);
}

bool Engine::cuda_agg_can_fuse_last_logits() const noexcept {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    CudaAggFuseLogitsInputs in{};
    in.next = next_ != nullptr;
    in.split = split_;
    in.dump = opt_.dump;
    in.pass = pass_ != nullptr;
    in.block_pass = block_pass_;
    in.moe_tiles = moe_tiles_;
    in.cuda_agg_layers_ok = cuda_agg_layers_ok();
    in.cuda_moe_agg_enabled = cuda_moe_agg_enabled_;
    in.vmm = vmm_;
    in.supports_moe_agg = supports_moe_agg();
    in.all_cached = all_cached();
    in.reads_by_layer = reads_by_layer();
    in.no_carry = carry_rows() == 0;
    in.no_gelu = !gelu_;
    in.no_situ = situ_beta_ <= 0.f;
    in.has_moe_routing = n_used_ > 0 && n_expert_ > 0;
    return cuda_agg_can_read_with_logits(in);
#else
    return false;
#endif
}

void Engine::cuda_agg_emit_last_logits(int m, const float* pre_normed_h) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (m <= 0) throw std::logic_error("cuda_agg_emit_last_logits: m must be > 0");
    // Mirror Engine::eval(n > 1, want_logits=true): clear stale one-shot pick/topk flags and
    // invalidate cached last-hidden state before computing the final prompt token's FP32 logits.
    invalidate_last_hidden();
    (void) std::exchange(eval_picks_, false);
    (void) std::exchange(eval_picks_keep_logits_, false);
    (void) std::exchange(eval_topk_, false);
    picks_ = false;
    picks_has_logits_ = false;
    topk_active_ = false;
    eval_topk_active_ = false;
    struct WantsLogitsGuard {
        bool& flag;
        bool prev;
        ~WantsLogitsGuard() noexcept { flag = prev; }
    } wants_logits{eval_wants_logits_, eval_wants_logits_};
    eval_wants_logits_ = true;

    const float* h_last = nullptr;
    const void* out_xq = nullptr;
    hip_xn_f16_rows_ = 0;
    if (pre_normed_h != nullptr) {
        h_last = pre_normed_h + (size_t) (m - 1) * (size_t) n_embd_;
    } else {
        out_xq = output_rows_q8(m - 1, 1, xn_, xq_);
        h_last = xn_;
    }
    dbg("out_norm", n_layer_, h_last, n_embd_);
    lin(output_, h_last, logits_, 1, out_xq);
    finish_logits(logits_, 1);
    ck(cudaMemcpyAsync(h_logits_, logits_, (size_t) n_vocab_ * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
       "logits");
    if (capture_last_hidden_) {
        sync_st("last_hidden");
        capture_last_hidden_from_dev(h_last);
    }
#else
    (void) m;
    (void) pre_normed_h;
#endif
}

void Engine::cuda_agg_run_non_moe_pack(int il, int k, int turns, int p, int n_packs, int n_co, bool want_last_logits,
                                       float* r_ptr, const Mark* marks, const std::vector<uint8_t*>& staged) {
    const Pack& pk = packs_[(size_t) p];
    const Call& call = calls_[(size_t) pk.first];
    if (call.seq != bound_) hold(call.seq);
    const bool pack_bf16 = cuda_agg_r_is_bf16_;
    struct NonMoeBf16Guard {
        Engine& e;
        float* slot;
        bool on;
        NonMoeBf16Guard(Engine& eng, float* s, bool act) noexcept : e(eng), slot(s), on(act) {
            if (on) e.cuda_agg_r_is_bf16_ = false;
        }
        ~NonMoeBf16Guard() noexcept {
            if (on) {
                e.r_ = slot;
                e.cuda_agg_r_is_bf16_ = true;
            }
        }
    } bf16_off{*this, r_ptr, pack_bf16};
    if (pack_bf16) {
        agg_bf16_unpack_to_f32(r_ptr, gu_, call.m);
        r_ = gu_;
    } else {
        r_ = r_ptr;
    }
    pos_ = call.pos;
    tok_ = call.tok;
    if (il < n_layer_) {
        prefill_more_packs_ = (n_co == 0 && p < n_packs - 1);
        layer(il, call.m);
        prefill_more_packs_ = false;
        if (cuda_agg_should_emit_last_logits(want_last_logits, n_co, k, turns, p, n_packs))
            cuda_agg_emit_last_logits(call.m, nullptr);
        if (pack_bf16) agg_bf16_pack_from_f32(gu_, r_ptr, call.m);
    } else {
        float* const hn_tail = hn_write_tail(call.m);
        if (draft_h_from_residual()) {
            const size_t dh = (size_t) draft_h_floats();
            ck(cudaMemcpyAsync(hn_tail, r_, (size_t) call.m * dh * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
               "draft");
        } else {
            output_rows(0, call.m, hn_tail);
        }
        if (cuda_agg_should_emit_last_logits(want_last_logits, n_co, k, turns, p, n_packs))
            cuda_agg_emit_last_logits(call.m, draft_h_from_residual() ? nullptr : hn_tail);
        prefill_more_packs_ = (n_co == 0 && p < n_packs - 1);
        draft_rows(call.tok, ahead_pos_ == pos_ && call.tok[0] == ahead_tok_ ? 1 : 0, call.m);
        prefill_more_packs_ = false;
        ++read_draft_calls_;
    }
    if (uint8_t* state = call.mark >= 0 ? marks[call.mark].state : nullptr) {
        uint8_t* const to = staged[(size_t) call.mark] ? staged[(size_t) call.mark] : state;
        const int64_t pos = pos_ + call.m;
        if (il < n_layer_) save_layer(il, pos, to);
        if (k == turns - 1) {
            for (int j = n_layer_; j < (int) layers_.size(); ++j) save_layer(j, pos, to);
            save_last(to);
        }
    }
}

size_t Engine::cuda_agg_compute_stage_cap_bytes(bool two_layers_stage, size_t n_wins, bool want_win_outer,
                                                int eff_win_outer_cap, bool force_pinned_cap) const noexcept {
    if (cuda_agg_ring_stage_ < 2 || cuda_agg_ring_stage_cap_mib_ <= 0 || all_cached() ||
        !cuda_agg_ring_cap_multi_window_eligible(!mirror_of_.empty() || !bulk_pin_empty(),
                                                 resolve_cuda_agg_async_stage(), n_wins,
                                                 want_win_outer,
                                                 cuda_agg_pinned_multi_win_cap(eff_win_outer_cap, force_pinned_cap)) ||
        up_ == nullptr || !cuda_agg_ring_nonblocking_stage()) {
        return 0;
    }
    size_t max_exp_bytes = 0;
    const int lim = std::min(hi_, n_layer_);
    for (int il = lo_; il < lim; ++il) {
        const Layer& L = layers_[(size_t) il];
        if (L.moe && L.mmq) {
            max_exp_bytes = std::max(max_exp_bytes, L.gu_step + L.d_bytes);
        }
    }
    const size_t raw_cap = static_cast<size_t>(cuda_agg_ring_stage_cap_mib_) << 20;
    const size_t natural_wide =
        two_layers_stage || !stage_wide1_ ? stage_wide_ : std::min(stage_wide_, stage_wide1_);
    return cuda_agg_capped_stage_bytes(natural_wide, stage_narrow_, raw_cap,
                                       cuda_agg_ring_stage_, max_exp_bytes, kTail);
}

void Engine::free_cuda_agg_host_buffers() noexcept {
    auto release_pin = [&](auto*& ptr) noexcept {
        if (!ptr) return;
        auto it = std::find(host_allocs_.begin(), host_allocs_.end(), static_cast<void*>(ptr));
        if (it != host_allocs_.end()) host_allocs_.erase(it);
        if (cudaFreeHost(ptr) != cudaSuccess) cudaGetLastError();
        ptr = nullptr;
    };
    release_pin(cuda_agg_h_ids_);
    release_pin(cuda_agg_h_wts_);
    release_pin(cuda_agg_h_rl_);
    release_pin(cuda_agg_h_tab_);
    cuda_agg_h_rows_ = 0;
    cuda_agg_h_rl_rows_ = 0;
    cuda_agg_h_tab_bytes_ = 0;
}

void Engine::ensure_cuda_agg_h_rl(int max_win_rows) {
    if (cuda_agg_h_rl_rows_ >= max_win_rows && cuda_agg_h_rl_) return;
    if (cuda_agg_h_rl_) {
        hfree(cuda_agg_h_rl_);
        cuda_agg_h_rl_ = nullptr;
        cuda_agg_h_rl_rows_ = 0;
    }
    cuda_agg_h_rl_ = static_cast<float*>(
        hmalloc((size_t) max_win_rows * (size_t) n_expert_ * sizeof(float), "cuda_agg router logits"));
    cuda_agg_h_rl_rows_ = max_win_rows;
}

void Engine::clear_cuda_agg_dev_ptrs() noexcept {
    cuda_agg_r_ = nullptr;
    cuda_agg_xq_ = nullptr;
    cuda_agg_xn_ = nullptr;
    cuda_agg_fo_ = nullptr;
    cuda_agg_tail_ = nullptr;
    cuda_agg_d_ids_ = nullptr;
    cuda_agg_d_wts_ = nullptr;
    cuda_agg_d_tab_ = nullptr;
    cuda_agg_wup_cache_ = nullptr;
    cuda_agg_wup_cache_bytes_ = 0;
    on_cuda_agg_release();
#if !defined(STRATA_USE_HIP)
    save_snap_buf_ = nullptr;
    save_snap_cur_ = nullptr;
    save_snap_slot_bytes_ = 0u;
    save_snap_off_ = 0u;
    save_snap_slots_ = 0;
    save_snap_active_ = false;
    for (bool& b : save_snap_busy_) b = false;
    save_snap_turn_ = 0;
    save_snap_pending_.clear();
#endif
}

bool Engine::cuda_agg_take(size_t bytes, size_t most, size_t max_evict_bytes) {
    if (!vmm_ || split_ || bytes == 0) return false;
    if (!cuda_agg_map_.base) {
        try {
            vmm_reserve(cuda_agg_map_, std::max(bytes, most));
        } catch (const std::runtime_error&) {
            return false;
        }
    }
    if (bytes > cuda_agg_map_.reserved) return false;
    if (cuda_agg_map_.mapped >= bytes) {
        cuda_agg_lent_ = true;
        return true;
    }
    finish_async_loan_return(true);
    if (up_) ck(cudaStreamSynchronize(cs(up_)), "cuda_moe_agg");
#if !defined(STRATA_USE_HIP)
    if (save_st_) ck(cudaStreamSynchronize(cs(save_st_)), "cuda_moe_agg");
#endif
    sync_st("cuda_moe_agg");
    const size_t want = up_to(bytes, pool_on_ ? pg_ : grain_) - cuda_agg_map_.mapped;
    size_t free_b = 0, total_b = 0;
    ck(cudaMemGetInfo(&free_b, &total_b), "cudaMemGetInfo");
    free_b = wddm_clamp_free_bytes(free_b);
    if (vram_physical_) free_b = sizing_free_bytes(free_b);
    free_b = cuda_uma_clamp_free(free_b, total_b);
    free_b = linux_hip_uma_clamp_free(free_b, false);
    if (pool_on_) free_b = vpool_bytes();
    else free_b = vram_cap_free_bytes(free_b, device_);
    const size_t quarter = pool_on_ ? 0 : (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
    size_t headroom = quarter;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    auto ws_tma_layer_scratch_active = [&]() noexcept -> bool {
        return !opt_.dump && cuda_detail::active_cuda_tier_defaults().q8_ws_tma_layer_scratch &&
               prefill_q8::ws_tma_i8_device_supported() && prefill_q8::q8_tc_enabled() &&
               prefill_q8::q8_tma_bk64_enabled() && DenseTc::enabled() &&
               prefill_q8::q8_prefill_grp_explicit_mode() != 32 && !prefill_q8::ws_tma_i8_enabled();
    };
    if (!pool_on_ && ws_tma_layer_scratch_active()) {
        // Reserve DenseTc's 128 MiB transient safety margin (96 MiB kVramHeadroomBytes + 32 MiB act/scratch)
        // plus the per-layer transient weight scratch (~34-48 MiB) & q8_act_grp_ so Layer 0 preparation and
        // ensure_q8_act_grp never starve into fallback or WDDM spill on !pool_on_ runs.
        // Returned to exp_ immediately when cuda_agg_give() / end_read() frees both buffers.
        const int64_t act_cols = ((static_cast<int64_t>(std::max(n_embd_, 128)) + 127) / 128) * 128;
        const size_t act_bytes = prefill_q8::act_bytes_ws_grp(std::max(rows_, 1), act_cols, 1);
        const size_t extra_ws_tma = std::max<size_t>(size_t(48) << 20, (size_t(40) << 20) + act_bytes);
        headroom = std::max(headroom, size_t(128) << 20) + extra_ws_tma;
    }
#endif
    const size_t want_plus_headroom = saturating_add_sz(want, headroom);
    if (exp_ && free_b < want_plus_headroom) {
        const size_t need_evict = want_plus_headroom - free_b;
        if (need_evict > max_evict_bytes) {
            return false;
        }
        const size_t had = expert_cache_bytes();
        shrink_cache(need_evict);
        held_is_budget();
        const size_t now = expert_cache_bytes();
        cuda_agg_cut_ += had > now ? had - now : 0;
    }
    if (pool_on_ && pool_claimed_ && vpool_bytes() < want) {
        size_t claimed = 0;
        const VramBudgetConfig cfg = vram_budget_config();
        const VramBudgetSnapshot snap = query_vram_snapshot(want - vpool_bytes(), /*force=*/true);
        const VramPressureDecision dec = evaluate_vram_budget(cfg, snap);
        if (dec.can_cover_need || opt_.max_vram_mib <= 0) {
            size_t target_pool = std::max(pool_cap_bytes_, vpool_bytes() + (want - vpool_bytes()));
            if (stage_pool_bytes_ > 0) target_pool = std::min(target_pool, up_to(stage_pool_bytes_, pg_));
            vpool_claim_to_budget((size_t) dec.effective_margin_bytes, target_pool, claimed);
            dxgi_reclaim_.note_alloc(claimed);
        }
    }
    if (!vram_cap_allows_vmm_add(want)) {
        cuda_agg_give();
        return false;
    }
    const size_t prev_mapped = cuda_agg_map_.mapped;
    cuda_agg_lent_ = true;   // cuda_agg_give() unmaps any partial mapping and returns cuda_agg_cut_ on failure
    try {
        vmm_map(cuda_agg_map_, bytes, SIZE_MAX, "cuda_moe_agg");
    } catch (const std::runtime_error&) {
        cuda_agg_give();
        return false;
    }
    if ((!pool_on_ || !pool_claimed_) && cuda_agg_map_.mapped > prev_mapped)
        dxgi_reclaim_.note_alloc(cuda_agg_map_.mapped - prev_mapped);
    return true;
}

void Engine::refresh_cuda_agg_async_return() noexcept {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const auto tier_d = cuda_detail::active_cuda_tier_defaults();
    const CudaAggAsyncReturnPolicy pol = resolve_cuda_agg_async_return_policy(
        env::env_nonempty_str("STRATA_POLY_CUDA_AGG_ASYNC_RETURN"),
        tier_d.cuda_agg_async_return, tier_d.cuda_agg_async_return_min_tokens);
#else
    const CudaAggAsyncReturnPolicy pol = resolve_cuda_agg_async_return_policy(
        env::env_nonempty_str("STRATA_POLY_CUDA_AGG_ASYNC_RETURN"), false, 0);
#endif
    cuda_agg_async_return_ = pol.enabled;
    cuda_agg_async_return_min_tokens_ = pol.min_tokens;
}

void Engine::cuda_agg_give() {
    finish_async_loan_return(true);
    cuda_agg_async_loan_active_ = false;
    cuda_agg_last_wins_ = 0;
    cuda_agg_last_tokens_ = 0;
    if (!cuda_agg_lent_ && cuda_agg_cut_ == 0) return;
    if (cuda_agg_lent_) {
        if (up_) ck(cudaStreamSynchronize(cs(up_)), "cuda_moe_agg");
        if (rs_) ck(cudaStreamSynchronize(cs(rs_)), "cuda_moe_agg");
        if (swap_st_) ck(cudaStreamSynchronize(cs(swap_st_)), "cuda_moe_agg");
#if !defined(STRATA_USE_HIP)
        if (save_st_) ck(cudaStreamSynchronize(cs(save_st_)), "cuda_moe_agg");
#endif
        sync_st("cuda_moe_agg");
        clear_cuda_agg_layer_ws_tma(/*free_buf=*/true);
        vmm_unmap(cuda_agg_map_, 0);
        cuda_agg_lent_ = false;
        clear_cuda_agg_dev_ptrs();
    }
    if ((exp_ || slab_experts_enabled()) && cuda_agg_cut_ > 0) {
        const size_t grow = std::min(cuda_agg_cut_, reclaimable_cache_headroom());
        if (grow > 0) {
            const size_t before_grow = expert_cache_bytes();
            grow_cache(grow, true);
            const size_t after_grow = expert_cache_bytes();
            if (after_grow > before_grow) {
                if (!pool_on_ || !pool_claimed_) dxgi_reclaim_.note_alloc(after_grow - before_grow);
                invalidate_midgen_vram_poll_cache();
            }
        } else {
            held_is_budget();
        }
        cuda_agg_cut_ -= grow;
        if (cuda_agg_cut_ > 0) reset_vram_poll_state();
    } else {
        cuda_agg_cut_ = 0;
    }
}

int Engine::cuda_agg_fp32_win_outer_cap() const noexcept {
    if (cuda_agg_win_outer_cap_ <= 0) return 0;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const auto& tier_d = cuda_detail::active_cuda_tier_defaults();
    if (tier_d.cuda_agg_bf16_r && !tier_d.bulk_pin_cuda_agg_loan && !cuda_agg_win_outer_env_explicit_) {
        return std::min(cuda_agg_win_outer_cap_, 18432);
    }
#endif
    return cuda_agg_win_outer_cap_;
}

CudaAggAdaptivePlan Engine::plan_cuda_agg_read_win_outer(int prompt_tokens, int n_co, bool direct_quant,
                                                        bool force_disable_bf16_r) const {
    if (cuda_agg_win_outer_cap_ <= 0) return {};
    CudaAggBorrowBudget b{};
    b.prompt_tokens = prompt_tokens;
    b.base_win_outer_cap = cuda_agg_win_outer_cap_;
    b.max_rows = rows_;
    b.has_other_active_seq = has_other_active_seq();
    b.is_solo_no_active_decode = (n_co == 0) && !b.has_other_active_seq;
    b.has_pinned_mirror = !mirror_of_.empty() || !bulk_pin_empty();
    b.allow_bf16_r = !force_disable_bf16_r && cuda_agg_bf16_r_supported() && b.is_solo_no_active_decode;
    b.resident_cache_bytes = expert_cache_bytes();
    b.bulk_pin_lent_bytes = bulk_pin_lent_bytes();
    const int fp32_cap = cuda_agg_fp32_win_outer_cap();
    if (fp32_cap > 0 && fp32_cap < cuda_agg_win_outer_cap_) {
        b.fp32_fallback_cap = fp32_cap;
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const auto& tier_d = cuda_detail::active_cuda_tier_defaults();
    b.allow_coread_borrow = (n_co > 0) && !cuda_agg_win_outer_env_explicit_ &&
                            cuda_detail::cuda_autotune_enabled() && tier_d.cuda_agg_coread_borrow;
    if (b.allow_coread_borrow) {
        b.coread_win_outer_cap = b.has_other_active_seq ? 8192 : 16384;
        b.bulk_pin_lent_bytes =
            cuda_agg_live_lent_bytes(b.bulk_pin_lent_bytes, stage_cut_, prompt_cut_, cuda_agg_cut_, carry_cut_);
    }
    const bool use_loan_budget = cuda_agg_win_outer_cap_ > 20480 && tier_d.bulk_pin_cuda_agg_loan;
#else
    const bool use_loan_budget = false;
#endif
    if (use_loan_budget) {
        size_t free_b = 0, total_b = 0;
        if (pool_on_) free_b = vpool_bytes();
        else {
            const bool had_err = (cudaPeekAtLastError() != cudaSuccess);
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                free_b = linux_hip_uma_clamp_free(
                    cuda_uma_clamp_free(vram_physical_ ? sizing_free_bytes(wddm_clamp_free_bytes(free_b))
                                                       : wddm_clamp_free_bytes(free_b),
                                        total_b),
                    false);
                free_b = vram_cap_free_bytes(free_b, device_);
                const size_t quarter = (size_t(std::max(reserve_mib_, 0)) << 20) / 4;
                free_b = free_b > quarter ? free_b - quarter : 0u;
            } else {
                if (!had_err) (void) cudaGetLastError();
                free_b = 0;
            }
        }
        b.free_vram_bytes = saturating_add_sz(free_b, cuda_agg_map_.mapped);
        const int tail_f = agg_tail_state_floats(), rr_ref = std::max(1, rows_);
        const int tab_rr = cuda_agg_tab_rr_cap(rows_ * n_used_, /*win_outer=*/true, direct_quant);
        const size_t xq_tok = (Mmq::q8_bytes(rr_ref, n_embd_) + (size_t) rr_ref - 1u) / (size_t) rr_ref;
        b.per_tok_bytes = cuda_agg_win_outer_per_tok_bytes(streams(), n_embd_, tail_f, n_used_, xq_tok, direct_quant);
        if (b.allow_bf16_r) {
            b.bf16_per_tok_bytes =
                cuda_agg_win_outer_per_tok_bytes(streams(), n_embd_, tail_f, n_used_, xq_tok, direct_quant, true);
        }
        const int ref_cap = (!b.allow_bf16_r && b.allow_coread_borrow && b.has_pinned_mirror &&
                             b.bulk_pin_lent_bytes > 0 && b.coread_win_outer_cap > 0)
                                ? std::min(cuda_agg_win_outer_cap_, b.coread_win_outer_cap)
                                : cuda_agg_win_outer_cap_;
        const CudaAggVramLayout ref_lay = compute_cuda_agg_vram_layout(
            ref_cap, n_embd_, tail_f, n_used_, n_expert_, tab_rr, (size_t) Mmq::kIdsTail, 0u,
            /*single_window=*/false, (ref_cap + 255) / 256, 0u, /*win_outer=*/true, false,
            b.allow_bf16_r);
        const size_t snap_b = cuda_agg_defer_save_enabled() ? kCudaAggSaveSnapTotalBytes : 0u;
        size_t ws_tma_b = 0u;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        if (!opt_.dump && cuda_detail::active_cuda_tier_defaults().q8_ws_tma_layer_scratch &&
            prefill_q8::ws_tma_i8_device_supported() && prefill_q8::q8_tc_enabled() &&
            prefill_q8::q8_tma_bk64_enabled() && DenseTc::enabled() &&
            prefill_q8::q8_prefill_grp_explicit_mode() != 32 && !prefill_q8::ws_tma_i8_enabled()) {
            ws_tma_b = size_t(36) << 20;
        }
#endif
        const size_t wup_cache_b = cuda_agg_wup_cache_need_bytes();
        b.fixed_overhead_bytes = saturating_add_sz(
            saturating_add_sz(saturating_add_sz(ref_lay.bytes_d_tab, snap_b), ws_tma_b), wup_cache_b);
    }
    return plan_cuda_agg_adaptive_win_outer(b);
}

bool Engine::ensure_cuda_agg_buffers(int max_win_rows, int tail_floats, bool single_window, int max_win_packs,
                                     size_t part_floats, int rr_cap, bool win_outer, bool need_xn_buf,
                                     int64_t dx_cap, bool want_save_snap, bool use_bf16_r, size_t max_evict_bytes) {
    const size_t xq_bytes = Mmq::q8_bytes(max_win_rows, n_embd_);
    const size_t wup_cache_need = cuda_agg_wup_cache_need_bytes();
    const CudaAggVramLayout lay = compute_cuda_agg_vram_layout(
        max_win_rows, n_embd_, tail_floats, n_used_, n_expert_, rr_cap, (size_t) Mmq::kIdsTail, xq_bytes,
        single_window, max_win_packs, part_floats, win_outer, need_xn_buf, use_bf16_r, wup_cache_need);
    if (lay.total_bytes == 0) return false;
    // Always size VA reservation (0 physical VRAM) from static cuda_agg_win_outer_cap_ covering both FP32 and BF16
    // layouts so an early concurrent or BF16 read never permanently truncates cuda_agg_map_.reserved.
    const bool reserve_wo = win_outer || (cuda_agg_win_outer_cap_ > 0);
    const int most_win_wo = std::max({max_win_rows, kCudaAggMaxWindow, reserve_wo ? cuda_agg_win_outer_cap_ : 0, rows_});
    const int most_packs = std::max(
        {max_win_packs, reserve_wo ? (cuda_agg_win_outer_cap_ + 255) / 256 : kCudaAggMaxPacksPerWin, kCudaAggRingSlots});
    const int most_rr_cap = std::max(
        rr_cap, cuda_agg_tab_rr_cap(rows_ * n_used_, reserve_wo, cuda_agg_ring_stage_ > 0 && cuda_agg_direct_quant_ok()));
    const bool most_need_xn = need_xn_buf || (reserve_wo && (int64_t) most_win_wo > dx_cap);
    const CudaAggVramLayout most_lay_wo = compute_cuda_agg_vram_layout(
        most_win_wo, n_embd_, tail_floats, n_used_, n_expert_, most_rr_cap, (size_t) Mmq::kIdsTail,
        Mmq::q8_bytes(most_win_wo, n_embd_), /*single_window=*/false, most_packs, part_floats, reserve_wo, most_need_xn,
        /*use_bf16_r=*/false, reserve_wo ? wup_cache_need : 0u);
    const CudaAggVramLayout most_lay_wo_bf16 = compute_cuda_agg_vram_layout(
        most_win_wo, n_embd_, tail_floats, n_used_, n_expert_, most_rr_cap, (size_t) Mmq::kIdsTail,
        Mmq::q8_bytes(most_win_wo, n_embd_), /*single_window=*/false, most_packs, part_floats, reserve_wo, most_need_xn,
        /*use_bf16_r=*/true, reserve_wo ? wup_cache_need : 0u);
    const int most_win_lo = std::max({max_win_rows, kCudaAggMaxWindow, rows_});
    const CudaAggVramLayout most_lay_lo = compute_cuda_agg_vram_layout(
        most_win_lo, n_embd_, tail_floats, n_used_, n_expert_, rr_cap, (size_t) Mmq::kIdsTail,
        Mmq::q8_bytes(most_win_lo, n_embd_), /*single_window=*/false, kCudaAggRingSlots, part_floats,
        /*win_outer=*/false, /*need_xn_buf=*/false);
    const size_t base_most =
        std::max({lay.total_bytes, most_lay_wo.total_bytes, most_lay_wo_bf16.total_bytes, most_lay_lo.total_bytes});
#if !defined(STRATA_USE_HIP)
    const bool defer_save_opt = cuda_agg_defer_save_enabled();
    const size_t snap_reserve = defer_save_opt ? kCudaAggSaveSnapTotalBytes : 0u;
    const size_t most_bytes = base_most + snap_reserve;
    int alloc_snap_slots = 0;
    if (defer_save_opt && want_save_snap) {
        if (cuda_agg_take(lay.total_bytes + kCudaAggSaveSnapTotalBytes, most_bytes, max_evict_bytes)) {
            alloc_snap_slots = kCudaAggSaveSnapSlots;
        } else if (cuda_agg_take(lay.total_bytes + kCudaAggSaveSnapFallbackBytes,
                                 base_most + kCudaAggSaveSnapFallbackBytes, max_evict_bytes)) {
            alloc_snap_slots = kCudaAggSaveSnapFallbackSlots;
        } else if (!cuda_agg_take(lay.total_bytes, base_most, max_evict_bytes)) {
            return false;
        }
    } else {
        if (!cuda_agg_take(lay.total_bytes, most_bytes, max_evict_bytes)) {
            if (snap_reserve == 0u || !cuda_agg_take(lay.total_bytes, base_most, max_evict_bytes)) {
                return false;
            }
        }
    }
#else
    (void) want_save_snap;
    if (!cuda_agg_take(lay.total_bytes, base_most, max_evict_bytes)) {
        return false;
    }
#endif
    uint8_t* const base = reinterpret_cast<uint8_t*>(static_cast<uintptr_t>(cuda_agg_map_.base));
    cuda_agg_layout_ = lay;
    cuda_agg_r_ = lay.bytes_r > 0 ? reinterpret_cast<float*>(base + lay.off_r) : nullptr;
    cuda_agg_xq_ = base + lay.off_xq;
    cuda_agg_xn_ = lay.bytes_xn > 0 ? reinterpret_cast<float*>(base + lay.off_xn) : nullptr;
    cuda_agg_fo_ = reinterpret_cast<float*>(base + lay.off_fo);
    cuda_agg_tail_ = lay.bytes_tail > 0 ? reinterpret_cast<float*>(base + lay.off_tail) : nullptr;
    cuda_agg_d_ids_ = reinterpret_cast<int32_t*>(base + lay.off_d_ids);
    cuda_agg_d_wts_ = reinterpret_cast<float*>(base + lay.off_d_wts);
    cuda_agg_d_tab_ = base + lay.off_d_tab;
    on_cuda_agg_release();
    cuda_agg_wup_cache_ = lay.bytes_wup_cache > 0 ? static_cast<void*>(base + lay.off_wup_cache) : nullptr;
    cuda_agg_wup_cache_bytes_ = lay.bytes_wup_cache;
#if !defined(STRATA_USE_HIP)
    const bool have_snap = (alloc_snap_slots > 0);
    save_snap_buf_ = have_snap ? (base + lay.total_bytes) : nullptr;
    save_snap_slot_bytes_ = have_snap ? kCudaAggSaveSnapSlotBytes : 0u;
    save_snap_slots_ = alloc_snap_slots;
    save_snap_cur_ = nullptr;
    save_snap_off_ = 0u;
    save_snap_active_ = false;
    save_snap_pending_.clear();
#endif

    const auto release_pin = [&](auto*& ptr) noexcept {
        if (!ptr) return;
        auto it = std::find(host_allocs_.begin(), host_allocs_.end(), static_cast<void*>(ptr));
        if (it != host_allocs_.end()) host_allocs_.erase(it);
        if (cudaFreeHost(ptr) != cudaSuccess) (void) cudaGetLastError();
        ptr = nullptr;
    };
    const auto cleanup_cuda_agg_host_fail = [&]() noexcept {
        (void) cudaGetLastError();
        if (cuda_agg_h_rows_ == 0) {
            release_pin(cuda_agg_h_ids_);
            release_pin(cuda_agg_h_wts_);
        }
        try {
            cuda_agg_give();
        } catch (...) {
            (void) cudaGetLastError();
        }
    };

    try {
        if (cuda_agg_h_rows_ < max_win_rows || !cuda_agg_h_ids_ || !cuda_agg_h_wts_) {
            cuda_agg_h_rows_ = 0;
            release_pin(cuda_agg_h_ids_);
            release_pin(cuda_agg_h_wts_);
            cuda_agg_h_ids_ = static_cast<int32_t*>(
                hmalloc((size_t) max_win_rows * (size_t) n_used_ * sizeof(int32_t), "cuda_agg ids"));
            cuda_agg_h_wts_ = static_cast<float*>(
                hmalloc((size_t) max_win_rows * (size_t) n_used_ * sizeof(float), "cuda_agg wts"));
            cuda_agg_h_rows_ = max_win_rows;
        }
        if (cuda_agg_h_tab_bytes_ < lay.bytes_d_tab || !cuda_agg_h_tab_) {
            cuda_agg_h_tab_bytes_ = 0;
            release_pin(cuda_agg_h_tab_);
            cuda_agg_h_tab_ = static_cast<uint8_t*>(hmalloc(lay.bytes_d_tab, "cuda_agg tab", /*live=*/true));
            cuda_agg_h_tab_bytes_ = lay.bytes_d_tab;
        }
        const auto ensure_ev = [&](void*& e) {
            if (!e) {
                cudaEvent_t ev = nullptr;
                ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "cuda_agg event");
                e = ev;
            }
        };
        for (void*& e : ev_agg_in_) ensure_ev(e);
        for (void*& e : ev_agg_out_) ensure_ev(e);
        for (void*& e : ev_agg_tab_) ensure_ev(e);
#if !defined(STRATA_USE_HIP)
        if (have_snap) {
            if (!save_st_) {
                cudaStream_t s = nullptr;
                ck(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking), "defer save stream");
                save_st_ = s;
            }
            for (void*& e : ev_save_d2d_) ensure_ev(e);
            for (void*& e : ev_save_d2h_) ensure_ev(e);
        }
#endif
        if (cuda_agg_ring_stage_ >= 2) {
            for (void*& e : ev_agg_ring_ready_) ensure_ev(e);
            for (void*& e : ev_agg_ring_free_) ensure_ev(e);
        }
    } catch (const std::exception& ex) {
        cleanup_cuda_agg_host_fail();
        std::fprintf(stderr,
                     "strata-poly: cuda_agg host staging unavailable (%s); falling back to smaller/standard prefill\n",
                     ex.what());
        return false;
    } catch (...) {
        cleanup_cuda_agg_host_fail();
        std::fprintf(stderr,
                     "strata-poly: cuda_agg host staging unavailable (unknown error); falling back to smaller/standard prefill\n");
        return false;
    }
    return true;
}

void Engine::cuda_agg_quantize_pack_xn(const Layer& L, int m, int local_at, int win_tokens) {
    if (has_bf16_xn(m)) {
        if (Mmq::supports_quantize_bf16_slice((int) L.gu_type, n_embd_)) {
            Mmq::quantize_bf16_slice(reinterpret_cast<const uint16_t*>(xn_), nullptr, cuda_agg_xq_,
                                     (int) L.gu_type, n_embd_, n_embd_, m, local_at, win_tokens, st_);
            return;
        }
        flush_bf16_xn();
    }
    Mmq::quantize_slice(xn_, nullptr, cuda_agg_xq_, (int) L.gu_type, n_embd_, n_embd_, m, local_at, win_tokens, st_);
}

void Engine::cuda_agg_copy_pack_xn(float* win_xn, int m, int local_at) {
    flush_bf16_xn();
    ck(cudaMemcpyAsync(win_xn + (size_t) local_at * (size_t) n_embd_, xn_,
                       (size_t) m * (size_t) n_embd_ * sizeof(float), cudaMemcpyDeviceToDevice, cs(st_)),
       "cuda_agg xn copy");
}

void Engine::cuda_agg_run_pack_moe_shared(const Layer& L, int il, int m, int local_at, float* fo0) {
    fo_ = cuda_agg_fo_ + (size_t) local_at * (size_t) n_embd_;
    struct FoAndXnGuard {
        Engine& e;
        float* saved_fo;
        ~FoAndXnGuard() noexcept {
            e.fo_ = saved_fo;
            e.clear_xn_bf16();
        }
    } guard{*this, fo0};
    moe_shared(L, il, m);
}

void Engine::cuda_agg_embed_window(const CudaAggWindow& w, float* r0, size_t part, size_t e_row, size_t r_bytes,
                                   bool win_use_bf16_r, int lead) {
    const auto slot_ptr = [&](int p) -> float* {
        const int lp = p - w.p0;
        if (win_use_bf16_r) {
            return lp < 4
                ? reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(r0) + (size_t) lp * part)
                : reinterpret_cast<float*>(reinterpret_cast<uint16_t*>(cuda_agg_r_) + (size_t) (lp - 4) * part);
        }
        return lp < 2 ? (r0 + (size_t) lp * part) : (cuda_agg_r_ + (size_t) (lp - 2) * part);
    };
    bool win_embed_bcast_ok = cuda_agg_embed_bcast_enabled() &&
                              streams() > 1 && cur_ != nullptr && h_r_ != nullptr && rows_ > 0 &&
                              buf_rows_ >= rows_ && n_embd_ > 0;
    if (win_embed_bcast_ok) {
        for (int p = w.p0; p < w.p1; ++p) {
            const Pack& pk = packs_[(size_t) p];
            const Call& call = calls_[(size_t) pk.first];
            if (pk.n != 1 || call.m != pk.m || pk.m <= 0 || pk.m > rows_) {
                win_embed_bcast_ok = false;
                break;
            }
        }
    }
    if (win_embed_bcast_ok) {
        struct EmbedBcastPipe {
            void* stream = nullptr;
            cudaEvent_t ev[2] = {nullptr, nullptr};
            bool recorded[2] = {false, false};

            explicit EmbedBcastPipe(void* s) : stream(s) {
                for (int i = 0; i < 2; ++i) {
                    if (const cudaError_t e = cudaEventCreateWithFlags(&ev[i], cudaEventDisableTiming);
                        e != cudaSuccess) {
                        cleanup_noexcept();
                        throw std::runtime_error(std::string("embed bcast event: ") + cudaGetErrorString(e));
                    }
                }
            }
            void sync_all_checked() {
                for (int i = 0; i < 2; ++i) {
                    if (recorded[i]) {
                        ck(cudaEventSynchronize(ev[i]), "embed bcast");
                        recorded[i] = false;
                    }
                }
            }
            ~EmbedBcastPipe() { cleanup_noexcept(); }

            EmbedBcastPipe(const EmbedBcastPipe&) = delete;
            EmbedBcastPipe& operator=(const EmbedBcastPipe&) = delete;

        private:
            void cleanup_noexcept() noexcept {
                if ((recorded[0] || recorded[1]) && stream != nullptr) {
                    (void) cudaStreamSynchronize(cs(stream));
                    recorded[0] = false;
                    recorded[1] = false;
                }
                for (int i = 0; i < 2; ++i) {
                    if (ev[i] != nullptr) {
                        (void) cudaEventDestroy(ev[i]);
                        ev[i] = nullptr;
                    }
                }
            }
        } embed_pipe{st_};

        float* const d_tmp_1s = cur_;
        const size_t slot_floats = (size_t) rows_ * e_row;
        for (int p = w.p0; p < w.p1; ++p) {
            const Pack& pk = packs_[(size_t) p];
            const Call& call = calls_[(size_t) pk.first];
            if (call.seq != bound_) hold(call.seq);
            const int slot = (p - w.p0) & 1;
            float* const h_slot = h_r_ + (size_t) slot * slot_floats;
            if (embed_pipe.recorded[slot]) {
                ck(cudaEventSynchronize(embed_pipe.ev[slot]), "embed bcast");
                embed_pipe.recorded[slot] = false;
            }
            embed_rows_single(call.tok, call.pos, call.m, h_slot);
            ck(cudaMemcpyAsync(d_tmp_1s, h_slot, (size_t) pk.m * e_row * sizeof(float),
                               cudaMemcpyHostToDevice, cs(st_)),
               "embed bcast");
            ck(cudaEventRecord(embed_pipe.ev[slot], cs(st_)), "embed bcast");
            embed_pipe.recorded[slot] = true;
            if (win_use_bf16_r) {
                broadcast_streams_f32(d_tmp_1s, gu_, pk.m, n_embd_, streams(), st_);
                agg_bf16_pack_from_f32(gu_, slot_ptr(p), pk.m);
            } else {
                broadcast_streams_f32(d_tmp_1s, slot_ptr(p), pk.m, n_embd_, streams(), st_);
            }
            if (const cudaError_t q = cudaEventQuery(embed_pipe.ev[slot]);
                q != cudaSuccess && q != cudaErrorNotReady) {
                ck(q, "embed bcast");
            }
        }
        embed_pipe.sync_all_checked();
    } else {
        for (int p = w.p0; p < w.p1; ++p) {
            const Pack& pk = packs_[(size_t) p];
            const Call& call = calls_[(size_t) pk.first];
            if (call.seq != bound_) hold(call.seq);
            embed_rows(call.tok, call.pos, call.m, h_r_);
            if (win_use_bf16_r) {
                ck(cudaMemcpyAsync(gu_, h_r_, (size_t) pk.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)), "embed");
                agg_bf16_pack_from_f32(gu_, slot_ptr(p), pk.m);
            } else {
                ck(cudaMemcpyAsync(slot_ptr(p), h_r_, (size_t) pk.m * r_bytes, cudaMemcpyHostToDevice, cs(st_)),
                   "embed");
            }
            sync_st("embed");
        }
    }
    if (bound_ != lead) hold(lead);
}

void Engine::cuda_moe_rows_agg(Layer& L, int il, int win_tokens, bool all_on_card,
                               const std::vector<uint8_t>& pack_on_card, const std::vector<int>& pack_local_at,
                               const std::vector<int>& pack_m_win,
                               const std::function<bool()>& wait_cold_stage, int rr_cap,
                               const CudaAggRingStageHooks* ring_hooks, bool direct_quant) {
    if (prompt_lent_ || work_lent_)
        throw std::logic_error("cuda_moe_rows_agg: prompt buffers lent to expert cache");
    const Clock::time_point t0 = Clock::now();
    ck(cudaEventSynchronize((cudaEvent_t) ev_), "cuda_agg router");
    stats_.route_wait_ms += ms_since(t0);

    const bool pbias = prefill_bias_active(win_tokens);
    if (!all_on_card) {
        const auto route_range = [&](int t_begin, int t_end) {
            const int span = t_end - t_begin;
            if (span <= 0) return;
            const int parts = std::min(workers_->threads(), (span + kStageRows - 1) / kStageRows);
            if (parts <= 0) return;
            if (pbias && prefill_bias_tmp_.size() < (size_t) parts * (size_t) n_expert_)
                prefill_bias_tmp_.resize((size_t) parts * (size_t) n_expert_);
            workers_->run(parts, [&](int p) {
                float* tmp = route_tmp_.data() + (size_t) p * 2 * n_expert_;
                float* bbuf = pbias ? prefill_bias_tmp_.data() + (size_t) p * n_expert_ : nullptr;
                const int end = t_begin + (int) ((int64_t) span * (p + 1) / parts);
                for (int t = t_begin + (int) ((int64_t) span * p / parts); t < end; ++t) {
                    const float* sc = cuda_agg_h_rl_ + (size_t) t * n_expert_;
                    const int32_t tok = tok_ ? tok_[t] : -1;
                    int32_t* id = cuda_agg_h_ids_ + (size_t) t * n_used_;
                    float* wt = cuda_agg_h_wts_ + (size_t) t * n_used_;
                    if (pbias) route_prefill_cached(L, il, sc, tok, opt_.prefill_cache_bias, id, wt, tmp, bbuf);
                    else route(il, sc, tok, id, wt, tmp);
                }
            });
        };
        for (size_t j = 0; j < pack_on_card.size(); ++j) {
            if (!pack_on_card[j]) route_range(pack_local_at[j], pack_local_at[j] + pack_m_win[j]);
        }
    }

    const float pf_skip = !block_pass_ ? effective_prefill_skip_weight(pbias) : 0.f;
    if (pf_skip > 0.f && !all_cached()) {
        const int64_t prefill_pruned =
            prune_prefill_tail_cold(L, il, win_tokens, cuda_agg_h_ids_, cuda_agg_h_wts_, pf_skip);
        stats_.tail_experts += prefill_pruned;
    }

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool par_scatter_ok = cuda_detail::cuda_autotune_enabled();
#else
    const bool par_scatter_ok = hip_detail::hip_autotune_enabled();
#endif
    const CudaAggRouteScatterCounts scatter_cnt = cuda_agg_route_scatter(
        win_tokens, n_used_, n_expert_, cuda_agg_h_ids_, cuda_agg_h_wts_,
        L.slot.size() >= (size_t) n_expert_ ? L.slot.data() : nullptr,
        L.h_s_down.size() >= (size_t) n_expert_ ? L.h_s_down.data() : nullptr,
        count_, agg_exp_off_, agg_exp_cnt_, agg_row_tok_, agg_row_w_,
        workers_.get(), par_scatter_ok);
    const int rg_all = scatter_cnt.rg_all;
    const int rc_all = scatter_cnt.rc_all;
    const size_t use_base = (size_t) il * (size_t) n_expert_;
    for (int e = 0; e < n_expert_; ++e) {
        const int32_t c = count_[(size_t) e];
        if (c == 0) continue;
        use_[use_base + (size_t) e] += c;
        if (pool_) prompt_use_[use_base + (size_t) e] += static_cast<float>(c);
    }
    if (pool_ && il == first_moe_layer()) prompt_rows_ += win_tokens;
    stats_.batch_cached += rc_all;
    stats_.batch_staged += rg_all - rc_all;

    const float limit = clamp_exp_[(size_t) il];
    const int gt = (int) L.gu_type;
    const int dt = (int) L.d_type;
    const int64_t ff = n_ff_exp_;
    const int64_t ff2 = 2 * ff;
    const bool dt_i8 = Mmq::int8(dt, ff);
    const bool guard = half_sum_guard_ && Mmq::half_sums(dt);
    const bool nvfp4_fuse_on = nvfp4_swiglu_fuse_enabled();
    const bool nvfp4_down = nvfp4_fuse_on && !guard && Mmq::nvfp4(dt, ff);
    const bool use_nvfp4_scatter =
        nvfp4_down_scatter_eligible(nvfp4_down_scatter_enabled(), Mmq::nvfp4(dt, ff), n_embd_, ff, 1);
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const int ut = (int) L.u_type;
    const bool gt_i8 = Mmq::int8(gt, n_embd_);
    const bool iq3s_tc_on =
        moe_iq3s_tc::enabled() && moe_iq3s_tc::device_supported() && cudaPeekAtLastError() == cudaSuccess;
    const bool kquant_tc_on =
        moe_kquant_tc::enabled() && moe_kquant_tc::device_supported() && cudaPeekAtLastError() == cudaSuccess;
    const bool kquant_tc_ext_on = kquant_tc_on && moe_kquant_tc::ext_enabled();
    const bool iq2_tc_on =
        moe_iq2_tc::enabled() && moe_iq2_tc::device_supported() && cudaPeekAtLastError() == cudaSuccess;
    const bool q6k_q80_tc_on =
        moe_q6k_q80_tc::enabled() && moe_q6k_q80_tc::device_supported() && cudaPeekAtLastError() == cudaSuccess;
    const bool q80_tc_on =
        q6k_q80_tc_on && moe_q6k_q80_tc::device_supported_q8_0() && cudaPeekAtLastError() == cudaSuccess;
    const size_t exp_gu = (n_embd_ > 0 && ff > 0 && (n_embd_ % 256) == 0)
                              ? (size_t) ff * (size_t) (n_embd_ / 256) * 110u
                              : 0u;
    const size_t exp_dn = (n_embd_ > 0 && ff > 0 && (ff % 256) == 0)
                              ? (size_t) n_embd_ * (size_t) (ff / 256) * 110u
                              : 0u;
    const size_t exp_gu_kquant =
        (n_embd_ > 0 && ff > 0 && (n_embd_ % 256) == 0 &&
         ((gt == 12 && ut == 12) || (gt == 13 && ut == 13) || (kquant_tc_ext_on && gt == 23 && ut == 23)))
            ? (size_t) ff * (size_t) (n_embd_ / 256) * (gt == 12 ? 144u : (gt == 13 ? 176u : 136u))
            : 0u;
    const size_t exp_dn_kquant =
        (n_embd_ > 0 && ff > 0 && (ff % 256) == 0 && (dt == 13 || dt == 14 || (kquant_tc_ext_on && (dt == 12 || dt == 23))))
            ? (size_t) n_embd_ * (size_t) (ff / 256) * (dt == 12 ? 144u : (dt == 13 ? 176u : (dt == 14 ? 210u : 136u)))
            : 0u;
    const size_t exp_gu_iq2 = (n_embd_ > 0 && ff > 0 && (n_embd_ % 256) == 0 &&
                               ((gt == 17 && ut == 17) || (gt == 22 && ut == 22) || (gt == 18 && ut == 18)))
                                  ? (size_t) ff * (size_t) (n_embd_ / 256) * (gt == 17 ? 74u : (gt == 22 ? 82u : 98u))
                                  : 0u;
    const size_t exp_dn_iq2 = (n_embd_ > 0 && ff > 0 && (ff % 256) == 0 && (dt == 17 || dt == 18 || dt == 22))
                                  ? (size_t) n_embd_ * (size_t) (ff / 256) * (dt == 17 ? 74u : (dt == 18 ? 98u : 82u))
                                  : 0u;
    const size_t exp_gu_q6k_q80 =
        (n_embd_ > 0 && ff > 0 && (n_embd_ % 256) == 0 &&
         ((gt == 14 && ut == 14) || (q80_tc_on && gt == 8 && ut == 8)))
            ? (size_t) ff * (size_t) (n_embd_ / 256) * (gt == 14 ? 210u : 272u)
            : 0u;
    const size_t exp_dn_q6k_q80 = (n_embd_ > 0 && ff > 0 && (ff % 256) == 0 && q80_tc_on && dt == 8)
                                      ? (size_t) n_embd_ * (size_t) (ff / 256) * 272u
                                      : 0u;
    // Matches Engine::scratch() / layout_prompt_buffers(): gu_ holds (cap_rows * n_used_ * 2 * n_ff_exp_) floats
    // unless custom_moe_in_head() sets rr_buf = 0.
    const size_t gu_cap_rows = prompt_lends_ ? (size_t) std::max(0, prompt_cap_rows_)
                                             : (size_t) std::max(0, rows_);
    const size_t scratch_cap_bytes =
        (gu_ != nullptr && !custom_moe_in_head() && gu_cap_rows > 0 && n_used_ > 0 && ff2 > 0)
            ? gu_cap_rows * (size_t) n_used_ * (size_t) ff2 * sizeof(float)
            : 0u;
#endif
    if (!use_nvfp4_scatter && (int) agg_tok_mark_.size() < win_tokens) {
        agg_tok_mark_.assign((size_t) win_tokens, 0u);
        agg_tok_pos_.assign((size_t) win_tokens, 0);
        agg_tok_epoch_ = 0u;
    }
    const size_t gu2 = L.gu2(), step = L.gu_step, tab_slot_bytes = cuda_agg_layout_.tab_slot_bytes;
    const ExpertScales es = expert_scales(L, nullptr);
    const bool need_ex = (es.gate != nullptr || es.up != nullptr);
    const size_t gu_cap_rows_all = prompt_lends_ ? (size_t) std::max(0, prompt_cap_rows_) : (size_t) std::max(0, rows_);
    const size_t dx_cap_bytes = (!custom_moe_in_head() && dx_ && gu_cap_rows_all > 0 && n_used_ > 0 && n_embd_ > 0)
                                    ? gu_cap_rows_all * (size_t) n_used_ * (size_t) n_embd_ * sizeof(float)
                                    : 0u;
    const int tab_rr_cap = cuda_agg_max_rr_cap_for_tab_slot(tab_slot_bytes, n_expert_, win_tokens, (size_t) Mmq::kIdsTail);
    const auto q8_ff = [&](int r) noexcept { return Mmq::q8_bytes(r, ff); };
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const bool tc_common_ok = !guard && dt_i8 && (n_embd_ % 256) == 0 && (ff % 256) == 0 &&
                              gu_ && ((uintptr_t) gu_ & 3u) == 0 && win_tokens > 0;
    const bool iq3s_gu_layer_ok = iq3s_tc_on && tc_common_ok && !L.mixed() && !need_ex && gt_i8 && gt == 21 &&
                                  ut == 21 && L.gu_bytes == exp_gu && L.u_bytes == exp_gu && (L.gu_bytes & 15u) == 0 &&
                                  cuda_agg_xq_ && ((uintptr_t) cuda_agg_xq_ & 15u) == 0;
    const bool iq3s_dn_layer_ok =
        iq3s_tc_on && tc_common_ok && !L.mixed() && dt == 21 && L.d_bytes == exp_dn && (L.d_bytes & 15u) == 0;
    const bool kquant_gu_layer_ok = kquant_tc_on && tc_common_ok && !L.mixed() && !need_ex && !gelu_ &&
                                    !(situ_beta_ > 0.f) && !L.ungated && !L.sqrelu && gt_i8 &&
                                    ((gt == 12 && ut == 12) || (gt == 13 && ut == 13) ||
                                     (kquant_tc_ext_on && gt == 23 && ut == 23)) &&
                                    exp_gu_kquant > 0 && L.gu_bytes == exp_gu_kquant && L.u_bytes == exp_gu_kquant &&
                                    (L.gu_bytes & 15u) == 0 && cuda_agg_xq_ && ((uintptr_t) cuda_agg_xq_ & 15u) == 0;
    const bool kquant_dn_layer_ok = kquant_tc_on && tc_common_ok &&
                                    (dt == 13 || dt == 14 || (kquant_tc_ext_on && (dt == 12 || dt == 23))) && exp_dn_kquant > 0 &&
                                    L.d_bytes == exp_dn_kquant && (L.d_bytes & 15u) == 0;
    const bool iq2_gu_layer_ok = iq2_tc_on && tc_common_ok && !L.mixed() && !need_ex && !gelu_ &&
                                 !(situ_beta_ > 0.f) && !L.ungated && !L.sqrelu && gt_i8 &&
                                 ((gt == 17 && ut == 17) || (gt == 22 && ut == 22) || (gt == 18 && ut == 18)) && exp_gu_iq2 > 0 &&
                                 L.gu_bytes == exp_gu_iq2 && L.u_bytes == exp_gu_iq2 &&
                                 (L.gu_bytes & 15u) == 0 && cuda_agg_xq_ && ((uintptr_t) cuda_agg_xq_ & 15u) == 0;
    const bool iq2_dn_layer_ok = iq2_tc_on && tc_common_ok && (dt == 17 || dt == 18 || dt == 22) && exp_dn_iq2 > 0 &&
                                 L.d_bytes == exp_dn_iq2 && (L.d_bytes & 15u) == 0;
    const bool q6k_q80_gu_layer_ok = q6k_q80_tc_on && tc_common_ok && !L.mixed() && !need_ex && !gelu_ &&
                                     !(situ_beta_ > 0.f) && !L.ungated && !L.sqrelu && gt_i8 &&
                                     ((gt == 14 && ut == 14) || (q80_tc_on && gt == 8 && ut == 8)) &&
                                     exp_gu_q6k_q80 > 0 && L.gu_bytes == exp_gu_q6k_q80 &&
                                     L.u_bytes == exp_gu_q6k_q80 && (L.gu_bytes & 15u) == 0 &&
                                     cuda_agg_xq_ && ((uintptr_t) cuda_agg_xq_ & 15u) == 0;
    const bool q6k_q80_dn_layer_ok = q80_tc_on && tc_common_ok && dt == 8 && exp_dn_q6k_q80 > 0 &&
                                     L.d_bytes == exp_dn_q6k_q80 && (L.d_bytes & 15u) == 0;
    const bool fo_scatter_ok = win_tokens > 0 && cuda_agg_fo_ && ((uintptr_t) cuda_agg_fo_ & 3u) == 0;
    const bool tc_dx_alias_layer_ok =
        direct_quant && dx_cap_bytes > 0 && ((uintptr_t) dx_ & 15u) == 0 && fo_scatter_ok && !use_nvfp4_scatter &&
        (iq3s_gu_layer_ok || kquant_gu_layer_ok || iq2_gu_layer_ok || q6k_q80_gu_layer_ok) &&
        (iq3s_dn_layer_ok || kquant_dn_layer_ok || iq2_dn_layer_ok || q6k_q80_dn_layer_ok);
    static_assert(sizeof(moe_kquant_tc::GroupDesc) == sizeof(moe_iq3s_tc::GroupDesc) &&
                  sizeof(moe_iq2_tc::GroupDesc) == sizeof(moe_iq3s_tc::GroupDesc) &&
                  sizeof(moe_q6k_q80_tc::GroupDesc) == sizeof(moe_iq3s_tc::GroupDesc),
                  "GroupDesc size mismatch between moe_q6k_q80_tc, moe_iq2_tc, moe_kquant_tc, and moe_iq3s_tc");
    const int tc_dx_rr_cap =
        tc_dx_alias_layer_ok
            ? std::min({kCudaAggDxAliasRrCapMax, cuda_agg_max_hq_rows_fit(dx_cap_bytes, kCudaAggDxAliasRrCapMax, q8_ff),
                        cuda_agg_tc_max_rr_cap(n_expert_, scratch_cap_bytes, sizeof(moe_kquant_tc::GroupDesc)), tab_rr_cap})
            : 0;
    const bool nvfp4_dx_alias_layer_ok =
        direct_quant && dx_cap_bytes > 0 && scratch_cap_bytes > 0 && ((uintptr_t) dx_ & 15u) == 0 &&
        ((uintptr_t) gu_ & 15u) == 0 && use_nvfp4_scatter && Mmq::nvfp4(gt, n_embd_) &&
        nvfp4_swiglu_fuse_eligible(nvfp4_fuse_on, nvfp4_down, n_ff_exp_, 1, gelu_, situ_beta_) && ff2 > 0;
    const int nvfp4_dx_gu_cap =
        nvfp4_dx_alias_layer_ok
            ? (int) std::min<size_t>(dx_cap_bytes / ((size_t) ff2 * sizeof(float)), (size_t) kCudaAggDxAliasRrCapMax)
            : 0;
    const int nvfp4_dx_rr_cap =
        nvfp4_dx_alias_layer_ok
            ? std::min({nvfp4_dx_gu_cap, cuda_agg_max_hq_rows_fit(scratch_cap_bytes, nvfp4_dx_gu_cap, q8_ff), tab_rr_cap})
            : 0;
    const auto q64_ff = [&](int r) noexcept { return nvfp4_ada::q64_xq_bytes(r, ff); };
    const bool nvfp4_ada_q64_agg_layer_ok =
        direct_quant && nvfp4_ada::active() && use_nvfp4_scatter && Mmq::nvfp4(gt, n_embd_) && Mmq::nvfp4(dt, ff) &&
        !L.mixed() && !gelu_ && !(situ_beta_ > 0.f) && !L.ungated && !L.sqrelu && L.gu_bytes == L.u_bytes &&
        n_embd_ >= 256 && (n_embd_ % 256) == 0 && ff >= 256 && (ff % 256) == 0 &&
        nvfp4_swiglu_fuse_eligible(nvfp4_fuse_on, nvfp4_down, n_ff_exp_, 1, gelu_, situ_beta_) && dx_cap_bytes > 0 &&
        ((uintptr_t) dx_ & 15u) == 0 && cuda_agg_xq_ != nullptr && ((uintptr_t) cuda_agg_xq_ & 15u) == 0 &&
        fo_scatter_ok;
    const int tab_rr_cap_q64 = nvfp4_ada_q64_agg_layer_ok
                                   ? cuda_agg_max_rr_cap_for_tab_slot_q64(tab_slot_bytes, n_expert_,
                                                                          (size_t) Mmq::kIdsTail, need_ex)
                                   : 0;
    const int nvfp4_q64_rr_cap =
        nvfp4_ada_q64_agg_layer_ok
            ? std::min({kCudaAggDxAliasRrCapMax, cuda_agg_max_hq_rows_fit(dx_cap_bytes, kCudaAggDxAliasRrCapMax, q64_ff),
                        tab_rr_cap_q64})
            : 0;
#else
    (void) direct_quant; (void) dx_cap_bytes; (void) tab_rr_cap; (void) q8_ff;
    constexpr bool tc_dx_alias_layer_ok = false, nvfp4_dx_alias_layer_ok = false, nvfp4_ada_q64_agg_layer_ok = false;
    constexpr int tc_dx_rr_cap = 0, nvfp4_dx_rr_cap = 0, nvfp4_q64_rr_cap = 0;
#endif

    const auto run_subbatches = [&](const std::vector<CudaAggSubbatch>& sbs, bool is_cached,
                                    const uint8_t* stage_gu, const uint8_t* stage_dn,
                                    size_t stage_gu_step, size_t stage_dn_step, int alias_mode) {
        float* const agg_gu_buf = (alias_mode == 2) ? dx_ : gu_;
        uint8_t* const agg_hq_buf =
            (alias_mode == 1 || alias_mode == 3)
                ? reinterpret_cast<uint8_t*>(dx_)
                : ((alias_mode == 2) ? reinterpret_cast<uint8_t*>(gu_) : static_cast<uint8_t*>(mq2_));
        const int32_t* const gu_ids = (alias_mode == 2) ? nullptr : iota_;
        for (const CudaAggSubbatch& sb : sbs) {
            const int m_sub = (int) sb.slices.size();
            const int sub_rows = sb.total_rows;
            const int most_sub = sb.max_rows;
            if (m_sub <= 0 || sub_rows <= 0) continue;

            const int tab_slot = cuda_agg_tab_seq_ % kCudaAggTabSlots;
            if (cuda_agg_tab_seq_ >= kCudaAggTabSlots) {
                ck(cudaEventSynchronize((cudaEvent_t) ev_agg_tab_[tab_slot]), "cuda_agg tab");
            }
            ++cuda_agg_tab_seq_;

            const uint8_t* w_gu = nullptr;
            const uint8_t* w_dn = nullptr;
            bool gu_at_ok = false;
            bool dn_at_ok = false;
            if (is_cached) {
                const uint8_t* slot0 = nullptr;
                const bool ok = cuda_agg_cached_slots_aligned16(
                    sb.slices, gu2, [&](const CudaAggExpertSlice& sl) { return L.slot[(size_t) sl.expert_id]; }, slot0);
                gu_at_ok = dn_at_ok = ok;
                w_gu = slot0;
                w_dn = slot0 ? (slot0 + gu2) : nullptr;
            } else {
                w_gu = stage_gu;
                w_dn = stage_dn;
                gu_at_ok = (w_gu != nullptr) && (((uintptr_t) w_gu % 16) == 0) && ((stage_gu_step % 16) == 0);
                dn_at_ok = (w_dn != nullptr) && (((uintptr_t) w_dn % 16) == 0) && ((stage_dn_step % 16) == 0);
            }

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            if ((alias_mode == 1 || alias_mode == 3) && cudaPeekAtLastError() != cudaSuccess)
                ck(cudaGetLastError(), "cuda_moe_rows_agg");
            const bool hq_a16 = agg_hq_buf != nullptr && ((uintptr_t) agg_hq_buf & 15u) == 0;
            const bool tc_grid_ok = ((size_t) m_sub + (size_t) (sub_rows / 64)) <= 65535u;
            const bool cuda_ok = (cudaPeekAtLastError() == cudaSuccess);
            const bool gu_step_eq = (is_cached ? (gu2 == 2 * L.gu_bytes) : (stage_gu_step == 2 * L.gu_bytes));
            const bool dn_ptr_a16 =
                is_cached ? ((gu2 & 15u) == 0 && ((uintptr_t) w_gu & 15u) == 0) : (((uintptr_t) w_dn & 15u) == 0);
            const size_t iq3s_need_scratch =
                iq3s_tc_on ? moe_iq3s_tc::required_scratch_bytes(m_sub, sub_rows) : 0u;
            const bool iq3s_gu_sub_ok = iq3s_gu_layer_ok && tc_grid_ok && gu_at_ok && gu_step_eq && hq_a16 &&
                                        scratch_cap_bytes >= iq3s_need_scratch && ((uintptr_t) w_gu & 15u) == 0 && cuda_ok;
            const bool iq3s_dn_sub_ok = iq3s_dn_layer_ok && tc_grid_ok && dn_at_ok && dn_ptr_a16 && hq_a16 &&
                                        scratch_cap_bytes >= iq3s_need_scratch && cuda_ok;
            const bool sub_use_iq3s_scatter = !use_nvfp4_scatter && iq3s_dn_sub_ok && fo_scatter_ok;
            const size_t q6k_q80_need_scratch =
                q6k_q80_tc_on ? moe_q6k_q80_tc::required_scratch_bytes(m_sub, sub_rows) : 0u;
            const bool q6k_q80_gu_sub_ok = q6k_q80_gu_layer_ok && tc_grid_ok && gu_at_ok && gu_step_eq && hq_a16 &&
                                           scratch_cap_bytes >= q6k_q80_need_scratch && ((uintptr_t) w_gu & 15u) == 0 && cuda_ok;
            const bool q6k_q80_dn_sub_ok = q6k_q80_dn_layer_ok && tc_grid_ok && dn_at_ok && dn_ptr_a16 && hq_a16 &&
                                           scratch_cap_bytes >= q6k_q80_need_scratch && cuda_ok;
            const size_t kquant_need_scratch =
                kquant_tc_on ? moe_kquant_tc::required_scratch_bytes(m_sub, sub_rows) : 0u;
            const bool kquant_gu_sub_ok = kquant_gu_layer_ok && tc_grid_ok && gu_at_ok && gu_step_eq && hq_a16 &&
                                          scratch_cap_bytes >= kquant_need_scratch && ((uintptr_t) w_gu & 15u) == 0 && cuda_ok;
            const bool kquant_dn_sub_ok = kquant_dn_layer_ok && tc_grid_ok && dn_at_ok && dn_ptr_a16 && hq_a16 &&
                                          scratch_cap_bytes >= kquant_need_scratch && cuda_ok;
            const bool sub_use_kquant_scatter = !use_nvfp4_scatter && !sub_use_iq3s_scatter &&
                                                kquant_dn_sub_ok && fo_scatter_ok;
            const size_t iq2_need_scratch =
                iq2_tc_on ? moe_iq2_tc::required_scratch_bytes(m_sub, sub_rows) : 0u;
            const bool iq2_gu_sub_ok = iq2_gu_layer_ok && tc_grid_ok && gu_at_ok && gu_step_eq && hq_a16 &&
                                       scratch_cap_bytes >= iq2_need_scratch && ((uintptr_t) w_gu & 15u) == 0 && cuda_ok;
            const bool iq2_dn_sub_ok = iq2_dn_layer_ok && tc_grid_ok && dn_at_ok && dn_ptr_a16 && hq_a16 &&
                                       scratch_cap_bytes >= iq2_need_scratch && cuda_ok;
            const bool sub_use_iq2_scatter = !use_nvfp4_scatter && !sub_use_iq3s_scatter &&
                                             !sub_use_kquant_scatter &&
                                             iq2_dn_sub_ok && fo_scatter_ok;
            const bool sub_use_q6k_q80_scatter = !use_nvfp4_scatter && !sub_use_iq3s_scatter &&
                                                 !sub_use_kquant_scatter && !sub_use_iq2_scatter &&
                                                 q6k_q80_dn_sub_ok && fo_scatter_ok;
            int n_tiles_q64 = 0;
            if (alias_mode == 3 && nvfp4_ada_q64_agg_layer_ok) {
                for (int j = 0; j < m_sub; ++j) n_tiles_q64 += (sb.slices[(size_t) j].len + 63) / 64;
            }
            const bool nvfp4_q64_sub_ok =
                alias_mode == 3 && nvfp4_ada_q64_agg_layer_ok && gu_at_ok && dn_at_ok && gu_step_eq && dn_ptr_a16 &&
                hq_a16 && ((uintptr_t) w_gu & 15u) == 0 && m_sub <= 65535 && n_tiles_q64 > 0 && n_tiles_q64 <= 65535 &&
                dx_cap_bytes >= nvfp4_ada::q64_xq_bytes(sub_rows, ff) &&
                cuda_agg_q64_tab_slot_needed_bytes(sub_rows, m_sub, n_tiles_q64, (size_t) Mmq::kIdsTail, need_ex) <=
                    tab_slot_bytes &&
                cuda_ok;
#else
            constexpr bool sub_use_iq3s_scatter = false;
            constexpr bool sub_use_kquant_scatter = false;
            constexpr bool sub_use_iq2_scatter = false;
            constexpr bool sub_use_q6k_q80_scatter = false;
            constexpr bool nvfp4_q64_sub_ok = false;
            constexpr int n_tiles_q64 = 0;
#endif
            const bool sub_use_scatter = use_nvfp4_scatter || sub_use_iq3s_scatter || sub_use_kquant_scatter ||
                                         sub_use_iq2_scatter || sub_use_q6k_q80_scatter;

            uint8_t* const h_base = cuda_agg_h_tab_ + (size_t) tab_slot * tab_slot_bytes;
            uint8_t* const d_base = cuda_agg_d_tab_ + (size_t) tab_slot * tab_slot_bytes;
            size_t pos = 0;
            const auto slot_off = [&](size_t bytes) -> size_t {
                pos = cuda_agg_align_up(pos, 16u);
                const size_t off = pos;
                pos += std::max<size_t>(1, bytes);
                if (pos > tab_slot_bytes) throw std::logic_error("cuda_moe_rows_agg: tab slot overflow");
                return off;
            };

            const size_t o_tok = slot_off(((size_t) sub_rows + (size_t) Mmq::kIdsTail) * sizeof(int32_t));
            int32_t* const h_sub_tok = reinterpret_cast<int32_t*>(h_base + o_tok);
            int32_t* const d_sub_tok = reinterpret_cast<int32_t*>(d_base + o_tok);
            const size_t o_bnd = slot_off(((size_t) m_sub + 1) * sizeof(int32_t));
            int32_t* const h_sub_bounds = reinterpret_cast<int32_t*>(h_base + o_bnd);
            int32_t* const d_sub_bounds = reinterpret_cast<int32_t*>(d_base + o_bnd);
            int64_t *h_sub_at_gu = nullptr, *d_sub_at_gu = nullptr;
            if (gu_at_ok) {
                const size_t o = slot_off((size_t) m_sub * sizeof(int64_t));
                h_sub_at_gu = reinterpret_cast<int64_t*>(h_base + o);
                d_sub_at_gu = reinterpret_cast<int64_t*>(d_base + o);
            }
            int64_t *h_sub_at_dn = nullptr, *d_sub_at_dn = nullptr;
            if (dn_at_ok) {
                const size_t o = slot_off((size_t) m_sub * sizeof(int64_t));
                h_sub_at_dn = reinterpret_cast<int64_t*>(h_base + o);
                d_sub_at_dn = reinterpret_cast<int64_t*>(d_base + o);
            }
            int32_t *h_sub_ex = nullptr, *d_sub_ex = nullptr;
            if (need_ex) {
                const size_t o = slot_off((size_t) sub_rows * sizeof(int32_t));
                h_sub_ex = reinterpret_cast<int32_t*>(h_base + o);
                d_sub_ex = reinterpret_cast<int32_t*>(d_base + o);
            }

            float* d_sub_w = nullptr;
            uint32_t* d_sub_tiles = nullptr;
            int32_t* d_sub_ntiles = nullptr;
            float* d_sub_gs = nullptr;
            float* d_sub_us = nullptr;
            int32_t* d_tok_ids = nullptr;
            int32_t* d_tok_off = nullptr;
            int32_t* d_gather_row = nullptr;
            float* d_gather_w = nullptr;
            int sub_n_tok = 0;

            if (sub_use_scatter) {
                const size_t o_w = slot_off((size_t) sub_rows * sizeof(float));
                float* const h_sub_w = reinterpret_cast<float*>(h_base + o_w);
                d_sub_w = reinterpret_cast<float*>(d_base + o_w);

                int row = 0;
                for (int j = 0; j < m_sub; ++j) {
                    const CudaAggExpertSlice& sl = sb.slices[(size_t) j];
                    h_sub_bounds[j] = row;
                    if (is_cached) {
                        const uint8_t* p = L.slot[(size_t) sl.expert_id];
                        if (gu_at_ok) h_sub_at_gu[j] = (int64_t) ((uintptr_t) p - (uintptr_t) w_gu);
                        if (dn_at_ok) h_sub_at_dn[j] = (int64_t) ((uintptr_t) p - (uintptr_t) w_gu);
                    } else {
                        if (gu_at_ok) h_sub_at_gu[j] = (int64_t) ((size_t) sl.aux_idx * stage_gu_step);
                        if (dn_at_ok) h_sub_at_dn[j] = (int64_t) ((size_t) sl.aux_idx * stage_dn_step);
                    }
                    const int off = agg_exp_off_[(size_t) sl.expert_id] + sl.row_offset;
                    if (!need_ex) {
                        if (sl.len > 0) {
                            std::memcpy(h_sub_tok + row, agg_row_tok_.data() + (size_t) off,
                                        (size_t) sl.len * sizeof(int32_t));
                            std::memcpy(h_sub_w + row, agg_row_w_.data() + (size_t) off,
                                        (size_t) sl.len * sizeof(float));
                            row += sl.len;
                        }
                    } else {
                        for (int k = 0; k < sl.len; ++k) {
                            h_sub_tok[row] = agg_row_tok_[(size_t) (off + k)];
                            h_sub_w[row] = agg_row_w_[(size_t) (off + k)];
                            h_sub_ex[row] = sl.expert_id;
                            ++row;
                        }
                    }
                }
                h_sub_bounds[m_sub] = row;
                std::fill(h_sub_tok + row, h_sub_tok + row + Mmq::kIdsTail, 0);

                if (nvfp4_q64_sub_ok) {
                    const size_t o_tiles = slot_off((size_t) n_tiles_q64 * sizeof(uint32_t));
                    uint32_t* const h_sub_tiles = reinterpret_cast<uint32_t*>(h_base + o_tiles);
                    d_sub_tiles = reinterpret_cast<uint32_t*>(d_base + o_tiles);
                    const size_t o_ntiles = slot_off(sizeof(int32_t));
                    int32_t* const h_sub_ntiles = reinterpret_cast<int32_t*>(h_base + o_ntiles);
                    d_sub_ntiles = reinterpret_cast<int32_t*>(d_base + o_ntiles);
                    int ti_out = 0;
                    for (int j = 0; j < m_sub; ++j) {
                        const int nt = (sb.slices[(size_t) j].len + 63) / 64;
                        for (int ti = 0; ti < nt; ++ti) {
                            h_sub_tiles[ti_out++] = (static_cast<uint32_t>(j) << 16) | static_cast<uint32_t>(ti);
                        }
                    }
                    h_sub_ntiles[0] = n_tiles_q64;
                    if (need_ex) {
                        if (!L.h_s_gate.empty()) {
                            const size_t o_gs = slot_off((size_t) m_sub * sizeof(float));
                            float* const h_sub_gs = reinterpret_cast<float*>(h_base + o_gs);
                            d_sub_gs = reinterpret_cast<float*>(d_base + o_gs);
                            for (int j = 0; j < m_sub; ++j)
                                h_sub_gs[j] = L.h_s_gate[(size_t) sb.slices[(size_t) j].expert_id];
                        }
                        if (!L.h_s_up.empty()) {
                            const size_t o_us = slot_off((size_t) m_sub * sizeof(float));
                            float* const h_sub_us = reinterpret_cast<float*>(h_base + o_us);
                            d_sub_us = reinterpret_cast<float*>(d_base + o_us);
                            for (int j = 0; j < m_sub; ++j)
                                h_sub_us[j] = L.h_s_up[(size_t) sb.slices[(size_t) j].expert_id];
                        }
                    }
                }
            } else {
                ++agg_tok_epoch_;
                if (agg_tok_epoch_ == 0u) {
                    std::fill(agg_tok_mark_.begin(), agg_tok_mark_.end(), 0u);
                    agg_tok_epoch_ = 1u;
                }
                const uint32_t epoch = agg_tok_epoch_;
                agg_csr_tok_.clear();
                agg_csr_cnt_.clear();

                int row = 0;
                for (int j = 0; j < m_sub; ++j) {
                    const CudaAggExpertSlice& sl = sb.slices[(size_t) j];
                    h_sub_bounds[j] = row;
                    if (is_cached) {
                        const uint8_t* p = L.slot[(size_t) sl.expert_id];
                        if (gu_at_ok) h_sub_at_gu[j] = (int64_t) ((uintptr_t) p - (uintptr_t) w_gu);
                        if (dn_at_ok) h_sub_at_dn[j] = (int64_t) ((uintptr_t) p - (uintptr_t) w_gu);
                    } else {
                        if (gu_at_ok) h_sub_at_gu[j] = (int64_t) ((size_t) sl.aux_idx * stage_gu_step);
                        if (dn_at_ok) h_sub_at_dn[j] = (int64_t) ((size_t) sl.aux_idx * stage_dn_step);
                    }
                    const int off = agg_exp_off_[(size_t) sl.expert_id] + sl.row_offset;
                    for (int k = 0; k < sl.len; ++k) {
                        const int32_t t = agg_row_tok_[(size_t) (off + k)];
                        h_sub_tok[row] = t;
                        if (need_ex) h_sub_ex[row] = sl.expert_id;
                        if (agg_tok_mark_[(size_t) t] != epoch) {
                            agg_tok_mark_[(size_t) t] = epoch;
                            agg_tok_pos_[(size_t) t] = sub_n_tok;
                            agg_csr_tok_.push_back(t);
                            agg_csr_cnt_.push_back(1);
                            ++sub_n_tok;
                        } else {
                            ++agg_csr_cnt_[(size_t) agg_tok_pos_[(size_t) t]];
                        }
                        ++row;
                    }
                }
                h_sub_bounds[m_sub] = row;
                std::fill(h_sub_tok + row, h_sub_tok + row + Mmq::kIdsTail, 0);

                const size_t o_tids = slot_off((size_t) sub_n_tok * sizeof(int32_t));
                int32_t* const h_tok_ids = reinterpret_cast<int32_t*>(h_base + o_tids);
                d_tok_ids = reinterpret_cast<int32_t*>(d_base + o_tids);
                const size_t o_toff = slot_off(((size_t) sub_n_tok + 1) * sizeof(int32_t));
                int32_t* const h_tok_off = reinterpret_cast<int32_t*>(h_base + o_toff);
                d_tok_off = reinterpret_cast<int32_t*>(d_base + o_toff);
                const size_t o_grow = slot_off((size_t) sub_rows * sizeof(int32_t));
                int32_t* const h_gather_row = reinterpret_cast<int32_t*>(h_base + o_grow);
                d_gather_row = reinterpret_cast<int32_t*>(d_base + o_grow);
                const size_t o_gw = slot_off((size_t) sub_rows * sizeof(float));
                float* const h_gather_w = reinterpret_cast<float*>(h_base + o_gw);
                d_gather_w = reinterpret_cast<float*>(d_base + o_gw);

                agg_csr_cur_.resize((size_t) sub_n_tok);
                int csr_off = 0;
                for (int i = 0; i < sub_n_tok; ++i) {
                    h_tok_ids[i] = agg_csr_tok_[(size_t) i];
                    h_tok_off[i] = csr_off;
                    agg_csr_cur_[(size_t) i] = csr_off;
                    csr_off += agg_csr_cnt_[(size_t) i];
                }
                h_tok_off[sub_n_tok] = csr_off;

                row = 0;
                for (int j = 0; j < m_sub; ++j) {
                    const CudaAggExpertSlice& sl = sb.slices[(size_t) j];
                    const int off = agg_exp_off_[(size_t) sl.expert_id] + sl.row_offset;
                    for (int k = 0; k < sl.len; ++k, ++row) {
                        const int32_t t = agg_row_tok_[(size_t) (off + k)];
                        const int ti = agg_tok_pos_[(size_t) t];
                        const int p = agg_csr_cur_[(size_t) ti]++;
                        h_gather_row[p] = row;
                        h_gather_w[p] = agg_row_w_[(size_t) (off + k)];
                    }
                }
            }

            if (kernel_tables_) {
                copy2(h_base, d_base, (int) ((pos + 3u) / 4u), nullptr, nullptr, 0, st_);
            } else {
                ck(cudaMemcpyAsync(d_base, h_base, pos, cudaMemcpyHostToDevice, cs(st_)), "cuda_agg tab h2d");
            }

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
            auto fill_tc_args = [&](auto& a, bool is_dn) {
                a.slot0 = (is_dn && !is_cached) ? w_dn : w_gu;
                a.slot_at = (is_dn && !is_cached) ? d_sub_at_dn : d_sub_at_gu;
                a.bounds = d_sub_bounds; a.tok_ids = d_sub_tok; a.hq = agg_hq_buf;
                a.scratch = gu_; a.scratch_bytes = scratch_cap_bytes;
                a.gu_bytes = L.gu_bytes; a.d_bytes = L.d_bytes; a.down_off = is_cached ? gu2 : 0;
                a.n_cached = m_sub; a.rc = sub_rows; a.q_rows = win_tokens;
                a.n_embd = n_embd_; a.n_ff = (int) ff;
                a.gu_type = gt; a.u_type = ut; a.d_type = dt; a.clamp_limit = limit;
                if (is_dn) { a.row_w = d_sub_w; a.out = cuda_agg_fo_; a.acc_rows = win_tokens; }
                else { a.xq = cuda_agg_xq_; }
            };
            bool nvfp4_q64_gu_done = false;
            if (nvfp4_q64_sub_ok) {
                nvfp4_q64_gu_done = nvfp4_ada::mul_at_flat_swiglu_q64(
                    w_gu, d_sub_at_gu, ff, n_embd_, cuda_agg_xq_, d_sub_bounds, d_sub_tiles, d_sub_ntiles, n_tiles_q64,
                    win_tokens, sub_rows, agg_hq_buf, limit, 1.0f, 1.0f, d_sub_gs, d_sub_us, st_, d_sub_tok,
                    /*at_aligned16=*/true);
            }
            bool iq3s_tc_gu_done = false, kquant_tc_gu_done = false, iq2_tc_gu_done = false, q6k_q80_tc_gu_done = false;
            if (!nvfp4_q64_gu_done && iq3s_gu_sub_ok) {
                moe_iq3s_tc::Args a{}; fill_tc_args(a, false);
                iq3s_tc_gu_done = moe_iq3s_tc::run_gu(a, st_, /*plan_groups=*/true);
            }
            if (!nvfp4_q64_gu_done && !iq3s_tc_gu_done && kquant_gu_sub_ok) {
                moe_kquant_tc::Args a{}; fill_tc_args(a, false);
                kquant_tc_gu_done = moe_kquant_tc::run_gu(a, st_, /*plan_groups=*/true);
            }
            if (!nvfp4_q64_gu_done && !iq3s_tc_gu_done && !kquant_tc_gu_done && iq2_gu_sub_ok) {
                moe_iq2_tc::Args a{}; fill_tc_args(a, false);
                iq2_tc_gu_done = moe_iq2_tc::run_gu(a, st_, /*plan_groups=*/true);
            }
            if (!nvfp4_q64_gu_done && !iq3s_tc_gu_done && !kquant_tc_gu_done && !iq2_tc_gu_done && q6k_q80_gu_sub_ok) {
                moe_q6k_q80_tc::Args a{}; fill_tc_args(a, false);
                q6k_q80_tc_gu_done = moe_q6k_q80_tc::run_gu(a, st_, /*plan_groups=*/true);
            }
#else
            (void) d_sub_tiles; (void) d_sub_ntiles; (void) d_sub_gs; (void) d_sub_us;
            constexpr bool nvfp4_q64_gu_done = false;
            constexpr bool iq3s_tc_gu_done = false;
            constexpr bool kquant_tc_gu_done = false;
            constexpr bool iq2_tc_gu_done = false;
            constexpr bool q6k_q80_tc_gu_done = false;
#endif
            if (!nvfp4_q64_gu_done && !iq3s_tc_gu_done && !kquant_tc_gu_done && !iq2_tc_gu_done && !q6k_q80_tc_gu_done) {
                if ((alias_mode == 1 || alias_mode == 3) && sub_rows > rr_cap)
                    throw std::logic_error("cuda_moe_rows_agg: aliased GU unexpectedly fell back");
                if (gu_at_ok) {
                    mmq_->mul_at(w_gu, d_sub_at_gu, gt, ff2, n_embd_, m_sub, cuda_agg_xq_, d_sub_bounds, gu_ids,
                                 win_tokens, most_sub, agg_gu_buf, ff2, st_, d_sub_tok, /*at_aligned16=*/true);
                } else {
                    for (int j = 0; j < m_sub; ++j) {
                        const CudaAggExpertSlice& sl = sb.slices[(size_t) j];
                        const uint8_t* wj = is_cached ? L.slot[(size_t) sl.expert_id]
                                                      : (stage_gu + (size_t) sl.aux_idx * stage_gu_step);
                        mmq_->mul(wj, gt, ff2, n_embd_, 0, 1, cuda_agg_xq_, d_sub_bounds + j, gu_ids,
                                  win_tokens, sl.len, agg_gu_buf, ff2, st_, d_sub_tok);
                    }
                }

                ExpertScales er = es;
                er.ids = need_ex ? d_sub_ex : nullptr;
                if (dt_i8) {
                    swiglu_clamp_i8_rows(agg_gu_buf, agg_hq_buf, n_ff_exp_, sub_rows, limit, st_, &er);
                } else if (nvfp4_swiglu_fuse_eligible(nvfp4_fuse_on, nvfp4_down, n_ff_exp_, sub_rows, gelu_, situ_beta_) &&
                           Mmq::swiglu_nvfp4(agg_gu_buf, agg_hq_buf, dt, n_ff_exp_, sub_rows, limit, 1.0f, 1.0f, er.ids,
                                             er.gate, er.up, st_)) {
                    // Fused SwiGLU + clamp -> NVFP4 activation quantization directly into agg_hq_buf.
                } else {
                    if (alias_mode != 0 && sub_rows > rr_cap)
                        throw std::logic_error("cuda_moe_rows_agg: aliased SwiGLU unexpectedly fell back");
                    swiglu_clamp_rows(agg_gu_buf, hx_, n_ff_exp_, sub_rows, limit, st_, &er);
                    Mmq::quantize(hx_, nullptr, agg_hq_buf, dt, ff, ff, sub_rows, st_);
                }
            }

            if (nvfp4_q64_gu_done) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                if (!nvfp4_ada::mul_at_scatter_flat_q64(w_dn, d_sub_at_dn, n_embd_, ff, agg_hq_buf, d_sub_bounds,
                                                        d_sub_tiles, d_sub_ntiles, n_tiles_q64, d_sub_tok, d_sub_w,
                                                        sub_rows, cuda_agg_fo_, n_embd_, st_, nullptr,
                                                        /*at_aligned16=*/true)) {
                    throw std::logic_error("cuda_moe_rows_agg: mul_at_scatter_flat_q64 rejected eligible NVFP4 down");
                }
#endif
            } else if (use_nvfp4_scatter) {
                if (dn_at_ok) {
                    if (!mmq_->mul_at_scatter(w_dn, d_sub_at_dn, dt, n_embd_, ff, m_sub, agg_hq_buf, d_sub_bounds,
                                              d_sub_tok, d_sub_w, sub_rows, most_sub, cuda_agg_fo_, n_embd_, st_,
                                              nullptr, /*at_aligned16=*/true)) {
                        throw std::logic_error("cuda_moe_rows_agg: mul_at_scatter rejected eligible NVFP4 down");
                    }
                } else {
                    for (int j = 0; j < m_sub; ++j) {
                        const CudaAggExpertSlice& sl = sb.slices[(size_t) j];
                        const uint8_t* wj = is_cached ? (L.slot[(size_t) sl.expert_id] + gu2)
                                                      : (stage_dn + (size_t) sl.aux_idx * stage_dn_step);
                        if (!mmq_->mul_scatter(wj, dt, n_embd_, ff, 0, 1, agg_hq_buf, d_sub_bounds + j, d_sub_tok,
                                               d_sub_w, sub_rows, sl.len, cuda_agg_fo_, n_embd_, st_, nullptr)) {
                            throw std::logic_error("cuda_moe_rows_agg: mul_scatter rejected eligible NVFP4 down");
                        }
                    }
                }
            } else if (sub_use_iq3s_scatter) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                moe_iq3s_tc::Args dn_args{}; fill_tc_args(dn_args, true);
                if (!moe_iq3s_tc::run_dn_scatter(dn_args, st_, /*plan_groups=*/!iq3s_tc_gu_done)) {
                    throw std::logic_error("cuda_moe_rows_agg: run_dn_scatter rejected eligible IQ3_S down");
                }
#endif
            } else if (sub_use_kquant_scatter) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                moe_kquant_tc::Args dn_args{}; fill_tc_args(dn_args, true);
                const bool dn_plan_groups = !kquant_tc_gu_done || moe_kquant_tc::uses_128_tile(m_sub, sub_rows);
                if (!moe_kquant_tc::run_dn_scatter(dn_args, st_, dn_plan_groups)) {
                    throw std::logic_error("cuda_moe_rows_agg: run_dn_scatter rejected eligible K-quant down");
                }
#endif
            } else if (sub_use_iq2_scatter) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                moe_iq2_tc::Args dn_args{}; fill_tc_args(dn_args, true);
                const bool dn_plan_groups = !iq2_tc_gu_done || moe_iq2_tc::uses_128_tile(m_sub, sub_rows);
                if (!moe_iq2_tc::run_dn_scatter(dn_args, st_, dn_plan_groups)) {
                    throw std::logic_error("cuda_moe_rows_agg: run_dn_scatter rejected eligible IQ2/IQ3_XXS down");
                }
#endif
            } else if (sub_use_q6k_q80_scatter) {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
                moe_q6k_q80_tc::Args dn_args{}; fill_tc_args(dn_args, true);
                if (!moe_q6k_q80_tc::run_dn_scatter(dn_args, st_, /*plan_groups=*/!q6k_q80_tc_gu_done)) {
                    throw std::logic_error("cuda_moe_rows_agg: run_dn_scatter rejected eligible Q8_0 down");
                }
#endif
            } else {
                if (alias_mode == 1 || (alias_mode != 0 && sub_rows > rr_cap))
                    throw std::logic_error("cuda_moe_rows_agg: aliased down unexpectedly fell back to dx_");
                if (dn_at_ok) {
                    mmq_->mul_at(w_dn, d_sub_at_dn, dt, n_embd_, ff, m_sub, agg_hq_buf, d_sub_bounds, iota_,
                                 sub_rows, most_sub, dx_, n_embd_, st_, nullptr, /*at_aligned16=*/true);
                } else {
                    for (int j = 0; j < m_sub; ++j) {
                        const CudaAggExpertSlice& sl = sb.slices[(size_t) j];
                        const uint8_t* wj = is_cached ? (L.slot[(size_t) sl.expert_id] + gu2)
                                                      : (stage_dn + (size_t) sl.aux_idx * stage_dn_step);
                        mmq_->mul(wj, dt, n_embd_, ff, 0, 1, agg_hq_buf, d_sub_bounds + j, iota_,
                                  sub_rows, sl.len, dx_, n_embd_, st_, nullptr);
                    }
                }

                moe_gather_add(dx_, d_tok_ids, d_tok_off, d_gather_row, d_gather_w, cuda_agg_fo_, n_embd_,
                               sub_n_tok, sub_rows, win_tokens, st_);
            }
            ck(cudaEventRecord((cudaEvent_t) ev_agg_tab_[tab_slot], cs(st_)), "cuda_agg tab");
        }
    };

    const auto run_entries = [&](const std::vector<CudaAggExpertEntry>& entries, bool is_cached,
                                 const uint8_t* stage_gu, const uint8_t* stage_dn,
                                 size_t stage_gu_step, size_t stage_dn_step) {
        if (entries.empty()) return;
        bool tc_ptrs_ok = false;
        if (tc_dx_alias_layer_ok && tc_dx_rr_cap > rr_cap) {
            if (is_cached) {
                const uint8_t* slot0 = nullptr;
                tc_ptrs_ok = (gu2 == 2 * L.gu_bytes) &&
                             cuda_agg_cached_slots_aligned16(
                                 entries, gu2, [&](const CudaAggExpertEntry& e) { return L.slot[(size_t) e.expert_id]; },
                                 slot0);
            } else {
                tc_ptrs_ok = stage_gu && stage_dn && (((uintptr_t) stage_gu & 15u) == 0) &&
                             (((uintptr_t) stage_dn & 15u) == 0) && ((stage_gu_step & 15u) == 0) &&
                             ((stage_dn_step & 15u) == 0) && (stage_gu_step == 2 * L.gu_bytes);
            }
        }
        bool nvfp4_q64_ptrs_ok = false;
        if (nvfp4_ada_q64_agg_layer_ok && nvfp4_q64_rr_cap >= rr_cap && nvfp4_q64_rr_cap > 0) {
            if (is_cached) {
                const uint8_t* slot0 = nullptr;
                nvfp4_q64_ptrs_ok = (gu2 == 2 * L.gu_bytes) &&
                                    cuda_agg_cached_slots_aligned16(
                                        entries, gu2,
                                        [&](const CudaAggExpertEntry& e) { return L.slot[(size_t) e.expert_id]; },
                                        slot0);
            } else {
                nvfp4_q64_ptrs_ok = stage_gu && stage_dn && (((uintptr_t) stage_gu & 15u) == 0) &&
                                    (((uintptr_t) stage_dn & 15u) == 0) && ((stage_gu_step & 15u) == 0) &&
                                    ((stage_dn_step & 15u) == 0) && (stage_gu_step == 2 * L.gu_bytes);
            }
        }
        const CudaAggDxAliasPlan ap = resolve_cuda_agg_dx_alias_mode(
            rr_cap, tc_ptrs_ok, tc_dx_rr_cap, nvfp4_dx_alias_layer_ok, nvfp4_dx_rr_cap,
            nvfp4_q64_ptrs_ok, nvfp4_q64_rr_cap);
        run_subbatches(plan_cuda_agg_subbatches(entries, ap.eff_rr_cap), is_cached, stage_gu, stage_dn, stage_gu_step,
                       stage_dn_step, ap.mode);
    };

    const auto run_overflow = [&](const std::vector<CudaAggExpertEntry>& overflow) {
        if (overflow.empty()) return;
        const int per_round = (int) (stage_bytes_ / (step + L.d_bytes));
        if (per_round <= 0) throw std::logic_error("cuda_moe_rows_agg: staging buffer holds no experts");
        std::vector<int32_t> round_exp;
        std::vector<CudaAggExpertEntry> round_entries;
        for (size_t at = 0; at < overflow.size(); at += (size_t) per_round) {
            const int m = (int) std::min<size_t>((size_t) per_round, overflow.size() - at);
            round_exp.resize((size_t) m);
            round_entries.resize((size_t) m);
            for (int j = 0; j < m; ++j) {
                round_exp[(size_t) j] = overflow[at + (size_t) j].expert_id;
                round_entries[(size_t) j] = {overflow[at + (size_t) j].expert_id,
                                             overflow[at + (size_t) j].count, j};
            }
            stage(L, round_exp.data(), m, st_, /*alone=*/false);
            staged_.clear();
            const size_t down_at = pad((size_t) m * step);
            run_entries(round_entries, /*is_cached=*/false, stage_, stage_ + down_at, step, L.d_bytes);
        }
    };

    // 1. Cached experts first (overlaps GPU compute on st_ with cold-expert staging on up_).
    std::vector<CudaAggExpertEntry> cached_entries;
    cached_entries.reserve((size_t) n_expert_);
    for (int e = 0; e < n_expert_; ++e) {
        if (L.slot[(size_t) e] && count_[(size_t) e] > 0) {
            cached_entries.push_back({e, count_[(size_t) e], 0});
        }
    }

    if (ring_hooks && !all_cached()) {
        const int n_ahead = (int) L.ahead.size();
        sent_.assign((size_t) n_expert_, 0);
        for (int j = 0; j < n_ahead; ++j) sent_[(size_t) L.ahead[(size_t) j]] = 1;
        std::vector<CudaAggExpertEntry> overflow;
        for (int e = 0; e < n_expert_; ++e) {
            if (!L.slot[(size_t) e] && !sent_[(size_t) e] && count_[(size_t) e] > 0) {
                overflow.push_back({e, count_[(size_t) e], 0});
            }
        }
        const bool has_overflow = !overflow.empty();
        if (ring_hooks->before_cached) ring_hooks->before_cached(has_overflow);
        run_entries(cached_entries, /*is_cached=*/true, nullptr, nullptr, 0, 0);
        std::vector<CudaAggExpertEntry> chunk_entries;
        for (int ci = 0; ci < ring_hooks->num_chunks; ++ci) {
            const CudaAggRingSlotChunk cur = ring_hooks->acquire_chunk(ci, has_overflow);
            ck(cudaStreamWaitEvent(cs(st_), (cudaEvent_t) ev_agg_ring_ready_[cur.slot], 0), "cuda_agg ring ready");
            chunk_entries.clear();
            chunk_entries.reserve((size_t) cur.count);
            for (int j = 0; j < cur.count; ++j) {
                const int32_t e = L.ahead[(size_t) (cur.offset + j)];
                if (!L.slot[(size_t) e] && count_[(size_t) e] > 0) {
                    chunk_entries.push_back({e, count_[(size_t) e], j});
                }
            }
            if (!chunk_entries.empty()) {
                uint8_t* const sb = stage_ + (size_t) cur.slot * ring_hooks->slot_stride;
                const size_t down_at = pad((size_t) cur.count * step);
                run_entries(chunk_entries, /*is_cached=*/false, sb, sb + down_at, step, L.d_bytes);
            }
            ck(cudaEventRecord((cudaEvent_t) ev_agg_ring_free_[cur.slot], cs(st_)), "cuda_agg ring free");
            if (ring_hooks->release_chunk) ring_hooks->release_chunk(cur.slot, has_overflow);
        }
        if (has_overflow) {
            if (ring_hooks->before_overflow) ring_hooks->before_overflow();
            run_overflow(overflow);
        }
        if (ring_hooks->num_chunks > 0 || has_overflow) {
            ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "cuda_agg stage free");
        }
        return;
    }

    run_entries(cached_entries, /*is_cached=*/true, nullptr, nullptr, 0, 0);

    // 2. Cold experts: wait on async up_ staging if launched, run L.ahead hits, then overflow rounds.
    const bool staged_on_up = wait_cold_stage ? wait_cold_stage() : false;
    if (!all_cached()) {
        const int n_ahead = (int) L.ahead.size();
        sent_.assign((size_t) n_expert_, 0);
        std::vector<CudaAggExpertEntry> in_ahead;
        in_ahead.reserve((size_t) n_ahead);
        for (int j = 0; j < n_ahead; ++j) {
            const int32_t e = L.ahead[(size_t) j];
            sent_[(size_t) e] = 1;
            if (!L.slot[(size_t) e] && count_[(size_t) e] > 0) {
                in_ahead.push_back({e, count_[(size_t) e], j});
            }
        }
        std::vector<CudaAggExpertEntry> overflow;
        for (int e = 0; e < n_expert_; ++e) {
            if (!L.slot[(size_t) e] && !sent_[(size_t) e] && count_[(size_t) e] > 0) {
                overflow.push_back({e, count_[(size_t) e], 0});
            }
        }
        if (!in_ahead.empty()) {
            const size_t down_at = pad((size_t) n_ahead * step);
            run_entries(in_ahead, /*is_cached=*/false, stage_, stage_ + down_at, step, L.d_bytes);
        }
        run_overflow(overflow);
        if (!in_ahead.empty() || !overflow.empty() || staged_on_up) {
            ck(cudaEventRecord((cudaEvent_t) ev_free_, cs(st_)), "cuda_agg stage free");
        }
    }
}
#endif

}  // namespace strata::poly
