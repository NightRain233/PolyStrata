// src/poly/gdn_lazy_commit.hpp - Pure C++17 state machine for 0-ULP FP32 Fused Lazy GDN Commit
// (ping-pong RO verify stash slots, per-sequence pending commit matching, state-base pointer mismatch
// detection, partial unconsumed flush, and exception-safe in-flight tracking).
//
// Zero CUDA, OS, or heavy headers so both GPU and host-only unit tests can include it directly.
#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace strata::poly {

struct GdnLazyCommitState {
    static constexpr int kMaxSeqs = 256;

    struct PendingSeq {
        int seq = -1;
        uint16_t first = 0;
        uint8_t keep = 0;
        float* state_base = nullptr;
    };

    bool armed = false;
    bool consumed_in_flight = false;
    int ro_slot = 0;         ///< ping-pong RO stash slot (0 or 1) holding `pending`
    int in_flight_slot = 0;  ///< ping-pong RO stash slot (0 or 1) holding `in_flight`
    int pending_count = 0;
    int in_flight_count = 0;
    PendingSeq pending[kMaxSeqs] = {};
    PendingSeq in_flight[kMaxSeqs] = {};

    bool has_pending() const noexcept {
        return (armed && pending_count > 0) || (consumed_in_flight && in_flight_count > 0);
    }

    int pending_slot() const noexcept {
        if (armed && pending_count > 0) return ro_slot & 1;
        if (consumed_in_flight && in_flight_count > 0) return in_flight_slot & 1;
        return 0;
    }

    /// Pure validation matching `arm()` (returns true iff at least one sequence has `keep > 0`
    /// and all entries with `keep > 0` are in-bounds, 16-byte aligned, non-null, and distinct).
    static bool can_arm(const int* seqs, const int* first, const int* keep,
                        float* const* state_bases, int n_seqs) noexcept {
        if (!seqs || !first || !keep || !state_bases || n_seqs <= 0 || n_seqs > kMaxSeqs) return false;
        bool seen[kMaxSeqs] = {};
        int cnt = 0;
        for (int i = 0; i < n_seqs; ++i) {
            const int s = seqs[i];
            const int k = keep[i];
            const int f = first[i];
            if (k <= 0) continue;
            if (s < 0 || s >= kMaxSeqs || f < 0 || f > 65535 || k > 255 || state_bases[i] == nullptr ||
                ((reinterpret_cast<uintptr_t>(state_bases[i]) & 15u) != 0u) || seen[s]) {
                return false;
            }
            seen[s] = true;
            ++cnt;
        }
        return cnt > 0;
    }

    /// Arms lazy GDN state commit for sequences with `keep[i] > 0` whose RO stashes reside in `slot` (0 or 1).
    /// Precondition: `!has_pending()` (callers must flush any prior pending commits first).
    /// Returns true if at least one sequence had `keep > 0` and was armed.
    bool arm(int slot, const int* seqs, const int* first, const int* keep,
             float* const* state_bases, int n_seqs) noexcept {
        clear();
        if (!seqs || !first || !keep || !state_bases || n_seqs <= 0) return false;
        int cnt = 0;
        for (int i = 0; i < n_seqs; ++i) {
            const int s = seqs[i];
            const int k = keep[i];
            const int f = first[i];
            if (k <= 0) continue;
            if (s < 0 || s >= kMaxSeqs || f < 0 || f > 65535 || k > 255 || state_bases[i] == nullptr) {
                clear();
                return false;
            }
            if (pending[s].seq == s) {
                // Duplicate sequence id in one commit batch is invalid; fail closed.
                clear();
                return false;
            }
            pending[s] = {s, static_cast<uint16_t>(f), static_cast<uint8_t>(k), state_bases[i]};
            ++cnt;
        }
        if (cnt > 0) {
            armed = true;
            ro_slot = slot & 1;
            pending_count = cnt;
            return true;
        }
        return false;
    }

    /// Matches pending lazy commits against the upcoming RO verify step's `n_segs` segments.
    /// - Matching segments with identical `state_base` receive `out_prev_first[sg]` / `out_prev_keep[sg]`
    ///   and move to `in_flight` until `commit_consumed()` is called after GPU launch.
    /// - Segments without a match, or whose `state_base` pointer changed, receive `out_prev_keep[sg] = 0`.
    /// - Any pending sequence NOT matched (or whose `state_base` changed) is emitted in `out_unconsumed`
    ///   along with `out_unconsumed_slot` so the caller flushes them via eager state-only commit before launch.
    /// - Sets `out_cur_slot` (the slot the upcoming step will write into) and `out_prev_slot` (the slot
    ///   holding `out_prev_*`). When idle, both are 0 and `out_prev_keep[sg] == 0`.
    /// Returns true if at least one segment was armed with `out_prev_keep[sg] > 0`.
    bool consume_for_step(const int* step_seqs, float* const* step_state_bases, int n_segs,
                          uint16_t* out_prev_first, uint8_t* out_prev_keep,
                          uint8_t& out_cur_slot, uint8_t& out_prev_slot,
                          std::vector<PendingSeq>& out_unconsumed, int& out_unconsumed_slot) {
        out_unconsumed.clear();
        out_unconsumed_slot = 0;
        for (int sg = 0; sg < n_segs; ++sg) {
            out_prev_first[sg] = 0;
            out_prev_keep[sg] = 0;
        }

        // If a previous prepare_step_indirect_meta() never launched, recover `in_flight` back into `pending`.
        if (consumed_in_flight && in_flight_count > 0) {
            if (!armed) {
                ro_slot = in_flight_slot & 1;
                armed = true;
            }
            for (int i = 0; i < in_flight_count; ++i) {
                const PendingSeq& p = in_flight[i];
                if (p.seq >= 0 && p.seq < kMaxSeqs && p.keep > 0 && pending[p.seq].seq < 0) {
                    pending[p.seq] = p;
                    ++pending_count;
                }
            }
            in_flight_count = 0;
            consumed_in_flight = false;
        }

        if (!armed || pending_count <= 0) {
            armed = false;
            pending_count = 0;
            out_prev_slot = 0;
            out_cur_slot = 0;
            return false;
        }

        const int prev_s = ro_slot & 1;
        out_prev_slot = static_cast<uint8_t>(prev_s);
        out_cur_slot = static_cast<uint8_t>(prev_s ^ 1);
        out_unconsumed_slot = prev_s;

        in_flight_count = 0;
        in_flight_slot = prev_s;
        for (int sg = 0; sg < n_segs; ++sg) {
            const int s = step_seqs ? step_seqs[sg] : -1;
            float* const sb = step_state_bases ? step_state_bases[sg] : nullptr;
            if (s >= 0 && s < kMaxSeqs && sb != nullptr && pending[s].seq == s && pending[s].keep > 0) {
                if (pending[s].state_base == sb) {
                    out_prev_first[sg] = pending[s].first;
                    out_prev_keep[sg] = pending[s].keep;
                    in_flight[in_flight_count++] = pending[s];
                    pending[s] = PendingSeq{};
                    --pending_count;
                }
            }
        }

        if (pending_count > 0) {
            out_unconsumed.reserve(static_cast<size_t>(pending_count));
            for (int s = 0; s < kMaxSeqs; ++s) {
                if (pending[s].seq >= 0 && pending[s].keep > 0) {
                    out_unconsumed.push_back(pending[s]);
                    pending[s] = PendingSeq{};
                }
            }
            pending_count = 0;
        }

        armed = false;
        consumed_in_flight = (in_flight_count > 0);
        if (!consumed_in_flight) {
            // Every pending seq went to `out_unconsumed` (e.g. disjoint batch); upcoming step has 0 lazy commits.
            out_cur_slot = 0;
            out_prev_slot = 0;
        }
        return consumed_in_flight;
    }

    /// Confirms the GPU step carrying `in_flight` lazy commits has been enqueued on the CUDA stream.
    void commit_consumed() noexcept {
        for (int i = 0; i < in_flight_count; ++i) in_flight[i] = PendingSeq{};
        in_flight_count = 0;
        consumed_in_flight = false;
    }

    /// Extracts ALL pending and unlaunched in-flight commits for eager state-only flush.
    /// Returns true if `out` is non-empty, with `out_slot` set to the ping-pong RO stash slot (0 or 1).
    bool take_all_pending(std::vector<PendingSeq>& out, int& out_slot) {
        out.clear();
        out_slot = pending_slot();
        if (armed && pending_count > 0) {
            for (int s = 0; s < kMaxSeqs; ++s) {
                if (pending[s].seq >= 0 && pending[s].keep > 0) {
                    out.push_back(pending[s]);
                    pending[s] = PendingSeq{};
                }
            }
        }
        if (consumed_in_flight && in_flight_count > 0) {
            for (int i = 0; i < in_flight_count; ++i) {
                if (in_flight[i].seq >= 0 && in_flight[i].keep > 0) {
                    out.push_back(in_flight[i]);
                }
                in_flight[i] = PendingSeq{};
            }
        }
        armed = false;
        consumed_in_flight = false;
        pending_count = 0;
        in_flight_count = 0;
        return !out.empty();
    }

    void clear() noexcept {
        for (int s = 0; s < kMaxSeqs; ++s) pending[s] = PendingSeq{};
        for (int i = 0; i < in_flight_count; ++i) in_flight[i] = PendingSeq{};
        armed = false;
        consumed_in_flight = false;
        ro_slot = 0;
        in_flight_slot = 0;
        pending_count = 0;
        in_flight_count = 0;
    }
};

struct GdnRoPingPongLayout {
    size_t raw_f = 0;
    size_t qkv_f = 0;
    size_t ab_f = 0;
    size_t per_layer_f = 0;
    size_t stride_f = 0;
    size_t one_slot_bytes = 0;
};

constexpr GdnRoPingPongLayout compute_gdn_ro_pingpong_layout(int ro_max, int conv_dim, int v_heads,
                                                             int n_layers) noexcept {
    GdnRoPingPongLayout lay{};
    if (ro_max <= 0 || conv_dim <= 0 || v_heads <= 0 || n_layers <= 0) return lay;
    auto up64 = [](size_t v) noexcept -> size_t { return (v + 63u) & ~size_t(63u); };
    lay.raw_f = up64(static_cast<size_t>(ro_max) * static_cast<size_t>(conv_dim));
    lay.qkv_f = up64(static_cast<size_t>(ro_max) * static_cast<size_t>(conv_dim));
    lay.ab_f = up64(static_cast<size_t>(ro_max) * static_cast<size_t>(v_heads));
    lay.per_layer_f = lay.raw_f + lay.qkv_f + 2u * lay.ab_f;
    lay.stride_f = static_cast<size_t>(n_layers) * lay.per_layer_f;
    lay.one_slot_bytes = lay.stride_f * sizeof(float);
    return lay;
}

template <class LayerT>
inline void build_gdn_ro_pingpong_tables(const std::vector<LayerT>& src, float* base_buf,
                                         const GdnRoPingPongLayout& lay,
                                         std::vector<LayerT>& out_slot0,
                                         std::vector<LayerT>& out_slot1) {
    out_slot0 = src;
    out_slot1.resize(src.size());
    float* cur = base_buf;
    for (size_t i = 0; i < out_slot0.size(); ++i) {
        out_slot0[i].raw_qkv = cur;
        out_slot0[i].qkv = cur + lay.raw_f;
        out_slot0[i].alpha = cur + lay.raw_f + lay.qkv_f;
        out_slot0[i].beta = cur + lay.raw_f + lay.qkv_f + lay.ab_f;
        out_slot1[i] = out_slot0[i];
        out_slot1[i].raw_qkv += lay.stride_f;
        out_slot1[i].qkv += lay.stride_f;
        out_slot1[i].alpha += lay.stride_f;
        out_slot1[i].beta += lay.stride_f;
        cur += lay.per_layer_f;
    }
}

template <class SegsT>
inline void pack_gdn_lazy_commit_chunk(const std::vector<GdnLazyCommitState::PendingSeq>& entries,
                                       size_t base, size_t max_segs, SegsT& segs) noexcept {
    segs = SegsT{};
    const size_t end = (entries.size() - base < max_segs) ? entries.size() : (base + max_segs);
    for (size_t i = base; i < end; ++i) {
        const int idx = segs.n_segs++;
        segs.first[idx] = static_cast<int>(entries[i].first);
        segs.keep[idx] = static_cast<int>(entries[i].keep);
        segs.state_base[idx] = entries[i].state_base;
    }
}

}  // namespace strata::poly
