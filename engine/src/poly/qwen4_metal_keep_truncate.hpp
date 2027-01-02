#pragma once

#include <algorithm>
#include <cstdint>

namespace strata::poly {

/// Per-slot descriptor for Metal file-backed host-KV partial-reject ring restore in Qwen4::on_keep_truncate().
struct MetalKeepTruncateSlot {
    int kv_cold_layer = -1;       ///< >= 0 if slot is backed by kv_cold_fd_
    int idx_block = 0;            ///< Block::idx_block (> 0 for QSA, <= 0 for dense e.g. blk.40)
    bool has_hk_ent = false;      ///< S.hk_ent != nullptr
    int qsa_dense_limit = 0;      ///< Qwen4::qsa_dense_limit(idx_block)
};

/// Global parameters for Metal Qwen4::on_keep_truncate() ring-restore planning.
struct MetalKeepTruncateContext {
    int64_t new_pos = 0;          ///< kept sequence length after truncation
    int kept = 0;                 ///< tokens accepted from the speculative window
    int win = 0;                  ///< speculative window size written into the hot ring
    int ring = 0;                 ///< active hot-ring capacity (kv_ring())
    int slack = 64;               ///< Qwen4::kHkSlack wrap-slack rows guarded by hk_attend()
    bool hostkv_on = false;       ///< hostkv_on()
    bool hk_format = false;       ///< hk_format()
    bool has_hk_ids = false;      ///< hk_ids_ != nullptr
};

enum class MetalKeepTruncateAction : int {
    kNone = 0,            ///< No wrap or no slot needs dense ring restore (0 syncs, 0 flushes, 0 restores)
    kFullSyncHotRing = 1, ///< rewound >= min(ring, slack): rebuild full hot ring via sync_hot_ring(new_pos)
    kRestoreSelected = 2, ///< rewound < min(ring, slack) and >= 1 slot needs [c_lo, c_hi) ring restore
};

struct MetalKeepTruncatePlan {
    MetalKeepTruncateAction action = MetalKeepTruncateAction::kNone;
    int64_t c_lo = 0;             ///< inclusive logical start row to restore when action == kRestoreSelected
    int64_t c_hi = 0;             ///< exclusive logical end row to restore when action == kRestoreSelected
    int restore_slots = 0;        ///< count of slots needing restore when action == kRestoreSelected
};

/// True iff slot `s` can read logical rows in [new_pos - ring .. new_pos - ring + slack) directly from the
/// hot ring without `kHkSlack` wrap protection on the next step (zero-slack path).
///
/// Proof of safety when this returns false (with rewound < min(ring, slack)):
///   1. `s.idx_block > 0` and `ctx.new_pos + 1 > s.qsa_dense_limit`: every subsequent step (`pos' >= new_pos`,
///      `n' >= 1`) satisfies `pos' + n' > qsa_dense_limit`, so `attn_run_stream` / `attn_rows` dispatches to
///      `attn_stream_qsa` (or `want_qkv_overlap`), never `attn_stream_dense`.
///   2. `ctx.new_pos > ctx.ring`: every subsequent step satisfies `pos' + n' > ring`, so `attn_stream_qsa`
///      never enters its direct-VRAM `if (pos + n <= ring)` fast path, and `metal_hk_flat_prefix_needs_cold_hydrate`
///      stays true (`live_rows > ring`) so flat prefill always hydrates [0..live_rows) from `kv_cold_fd_`.
///   3. `hostkv_on && s.has_hk_ent && hk_format && has_hk_ids`: `attn_stream_qsa` always runs `hk_attend`; on
///      `overflow_out` (`sm > 1`), both `attn_stream_qsa` and `want_qkv_overlap` retry `hk_attend` with halved
///      `sm` down to 1 and never fall back to `attn_stream_dense`.
///   4. In `hk_attend`, `ring_lo = max(0, pos' + n' - ring + slack) >= new_pos + 1 - ring + slack`.
///      Every clobbered logical row `r < written_hi - ring = new_pos + rewound - ring < new_pos + slack - ring
///      < ring_lo` is strictly cold and read from `hk_ent` or `kv_cold_fd_` (where `store_ring`'s
///      `cold_before_write` flush `(r0 + step) - kv_dirty_lo > ring - slack` already persisted it across all
///      Metal KV formats `nvfp4`, `q8_0`, `f16` before speculative verify overwrote its ring slot).
constexpr bool metal_keep_truncate_slot_needs_restore(
    const MetalKeepTruncateSlot& s,
    const MetalKeepTruncateContext& ctx) noexcept {
    if (s.kv_cold_layer < 0) return false;
    if (ctx.slack <= 0 || !ctx.hostkv_on || !ctx.hk_format || !ctx.has_hk_ids) return true;
    if (s.idx_block <= 0 || !s.has_hk_ent) return true;
    if (ctx.new_pos <= ctx.ring) return true;
    if (ctx.new_pos < static_cast<int64_t>(s.qsa_dense_limit)) return true;
    return false;
}

/// Plan the exact Metal Qwen4::on_keep_truncate() ring-restore action without heap allocation.
template <typename SlotAtFn>
inline MetalKeepTruncatePlan plan_metal_keep_truncate_fn(
    const MetalKeepTruncateContext& ctx,
    int n_slots,
    SlotAtFn&& slot_at) noexcept {
    MetalKeepTruncatePlan plan{};
    const int64_t rewound = static_cast<int64_t>(ctx.win) - static_cast<int64_t>(ctx.kept);
    const int64_t written_hi = ctx.new_pos + rewound;
    if (ctx.ring <= 0 || rewound <= 0 || written_hi <= ctx.ring) {
        return plan;
    }
    const int full_thresh = (ctx.slack > 0) ? std::min(ctx.ring, ctx.slack) : ctx.ring;
    if (rewound >= static_cast<int64_t>(full_thresh)) {
        plan.action = MetalKeepTruncateAction::kFullSyncHotRing;
        return plan;
    }
    const int64_t c_lo = std::max<int64_t>(0, ctx.new_pos - ctx.ring);
    const int64_t c_hi = std::min<int64_t>(ctx.new_pos, written_hi - ctx.ring);
    if (c_hi <= c_lo) {
        return plan;
    }
    int n_restore = 0;
    for (int i = 0; i < n_slots; ++i) {
        if (metal_keep_truncate_slot_needs_restore(slot_at(i), ctx)) {
            ++n_restore;
        }
    }
    if (n_restore > 0) {
        plan.action = MetalKeepTruncateAction::kRestoreSelected;
        plan.c_lo = c_lo;
        plan.c_hi = c_hi;
        plan.restore_slots = n_restore;
    }
    return plan;
}

/// Convenience overload taking a contiguous array of MetalKeepTruncateSlot descriptors.
inline MetalKeepTruncatePlan plan_metal_keep_truncate(
    const MetalKeepTruncateContext& ctx,
    const MetalKeepTruncateSlot* slots,
    int n_slots) noexcept {
    return plan_metal_keep_truncate_fn(
        ctx, slots ? n_slots : 0, [slots](int i) noexcept { return slots[i]; });
}

}  // namespace strata::poly
