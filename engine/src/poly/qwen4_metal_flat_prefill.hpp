#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>

namespace strata::poly {

// Pure host-only policy and ring-seed planner for opt-in Metal file-backed host-KV
// ephemeral flat prefill (STRATA_METAL_HK_FLAT_PREFILL=1, Default-OFF).
// Zero Metal/CUDA headers so this compiles cleanly on macOS Metal, Linux CUDA/HIP/SYCL, and Windows MSVC.

constexpr int64_t kMetalHkFlatPrefillMinRows = 16384;
constexpr int64_t kMetalHkFlatPrefillMaxRowsNvfp4 = 270336;   // covers 256K + margin (<= 1.60 GiB across 11 layers)
constexpr int64_t kMetalHkFlatPrefillMaxRowsQ8 = 135168;      // covers 128K + margin
constexpr int64_t kMetalHkFlatPrefillMaxRowsFp16 = 69632;     // covers 64K + margin
constexpr size_t kMetalHkFlatPrefillMaxBytes = size_t(1700) << 20;   // 1,700 MiB hard ceiling on projected flat KV
constexpr uint64_t kMetalHkFlatPrefill24GRamMinBytes = uint64_t(18) << 30;
constexpr int64_t kMetalHkFlatPrefillMaxRowsQ8_24G = 212992;         // covers 200K + 4096 alignment margin on > 18 GiB Macs
constexpr size_t kMetalHkFlatPrefillMaxBytes_24G = size_t(2560) << 20;   // 2,560 MiB hard ceiling on > 18 GiB Macs
constexpr size_t kMetalHkFlatPrefillHeadroomMarginBytes = size_t(64) << 20;   // 64 MiB headroom safety margin

// Tracks whether the most recent external VRAM reserve release completed an elastic strata-vision cycle.
constexpr bool metal_hk_flat_prefill_next_vision_released(bool prev_released,
                                                          size_t old_ext,
                                                          size_t new_ext,
                                                          bool vision_return) noexcept {
    if (new_ext > 0) return false;
    if (old_ext > 0) return vision_return;
    return prev_released;
}

// Overflow-safe headroom requirement for additional flat-KV bytes: additional_kv_bytes + 64 MiB margin.
constexpr size_t metal_hk_flat_prefill_required_headroom(size_t additional_kv_bytes) noexcept {
    if (additional_kv_bytes == 0) return 0;
    return additional_kv_bytes > std::numeric_limits<size_t>::max() - kMetalHkFlatPrefillHeadroomMarginBytes
               ? std::numeric_limits<size_t>::max()
               : additional_kv_bytes + kMetalHkFlatPrefillHeadroomMarginBytes;
}

struct MetalHkFlatPrefillHeadroomInput {
    size_t vram_free_bytes = 0;
    size_t vram_reserve_bytes = 0;
    bool has_host_avail = false;
    uint64_t host_avail_bytes = 0;
    size_t host_reserve_bytes = 0;
    size_t eff_small_cap_bytes = std::numeric_limits<size_t>::max();
    size_t metal_used_bytes = 0;
    size_t host_own_bytes = 0;
    uint64_t max_vram_bytes = 0;
    size_t cache_reclaimable_bytes = 0;
};

// Computes deficit-preserving reclaimable headroom by crediting cache_reclaimable_bytes before subtracting
// reserves/caps, so pre-existing deficits are deducted instead of erased by premature clamping to 0.
constexpr size_t metal_hk_flat_prefill_reclaimable_headroom(
    const MetalHkFlatPrefillHeadroomInput& in) noexcept {
    constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
    constexpr uint64_t kMaxU64 = std::numeric_limits<uint64_t>::max();
    const auto sat_add_sz = [](size_t a, size_t b) noexcept -> size_t {
        return a > kMaxSz - b ? kMaxSz : a + b;
    };
    const auto sat_add_u64 = [](uint64_t a, uint64_t b) noexcept -> uint64_t {
        return a > kMaxU64 - b ? kMaxU64 : a + b;
    };

    const size_t vram_after_reclaim = sat_add_sz(in.vram_free_bytes, in.cache_reclaimable_bytes);
    size_t room = vram_after_reclaim > in.vram_reserve_bytes ? (vram_after_reclaim - in.vram_reserve_bytes) : 0;

    if (in.has_host_avail) {
        const uint64_t host_after_reclaim =
            sat_add_u64(in.host_avail_bytes, static_cast<uint64_t>(in.cache_reclaimable_bytes));
        const uint64_t host_reserve_u64 = static_cast<uint64_t>(in.host_reserve_bytes);
        const uint64_t host_room_u64 =
            host_after_reclaim > host_reserve_u64 ? (host_after_reclaim - host_reserve_u64) : 0;
        const size_t host_room =
            host_room_u64 > static_cast<uint64_t>(kMaxSz) ? kMaxSz : static_cast<size_t>(host_room_u64);
        room = std::min(room, host_room);
    }

    const size_t non_cache_metal =
        in.metal_used_bytes > in.cache_reclaimable_bytes ? (in.metal_used_bytes - in.cache_reclaimable_bytes) : 0;

    if (in.eff_small_cap_bytes != kMaxSz) {
        const size_t non_cache_total = sat_add_sz(non_cache_metal, in.host_own_bytes);
        const size_t cap_room =
            in.eff_small_cap_bytes > non_cache_total ? (in.eff_small_cap_bytes - non_cache_total) : 0;
        room = std::min(room, cap_room);
    }

    if (in.max_vram_bytes > 0) {
        const size_t vram_cap =
            in.max_vram_bytes > static_cast<uint64_t>(kMaxSz) ? kMaxSz : static_cast<size_t>(in.max_vram_bytes);
        const size_t max_vram_room = vram_cap > non_cache_metal ? (vram_cap - non_cache_metal) : 0;
        room = std::min(room, max_vram_room);
    }

    return room;
}

enum class MetalHkFlatKvFmt {
    kOther = 0,
    kNvfp4 = 1,
    kQ8_0 = 2,
    kFp16 = 3,
};

namespace detail {

constexpr bool hk_flat_str_eq(const char* a, const char* b) noexcept {
    size_t i = 0;
    while (a[i] != '\0' && b[i] != '\0') {
        if (a[i] != b[i]) return false;
        ++i;
    }
    return a[i] == '\0' && b[i] == '\0';
}

}   // namespace detail

constexpr bool parse_metal_hk_flat_prefill_env(const char* raw) noexcept {
    if (!raw) return false;
    size_t raw_len = 0;
    while (raw[raw_len] != '\0') {
        if (++raw_len >= 32) return false;
    }
    const auto is_ascii_space = [](char c) noexcept {
        return c == ' ' || c == '\t' || c == '\n' || c == '\r' || c == '\v' || c == '\f';
    };
    size_t lo = 0;
    while (lo < raw_len && is_ascii_space(raw[lo])) ++lo;
    size_t hi = raw_len;
    while (hi > lo && is_ascii_space(raw[hi - 1])) --hi;
    const size_t n = hi - lo;
    if (n == 0 || n >= 32) return false;
    char norm[32]{};
    for (size_t i = 0; i < n; ++i) {
        char c = raw[lo + i];
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c + ('a' - 'A'));
        norm[i] = c;
    }
    norm[n] = '\0';
    if (detail::hk_flat_str_eq(norm, "0") || detail::hk_flat_str_eq(norm, "off") ||
        detail::hk_flat_str_eq(norm, "false")) {
        return false;
    }
    if (detail::hk_flat_str_eq(norm, "1") || detail::hk_flat_str_eq(norm, "on") ||
        detail::hk_flat_str_eq(norm, "true") || detail::hk_flat_str_eq(norm, "auto")) {
        return true;
    }
    return false;
}

constexpr bool resolve_metal_hk_flat_prefill_env(const char* raw, bool tier_default) noexcept {
    if (raw == nullptr || raw[0] == '\0') return tier_default;
    return parse_metal_hk_flat_prefill_env(raw);
}

constexpr int64_t metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt fmt) noexcept {
    switch (fmt) {
    case MetalHkFlatKvFmt::kNvfp4: return kMetalHkFlatPrefillMaxRowsNvfp4;
    case MetalHkFlatKvFmt::kQ8_0:  return kMetalHkFlatPrefillMaxRowsQ8;
    case MetalHkFlatKvFmt::kFp16:  return kMetalHkFlatPrefillMaxRowsFp16;
    case MetalHkFlatKvFmt::kOther: return 0;
    }
    return 0;
}

constexpr int64_t metal_hk_flat_prefill_max_rows(MetalHkFlatKvFmt fmt, uint64_t host_ram_bytes) noexcept {
    if (host_ram_bytes > kMetalHkFlatPrefill24GRamMinBytes && fmt == MetalHkFlatKvFmt::kQ8_0) {
        return kMetalHkFlatPrefillMaxRowsQ8_24G;
    }
    return metal_hk_flat_prefill_max_rows(fmt);
}

constexpr size_t metal_hk_flat_prefill_max_bytes(uint64_t host_ram_bytes) noexcept {
    return host_ram_bytes > kMetalHkFlatPrefill24GRamMinBytes ? kMetalHkFlatPrefillMaxBytes_24G
                                                              : kMetalHkFlatPrefillMaxBytes;
}

// Exact prompt rounding without kv_ahead() padding (decode never runs on the ephemeral flat buffer).
constexpr int64_t metal_hk_flat_prefill_target_rows(int64_t end, int64_t kv_grow, int64_t max_context) noexcept {
    if (end <= 0 || kv_grow <= 0 || max_context <= 0) return 0;
    const int64_t clamped_end = end > max_context ? max_context : end;
    const int64_t rem = clamped_end % kv_grow;
    if (rem == 0) return clamped_end;
    const int64_t add = kv_grow - rem;
    if (clamped_end > std::numeric_limits<int64_t>::max() - add) return max_context;
    const int64_t rounded = clamped_end + add;
    return rounded > max_context ? max_context : rounded;
}

struct MetalHkFlatPrefillEligibilityInput {
    bool env_enabled = false;
    bool metal_balanced = false;
    bool kv_grow_enabled = false;
    bool metal_optimize = false;
    bool metal_file_hostkv = false;
    bool kv_cold_fd_open = false;
    bool basinkv = false;
    bool kv_staged = false;
    bool has_kv_cow = false;
    bool split_or_pipeline = false;
    bool freeze_experts = false;
    int batch = 0;
    int n_seqs = 1;
    int kv_ring_base = 0;
    int kv_resident = 0;
    int64_t pos = 0;
    int64_t draft_pos = 0;
    int64_t end = 0;
    int64_t max_context = 0;
    int64_t kv_grow_step = 4096;
    MetalHkFlatKvFmt kv_fmt = MetalHkFlatKvFmt::kOther;
    size_t total_kv_row_bytes = 0;   // sum of b.bytes across all b.per == 1 KV buffers
    bool has_images = false;
    bool elastic_vision_released = false;
    size_t external_reserve_bytes = 0;
    size_t current_kv_bytes = 0;
    size_t reclaimable_headroom_bytes = std::numeric_limits<size_t>::max();
    uint64_t host_ram_bytes = 0;
};

struct MetalHkFlatPrefillEligibilityResult {
    bool eligible = false;
    int64_t target_rows = 0;
    size_t projected_bytes = 0;
    const char* reason = "disabled";
};

constexpr MetalHkFlatPrefillEligibilityResult metal_hk_flat_prefill_eligible(
    const MetalHkFlatPrefillEligibilityInput& in) noexcept {
    if (!in.env_enabled) {
        return {false, 0, 0, "disabled"};
    }
    if (!in.metal_balanced || !in.kv_grow_enabled || !in.metal_optimize) {
        return {false, 0, 0, "requires-metal-balanced"};
    }
    if (!in.metal_file_hostkv || !in.kv_cold_fd_open || in.kv_ring_base <= 0 ||
        in.kv_resident <= in.kv_ring_base) {
        return {false, 0, 0, "requires-file-hostkv"};
    }
    if (in.batch != 0 || in.n_seqs != 1) {
        return {false, 0, 0, "requires-solo"};
    }
    if (in.basinkv || in.kv_staged || in.has_kv_cow || in.split_or_pipeline || in.freeze_experts) {
        return {false, 0, 0, "incompatible-mode"};
    }
    if (in.external_reserve_bytes > 0) {
        return {false, 0, 0, "external-vram-reserve"};
    }
    if (in.has_images && !in.elastic_vision_released) {
        return {false, 0, 0, "resident-vision"};
    }
    if (in.pos < 0 || in.draft_pos < 0 || in.draft_pos > in.pos || (in.pos > 0 && in.pos > in.end)) {
        return {false, 0, 0, "invalid-pos"};
    }
    if (in.kv_fmt == MetalHkFlatKvFmt::kOther) {
        return {false, 0, 0, "unsupported-kv-fmt"};
    }
    if (in.end < kMetalHkFlatPrefillMinRows || (in.end - in.pos) < kMetalHkFlatPrefillMinRows) {
        return {false, 0, 0, "below-min-rows"};
    }
    if (in.max_context <= 0 || in.end > in.max_context) {
        return {false, 0, 0, "exceeds-max-context"};
    }
    if (in.end > metal_hk_flat_prefill_max_rows(in.kv_fmt, in.host_ram_bytes)) {
        return {false, 0, 0, "exceeds-fmt-cap"};
    }
    if (in.total_kv_row_bytes == 0 || in.kv_grow_step <= 0) {
        return {false, 0, 0, "invalid-layout"};
    }
    const int64_t resident_cap = std::min<int64_t>(in.max_context, in.kv_resident);
    const int64_t rounded = metal_hk_flat_prefill_target_rows(in.end, in.kv_grow_step, in.max_context);
    const int64_t target_rows = std::max<int64_t>(resident_cap, rounded);
    if (target_rows <= 0 || target_rows > in.max_context) {
        return {false, 0, 0, "invalid-layout"};
    }
    const uint64_t target_u = static_cast<uint64_t>(target_rows);
    const uint64_t max_rows_fit = static_cast<uint64_t>(std::numeric_limits<size_t>::max() / in.total_kv_row_bytes);
    if (target_u > max_rows_fit) {
        return {false, target_rows, std::numeric_limits<size_t>::max(), "exceeds-byte-cap"};
    }
    const size_t projected_bytes = static_cast<size_t>(target_u) * in.total_kv_row_bytes;
    if (projected_bytes > metal_hk_flat_prefill_max_bytes(in.host_ram_bytes)) {
        return {false, target_rows, projected_bytes, "exceeds-byte-cap"};
    }
    const size_t additional_kv_bytes =
        projected_bytes > in.current_kv_bytes ? (projected_bytes - in.current_kv_bytes) : 0;
    if (additional_kv_bytes > 0) {
        const size_t required_headroom = metal_hk_flat_prefill_required_headroom(additional_kv_bytes);
        if (in.reclaimable_headroom_bytes < required_headroom) {
            return {false, target_rows, projected_bytes, "insufficient-vram-headroom"};
        }
    }
    return {true, target_rows, projected_bytes, "ok"};
}

constexpr bool metal_hk_flat_prefix_needs_cold_hydrate(int64_t live_rows, int64_t ring,
                                                       bool is_draft = false) noexcept {
    return ring > 0 && live_rows > 0 && (live_rows > ring || is_draft);
}

constexpr bool metal_hk_flat_shrink_should_copy_ring(bool dump_cold, int64_t live_rows, int64_t ring,
                                                     bool is_draft = false) noexcept {
    return live_rows > 0 && ring > 0 && (dump_cold || (!is_draft && live_rows <= ring));
}

struct MetalHkRingCopySpan {
    int64_t src_row0 = 0;
    int64_t dst_row0 = 0;
    int64_t n_rows = 0;
};

struct MetalHkRingCopyPlan {
    int count = 0;
    MetalHkRingCopySpan spans[2]{};
    int64_t hot_lo = 0;
    int64_t hot_hi = 0;
};

// Maps hot tail [hot_lo, live_rows) where hot_lo = max(0, live_rows - ring) into wrapped ring slots r % ring
// using at most 2 contiguous spans.
constexpr MetalHkRingCopyPlan metal_hk_plan_ring_seed(int64_t live_rows, int64_t ring) noexcept {
    MetalHkRingCopyPlan plan{};
    if (live_rows <= 0 || ring <= 0) return plan;
    const int64_t hot_lo = live_rows > ring ? (live_rows - ring) : 0;
    const int64_t total = live_rows - hot_lo;
    const int64_t p0 = hot_lo % ring;
    const int64_t n1 = std::min<int64_t>(total, ring - p0);
    const int64_t rem = total - n1;
    plan.hot_lo = hot_lo;
    plan.hot_hi = live_rows;
    plan.spans[0] = {hot_lo, p0, n1};
    plan.count = 1;
    if (rem > 0) {
        plan.spans[1] = {hot_lo + n1, 0, rem};
        plan.count = 2;
    }
    return plan;
}

}   // namespace strata::poly
