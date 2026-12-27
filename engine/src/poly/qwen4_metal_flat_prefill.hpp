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

enum class MetalHkFlatKvFmt {
    kOther = 0,
    kNvfp4 = 1,
    kQ8_0 = 2,
    kFp16 = 3,
};

inline bool parse_metal_hk_flat_prefill_env(const char* raw) noexcept {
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
    if (std::strcmp(norm, "0") == 0 || std::strcmp(norm, "off") == 0 || std::strcmp(norm, "false") == 0) {
        return false;
    }
    if (std::strcmp(norm, "1") == 0 || std::strcmp(norm, "on") == 0 || std::strcmp(norm, "true") == 0 ||
        std::strcmp(norm, "auto") == 0) {
        return true;
    }
    return false;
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
    if (in.pos != 0 || in.draft_pos != 0) {
        return {false, 0, 0, "non-cold-pos"};
    }
    if (in.kv_fmt == MetalHkFlatKvFmt::kOther) {
        return {false, 0, 0, "unsupported-kv-fmt"};
    }
    if (in.end < kMetalHkFlatPrefillMinRows) {
        return {false, 0, 0, "below-min-rows"};
    }
    if (in.max_context <= 0 || in.end > in.max_context) {
        return {false, 0, 0, "exceeds-max-context"};
    }
    if (in.end > metal_hk_flat_prefill_max_rows(in.kv_fmt)) {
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
    if (projected_bytes > kMetalHkFlatPrefillMaxBytes) {
        return {false, target_rows, projected_bytes, "exceeds-byte-cap"};
    }
    return {true, target_rows, projected_bytes, "ok"};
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
