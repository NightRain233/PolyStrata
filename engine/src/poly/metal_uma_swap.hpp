#pragma once

#include <cstddef>
#include <cstring>

namespace strata::poly {

// Parse opt-in STRATA_METAL_UMA_SWAP env var (default OFF = false):
//   - unset / "" / "0" / "off" / "false" (case-insensitive, trimmed): false
//   - "1" / "on" / "true" (case-insensitive, trimmed): true
//   - invalid / unknown values: fail safe to false
inline bool parse_metal_uma_swap_env(const char* raw) noexcept {
    if (!raw) return false;
    while (*raw == ' ' || *raw == '\t' || *raw == '\r' || *raw == '\n') ++raw;
    const char* end = raw;
    while (*end != '\0') ++end;
    while (end > raw && (end[-1] == ' ' || end[-1] == '\t' || end[-1] == '\r' || end[-1] == '\n')) --end;
    const size_t len = static_cast<size_t>(end - raw);
    if (len == 0 || len >= 16) return false;

    char buf[16];
    for (size_t i = 0; i < len; ++i) {
        buf[i] = (raw[i] >= 'A' && raw[i] <= 'Z') ? static_cast<char>(raw[i] - 'A' + 'a') : raw[i];
    }
    buf[len] = '\0';

    return std::strcmp(buf, "1") == 0 || std::strcmp(buf, "on") == 0 || std::strcmp(buf, "true") == 0;
}

// Direct UMA host writes apply only when STRATA_METAL_UMA_SWAP is enabled, the destination slot has
// a unified host_view, and the swap does not need a D2H copy back into a mirror spare on swap_st_.
constexpr bool should_use_metal_uma_swap(bool enabled, bool has_host_view, bool has_spare) noexcept {
    return enabled && has_host_view && !has_spare;
}

// When UMA direct swap is active for a pair, only the first UMA pair dispatched in a follow() batch
// needs to record s->freed on st_ (synced once on follower_ before any subsequent slot in the batch);
// legacy/non-UMA pairs continue recording per-swap.
constexpr bool should_record_metal_uma_freed_fence(
    bool uma_swap_enabled, bool has_freed_event, bool batch_already_recorded) noexcept {
    return has_freed_event && (!uma_swap_enabled || !batch_already_recorded);
}

// Prefer uncached pread (F_NOCACHE) for direct UMA disk reads whenever uncached staging or pooling
// is active so swapped experts avoid macOS UBC page-cache thrashing.
constexpr bool metal_uma_swap_use_uncached_read(bool stage_uncached, bool pool_uncached) noexcept {
    return stage_uncached || pool_uncached;
}

}  // namespace strata::poly
