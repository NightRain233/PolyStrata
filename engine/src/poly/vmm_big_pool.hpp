#pragma once
// src/poly/vmm_big_pool.hpp - Opt-in two-tier CUDA VMM handle pool policy and accounting helpers.
//
// Keeps 2 MiB (`pg_`) handles for small KV/index/tail mappings while backing bulk slabs
// (`arena_`, `stage_map_`, `prompt_map_`, `work_map_`, `carry_map_`) with larger handles
// (`pg_big_`, default 16 MiB) when STRATA_POLY_VMM_BIG_POOL=1. Pure C++17 header with zero
// platform or GPU runtime dependencies so standalone host unit tests exercise the exact logic.

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>

namespace strata::poly {

constexpr size_t kVmmBigPoolDefaultMib = 16;
constexpr size_t kVmmBigPoolMinMib = 8;
constexpr size_t kVmmBigPoolMaxMib = 64;

inline bool parse_vmm_big_pool_enabled(const char* val) noexcept {
    return val != nullptr && val[0] == '1' && val[1] == '\0';
}

inline bool vmm_big_pool_enabled() noexcept {
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_VMM_BIG_POOL"))
        return parse_vmm_big_pool_enabled(v);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().vmm_big_pool;
#else
    return false;
#endif
}

inline size_t parse_vmm_big_pool_size_bytes(bool enabled, const char* mib_val, size_t small_pg) noexcept {
    if (!enabled || small_pg == 0) return 0;
    size_t mib = kVmmBigPoolDefaultMib;
    if (mib_val != nullptr && mib_val[0] != '\0') {
        bool all_digits = true;
        unsigned long long parsed = 0;
        bool overflow = false;
        for (const char* p = mib_val; *p != '\0'; ++p) {
            if (*p < '0' || *p > '9') {
                all_digits = false;
                break;
            }
            const unsigned digit = static_cast<unsigned>(*p - '0');
            if (parsed > (std::numeric_limits<unsigned long long>::max() - digit) / 10ull) {
                overflow = true;
            } else {
                parsed = parsed * 10ull + digit;
            }
        }
        if (all_digits && (overflow || parsed > 0)) {
            if (overflow || parsed > kVmmBigPoolMaxMib) {
                mib = kVmmBigPoolMaxMib;
            } else if (parsed < kVmmBigPoolMinMib) {
                mib = kVmmBigPoolMinMib;
            } else {
                size_t p2 = kVmmBigPoolMinMib;
                while ((p2 << 1) <= static_cast<size_t>(parsed) && (p2 << 1) <= kVmmBigPoolMaxMib) {
                    p2 <<= 1;
                }
                mib = p2;
            }
        }
    }
    const size_t big_bytes = mib << 20;
    if (big_bytes <= small_pg || (big_bytes % small_pg) != 0) return 0;
    return big_bytes;
}

inline size_t vmm_big_pool_size_bytes(size_t small_pg) noexcept {
    if (!vmm_big_pool_enabled()) return 0;
    return parse_vmm_big_pool_size_bytes(true, strata::poly::env::env_str("STRATA_POLY_VMM_BIG_MIB"), small_pg);
}

constexpr size_t kVmmBigPoolSmallReserveMaxBytes = size_t(64) << 20;

/// Computes the target `vpool_` small-handle reserve before claiming `big_pg` handles.
/// Kept tight (<= 64 MiB) so bulk `arena_` mappings stay backed by `big_pg` handles;
/// KV growth beyond this reserve transparently splits `big_pg` handles on demand.
inline size_t compute_vmm_small_reserve_bytes(size_t kv_total_reserved) noexcept {
    if (kv_total_reserved == 0) return kVmmBigPoolSmallReserveMaxBytes;
    return std::min<size_t>(kv_total_reserved, kVmmBigPoolSmallReserveMaxBytes);
}

/// Computes how many `small_pg` bytes to map at the bottom (lowest offset) of `arena_` before
/// mapping `big_pg` handles at the top/shrinkable tail, so LIFO `vmm_unmap()` (which pops from
/// `pieces.back()`) unmaps `big_pg` handles instead of `small_pg` handles.
inline size_t plan_vmm_arena_small_head_bytes(size_t need_bytes, size_t avail_small,
                                              size_t avail_big, size_t small_pg,
                                              size_t big_pg) noexcept {
    if (need_bytes == 0 || small_pg == 0 || big_pg <= small_pg || (big_pg % small_pg) != 0) return 0;
    const size_t need_units = (need_bytes / small_pg) + ((need_bytes % small_pg) != 0 ? 1 : 0);
    const size_t ratio = big_pg / small_pg;
    const size_t n_big = std::min(need_units / ratio, avail_big);
    const size_t small_need_units = need_units - n_big * ratio;
    if (small_need_units == 0) return 0;
    const size_t rem_big = avail_big - n_big;
    size_t avail_small_units = avail_small;
    if (rem_big > 0) {
        if (rem_big > (std::numeric_limits<size_t>::max() - avail_small_units) / ratio) {
            avail_small_units = std::numeric_limits<size_t>::max();
        } else {
            avail_small_units += rem_big * ratio;
        }
    }
    return std::min(small_need_units, avail_small_units) * small_pg;
}

struct VmmClaimSplit {
    size_t n_small = 0;
    size_t n_big = 0;
};

/// Splits a `claim_bytes` pool claim into `small_pg` and `big_pg` handle counts.
/// First tops `cur_small_bytes` up toward `small_reserve_bytes`, then claims `big_pg` handles,
/// then fills any trailing `< big_pg` remainder with `small_pg` handles so total claimed bytes
/// equals `(claim_bytes / small_pg) * small_pg` with zero rounding loss.
inline VmmClaimSplit plan_vmm_pool_claim(size_t claim_bytes, size_t cur_small_bytes,
                                         size_t small_reserve_bytes, size_t small_pg,
                                         size_t big_pg) noexcept {
    VmmClaimSplit out{};
    if (small_pg == 0 || claim_bytes < small_pg) return out;
    const size_t max_small = claim_bytes / small_pg;
    const size_t usable = max_small * small_pg;
    if (big_pg <= small_pg || (big_pg % small_pg) != 0) {
        out.n_small = max_small;
        return out;
    }
    const size_t shortfall =
        cur_small_bytes < small_reserve_bytes ? (small_reserve_bytes - cur_small_bytes) : 0;
    const size_t reserve_handles = (shortfall / small_pg) + ((shortfall % small_pg) != 0 ? 1 : 0);
    const size_t small_first = std::min(reserve_handles, max_small);
    const size_t rem = usable - small_first * small_pg;
    const size_t n_big = rem / big_pg;
    const size_t tail = rem - n_big * big_pg;
    const size_t small_tail = tail / small_pg;
    out.n_small = small_first + small_tail;
    out.n_big = n_big;
    return out;
}

struct VmmMapPlan {
    size_t n_big = 0;
    size_t n_small = 0;
    size_t n_big_to_split = 0;
    bool ok = false;
};

/// Plans how to serve `need_bytes` from `avail_small` (`small_pg`) and `avail_big` (`big_pg`) handles.
/// Bulk regions (`allow_big == true`) take `big_pg` handles first and `small_pg` for the remainder;
/// small regions (`allow_big == false`) take only `small_pg` handles, transparently splitting `big_pg`
/// handles on demand if `avail_small` is exhausted. Guarantees 100% fungibility whenever total pool
/// bytes cover `need_bytes`.
inline VmmMapPlan plan_vmm_map_pieces(size_t need_bytes, bool allow_big, size_t avail_small,
                                      size_t avail_big, size_t small_pg, size_t big_pg) noexcept {
    VmmMapPlan out{};
    if (need_bytes == 0) {
        out.ok = true;
        return out;
    }
    if (small_pg == 0) return out;
    const size_t need_units = (need_bytes / small_pg) + ((need_bytes % small_pg) != 0 ? 1 : 0);
    const bool valid_big = (big_pg > small_pg) && ((big_pg % small_pg) == 0);
    const size_t ratio = valid_big ? (big_pg / small_pg) : 0;
    const size_t eff_avail_big = valid_big ? avail_big : 0;
    const bool eff_allow_big = allow_big && valid_big;

    bool has_enough = false;
    if (avail_small >= need_units) {
        has_enough = true;
    } else if (ratio > 0) {
        const size_t deficit = need_units - avail_small;
        const size_t need_big_for_deficit = (deficit - 1) / ratio + 1;
        has_enough = (eff_avail_big >= need_big_for_deficit);
    }
    if (!has_enough) return out;

    size_t n_big = 0;
    size_t n_small = need_units;
    if (eff_allow_big) {
        n_big = std::min(need_units / ratio, eff_avail_big);
        n_small = need_units - n_big * ratio;
    }
    size_t n_big_to_split = 0;
    if (n_small > avail_small) {
        const size_t shortfall = n_small - avail_small;
        if (ratio == 0) return out;
        n_big_to_split = (shortfall - 1) / ratio + 1;
        if (n_big_to_split > eff_avail_big - n_big) return out;
    }

    out.n_big = n_big;
    out.n_small = n_small;
    out.n_big_to_split = n_big_to_split;
    out.ok = true;
    return out;
}

struct VmmReleasePlan {
    size_t n_big = 0;                ///< Whole big_pg handles to release directly from vpool_big_.
    size_t n_small = 0;              ///< Existing small_pg handles to release from vpool_.
    size_t n_big_to_split = 0;       ///< Big handles to split (0 or 1) to serve a capped tail without overshoot.
    size_t n_small_after_split = 0;  ///< Small handles to release from the split big handle.
};

/// Plans how to release `target_bytes` back to the OS without exceeding `max_bytes` when capped.
/// - Uncapped (`max_bytes == SIZE_MAX`): releases `big_pg` handles while `rem >= big_pg`, then
///   `small_pg` handles, and finally 1 additional `big_pg` handle if `rem > 0` after small handles
///   are exhausted.
/// - Capped (`max_bytes < SIZE_MAX`): never overshoots `max_bytes`. Releases whole `big_pg` handles
///   up to `min(target_bytes, max_bytes) / big_pg`, then existing `small_pg` handles up to
///   `room / small_pg`. If `rem > 0` still remains and `room >= small_pg` with a spare `big_pg`
///   handle available, either releases 1 whole `big_pg` handle (if `take == ratio` fits in `room`)
///   or splits 1 `big_pg` handle and releases `take` small handles, leaving the rest in `vpool_`.
inline VmmReleasePlan plan_vmm_pool_release(size_t target_bytes, size_t avail_small,
                                            size_t avail_big, size_t small_pg,
                                            size_t big_pg,
                                            size_t max_bytes = std::numeric_limits<size_t>::max()) noexcept {
    VmmReleasePlan out{};
    if (target_bytes == 0 || small_pg == 0 || max_bytes == 0) return out;
    const bool capped = (max_bytes < std::numeric_limits<size_t>::max());
    const size_t eff_target = std::min(target_bytes, max_bytes);

    if (big_pg <= small_pg || (big_pg % small_pg) != 0) {
        const size_t want = (eff_target / small_pg) + ((eff_target % small_pg) != 0 ? 1 : 0);
        const size_t lim = capped ? std::min(want, max_bytes / small_pg) : want;
        out.n_small = std::min(lim, avail_small);
        return out;
    }

    size_t n_big = std::min(eff_target / big_pg, avail_big);
    size_t released = n_big * big_pg;
    size_t rem = eff_target - released;
    size_t room = capped ? (max_bytes - released) : std::numeric_limits<size_t>::max();

    size_t n_small = 0;
    if (rem > 0 && avail_small > 0 && (!capped || room >= small_pg)) {
        const size_t want_small = (rem / small_pg) + ((rem % small_pg) != 0 ? 1 : 0);
        const size_t lim_small = capped ? std::min(want_small, room / small_pg) : want_small;
        n_small = std::min(lim_small, avail_small);
        const size_t small_freed = n_small * small_pg;
        released += small_freed;
        rem = rem > small_freed ? (rem - small_freed) : 0;
        if (capped) room = max_bytes - released;
    }

    if (rem > 0 && n_big < avail_big) {
        if (!capped) {
            ++n_big;
        } else if (room >= small_pg) {
            const size_t ratio = big_pg / small_pg;
            const size_t want_split = (rem / small_pg) + ((rem % small_pg) != 0 ? 1 : 0);
            const size_t take_split = std::min({want_split, room / small_pg, ratio});
            if (take_split == ratio) {
                ++n_big;
            } else if (take_split > 0) {
                out.n_big_to_split = 1;
                out.n_small_after_split = take_split;
            }
        }
    }
    out.n_big = n_big;
    out.n_small = n_small;
    return out;
}

}  // namespace strata::poly
