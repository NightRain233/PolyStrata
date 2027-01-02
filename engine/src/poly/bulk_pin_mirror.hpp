#pragma once

#include "cuda_agg_defer_save.hpp"
#include "cuda_hw_topo.hpp"
#include "cuda_moe_agg.hpp"
#include "poly_env.hpp"

#include <algorithm>
#include <cerrno>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <limits>
#include <unordered_set>
#include <vector>

namespace strata::poly {

struct BulkPinLayerInput {
    int il = 0;
    size_t gu_step = 0;
    size_t d_bytes = 0;
    std::vector<int> cold_experts;
    std::vector<int> lent_experts;
};

struct BulkPinLayerPlan {
    int il = 0;
    size_t gu_step = 0;
    size_t d_bytes = 0;
    std::vector<int> experts;
    size_t n_cold = 0;   // [0, n_cold): cold experts ascending; [n_cold, size): lent experts ascending
    int gu_slab = -1;
    size_t gu_off = 0;
    int d_slab = -1;
    size_t d_off = 0;
};

struct BulkPinSlabPlan {
    size_t bytes = 0;
};

struct BulkPinPlan {
    std::vector<BulkPinSlabPlan> slabs;
    std::vector<BulkPinLayerPlan> layers;
    size_t total_bytes = 0;
    size_t n_cold_included = 0;
    size_t n_lent_included = 0;
};

struct BulkPinDmaRun {
    int j0 = 0;
    int count = 0;
    const uint8_t* src = nullptr;
};

struct BulkPinSlab {
    uint8_t* base = nullptr;
    size_t bytes = 0;
    bool registered = false;
    bool win_valloc = false;
    void* dev_base = nullptr;
    bool mapped = false;
};

struct BulkPinMirror {
    std::vector<BulkPinSlab> slabs;
    int n_layer = 0;
    int n_expert = 0;
    std::vector<const uint8_t*> gu_of;
    std::vector<const uint8_t*> d_of;
    std::vector<const void*> dev_gu_of;
    std::vector<const void*> dev_d_of;
    bool any_mapped = false;
    size_t total_bytes = 0;
    size_t lent_bytes = 0;

    bool empty() const noexcept { return slabs.empty() || gu_of.empty(); }

    const uint8_t* gu(int il, int e) const noexcept {
        if (gu_of.empty() || il < 0 || il >= n_layer || e < 0 || e >= n_expert) return nullptr;
        return gu_of[(size_t) il * (size_t) n_expert + (size_t) e];
    }

    const uint8_t* d(int il, int e) const noexcept {
        if (d_of.empty() || il < 0 || il >= n_layer || e < 0 || e >= n_expert) return nullptr;
        return d_of[(size_t) il * (size_t) n_expert + (size_t) e];
    }

    const void* dev_gu(int il, int e) const noexcept {
        if (dev_gu_of.empty() || il < 0 || il >= n_layer || e < 0 || e >= n_expert) return nullptr;
        return dev_gu_of[(size_t) il * (size_t) n_expert + (size_t) e];
    }

    const void* dev_d(int il, int e) const noexcept {
        if (dev_d_of.empty() || il < 0 || il >= n_layer || e < 0 || e >= n_expert) return nullptr;
        return dev_d_of[(size_t) il * (size_t) n_expert + (size_t) e];
    }

    bool has(int il, int e) const noexcept { return gu(il, e) != nullptr && d(il, e) != nullptr; }

    const uint8_t* const* gu_layer(int il) const noexcept {
        if (gu_of.empty() || il < 0 || il >= n_layer) return nullptr;
        return gu_of.data() + (size_t) il * (size_t) n_expert;
    }

    const uint8_t* const* d_layer(int il) const noexcept {
        if (d_of.empty() || il < 0 || il >= n_layer) return nullptr;
        return d_of.data() + (size_t) il * (size_t) n_expert;
    }

    void clear_metadata() noexcept {
        slabs.clear();
        gu_of.clear();
        d_of.clear();
        dev_gu_of.clear();
        dev_d_of.clear();
        any_mapped = false;
        n_layer = 0;
        n_expert = 0;
        total_bytes = 0;
        lent_bytes = 0;
    }
};

namespace detail {

inline size_t bulk_pin_sat_add(size_t a, size_t b) noexcept {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    return a > kMax - b ? kMax : a + b;
}

inline uint64_t bulk_pin_sat_add_u64(uint64_t a, uint64_t b) noexcept {
    constexpr uint64_t kMax = std::numeric_limits<uint64_t>::max();
    return a > kMax - b ? kMax : a + b;
}

inline size_t bulk_pin_sat_mul(size_t a, size_t b) noexcept {
    constexpr size_t kMax = std::numeric_limits<size_t>::max();
    if (a == 0 || b == 0) return 0;
    return a > kMax / b ? kMax : a * b;
}

inline size_t bulk_pin_align_up(size_t n, size_t align) noexcept {
    if (n == 0 || align <= 1) return n;
    const size_t rem = n % align;
    if (rem == 0) return n;
    return bulk_pin_sat_add(n, align - rem);
}

inline size_t bulk_pin_layer_aligned_bytes(size_t count, size_t gu_step, size_t d_bytes, size_t align) noexcept {
    if (count == 0) return 0;
    const size_t gu_sz = bulk_pin_align_up(bulk_pin_sat_mul(count, gu_step), align);
    const size_t d_sz = bulk_pin_align_up(bulk_pin_sat_mul(count, d_bytes), align);
    return bulk_pin_sat_add(gu_sz, d_sz);
}

}   // namespace detail

inline BulkPinPlan plan_bulk_pin_mirror(const std::vector<BulkPinLayerInput>& layers, size_t cap_bytes,
                                        int max_slabs = 4, size_t align = 4096) {
    BulkPinPlan plan{};
    if (cap_bytes == 0 || layers.empty() || max_slabs <= 0) return plan;
    if (align == 0) align = 1;

    struct CleanLayer {
        int il = 0;
        size_t gu_step = 0;
        size_t d_bytes = 0;
        std::vector<int> cold;
        std::vector<int> lent;
    };

    std::vector<CleanLayer> clean;
    clean.reserve(layers.size());
    for (const BulkPinLayerInput& in : layers) {
        if (in.gu_step == 0 || in.d_bytes == 0) continue;
        CleanLayer cl{};
        cl.il = in.il;
        cl.gu_step = in.gu_step;
        cl.d_bytes = in.d_bytes;

        std::unordered_set<int> seen;
        seen.reserve(in.cold_experts.size() + in.lent_experts.size());
        cl.cold.reserve(in.cold_experts.size());
        for (int e : in.cold_experts) {
            if (e < 0) continue;
            if (seen.insert(e).second) cl.cold.push_back(e);
        }
        cl.lent.reserve(in.lent_experts.size());
        for (int e : in.lent_experts) {
            if (e < 0) continue;
            if (seen.insert(e).second) cl.lent.push_back(e);
        }
        if (cl.cold.empty() && cl.lent.empty()) continue;
        clean.push_back(std::move(cl));
    }
    if (clean.empty()) return plan;

    const size_t n_layers = clean.size();
    auto layer_bytes = [&](size_t i, size_t count) noexcept -> size_t {
        return detail::bulk_pin_layer_aligned_bytes(count, clean[i].gu_step, clean[i].d_bytes, align);
    };

    size_t full_cold_bytes = 0;
    for (size_t i = 0; i < n_layers; ++i) {
        full_cold_bytes = detail::bulk_pin_sat_add(full_cold_bytes, layer_bytes(i, clean[i].cold.size()));
    }

    std::vector<size_t> cold_take(n_layers, 0);
    std::vector<size_t> lent_take(n_layers, 0);
    size_t used_bytes = 0;

    if (full_cold_bytes <= cap_bytes) {
        for (size_t i = 0; i < n_layers; ++i) cold_take[i] = clean[i].cold.size();
        used_bytes = full_cold_bytes;

        // Fill remaining headroom with deduplicated lent experts, round-robin across layers.
        bool progressed = true;
        while (progressed) {
            progressed = false;
            for (size_t i = 0; i < n_layers; ++i) {
                if (lent_take[i] >= clean[i].lent.size()) continue;
                const size_t k = cold_take[i] + lent_take[i];
                const size_t cur_b = layer_bytes(i, k);
                const size_t next_b = layer_bytes(i, k + 1);
                if (next_b == std::numeric_limits<size_t>::max() || next_b < cur_b) continue;
                const size_t delta = next_b - cur_b;
                if (delta <= cap_bytes - used_bytes) {
                    ++lent_take[i];
                    used_bytes += delta;
                    progressed = true;
                }
            }
        }
    } else {
        // Cold experts exceed cap_bytes: distribute proportionally across layers while staying strictly <= cap_bytes.
        std::vector<double> raw_layer(n_layers, 0.0);
        double raw_total = 0.0;
        for (size_t i = 0; i < n_layers; ++i) {
            const double per = (double) clean[i].gu_step + (double) clean[i].d_bytes;
            raw_layer[i] = (double) clean[i].cold.size() * per;
            raw_total += raw_layer[i];
        }
        for (size_t i = 0; i < n_layers; ++i) {
            if (clean[i].cold.empty()) continue;
            const double frac = raw_total > 0.0 ? (raw_layer[i] / raw_total) : 0.0;
            const size_t rem = cap_bytes > used_bytes ? (cap_bytes - used_bytes) : 0;
            const size_t share = (size_t) std::floor((double) cap_bytes * frac);
            const size_t target = std::min<size_t>(rem, share);
            size_t lo = 0, hi = clean[i].cold.size();
            while (lo < hi) {
                const size_t mid = lo + (hi - lo + 1) / 2;
                if (layer_bytes(i, mid) <= target) lo = mid;
                else hi = mid - 1;
            }
            cold_take[i] = lo;
            used_bytes += layer_bytes(i, lo);
        }
        // Reclaim alignment/rounding slack round-robin across layers.
        bool progressed = true;
        while (progressed) {
            progressed = false;
            for (size_t i = 0; i < n_layers; ++i) {
                if (cold_take[i] >= clean[i].cold.size()) continue;
                const size_t cur_b = layer_bytes(i, cold_take[i]);
                const size_t next_b = layer_bytes(i, cold_take[i] + 1);
                if (next_b == std::numeric_limits<size_t>::max() || next_b < cur_b) continue;
                const size_t delta = next_b - cur_b;
                if (delta <= cap_bytes - used_bytes) {
                    ++cold_take[i];
                    used_bytes += delta;
                    progressed = true;
                }
            }
        }
    }

    if (used_bytes == 0) return plan;

    plan.layers.reserve(n_layers);
    for (size_t i = 0; i < n_layers; ++i) {
        const size_t nc = cold_take[i];
        const size_t nl = lent_take[i];
        if (nc + nl == 0) continue;
        BulkPinLayerPlan lp{};
        lp.il = clean[i].il;
        lp.gu_step = clean[i].gu_step;
        lp.d_bytes = clean[i].d_bytes;
        lp.n_cold = nc;
        lp.experts.reserve(nc + nl);
        for (size_t j = 0; j < nc; ++j) lp.experts.push_back(clean[i].cold[j]);
        std::sort(lp.experts.begin(), lp.experts.end());
        for (size_t j = 0; j < nl; ++j) lp.experts.push_back(clean[i].lent[j]);
        std::sort(lp.experts.begin() + (ptrdiff_t) nc, lp.experts.end());
        plan.n_cold_included += nc;
        plan.n_lent_included += nl;
        plan.layers.push_back(std::move(lp));
    }

    if (plan.layers.empty()) return plan;

    // Pack whole per-layer [gu] and [d] planes into 1..max_slabs balanced slabs
    // (~1.5 GiB target per slab when max_slabs >= 8, ~2.5 GiB otherwise).
    const size_t slab_target_unit = (max_slabs >= 8) ? (size_t(3) << 29) : (size_t(5) << 29);
    const size_t raw_target =
        (used_bytes <= std::numeric_limits<size_t>::max() - (slab_target_unit - 1))
            ? (used_bytes + slab_target_unit - 1) / slab_target_unit
            : (size_t) max_slabs;
    int target_slabs = (int) std::clamp<size_t>(raw_target, size_t(1), (size_t) max_slabs);
    target_slabs = std::min<int>(target_slabs, (int) (2 * plan.layers.size()));

    int cur_slab = 0;
    size_t cur_off = 0;
    size_t rem_bytes = used_bytes;
    size_t rem_planes = 2 * plan.layers.size();
    plan.slabs.reserve((size_t) target_slabs);
    plan.slabs.push_back({0});

    auto place_plane = [&](size_t sz, int& out_slab, size_t& out_off) {
        if (cur_slab + 1 < target_slabs && cur_off > 0) {
            const size_t slabs_left = (size_t) (target_slabs - cur_slab);
            const size_t pool_bytes = cur_off + rem_bytes;
            const size_t dyn_target = (pool_bytes + slabs_left - 1) / slabs_left;
            const bool must_advance = rem_planes <= slabs_left - 1;
            const bool over_target = cur_off >= dyn_target;
            const bool closer_if_split = (cur_off + sz > dyn_target) &&
                                         ((cur_off + sz - dyn_target) > (dyn_target - cur_off));
            if (must_advance || over_target || closer_if_split) {
                ++cur_slab;
                cur_off = 0;
                plan.slabs.push_back({0});
            }
        }
        out_slab = cur_slab;
        out_off = cur_off;
        cur_off += sz;
        plan.slabs[(size_t) cur_slab].bytes = cur_off;
        rem_bytes -= sz;
        --rem_planes;
    };

    for (BulkPinLayerPlan& lp : plan.layers) {
        const size_t gu_sz = detail::bulk_pin_align_up(lp.experts.size() * lp.gu_step, align);
        const size_t d_sz = detail::bulk_pin_align_up(lp.experts.size() * lp.d_bytes, align);
        place_plane(gu_sz, lp.gu_slab, lp.gu_off);
        place_plane(d_sz, lp.d_slab, lp.d_off);
    }

    plan.total_bytes = used_bytes;
    return plan;
}

inline bool bulk_pin_layer_registered(const BulkPinLayerPlan& lp, size_t registered_slabs) noexcept {
    return lp.gu_slab >= 0 && (size_t) lp.gu_slab < registered_slabs && lp.d_slab >= 0 &&
           (size_t) lp.d_slab < registered_slabs;
}

inline size_t plan_bulk_pin_keep_prefix(const BulkPinPlan& plan, size_t registered_slabs,
                                        size_t& kept_cold_out, size_t& kept_lent_out,
                                        size_t* used_slabs_out = nullptr,
                                        size_t* kept_lent_bytes_out = nullptr) noexcept {
    kept_cold_out = 0;
    kept_lent_out = 0;
    if (used_slabs_out) *used_slabs_out = 0;
    if (kept_lent_bytes_out) *kept_lent_bytes_out = 0;
    const size_t n_slabs = std::min<size_t>(registered_slabs, plan.slabs.size());
    if (n_slabs == 0) return 0;

    size_t kept_layers = 0;
    size_t used_slabs = 0;
    for (const BulkPinLayerPlan& lp : plan.layers) {
        if (lp.experts.empty() || !bulk_pin_layer_registered(lp, n_slabs)) continue;
        const size_t nc = std::min<size_t>(lp.n_cold, lp.experts.size());
        const size_t nl = lp.experts.size() - nc;
        kept_cold_out += nc;
        kept_lent_out += nl;
        if (kept_lent_bytes_out && nl > 0) {
            const size_t per_exp = detail::bulk_pin_sat_add(lp.gu_step, lp.d_bytes);
            *kept_lent_bytes_out =
                detail::bulk_pin_sat_add(*kept_lent_bytes_out, detail::bulk_pin_sat_mul(nl, per_exp));
        }
        const size_t max_slab = (size_t) std::max(lp.gu_slab, lp.d_slab);
        if (max_slab + 1 > used_slabs) used_slabs = max_slab + 1;
        ++kept_layers;
    }
    if (kept_layers == 0 || used_slabs == 0) return 0;
    if (used_slabs_out) *used_slabs_out = used_slabs;

    size_t kept_bytes = 0;
    for (size_t s = 0; s < used_slabs; ++s) {
        kept_bytes = detail::bulk_pin_sat_add(kept_bytes, plan.slabs[s].bytes);
    }
    return kept_bytes;
}

inline void sort_bulk_pin_cold_experts_by_hotness(
    std::vector<int>& cold_experts,
    int il, int n_expert,
    const std::vector<float>& recent,
    const std::vector<int64_t>& prior,
    const std::vector<int64_t>& use) noexcept {
    if (cold_experts.size() <= 1) return;
    const bool valid_layer =
        (il >= 0 && n_expert > 0 &&
         static_cast<size_t>(il) <= std::numeric_limits<size_t>::max() / static_cast<size_t>(n_expert));
    const size_t base = valid_layer ? static_cast<size_t>(il) * static_cast<size_t>(n_expert) : 0;
    auto idx_of = [&](int e, size_t& out) noexcept -> bool {
        if (!valid_layer || e < 0 || e >= n_expert) return false;
        const size_t ue = static_cast<size_t>(e);
        if (base > std::numeric_limits<size_t>::max() - ue) return false;
        out = base + ue;
        return true;
    };
    auto recent_of = [&](int e) noexcept -> float {
        size_t idx = 0;
        if (!idx_of(e, idx) || idx >= recent.size()) return 0.0f;
        const float r = recent[idx];
        return std::isnan(r) ? 0.0f : r;
    };
    auto total_of = [&](int e) noexcept -> int64_t {
        size_t idx = 0;
        if (!idx_of(e, idx)) return 0;
        const int64_t p = idx < prior.size() ? prior[idx] : 0;
        const int64_t u = idx < use.size() ? use[idx] : 0;
        if (u > 0 && p > std::numeric_limits<int64_t>::max() - u) return std::numeric_limits<int64_t>::max();
        if (u < 0 && p < std::numeric_limits<int64_t>::min() - u) return std::numeric_limits<int64_t>::min();
        return p + u;
    };
    std::sort(cold_experts.begin(), cold_experts.end(), [&](int a, int b) noexcept {
        const float ra = recent_of(a);
        const float rb = recent_of(b);
        if (ra != rb) return ra > rb;
        const int64_t ta = total_of(a);
        const int64_t tb = total_of(b);
        if (ta != tb) return ta > tb;
        return a < b;
    });
}

struct SwapRankThresholds {
    float swap_min = 2.0f;
    float once_min = 1.0f;
};

inline SwapRankThresholds resolve_swap_rank_thresholds(float base_swap_min, float keep,
                                                       bool direct_bulk_swap_active) noexcept {
    if (!direct_bulk_swap_active || !(keep > 0.0f) || keep >= 1.0f) {
        return {base_swap_min, 1.0f};
    }
    // Post-add decay multiplies `recent_` by `keep = exp2(-written / swap_half())`.
    // Scaling thresholds by `keep * (1 - 1e-5f)` restores exact decay-before-add semantics across
    // all decode paths (including AsyncRank & finish_fold_use): 2-use hits (`2*keep`) enter Phase 1,
    // cross-step 2-hits (`>=1.5*keep`) enter Phase 2, and 1-use noise (`1*keep < 1.5*keep`) never
    // evicts warm prior_ residents.
    constexpr float kEps = 1.0f - 1e-5f;
    return {base_swap_min * keep * kEps, 1.5f * keep * kEps};
}

inline int resolve_direct_bulk_swap_budget(int base_swaps, size_t avg_slot_bytes,
                                           bool direct_bulk_swap) noexcept {
    if (!direct_bulk_swap || base_swaps <= 0 || avg_slot_bytes == 0) return base_swaps;
    constexpr size_t kTargetBytes = size_t(36) << 20;
    const size_t by_bytes = kTargetBytes / avg_slot_bytes;
    const int hi = std::max(base_swaps, 28);
    const int capped = by_bytes > static_cast<size_t>(hi) ? hi : static_cast<int>(by_bytes);
    return std::clamp(capped, base_swaps, hi);
}

inline int resolve_direct_bulk_unpinned_cap(int base_swaps, int eff_swaps) noexcept {
    if (eff_swaps <= 0) return 0;
    if (base_swaps > 0 && eff_swaps > base_swaps) return std::min(base_swaps, 8);
    return eff_swaps;
}

inline void sort_experts_by_bulk_pin_ptr(int32_t* first, int32_t* last,
                                         const uint8_t* const* layer_ptrs, int n_expert) {
    if (!first || !last || first >= last) return;
    auto ptr_of = [&](int32_t e) noexcept -> uintptr_t {
        if (!layer_ptrs || e < 0 || e >= n_expert) return 0;
        return reinterpret_cast<uintptr_t>(layer_ptrs[e]);
    };
    std::sort(first, last, [&](int32_t a, int32_t b) noexcept {
        const uintptr_t pa = ptr_of(a);
        const uintptr_t pb = ptr_of(b);
        if ((pa != 0) != (pb != 0)) return pa != 0;   // pinned pointers first, unpinned (null) last
        if (pa != pb) return pa < pb;                 // ascending slab address (cold block, then lent block)
        return a < b;                                 // deterministic ascending expert ID tie-break
    });
}

inline void coalesce_bulk_pin_runs(const int32_t* experts, int m, size_t stride,
                                   const uint8_t* const* layer_ptrs, int n_expert,
                                   std::vector<BulkPinDmaRun>& runs_out,
                                   std::vector<int>* missing_out) {
    runs_out.clear();
    if (missing_out) missing_out->clear();
    if (!experts || m <= 0) return;

    for (int j = 0; j < m; ++j) {
        const int32_t e = experts[j];
        const uint8_t* p = (layer_ptrs && e >= 0 && e < n_expert) ? layer_ptrs[e] : nullptr;
        if (!p) {
            if (missing_out) missing_out->push_back(j);
            continue;
        }
        if (stride > 0 && !runs_out.empty()) {
            BulkPinDmaRun& back = runs_out.back();
            if (back.j0 + back.count == j && back.src + (size_t) back.count * stride == p) {
                ++back.count;
                continue;
            }
        }
        runs_out.push_back({j, 1, p});
    }
}

inline bool is_win_tiered_oversize_bulk_pin(bool win_tiered_cold_cache, bool ple_direct,
                                            uint64_t outside_bytes, uint64_t total_ram_bytes) noexcept {
    // Keep win_tiered_cold_cache (strictly sm120-8g-wddm-32g) active under --ple-direct so
    // oversize (>10 GiB) checkpoints retain cache-less DirectIO bulk_pin_mirror fill and skip
    // the background cold mapper_.
    (void) ple_direct;
    return win_tiered_cold_cache && outside_bytes > (uint64_t(10) << 30) &&
           total_ram_bytes >= (uint64_t(28) << 30);
}

inline bool should_skip_bulk_pin_cold_mapper(bool bulk_pin_direct_active, bool lock_experts) noexcept {
    return bulk_pin_direct_active && !lock_experts;
}

struct WinMirrorFallbackInput {
    bool is_windows = false;
    bool is_sycl = false;
    bool mirror_off = false;
    bool unified = false;
    bool pool = false;
    bool bounded_pinned = false;
    bool moe_tiles = false;
    bool stage = false;
    bool all_cached = false;
    bool split = false;
    int n_trade = 0;
    bool cold_lut_active = false;
    bool bulk_pin_env_off = false;
    bool mirror_explicit_on = false;
    bool lock_experts = false;
    bool win_direct = false;
    int64_t ram_experts_mib = -1;
    bool soft_mmap = false;
    bool ram_experts_cap_asked = false;
    size_t avail = 0;
    bool full_mirror_fit_failed = false;
};

inline bool should_win_mirror_fallback_to_bulk_pin(const WinMirrorFallbackInput& in) noexcept {
    if (!in.is_windows || in.is_sycl || in.mirror_off || !in.unified || in.pool || in.bounded_pinned ||
        !in.moe_tiles || !in.stage || in.all_cached || in.split || in.n_trade < 1 || in.cold_lut_active ||
        in.bulk_pin_env_off) {
        return false;
    }
    if (!in.mirror_explicit_on && !in.lock_experts && !in.win_direct) return false;
    const bool case_a = (in.ram_experts_mib >= 0) && in.soft_mmap && !in.ram_experts_cap_asked;
    const bool case_b = (in.ram_experts_mib == -1) && (in.avail > 0) && in.full_mirror_fit_failed;
    return case_a || case_b;
}

/// Clamp an auto-sized bulk_pin_mirror cap against Windows WDDM's pinned-memory ceiling
/// (`win_wddm_cap`, from win_wddm_mirror_pinned_cap_bytes(..., auto_win_persist=false)).
/// Explicit STRATA_POLY_BULK_PIN_CAP_MIB overrides (`override_mib > 0`) bypass the clamp.
inline constexpr size_t clamp_bulk_pin_cap_to_wddm(size_t cap_bytes, size_t win_wddm_cap,
                                                   uint64_t override_mib = 0) noexcept {
    if (override_mib > 0) return cap_bytes;
    return cap_bytes < win_wddm_cap ? cap_bytes : win_wddm_cap;
}

inline constexpr uint64_t kWinCommitHeadroomBytes = uint64_t(4) << 30;  // 4.0 GiB safe commit headroom

/// Dual physical + pagefile-commit budget for Windows WDDM host allocations.
/// GPU VRAM reduces ullAvailPageFile without reducing ullAvailPhys, so physical floors
/// above 4 GiB (e.g. --conversation-cache-min-free-mib 7168) apply to avail_phys while
/// avail_commit enforces at most commit_headroom (4 GiB). When phys_headroom <= commit_headroom,
/// this is byte-identical to min(avail_phys, avail_commit) - phys_headroom.
inline constexpr uint64_t win_dual_ram_budget_bytes(
    uint64_t avail_phys, uint64_t avail_commit,
    uint64_t phys_headroom,
    uint64_t commit_headroom = kWinCommitHeadroomBytes) noexcept {
    if (avail_phys == 0) return 0;
    const uint64_t phys_budget = avail_phys > phys_headroom ? (avail_phys - phys_headroom) : 0;
    if (avail_commit == 0) return phys_budget;
    const uint64_t eff_commit_headroom = phys_headroom < commit_headroom ? phys_headroom : commit_headroom;
    const uint64_t commit_budget =
        avail_commit > eff_commit_headroom ? (avail_commit - eff_commit_headroom) : 0;
    return phys_budget < commit_budget ? phys_budget : commit_budget;
}

inline constexpr size_t kBulkPinMinPartialBytes = size_t(512) << 20;  // 512 MiB minimum useful partial pin

/// Minimum cap required before activating an auto-sized partial bulk_pin_mirror
/// (override_mib == 0). Prevents sub-512 MiB slivers (e.g. 64 MiB / <1% of cold experts)
/// from paying slab/DirectIO overhead or starving mapped cold warmup; for non-whitelisted
/// partial fallback (`is_partial_fallback == true`), requires >= 80% coverage of `outside_bytes`.
inline constexpr size_t bulk_pin_mirror_min_useful_cap_bytes(size_t outside_bytes,
                                                             uint64_t override_mib = 0,
                                                             bool is_partial_fallback = false) noexcept {
    if (override_mib > 0 || outside_bytes == 0) return 0;
    const size_t sliver_floor =
        outside_bytes < kBulkPinMinPartialBytes ? outside_bytes : kBulkPinMinPartialBytes;
    if (!is_partial_fallback) return sliver_floor;
    const size_t pct80_raw = (outside_bytes / 5u) * 4u + ((outside_bytes % 5u) * 4u + 4u) / 5u;
    const size_t pct80 = pct80_raw < outside_bytes ? pct80_raw : outside_bytes;
    return sliver_floor > pct80 ? sliver_floor : pct80;
}

inline size_t bulk_pin_mirror_cap_bytes_for(uint64_t total_ram_bytes, uint64_t avail_ram_bytes,
                                            bool ple_direct, bool is_windows,
                                            uint64_t override_mib = 0,
                                            uint64_t host_min_free_bytes = 0,
                                            uint64_t outside_bytes = 0,
                                            bool win_tiered_cold_cache = false,
                                            uint64_t avail_commit_bytes = 0) noexcept {
    constexpr uint64_t kMaxSizeT = (uint64_t) std::numeric_limits<size_t>::max();
    if (override_mib > 0) {
        const uint64_t max_mib = kMaxSizeT >> 20;
        return (size_t) (std::min<uint64_t>(override_mib, max_mib) << 20);
    }
    if (is_windows) {
        if (total_ram_bytes == 0) return 0;
        const bool tiered_oversize =
            is_win_tiered_oversize_bulk_pin(win_tiered_cold_cache, ple_direct, outside_bytes, total_ram_bytes);
        const uint64_t win_hard_cap =
            tiered_oversize
                ? (uint64_t(10240) << 20)   // 10.0 GiB: oversize (>10 GiB) cache-less DirectIO bulk_pin cap on 32 GiB Win11
                : (uint64_t(8704) << 20);   // 8.5 GiB: keep >= 1.5 GiB headroom below 10 GiB WDDM cliff
        const uint64_t pct_num = tiered_oversize ? 34u : 27u;
        const uint64_t pct_cap =
            (total_ram_bytes / 100) * pct_num + ((total_ram_bytes % 100) * pct_num) / 100;
        uint64_t cap = std::min<uint64_t>(win_hard_cap, pct_cap);
        const uint64_t base_reserve = ple_direct ? (uint64_t(4) << 30) : (uint64_t(6) << 30);
        constexpr uint64_t kWinConvVisionReserve = uint64_t(3584) << 20;   // 3.5 GiB: conv/prefix + Vision/transient
        constexpr uint64_t kWinPleDirectConvVisionReserve = uint64_t(1536) << 20;  // 1.5 GiB: PLE shard unmapped (0 B Standby/WS)
        constexpr uint64_t kWinBaseSoftFloor = uint64_t(3) << 30;          // 3.0 GiB baseline soft floor
        constexpr uint64_t kWinHighFloorHeadroom = uint64_t(1024) << 20;   // 1.0 GiB above raised floor (matches win_release_cold_keep_floor)
        constexpr uint64_t kWinPartialWsReserve = uint64_t(2048) << 20;    // 2.0 GiB for active unpinned cold WS
        const uint64_t conv_vision_reserve =
            (win_tiered_cold_cache && ple_direct) ? kWinPleDirectConvVisionReserve : kWinConvVisionReserve;
        // Keep floor <= 3.0 GiB byte-identical to baseline; above 3.0 GiB, avoid double-counting
        // OS/desktop/conv-cache headroom already included in the raised floor.
        const uint64_t low_floor_reserve =
            host_min_free_bytes > 0
                ? detail::bulk_pin_sat_add_u64(std::min<uint64_t>(host_min_free_bytes, kWinBaseSoftFloor),
                                               conv_vision_reserve)
                : 0;
        const uint64_t high_floor_reserve =
            host_min_free_bytes > 0 ? detail::bulk_pin_sat_add_u64(host_min_free_bytes, kWinHighFloorHeadroom) : 0;
        const uint64_t floor_reserve =
            host_min_free_bytes > 0 ? std::max<uint64_t>(low_floor_reserve, high_floor_reserve) : 0;
        const uint64_t reserve = std::max<uint64_t>(base_reserve, floor_reserve);
        const bool apply_total_fallback = (host_min_free_bytes > 0) || (total_ram_bytes > (uint64_t(8) << 30));
        if (avail_ram_bytes > 0) {
            const uint64_t avail_headroom = avail_ram_bytes > reserve ? (avail_ram_bytes - reserve) : 0;
            cap = std::min<uint64_t>(cap, avail_headroom);
        } else if (apply_total_fallback) {
            const uint64_t total_headroom = total_ram_bytes > reserve ? (total_ram_bytes - reserve) : 0;
            cap = std::min<uint64_t>(cap, total_headroom);
        }
        if (avail_commit_bytes > 0) {
            const uint64_t commit_reserve = std::min<uint64_t>(base_reserve, kWinCommitHeadroomBytes);
            const uint64_t commit_headroom =
                avail_commit_bytes > commit_reserve ? (avail_commit_bytes - commit_reserve) : 0;
            cap = std::min<uint64_t>(cap, commit_headroom);
        }
        if (outside_bytes > 0 && outside_bytes > cap) {
            const uint64_t low_partial_reserve = detail::bulk_pin_sat_add_u64(
                std::max<uint64_t>(base_reserve, low_floor_reserve), kWinPartialWsReserve);
            const uint64_t high_partial_reserve =
                host_min_free_bytes > 0 ? detail::bulk_pin_sat_add_u64(host_min_free_bytes, kWinPartialWsReserve) : 0;
            const uint64_t partial_reserve = std::max<uint64_t>(low_partial_reserve, high_partial_reserve);
            if (avail_ram_bytes > 0) {
                const uint64_t partial_headroom =
                    avail_ram_bytes > partial_reserve ? (avail_ram_bytes - partial_reserve) : 0;
                cap = std::min<uint64_t>(cap, partial_headroom);
            } else if (apply_total_fallback) {
                const uint64_t total_partial =
                    total_ram_bytes > partial_reserve ? (total_ram_bytes - partial_reserve) : 0;
                cap = std::min<uint64_t>(cap, total_partial);
            }
        }
        return (size_t) std::min<uint64_t>(cap, kMaxSizeT);
    }
    uint64_t cap = 0;
    const uint64_t half_avail = avail_ram_bytes / 2;
    const uint64_t half_total = total_ram_bytes / 2;
    if (avail_ram_bytes > 0 && total_ram_bytes > 0) {
        cap = std::min<uint64_t>(half_avail, half_total);
    } else if (avail_ram_bytes > 0) {
        cap = half_avail;
    } else if (total_ram_bytes > 0) {
        cap = half_total;
    }
    return (size_t) std::min<uint64_t>(cap, kMaxSizeT);
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL)
inline bool bulk_pin_mirror_explicit_env_on() noexcept {
    return env::env_flag_default("STRATA_POLY_BULK_PIN_MIRROR", false, env::BoolParse::ExactOne);
}

inline bool bulk_pin_mirror_explicit_env_off() noexcept {
    const char* v = env::env_nonempty_str("STRATA_POLY_BULK_PIN_MIRROR");
    return v != nullptr && !(v[0] == '1' && v[1] == '\0');
}

inline bool bulk_pin_mirror_enabled() noexcept {
    if (const char* v = env::env_nonempty_str("STRATA_POLY_BULK_PIN_MIRROR")) return v[0] == '1' && v[1] == '\0';
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (env::env_nonempty_str("STRATA_POLY_MIRROR") != nullptr) return false;
    return cuda_detail::active_cuda_tier_defaults().bulk_pin_mirror;
#else
    return false;
#endif
}

inline uint64_t bulk_pin_mirror_cap_mib_env() noexcept {
    const char* v = env::env_str("STRATA_POLY_BULK_PIN_CAP_MIB");
    if (!v || v[0] < '0' || v[0] > '9') return 0;
    errno = 0;
    char* end = nullptr;
    const unsigned long long mib = std::strtoull(v, &end, 10);
    if (errno != 0 || end == v || !end || *end != '\0') return 0;
    return (uint64_t) mib;
}

inline size_t bulk_pin_mirror_cap_bytes(uint64_t total_ram_bytes, uint64_t avail_ram_bytes,
                                        bool ple_direct, uint64_t host_min_free_bytes = 0,
                                        uint64_t outside_bytes = 0,
                                        bool allow_tiered_cold = true,
                                        uint64_t avail_commit_bytes = 0) noexcept {
#ifdef _WIN32
    constexpr bool kIsWin = true;
#else
    constexpr bool kIsWin = false;
#endif
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool win_tiered_cold_cache =
        allow_tiered_cold && cuda_detail::cuda_autotune_enabled() &&
        cuda_detail::active_cuda_tier_defaults().win_tiered_cold_cache;
#else
    (void) allow_tiered_cold;
    const bool win_tiered_cold_cache = false;
#endif
    return bulk_pin_mirror_cap_bytes_for(total_ram_bytes, avail_ram_bytes, ple_direct, kIsWin,
                                         bulk_pin_mirror_cap_mib_env(), host_min_free_bytes, outside_bytes,
                                         win_tiered_cold_cache, avail_commit_bytes);
}
#endif

inline size_t bulk_pin_cuda_agg_loan_bytes(bool cuda_moe_agg_on, bool all_cached, bool split,
                                           int win_outer_cap, int max_rows, int n_embd,
                                           int tail_floats, int n_used, int n_expert,
                                           int rr_cap, size_t xq_bytes, size_t part_floats,
                                           bool defer_save, size_t ids_tail = 128,
                                           bool need_xn_buf = false,
                                           size_t wup_cache_bytes = 0u) noexcept {
    if (!cuda_moe_agg_on || all_cached || split) return 0;
    if (max_rows <= 0 || n_embd <= 0 || n_used <= 0 || n_expert <= 0 || rr_cap <= 0) return 0;
    const bool win_outer = (win_outer_cap > 0);
    const int eff_win_rows =
        win_outer ? std::max(win_outer_cap, max_rows) : std::max(kCudaAggMaxWindow, max_rows);
    const int64_t packs64 =
        (static_cast<int64_t>(eff_win_rows) + static_cast<int64_t>(max_rows) - 1) / static_cast<int64_t>(max_rows);
    const int max_win_packs =
        win_outer ? static_cast<int>(std::clamp<int64_t>(packs64, 2, std::numeric_limits<int>::max()))
                  : kCudaAggMaxPacksPerWin;
    const CudaAggVramLayout lay = compute_cuda_agg_vram_layout(
        eff_win_rows, n_embd, tail_floats, n_used, n_expert, rr_cap, ids_tail, xq_bytes,
        /*single_window=*/false, max_win_packs, part_floats, win_outer, need_xn_buf,
        /*use_bf16_r=*/false, wup_cache_bytes);
    if (lay.total_bytes == 0) return 0;
    return defer_save ? detail::bulk_pin_sat_add(lay.total_bytes, kCudaAggSaveSnapTotalBytes) : lay.total_bytes;
}

/// Estimates KV-growth eviction margin (up to min(max_context, 65536) tokens, capped at 640 MiB) to include
/// in bulk_pin_mirror lent-expert coverage on high-RAM (>=48 GiB) partial-cache tiers with cuda_agg_loan.
inline size_t bulk_pin_kv_growth_margin_bytes(bool bulk_pin_cuda_agg_loan, bool cuda_moe_agg_on,
                                              bool all_cached, bool split, int max_context,
                                              size_t kv_step_b, uint64_t total_ram_bytes,
                                              int64_t kv_grow_tokens = 4096) noexcept {
    if (!bulk_pin_cuda_agg_loan || !cuda_moe_agg_on || all_cached || split) return 0;
    if (total_ram_bytes < (uint64_t(48) << 30) || max_context <= 0 || kv_step_b == 0 || kv_grow_tokens <= 0) return 0;
    const int64_t target_tok = std::min<int64_t>(static_cast<int64_t>(max_context), int64_t(65536));
    const int64_t steps = (target_tok + kv_grow_tokens - 1) / kv_grow_tokens;
    constexpr size_t kCap = size_t(640) << 20;
    const size_t raw = detail::bulk_pin_sat_mul(static_cast<size_t>(steps), kv_step_b);
    return std::min<size_t>(raw, kCap);
}

inline bool direct_bulk_swap_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().direct_bulk_swap && bulk_pin_mirror_enabled();
#else
    return false;
#endif
}

}   // namespace strata::poly
