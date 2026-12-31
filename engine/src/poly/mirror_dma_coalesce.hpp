#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>

namespace strata::poly {

struct MirrorDmaRun {
    int j0 = 0;
    int count = 0;
    const uint8_t* src = nullptr;
};

struct MirrorSlabRange {
    const uint8_t* base = nullptr;
    size_t bytes = 0;
};

inline bool mirror_ptr_in_slab(const uint8_t* p, size_t span, const MirrorSlabRange& s) noexcept {
    if (!p || !s.base || s.bytes == 0 || span > s.bytes) return false;
    const uintptr_t p_addr = reinterpret_cast<uintptr_t>(p);
    const uintptr_t base_addr = reinterpret_cast<uintptr_t>(s.base);
    if (p_addr < base_addr) return false;
    const size_t off = static_cast<size_t>(p_addr - base_addr);
    return off <= s.bytes - span;
}

// Sort [first, last) with non-null mirror pointers first, ascending mirror address, null pointers last,
// tie-breaking by ascending expert ID (matches sort_experts_by_bulk_pin_ptr semantics).
inline void sort_experts_by_mirror_ptr(int32_t* first, int32_t* last, const uint8_t* const* layer_ptrs,
                                       int n_expert) noexcept {
    if (!first || !last || first >= last) return;
    auto ptr_of = [&](int32_t e) noexcept -> uintptr_t {
        if (!layer_ptrs || e < 0 || e >= n_expert) return 0;
        return reinterpret_cast<uintptr_t>(layer_ptrs[e]);
    };
    std::sort(first, last, [&](int32_t a, int32_t b) noexcept {
        const uintptr_t pa = ptr_of(a);
        const uintptr_t pb = ptr_of(b);
        if ((pa != 0) != (pb != 0)) return pa != 0;
        if (pa != pb) return pa < pb;
        return a < b;
    });
}

// Coalesce contiguous fixed-stride mirror_of_ slots into multi-expert 2D DMA runs.
// When mirror_stride == 0, coalescing is disabled and every mirrored expert emits a count==1 run.
// When slabs != nullptr && n_slabs > 0, runs never cross separate registration slab boundaries even
// if two slabs happen to land at adjacent virtual addresses.
inline void coalesce_mirror_dma_runs(const int32_t* experts, int m, size_t mirror_stride,
                                     const uint8_t* const* layer_ptrs, int n_expert,
                                     std::vector<MirrorDmaRun>& runs_out, std::vector<int>* missing_out,
                                     const MirrorSlabRange* slabs = nullptr, size_t n_slabs = 0) {
    runs_out.clear();
    if (missing_out) missing_out->clear();
    if (!experts || m <= 0) return;

    constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();
    const bool check_slabs = (mirror_stride > 0 && slabs != nullptr && n_slabs > 0);
    auto find_slab = [&](const uint8_t* p) noexcept -> size_t {
        for (size_t i = 0; i < n_slabs; ++i) {
            if (mirror_ptr_in_slab(p, mirror_stride, slabs[i])) return i;
        }
        return n_slabs;
    };

    size_t active_slab = n_slabs;
    for (int j = 0; j < m; ++j) {
        const int32_t e = experts[j];
        const uint8_t* const p = (layer_ptrs && e >= 0 && e < n_expert) ? layer_ptrs[e] : nullptr;
        if (!p) {
            if (missing_out) missing_out->push_back(j);
            continue;
        }
        if (mirror_stride > 0 && !runs_out.empty()) {
            MirrorDmaRun& back = runs_out.back();
            const uintptr_t p_addr = reinterpret_cast<uintptr_t>(p);
            const uintptr_t b_addr = reinterpret_cast<uintptr_t>(back.src);
            const bool same_slab =
                !check_slabs || (active_slab < n_slabs && mirror_ptr_in_slab(p, mirror_stride, slabs[active_slab]));
            if (same_slab && back.j0 + back.count == j && p_addr >= b_addr &&
                static_cast<size_t>(back.count) <= kSizeMax / mirror_stride &&
                static_cast<size_t>(p_addr - b_addr) == static_cast<size_t>(back.count) * mirror_stride) {
                ++back.count;
                continue;
            }
        }
        runs_out.push_back({j, 1, p});
        if (check_slabs) active_slab = find_slab(p);
    }
}

}  // namespace strata::poly
