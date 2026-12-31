// src/poly/qwen4_hip_ple_helper.hpp - HIP deduplicated + mincore-aware PLE gather helper.
//
// Deduplicates identical ple_idx_ rows (e.g. shared-prompt multi-user decode), probes OS page
// residency via mincore() on Linux, runs inline prefetch+dequant when warm (<= 16 uniq on Linux,
// <= 64 uniq on Win32 WDDM via HipHwTopo), and parallelizes across all (n_uniq * n_heads) heads
// whenever any page is cold on NVMe so page faults overlap across NVMe queues.
#pragma once

#include "hip_hw_topo.hpp"

#include <cstdint>
#include <cstring>

#if defined(__linux__)
#include <sys/mman.h>
#endif

namespace strata::poly::hip_detail {

template <class GatherFn, class DequantTokFn, class DequantHeadFn>
inline void hip_prepare_ple_dedup(const uint8_t* ple_table, const int64_t* ple_idx, float* emb_dst,
                                  int n, int ple_n_heads, int ple_head_dim, int ple_dim,
                                  size_t ple_row_bytes, size_t os_page_bytes, bool is_windows,
                                  bool has_gather, GatherFn&& run_gather,
                                  DequantTokFn&& dequant_tok, DequantHeadFn&& dequant_head) {
    if (n <= 0 || n > 64) return;
    int rep[64];
    int uniq[64];
    int n_uniq = 0;
    const size_t idx_bytes = static_cast<size_t>(ple_n_heads) * sizeof(int64_t);
    for (int t = 0; t < n; ++t) {
        rep[t] = t;
        const int64_t* it = ple_idx + static_cast<size_t>(t) * static_cast<size_t>(ple_n_heads);
        for (int j = 0; j < n_uniq; ++j) {
            const int u = uniq[j];
            if (std::memcmp(it, ple_idx + static_cast<size_t>(u) * static_cast<size_t>(ple_n_heads), idx_bytes) == 0) {
                rep[t] = u;
                break;
            }
        }
        if (rep[t] == t) uniq[n_uniq++] = t;
    }

    const int total_heads = n_uniq * ple_n_heads;
    bool any_cold = false;
#if defined(__linux__)
    if (has_gather && total_heads >= 2 && os_page_bytes >= 512u && (os_page_bytes & (os_page_bytes - 1u)) == 0u) {
        const size_t page_mask = ~(os_page_bytes - 1u);
        unsigned char vec[2];
        for (int j = 0; j < n_uniq && !any_cold; ++j) {
            const int64_t* idx = ple_idx + static_cast<size_t>(uniq[j]) * static_cast<size_t>(ple_n_heads);
            for (int h = 0; h < ple_n_heads; ++h) {
                const uintptr_t addr =
                    reinterpret_cast<uintptr_t>(ple_table + static_cast<size_t>(idx[h]) * ple_row_bytes);
                const uintptr_t p0 = addr & page_mask;
                const size_t span = (addr - p0) + ple_row_bytes;
                const size_t n_pg = (span + os_page_bytes - 1u) / os_page_bytes;
                if (n_pg <= 2u && ::mincore(reinterpret_cast<void*>(p0), span, vec) == 0) {
                    if ((vec[0] & 1u) == 0u || (n_pg == 2u && (vec[1] & 1u) == 0u)) {
                        any_cold = true;
                        break;
                    }
                }
            }
        }
    }
#else
    (void) os_page_bytes;
#endif

    const int inline_uniq = hip_warm_ple_inline_uniq(is_windows);
    if ((!any_cold && n_uniq <= inline_uniq) || !has_gather || total_heads < 2) {
#if defined(__GNUC__) || defined(__clang__)
        for (int j = 0; j < n_uniq; ++j) {
            const int64_t* idx = ple_idx + static_cast<size_t>(uniq[j]) * static_cast<size_t>(ple_n_heads);
            for (int h = 0; h < ple_n_heads; ++h) {
                __builtin_prefetch(ple_table + static_cast<size_t>(idx[h]) * ple_row_bytes, 0, 0);
            }
        }
#endif
        for (int j = 0; j < n_uniq; ++j) dequant_tok(uniq[j]);
    } else {
        run_gather(total_heads, [&](int task) {
            const int j = task / ple_n_heads;
            const int h = task % ple_n_heads;
            const int t = uniq[j];
            const int64_t row = ple_idx[static_cast<size_t>(t) * static_cast<size_t>(ple_n_heads) + static_cast<size_t>(h)];
            const uint8_t* src = ple_table + static_cast<size_t>(row) * ple_row_bytes;
            float* dst = emb_dst + static_cast<size_t>(t) * static_cast<size_t>(ple_dim) +
                         static_cast<size_t>(h) * static_cast<size_t>(ple_head_dim);
            dequant_head(src, dst);
        });
    }

    for (int t = 0; t < n; ++t) {
        if (rep[t] != t) {
            std::memcpy(emb_dst + static_cast<size_t>(t) * static_cast<size_t>(ple_dim),
                        emb_dst + static_cast<size_t>(rep[t]) * static_cast<size_t>(ple_dim),
                        static_cast<size_t>(ple_dim) * sizeof(float));
        }
    }
}

}  // namespace strata::poly::hip_detail
