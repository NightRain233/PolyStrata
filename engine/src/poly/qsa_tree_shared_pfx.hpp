// engine/src/poly/qsa_tree_shared_pfx.hpp - Opt-in shared-prefix QSA indexer scoring policy and
// descriptor builder for multi-sequence mini-tree verification.
#pragma once

#include "poly_env.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/hw_topo.hpp"
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
#include "cuda_hw_topo.hpp"
#endif

namespace strata::poly {

/// Parse STRATA_METAL_QSA_TREE_SHARED_PFX / STRATA_POLY_QSA_SHARED_PFX value (default OFF): only "1" / "true" / "on" / "yes"
/// (ASCII case-insensitive) enables; unset, empty, "0", "false", "off", "no", and other values return false.
inline bool parse_qsa_tree_shared_pfx_env(const char* raw) noexcept {
    if (!raw || !*raw) return false;
    auto eq_ci = [&](const char* lit) noexcept {
        for (size_t i = 0;; ++i) {
            unsigned char a = static_cast<unsigned char>(raw[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
            if (b == 0) return true;
        }
    };
    return eq_ci("1") || eq_ci("true") || eq_ci("on") || eq_ci("yes");
}

namespace detail {
inline std::atomic<int>& qsa_tree_shared_pfx_override() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}

inline std::atomic<int>& qsa_shared_pfx_override() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
}  // namespace detail

/// Test override for qsa_tree_shared_pfx_enabled(): -1 = read env, 0 = force off, 1 = force on.
inline void set_qsa_tree_shared_pfx_for_test(int v) noexcept {
    detail::qsa_tree_shared_pfx_override().store(v, std::memory_order_relaxed);
}

/// Opt-in toggle for shared-prefix QSA indexer scoring in multi-sequence mini-tree verification
/// (STRATA_METAL_QSA_TREE_SHARED_PFX, default OFF / 0).
inline bool qsa_tree_shared_pfx_enabled() noexcept {
    const int ov = detail::qsa_tree_shared_pfx_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if defined(STRATA_GPU_METAL)
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_TREE_SHARED_PFX");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().qsa_tree_shared_pfx;
#else
    return false;
#endif
}

/// Test override for qsa_shared_pfx_enabled(): -1 = read env, 0 = force off, 1 = force on.
inline void set_qsa_shared_pfx_for_test(int v) noexcept {
    detail::qsa_shared_pfx_override().store(v, std::memory_order_relaxed);
}

/// Toggle for CUDA/HIP grouped shared-prefix QSA indexer scoring in concurrent batch decode
/// (STRATA_POLY_QSA_SHARED_PFX: default ON on verified sm120-96g-linux under STRATA_CUDA_AUTOTUNE;
/// opt-in default OFF on other tiers and HIP).
inline bool qsa_shared_pfx_enabled() noexcept {
    const int ov = detail::qsa_shared_pfx_override().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    const char* raw = strata::poly::env::env_nonempty_str("STRATA_POLY_QSA_SHARED_PFX");
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    return cuda_detail::resolve_cuda_qsa_shared_pfx_enabled(
        raw, cuda_detail::active_cuda_tier_defaults().cuda_qsa_shared_pfx);
#else
    return parse_qsa_tree_shared_pfx_env(raw);
#endif
#else
    return false;
#endif
}

/// Validate and populate a shared-prefix QSA score descriptor (`uniform_committed = 1`) for a
/// multi-sequence mini-tree verification chunk. Returns false on any guard failure so callers can
/// fall back cleanly to the per-sequence QSA scoring loop.
template <typename TreeDescT, typename ScoreDescT, typename RowPosFn>
inline bool build_qsa_tree_shared_pfx_desc(
    int m, int off, int g_off, bool any_pfx, int max_blocks_all,
    const TreeDescT& sub_tdesc,
    const void* const* pools_raw,
    const void* const* pfx_pools_raw,
    const int32_t* pfx_blocks_row,
    RowPosFn&& row_pos_fn,
    const long long* at,
    ScoreDescT& out_desc) noexcept(noexcept(row_pos_fn(0))) {
    out_desc = ScoreDescT{};

    constexpr int kMaxRows = ScoreDescT::kMaxRows;
    constexpr int kMaxSegs = ScoreDescT::kMaxSegs;
    if (m < 2 || m > kMaxRows) return false;
    if (off < 0 || g_off < 0) return false;
    if (sub_tdesc.n_seqs < 2 || sub_tdesc.n_seqs > kMaxSegs) return false;
    if (max_blocks_all <= 0) return false;

    // Verify segments partition [0, m) contiguously with 1 <= rows <= 16 and no overlap.
    uint8_t seen[kMaxRows]{};
    int sum_rows = 0;
    for (int si = 0; si < sub_tdesc.n_seqs; ++si) {
        const int loc = sub_tdesc.first[si];
        const int sr = sub_tdesc.rows[si];
        if (sr < 1 || sr > 16) return false;
        if (loc < 0 || loc > m - sr) return false;
        for (int r = 0; r < sr; ++r) {
            const int t = loc + r;
            if (seen[t] != 0u) return false;
            seen[t] = 1u;
        }
        sum_rows += sr;
    }
    if (sum_rows != m) return false;
    for (int t = 0; t < m; ++t) {
        if (seen[t] == 0u) return false;
    }

    const void* shared_pfx = nullptr;
    int32_t shared_pfx_blocks = 0;
    if (any_pfx) {
        if (!pfx_pools_raw || !pfx_blocks_row) return false;
        shared_pfx = pfx_pools_raw[off];
        shared_pfx_blocks = pfx_blocks_row[off];
        if (!shared_pfx || shared_pfx_blocks <= 0) return false;
        for (int r = 1; r < m; ++r) {
            if (pfx_pools_raw[off + r] != shared_pfx ||
                pfx_blocks_row[off + r] != shared_pfx_blocks) {
                return false;
            }
        }
        if (!pools_raw) {
            if (max_blocks_all > shared_pfx_blocks) return false;
        } else {
            for (int si = 0; si < sub_tdesc.n_seqs; ++si) {
                const int loc = sub_tdesc.first[si];
                const int sr = sub_tdesc.rows[si];
                const void* seg_sfx = pools_raw[off + loc];
                if (max_blocks_all > shared_pfx_blocks && !seg_sfx) return false;
                for (int r = 1; r < sr; ++r) {
                    if (pools_raw[off + loc + r] != seg_sfx) return false;
                }
            }
        }
    } else {
        if (!pools_raw) return false;
        shared_pfx = pools_raw[off];
        if (!shared_pfx) return false;
        for (int r = 1; r < m; ++r) {
            if (pools_raw[off + r] != shared_pfx) return false;
        }
        shared_pfx_blocks = max_blocks_all;
    }

    ScoreDescT desc{};
    desc.pfx_idx_pool = shared_pfx;
    desc.pfx_blocks = shared_pfx_blocks;
    desc.total_rows = m;
    desc.uniform_committed = 1;
    desc.n_segs = sub_tdesc.n_seqs;
    for (int si = 0; si < sub_tdesc.n_seqs; ++si) {
        const int loc = sub_tdesc.first[si];
        desc.seg_first[si] = loc;
        desc.seg_rows[si] = sub_tdesc.rows[si];
        desc.seg_at[si] = at ? (at + static_cast<ptrdiff_t>(2) * (g_off + loc)) : nullptr;
        desc.seg_pos[si] = row_pos_fn(g_off + loc);
        desc.sfx_idx_pool[si] = (any_pfx && pools_raw) ? pools_raw[off + loc] : nullptr;
    }
    out_desc = desc;
    return true;
}

}  // namespace strata::poly
