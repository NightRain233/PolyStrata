// src/poly/canon_wkey.hpp - canonical whole-step CUDA Graph cache keys for multi-segment batch attention.
//
// Legacy step_impl() / step_windows() wkeys pack per-row, per-layer head_key() values (up to 64 rows x 41 layers),
// so any single sequence crossing a room_key() power-of-two boundary invalidates the whole-step graph.
// On CUDA/HIP multi-segment batch attention (Qwen4::attn_rows() with q4_multi_seg_attn_enabled()), every attention
// layer only depends on the batch-wide maximum room_key (determining max_sized and any_sparse) plus sequence/CoW
// mapping, while GDN layers do not depend on per-row positions.  Opt-in via STRATA_POLY_CUDA_CANON_WKEY=1.
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

namespace strata::poly {

// Distinct namespace sentinels placed right after the wkey header.  Strictly < -1, so they cannot appear anywhere in
// legacy step_impl() wkeys (all entries >= -1), legacy step_windows() wkeys after wkey[0] == -R (all entries >= 0),
// or step_batch() wkeys after wkey[0] == -2 (all entries >= 0).  Preserves wkey[0] sign semantics (+R vs -R).
constexpr int kCanonWkeySentinel = (std::numeric_limits<int32_t>::min)() + 7;
constexpr int kIndirectWkeySentinel = kCanonWkeySentinel + 1;

inline bool parse_cuda_canon_wkey_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

inline bool cuda_canon_wkey_enabled() noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    return false;
#else
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_CANON_WKEY");
        if (!v) return -1;
        return parse_cuda_canon_wkey_env(v) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    return cuda_detail::active_cuda_tier_defaults().cuda_canon_wkey;
#else
    return false;
#endif
#endif
}

inline bool parse_cuda_indirect_graph_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

/// Pure resolver for STRATA_POLY_CUDA_INDIRECT_GRAPH.
/// `kv_cow_env` is ignored since `append_indirect_step_wkey()` keys `cow_mode` (0 vs 1) into the graph cache key.
inline bool resolve_cuda_indirect_graph_enabled(const char* indirect_env, const char* kv_cow_env,
                                                bool tier_default) noexcept {
    (void) kv_cow_env;
    if (indirect_env && *indirect_env) return parse_cuda_indirect_graph_env(indirect_env);
    return tier_default;
}

/// Cached tri-state for explicit STRATA_POLY_CUDA_INDIRECT_GRAPH (-1 = unset/empty, 0 = off, 1 = on).
inline int cuda_indirect_graph_env_state() noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
    return 0;
#else
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_INDIRECT_GRAPH");
        if (!v) return -1;
        return parse_cuda_indirect_graph_env(v) ? 1 : 0;
    }();
    return env;
#endif
}

inline bool cuda_indirect_graph_enabled() noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
    return false;
#else
    const int env = cuda_indirect_graph_env_state();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_indirect_graph;
#endif
}

inline bool parse_cuda_draft_rows_graph_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

/// Pure tri-state resolver for STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH:
/// requires `indirect_graph_on` prerequisite; when `draft_rows_env` is non-empty, explicit `"1"` enables
/// and any other non-empty string disables; when unset/empty, falls back to `tier_default`.
inline bool resolve_cuda_draft_rows_graph_enabled(const char* draft_rows_env,
                                                  bool indirect_graph_on,
                                                  bool tier_default = false) noexcept {
    if (!indirect_graph_on) return false;
    if (draft_rows_env && *draft_rows_env) return parse_cuda_draft_rows_graph_env(draft_rows_env);
    return tier_default;
}

/// CUDA indirect draft_rows_of() graph cache + fused keep_step() copy kernels.
/// Default ON on verified sm120-96g-linux under STRATA_CUDA_AUTOTUNE; opt-in on other tiers.
/// Requires cuda_indirect_graph_enabled() prerequisite; explicit STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH=0/1 overrides live.
inline bool cuda_draft_rows_graph_enabled() noexcept {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
    return false;
#else
    return resolve_cuda_draft_rows_graph_enabled(
        strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH"), cuda_indirect_graph_enabled(),
        cuda_detail::active_cuda_tier_defaults().cuda_draft_rows_graph);
#endif
}

/// Appends the device-indirect whole-step CUDA Graph payload after the caller-populated wkey header
/// (`+R` for step_impl(), `-R` for step_windows(), `-2, R` for step_batch()).  Omits per-row sequence IDs,
/// rollback snapshot slots, segment counts, and per-layer head_key() tuples (all read via device metadata).
/// `cow_mode` distinguishes contiguous single-segment (`0`) from 2-segment KV CoW (`1`) kernels.
inline void append_indirect_step_wkey(std::vector<int>& wkey,
                                      int max_room_key,
                                      int gdn_mode_key,
                                      int row_mode,
                                      int cow_mode = 0) {
    wkey.reserve(wkey.size() + 5u);
    wkey.push_back(kIndirectWkeySentinel);
    wkey.push_back(max_room_key);
    wkey.push_back(gdn_mode_key);
    wkey.push_back(row_mode);
    wkey.push_back(cow_mode);
}

/// Builds the CUDA device-indirect draft_rows_of() graph cache key (mode == 2, distinct from legacy modes 0/1).
/// Omits per-row sequence IDs (read via d_draft_row_map_).  When `has_out == false` (store-only KV/idx write),
/// omits `max_room_key` and `any_cow` as well because `attn_rows(..., store_only=true)` returns right after
/// `q4_kv_store_seg`, which reads per-slot `pfx_len` from `d_seg_slots_` directly.
inline std::vector<int> make_indirect_draft_rows_gkey(bool has_out,
                                                      bool has_out_h,
                                                      int m,
                                                      int head_tag,
                                                      int head_rows_tag,
                                                      int max_room_key,
                                                      bool any_cow) {
    std::vector<int> gkey;
    gkey.reserve(has_out ? 7u : 5u);
    gkey.push_back(has_out ? (has_out_h ? 2 : 1) : 0);
    gkey.push_back(m);
    gkey.push_back(head_tag);
    gkey.push_back(head_rows_tag);
    gkey.push_back(2);
    if (has_out) {
        gkey.push_back(max_room_key);
        gkey.push_back(any_cow ? 1 : 0);
    }
    return gkey;
}

/// True iff `wkey` was built with `append_indirect_step_wkey()`.
inline bool is_indirect_step_wkey(const std::vector<int>& wkey) noexcept {
    if (wkey.size() < 8u || wkey[wkey.size() - 5u] != kIndirectWkeySentinel) return false;
    for (size_t i = 0; i + 5u < wkey.size(); ++i) {
        if (wkey[i] == kCanonWkeySentinel) return false;
    }
    return true;
}

inline void append_canon_cow_mask(std::vector<int>& wkey, int count, const uint8_t* cow_flags) {
    static_assert(sizeof(int) >= sizeof(int32_t), "canon_wkey requires at least 32-bit int");
    if (count <= 0) return;
    const int n_words = (count + 31) / 32;
    for (int w = 0; w < n_words; ++w) {
        uint32_t bits = 0u;
        if (cow_flags != nullptr) {
            const int base = w * 32;
            const int lim = (count - base < 32) ? (count - base) : 32;
            for (int b = 0; b < lim; ++b) {
                if (cow_flags[base + b] != 0u) bits |= (uint32_t{1} << b);
            }
        }
        int32_t packed = 0;
        std::memcpy(&packed, &bits, sizeof(packed));
        wkey.push_back(static_cast<int>(packed));
    }
}

/// Appends the canonical step_impl() payload after the caller-populated wkey header (which starts with +R > 0).
inline void append_canon_step_wkey(std::vector<int>& wkey,
                                   int max_room_key,
                                   int gdn_mode_key,
                                   int R,
                                   const int* rseq,
                                   const int* rsnap_slot,
                                   int uniform_mode,
                                   const uint8_t* row_cow = nullptr,
                                   const int* row_modes = nullptr) {
    const int n_cow_words = R > 0 ? (R + 31) / 32 : 0;
    wkey.reserve(wkey.size() + 3u + static_cast<size_t>(n_cow_words) +
                 (R > 0 ? static_cast<size_t>(R) * 3u : 0u));
    wkey.push_back(kCanonWkeySentinel);
    wkey.push_back(max_room_key);
    wkey.push_back(gdn_mode_key);
    append_canon_cow_mask(wkey, R, row_cow);
    for (int i = 0; i < R; ++i) {
        wkey.push_back(rseq[i]);
        wkey.push_back(rsnap_slot[i]);
        wkey.push_back(row_modes != nullptr ? row_modes[i] : uniform_mode);
    }
}

/// Appends the canonical step_windows() payload after the caller-populated wkey header (which starts with -R < 0).
inline void append_canon_win_wkey(std::vector<int>& wkey,
                                  int max_room_key,
                                  int gdn_mode_key,
                                  int n,
                                  const int* seqs,
                                  const int* counts,
                                  const uint8_t* seq_cow = nullptr) {
    const int n_cow_words = n > 0 ? (n + 31) / 32 : 0;
    wkey.reserve(wkey.size() + 3u + static_cast<size_t>(n_cow_words) +
                 (n > 0 ? static_cast<size_t>(n) * 2u : 0u));
    wkey.push_back(kCanonWkeySentinel);
    wkey.push_back(max_room_key);
    wkey.push_back(gdn_mode_key);
    append_canon_cow_mask(wkey, n, seq_cow);
    for (int i = 0; i < n; ++i) {
        wkey.push_back(seqs[i]);
        wkey.push_back(counts[i]);
    }
}

/// Parses STRATA_POLY_CUDA_GDN_ZERO_COPY_SNAP: active iff the string is exact "1".
inline constexpr bool parse_cuda_gdn_zero_copy_snap_env(const char* raw) noexcept {
    return raw != nullptr && raw[0] == '1' && raw[1] == '\0';
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
inline bool cuda_gdn_zero_copy_snap_enabled() noexcept { return false; }
inline void cuda_gdn_zero_copy_snap_override(int) noexcept {}
#else
namespace detail {
inline std::atomic<int>& cuda_gdn_zero_copy_snap_override_ref() noexcept {
    static std::atomic<int> ov{-1};
    return ov;
}
}  // namespace detail

/// True on CUDA when STRATA_POLY_CUDA_GDN_ZERO_COPY_SNAP=1 (strictly opt-in, default false).
/// Swaps GDN recurrent state pointers on keep_step() rollback instead of copying D2D.
inline bool cuda_gdn_zero_copy_snap_enabled() noexcept {
    const int ov = detail::cuda_gdn_zero_copy_snap_override_ref().load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env = []() noexcept {
        return parse_cuda_gdn_zero_copy_snap_env(strata::poly::env::env_str("STRATA_POLY_CUDA_GDN_ZERO_COPY_SNAP"));
    }();
    return env;
}

/// Test override for STRATA_POLY_CUDA_GDN_ZERO_COPY_SNAP: -1 = read env, 0 = force OFF, 1 = force ON.
inline void cuda_gdn_zero_copy_snap_override(int mode) noexcept {
    detail::cuda_gdn_zero_copy_snap_override_ref().store(mode, std::memory_order_relaxed);
}
#endif

/// Pure guard deciding whether `Qwen4::refresh_gdn_ro_ptrs()` should rebuild and re-upload `d_gdn_ro_` now.
inline constexpr bool gdn_ro_refresh_needed(bool dirty,
                                            bool has_table,
                                            int layer_count,
                                            bool recording,
                                            bool capturing) noexcept {
    return dirty && has_table && layer_count > 0 && !recording && !capturing;
}

/// Rebuilds the `[n_seq, n_layers]` RO-verify layer descriptor table from invariant `state_`-relative offsets
/// (`offs[i].past_off`, `offs[i].state_off`) and each sequence's current live state base pointer `seq_bases[s]`.
template <class Layer, class Off>
inline void rebuild_gdn_ro_table(Layer* dst,
                                 const Layer* base_layers,
                                 const Off* offs,
                                 int n_layers,
                                 float* const* seq_bases,
                                 int n_seq) noexcept {
    for (int s = 0; s < n_seq; ++s) {
        float* const base = seq_bases[s];
        for (int i = 0; i < n_layers; ++i) {
            Layer rl = base_layers[i];
            rl.past = base + offs[i].past_off;
            rl.state = base + offs[i].state_off;
            dst[static_cast<size_t>(s) * static_cast<size_t>(n_layers) + static_cast<size_t>(i)] = rl;
        }
    }
}

}  // namespace strata::poly
