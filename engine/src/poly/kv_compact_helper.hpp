// src/poly/kv_compact_helper.hpp - opt-in lazy KV compact table refresh helpers (STRATA_POLY_LAZY_KV_COMPACT=1).
#pragma once

#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <type_traits>
#include <vector>

namespace strata::poly {

/// Returns true iff the STRATA_POLY_LAZY_KV_COMPACT value equals "1" (opt-in, default OFF).
constexpr bool parse_lazy_kv_compact_env(const char* v) noexcept {
    return v != nullptr && v[0] == '1' && v[1] == '\0';
}

/// Process-level check for STRATA_POLY_LAZY_KV_COMPACT (explicit env overrides CudaTierDefaults).
inline bool lazy_kv_compact_enabled() noexcept {
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_LAZY_KV_COMPACT");
        if (!v) return -1;
        return (v[0] == '1' && parse_lazy_kv_compact_env(v)) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::active_cuda_tier_defaults().lazy_kv_compact;
#else
    return false;
#endif
}

/// Exception-safe RAII guard setting Engine::in_take_bound_ true while Engine::take_bound()
/// rebinds cached pointers through alloc_caches(), restoring its previous value on scope exit.
struct TakeBoundGuard {
    bool& flag;
    bool prev;
    explicit TakeBoundGuard(bool& f) noexcept : flag(f), prev(f) { flag = true; }
    ~TakeBoundGuard() noexcept { flag = prev; }
    TakeBoundGuard(const TakeBoundGuard&) = delete;
    TakeBoundGuard& operator=(const TakeBoundGuard&) = delete;
};

/// Compares and updates only `bound`'s `[bound * kv_count, (bound + 1) * kv_count)` slice in `host`
/// against `cur[0 .. kv_count)`. Returns true iff `host` changed and the caller should upload
/// `[out_off, out_off + kv_count)` (`out_bytes` bytes) to the device table. Fails closed without
/// modifying `host` on invalid/out-of-range inputs or when `host.size() != n_seq * kv_count`.
template <class T>
inline bool kv_compact_update_bound_slice(std::vector<T>& host, int n_seq, int bound, int kv_count,
                                          const T* cur, size_t* out_off = nullptr,
                                          size_t* out_bytes = nullptr) noexcept {
    static_assert(std::is_trivially_copyable_v<T>,
                  "kv_compact_update_bound_slice requires trivially copyable T");
    if (out_off) *out_off = 0;
    if (out_bytes) *out_bytes = 0;
    if (!cur || n_seq <= 0 || kv_count <= 0 || bound < 0 || bound >= n_seq) return false;
    const size_t sn = static_cast<size_t>(n_seq);
    const size_t sc = static_cast<size_t>(kv_count);
    if (sc > std::numeric_limits<size_t>::max() / sn) return false;
    const size_t total = sn * sc;
    if (host.size() != total) return false;
    const size_t off = static_cast<size_t>(bound) * sc;
    if (sc > std::numeric_limits<size_t>::max() / sizeof(T)) return false;
    const size_t bytes = sc * sizeof(T);
    if (std::memcmp(host.data() + off, cur, bytes) == 0) return false;
    std::memcpy(host.data() + off, cur, bytes);
    if (out_off) *out_off = off;
    if (out_bytes) *out_bytes = bytes;
    return true;
}

}  // namespace strata::poly
