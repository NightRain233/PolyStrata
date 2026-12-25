// src/poly/cuda_hw_topo.hpp - CUDA physical topology probe, strict hardware-tier whitelist,
// centralized CudaTierDefaults, lock-free active defaults snapshot, and STRATA_CUDA_AUTOTUNE
// escape hatch. Pure C++17 header with zero CUDA or platform headers.
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <string>

namespace strata::poly::cuda_detail {

struct CudaHwTopo {
    int sm_major = 0;
    int sm_minor = 0;
    int sm_count = 0;
    uint64_t total_vram_bytes = 0;
    uint64_t host_ram_bytes = 0;
    bool is_windows = false;
    bool is_wddm = false;              // on Windows: cudaDevAttrTCCDriver == 0; on Linux: false
    bool cpu_has_avx512_vnni = false;  // runtime x86 CPUID probe; false on non-x86
    int cuda_runtime_ver = 0;
    int cuda_driver_ver = 0;
    std::string device_name;
};

struct CudaTierContext {
    bool all_cached = false;
    bool split = false;
    bool dump = false;
    bool kv_nvfp4 = false;
    bool kv_block_cache = false;
    bool hc_fp8 = false;
    bool ple_direct = false;
    int batch = 0;
    uint64_t free_vram_bytes = 0;
};

// ---- Strict verified hardware-tier whitelist predicates (zero extrapolation to unmeasured tiers) ----

/// Verified Windows 11 8 GiB WDDM Blackwell tier (sm_120, 7..10 GiB VRAM, >= 28 GiB host RAM, partial cache).
inline bool is_cuda_sm120_8g_wddm_tier(const CudaHwTopo& t, const CudaTierContext& ctx) noexcept {
    return t.is_windows && t.is_wddm && !ctx.all_cached && !ctx.split &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(7) << 30) &&
           t.total_vram_bytes <= (uint64_t(10) << 30) &&
           t.host_ram_bytes >= (uint64_t(28) << 30);
}

/// Verified Linux 96 GiB Blackwell tier (sm_120, >= 80 GiB VRAM, all_cached, non-split).
inline bool is_cuda_sm120_96g_linux_tier(const CudaHwTopo& t, const CudaTierContext& ctx) noexcept {
    return !t.is_windows && !t.is_wddm && ctx.all_cached && !ctx.split &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(80) << 30);
}

/// Early pre-allocation predicate for flags needed before all_cached() is finalized
/// (VMM_BIG_POOL, IDX_POOL_FP16, IDX_POOL_FP16_TC, draft_cache_boost, MIRROR=0, READ_AHEAD=0,
/// DEMOTE_RECLAIM, STAGE_LEND_DECODE, PLE_GLOBAL_PREFETCH).
/// Requires `partial_cache_expected == true` (e.g. device weight bytes > total VRAM) so early
/// partial-cache defaults never leak onto small all_cached models loaded on 8 GiB WDDM GPUs.
inline bool is_cuda_sm120_8g_wddm_early(const CudaHwTopo& t, bool split, bool partial_cache_expected) noexcept {
    return t.is_windows && t.is_wddm && !split && partial_cache_expected &&
           t.sm_major == 12 && t.sm_minor == 0 &&
           t.total_vram_bytes >= (uint64_t(7) << 30) &&
           t.total_vram_bytes <= (uint64_t(10) << 30) &&
           t.host_ram_bytes >= (uint64_t(28) << 30);
}

/// Centralized, declarative per-tier defaults for CUDA Bucket A features.
/// All fields default-initialize to the exact pre-Phase-4 origin/main baseline.
struct CudaTierDefaults {
    // Win8G merged Bucket A fields (sm120-8g-wddm-32g)
    int win_mirror_default = -1;       // -1 = legacy default; 0 = disable bounce-only win_direct mirror
    int win_read_ahead_default = -1;   // -1 = legacy Auto; 0 = Off; 1 = ForceOn
    float draft_cache_boost = 0.0f;    // 0.0f = legacy default (1.0f); 2.0f on sm120-8g-wddm
    bool bell_spin_backoff = false;    // STRATA_POLY_BELL_SPIN_BACKOFF
    bool idx_pool_fp16 = false;        // STRATA_POLY_IDX_POOL_FP16 (always coupled with idx_pool_fp16_tc)
    bool idx_pool_fp16_tc = false;     // STRATA_POLY_IDX_POOL_FP16_TC
    bool demote_reclaim = false;       // STRATA_POLY_DEMOTE_RECLAIM
    bool vmm_big_pool = false;         // STRATA_POLY_VMM_BIG_POOL
    bool stage_rest_coalesce = false;  // STRATA_POLY_STAGE_REST_COALESCE
    bool nvfp4_swiglu_fuse = false;    // STRATA_POLY_NVFP4_SWIGLU_FUSE
    bool ple_global_prefetch = false;  // STRATA_PLE_GLOBAL_PREFETCH (only active when ctx.ple_direct)
    bool qsa_pair_nvfp4 = false;       // STRATA_POLY_QSA_PAIR_NVFP4
    bool stage_lend_decode = false;    // STRATA_POLY_STAGE_LEND_DECODE
    bool q8_tma_bk64 = false;          // STRATA_POLY_Q8_TMA_BK64
    bool nvfp4_fast = true;            // STRATA_POLY_NVFP4_FAST (pre-Phase-4 baseline is ON on origin/main)
    bool fast_topp = false;            // STRATA_POLY_FAST_TOPP
    // Explicit anti-trap invariant: ALWAYS false on sm120-8g-wddm (regresses 64K and evicts VRAM experts).
    bool hc_up_fused = false;

    // 96G Linux merged Bucket A fields (sm120-96g-linux)
    bool bco_chunk = false;            // STRATA_POLY_BCO_CHUNK
    int pinned_row_ring_mib = 0;       // STRATA_POLY_PINNED_ROW_RING (64 on sm120-96g-linux)
    bool cuda_gr_planes_mma = false;   // STRATA_POLY_CUDA_GR_PLANES_MMA
    bool q8p_wide_tc = false;          // STRATA_POLY_Q8P_WIDE_TC
    bool cuda_bf16_wide_gemv = false;  // STRATA_POLY_CUDA_BF16_WIDE_GEMV
    bool cuda_moe_tiled = false;       // STRATA_POLY_CUDA_MOE_TILED
    bool cuda_indirect_graph = false;  // STRATA_POLY_CUDA_INDIRECT_GRAPH
};

// ---- Env parsing & rollback API ----

/// Parse STRATA_CUDA_AUTOTUNE: nullptr/empty -> default_on (false in Phase 4a);
/// 1/on/true/yes/auto (ASCII case-insensitive) -> true; 0/off/false/no -> false;
/// throws std::runtime_error on invalid input.
bool parse_cuda_autotune_env(const char* raw, bool default_on = false);

/// Global CUDA tier auto-promotion switch (Phase 4a default OFF; STRATA_CUDA_AUTOTUNE=1 enables).
bool cuda_autotune_enabled() noexcept;

/// Eager startup validation for STRATA_CUDA_AUTOTUNE (throws std::runtime_error on invalid value).
void cuda_autotune_validate_env();

/// Pure tri-state boolean parser for a raw string: nullptr/empty -> -1,
/// 1/on/true/yes (case-insensitive) -> 1, any other non-empty string -> 0.
inline int parse_optional_bool_str(const char* v) noexcept {
    if (!v || !*v) return -1;
    auto eq = [&](const char* lit) noexcept {
        for (size_t i = 0;; ++i) {
            unsigned char a = static_cast<unsigned char>(v[i]);
            unsigned char b = static_cast<unsigned char>(lit[i]);
            if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
            if (a != b) return false;
            if (b == 0) return true;
        }
    };
    if (eq("1") || eq("on") || eq("true") || eq("yes")) return 1;
    return 0;
}

/// Shared tri-state boolean env helper: -1 = unset/empty, 1 = truthy (1/on/true/yes), 0 = falsy.
inline int parse_optional_bool_env(const char* name) noexcept {
    if (!name || !*name) return -1;
    return parse_optional_bool_str(std::getenv(name));
}

/// Process-cached physical CUDA topology for `device` (honors set_cuda_hw_topo_override_for_test()).
const CudaHwTopo& cuda_hw_topo(int device = 0) noexcept;

/// Resolve full tier defaults for a given hardware topology, settled context, and autotune state.
inline CudaTierDefaults cuda_tier_defaults(const CudaHwTopo& topo, const CudaTierContext& ctx,
                                           bool autotune) noexcept {
    CudaTierDefaults d{};
    if (!autotune) return d;

    if (is_cuda_sm120_8g_wddm_tier(topo, ctx)) {
        d.win_mirror_default = 0;
        d.win_read_ahead_default = 0;
        d.draft_cache_boost = 2.0f;
        d.bell_spin_backoff = true;
        d.idx_pool_fp16 = true;
        d.idx_pool_fp16_tc = true;
        d.demote_reclaim = true;
        d.vmm_big_pool = true;
        d.stage_rest_coalesce = true;
        d.nvfp4_swiglu_fuse = true;
        d.ple_global_prefetch = ctx.ple_direct;
        d.qsa_pair_nvfp4 = true;
        d.stage_lend_decode = true;
        d.q8_tma_bk64 = true;
        d.nvfp4_fast = true;
        d.fast_topp = true;
        d.hc_up_fused = false;  // Anti-trap invariant: never enable on sm120-8g-wddm.
        return d;
    }

    if (is_cuda_sm120_96g_linux_tier(topo, ctx)) {
        d.bco_chunk = true;
        d.pinned_row_ring_mib = 64;
        d.cuda_gr_planes_mma = true;
        d.q8p_wide_tc = true;
        d.cuda_bf16_wide_gemv = true;
        d.cuda_moe_tiled = true;
        d.cuda_indirect_graph = true;
        d.fast_topp = true;
        return d;
    }

    return d;
}

/// Resolve early pre-allocation tier defaults before all_cached() is finalized.
inline CudaTierDefaults cuda_tier_defaults_early(const CudaHwTopo& topo, bool split, bool partial_cache_expected,
                                                 bool autotune) noexcept {
    CudaTierDefaults d{};
    if (!autotune) return d;

    if (is_cuda_sm120_8g_wddm_early(topo, split, partial_cache_expected)) {
        d.win_mirror_default = 0;
        d.win_read_ahead_default = 0;
        d.draft_cache_boost = 2.0f;
        d.idx_pool_fp16 = true;
        d.idx_pool_fp16_tc = true;
        d.demote_reclaim = true;
        d.vmm_big_pool = true;
        d.ple_global_prefetch = true;  // Call sites still gate on ple_direct_.
        d.stage_lend_decode = true;
        d.nvfp4_fast = true;
        d.hc_up_fused = false;
        return d;
    }

    return d;
}

/// Human-readable tier profile label: "off", "sm120-8g-wddm-32g", "sm120-96g-linux", or "baseline".
inline const char* cuda_tier_profile_name(const CudaHwTopo& topo, const CudaTierContext& ctx,
                                          bool autotune) noexcept {
    if (!autotune) return "off";
    if (is_cuda_sm120_8g_wddm_tier(topo, ctx)) return "sm120-8g-wddm-32g";
    if (is_cuda_sm120_96g_linux_tier(topo, ctx)) return "sm120-96g-linux";
    return "baseline";
}

// ---- Header-inline lock-free active runtime defaults snapshot ----
// Kept header-inline so standalone .cu / .cpp unit tests including headers like bell_obs.hpp or
// vmm_big_pool.hpp never require linking cuda_hw_topo.cpp.

namespace detail {

inline uint64_t pack_cuda_tier_flags(const CudaTierDefaults& d) noexcept {
    uint64_t f = 0;
    if (d.bell_spin_backoff) f |= (uint64_t(1) << 0);
    if (d.idx_pool_fp16) f |= (uint64_t(1) << 1);
    if (d.idx_pool_fp16_tc) f |= (uint64_t(1) << 2);
    if (d.demote_reclaim) f |= (uint64_t(1) << 3);
    if (d.vmm_big_pool) f |= (uint64_t(1) << 4);
    if (d.stage_rest_coalesce) f |= (uint64_t(1) << 5);
    if (d.nvfp4_swiglu_fuse) f |= (uint64_t(1) << 6);
    if (d.ple_global_prefetch) f |= (uint64_t(1) << 7);
    if (d.qsa_pair_nvfp4) f |= (uint64_t(1) << 8);
    if (d.stage_lend_decode) f |= (uint64_t(1) << 9);
    if (d.q8_tma_bk64) f |= (uint64_t(1) << 10);
    if (d.nvfp4_fast) f |= (uint64_t(1) << 11);
    if (d.fast_topp) f |= (uint64_t(1) << 12);
    if (d.hc_up_fused) f |= (uint64_t(1) << 13);
    if (d.bco_chunk) f |= (uint64_t(1) << 14);
    if (d.cuda_gr_planes_mma) f |= (uint64_t(1) << 15);
    if (d.q8p_wide_tc) f |= (uint64_t(1) << 16);
    if (d.cuda_bf16_wide_gemv) f |= (uint64_t(1) << 17);
    if (d.cuda_moe_tiled) f |= (uint64_t(1) << 18);
    if (d.cuda_indirect_graph) f |= (uint64_t(1) << 19);
    return f;
}

inline void unpack_cuda_tier_flags(uint64_t f, CudaTierDefaults& d) noexcept {
    d.bell_spin_backoff = (f & (uint64_t(1) << 0)) != 0;
    d.idx_pool_fp16 = (f & (uint64_t(1) << 1)) != 0;
    d.idx_pool_fp16_tc = (f & (uint64_t(1) << 2)) != 0;
    d.demote_reclaim = (f & (uint64_t(1) << 3)) != 0;
    d.vmm_big_pool = (f & (uint64_t(1) << 4)) != 0;
    d.stage_rest_coalesce = (f & (uint64_t(1) << 5)) != 0;
    d.nvfp4_swiglu_fuse = (f & (uint64_t(1) << 6)) != 0;
    d.ple_global_prefetch = (f & (uint64_t(1) << 7)) != 0;
    d.qsa_pair_nvfp4 = (f & (uint64_t(1) << 8)) != 0;
    d.stage_lend_decode = (f & (uint64_t(1) << 9)) != 0;
    d.q8_tma_bk64 = (f & (uint64_t(1) << 10)) != 0;
    d.nvfp4_fast = (f & (uint64_t(1) << 11)) != 0;
    d.fast_topp = (f & (uint64_t(1) << 12)) != 0;
    d.hc_up_fused = (f & (uint64_t(1) << 13)) != 0;
    d.bco_chunk = (f & (uint64_t(1) << 14)) != 0;
    d.cuda_gr_planes_mma = (f & (uint64_t(1) << 15)) != 0;
    d.q8p_wide_tc = (f & (uint64_t(1) << 16)) != 0;
    d.cuda_bf16_wide_gemv = (f & (uint64_t(1) << 17)) != 0;
    d.cuda_moe_tiled = (f & (uint64_t(1) << 18)) != 0;
    d.cuda_indirect_graph = (f & (uint64_t(1) << 19)) != 0;
}

inline uint32_t float_to_u32(float v) noexcept {
    uint32_t bits = 0;
    std::memcpy(&bits, &v, sizeof(bits));
    return bits;
}

inline float u32_to_float(uint32_t bits) noexcept {
    float v = 0.0f;
    std::memcpy(&v, &bits, sizeof(v));
    return v;
}

struct ActiveCudaTierStore {
    std::atomic<uint64_t> seq{0};
    std::atomic<uint64_t> flags{uint64_t(1) << 11};  // nvfp4_fast = true (origin/main baseline)
    std::atomic<int32_t> win_mirror{-1};
    std::atomic<int32_t> win_read_ahead{-1};
    std::atomic<int32_t> pinned_row_ring_mib{0};
    std::atomic<uint32_t> draft_boost_bits{0};
};

inline ActiveCudaTierStore& active_cuda_tier_store() noexcept {
    static ActiveCudaTierStore store{};
    return store;
}

}  // namespace detail

/// Publish the active runtime CUDA tier defaults snapshot (thread-safe, tear-free).
inline void set_active_cuda_tier_defaults(const CudaTierDefaults& d) noexcept {
    detail::ActiveCudaTierStore& st = detail::active_cuda_tier_store();
    uint64_t cur = st.seq.load(std::memory_order_relaxed);
    for (;;) {
        if ((cur & 1u) != 0u) {
            cur = st.seq.load(std::memory_order_relaxed);
            continue;
        }
        if (st.seq.compare_exchange_weak(cur, cur + 1u, std::memory_order_acquire, std::memory_order_relaxed)) {
            break;
        }
    }
    // Release fence ensures the odd sequence write is ordered before all relaxed payload stores on
    // weakly-ordered architectures (ARM64 / C++17 abstract machine), pairing with the reader's acquire fence.
    std::atomic_thread_fence(std::memory_order_release);
    st.flags.store(detail::pack_cuda_tier_flags(d), std::memory_order_relaxed);
    st.win_mirror.store(static_cast<int32_t>(d.win_mirror_default), std::memory_order_relaxed);
    st.win_read_ahead.store(static_cast<int32_t>(d.win_read_ahead_default), std::memory_order_relaxed);
    st.pinned_row_ring_mib.store(static_cast<int32_t>(d.pinned_row_ring_mib), std::memory_order_relaxed);
    st.draft_boost_bits.store(detail::float_to_u32(d.draft_cache_boost), std::memory_order_relaxed);
    st.seq.store(cur + 2u, std::memory_order_release);
}

/// Read the active runtime CUDA tier defaults snapshot (lock-free, tear-free).
inline CudaTierDefaults active_cuda_tier_defaults() noexcept {
    const detail::ActiveCudaTierStore& st = detail::active_cuda_tier_store();
    for (;;) {
        const uint64_t s1 = st.seq.load(std::memory_order_acquire);
        if ((s1 & 1u) != 0u) continue;
        const uint64_t flags = st.flags.load(std::memory_order_relaxed);
        const int32_t wm = st.win_mirror.load(std::memory_order_relaxed);
        const int32_t wra = st.win_read_ahead.load(std::memory_order_relaxed);
        const int32_t prr = st.pinned_row_ring_mib.load(std::memory_order_relaxed);
        const uint32_t db = st.draft_boost_bits.load(std::memory_order_relaxed);
        std::atomic_thread_fence(std::memory_order_acquire);
        const uint64_t s2 = st.seq.load(std::memory_order_relaxed);
        if (s1 == s2) {
            CudaTierDefaults d{};
            detail::unpack_cuda_tier_flags(flags, d);
            d.win_mirror_default = static_cast<int>(wm);
            d.win_read_ahead_default = static_cast<int>(wra);
            d.pinned_row_ring_mib = static_cast<int>(prr);
            d.draft_cache_boost = detail::u32_to_float(db);
            return d;
        }
    }
}

/// Reset the active runtime CUDA tier defaults snapshot to the exact pre-Phase-4 baseline.
inline void reset_active_cuda_tier_defaults() noexcept {
    set_active_cuda_tier_defaults(CudaTierDefaults{});
}

// ---- Test overrides & startup diagnostics ----

/// Test-only runtime topology override (copies *topo; pass nullptr to reset to real hardware).
void set_cuda_hw_topo_override_for_test(const CudaHwTopo* topo);

/// Test-only runtime override for cuda_autotune_enabled(): -1 = env, 0 = off, 1 = on.
void set_cuda_autotune_override_for_test(int mode);

/// Print one concise startup CUDA topology summary line to stderr.
void log_cuda_hw_topo(int device, const CudaTierContext& ctx);

}  // namespace strata::poly::cuda_detail
