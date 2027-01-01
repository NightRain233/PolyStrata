// src/poly/cuda_tier_query.hpp - Schema-free header-only runtime query interface for active CUDA
// hardware-tier defaults and capability helpers.
//
// Decouples CUDA/HIP .cu translation units and shared policy headers from cuda_hw_topo.hpp so
// modifying hardware-tier rules or adding fields to CudaTierDefaults causes zero .cu recompiles.
// Pure C++17 header with zero CUDA, OS, or heavy standard headers.
#pragma once

#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#include "poly_env.hpp"

namespace strata::poly::cuda_detail {

namespace detail {

inline constexpr size_t kCudaTierRawBoolWords = 8u;  // 512 boolean flag slots
inline constexpr size_t kCudaTierRawIntSlots = 64u;  // 64 int32 scalar slots

struct ActiveCudaTierRawStore {
    std::array<std::atomic<uint64_t>, kCudaTierRawBoolWords> bool_words;
    std::array<std::atomic<int32_t>, kCudaTierRawIntSlots> int_slots;
    std::atomic<int> autotune_override{-1};  // -1 = env, 0 = off, 1 = on
    std::atomic<int (*)(const char*) noexcept> bool_slot_resolver{nullptr};
    std::atomic<int (*)(const char*) noexcept> int_slot_resolver{nullptr};
    std::atomic<bool (*)(int) noexcept> muse_nvfp4_high_sm_fn{nullptr};
    std::atomic<bool (*)(int) noexcept> muse_attn_high_sm_fn{nullptr};
    std::atomic<bool (*)() noexcept> is_sm121_gb10_uma_fn{nullptr};
    std::atomic<bool (*)(int) noexcept> is_sm120_96g_linux_hw_fn{nullptr};
    std::atomic<bool (*)(int, bool, bool) noexcept> is_moe_router_sm120_hw_fn{nullptr};
    std::atomic<size_t (*)(size_t, size_t, bool) noexcept> uma_clamp_free_fn{nullptr};

    ActiveCudaTierRawStore() noexcept {
        for (size_t i = 0; i < kCudaTierRawBoolWords; ++i) {
            bool_words[i].store(0u, std::memory_order_relaxed);
        }
        // Baseline CudaTierDefaults{} has nvfp4_fast (anchor bit 11) == true, all other bools false.
        bool_words[0].store(uint64_t(1) << 11u, std::memory_order_relaxed);
        for (size_t i = 0; i < kCudaTierRawIntSlots; ++i) {
            int_slots[i].store(0, std::memory_order_relaxed);
        }
    }
};

inline ActiveCudaTierRawStore& active_cuda_tier_raw_store() noexcept {
    static ActiveCudaTierRawStore store{};
    return store;
}

inline std::atomic<int>& cuda_autotune_override_ref() noexcept {
    return active_cuda_tier_raw_store().autotune_override;
}

}  // namespace detail

/// Parse STRATA_CUDA_AUTOTUNE: nullptr/empty -> default_on (true in Phase 4c);
/// 1/on/true/yes/auto (ASCII case-insensitive) -> true; 0/off/false/no -> false;
/// throws std::runtime_error on invalid input.
inline bool parse_cuda_autotune_env(const char* raw, bool default_on = true) {
    if (!raw || !*raw) return default_on;
    std::string s(raw);
    for (char& c : s) {
        if (c >= 'A' && c <= 'Z') c = static_cast<char>(c - 'A' + 'a');
    }
    if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "auto") return true;
    if (s == "0" || s == "off" || s == "false" || s == "no") return false;
    throw std::runtime_error(
        std::string("invalid STRATA_CUDA_AUTOTUNE (expected 0/1/off/on/true/false/yes/no/auto): ") + raw);
}

/// Global CUDA tier auto-promotion switch (default ON on verified tiers; STRATA_CUDA_AUTOTUNE=0 rolls back).
inline bool cuda_autotune_enabled() noexcept {
    const int ov = detail::cuda_autotune_override_ref().load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() noexcept {
        try {
            return parse_cuda_autotune_env(strata::poly::env::env_str("STRATA_CUDA_AUTOTUNE"), /*default_on=*/true);
        } catch (...) {
            return false;
        }
    }();
    return env_on;
}

/// Test-only runtime override for cuda_autotune_enabled(): -1 = env, 0 = off, 1 = on.
inline void set_cuda_autotune_override_for_test(int mode) noexcept {
    detail::cuda_autotune_override_ref().store(mode, std::memory_order_release);
}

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
    return parse_optional_bool_str(strata::poly::env::env_str(name));
}

/// Resolve the active raw-store bit slot for a boolean CudaTierDefaults field name, or -1 if unregistered/unknown.
inline int cuda_tier_bool_slot(const char* name) noexcept {
    if (!name || !*name) return -1;
    auto resolver = detail::active_cuda_tier_raw_store().bool_slot_resolver.load(std::memory_order_acquire);
    return resolver ? resolver(name) : -1;
}

/// Resolve the active raw-store index for an integer CudaTierDefaults field name, or -1 if unregistered/unknown.
inline int cuda_tier_int_slot(const char* name) noexcept {
    if (!name || !*name) return -1;
    auto resolver = detail::active_cuda_tier_raw_store().int_slot_resolver.load(std::memory_order_acquire);
    return resolver ? resolver(name) : -1;
}

/// Lock-free query of a boolean CudaTierDefaults field by name, caching its bit slot on first resolved lookup.
inline bool cuda_tier_bool_query(const char* name, bool baseline_default,
                                 std::atomic<int>& cached_slot) noexcept {
    const detail::ActiveCudaTierRawStore& raw = detail::active_cuda_tier_raw_store();
    int slot = cached_slot.load(std::memory_order_acquire);
    if (slot < 0) {
        auto resolver = raw.bool_slot_resolver.load(std::memory_order_acquire);
        if (!resolver) return baseline_default;
        slot = resolver(name);
        if (slot < 0 || static_cast<size_t>(slot) >= detail::kCudaTierRawBoolWords * 64u) {
            return baseline_default;
        }
        cached_slot.store(slot, std::memory_order_release);
    }
    const size_t idx = static_cast<size_t>(slot);
    const uint64_t word = raw.bool_words[idx / 64u].load(std::memory_order_acquire);
    return (word & (uint64_t(1) << (idx % 64u))) != 0u;
}

/// Lock-free query of an integer CudaTierDefaults field by name, caching its slot index on first resolved lookup.
inline int cuda_tier_int_query(const char* name, int baseline_default,
                               std::atomic<int>& cached_slot) noexcept {
    const detail::ActiveCudaTierRawStore& raw = detail::active_cuda_tier_raw_store();
    int slot = cached_slot.load(std::memory_order_acquire);
    if (slot < 0) {
        auto resolver = raw.int_slot_resolver.load(std::memory_order_acquire);
        if (!resolver) return baseline_default;
        slot = resolver(name);
        if (slot < 0 || static_cast<size_t>(slot) >= detail::kCudaTierRawIntSlots) {
            return baseline_default;
        }
        cached_slot.store(slot, std::memory_order_release);
    }
    return static_cast<int>(raw.int_slots[static_cast<size_t>(slot)].load(std::memory_order_acquire));
}

// ---- Schema-free wrappers for centralized hardware capability / UMA helpers ----

/// Optional link anchor implemented in cuda_hw_topo.cpp. Callers that already link
/// strata_poly_cuda_hw_topo (e.g., CUDA kernel TUs using UMA/topo helpers) may invoke this
/// no-op to ensure the static library object (and its pre-main registrar) is pulled into the link
/// without depending on cuda_hw_topo.hpp. Header-only tests never call it.
void cuda_tier_query_register_anchor() noexcept;

inline bool cuda_tier_muse_nvfp4_high_sm(int sm_count) noexcept {
    auto fn = detail::active_cuda_tier_raw_store().muse_nvfp4_high_sm_fn.load(std::memory_order_acquire);
    return fn ? fn(sm_count) : false;
}

inline bool cuda_tier_muse_attn_high_sm(int sm_count) noexcept {
    auto fn = detail::active_cuda_tier_raw_store().muse_attn_high_sm_fn.load(std::memory_order_acquire);
    return fn ? fn(sm_count) : false;
}

inline bool cuda_tier_is_sm121_gb10_uma() noexcept {
    auto fn = detail::active_cuda_tier_raw_store().is_sm121_gb10_uma_fn.load(std::memory_order_acquire);
    return fn ? fn() : false;
}

inline bool cuda_tier_is_sm120_96g_linux_hw(int dev) noexcept {
    auto fn = detail::active_cuda_tier_raw_store().is_sm120_96g_linux_hw_fn.load(std::memory_order_acquire);
    return fn ? fn(dev) : false;
}

inline bool cuda_tier_is_moe_router_sm120_hw(int dev, bool all_cached, bool split) noexcept {
    auto fn = detail::active_cuda_tier_raw_store().is_moe_router_sm120_hw_fn.load(std::memory_order_acquire);
    return fn ? fn(dev, all_cached, split) : false;
}

inline size_t cuda_tier_uma_clamp_free(size_t free_b, size_t total_b, bool force = false) noexcept {
    auto fn = detail::active_cuda_tier_raw_store().uma_clamp_free_fn.load(std::memory_order_acquire);
    return fn ? fn(free_b, total_b, force) : free_b;
}

// ---- Pure generic env/tier tri-state resolvers shared by .cu files & cuda_hw_topo.hpp ----

/// Pure tri-state resolver for Muse NVFP4-G16 D=128 attention:
/// - `test_override >= 0` wins (0 -> false, 1 -> true)
/// - `env_val >= 0` wins (0 -> false, 1 -> true; -1 when unused)
/// - otherwise `tier_default`.
inline bool resolve_cuda_muse_nvfp4_d128_enabled(int test_override, int env_val,
                                                 bool tier_default) noexcept {
    if (test_override >= 0) return test_override != 0;
    if (env_val >= 0) return env_val != 0;
    return tier_default;
}

/// Pure tri-state resolver for batched multi-sequence shared host-KV (`STRATA_POLY_BATCH_HK_SEG`):
/// - `test_override >= 0` wins (0 -> false, 1 -> true)
/// - `env_tri >= 0` wins (0 -> false, 1 -> true; -1 when unset/empty)
/// - otherwise `tier_default`.
inline bool resolve_cuda_batch_hk_seg_enabled(int test_override, int env_tri, bool tier_default) noexcept {
    if (test_override >= 0) return test_override != 0;
    if (env_tri >= 0) return env_tri != 0;
    return tier_default;
}

/// Pure tri-state resolver for STRATA_POLY_CUDA_GR_PLANES_MMA (matches q4_gr_planes_mma_enabled()):
/// non-empty env wins (v[0] != '0' -> true, else false); unset/empty falls back to `tier_default`.
constexpr bool resolve_cuda_gr_planes_mma_enabled(const char* raw_env, bool tier_default) noexcept {
    if (raw_env && *raw_env) return raw_env[0] != '0';
    return tier_default;
}

/// Pure tri-state resolver for STRATA_POLY_WIDE_FAST_N32 (matches wide_mmvq::fast_wide_enabled()):
/// non-empty env wins (v[0] == '1' -> true, else false); unset/empty falls back to `tier_default`.
constexpr bool resolve_cuda_wide_fast_n32_enabled(const char* raw_env, bool tier_default) noexcept {
    if (raw_env && *raw_env) return raw_env[0] == '1';
    return tier_default;
}

/// Pure tri-state resolver for STRATA_POLY_GPU_TOPK (matches gpu_topk_enabled()):
/// non-empty env wins (first char in {'1','t','T','y','Y'} -> true, else false); unset/empty falls back to `tier_default`.
constexpr bool resolve_cuda_gpu_topk_enabled(const char* raw_env, bool tier_default) noexcept {
    if (raw_env && *raw_env) {
        const char c = raw_env[0];
        return c == '1' || c == 't' || c == 'T' || c == 'y' || c == 'Y';
    }
    return tier_default;
}

/// Pure tri-state resolver for STRATA_POLY_QSA_TOPK_V2:
/// - Explicit non-empty env wins ("1"/"true"/"yes"/"on", ASCII case-insensitive -> true, else false).
/// - When unset/empty, falls back to `tier_default`.
inline bool resolve_cuda_qsa_topk_v2_enabled(const char* raw_env, bool tier_default) noexcept {
    const int env = parse_optional_bool_str(raw_env);
    if (env >= 0) return env != 0;
    return tier_default;
}

/// True iff auto cuda_step_r64 (unset env, tier default ON) is excluded because any wide-row companion
/// (STRATA_POLY_CUDA_GR_PLANES_MMA, STRATA_POLY_Q8P_WIDE_TC, STRATA_POLY_CUDA_BF16_WIDE_GEMV) was explicitly
/// disabled via env (`0`, matching their `v[0] != '0'` parser).
inline bool cuda_step_r64_excluded_by_companions(const char* step_env, const char* gr_env,
                                                 const char* q8p_env, const char* bf16_env,
                                                 bool tier_default) noexcept {
    if (!tier_default) return false;
    if (step_env && *step_env) return false;
    const auto explicitly_off = [](const char* v) noexcept {
        return v != nullptr && v[0] == '0';
    };
    return explicitly_off(gr_env) || explicitly_off(q8p_env) || explicitly_off(bf16_env);
}

}  // namespace strata::poly::cuda_detail

#define STRATA_CUDA_TIER_BOOL_DEFAULT(field_name, baseline_default)                 \
    ([]() noexcept -> bool {                                                        \
        static ::std::atomic<int> strata_tier_slot_{-1};                            \
        return ::strata::poly::cuda_detail::cuda_tier_bool_query(                   \
            (field_name), (baseline_default), strata_tier_slot_);                   \
    }())

#define STRATA_CUDA_TIER_BOOL(field_name) STRATA_CUDA_TIER_BOOL_DEFAULT((field_name), false)

#define STRATA_CUDA_TIER_INT(field_name, baseline_default)                          \
    ([]() noexcept -> int {                                                         \
        static ::std::atomic<int> strata_tier_slot_{-1};                            \
        return ::strata::poly::cuda_detail::cuda_tier_int_query(                    \
            (field_name), (baseline_default), strata_tier_slot_);                   \
    }())
