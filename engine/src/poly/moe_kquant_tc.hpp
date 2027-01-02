// src/poly/moe_kquant_tc.hpp - Opt-in CUDA SM80+ K-quant/IQ4 (Q4_K/Q5_K/Q6_K/IQ4_XS) fused MoE prefill kernels.
//
// Opt-in (STRATA_POLY_CUDA_MOE_KQUANT_TC=1); auto-promoted on verified tiers under
// STRATA_CUDA_AUTOTUNE (set =0 or STRATA_CUDA_AUTOTUNE=0 to roll back). Zero edits to upstream Strata core.
// Fuses Q4_K/Q5_K/IQ4_XS (types 12/13/23) gate + up + SwiGLU + clamp + Q8_1 (exact 0-ULP expf, double-buffered 64-row)
// and Q4_K/Q5_K/Q6_K/IQ4_XS (types 12/13/14/23) down projection (adaptive 64-row / 128-row tiling) with deterministic
// place_ids store (zero atomicAdd) in Engine::moe_rows() via run_dn() and fused weighted atomicAdd scatter in
// cuda_moe_rows_agg() via run_dn_scatter(), with strictly SM80+ PTX and <= 48 KiB static SMEM (2 CTA/SM, zero opt-in
// SMEM). Extended paths (Q4_K/IQ4_XS down + IQ4_XS gate/up) are gated by ext_enabled().
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::moe_kquant_tc {

struct GroupDesc {
    int32_t g;      ///< index into bounds[0..n_cached] and slot_at[0..n_cached-1]
    int32_t start;  ///< flat routed-entry start index in [0, rc)
    int32_t count;  ///< rows in this tile, in [1, TILE_CN] (0 = sentinel padding, skipped immediately)
};

struct Args {
    const uint8_t* slot0 = nullptr;     ///< lowest 16B-aligned expert base pointer
    const int64_t* slot_at = nullptr;   ///< device byte offsets [n_cached], each >= 0 and 16B-aligned
    const int32_t* bounds = nullptr;    ///< device row bounds [n_cached + 1]
    const int32_t* tok_ids = nullptr;   ///< device token indices [rc] indexing xq rows [0, q_rows) (and out [0, acc_rows) in run_dn_scatter)
    const int32_t* place_ids = nullptr; ///< device output row indices [rc] for deterministic run_dn()
    const float* row_w = nullptr;       ///< device router weights [rc] for run_dn_scatter
    const void* xq = nullptr;           ///< device i8m activations [q_rows, n_embd] + d + ds
    void* hq = nullptr;                 ///< device i8m intermediate [rc, n_ff] + d + ds
    float* out = nullptr;               ///< device FP32 down outputs (place_ids store in run_dn, weighted atomicAdd via tok_ids in run_dn_scatter)
    void* scratch = nullptr;            ///< device scratch for GroupDesc table (>= required_scratch_bytes)
    size_t scratch_bytes = 0;           ///< capacity of scratch in bytes
    size_t gu_bytes = 0;                ///< bytes of one gate (or up) matrix: n_ff * (n_embd / 256) * (144 for Q4_K, 176 for Q5_K, 136 for IQ4_XS)
    size_t d_bytes = 0;                 ///< bytes of one down matrix: n_embd * (n_ff / 256) * (144 for Q4_K, 176 for Q5_K, 210 for Q6_K, 136 for IQ4_XS)
    size_t down_off = 0;                ///< byte offset of down matrix inside expert slot (must be % 16 == 0)
    int n_cached = 0;                   ///< number of active experts in sub-batch
    int rc = 0;                         ///< total routed rows belonging to these experts
    int64_t q_rows = 0;                 ///< row count of xq (tokens in window)
    int acc_rows = 0;                   ///< row count of out (>= rc for run_dn, > 0 for run_dn_scatter)
    int n_embd = 0;                     ///< hidden width (multiple of 256)
    int n_ff = 0;                       ///< expert intermediate width (multiple of 256)
    int gu_type = -1;                   ///< ggml type of gate (12 = Q4_K, 13 = Q5_K, or 23 = IQ4_XS when ext_enabled(), matching u_type)
    int u_type = -1;                    ///< ggml type of up (must match gu_type)
    int d_type = -1;                    ///< ggml type of down (13 = Q5_K, 14 = Q6_K, or 12 = Q4_K / 23 = IQ4_XS when ext_enabled())
    float clamp_limit = 0.0f;           ///< SwiGLU clamp limit (+inf for unclamped)
};

/// True when down-scatter kernels should select the 128-row 256-thread 2-CTA/SM path (average rows/expert > 64).
inline constexpr bool uses_128_tile(int n_cached, int rc) noexcept {
    return n_cached > 0 && rc > 0 && static_cast<int64_t>(rc) > static_cast<int64_t>(n_cached) * 64;
}

/// Exact scratch bytes required for the GPU GroupDesc plan table (covers both 64-row and 128-row plans).
inline size_t required_scratch_bytes(int n_cached, int rc) noexcept {
    if (n_cached <= 0 || rc <= 0) return 0;
    return (static_cast<size_t>(n_cached) + static_cast<size_t>(rc / 64)) * sizeof(GroupDesc);
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(GGML_USE_HIP) || defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__)
inline bool enabled() noexcept { return false; }
inline bool ext_enabled() noexcept { return false; }
inline void set_override(int mode) noexcept { (void) mode; }
inline bool device_supported() noexcept { return false; }
inline bool gu_ok(const Args& args) noexcept { (void) args; return false; }
inline bool dn_ok(const Args& args) noexcept { (void) args; return false; }
inline bool dn_scatter_ok(const Args& args) noexcept { (void) args; return false; }
inline bool run_gu(const Args& args, void* stream, bool plan_groups = true) noexcept {
    (void) args;
    (void) stream;
    (void) plan_groups;
    return false;
}
inline bool run_dn(const Args& args, void* stream, bool plan_groups = true) noexcept {
    (void) args;
    (void) stream;
    (void) plan_groups;
    return false;
}
inline bool run_dn_scatter(const Args& args, void* stream, bool plan_groups = true) noexcept {
    (void) args;
    (void) stream;
    (void) plan_groups;
    return false;
}
#else
/// True when STRATA_POLY_CUDA_MOE_KQUANT_TC is enabled ("1", "true", "on", case-insensitive), or auto-promoted
/// on verified tiers when unset (STRATA_CUDA_AUTOTUNE=0 or =0 rolls back; default false elsewhere).
bool enabled() noexcept;

/// True when extended SM80+ paths (Q4_K down scatter + IQ4_XS gate/up) are active:
/// honors set_override() first, then explicit STRATA_POLY_CUDA_MOE_KQUANT_TC env on any SM80+ GPU,
/// otherwise requires both cuda_moe_kquant_tc and cuda_moe_kquant_tc_ext in active_cuda_tier_defaults().
bool ext_enabled() noexcept;

/// Test override: -1 = read env/tier, 0 = force OFF, 1 = force ON.
void set_override(int mode) noexcept;

/// True when the active CUDA device is SM80+ (returns false safely on error or cc < 8).
bool device_supported() noexcept;

/// True when `args` satisfies all run_gu preconditions (including enabled() && device_supported()).
bool gu_ok(const Args& args) noexcept;

/// True when `args` satisfies all run_dn preconditions (including enabled() && device_supported()).
bool dn_ok(const Args& args) noexcept;

/// True when `args` satisfies all run_dn_scatter preconditions (including enabled() && device_supported()).
bool dn_scatter_ok(const Args& args) noexcept;

/// Launches optional plan_groups_k<64> + gu_{q4k,q5k,iq4xs}_tc_64_k on `stream`.
/// Returns false without launching or modifying memory if any GU precondition fails.
bool run_gu(const Args& args, void* stream, bool plan_groups = true) noexcept;

/// Launches optional plan_groups_k + Q4_K/Q5_K/Q6_K/IQ4_XS deterministic down kernel (place_ids store,
/// zero atomicAdd) on `stream`.
/// Always plans 128-row tiles when uses_128_tile(args.n_cached, args.rc) is true; otherwise honors `plan_groups`.
/// Returns false without launching or modifying memory unless dn_ok(args).
bool run_dn(const Args& args, void* stream, bool plan_groups = true) noexcept;

/// Launches optional plan_groups_k + Q4_K/Q5_K/Q6_K/IQ4_XS fused weighted atomicAdd scatter down kernel on `stream`.
/// Always plans 128-row tiles when uses_128_tile(args.n_cached, args.rc) is true; otherwise honors `plan_groups`.
/// Returns false without launching or modifying memory unless dn_scatter_ok(args).
bool run_dn_scatter(const Args& args, void* stream, bool plan_groups = true) noexcept;
#endif

}  // namespace strata::poly::moe_kquant_tc
