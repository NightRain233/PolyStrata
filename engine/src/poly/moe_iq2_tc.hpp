// src/poly/moe_iq2_tc.hpp - Opt-in CUDA SM80+ IQ2_XS/IQ2_S/IQ3_XXS fused MoE prefill Tensor Core kernels.
//
// Reuses STRATA_POLY_CUDA_MOE_IQ3S_TC (set =1/true/on to enable on any SM80+ GPU, =0/false/off to roll back);
// auto-promoted strictly on verified sm120-8g-wddm-32g tier (!is_muse_glimmer && !dump) under STRATA_CUDA_AUTOTUNE
// (STRATA_CUDA_AUTOTUNE=0 rolls back; default false on all other tiers). Zero edits to upstream Strata core.
// Fuses IQ2_XS/IQ2_S (types 17/22) gate + up + SwiGLU + clamp + Q8_1 (exact 0-ULP expf) and IQ2_S/IQ3_XXS
// (types 22/18) down projection with fused weighted atomicAdd scatter in both Engine::moe_rows() and
// cuda_moe_rows_agg(), using adaptive 64-row / 128-row tiling with strictly SM80+ PTX and <= 48 KiB static SMEM
// (2 CTA/SM, zero opt-in SMEM).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::moe_iq2_tc {

struct GroupDesc {
    int32_t g;      ///< index into bounds[0..n_cached] and slot_at[0..n_cached-1]
    int32_t start;  ///< flat routed-entry start index in [0, rc)
    int32_t count;  ///< rows in this tile, in [1, TILE_CN] (0 = sentinel padding, skipped immediately)
};

struct Args {
    const uint8_t* slot0 = nullptr;     ///< lowest 16B-aligned expert base pointer
    const int64_t* slot_at = nullptr;   ///< device byte offsets [n_cached], each >= 0 and 16B-aligned
    const int32_t* bounds = nullptr;    ///< device row bounds [n_cached + 1]
    const int32_t* tok_ids = nullptr;   ///< device token indices [rc] indexing xq rows [0, q_rows) and out [0, acc_rows)
    const float* row_w = nullptr;       ///< device router weights [rc] for run_dn_scatter
    const void* xq = nullptr;           ///< device i8m activations [q_rows, n_embd] + d + ds
    void* hq = nullptr;                 ///< device i8m intermediate [rc, n_ff] + d + ds
    float* out = nullptr;               ///< device FP32 down outputs (weighted atomicAdd via tok_ids)
    void* scratch = nullptr;            ///< device scratch for GroupDesc table (>= required_scratch_bytes)
    size_t scratch_bytes = 0;           ///< capacity of scratch in bytes
    size_t gu_bytes = 0;                ///< bytes of one gate (or up) matrix: n_ff * (n_embd / 256) * (74 for IQ2_XS, 82 for IQ2_S)
    size_t d_bytes = 0;                 ///< bytes of one down matrix: n_embd * (n_ff / 256) * (98 for IQ3_XXS, 82 for IQ2_S)
    size_t down_off = 0;                ///< byte offset of down matrix inside expert slot (must be % 16 == 0)
    int n_cached = 0;                   ///< number of active experts in sub-batch
    int rc = 0;                         ///< total routed rows belonging to these experts
    int64_t q_rows = 0;                 ///< row count of xq (tokens in window)
    int acc_rows = 0;                   ///< row count of out for run_dn_scatter
    int n_embd = 0;                     ///< hidden width (multiple of 256)
    int n_ff = 0;                       ///< expert intermediate width (multiple of 256)
    int gu_type = -1;                   ///< ggml type of gate (must be 17 = IQ2_XS or 22 = IQ2_S for run_gu, matching u_type)
    int u_type = -1;                    ///< ggml type of up (must match gu_type: 17 = IQ2_XS or 22 = IQ2_S for run_gu)
    int d_type = -1;                    ///< ggml type of down (must be 18 = IQ3_XXS or 22 = IQ2_S for run_dn_scatter)
    float clamp_limit = 0.0f;           ///< SwiGLU clamp limit (+inf for unclamped)
};

/// True when down-scatter should select the 128-row 256-thread 2-CTA/SM kernel (average rows/expert > 64).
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
inline void set_override(int mode) noexcept { (void) mode; }
inline bool device_supported() noexcept { return false; }
inline bool gu_ok(const Args& args) noexcept { (void) args; return false; }
inline bool dn_scatter_ok(const Args& args) noexcept { (void) args; return false; }
inline bool run_gu(const Args& args, void* stream, bool plan_groups = true) noexcept {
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
/// True when STRATA_POLY_CUDA_MOE_IQ3S_TC is enabled ("1", "true", "on", case-insensitive), or auto-promoted
/// strictly on verified sm120-8g-wddm-32g tier when unset (STRATA_CUDA_AUTOTUNE=0 or =0 rolls back; default false elsewhere).
bool enabled() noexcept;

/// Test override: -1 = read env/tier, 0 = force OFF, 1 = force ON.
void set_override(int mode) noexcept;

/// True when the active CUDA device is SM80+ and cubins are compiled for SM80+ (returns false safely on error or cc < 8).
bool device_supported() noexcept;

/// True when `args` satisfies all run_gu preconditions (including enabled() && device_supported()).
bool gu_ok(const Args& args) noexcept;

/// True when `args` satisfies all run_dn_scatter preconditions (including enabled() && device_supported()).
bool dn_scatter_ok(const Args& args) noexcept;

/// Launches optional plan_groups_k<64> + gu_{iq2xs,iq2s}_tc_64_k on `stream`.
/// Returns false without launching or modifying memory if any GU precondition fails.
bool run_gu(const Args& args, void* stream, bool plan_groups = true) noexcept;

/// Launches optional plan_groups_k + IQ2_S/IQ3_XXS fused weighted atomicAdd scatter down kernel on `stream`.
/// Always plans 128-row tiles when uses_128_tile(args.n_cached, args.rc) is true; otherwise honors `plan_groups`.
/// Returns false without launching or modifying memory unless dn_scatter_ok(args).
bool run_dn_scatter(const Args& args, void* stream, bool plan_groups = true) noexcept;
#endif

}  // namespace strata::poly::moe_iq2_tc
