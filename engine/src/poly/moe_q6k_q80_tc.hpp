// src/poly/moe_q6k_q80_tc.hpp - Opt-in CUDA SM80+ Q6_K fused gate+up+SwiGLU+Q8_1 MoE prefill TC kernels.
//
// Shares STRATA_POLY_CUDA_MOE_KQUANT_TC opt-in & tier promotion with moe_kquant_tc (set =0 or
// STRATA_CUDA_AUTOTUNE=0 to roll back; zero new switches, zero edits to upstream Strata core).
// Fuses Q6_K (type 14) gate + up + SwiGLU + clamp + Q8_1 (exact 0-ULP expf, adaptive 64-row 128T /
// 128-row 256T 2Mx4N static-SMEM <= 48 KiB, 2 CTA/SM) in both Engine::moe_rows() and cuda_moe_rows_agg().
// Q6_K down projection continues to route through moe_kquant_tc::run_dn_scatter.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::moe_q6k_q80_tc {

struct GroupDesc {
    int32_t g;      ///< index into bounds[0..n_cached] and slot_at[0..n_cached-1]
    int32_t start;  ///< flat routed-entry start index in [0, rc)
    int32_t count;  ///< rows in this tile, in [1, TILE_CN] (0 = sentinel padding, skipped immediately)
};

struct Args {
    const uint8_t* slot0 = nullptr;     ///< lowest 16B-aligned expert base pointer
    const int64_t* slot_at = nullptr;   ///< device byte offsets [n_cached], each >= 0 and 16B-aligned
    const int32_t* bounds = nullptr;    ///< device row bounds [n_cached + 1]
    const int32_t* tok_ids = nullptr;   ///< device token indices [rc] indexing xq rows [0, q_rows)
    const float* row_w = nullptr;       ///< unused (kept for uniform caller arg-fill)
    const void* xq = nullptr;           ///< device i8m activations [q_rows, n_embd] + d + ds
    void* hq = nullptr;                 ///< device i8m intermediate [rc, n_ff] + d + ds
    float* out = nullptr;               ///< unused (down scatter handled by moe_kquant_tc)
    void* scratch = nullptr;            ///< device scratch for GroupDesc table (>= required_scratch_bytes)
    size_t scratch_bytes = 0;           ///< capacity of scratch in bytes
    size_t gu_bytes = 0;                ///< bytes of one gate (or up) matrix: n_ff * (n_embd / 256) * 210
    size_t d_bytes = 0;                 ///< unused
    size_t down_off = 0;                ///< unused
    int n_cached = 0;                   ///< number of active experts in sub-batch
    int rc = 0;                         ///< total routed rows belonging to these experts
    int64_t q_rows = 0;                 ///< row count of xq (tokens in window)
    int acc_rows = 0;                   ///< unused
    int n_embd = 0;                     ///< hidden width (multiple of 256)
    int n_ff = 0;                       ///< expert intermediate width (multiple of 256)
    int gu_type = -1;                   ///< ggml type of gate (14 = Q6_K, matching u_type)
    int u_type = -1;                    ///< ggml type of up (must match gu_type)
    int d_type = -1;                    ///< unused
    float clamp_limit = 0.0f;           ///< SwiGLU clamp limit (+inf for unclamped)
};

/// True when kernels should select the 128-row 256-thread 2Mx4N path (average rows/expert > 64).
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
inline void set_tile_override(int mode) noexcept { (void) mode; }
inline bool device_supported() noexcept { return false; }
inline bool gu_ok(const Args& args) noexcept { (void) args; return false; }
inline bool dn_scatter_ok(const Args& args) noexcept { (void) args; return false; }
inline bool run_gu(const Args& args, void* stream, bool plan_groups = true) noexcept {
    (void) args; (void) stream; (void) plan_groups; return false;
}
inline bool run_dn_scatter(const Args& args, void* stream, bool plan_groups = true) noexcept {
    (void) args; (void) stream; (void) plan_groups; return false;
}
#else
bool enabled() noexcept;
void set_override(int mode) noexcept;
void set_tile_override(int mode) noexcept;
bool device_supported() noexcept;
bool gu_ok(const Args& args) noexcept;
inline bool dn_scatter_ok(const Args& args) noexcept { (void) args; return false; }
bool run_gu(const Args& args, void* stream, bool plan_groups = true) noexcept;
inline bool run_dn_scatter(const Args& args, void* stream, bool plan_groups = true) noexcept {
    (void) args; (void) stream; (void) plan_groups; return false;
}
#endif

}  // namespace strata::poly::moe_q6k_q80_tc
