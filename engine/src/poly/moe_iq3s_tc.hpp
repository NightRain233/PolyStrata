// src/poly/moe_iq3s_tc.hpp - Opt-in CUDA SM80+ SWAR IQ3_S + mma.sync.m16n8k32 fused MoE prefill kernels.
//
// Opt-in (STRATA_POLY_CUDA_MOE_IQ3S_TC=1); auto-promoted on verified sm120-8g-wddm-32g tier under
// STRATA_CUDA_AUTOTUNE (set =0 or STRATA_CUDA_AUTOTUNE=0 to roll back). Zero edits to upstream Strata core.
// Fuses cached IQ3_S (type 21) gate + up + SwiGLU + clamp + Q8_1 (exact 0-ULP expf) and down projection:
// moe_rows() uses run_gu / run_dn (place_ids store); cuda_moe_rows_agg() uses run_gu / run_dn_scatter
// (fused weighted atomicAdd into tok_ids).
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::moe_iq3s_tc {

struct GroupDesc {
    int32_t g;      ///< index into bounds[0..n_cached] and slot_at[0..n_cached-1]
    int32_t start;  ///< flat routed-entry start index in [0, rc)
    int32_t count;  ///< rows in this tile, in [1, 64] (0 = sentinel padding, skipped immediately)
};

struct Args {
    const uint8_t* slot0 = nullptr;       ///< lowest 16B-aligned cached expert base pointer
    const int64_t* slot_at = nullptr;     ///< device byte offsets [n_cached], each >= 0 and 16B-aligned
    const int32_t* bounds = nullptr;      ///< device row bounds [n_cached + 1]
    const int32_t* tok_ids = nullptr;     ///< device token indices [rc] indexing xq rows [0, q_rows) (and out in run_dn_scatter)
    const int32_t* place_ids = nullptr;   ///< device output row indices [rc] scattering out rows (run_dn)
    const float* row_w = nullptr;         ///< device router weights [rc] for run_dn_scatter
    const void* xq = nullptr;             ///< device i8m activations [q_rows, n_embd] + d + ds
    void* hq = nullptr;                   ///< device i8m intermediate [rc, n_ff] + d + ds
    float* out = nullptr;                 ///< device FP32 down outputs (scattered via place_ids or atomicAdd via tok_ids)
    void* scratch = nullptr;              ///< device scratch for GroupDesc table (>= required_scratch_bytes)
    size_t scratch_bytes = 0;             ///< capacity of scratch in bytes
    size_t gu_bytes = 0;                  ///< bytes of one gate (or up) matrix: n_ff * (n_embd / 256) * 110
    size_t d_bytes = 0;                   ///< bytes of one down matrix: n_embd * (n_ff / 256) * 110
    size_t down_off = 0;                  ///< byte offset of down matrix inside expert slot (L.gu2(), must be % 16 == 0)
    int n_cached = 0;                     ///< number of cached experts
    int rc = 0;                           ///< total routed rows belonging to cached experts
    int64_t q_rows = 0;                   ///< row count of xq (tokens in batch when by_token=true)
    int acc_rows = 0;                     ///< row count of out for run_dn_scatter
    int n_embd = 0;                       ///< hidden width (multiple of 256)
    int n_ff = 0;                         ///< expert intermediate width (multiple of 256)
    int gu_type = -1;                     ///< ggml type of gate (must be 21 = IQ3_S for run_gu/run)
    int u_type = -1;                      ///< ggml type of up (must be 21 = IQ3_S for run_gu/run)
    int d_type = -1;                      ///< ggml type of down (must be 21 = IQ3_S for run_dn/run)
    float clamp_limit = 0.0f;             ///< SwiGLU clamp limit (+inf for unclamped)
};

/// True when STRATA_POLY_CUDA_MOE_IQ3S_TC is enabled ("1", "true", "on", case-insensitive), or auto-promoted
/// on verified sm120-8g-wddm-32g tier when unset (STRATA_CUDA_AUTOTUNE=0 or =0 rolls back; default false elsewhere).
bool enabled() noexcept;

/// Test override: -1 = read env, 0 = force OFF, 1 = force ON.
void set_override(int mode) noexcept;

/// True when the active CUDA device is SM80+ (returns false safely on error or cc < 8).
bool device_supported() noexcept;

/// Exact scratch bytes required for the GPU GroupDesc plan table.
inline size_t required_scratch_bytes(int n_cached, int rc) noexcept {
    if (n_cached <= 0 || rc <= 0) return 0;
    return (static_cast<size_t>(n_cached) + static_cast<size_t>(rc / 64)) * sizeof(GroupDesc);
}

/// Launches optional plan_groups_k + gu_iq3s_tc on `stream`.
/// Returns false without launching or modifying memory if any GU precondition fails.
bool run_gu(const Args& args, void* stream, bool plan_groups = true) noexcept;

/// Launches optional plan_groups_k + dn_iq3s_tc on `stream` using args.down_off.
/// Returns false without launching or modifying memory if any DN precondition fails.
bool run_dn(const Args& args, void* stream, bool plan_groups = true) noexcept;

/// True when `args` satisfies all run_dn_scatter preconditions (including enabled() && device_supported()).
bool dn_scatter_ok(const Args& args) noexcept;

/// Launches optional plan_groups_k + dn_iq3s_tc_k<*, true> fused weighted atomicAdd scatter on `stream`.
/// Returns false without launching or modifying memory unless dn_scatter_ok(args).
bool run_dn_scatter(const Args& args, void* stream, bool plan_groups = true) noexcept;

/// Convenience wrapper: validates both GU and DN preconditions before launching
/// run_gu(args, stream, true) then run_dn(args, stream, false).
/// Returns false without launching if either precondition check fails, or false if either launch fails.
bool run(const Args& args, void* stream) noexcept;

}  // namespace strata::poly::moe_iq3s_tc
