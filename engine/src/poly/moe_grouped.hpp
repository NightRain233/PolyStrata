// src/poly/moe_grouped.hpp - Poly-owned 2-launch fused MoE grouped kernels (gate+up+SwiGLU+Q8_1 + Mode-8 LDS down).
//
// Opt-in via STRATA_POLY_MOE_FUSED=1 (default OFF).  Zero edits to upstream Strata core.
// Supports split-bank u32 LDS codebook staging + branchless SWAR sign negation for IQ2_XXS/XS/S, staged sign masks for
// IQ3_XXS/S, staged grid for IQ1_S/M, plus IQ4_XS, Q2_K..Q6_K, and Q8_0 at n >= 1 on CUDA and wave32 HIP, with 16-warp
// (NT=512) specialization for Qwen4 2048x512 on sm_89 and sm_120.
#pragma once

#include "poly_env.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Required scratch size in bytes for `PolyMoeFusedArgs::grp_buf` to enable GPU expert dedup up to 512 slots
/// (64 tokens x 8 experts, e.g. concurrent C4/C8 + multi-step batch MTP).
inline constexpr int kPolyMoeMaxGroupSlots = 512;
inline constexpr size_t kPolyMoeGroupBytes = 6144;

struct PolyMoeGroups {
    int32_t n_groups;
    int32_t pad;
    int32_t grp_expert[kPolyMoeMaxGroupSlots];
    uint16_t grp_start[kPolyMoeMaxGroupSlots + 1];
    uint16_t ent_slot[kPolyMoeMaxGroupSlots];
    uint16_t ent_tok[kPolyMoeMaxGroupSlots];
};
static_assert(sizeof(PolyMoeGroups) <= kPolyMoeGroupBytes, "PolyMoeGroups must fit kPolyMoeGroupBytes");

struct PolyMoeFusedArgs {
    const void* const* table = nullptr;  ///< device table of expert blob pointers [n_expert]
    const int32_t* ids = nullptr;        ///< device routing expert IDs [n_tok * n_used]
    size_t up_off = 0;                   ///< byte offset of up matrix inside expert blob (L.gu_bytes)
    size_t down_off = 0;                 ///< byte offset of down matrix inside expert blob (L.gu2())
    const void* xq = nullptr;            ///< device Q8_1 input activations [n_tok, n_embd / 32]
    void* hq = nullptr;                  ///< device Q8_1 intermediate scratch [n_tok * n_used, n_ff / 32]
    float* out = nullptr;                ///< device FP32 down outputs [n_tok * n_used, n_embd]
    void* grp_buf = nullptr;             ///< optional >= kPolyMoeGroupBytes scratch for multi-token expert dedup (rr <= 512)
    size_t grp_bytes = 1024;             ///< capacity of grp_buf in bytes (must be >= kPolyMoeGroupBytes for dedup)
    bool grp_ready = false;              ///< true when caller already populated PolyMoeGroups in grp_buf on GPU
    const float* gate_scale = nullptr;   ///< optional per-expert gate scales [n_expert]
    const float* up_scale = nullptr;     ///< optional per-expert up scales [n_expert]
    float clamp_limit = 0.0f;            ///< SwiGLU clamp limit (+inf for unclamped)
    int n_tok = 0;                       ///< tokens n >= 1
    int n_used = 0;                      ///< routed experts per token
    int n_embd = 0;                      ///< hidden width (<= 4096)
    int n_ff = 0;                        ///< expert intermediate width (<= 4096, multiple of 32)
    bool residency_verified = false;     ///< true when caller verified all_cached && !split for this non-chunked launch
};

/// True when STRATA_POLY_MOE_FUSED=1 (default false).
bool poly_moe_fused_enabled() noexcept;

/// Pure parser for STRATA_POLY_CUDA_MOE_TILED tiled-grouping flag:
///   nullptr / "" -> -1 (defer to active_cuda_tier_defaults().cuda_moe_tiled)
///   "1" / "nt512" / "2" / "nont512" (ASCII case-insensitive) -> 1 (explicit ON)
///   "0" / "0,nt512" / "nt512_only" / other -> 0 (explicit OFF)
inline int parse_cuda_moe_tiled_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return -1;
    using strata::poly::env::detail::ieq_literal;
    if (ieq_literal(v, "1") || ieq_literal(v, "nt512") || ieq_literal(v, "2") || ieq_literal(v, "nont512")) return 1;
    return 0;
}

/// Pure parser for STRATA_POLY_CUDA_MOE_TILED K-quant/Q8_0 NT=512 dispatch token:
///   nullptr / "" / "1" / other -> -1 (defer to active_cuda_tier_defaults().cuda_moe_kquant_nt512)
///   "nt512" / "2" / "0,nt512" / "nt512_only" (ASCII case-insensitive) -> 1 (explicit ON)
///   "0" / "nont512" (ASCII case-insensitive) -> 0 (explicit OFF)
inline int parse_cuda_moe_kquant_nt512_env(const char* v) noexcept {
    if (v == nullptr || v[0] == '\0') return -1;
    using strata::poly::env::detail::ieq_literal;
    if (ieq_literal(v, "nt512") || ieq_literal(v, "2") || ieq_literal(v, "0,nt512") || ieq_literal(v, "nt512_only")) {
        return 1;
    }
    if (ieq_literal(v, "0") || ieq_literal(v, "nont512")) return 0;
    return -1;
}

/// True when STRATA_POLY_CUDA_MOE_TILED enables tiled grouping on CUDA (default false on ungraduated tiers; always false on HIP/Metal/SYCL).
bool poly_moe_fused_tiled_enabled() noexcept;

/// True when STRATA_POLY_CUDA_MOE_Q3_OPT=1 on CUDA (default false; always false on HIP/Metal/SYCL).
bool poly_moe_fused_q3_opt_enabled() noexcept;

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
inline bool poly_moe_fused_kquant_nt512_enabled() noexcept { return false; }
inline void poly_moe_fused_set_kquant_nt512(int) noexcept {}
#else
/// True when STRATA_POLY_CUDA_MOE_TILED=nt512|2|0,nt512|nt512_only on CUDA, or auto-promoted by
/// active_cuda_tier_defaults().cuda_moe_kquant_nt512 when unset/"1" (default false on all tiers; always false on HIP/Metal/SYCL).
bool poly_moe_fused_kquant_nt512_enabled() noexcept;

/// Test override for CUDA K-quant/Q8_0 NT=512 dispatch: -1 = env / active tier default, 0 = off, 1 = on.
void poly_moe_fused_set_kquant_nt512(int mode) noexcept;
#endif

/// True when the fused 2-launch MoE path supports these quant formats and dimensions.
bool poly_moe_fused_supported(int gu_type, int d_type, int n_embd, int n_ff) noexcept;

/// Populates `PolyMoeGroups` in `grp_buf` on GPU for `rr` routed slots (`rr <= kPolyMoeMaxGroupSlots`).
void poly_moe_group_run(const int32_t* ids, int rr, int n_used, void* grp_buf, void* stream);

/// Runs the fused 2-launch MoE path (or 3-launch with GPU dedup when n_tok > 1 && n_tok * n_used <= 64 && grp_buf).
/// Returns false without launching anything if preconditions are not met.
bool poly_moe_fused_run(int gu_type, int d_type, const PolyMoeFusedArgs& args, void* stream);

/// Test / benchmark override for 16-warp NT=512 dispatch: -1 = auto (sm_89/sm_120 at 2048x512), 0 = NT=256, 1 = NT=512.
void poly_moe_fused_set_nt512(int mode) noexcept;

/// Test override for GPU expert dedup grouping: -1 = auto (n_tok > 1 && rr <= 64), 0 = off, 1 = force on when rr <= 64.
void poly_moe_fused_set_force_group(int mode) noexcept;

/// Test override for CUDA tiled SMEM-histogram grouping + MAX_CN=8 dispatch: -1 = env, 0 = off, 1 = on.
void poly_moe_fused_set_tiled(int mode) noexcept;

/// Test / benchmark override for CUDA Q3 register/dispatch/SWAR/warp-coop opt: -1 = env, 0 = off, 1 = on.
void poly_moe_fused_set_q3_opt(int mode) noexcept;

/// True when STRATA_POLY_CUDA_MOE_HYBRID_TC=1 on CUDA SM80+ (default false; always false on HIP/Metal/SYCL).
bool poly_moe_hybrid_tc_enabled() noexcept;

/// Test override for CUDA SM80+ hybrid Hot-TC + Cold-SIMT MoE dispatch: -1 = env, 0 = off, 1 = on.
void poly_moe_hybrid_tc_set(int mode) noexcept;

/// Pre-allocates per-(device, stream) hybrid TC side stream, events, and cold scratch outside CUDA Graph capture.
/// No-op when disabled or on non-CUDA / < SM80 devices.
void poly_moe_hybrid_tc_prepare(int max_rr, int n_ff, void* stream = nullptr) noexcept;

/// Releases per-(device, stream) hybrid TC side stream, events, and cold scratch for `stream`.
/// Safe no-op when absent or on non-CUDA builds.
#if defined(__HIPCC__) || defined(__HIP_PLATFORM_AMD__) || defined(STRATA_USE_HIP) || \
    defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
inline void poly_moe_hybrid_tc_release(void*) noexcept {}
#else
void poly_moe_hybrid_tc_release(void* stream) noexcept;
#endif

namespace detail {

/// Internal CUDA SM80+ hybrid Hot-TC + Cold-SIMT dispatcher (returns false cleanly when unsupported or unready).
bool poly_moe_hybrid_tc_run(int gu_type, int d_type, const PolyMoeFusedArgs& args, void* stream);

/// Internal SIMT cold-bucket launcher reusing poly_gu_fused_kernel + poly_down_lds_kernel on pre-built groups.
bool poly_moe_fused_run_cold(int gu_type, int d_type, const PolyMoeFusedArgs& args, int max_cn, int grid_y_cap,
                             void* stream);

}  // namespace detail

}  // namespace strata::poly
