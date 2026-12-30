// src/poly/moe_nvfp4_sm120.hpp - Opt-in Blackwell sm_120a grouped MoE-NVFP4 decode & batch operators.
//
// Controlled by STRATA_POLY_CUDA_MOE_NVFP4=1 (default OFF; 0 B extra VRAM when OFF or when no NVFP4 MoE layers
// exist).  Combines:
//   - R = 1:        256-thread fused FP32-activation NVFP4 gate+up+SwiGLU GEMV + 2-row overlapped NVFP4 down GEMV
//                   (0 B SMEM, skips grouper, zero activation quantization error; __ldcs weights when L2-stream ON).
//   - R = 2..5:     (or R = 2..8 when STRATA_POLY_CUDA_MOE_NVFP4_L2_STREAM is active) GPU SMEM-histogram hot-first
//                   tiled grouper (TILE_CN=8) + 128-thread grouped FP32-activation NVFP4 gate+up+SwiGLU GEMV +
//                   4-row NVFP4 down GEMV (__ldcs weights when L2-stream ON).
//   - R = 6..32:    (or R = 9..32 when L2-stream ON) Single-stream grouped sm_120a m16n8k64 W4A4x2 Tensor Core
//                   (64x16, 4W, 2-stage cp.async, CG_W=true; L2::evict_first cache hint on weights when L2-stream ON).
//   - R = 33..256:  Single-stream grouped sm_120a m16n8k64 W4A4x2 Tensor Core (64x32, 4W, 2-stage cp.async, CG_W=false).
//
// Reuses the engine's existing g_ (TC GU output) and h_ (GEMV SwiGLU output) scratch buffers; per-(device, stream)
// scratch holds only the GPU group table (~28 KiB) plus two-term NVFP4 activation buffers xq and hq (< 1.8 MiB at max
// slots).  Zero host synchronization on the hot path; fully CUDA Graph capturable after moe_nvfp4_sm120_prepare().
#pragma once

#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

/// Maximum routed slots (n_tok * n_used) supported by the sm_120a grouped MoE-NVFP4 operator.
inline constexpr int kMoeNvfp4Sm120MaxSlots = 2048;

/// Arguments for moe_nvfp4_sm120_run().
///
/// Alignment preconditions:
/// - `x`, `out`, `g_buf` (required for `n_tok >= moe_nvfp4_sm120_tc_min_tokens()`), and `h_buf`
///   (required for `n_tok < moe_nvfp4_sm120_tc_min_tokens()`) must be 16-byte aligned.
/// - `up_off` and `down_off` must be 8-byte aligned (16-byte aligned unlocks the `KK=256` 16B `cp.async` TC path).
/// - Every non-null device pointer `table[e]` (for `0 <= e < n_expert`) must be 16-byte aligned when the `KK=256`
///   16B `cp.async` TC path is eligible (`(k_cols % 256 == 0) && ((up_off | down_off) % 16 == 0)`), and 8-byte aligned
///   otherwise (engine expert cache slots and staging slots satisfy >= 16-byte alignment).
struct MoeNvfp4Sm120Args {
    const void* const* table = nullptr;  ///< device pointer array [n_expert] to [gate | up | down] NVFP4 blobs
    const int32_t* ids = nullptr;        ///< device routing expert IDs [n_tok * n_used]
    size_t up_off = 0;                   ///< byte offset of up matrix inside expert blob (8B aligned; 16B for KK=256)
    size_t down_off = 0;                 ///< byte offset of down matrix inside expert blob (8B aligned; 16B for KK=256)
    const float* x = nullptr;            ///< device FP32 input activations [n_tok, n_embd] (16B aligned)
    float* g_buf = nullptr;              ///< caller scratch [rr, 2 * n_ff], reused for TC GU output (16B aligned)
    float* h_buf = nullptr;              ///< caller scratch [rr, n_ff], reused for GEMV SwiGLU output (16B aligned)
    float* out = nullptr;                ///< device FP32 down outputs [rr, n_embd] (16B aligned)
    const float* gate_scale = nullptr;   ///< optional per-expert gate scales [n_expert]
    const float* up_scale = nullptr;     ///< optional per-expert up scales [n_expert]
    float clamp_limit = std::numeric_limits<float>::infinity();
    int n_expert = 0;
    int n_tok = 0;
    int n_used = 0;
    int n_embd = 0;
    int n_ff = 0;
    // Optional W2-1 fused routing (STRATA_POLY_CUDA_MOE_NVFP4_FUSED_AUX=1): when `router_logits != nullptr`,
    // `moe_nvfp4_sm120_run()` fuses route<8> + wide grouper + 1-pass x2_quant into one PDL launch, writing
    // `route_ids` and `wts` directly (or returns false cleanly without launching if preconditions are not met).
    const float* router_logits = nullptr;
    int32_t* route_ids = nullptr;
    float* wts = nullptr;
    int route_gate = 0;
    float route_in_scale = 1.0f;
    const float* route_bias = nullptr;
    const float* route_escale = nullptr;
    bool route_norm = true;
    float route_w_scale = 0.0f;
    int route_bias_from_rank = 0;
};

#if !defined(STRATA_POLY_MOE_NVFP4_SM120) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || \
    defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool moe_nvfp4_sm120_enabled() noexcept { return false; }
inline void moe_nvfp4_sm120_set_override(int) noexcept {}
inline bool moe_nvfp4_l2_stream_enabled() noexcept { return false; }
inline void moe_nvfp4_l2_stream_override(int) noexcept {}
inline void moe_nvfp4_l2_stream_reset_env_cache_for_test() noexcept {}
inline int moe_nvfp4_sm120_tc_min_tokens() noexcept { return 6; }
inline bool moe_nvfp4_sm120_run_gemv_nostream_for_test(const MoeNvfp4Sm120Args&, void*) { return false; }
inline bool moe_nvfp4_sm120_built(void* = nullptr) noexcept { return false; }
inline bool moe_nvfp4_sm120_supported(int, int, int, int, int, int, void* = nullptr) noexcept { return false; }
inline void moe_nvfp4_sm120_prepare(int, int, int, int, void*) {}
inline void moe_nvfp4_sm120_release(void* = nullptr) noexcept {}
inline bool moe_nvfp4_sm120_run(const MoeNvfp4Sm120Args&, void*) { return false; }

#else

/// True when STRATA_POLY_CUDA_MOE_NVFP4 is enabled (or overridden on for tests). Default OFF.
bool moe_nvfp4_sm120_enabled() noexcept;

/// Test override: -1 = follow STRATA_POLY_CUDA_MOE_NVFP4 env, 0 = force off, 1 = force on.
void moe_nvfp4_sm120_set_override(int mode) noexcept;

/// True when opt-in MoE-NVFP4 L2-streaming (`__ldcs` GEMV extended to R<=8 + `L2::evict_first` `cp.async.cg` weight
/// loads on TC<64,16> R>=9) is active. Controlled by STRATA_POLY_CUDA_MOE_NVFP4_L2_STREAM (default OFF on all tiers;
/// STRATA_CUDA_AUTOTUNE=0 forces OFF atomically).
bool moe_nvfp4_l2_stream_enabled() noexcept;

/// Test override: -1 = follow env + autotune, 0 = force off, 1 = force on.
void moe_nvfp4_l2_stream_override(int mode) noexcept;

/// Resets cached STRATA_POLY_CUDA_MOE_NVFP4_L2_STREAM env state for unit tests mutating process env.
void moe_nvfp4_l2_stream_reset_env_cache_for_test() noexcept;

/// Minimum token count routed to grouped W4A4x2 Tensor Core path (9 when L2-streaming is active, 6 otherwise).
int moe_nvfp4_sm120_tc_min_tokens() noexcept;

/// Test-only helper launching the non-streaming (STREAM_W=false) GEMV path for R = 1..8 to verify 0-ULP parity
/// against STREAM_W=true across R = 1..8 (including cn = 6, 7, 8).
bool moe_nvfp4_sm120_run_gemv_nostream_for_test(const MoeNvfp4Sm120Args& args, void* stream);

/// True when the active device is compute capability 12.x and this binary contains the sm_120a FP4 kernels.
/// Capture-safe: if unprobed while `stream` is capturing, returns false without allocating or permanently caching.
bool moe_nvfp4_sm120_built(void* stream = nullptr) noexcept;

/// True when the quant formats, dimensions, slot count, and runtime device support this operator.
bool moe_nvfp4_sm120_supported(int gu_type, int d_type, int n_embd, int n_ff, int n_tok, int n_used,
                               void* stream = nullptr) noexcept;

/// Pre-allocates per-(device, stream) scratch (group table + two-term NVFP4 activation buffers) outside capture.
/// Safe to call repeatedly: grows monotonically, no-op if already sized, never allocates during capture or when OFF.
void moe_nvfp4_sm120_prepare(int max_tok, int max_rr, int n_embd, int n_ff, void* stream);

/// Releases per-(device, stream) scratch buffers.
/// When `stream != nullptr`, synchronizes and frees only entries matching `stream`; when `stream == nullptr`,
/// synchronizes each device with allocations and frees all entries across all devices/streams.
void moe_nvfp4_sm120_release(void* stream = nullptr) noexcept;

/// Launches the sm_120a grouped MoE-NVFP4 operator on `stream`.
/// Returns false cleanly (without launching or allocating inside capture) if preconditions are not met.
bool moe_nvfp4_sm120_run(const MoeNvfp4Sm120Args& args, void* stream);

#endif

}  // namespace strata::poly
