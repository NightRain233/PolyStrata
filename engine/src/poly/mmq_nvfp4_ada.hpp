// src/poly/mmq_nvfp4_ada.hpp - Native Ada Lovelace (sm_89) open-source block_nvfp4 (type 40)
// W4A16 Tensor Core GEMM & GPU-grouped MoE prefill operators.
//
// Uses exact UE4M3 * E2M1 -> FP16 weight fusion (2^-4 power-of-2 prescale) with per-row power-of-2
// normalized FP16 activations (|xq| < 1.0, float back[r] = 2^e) and K=128 FP16 -> FP32 accumulator
// flushing on mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16:
//   - Worst-case 128-step partial sum <= 128 * (448 * 6 / 16) * 1.0 = 21,504 << 65,504 (FP16 max),
//     guaranteeing zero FP16 overflow for any finite weight/activation input.
//   - Zero activation quantization error beyond FP16 (11-bit significand) and zero extra scratch
//     beyond Mmq::q8_bytes(rows, cols).
//   - Dense primitives in strata::poly::nvfp4_ada have zero Engine/Qwen4/Mmq coupling.
//   - Strictly activates on compute capability 8.9 (Ada) only; compiles to zero-overhead inline
//     stubs on Metal, HIP, SYCL, and non-CUDA builds.
#pragma once

#include "cuda_tier_query.hpp"

#include <climits>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly::nvfp4_ada {

inline constexpr int kBlock = 64;
inline constexpr int kBlockBytes = 36;
inline constexpr int kTileM = 64;

/// Byte size of `rows` FP16 activation rows of `cols` values (rounded up to 4 bytes so `back[]` is 4-byte aligned).
inline constexpr size_t halves_bytes(int64_t rows, int64_t cols) noexcept {
    return (rows > 0 && cols > 0)
               ? (((static_cast<size_t>(rows) * static_cast<size_t>(cols) * 2u + 3u) / 4u) * 4u)
               : 0u;
}

/// Packed activation buffer size matching Mmq::q8_bytes(M, K): FP16 [M, K] followed by float back[M] (256B aligned).
inline constexpr size_t dense_xq_bytes(int M, int K) noexcept {
    return (M > 0 && K > 0)
               ? (((halves_bytes(M, K) + static_cast<size_t>(M) * sizeof(float) + 255u) / 256u) * 256u)
               : 0u;
}

/// Packed per-64 activation buffer size: FP16 [rows, cols] followed by row-major float back_64[rows, cols / 64]
/// (256B aligned). Returns 0 when rows <= 0, cols <= 0, or (cols % 64) != 0.
inline constexpr size_t q64_xq_bytes(int64_t rows, int64_t cols) noexcept {
    return (rows > 0 && cols > 0 && (cols % 64) == 0)
               ? (((halves_bytes(rows, cols) +
                    static_cast<size_t>(rows) * static_cast<size_t>(cols / 64) * sizeof(float) + 255u) /
                   256u) *
                  256u)
               : 0u;
}

/// Pure policy resolver for Ada sm_89 native NVFP4 activation (zero env/CUDA side effects; unit-testable).
/// Precedence:
///   1. `override_mode >= 0` -> `(override_mode != 0) && device_ok && !x2_built`
///   2. Explicit `STRATA_POLY_NVFP4_FAST=0` rollback -> `false`
///   3. Explicit `STRATA_PREFILL_NVFP4`: `"w4a16"` -> `device_ok && !x2_built`; any other non-empty -> `false`
///   4. Auto default -> `device_ok && !x2_built && autotune_on && d.nvfp4_gpu_group && d.nvfp4_fast`
template <typename TierDefaults>
inline bool resolve_active(int override_mode, const char* prefill_env, const char* fast_env, bool autotune_on,
                           bool device_ok, bool x2_built, const TierDefaults& d) noexcept {
    if (!device_ok || x2_built) return false;
    if (override_mode >= 0) return override_mode != 0;
    if (fast_env && *fast_env && cuda_detail::parse_optional_bool_str(fast_env) == 0) return false;
    if (prefill_env && *prefill_env) {
        return std::strcmp(prefill_env, "w4a16") == 0;
    }
    return autotune_on && d.nvfp4_gpu_group && d.nvfp4_fast;
}

/// Pure eligibility check for Ada sm_89 V4_128x64_16B_W1 (2-CTA/SM, 16B cp.async.cg, K_flush=256) kernels.
/// Requires K >= 256 (multiple of 256 so each 4-block row is 144 B = 9 * 16 B) and 16-byte aligned w, xq, and at[].
inline constexpr bool nvfp4_ada_v2_eligible(int64_t k_cols, uintptr_t w_addr, uintptr_t xq_addr,
                                            bool at_aligned16) noexcept {
    return k_cols >= 256 && (k_cols % 256) == 0 && (w_addr & 15u) == 0u && (xq_addr & 15u) == 0u && at_aligned16;
}

/// Pure eligibility check for Ada sm_89 warp-fused SwiGLU -> per-64 FP16 (Q64) + Down scatter pair.
/// Requires n_ff >= 256 (% 256 == 0), n_embd >= 256 (% 256 == 0), and 16-byte aligned w, xq, hq, and at[].
inline constexpr bool nvfp4_ada_q64_eligible(int64_t n_ff, int64_t n_embd, uintptr_t w_addr, uintptr_t xq_addr,
                                             uintptr_t hq_addr, bool at_aligned16) noexcept {
    return n_ff >= 256 && (n_ff % 256) == 0 && n_embd >= 256 && (n_embd % 256) == 0 && (w_addr & 15u) == 0u &&
           (xq_addr & 15u) == 0u && (hq_addr & 15u) == 0u && at_aligned16;
}

/// Pure host precondition check for Ada sm_89 V4_128x64_16B_W1 grouped kernels (`mul_v2`, `mul_at_v2`,
/// `mul_scatter_v2`, `mul_at_scatter_v2`). Shared 1-to-1 by `nvfp4_ada::mul*` dispatchers and
/// `nvfp4_ada_v2::launch_v2_moe_grouped()` so a dispatched v2 call never falls through to v1 after launch.
inline bool nvfp4_ada_v2_grouped_eligible(const void* w, const int64_t* at, size_t stride, int64_t w_rows,
                                          int64_t w_cols, int n, const void* xq, const int32_t* bounds,
                                          const int32_t* ids, const float* row_w, int64_t max_rows, const float* dst,
                                          int64_t ld_dst, bool at_aligned16, bool scatter) noexcept {
    if (!w || !xq || !bounds || !dst || n < 0 || n > 65535 || max_rows < 0 || w_rows < 0 || w_rows > INT_MAX ||
        w_cols > INT_MAX || (w_rows > 0 && ld_dst < w_rows)) {
        return false;
    }
    if (scatter && (!ids || !row_w)) return false;
    if (max_rows > static_cast<int64_t>(65535) * 64 || w_rows > static_cast<int64_t>(65535) * 128) return false;
    const bool ptr_aligned16 = (at != nullptr) ? at_aligned16 : ((n <= 1) || ((stride & 15u) == 0u));
    return nvfp4_ada_v2_eligible(w_cols, reinterpret_cast<uintptr_t>(w), reinterpret_cast<uintptr_t>(xq),
                                 ptr_aligned16);
}

/// Pure prefill-only layer descriptor & eligibility check for Ada NVFP4 prompt trimming.
/// Checks MoE layers in `[lo, hi)` only, tolerating a non-NVFP4 MTP draft layer (e.g. Qwen4 blk.40 Q5_K).
struct Nvfp4AdaMoeLayerDesc {
    bool moe = false;
    uint32_t gu_type = 0;
    uint32_t u_type = 0;
    uint32_t d_type = 0;
    bool mixed = false;
    bool ungated = false;
    bool sqrelu = false;
    bool mxfp8_slots = false;
};

inline constexpr bool nvfp4_ada_prefill_moe_layers_ok(const Nvfp4AdaMoeLayerDesc* layers, int n_layers,
                                                      int lo, int hi) noexcept {
    if (!layers || n_layers <= 0) return false;
    const int begin = lo > 0 ? lo : 0;
    const int end = hi < n_layers ? hi : n_layers;
    bool any_moe = false;
    for (int il = begin; il < end; ++il) {
        const Nvfp4AdaMoeLayerDesc& L = layers[il];
        if (!L.moe) continue;
        any_moe = true;
        if (L.gu_type != 40u || L.u_type != 40u || L.d_type != 40u || L.mixed || L.ungated || L.sqrelu ||
            L.mxfp8_slots) {
            return false;
        }
    }
    return any_moe;
}

/// Pure policy inputs for dead prompt-buffer VRAM trimming (`gu_`, `mq_`, `dx_`) when Ada sm_89 NVFP4 flat path owns
/// all resident prefill MoE layers (mirrors `nvfp4_gpu_group_eligible()`; saves 447 MiB @ pb=4096).
struct Nvfp4AdaPromptTrimInputs {
    bool custom_moe = false;
    bool all_cached = false;
    bool dump = false;
    bool ada_active = false;
    bool gpu_group_enabled = false;
    bool down_scatter_enabled = false;
    bool swiglu_fuse_enabled = false;
    bool card_route_ok = true;
    bool has_pool = false;
    bool gpu_pruned = false;
    bool trim_disabled = false;
    int n_ff_exp = 0;
    int n_embd = 0;
    int n_expert = 0;
    bool gelu = false;
    float situ_beta = 0.0f;
    bool all_moe_layers_nvfp4_ok = false;
};

inline constexpr bool nvfp4_ada_prompt_trim_eligible(const Nvfp4AdaPromptTrimInputs& in) noexcept {
    return !in.custom_moe && in.all_cached && !in.dump && in.ada_active && in.gpu_group_enabled &&
           in.down_scatter_enabled && in.swiglu_fuse_enabled && in.card_route_ok && !in.has_pool &&
           !in.gpu_pruned && !in.trim_disabled && in.n_ff_exp > 0 && (in.n_ff_exp % 64) == 0 && in.n_embd > 0 &&
           (in.n_embd % 64) == 0 && in.n_expert > 0 && in.n_expert <= 512 && !in.gelu && in.situ_beta <= 0.0f &&
           in.all_moe_layers_nvfp4_ok;
}

/// Pure fixed-head / expandable-tail layout for `Engine::prompt_map_`.
/// Fixed-offset always-live buffers `[0..6]` (`scratch_batch`, `extra`, `hx`, `hf`, `mq2`, `mqu`, `mqx`) come first
/// (`scratch_batch` at offset 0), so expanding trimmed -> untrimmed mid-layer inside `moe_rows()` only maps physical
/// tail pages `[trimmed, full)` without shifting `scratch_batch_` (where `r_`/`cur_`/`xn_`/`ao_`/`fo_` live) or
/// invalidating any fixed buffer offset.
struct PromptBufferLayoutSpec {
    size_t scratch_batch_bytes = 0;  // [0] fixed (offset 0)
    size_t extra_bytes = 0;          // [1] fixed
    size_t hx_bytes = 0;             // [2] fixed
    size_t hf_bytes = 0;             // [3] fixed
    size_t mq2_bytes = 0;            // [4] fixed
    size_t mqu_bytes = 0;            // [5] fixed
    size_t mqx_bytes = 0;            // [6] fixed
    size_t mq_full_bytes = 0;        // [7] tail (untrimmed: rr rows)
    size_t mq_trim_bytes = 0;        // [7] tail (trimmed: cap_rows rows)
    size_t gu_bytes = 0;             // [8] tail (0 when trimmed)
    size_t dx_bytes = 0;             // [9] tail (0 when trimmed && scatter_on)
};

struct PromptBufferLayout {
    size_t sizes[10] = {};
    size_t at[10] = {};
    size_t total = 0;
};

inline constexpr PromptBufferLayout compute_prompt_buffer_layout(const PromptBufferLayoutSpec& s, bool trim_ada,
                                                                 bool scatter_on) noexcept {
    PromptBufferLayout out{};
    out.sizes[0] = s.scratch_batch_bytes;
    out.sizes[1] = s.extra_bytes;
    out.sizes[2] = s.hx_bytes;
    out.sizes[3] = s.hf_bytes;
    out.sizes[4] = s.mq2_bytes;
    out.sizes[5] = s.mqu_bytes;
    out.sizes[6] = s.mqx_bytes;
    out.sizes[7] = trim_ada ? s.mq_trim_bytes : s.mq_full_bytes;
    out.sizes[8] = trim_ada ? 0u : s.gu_bytes;
    out.sizes[9] = (trim_ada && scatter_on) ? 0u : s.dx_bytes;
    size_t off = 0;
    for (int i = 0; i < 10; ++i) {
        out.at[i] = off;
        off += ((out.sizes[i] + 255u) / 256u) * 256u;
    }
    out.total = off;
    return out;
}

/// Pure KV-aware solo prompt-batch promotion policy (3-tier 4096 -> 3072 -> 2048 -> current ladder) for
/// `sm89-24g-linux-resident` native NVFP4. Promotes strictly when solo, unexplicit, non-Muse, no external drafter,
/// NVFP4-trim-eligible, and post-expert/post-KV/post-pb headroom >= `min_headroom_bytes` (default 384 MiB on top of
/// `eff_reserve` + post-cache LM-head allowance).
struct Nvfp4AdaSoloPbInputs {
    bool is_sm89_24g_linux_resident_tier = false;
    bool autotune_on = false;
    bool prompt_batch_explicit = false;
    int current_prompt_batch = 0;
    int max_context = 0;
    int batch = 0;
    bool dump = false;
    bool split = false;
    bool is_muse_glimmer = false;
    bool has_external_drafter = false;
    bool ada_nvfp4_will_be_active = false;
    bool all_moe_layers_trim_eligible = false;
    uint64_t free_vram_bytes = 0;
    uint64_t reserve_bytes = 0;
    uint64_t expert_vram_bytes = 0;
    uint64_t draft_elastic_credit_bytes = 0;
    uint64_t est_kv_total_bytes = 0;
    uint64_t est_pb4096_overhead_bytes = 0;
    uint64_t est_pb3072_overhead_bytes = 0;
    uint64_t est_pb2048_overhead_bytes = 0;
    uint64_t min_headroom_bytes = uint64_t(384) << 20;
};

inline constexpr int resolve_nvfp4_ada_solo_prompt_batch(const Nvfp4AdaSoloPbInputs& in) noexcept {
    if (!in.is_sm89_24g_linux_resident_tier || !in.autotune_on || in.prompt_batch_explicit ||
        in.current_prompt_batch >= 4096 || in.max_context < 2048 || in.batch != 0 || in.dump || in.split ||
        in.is_muse_glimmer || in.has_external_drafter || !in.ada_nvfp4_will_be_active ||
        !in.all_moe_layers_trim_eligible || in.est_kv_total_bytes == 0u) {
        return in.current_prompt_batch;
    }
    const uint64_t floor_reserve = uint64_t(256) << 20;
    const uint64_t eff_reserve = in.reserve_bytes > floor_reserve ? in.reserve_bytes : floor_reserve;
    const uint64_t eff_expert =
        in.expert_vram_bytes > in.draft_elastic_credit_bytes ? (in.expert_vram_bytes - in.draft_elastic_credit_bytes) : 0u;
    const auto fits = [&](uint64_t pb_overhead) noexcept -> bool {
        const uint64_t sum0 = eff_reserve + eff_expert;
        if (sum0 < eff_reserve) return false;
        const uint64_t sum1 = sum0 + in.est_kv_total_bytes;
        if (sum1 < sum0) return false;
        const uint64_t sum2 = sum1 + pb_overhead;
        if (sum2 < sum1) return false;
        const uint64_t need = sum2 + in.min_headroom_bytes;
        if (need < sum2) return false;
        return in.free_vram_bytes >= need;
    };
    if (in.max_context >= 4096 && in.est_pb4096_overhead_bytes > 0 && fits(in.est_pb4096_overhead_bytes)) {
        return 4096;
    }
    if (in.current_prompt_batch < 3072 && in.max_context >= 3072 && in.est_pb3072_overhead_bytes > 0 &&
        fits(in.est_pb3072_overhead_bytes)) {
        return 3072;
    }
    if (in.current_prompt_batch < 2048 && in.max_context >= 2048 && in.est_pb2048_overhead_bytes > 0 &&
        fits(in.est_pb2048_overhead_bytes)) {
        return 2048;
    }
    return in.current_prompt_batch;
}

#if !defined(STRATA_POLY_NVFP4_ADA) || defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || \
    defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool device_supported(int = -1) noexcept { return false; }
inline bool active() noexcept { return false; }
inline bool active_for_flags(bool, bool) noexcept { return false; }
template <typename TierDefaults>
inline bool active_for_defaults(const TierDefaults&) noexcept { return false; }
inline void set_override(int) noexcept {}
inline void release_scratch(void* = nullptr) noexcept {}

inline bool quantize_f32(const float*, const int32_t*, void*, int64_t, int64_t, int64_t, void*) { return false; }
inline bool quantize_f32_slice(const float*, const int32_t*, void*, int64_t, int64_t, int64_t, int64_t, int64_t,
                               void*) {
    return false;
}
inline bool quantize_bf16(const uint16_t*, const int32_t*, void*, int64_t, int64_t, int64_t, void*) { return false; }
inline bool quantize_bf16_slice(const uint16_t*, const int32_t*, void*, int64_t, int64_t, int64_t, int64_t, int64_t,
                                void*) {
    return false;
}
inline bool swiglu_quantize(const float*, void*, int, int64_t, float, float, float, const int32_t*, const float*,
                            const float*, void*) {
    return false;
}

inline bool dense_gemm_f32(const void*, float, const float*, float*, int, int, int, void*, void* = nullptr,
                           size_t = 0) {
    return false;
}
inline bool dense_gemm_f16(const void*, float, const void*, float*, int, int, int, void*) { return false; }

inline bool group_route(const int32_t*, const float*, const float*, int, int, int, int32_t*, int32_t*, int32_t*,
                        float*, int32_t*, uint32_t*, int32_t*, int, void*) {
    return false;
}
inline bool mul(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*, int64_t,
                int64_t, float*, int64_t, void*, const int32_t* = nullptr) {
    return false;
}
inline bool mul_at(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*,
                   int64_t, int64_t, float*, int64_t, void*, const int32_t* = nullptr, bool = false) {
    return false;
}
inline bool mul_scatter(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*,
                        const float*, int64_t, int64_t, float*, int64_t, void*, const int32_t* = nullptr) {
    return false;
}
inline bool mul_at_scatter(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*,
                           const int32_t*, const float*, int64_t, int64_t, float*, int64_t, void*,
                           const int32_t* = nullptr, bool = false) {
    return false;
}
inline bool mul_at_flat(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*, const uint32_t*,
                        const int32_t*, int, const int32_t*, int64_t, float*, int64_t, void*,
                        const int32_t* = nullptr, bool = false) {
    return false;
}
inline bool mul_at_flat_swiglu(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                               const uint32_t*, const int32_t*, int, int64_t, float*, int64_t, float, float, float,
                               const float*, const float*, void*, const int32_t* = nullptr, bool = false) {
    return false;
}
inline bool mul_at_scatter_flat(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                                const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t, float*,
                                int64_t, void*, const int32_t* = nullptr, bool = false) {
    return false;
}
inline bool mul_at_flat_swiglu_q64(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                                   const uint32_t*, const int32_t*, int, int64_t, int64_t, void*, float, float, float,
                                   const float*, const float*, void*, const int32_t* = nullptr, bool = false) {
    return false;
}
inline bool mul_at_scatter_flat_q64(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                                    const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t, float*,
                                    int64_t, void*, const int32_t* = nullptr, bool = false) {
    return false;
}

#else

/// True iff `device` (or the current CUDA device when `device < 0`) is Ada Lovelace (cc == 8.9) and the binary
/// contains valid kernel images for it. Capture-safe (never allocates or launches kernels).
bool device_supported(int device = -1) noexcept;

/// True iff the Ada sm_89 native NVFP4 path is currently active (see resolve_active()).
bool active() noexcept;

/// True iff the Ada sm_89 native NVFP4 path would be active under the given tier flags
/// (non-template core exported by mmq_nvfp4_ada.cu so .cu units do not depend on CudaTierDefaults).
bool active_for_flags(bool tier_gpu_group, bool tier_nvfp4_fast) noexcept;

/// True iff the Ada sm_89 native NVFP4 path would be active under the given tier defaults `d`
/// (used pre-alloc when active_cuda_tier_defaults() still holds early pre-cache defaults).
template <typename TierDefaults>
inline bool active_for_defaults(const TierDefaults& d) noexcept {
    return active_for_flags(d.nvfp4_gpu_group, d.nvfp4_fast);
}

/// Test override: -1 = follow env / CudaTierDefaults, 0 = force off, 1 = force on (still gated on device_supported()).
void set_override(int mode) noexcept;

/// Releases any cached per-(device, stream) scratch allocated by dense_gemm_f32() when caller passed nullptr.
void release_scratch(void* stream = nullptr) noexcept;

/// Quantizes `rows` FP32 rows (`ids[r]` or `r`) of length `cols` (multiple of 64) into packed FP16 (|xq| < 1.0)
/// followed by `float back[rows]`.
bool quantize_f32(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t rows, void* stream);

/// Quantizes `pack_rows` FP32 rows into `[row_offset, row_offset + pack_rows)` of a `total_rows` packed xq buffer.
bool quantize_f32_slice(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t pack_rows,
                        int64_t row_offset, int64_t total_rows, void* stream);

/// Quantizes `rows` BF16 rows (`uint16_t` bit representation, 16-byte aligned, `ld % 8 == 0`) directly into packed
/// FP16 (|xq| < 1.0) + `float back[rows]`.
bool quantize_bf16(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t rows,
                   void* stream);

/// Quantizes `pack_rows` BF16 rows (`uint16_t` bit representation) into `[row_offset, row_offset + pack_rows)` of a
/// `total_rows` packed FP16 + `float back[total_rows]` buffer.
bool quantize_bf16_slice(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t pack_rows,
                         int64_t row_offset, int64_t total_rows, void* stream);

/// Fused SwiGLU + clamp on interleaved [rows, 2 * n_ff] gate|up FP32 rows -> packed FP16 (|xq| < 1.0) + `back[rows]`.
bool swiglu_quantize(const float* gu, void* xq, int n_ff, int64_t rows, float limit, float g_scale, float u_scale,
                     const int32_t* ex_ids, const float* g_scales, const float* u_scales, void* stream);

/// Dense NVFP4 GEMM: `Y[M, N] = X[M, K] @ W[N, K]^T * w_scale` (`K >= 64, K % 64 == 0, M >= 1, N >= 1`).
/// When `xq_scratch` is non-null and `xq_scratch_bytes >= dense_xq_bytes(M, K)`, uses caller scratch (zero alloc,
/// CUDA Graph capture safe).
bool dense_gemm_f32(const void* w_nvfp4, float w_scale, const float* x_f32, float* y_f32, int M, int N, int K,
                    void* stream, void* xq_scratch = nullptr, size_t xq_scratch_bytes = 0);

/// Dense NVFP4 GEMM on pre-packed FP16 + `back[M]` activations written by quantize_f32()/quantize_bf16().
bool dense_gemm_f16(const void* w_nvfp4, float w_scale, const void* x_xq_packed, float* y_f32, int M, int N, int K,
                    void* stream);

/// GPU MoE routing histogram + exclusive prefix sum + flattened 64-row tile plan `(e << 16) | ty` (`n_expert <= 512`).
bool group_route(const int32_t* d_ids, const float* d_wts, const float* d_s_down, int n_expert, int n_used, int n_tok,
                 int32_t* d_bounds, int32_t* d_offsets, int32_t* d_tok, float* d_row_w, int32_t* d_ex,
                 uint32_t* d_tiles, int32_t* d_num_tiles, int max_tiles, void* stream);

/// Grouped strided NVFP4 GEMM matching Mmq::mul().
bool mul(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq, const int32_t* bounds,
         const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream,
         const int32_t* from = nullptr);

/// Grouped offset-table NVFP4 GEMM matching Mmq::mul_at().
/// Set `at_aligned16 = true` ONLY when every `at[e]` offset is verified 16-byte aligned.
bool mul_at(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
            const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
            int64_t ld_dst, void* stream, const int32_t* from = nullptr, bool at_aligned16 = false);

/// Grouped strided NVFP4 GEMM + weighted atomic scatter-add matching Mmq::mul_scatter().
bool mul_scatter(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                 const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                 int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from = nullptr);

/// Grouped offset-table NVFP4 GEMM + weighted atomic scatter-add matching Mmq::mul_at_scatter().
/// Set `at_aligned16 = true` ONLY when every `at[e]` offset is verified 16-byte aligned.
bool mul_at_scatter(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                    const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                    int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from = nullptr,
                    bool at_aligned16 = false);

/// Single-launch flattened-tile NVFP4 GEMM at 64-bit byte offsets `at[e]` matching Mmq::mul_at_flat().
bool mul_at_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                 const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                 const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                 const int32_t* from = nullptr, bool at_aligned16 = false);

/// Single-launch flattened-tile paired Gate+Up NVFP4 GEMM with fused FP32 SwiGLU + clamp epilogue (`n_ff % 64 == 0`).
bool mul_at_flat_swiglu(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                        const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                        int64_t total_rows, float* dst, int64_t ld_dst, float limit, float g_scale, float u_scale,
                        const float* g_scales, const float* u_scales, void* stream, const int32_t* from = nullptr,
                        bool at_aligned16 = false);

/// Single-launch flattened-tile NVFP4 GEMM + fused weighted atomic scatter-add into `dst[row_tok[r], :]`.
bool mul_at_scatter_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                         const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                         const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                         void* stream, const int32_t* from = nullptr, bool at_aligned16 = false);

/// Single-launch flattened-tile paired Gate+Up NVFP4 GEMM with warp-fused SwiGLU -> per-64 FP16 (`hq_q64`).
/// Output `hq_q64` holds FP16 `[out_rows, n_ff]` followed by row-major `float back_64[out_rows, n_ff / 64]`.
bool mul_at_flat_swiglu_q64(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                            const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                            int64_t total_rows, int64_t out_rows, void* hq_q64, float limit, float g_scale,
                            float u_scale, const float* g_scales, const float* u_scales, void* stream,
                            const int32_t* from = nullptr, bool at_aligned16 = false);

/// Single-launch flattened-tile NVFP4 Down GEMM consuming per-64 `hq_q64` + weighted atomic scatter-add.
bool mul_at_scatter_flat_q64(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* hq_q64,
                             const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                             const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                             void* stream, const int32_t* from = nullptr, bool at_aligned16 = false);

#endif

}  // namespace strata::poly::nvfp4_ada
