// metal/src/poly/qsa_a10_dense_nvfp4.hpp - Apple10 Pro (>=64 GiB) & Ultra (>=96 GiB) high-occupancy
// 0-TGSM 0-barrier Split-K dense causal NVFP4-G16 attention fast path for q4_attend_nvfp4
// (rows <= 16, dim == 256, G <= 8; e.g. QSA dense regime ctx <= 2048).
// Gated behind existing metal_qsa_a10_fast_enabled() + metal_tier_defaults_now().qsa_a10_dense_nvfp4 + !metal_force_m3_enabled()
// (+0 new switches; allocates 0 GPU bytes and compiles 0 pipelines on all non-whitelisted tiers or when disabled).
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#if __has_include("qwen4_kernels.hpp")
#include "qwen4_kernels.hpp"
#else
#include "../../../src/poly/qwen4_kernels.hpp"
#endif

namespace strata::poly {

/// Runtime policy predicate: true iff verified Apple10 Pro (>=64 GiB) or Ultra (>=96 GiB) dense NVFP4 fast path is enabled and ready.
/// Respects STRATA_METAL_AUTOTUNE=0, STRATA_METAL_QSA_A10_FAST=0, STRATA_METAL_FORCE_M3=1, and hardware-tier whitelist.
bool metal_qsa_a10_dense_nvfp4_enabled() noexcept;

/// Test-only runtime override: -1 = follow policy (default), 0 = force OFF, 1 = force ON.
void metal_qsa_a10_dense_nvfp4_set_override(int v) noexcept;

/// Runtime policy predicate: true iff Apple10 Ultra (>=96 GiB) fused merge+sigmoid+f32->f16 tail is enabled and ready.
/// Strictly gated on is_apple10_ultra_96g_tier + autotune + !force_m3 + qsa_decode_v4 + dense_nvfp4 (+0 new switches).
bool metal_qsa_a10_dense_nvfp4_merge_gate_half_enabled() noexcept;

/// Test-only runtime override: -1 = follow policy (default), 0 = force OFF, 1 = force ON.
void metal_qsa_a10_dense_nvfp4_merge_gate_half_set_override(int v) noexcept;

/// Pre-compile enabled dense NVFP4 pipelines at startup (no-op / 0 pipelines when disabled or non-whitelisted tier).
void q4_qsa_a10_dense_nvfp4_warm_pipelines();

/// Gated Apple10 dense causal NVFP4-G16 attention launcher for q4_attend_nvfp4().
/// Reuses caller-provided part_buf (0 dynamic allocations, 100% Metal ICB Graph capture-safe).
/// When optional gate/out_xh/out_xh_ready are supplied and merge_gate_half is enabled and aligned,
/// fuses merge + sigmoid gate + f32->f16 directly into out_xh and sets *out_xh_ready = true.
/// Returns true iff launched; returns false cleanly so q4_attend_nvfp4() falls back to its existing baseline.
bool q4_qsa_a10_dense_nvfp4_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                                int dim, int n_head, int n_kv, float scale, void* stream,
                                bool whole, const long long* at, int room, int ring, float* ml_out,
                                const QsaKv2Seg* pfx,
                                const float* gate = nullptr, int64_t gate_col_off = 0,
                                int64_t gate_stride_elems = 0, void* out_xh = nullptr,
                                bool* out_xh_ready = nullptr);

/// Gated Apple10 dense Tree16 NVFP4-G16 attention launcher (rows in [1, 16], ring == 0, live device `tree_masks[16]`).
/// Reuses caller-provided part_buf (0 dynamic allocations, 100% Metal ICB Graph capture-safe with mutable `tree_masks`).
/// When optional gate/out_xh/out_xh_ready are supplied and merge_gate_half is enabled and aligned,
/// fuses merge + sigmoid gate + f32->f16 directly into out_xh and sets *out_xh_ready = true.
bool q4_qsa_a10_dense_nvfp4_tree16_try(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                       int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                                       int dim, int n_head, int n_kv, float scale, void* stream,
                                       const long long* at, int room, int ring,
                                       const QsaKv2Seg* pfx, const uint16_t* tree_masks,
                                       const float* gate = nullptr, int64_t gate_col_off = 0,
                                       int64_t gate_stride_elems = 0, void* out_xh = nullptr,
                                       bool* out_xh_ready = nullptr);

namespace metal_detail {

/// Embedded/read MSL source for qsa_a10_dense_nvfp4.metal (for compile-checks and parity tests).
const std::string& qsa_a10_dense_nvfp4_source();

/// Lazily compiles the 4 base (exact exp2) dense NVFP4 pipelines (0 B GPU alloc, fast_math=false).
bool qsa_a10_dense_nvfp4_ready() noexcept;

/// Lazily compiles the 3 fast-exp (metal::fast::exp2) dense NVFP4 split pipelines + merge (0 B GPU alloc).
bool qsa_a10_dense_nvfp4_fexp_ready() noexcept;

/// Lazily compiles the 2 Tree16 exact-exp2 dense NVFP4 split pipelines + merge (0 B GPU alloc).
bool qsa_a10_dense_nvfp4_tree16_ready() noexcept;

/// Lazily compiles the 2 Tree16 fast-exp dense NVFP4 split pipelines + merge (0 B GPU alloc).
bool qsa_a10_dense_nvfp4_tree16_fexp_ready() noexcept;

/// Lazily compiles the 2 Tree16 cooperative s_lut exact-exp2 dense NVFP4 split pipelines + merge (0 B GPU alloc).
bool qsa_a10_dense_nvfp4_tree16_slut_ready() noexcept;

/// Lazily compiles the 2 Tree16 cooperative s_lut fast-exp dense NVFP4 split pipelines + merge (0 B GPU alloc).
bool qsa_a10_dense_nvfp4_tree16_slut_fexp_ready() noexcept;

/// Lazily compiles the fused merge+sigmoid+f32->f16 tail pipeline (0 B GPU alloc, fast_math=false).
bool qsa_a10_dense_nvfp4_merge_gate_half_ready() noexcept;

/// Closed-form adaptive split count for dense NVFP4 attention (ICB-static, 0 extra VRAM).
/// Returns 0 if geometry or part_floats is ineligible; otherwise clamped to [1, 32].
int qsa_a10_dense_nvfp4_pick_splits(int rows, int n_head, int n_kv, int dim,
                                    int64_t max_keys, size_t part_floats, int gpu_cores) noexcept;

/// Direct raw launcher for unit parity on BOTH non-Apple10 and Apple10, bypassing policy/topology gates
/// while enforcing all shape, alignment, CoW, tree_masks, and part_buf bounds guards.
bool qsa_a10_dense_nvfp4_raw(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                             int64_t pos, int rows, float* out, float* part_buf, size_t part_floats,
                             int dim, int n_head, int n_kv, float scale, void* stream,
                             bool whole, const long long* at, int room, int ring, float* ml_out,
                             const QsaKv2Seg* pfx, bool fexp = false, int force_splits = 0,
                             const uint16_t* tree_masks = nullptr, bool use_slut = false,
                             const float* gate = nullptr, int64_t gate_col_off = 0,
                             int64_t gate_stride_elems = 0, void* out_xh = nullptr,
                             bool* out_xh_ready = nullptr);

}  // namespace metal_detail
}  // namespace strata::poly
