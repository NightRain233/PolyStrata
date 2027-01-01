// metal/src/poly/gdn_a10_fused.hpp - Apple10 single-dispatch fused GDN Stage-1
// (conv1d + SiLU + L2 + alpha/beta gates) prologue + Stage-2 Adjoint Query Back-Propagation
// decode (zero cross-TG sync, +0 B extra VRAM, +0 new engine switches).
//
// Activated strictly on hardware-verified Apple10 Pro >= 64 GiB and Apple10 Ultra >= 96 GiB tiers
// via MetalTierDefaults::gdn_conv_adjoint_fused + gpu::metal::optimize() + metal_autotune_enabled()
// + !metal_force_m3_enabled() + existing tree_adjoint/seqs_adjoint gates (plus test-only runtime override).
#pragma once

#include <cstdint>
#include <string>

namespace strata::poly {

struct MetalStepTree16SegMeta;
struct PolyTreeSpec16;
struct Q4GdnRoSeqs;
namespace metal_detail { struct MetalHwTopo; }

/// True iff single-dispatch fused conv+adjoint GDN is active and its Metal pipelines compiled cleanly.
/// Compiles 0 pipelines and allocates 0 bytes when disabled or on non-whitelisted hardware.
bool metal_gdn_a10_fused_enabled(bool state_bf16 = false) noexcept;

/// Test-only runtime override for single-dispatch fused conv+adjoint GDN:
/// -1 = tier default, 0 = force OFF, 1 = force ON.
void metal_gdn_a10_fused_set_override(int v) noexcept;

/// Pre-compile only the requested fused conv+adjoint Metal library flavor (FP32 or BF16)
/// outside ICB capture when enabled. Zero-cost immediate return when disabled or non-whitelisted.
void warm_gdn_a10_fused_pipelines(bool state_bf16 = false);

/// Try single-dispatch fused solo conv+adjoint GDN (C=1, 1 <= rows <= 8, s_dim == 128).
/// Yields to FP32 NAX matmul2d (STRATA_METAL_GDN_A10_NAX_F32; default ON on Apple10 Pro 64G+ non-Muse,
/// opt-in elsewhere) for solo FP32 rows in [4, 8] when active.
/// Precondition: canonical pre-order DFS tree (d_tree == nullptr or parent[r] < r for r >= 1).
/// Returns false with 0 GPU dispatches if disabled, ineligible, or any alignment/shape guard fails.
bool gdn_a10_fused_solo_try(const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv,
                            float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                            const float* state, const float* o_norm, float* gated_io,
                            void* out_xh, uint32_t* head_done, const PolyTreeSpec16* d_tree,
                            int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                            uint32_t head_done_stride = 1u, bool state_bf16 = false);

/// Try single-dispatch fused multi-sequence conv+adjoint GDN (1 <= n_seqs <= 64, max_seq_rows <= 8,
/// s_dim == 128). Supports linear (d_trees == nullptr), PolyTreeSpec (tree_is_spec16 == false),
/// and PolyTreeSpec16 (tree_is_spec16 == true).
/// Precondition: canonical pre-order DFS trees (parent[r] < r for r >= 1).
/// Returns false with 0 GPU dispatches if disabled, ineligible, or any alignment/shape guard fails.
bool gdn_a10_fused_seqs_try(bool state_bf16,
                            const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                            float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                            const float* o_norm, float* gated_io,
                            void* out_xh, uint32_t* head_done, uint32_t head_done_stride,
                            const void* d_trees, bool tree_is_spec16, const int* tree_idx,
                            int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                            const MetalStepTree16SegMeta* d_segs = nullptr);

namespace metal_detail {

/// MSL source for dedicated lazy libraries "poly_gdn_a10_fused" and "poly_gdn_a10_fused_bf16".
const std::string& gdn_a10_fused_source();
const std::string& gdn_a10_fused_bf16_source();

/// Pure policy gate (checks override, optimize, autotune, !force_m3, and tier default without compiling PSOs).
bool gdn_a10_fused_policy_enabled() noexcept;

/// Measured optimal solo P tile count: Ultra >= 96 GiB -> 8, Pro >= 64 GiB (and default) -> 4.
int gdn_a10_fused_solo_select_p(const MetalHwTopo& topo) noexcept;

/// Measured optimal multi-seq P tile count:
/// - Ultra >= 96 GiB: P=4 for n_seqs <= 8, P=1 for n_seqs > 8.
/// - Pro >= 64 GiB (and default): P=1 for n_seqs >= 2 (P=4 if n_seqs == 1).
int gdn_a10_fused_seqs_select_p(int n_seqs, const MetalHwTopo& topo) noexcept;

/// True iff gdn_a10_fused_ready(state_bf16) has been probed/compiled in this process.
bool gdn_a10_fused_ready_probed_for_test(bool state_bf16 = false) noexcept;

/// Direct raw launcher for solo fused conv+adjoint kernel (p_tiles in {4, 8}, rows in 1..8).
/// Validates all shape, null, and 16B/8B alignment guards before dispatching.
bool gdn_a10_fused_solo_raw(int p_tiles,
                            const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const float* past, float* ro_raw_qkv, float* ro_qkv,
                            float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                            const float* state, const float* o_norm, float* gated_io,
                            void* out_xh, uint32_t* head_done, const PolyTreeSpec16* d_tree,
                            int s_dim, int v_heads, int k_heads, int rows, float eps, void* stream,
                            uint32_t head_done_stride = 1u, bool state_bf16 = false);

/// Direct raw launcher for multi-seq fused conv+adjoint kernel (p_tiles in {1, 4}, max_seq_rows <= 8).
/// When p_tiles == 1, gated_io and head_done are ignored (zero gated_io traffic, zero atomics).
bool gdn_a10_fused_seqs_raw(int p_tiles, bool state_bf16,
                            const float* qkv_gate, const float* beta_alpha, const float* conv_w,
                            const Q4GdnRoSeqs& segs, float* ro_raw_qkv, float* ro_qkv,
                            float* ro_alpha, float* ro_beta, const float* dt, const float* a_vec,
                            const float* o_norm, float* gated_io,
                            void* out_xh, uint32_t* head_done, uint32_t head_done_stride,
                            const void* d_trees, bool tree_is_spec16, const int* tree_idx,
                            int s_dim, int v_heads, int k_heads, int total_rows, float eps, void* stream,
                            const MetalStepTree16SegMeta* d_segs = nullptr);

/// Test-only counters incremented once per validated fused solo / seqs launch.
uint64_t gdn_a10_fused_solo_dispatch_count_for_test() noexcept;
uint64_t gdn_a10_fused_seqs_dispatch_count_for_test() noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
