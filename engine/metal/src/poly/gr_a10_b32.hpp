// metal/src/poly/gr_a10_b32.hpp - Opt-in Apple10 Metal 4 atomic-free Split-K=8 TM=32 Gated Residual
// (TileQ8_0_K8, rows in [17, 64]). Default OFF; allocates 0 bytes and compiles 0 pipelines when disabled
// or on non-Apple10 GPUs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in gate (default OFF: requires STRATA_METAL_GR_A10_B32=1, gpu::metal::optimize(),
/// Apple10 Metal 4 MPP backend, and ready TM=32 pipelines).
/// When disabled or on non-Apple10 GPUs: allocates 0 bytes and compiles 0 pipelines.
bool metal_gr_a10_b32_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_B32 (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_b32_set_override(int v) noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_B32_DEVLO (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_b32_devlo_set_override(int v) noexcept;

/// Bytes currently allocated in GrB32DevloScratch (guaranteed 0 when disabled or on non-Apple10).
size_t metal_gr_a10_b32_devlo_scratch_allocated_bytes() noexcept;

/// Compile all 4 gr_a10_b32 Metal 4 pipelines and pre-allocate fixed scratch (~1.76 MiB) once on Apple10
/// when enabled. When STRATA_METAL_GR_A10_B32_DEVLO is also enabled, compiles the 2 devlo pipelines and
/// pre-allocates its separate scratch (~36.25 KiB: 32 KiB lo_h + 4,352 B padded tile_done). Safe to
/// call before Metal ICB graph capture.
void warm_gr_a10_b32_pipelines();

/// Execute Apple10 atomic-free Split-K=8 TM=32 TileQ8_0_K8 Gated Residual read for rows in [17, 64].
/// Always initializes *out_xh = nullptr first when out_xh != nullptr.
/// Returns false cleanly (with no GPU dispatch) when disabled, ineligible, or un-warmed inside capture.
/// Contract: GrB32Scratch and GrB32DevloScratch are process-lifetime singletons; callers must serialize
/// concurrent/cross-stream calls via event/stream synchronization (otherwise scratch/tile_done interleave).
bool metal_gr_a10_b32_read(int w_down_type, const void* w_down,
                           int w_inj_type, const void* w_inj,
                           bool has_inj,
                           int w_up_type, const void* w_up,
                           float* r_io,
                           const float* block_out,
                           const float* prev_inj,
                           const float* w_norm,
                           float* out_mixed,
                           float* out_inj,
                           void** out_xh,
                           int n_embd, int hc, int hc_lr, int rows, float eps,
                           void* stream);

namespace metal_detail {

/// MSL source for gr_a10_b32.metal (for compile-check unit tests).
const std::string& gr_a10_b32_source();

/// Bytes currently allocated in GrB32Scratch (guaranteed 0 when disabled or on non-Apple10).
size_t gr_a10_b32_scratch_allocated_bytes() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_B32 (for policy unit tests on all Macs).
bool gr_a10_b32_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_B32_DEVLO (default false; for policy unit tests).
bool gr_a10_b32_devlo_flag_on() noexcept;

/// Relaxed count of encoded poly_a10_gr_b32_down_sk8_devlo_k8 dispatches (for parity verification).
uint64_t gr_a10_b32_devlo_dispatch_count() noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
