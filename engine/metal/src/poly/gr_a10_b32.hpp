// metal/src/poly/gr_a10_b32.hpp - Opt-in Apple10 Metal 4 atomic-free Split-K=8 TM=32 Gated Residual
// (TileQ8_0_K8, rows in [17, 64] by default, [17, 127] when STRATA_METAL_GR_A10_B32_R127=1,
// or [17, 256] when STRATA_METAL_GR_A10_B32_R256=1).
// Default OFF; allocates 0 bytes and compiles 0 pipelines when disabled or on non-Apple10 GPUs.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

struct Q4GrMoeCombine;

/// Tier-aware Apple10 Metal 4 pure-serial critical-path fusions (STRATA_METAL_A10_SERIAL_FUSE;
/// default qsa,gdn (mask=3) for R >= 64 on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE=1, OFF = 0
/// on all other tiers and under STRATA_METAL_AUTOTUNE=0).
/// Bitmask: bit 0 (1) = QSA merge-gate-half direct FP16 B.wo, bit 1 (2) = GDN RO-seqs out-sigmoid direct
/// FP16 B.wo, bit 2 (4) = MoE-combine/GR-write fused into gr_a10_b32 norm (never auto-enabled).
/// Explicit env values apply to all rows >= 1: 0/off/false/no -> 0, 1/on/true/yes/all -> 7,
/// qsa -> 1, gdn -> 2, gr -> 4 (comma/+ combinable).
/// Returns 0 unless gpu::metal::optimize() && hw_topo().is_apple10 && !metal_force_m3_enabled() &&
/// mm_backend() == MmBackend::Metal4Mpp. Allocates 0 bytes and compiles 0 pipelines when 0 or non-Apple10.
int metal_a10_serial_fuse_mask() noexcept;
int metal_a10_serial_fuse_min_rows() noexcept;
bool metal_a10_serial_fuse_enabled() noexcept;
bool metal_a10_serial_fuse_qsa_enabled() noexcept;
bool metal_a10_serial_fuse_gdn_enabled() noexcept;
bool metal_a10_serial_fuse_gr_enabled() noexcept;
bool metal_a10_serial_fuse_qsa_for_rows(int rows) noexcept;
bool metal_a10_serial_fuse_gdn_for_rows(int rows) noexcept;

/// Test-only runtime override for STRATA_METAL_A10_SERIAL_FUSE (-1 = env default, 0..7 = explicit bitmask).
void metal_a10_serial_fuse_set_override(int mask) noexcept;

/// Opt-in gate (default OFF: requires STRATA_METAL_GR_A10_B32=1, gpu::metal::optimize(),
/// Apple10 Metal 4 MPP backend, and ready TM=32 pipelines).
/// When disabled or on non-Apple10 GPUs: allocates 0 bytes and compiles 0 pipelines.
bool metal_gr_a10_b32_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_B32 (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_b32_set_override(int v) noexcept;

/// Tier-aware row-ceiling unlock (STRATA_METAL_GR_A10_B32_R127; default ON on apple10-ultra-96g+
/// under STRATA_METAL_AUTOTUNE=1, OFF on all other tiers; requires metal_gr_a10_b32_enabled()).
/// Raises the gr_a10_b32 row ceiling from 64 to 127 using a separate lazy process-lifetime scratch
/// (~3.52 MiB main + ~72.5 KiB devlo; strictly 0 bytes when disabled or on non-Apple10).
bool metal_gr_a10_b32_r127_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_B32_R127 (-1 = env/tier default, 0 = off, 1 = on).
void metal_gr_a10_b32_r127_set_override(int v) noexcept;

/// Opt-in row-ceiling unlock (STRATA_METAL_GR_A10_B32_R256=1, default OFF; requires
/// metal_gr_a10_b32_enabled()). Raises the gr_a10_b32 row ceiling from 64 to 256 using a separate
/// lazy process-lifetime scratch (~7.03 MiB main + ~145 KiB devlo; strictly 0 bytes when disabled).
bool metal_gr_a10_b32_r256_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_B32_R256 (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_b32_r256_set_override(int v) noexcept;

/// Maximum rows accepted by metal_gr_a10_b32_read (256 when metal_gr_a10_b32_r256_enabled(),
/// else 127 when metal_gr_a10_b32_r127_enabled(), else 64).
int metal_gr_a10_b32_max_rows() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_B32_DEVLO (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_b32_devlo_set_override(int v) noexcept;

/// Bytes currently allocated in legacy 64-row GrB32DevloScratch (guaranteed 0 when disabled or on non-Apple10).
size_t metal_gr_a10_b32_devlo_scratch_allocated_bytes() noexcept;

/// Compile all 4 gr_a10_b32 Metal 4 pipelines and pre-allocate fixed scratch (~1.76 MiB for 64-row,
/// ~3.52 MiB when STRATA_METAL_GR_A10_B32_R127=1, or ~7.03 MiB when STRATA_METAL_GR_A10_B32_R256=1)
/// once on Apple10 when enabled. When STRATA_METAL_GR_A10_B32_DEVLO is also enabled, compiles the
/// 2 devlo pipelines and pre-allocates the matching devlo scratch (~36.25 KiB for 64-row,
/// ~72.5 KiB for R127, or ~145 KiB for R256). Safe to call before Metal ICB graph capture.
void warm_gr_a10_b32_pipelines();

/// Execute Apple10 atomic-free Split-K=8 TM=32 TileQ8_0_K8 Gated Residual read for rows in
/// [17, metal_gr_a10_b32_max_rows()] (64 by default; 127 with R127; 256 with R256).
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
                           void* stream,
                           const Q4GrMoeCombine* moe_combine = nullptr);

namespace metal_detail {

/// MSL source for gr_a10_b32.metal (for compile-check unit tests).
const std::string& gr_a10_b32_source();

/// Bytes currently allocated in legacy 64-row GrB32Scratch (guaranteed 0 when disabled or on non-Apple10).
size_t gr_a10_b32_scratch_allocated_bytes() noexcept;

/// Bytes currently allocated in R127 scratches (main + devlo; guaranteed 0 when R127 is disabled or non-Apple10).
size_t gr_a10_b32_r127_scratch_allocated_bytes() noexcept;

/// Bytes currently allocated in R256 scratches (main + devlo; guaranteed 0 when R256 is disabled or non-Apple10).
size_t gr_a10_b32_r256_scratch_allocated_bytes() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_B32 (for policy unit tests on all Macs).
bool gr_a10_b32_flag_on() noexcept;

/// Pure env/override/tier-default check for STRATA_METAL_GR_A10_B32_R127 (for policy unit tests on all Macs).
bool gr_a10_b32_r127_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_B32_R256 (default false; for policy unit tests on all Macs).
bool gr_a10_b32_r256_flag_on() noexcept;

/// Pure env/override/tier-default check for STRATA_METAL_GR_A10_B32_DEVLO (for policy unit tests).
bool gr_a10_b32_devlo_flag_on() noexcept;

/// Relaxed count of encoded poly_a10_gr_b32_down_sk8_devlo_k8 dispatches (for parity verification).
uint64_t gr_a10_b32_devlo_dispatch_count() noexcept;

/// Relaxed count of encoded poly_a10_gr_b32_norm_write_h_mc_{c4,c1} dispatches (for parity verification).
uint64_t gr_a10_b32_mc_dispatch_count() noexcept;

/// Pure string parser for STRATA_METAL_A10_SERIAL_FUSE (for policy unit tests on all Macs).
int parse_a10_serial_fuse_str(const char* raw) noexcept;

/// Pure env/override/tier-default bitmask for STRATA_METAL_A10_SERIAL_FUSE (for policy unit tests on all Macs).
int a10_serial_fuse_flag_mask() noexcept;

/// Pure env/override/tier-default minimum row threshold for STRATA_METAL_A10_SERIAL_FUSE (0 = disabled,
/// 1 = explicit env/override, 64 = Ultra auto-ON).
int a10_serial_fuse_flag_min_rows() noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
