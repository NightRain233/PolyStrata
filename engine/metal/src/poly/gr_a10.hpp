// metal/src/poly/gr_a10.hpp - Apple10 Metal 4 Gated Residual (Q8_0 & TileQ8_0_K8):
//   v3: single-dispatch K_SG=4 fast_math Split-K down (hoisted/pipelined Q8_0), 1-dispatch 8-SG
//       8 KiB aliased-TGSM up (v3a), vectorized 1x-read MoE combine+GR write+part_ss, and
//       512-TG 0-barrier apply_norm_h.
//   v5 (opt-in, default OFF; auto-selected for TileQ8_0_K8 weights): keeps 1-dispatch norm
//       unchanged, splits 4-row inject into a pure-SIMT 4-TG kernel concurrent with 16-tile
//       zero-tail Split-K down (sk in {4,8}) via ParallelScope, and reads lo_h directly from
//       device half in up (1 barrier instead of 3) with coalesced TileQ8_0_K8 uint4+half4 loads.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in gate (requires metal_dense_a10_enabled(), STRATA_METAL_GR_A10 != 0, AND gr_a10 pipelines ready).
/// On non-Apple10 GPUs or when disabled: allocates 0 bytes and compiles 0 Metal 4 pipelines.
bool metal_gr_a10_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10 (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_set_override(int v) noexcept;

/// Apple10 GR v5 gate (opt-in, default OFF: requires metal_gr_a10_enabled(),
/// STRATA_METAL_GR_A10_V5 != 0, AND v5 pipelines ready).
/// On non-Apple10 GPUs or when disabled: default behavior is unchanged and allocates 0 B extra VRAM.
bool gr_a10_v5_enabled() noexcept;
inline bool metal_gr_a10_v5_enabled() noexcept { return gr_a10_v5_enabled(); }

/// Test-only runtime override for STRATA_METAL_GR_A10_V5 (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_set_v5_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_A10_PAD_ARRIVE, default 0): 128B cacheline-padded down_arrive
/// stride (32 u32s/tile, 2 KiB total) in poly_a10_gr_down_v5 (0 extra bytes when OFF or non-Apple10).
bool metal_gr_a10_pad_arrive_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_PAD_ARRIVE (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_set_pad_arrive_override_for_test(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_A10_V5_GZ2, default OFF):
/// Uses 2-way grid.z row-tile split (16 rows/TG, single accumulator) for gr_a10 v5 down/up and
/// 4-row/TG inject (r4) when rows in [17, 32] and 2 * (hc_lr / 16) <= kMaxDownNTiles (32).
bool metal_gr_a10_v5_gz2_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_V5_GZ2 (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_set_v5_gz2_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8, default OFF, 0-VRAM):
/// Fused single-dispatch TG-local Pure-SIMT TileQ8_0_K8 GR Down+Inject (sk=1, 0 seq_cst atomic fences).
/// Requires metal_gr_a10_enabled() && flag ON && gr_a10_simt_k8_ready().
/// When OFF or on non-Apple10: 0 extra pipelines compiled and 0 extra GPU bytes allocated.
bool metal_gr_a10_down_inj_simt_k8_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8 (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_set_down_inj_simt_k8_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_A10_WIDEM, default OFF, 0-VRAM):
/// Apple10 wide-M (rows in [9, 16]) TileQ8_0_K8 GR kernels: exact-12 single-pass SIMT Down+Inject
/// (rows == 12) and software-pipelined MPP Up (rows in [9, 16]).
/// Requires metal_gr_a10_enabled() && flag ON && gr_a10_widem_ready().
/// When OFF or on non-Apple10: 0 extra pipelines compiled and 0 extra GPU bytes allocated.
bool metal_gr_a10_widem_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_WIDEM (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_widem_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_A10_SK_FUSE, default 0):
/// Atomic-free Split-K (sk=8) Apple10 MPP TileQ8_0_K8 GR down+inject + prologue-fused reduction in GR up
/// for rows in [9, 16]. Automatically enables TileQ8_0_K8 repack of HC weights (when --metal-optimize is
/// set without --dense-requant). Requires metal_gr_a10_enabled() && flag ON && sk_fuse pipelines ready.
/// When OFF or on non-Apple10: 0 extra pipelines compiled and 0 extra GPU bytes allocated.
bool metal_gr_a10_sk_fuse_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_SK_FUSE (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_set_sk_fuse_override(int v) noexcept;

/// Gate (STRATA_METAL_GR_A10_SK2_4SG; default ON on verified apple10-64g+ non-Muse under
/// STRATA_METAL_AUTOTUNE && !FORCE_M3, opt-in elsewhere):
/// Atomic-free Split-K=2 (K_SG=8) Apple10 MPP TileQ8_0_K8 GR down+inject + 4-SG aliased-TGSM
/// prologue-fused GR up for rows in [7, 16] (hc == 4, hc_lr == 256, (hc_dim % 2048) == 0).
/// Compiled lazily into its own library "poly_gr_a10_sk2_4sg" ONLY when enabled (+0 B extra VRAM,
/// 0 compile cost when OFF or on non-Apple10).
bool metal_gr_a10_sk2_4sg_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_SK2_4SG (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_sk2_4sg_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_A10_BF16_UP, default 0):
/// Apple10 Metal 4 Mixed Hyper-Connection GR (Q8_0 / TileQ8_0_K8 down + BF16 up) using hoisted
/// MPP BF16 GR up (TM=16, TN=16, TK=32, 8 SGs). Automatically enables TileQ8_0_K8 repack of Q8_0
/// HC down/inject weights (leaving BF16 up untouched) when --metal-optimize is set without
/// --dense-requant. Requires metal_gr_a10_enabled() && flag ON && bf16_up pipeline ready.
/// When OFF or on non-Apple10: 0 extra pipelines compiled and 0 extra GPU bytes allocated.
bool metal_gr_a10_bf16_up_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_BF16_UP (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_set_bf16_up_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_GR_A10_ALLOW_XQ, default OFF, 0-VRAM):
/// Allows Qwen4::try_gr_a10 to enter metal_gr_a10_read / metal_gr_a10_b32_read when out_xq != nullptr
/// (and (n_embd % 32) == 0), quantizing out_mixed into out_xq via native_quantize_q8_1.
/// Requires metal_gr_a10_enabled() && flag ON.
bool metal_gr_a10_allow_xq_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_GR_A10_ALLOW_XQ (-1 = env default, 0 = off, 1 = on).
void metal_gr_a10_set_allow_xq_override(int v) noexcept;

/// Standalone pure-SIMT TileQ8_0_K8 GR gate for non-Apple10 Apple9+ (M4+) GPUs.
/// Strictly default OFF (requires STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8=1, gpu_gen >= 16,
/// !metal_gr_a10_enabled(), optimize, and ready SIMT+norm pipelines). Allocates 0 bytes when OFF.
bool metal_gr_simt_k8_standalone_enabled() noexcept;

/// Declared in repack.hpp (with default warn=true); forward-declared here so qwen4.cpp can query it
/// alongside strata/poly/metal_repack.hpp.
bool metal_planar_q8_k8_env_allowed(bool metal_optimize, bool has_dense_requant, bool warn) noexcept;

/// Compile all gr_a10 Metal 4 pipelines and pre-allocate fixed scratch once on Apple10 when enabled.
/// Zero-cost immediate return when disabled or on non-Apple10. Safe before ICB capture.
void warm_gr_a10_pipelines();

/// Eligibility check for gr_a10 Q8_0 Gated Residual fast path.
bool metal_gr_a10_fits(int w_down_type, int w_inj_type, const void* w_inj, bool has_inject,
                       int w_up_type, int n_embd, int hc, int hc_lr, int rows) noexcept;

/// Vectorized 1x-read MoE combine + GR residual write (+ optional HC mean tap) + tile sum-of-squares
/// written into GrA10Scratch::part_ss for consumption by the next layer's hc_attn metal_gr_a10_read.
/// Returns false when disabled/ineligible (caller falls back to q4_moe_combine_gr_write).
bool metal_gr_a10_moe_combine_gr_write_ss(float* r_io, const float* sh_fo, const float* sg,
                                          const float* moe_d, const float* moe_w, const float* prev_inj,
                                          float* tap_dst, int64_t tap_stride,
                                          int n_embd, int n_used, int hc, int rows, void* stream);

/// Execute Apple10 GR fast path (v5/SIMT-K8/SK-fuse/BF16-up when enabled & eligible, else v3).
/// When out_xh_ptr != nullptr, writes direct FP16 out_xh into gr_a10's dedicated non-aliasing scratch
/// buffer and stores its device pointer in *out_xh_ptr (eliminating downstream poly_a10_f32_to_half).
/// When use_cached_part_ss == true (and !apply), uses 512-TG poly_a10_gr_apply_norm_h
/// consuming GrA10Scratch::part_ss written by metal_gr_a10_moe_combine_gr_write_ss.
/// When out_xq != nullptr, quantizes out_mixed to Q8_1 via native_quantize_q8_1 into out_xq.
bool metal_gr_a10_read(int w_down_type, const void* w_down,
                       int w_inj_type, const void* w_inj,
                       bool has_inject,
                       int w_up_type, const void* w_up,
                       float* r_io,
                       const float* block_out,
                       const float* prev_inject,
                       const float* w_norm,
                       float* out_mixed,
                       float* out_inj,
                       void** out_xh_ptr,
                       int n_embd, int hc, int hc_lr, int rows, float eps,
                       void* stream,
                       bool use_cached_part_ss = false,
                       void* out_xq = nullptr);

namespace metal_detail {

/// Embedded/read MSL source for gr_a10.metal with POLY_GR_A10_MPP enabled (Metal 4 MPP + SIMT).
const std::string& gr_a10_source();

/// Embedded/read pure-MSL source for gr_a10.metal without Metal 4 MPP headers (SIMT & utility kernels).
const std::string& gr_a10_simt_source();

/// Embedded/read Metal 4 MSL source for dedicated lazy gr_a10_sk2_4sg.metal (library "poly_gr_a10_sk2_4sg").
const std::string& gr_a10_sk2_4sg_source();

/// Bytes currently allocated in GrA10Scratch (guaranteed 0 on non-Apple10 or when disabled).
size_t gr_a10_scratch_allocated_bytes() noexcept;

/// Bytes currently allocated in lightweight standalone GrSimtK8Scratch (guaranteed 0 when OFF).
size_t gr_simt_k8_scratch_allocated_bytes() noexcept;

/// Device pointer to GrA10Scratch's down_arrive atomic counter array (nullptr if unallocated).
const uint32_t* gr_a10_down_arrive_ptr() noexcept;

/// Active uint32 stride of GrA10Scratch::down_arrive (0 if unallocated, 1 if 4B, 32 if 128B padded).
uint32_t gr_a10_down_arrive_stride() noexcept;

/// Active tile capacity tracked by GrA10Scratch::ready_arrive_tiles for 128B-padded down_arrive
/// (0 if unallocated, 16 default, 32 when PAD_ARRIVE=1 && V5=1 && V5_GZ2=1). For stride == 1u,
/// kDownArriveBytes (128 B) already holds all 32 tiles without reallocation.
uint32_t gr_a10_down_arrive_tiles() noexcept;

/// Returns true iff every active counter entry in GrA10Scratch::down_arrive is 0 (call after sync).
bool gr_a10_down_arrive_all_zero() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_PAD_ARRIVE (for policy tests on all Macs).
bool gr_a10_pad_arrive_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_V5_GZ2 (for policy tests on all Macs).
bool gr_a10_v5_gz2_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_DOWN_INJ_SIMT_K8 (for policy tests on all Macs).
bool gr_a10_down_inj_simt_k8_flag_on() noexcept;

/// Pure row-cap policy check for the Apple10 GR down+inj SIMT-K8 path (used by metal_gr_a10_read() and policy tests).
bool gr_a10_down_inj_simt_k8_row_allowed(int rows) noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_WIDEM (for policy tests on all Macs).
bool gr_a10_widem_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_SK_FUSE (for policy tests on all Macs).
bool gr_a10_sk_fuse_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_ALLOW_XQ (for policy tests on all Macs).
bool gr_a10_allow_xq_flag_on() noexcept;

/// True iff gr_a10_sk_fuse_ready() has been probed/compiled in this process (guaranteed false when OFF or non-Apple10).
bool gr_a10_sk_fuse_ready_probed() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_SK2_4SG (for policy tests on all Macs).
bool gr_a10_sk2_4sg_flag_on() noexcept;

/// True iff gr_a10_sk2_4sg_ready() has been probed/compiled in this process (guaranteed false when OFF or non-Apple10).
bool gr_a10_sk2_4sg_ready_probed() noexcept;

/// Test-only counter incremented once per validated gr_a10_sk2_4sg_raw launch.
uint64_t gr_a10_sk2_4sg_dispatch_count_for_test() noexcept;

/// Pure env/override check for STRATA_METAL_GR_A10_BF16_UP (for policy tests on all Macs).
bool gr_a10_bf16_up_flag_on() noexcept;

/// True iff gr_a10_bf16_up_ready() has been probed/compiled in this process (guaranteed false when OFF or non-Apple10).
bool gr_a10_bf16_up_ready_probed() noexcept;

/// Direct utility kernel launchers into caller-supplied device buffers (for unit parity tests on M4 & Apple10).
void gr_a10_norm_write_h_raw(float* r_io, const float* block_out, const float* prev_inject,
                             const float* w_norm, void* xn_h,
                             int n_embd, int rows, float eps, void* stream);

void gr_a10_moe_combine_gr_write_ss_raw(float* r_io, const float* sh_fo, const float* sg,
                                        const float* moe_d, const float* moe_w, const float* prev_inj,
                                        float* tap_dst, int64_t tap_stride, float* out_part_ss,
                                        int n_embd, int n_used, int rows, void* stream);

void gr_a10_apply_norm_h_raw(const float* r_io, const float* w_norm, const float* part_ss,
                             void* xn_h, int n_embd, int rows, float eps, void* stream);

void gr_a10_inj_v5_raw(bool is_k8, const void* w_inj, const void* xn_h, float* out_inj,
                       int hc_dim, int hc, int rows, void* stream, bool use_r4 = false);

/// Direct single-dispatch Pure-SIMT TileQ8_0_K8 GR Down+Inject launcher (sk=1, 0 atomic fences; M4 & Apple10).
/// Routes automatically by rows: <=6 -> ksg4_r1..6, <=8 -> ksg8_r7..8, <=16 -> ksg4_m8, >16 -> ksg2_m4.
void gr_a10_down_inj_simt_k8_raw(const void* w_down, const void* w_inj, bool has_inject,
                                 const void* xn_h, void* lo_h, float* out_inj,
                                 int hc_dim, int hc, int hc_lr, int rows, void* stream);

/// Direct 0-TGSM 0-barrier Pure-SIMT TileQ8_0_K8 GR Up + gate-mean launcher for rows in [1, 8] (M4 & Apple10).
void gr_a10_up_simt_k8_raw(const void* w_up, const void* lo_h, const void* xn_h,
                           float* out_mixed, void* out_xh,
                           int n_embd, int hc_lr, int rows, void* stream);

/// Exact-12 single-pass grid_y=1 Pure-SIMT TileQ8_0_K8 GR Down+Inject (rows == 12, 0 atomics; M4 & Apple10).
void gr_a10_down_inj_simt_k8_r12_raw(const void* w_down, const void* w_inj, bool has_inject,
                                     const void* xn_h, void* lo_h, float* out_inj,
                                     int hc_dim, int hc, int hc_lr, int rows, void* stream);

/// Software-pipelined MPP matmul2d<16,16,32> TileQ8_0_K8 GR Up + gate-mean (rows in [1, 32], Apple10 only).
void gr_a10_up_v5_k8_pipe_raw(const void* w_up, const void* lo_h, const void* xn_h,
                              float* out_mixed, void* out_xh,
                              int n_embd, int hc_lr, int rows, void* stream);

/// Direct Apple10 atomic-free Split-K (sk=8) TileQ8_0_K8 GR Down+Inject + Prologue-Fused Up launcher
/// (rows in [1, 16], hc == 4, hc_lr == 256, (hc_dim % 2048) == 0).
void gr_a10_sk8_fuse_raw(const void* w_down, const void* w_inj, bool has_inject,
                         const void* w_up, const void* xn_h, void* down_part,
                         float* out_mixed, float* out_inj, void* out_xh,
                         int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Direct Apple10 atomic-free Split-K=2 (K_SG=8) TileQ8_0_K8 GR Down+Inject + 4-SG Aliased-TGSM Up launcher
/// (rows in [1, 16], hc == 4, hc_lr == 256, (hc_dim % 2048) == 0).
void gr_a10_sk2_4sg_raw(const void* w_down, const void* w_inj, bool has_inject,
                        const void* w_up, const void* xn_h, void* down_part,
                        float* out_mixed, float* out_inj, void* out_xh,
                        int n_embd, int hc, int hc_lr, int rows, void* stream);

/// Direct Apple10 Metal 4 MPP BF16 GR Up + gate-mean launcher into caller-supplied device buffers
/// (rows in [1, 32], hc == 4, (hc_lr % 32) == 0, (n_embd % 16) == 0, w_up 8B-aligned BF16).
void gr_a10_up_bf16_mpp_raw(const void* w_up, const void* lo_h, const void* xn_h,
                            float* out_mixed, void* out_xh,
                            int n_embd, int hc_lr, int rows, void* stream);

}  // namespace metal_detail
}  // namespace strata::poly
