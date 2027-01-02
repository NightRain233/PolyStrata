// metal/src/poly/dense_a10.hpp - Apple10 Metal 4 Intra-TG + Single-Dispatch Cross-TG Split-K
// COOP_K4 matmul2d<16, TN, 32> Dense GEMM (Q8_0, Q6_K, Q4_K, Q5_K) with FP16 activation
// pass-through, multi-matrix single-dispatch fusion (count = 1..8), and fused SwiGLU->FP16.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in gate (STRATA_METAL_DENSE_A10, default 0). Returns true only when enabled AND running on
/// Apple10 with Metal optimize, COOP_K4 layout probe, and Metal 4 dense_a10 pipelines ready.
/// On non-Apple10 GPUs or when disabled: allocates 0 bytes and compiles 0 Metal 4 pipelines.
bool metal_dense_a10_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10 (-1 = env default, 0 = off, 1 = on).
void metal_dense_a10_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_TM32_LARGE, default OFF):
/// Enables register-level weight reuse (TM=32, grid.z=1) strictly for Q8_0 (type=8) {32, 4, 1}
/// with rows in [17, 32], total_no >= 8192, ni >= 1024, and ni % 128 == 0.
bool metal_dense_a10_tm32_large_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10_TM32_LARGE (-1 = env default, 0 = off, 1 = on).
void metal_dense_a10_tm32_large_set_override(int v) noexcept;

/// Independent opt-in gate (STRATA_METAL_DENSE_A10_Q6K_V2, default 0 = off):
///   0 = off (v1 poly_dense_a10 path, bit-identical to previous releases)
///   1 = NW=4, K_SG=1, fast_math=true, 2-half-SB pipelined (nw4_pipe)
///   2 = NW=4, K_SG=1, fast_math=true, low-register 1-half-SB (nw4_lopipe, 18 fewer live 32-bit regs)
/// Raw Q6_K dispatches v2 for rows >= 12 (no >= 4096).
/// Returns 0 on non-Apple10, when metal_dense_a10_enabled() is false, or if pipelines are not ready.
int metal_dense_a10_q6k_v2_mode() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10_Q6K_V2 (-1 = env default, 0 = off, 1 = nw4_pipe, 2 = nw4_lopipe).
void metal_dense_a10_q6k_v2_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_TN32_HOIST, default 0): hoisted Q8_0 loader for TN == 32 (32_k4_d & tm32).
bool metal_dense_a10_tn32_hoist_enabled() noexcept;
void metal_dense_a10_tn32_hoist_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_FAST_MATH, default 0): compiles GEMM pipelines with fast_math=true
/// (utility pipelines f32_to_half, swiglu_to_half remain strictly fast_math=false).
bool metal_dense_a10_fast_math_enabled() noexcept;
void metal_dense_a10_fast_math_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_PAD_ARRIVE, default 0): 128B cacheline-padded Split-K tile_arrive stride (32 u32s).
bool metal_dense_a10_pad_arrive_enabled() noexcept;
void metal_dense_a10_pad_arrive_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_NO_SK2, default 0): disables SK=2 on narrow-N Q8_0 (B.wo 4096->2048, sh_gu 2048->1024):
///   0 = default (16_k8_s2), 1 = always 16_k8_d (sk=1), 2 (or "m17") = row-adaptive 16_k8_d only for rows >= 17 (sk=2 for rows <= 16).
int metal_dense_a10_no_sk2_mode() noexcept;
void metal_dense_a10_no_sk2_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_BF16, default 0): Apple10 dense_a10 matmul2d path for BF16 weights
/// (type=30, forced sk=1 / no TM32 so ParallelScope never contends on part_sk/tile_arrive, 0 extra weight VRAM).
bool metal_dense_a10_bf16_enabled() noexcept;
void metal_dense_a10_bf16_set_override(int v) noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_BF16_ALL, default 0): Apple10 Metal 4 hoisted TN=16, K_SG=8 BF16 MPP
/// acceleration for all BF16 dense projections (rows >= 3; keeps rows <= 2 on poly_gemv_v4_sg).
/// Active only when metal_dense_a10_enabled() AND STRATA_METAL_DENSE_A10_BF16_ALL=1 (fails closed on non-Apple10).
bool metal_dense_a10_bf16_all_enabled() noexcept;
void metal_dense_a10_bf16_all_set_override(int v) noexcept;

/// Maximum FP16 byte capacity of the shared-FFN activation scratch slot (`xh_sh`).
size_t metal_dense_a10_xh_sh_cap_bytes() noexcept;

/// Opt-in gate (STRATA_METAL_DENSE_A10_SIMT_K8, default 0): pure-SIMT TileQ8_0_K8
/// dense GEMM (zero TGSM for K_SG==1, zero simdgroup_load, sk=1, 0 atomics) for rows in [1, 8].
bool metal_dense_a10_simt_k8_enabled() noexcept;
void metal_dense_a10_simt_k8_set_override(int v) noexcept;

/// Standalone pure-MSL-3.2 SIMT TileQ8_0_K8 gate when metal_dense_a10_enabled() is false.
/// Activates on Apple9+ (gpu_gen >= 16) with optimize and ready SIMT+util pipelines when either:
///   1) Explicitly opted in via override or STRATA_METAL_DENSE_A10_SIMT_K8=1 (default OFF on Apple9), or
///   2) On Apple10 where dense_a10, dense_a10_simt_k8, and dense TileQ8_0_K8 (planar_q8_k8_mode)
///      are enabled (not rolled back via STRATA_METAL_DENSE_A10=0, STRATA_METAL_DENSE_A10_SIMT_K8=0,
///      STRATA_METAL_PLANAR_Q8_K8=0/hc, or STRATA_METAL_AUTOTUNE=0) and dense_a10 is inactive
///      solely because Metal 4 COOP_K4 is unavailable (e.g., macOS 15 or STRATA_METAL_MM_BACKEND=m3).
/// Allocates 0 bytes and compiles 0 pipelines when OFF.
bool metal_dense_simt_k8_standalone_enabled() noexcept;

/// Opt-in Apple10 small-N (rows 1..3) decode gate (STRATA_METAL_A10_SMALL_N, default 0):
///   0 = OFF (100% byte-identical to origin/main across all hardware)
///   1 = Apple10 Dense SIMT-K8 (strictly TileQ8_0_K8) + GDN fused B.wo at rows 1..3
///   2 = Mode 1 + lowers moe_a10 / router_a10 / try_a10_ss min rows from 4 to 2
///   3 = Mode 1 + lowers moe_a10 / router_a10 / try_a10_ss min rows from 4 to 1
/// Always returns 0 on non-Apple10 / gpu_gen < 17 or when gpu::metal::optimize() is false.
int metal_a10_small_n_mode() noexcept;
void metal_a10_small_n_set_override(int v) noexcept;

/// Active minimum row count for moe_a10, router_a10, and gr_a10 moe_combine_gr_write_ss:
/// 4 when mode <= 1, 2 when mode == 2, 1 when mode >= 3.
int metal_a10_small_n_moe_min_rows() noexcept;

/// True when pure-SIMT TileQ8_0_K8 is enabled for small rows (Apple9+ standalone rows 1..8, or
/// Apple10 STRATA_METAL_A10_SMALL_N >= 1 with dense_a10 + simt_k8 + util pipelines ready for rows 1..3).
bool metal_dense_simt_k8_small_n_enabled() noexcept;

bool metal_dense_simt_k8_fits(int type, const void* w, int ni, int no, int rows) noexcept;
bool metal_dense_simt_k8_many_fits(int type, const void* const* ws, int ni, const int* n_outs,
                                   int count, int rows) noexcept;
bool metal_dense_a10_bf16_k8_r16_enabled() noexcept;
void metal_dense_a10_bf16_k8_r16_set_override(int v) noexcept;
bool metal_dense_a10_bf16_k8_r32_enabled() noexcept;
void metal_dense_a10_bf16_k8_r32_set_override(int v) noexcept;
bool metal_dense_a10_bf16_fits(int type, int ni, int no, int rows) noexcept;
bool metal_dense_a10_bf16_many_fits(int type, int ni, const int* n_outs, int count, int rows) noexcept;

/// Active maximum decode rows for Apple10 dense/moe/router kernels: 32 when metal_dense_a10_enabled(),
/// else 16.
int metal_a10_max_decode_rows() noexcept;

/// Opt-in Apple10 concurrent step() / step_multi() / step_windows() FFN parallel wave + fused epilogue gate
/// (STRATA_METAL_STEP_PARALLEL_WAVE, default 0). Strictly fail-closed on non-Apple10 / gpu_gen < 17 and
/// requires metal_dense_a10_enabled().
bool metal_step_parallel_wave_enabled() noexcept;
void metal_step_parallel_wave_set_override(int v) noexcept;

/// Opt-in Apple10 wide-M (M=9..16) burst_window verify lift (STRATA_METAL_WIDEM_VERIFY, default 0):
/// lifts RO burst layer graph cap 15->16, ensures wlogits_rows_ >= min(rows_, 16), and widens burst_window
/// LM head slice_cap to 16. Strictly fail-closed on non-Apple10 / gpu_gen < 17 (0 extra VRAM when OFF or Apple9).
bool metal_widem_verify_enabled() noexcept;
void metal_widem_verify_set_override(int v) noexcept;

/// Opt-in Metal concurrent batch step_windows() R=33..64 unlock (STRATA_METAL_STEP_R64=1, default OFF).
/// Requires host_ram_bytes >= 96 GiB (logs once and fails closed on <= 64 GiB Macs; 0 extra bytes when OFF).
bool metal_step_r64_enabled() noexcept;
void metal_step_r64_set_override(int v) noexcept;

/// Opt-in Metal concurrent batch step_windows() R=65..256 unlock (STRATA_METAL_STEP_R256=1, default OFF).
/// Requires host_ram_bytes >= 96 GiB (logs once and fails closed on <= 64 GiB Macs; 0 extra bytes when OFF).
bool metal_step_r256_enabled() noexcept;
void metal_step_r256_set_override(int v) noexcept;

/// Opt-in Apple10 Wide-M & software-pipelined TileQ8_0_K8 dense decode path
/// (STRATA_METAL_DENSE_A10_WIDEM, default 0). Routes M in {4, 6, 8}..16 TileQ8_0_K8 dense projections
/// through FP32-FMA pure-SIMT (`simt_k8_h16` k4_r4/k1_r6/k4_r6/k1_r8) and software-pipelined
/// `pipe16_k8_d` (`& 63` pair-aligned fast path, sk=1, 0 atomics). Strictly default OFF and fail-closed
/// on non-Apple10 / gpu_gen < 17 (0 extra scratch, 0 extra Metal pipelines compiled when OFF or on non-Apple10).
bool metal_dense_a10_widem_enabled() noexcept;
void metal_dense_a10_widem_set_override(int v) noexcept;

/// Apple10 Pro TileQ8_0_K8 dense tail routing improvements (STRATA_METAL_DENSE_A10_PRO_TAIL, +0 B extra VRAM;
/// default ON on verified apple10-64g+ non-Muse under STRATA_METAL_AUTOTUNE && !FORCE_M3, opt-in elsewhere):
///   - rows in {7, 8} && total_no <= 1024 && ni >= 1024 -> pipe16_k8_d instead of simt_k8_k4_r7 / simt_k8_h16(8, 1)
///   - ni == 512 && total_no <= 2048 && rows in [8, 16] -> poly_a10_ksg_coop_q8_0_k8_16_k2_d (sk=1)
/// Requires metal_dense_a10_enabled() + Apple10; fails closed on non-Apple10, FORCE_M3, or !optimize.
bool metal_dense_a10_pro_tail_enabled() noexcept;
void metal_dense_a10_pro_tail_set_override(int v) noexcept;

/// Apple10 Super-Block Hoisted Q4_K Metal 4 MPP path (muse_q4k_mpp tier default / override).
/// Accelerates Q4_K dense projections (single & multi-matrix, rows = 2..16, arbitrary ni % 256 == 0
/// including wide ni up to 32768) and fused Gate+Up+SwiGLU -> FP16. Default ON for MuseGlimmer on
/// apple10-64g+ / apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE; fail-closed on non-Apple10 /
/// FORCE_M3=1 (0 ms compile & 0 bytes VRAM when OFF or non-Apple10).
bool metal_dense_a10_q4k_hoist_enabled() noexcept;
void metal_dense_a10_q4k_hoist_set_override(int mode) noexcept;
void metal_dense_a10_q4k_m5u_set_override(int mode) noexcept;

/// Apple10 Wide-M (rows = 17..64) Super-Block Hoisted Q4_K Metal 4 MPP path (muse_q4k_wide tier
/// default / override). Requires muse_q4k_mpp + Apple10 Metal 4. Reuses dequantized Q4_K weight
/// tiles across 32 or 64 rows in a single pass and extends fused Gate+Up+SwiGLU -> FP16 to rows <= 64.
bool metal_dense_a10_q4k_wide_enabled() noexcept;
void metal_dense_a10_q4k_wide_set_override(int v) noexcept;

/// Eligibility check for fused Q4_K Gate+Up+SwiGLU -> FP16 followed by hoisted Q4_K Down GEMM.
bool metal_dense_a10_q4k_hoist_gu_swiglu_supported(int gate_type, int up_type, int down_type,
                                                   int ni, int n_ff, int no_down, int rows) noexcept;

/// Fused super-block hoisted Q4_K Gate+Up+SwiGLU -> FP16 out_f16[rows, n_ff].
/// Uses xh_in if non-null; otherwise converts x_f32[rows, ni] via metal_dense_a10_to_half().
bool metal_dense_a10_q4k_hoist_gu_swiglu_f16(const void* w_gate, const void* w_up,
                                             const float* x_f32, const void* xh_in,
                                             void* out_f16, int ni, int n_ff, int rows, void* stream);

/// Single-matrix super-block hoisted Q4_K GEMM over caller-provided FP16 xh_in[rows, ni] -> FP32 y_f32[rows, no].
/// Supports arbitrary ni % 256 == 0 (no 256 KiB scratch cap) and epilogue scaling by `scale`.
bool metal_dense_a10_q4k_hoist_mul_f16(const void* w, const void* xh_in, float* y_f32,
                                       int ni, int no, int rows, float scale, void* stream);

/// Cached compile/max_threads readiness check for all 11 TileQ4K_N16 Metal 4 pipelines (0 scratch allocated).
/// Must only be called on Apple10 Metal 4 when muse_planar_q4k_n16 is enabled.
bool metal_dense_a10_q4k_n16_pipelines_ready() noexcept;

/// Wave 4 fast-path TileQ4K_N16 GEMM (k2/k4f/k6f/k8f/k8_magic) + single-matmul2d fused Gate+Up+SwiGLU
/// (gu_16x16_k64_kh2/kh4_fast, gu_32x16_k64_kh2/kh3) gate (STRATA_METAL_MUSE_Q4K_W4). Default ON strictly
/// for MuseGlimmer on apple10-64g+ and apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE; opt-in elsewhere.
/// Compiles 0 pipelines and allocates 0 bytes when OFF, FORCE_M3=1, or non-Apple10; fails closed to baseline N16.
bool metal_muse_q4k_w4_flag_on() noexcept;
bool metal_muse_q4k_w4_enabled() noexcept;
void metal_muse_q4k_w4_set_override(int mode) noexcept;

namespace metal_detail {
struct MetalHwTopo;
}

/// Pure hardware-tier planner for TileQ4K_N16 fused multi-m_tile max rows:
/// returns 384 strictly when autotune && !force_m3 && is_apple10_pro_64g_tier(topo) &&
/// !is_apple10_ultra_96g_tier(topo); returns 64 on all other tiers.
int metal_dense_a10_q4k_n16_max_rows(const metal_detail::MetalHwTopo& topo,
                                     bool autotune, bool force_m3) noexcept;

/// Runtime max-rows gate for TileQ4K_N16 fused multi-m_tile callers (384 strictly on Apple10 Pro 64G+
/// when autotune, !force_m3, Metal 4 MPP, Q4_K_N16, Wave 4, and esg4 pipelines are active; 64 otherwise).
int metal_dense_a10_q4k_n16_max_rows_now() noexcept;

/// Production auto-dispatched Apple10 TileQ4K_N16 GEMM (rows = 1..64, or up to 384 on Apple10 Pro 64G+ esg4;
/// count = 1..8, shared FP16 x_half).
bool metal_dense_a10_q4k_n16_mul_many_f16(const void* const* ws, const void* x_half, float* const* ys,
                                          const int* n_outs, int count, int n_in, int rows,
                                          float scale, void* stream);

/// Production auto-dispatched single-matrix Apple10 TileQ4K_N16 GEMM (rows = 1..64, or up to 384 on Apple10 Pro 64G+ esg4).
bool metal_dense_a10_q4k_n16_mul_f16(const void* w, const void* x_half, float* y,
                                     int n_in, int n_out, int rows, float scale, void* stream);

/// Production auto-dispatched Apple10 TileQ4K_N16 fused Gate+Up+SwiGLU -> FP16 out_half[rows, n_ff]
/// (rows = 1..64, or up to 384 on Apple10 Pro 64G+ esg4).
bool metal_dense_a10_q4k_n16_gu_swiglu_f16(const void* w_gate, const void* w_up,
                                           const void* x_half, void* out_half,
                                           int n_in, int n_ff, int rows, void* stream);

/// Opt-in Apple10 K-quant (Q4_K/Q5_K/Q6_K) dense_a10 minimum-rows threshold
/// (STRATA_METAL_DENSE_A10_KQUANT_MIN_ROWS, default 0 = disabled / legacy rows >= 4).
/// Positive values are clamped into [4, 64] (e.g. 9 or 12); non-positive or malformed values return 0.
int metal_dense_a10_kquant_min_rows() noexcept;

/// Test-only runtime override for STRATA_METAL_DENSE_A10_KQUANT_MIN_ROWS (-1 = env default, 0 = off, >0 = clamped to [4, 64]).
void metal_dense_a10_set_kquant_min_rows_override(int v) noexcept;

/// Compile all dense_a10 Metal 4 pipelines and pre-allocate fixed scratch (~2.75 MiB) once on Apple10
/// when enabled. Zero-cost immediate return when disabled or on non-Apple10. Safe before ICB capture.
void warm_dense_a10_pipelines();

/// Eligibility check for single-matrix dense_a10 GEMM on (type, ni, no, rows).
bool metal_dense_a10_fits(int type, int ni, int no, int rows) noexcept;

/// Eligibility check for multi-matrix single-dispatch dense_a10 GEMM (count = 1..8, shared x_h).
bool metal_dense_a10_many_fits(int type, int ni, const int* n_outs, int count, int rows) noexcept;

/// Eligibility check for DFlash2 draft LM head GEMM (allows rows >= 4 for raw Q6_K even when no >= 65536).
/// Keeps metal_dense_a10_fits() rows >= 9 unchanged for Target 248K LM head.
bool metal_dense_a10_head_fits(int type, int ni, int no, int rows) noexcept;

/// Convert FP32 x[rows, ni] -> internal FP16 scratch (xh_main or xh_sh) and return device half*.
/// Returns nullptr if disabled, out of scratch bounds, or allocation fails.
void* metal_dense_a10_to_half(const float* x, int ni, int rows, void* stream, bool use_sh_slot = false);

/// Ensure DenseA10Scratch and return internal FP16 scratch (xh_main or xh_sh) without launching f32_to_half.
/// Supports up to rows <= 32 when size_t(rows) * size_t(ni) * 2 fits in the selected slot (xh_main: 512 KiB).
/// Returns nullptr if !metal_dense_a10_enabled(), out of scratch bounds, or allocation fails.
void* metal_dense_a10_xh_buf(int ni, int rows, bool use_sh_slot = false, void* stream = nullptr);

/// Fused SwiGLU(+optional clamp) of FP32 gate/up[rows, n_ff] -> internal xh_sh FP16 scratch.
/// Returns xh_sh device half* (non-aliasing with xh_main), or nullptr if ineligible/out of bounds.
void* metal_dense_a10_swiglu_to_half(const float* gate, const float* up, int n_ff, int rows,
                                     float clamp_limit, void* stream);

/// Single-matrix direct-dequant COOP_K4 GEMM over FP16 x_h[rows, ni] -> FP32 y[rows, no].
bool metal_dense_a10_mul_f16(int type, const void* w, const void* x_h, float* y,
                             int ni, int no, int rows, void* stream);

/// Multi-matrix single-dispatch direct-dequant COOP_K4 GEMM (count = 1..8) over shared FP16 x_h.
bool metal_dense_a10_mul_many_f16(int type, const void* const* ws, const void* x_h, float* const* ys,
                                  const int* n_outs, int count, int ni, int rows, void* stream);

/// Single-matrix COOP_K4 GEMM for DFlash2 draft LM head (or TileQ6K_N8 when registered in planar registry).
bool metal_dense_a10_mul_f16_head(int type, const void* w, const void* x_h, float* y,
                                  int ni, int no, int rows, void* stream);

namespace metal_detail {

/// Embedded/read MSL source for dense_a10.metal with POLY_DENSE_A10_MPP enabled (Metal 4 MPP + SIMT).
const std::string& dense_a10_source();

/// Embedded/read pure-MSL source for dense_a10.metal without Metal 4 MPP headers (SIMT & utility kernels).
const std::string& dense_a10_simt_source();

/// Bytes currently allocated in DenseA10Scratch (guaranteed 0 on non-Apple10 or when disabled).
size_t dense_a10_scratch_allocated_bytes() noexcept;

/// Bytes currently allocated in lightweight standalone DenseSimtXhScratch (guaranteed 0 when OFF).
size_t dense_simt_k8_scratch_allocated_bytes() noexcept;

/// Direct utility kernel launchers into caller-supplied device buffers (for unit parity tests).
void dense_a10_f32_to_half_raw(const float* src, void* dst_h, int total, void* stream);
void dense_a10_swiglu_to_half_raw(const float* gate, const float* up, void* dst_h, int total,
                                  float clamp_limit, void* stream);

/// Explicit kernel config launchers for Apple10 parity / micro-benchmark comparisons.
bool dense_a10_mul_f16_cfg(int type, const void* w, const void* x_h, float* y,
                           int ni, int no, int rows, int tn, int k_sg, int sk, void* stream);
bool dense_a10_mul_many_f16_cfg(int type, const void* const* ws, const void* x_h, float* const* ys,
                                const int* n_outs, int count, int ni, int rows,
                                int tn, int k_sg, int sk, void* stream);
bool dense_a10_mul_f16_q6k_v2_cfg(const void* w, const void* x_h, float* y,
                                  int ni, int no, int rows, int mode, void* stream);

/// Pure env/override check for STRATA_METAL_DENSE_A10_TM32_LARGE (default false unless explicitly set to 1).
bool dense_a10_tm32_large_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_DENSE_A10_Q6K_V2 (0 = off, 1 = nw4_pipe, 2 = nw4_lopipe).
int dense_a10_q6k_v2_flag_val() noexcept;

/// Pure env/override checks for Phase 1 Track B opt-in gates (for policy tests on all Macs).
bool dense_a10_tn32_hoist_flag_on() noexcept;
bool dense_a10_fast_math_flag_on() noexcept;
bool dense_a10_pad_arrive_flag_on() noexcept;
int dense_a10_no_sk2_flag_val() noexcept;
bool dense_a10_bf16_flag_on() noexcept;
bool dense_a10_bf16_all_flag_on() noexcept;
bool dense_a10_bf16_k8_r16_flag_on() noexcept;
bool dense_a10_bf16_k8_r32_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_DENSE_A10_SIMT_K8 (for policy tests on all Macs).
bool dense_a10_simt_k8_flag_on() noexcept;

/// Pure env/override/string parsers for STRATA_METAL_A10_SMALL_N (for policy tests on all Macs).
int parse_a10_small_n_str(const char* raw) noexcept;
int a10_small_n_flag_val() noexcept;

/// Pure env/override checks for STRATA_METAL_STEP_PARALLEL_WAVE and STRATA_METAL_WIDEM_VERIFY (policy tests).
bool step_parallel_wave_flag_on() noexcept;
bool widem_verify_flag_on() noexcept;

/// Pure env/override check and pipeline probe status for STRATA_METAL_DENSE_A10_WIDEM (policy tests).
bool dense_a10_widem_flag_on() noexcept;
bool dense_a10_widem_ready_probed() noexcept;

/// Pure env/override check and test dispatch counters for STRATA_METAL_DENSE_A10_PRO_TAIL.
bool dense_a10_pro_tail_flag_on() noexcept;
uint64_t dense_a10_pro_tail_pipe16_r8_count_for_test() noexcept;
uint64_t dense_a10_pro_tail_k2_shdown_count_for_test() noexcept;

/// Pure override/tier check, pipeline probe status, and wide FP16 scratch bytes for muse_q4k_mpp / muse_q4k_m5u.
bool dense_a10_q4k_hoist_flag_on() noexcept;
bool dense_a10_q4k_m5u_flag_on() noexcept;
bool dense_a10_q4k_hoist_ready_probed() noexcept;
size_t dense_a10_q4k_wide_scratch_allocated_bytes() noexcept;

/// Pure override/tier check, pipeline probe status, and M<=64 FP16 scratch bytes for muse_q4k_wide.
bool dense_a10_q4k_wide_flag_on() noexcept;
size_t dense_a10_q4k_wide_m64_scratch_allocated_bytes() noexcept;
bool dense_a10_q4k_wide_pipelines_probed() noexcept;

/// Direct Wide-M (rows = 17..64) Q4_K launchers for Apple10 parity & microbenchmarking:
///   kernel_id: 0 = auto, 1 = 32x16_k4, 2 = 32x16_k8, 3 = 64x16_k4, 4 = 32x32_k4,
///              5 = rw_32x16_k64_k4, 6 = rw_32x32_k32_k4, 7 = rw_64x16_k64_k4
bool dense_a10_q4k_wide_mul_many_f16_explicit(const void* const* ws, const void* x_h, float* const* ys,
                                              const int* n_outs, int count, int ni, int rows,
                                              float scale, int kernel_id, void* stream);
/// Direct Hoist (rows = 2..16) TK=64 Q4_K launcher for Apple10 parity testing (`k_sg` in {4, 8}).
bool dense_a10_q4k_hoist_k64_mul_many_f16_explicit(const void* const* ws, const void* x_h, float* const* ys,
                                                   const int* n_outs, int count, int ni, int rows,
                                                   float scale, int k_sg, void* stream);
bool dense_a10_q4k_wide_gu_swiglu_f16_explicit(const void* w_gate, const void* w_up,
                                               const void* x_h, void* out_f16,
                                               int ni, int n_ff, int rows, void* stream);

/// Direct TileQ4K_N16 Apple10 Metal 4 launchers (lazily compiles "poly_dense_a10_q4k_n16" /
/// "poly_dense_a10_q4k_n16_w4" / "poly_dense_a10_q4k_n16_esg4" ONLY when explicitly invoked;
/// 0 compile cost & 0 scratch bytes when unused):
///   mul_many kernel_id: 1=m1_k4, 2=m1_k8, 3=rw_16x16_k64_k4, 4=rw_16x16_k64_k8,
///                       5=rw_32x16_k64_k4, 6=rw_32x16_k64_k8, 7=rw_64x16_k64_k4,
///                       8=w4_16x16_k2, 9=w4_16x16_k4f, 10=w4_16x16_k6f, 11=w4_16x16_k8f,
///                       12=w4_32x16_k2, 13=w4_32x16_k4f, 14=w4_32x16_k6f, 15=w4_16x16_k8_magic,
///                       16=esg4_32x64_k128, 17=esg4_64x64_k128
///   gu_swiglu kernel_id: 1=m1_kh4, 2=16x16_k64_kh4, 3=32x16_k64_kh4,
///                        4=w4_16x16_k64_kh2, 5=w4_32x16_k64_kh3,
///                        6=w4_16x16_k64_kh4_fast, 7=w4_32x16_k64_kh2,
///                        8=gu_esg4_32x32_k128, 9=gu_esg4_64x32_k128
int dense_a10_q4k_n16_pick_mul_many_kid(const MetalHwTopo& topo, bool w4_enabled,
                                        int count, int n_in, int64_t total_no, int rows,
                                        int* out_base_kid = nullptr,
                                        bool all_no_aligned_64 = true,
                                        bool autotune = true) noexcept;
int dense_a10_q4k_n16_pick_gu_swiglu_kid(const MetalHwTopo& topo, bool w4_enabled,
                                         int n_in, int n_ff, int rows,
                                         int* out_base_kid = nullptr,
                                         bool autotune = true) noexcept;
inline constexpr bool dense_a10_q4k_n16_prefer_w4_fused_ffn(int rows, bool w4_enabled) noexcept {
    return (rows >= 17 && rows <= 64) && w4_enabled;
}
inline constexpr bool dense_a10_q4k_n16_prefer_split_ffn(int rows) noexcept {
    return (rows >= 17 && rows <= 32) || (rows >= 49 && rows <= 64);
}
bool dense_a10_q4k_n16_w4_pipelines_probed() noexcept;
bool dense_a10_q4k_n16_esg4_pipelines_probed() noexcept;
size_t dense_a10_q4k_suffix_scratch_allocated_bytes() noexcept;
bool dense_a10_q4k_n16_mul_many_f16_explicit(const void* const* ws_n16, const void* x_h, float* const* ys,
                                             const int* n_outs, int count, int ni, int rows,
                                             float scale, int kernel_id, void* stream);
bool dense_a10_q4k_n16_gu_swiglu_f16_explicit(const void* w_gate_n16, const void* w_up_n16,
                                              const void* x_h, void* out_f16,
                                              int ni, int n_ff, int rows, int kernel_id, void* stream);
bool dense_a10_q4k_n16_dq_to_f16_explicit(const void* w_n16, void* dst_f16,
                                          int ni, int n0, int n_slice, void* stream);

/// Internal dense_a10.cpp -> dense_a10_muse_q4k.cpp glue hooks.
void warm_dense_a10_muse_q4k_pipelines();
int dense_a10_muse_q4k_fits(int ni, int no, int rows) noexcept;
int dense_a10_muse_q4k_many_fits(int ni, const int* n_outs, int count, int rows) noexcept;
void* dense_a10_muse_q4k_m64_xh_buf(int ni, int rows, bool use_sh_slot, void* stream, bool& handled);
void* dense_a10_muse_q4k_wide_xh_buf(int ni, int rows, bool use_sh_slot, void* stream);
bool dense_a10_muse_q4k_try_hoist_many(const void* const* ws, const void* x_h, float* const* ys,
                                       const int* n_outs, int count, int ni, int rows,
                                       float scale, void* stream);
bool dense_a10_muse_q4k_try_head_n16(const void* w, const void* x_h, float* y,
                                     int ni, int no, int rows, void* stream, bool& matched_n16);

/// Pure string parser for STRATA_METAL_DENSE_A10_KQUANT_MIN_ROWS (for policy tests on all Macs).
int parse_dense_a10_kquant_min_rows_str(const char* raw) noexcept;

/// Direct pure-SIMT TileQ8_0_K8 launcher for live parity & micro-benchmark sweeping on all Macs.
bool dense_a10_simt_k8_raw(const void* const* ws, const void* x_h, float* const* ys,
                           const int* n_outs, int count, int ni, int rows,
                           int nr_out, int k_sg, int r_cap, void* stream);

/// Direct pipelined TileQ8_0_K8 cooperative matmul2d launcher (`pipe_16_k8_d`, TN=16, K_SG=8, sk=1, 0 atomics).
bool dense_a10_mul_many_f16_pipe16_k8_d(const void* const* ws, const void* x_h, float* const* ys,
                                        const int* n_outs, int count, int ni, int rows, void* stream);

/// Direct hoisted BF16 cooperative matmul2d launcher (`hoist_bf16_16_k8[_many]_d`, TN=16, K_SG=8, sk=1, 0 atomics).
bool dense_a10_mul_many_f16_hoist_bf16_16_k8_d(const void* const* ws, const void* x_h, float* const* ys,
                                               const int* n_outs, int count, int ni, int rows, void* stream);

/// Direct FP32-FMA pure-SIMT TileQ8_0_K8 launcher (`simt_k8_h16`: k4_r4, k1_r6, k4_r6, k1_r8; sk=1).
bool dense_a10_simt_k8_h16_raw(const void* const* ws, const void* x_h, float* const* ys,
                               const int* n_outs, int count, int ni, int rows,
                               int k_sg, void* stream);

/// Active uint32 stride of DenseA10Scratch::tile_arrive (0 if unallocated, 1 if 4B, 32 if 128B padded).
uint32_t dense_a10_arrive_stride() noexcept;

/// Selected config label (e.g. "32_k4", "16_k8", "16_k4_s2") for (type, ni, total_no, optional rows).
const char* dense_a10_pick_label(int type, int ni, int total_no, int rows = 8) noexcept;

/// Returns true iff every Cross-TG Split-K arrival counter in DenseA10Scratch is 0 (call after sync).
bool dense_a10_tile_arrive_all_zero() noexcept;

}  // namespace metal_detail
}  // namespace strata::poly
