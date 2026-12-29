// metal/src/poly/dense_a10_1pass.hpp - Apple10 Metal 4 1-pass TGSM-reduction kernels
// (STRATA_METAL_A10_1PASS_FUSE; default ON on apple10-ultra-96g+, OFF elsewhere):
//   - 2A: Lossless pure-FP16 direct-rw TileQ8_0_K8 narrow-N (ssm_beta_alpha 2048->64, 0 B scratch)
//   - 2B: Lossless small-N BF16 & F32 direct-rw K_SG=8 (ffn_gate_inp & indexer.{k,q}_proj, 0 B scratch)
//   - 2C: 1-pass INT8 K_SG=4 / K_SG=2 for nr <= 2048 inside existing R >= 128 INT8 path (0 B split-K partials)
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Gate (STRATA_METAL_A10_1PASS_FUSE, tri-state -1=auto/0=off/1=on; default ON on apple10-ultra-96g+, OFF elsewhere).
/// Returns true only when STRATA_METAL_AUTOTUNE != 0, flag/tier resolves on, optimize() is true,
/// hardware is Apple10 with Metal4Mpp (!force_m3), and all 10 Metal 4 pipelines compile cleanly.
/// When disabled or ineligible: compiles 0 pipelines and allocates 0 bytes.
bool metal_a10_1pass_fuse_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_A10_1PASS_FUSE (-1 = auto/env, 0 = off, 1 = on).
void metal_a10_1pass_fuse_set_override(int v) noexcept;

/// Eagerly compile all 10 dense_a10_1pass pipelines when enabled (no-op with 0 allocations when OFF).
void warm_dense_a10_1pass_pipelines();

// ---- 2A: Lossless Pure-FP16 TileQ8_0_K8 Narrow-N (nr <= 128, R in [32, 512]) ----
bool metal_a10_1pass_q8k8_fits(int type, const void* w, int64_t ni, int64_t no, int64_t rows) noexcept;
bool metal_a10_1pass_q8k8_mul_f16(const void* w, const void* x_h, float* y,
                                  int64_t ni, int64_t no, int64_t rows, void* stream);

// ---- 2B: Lossless Small-N BF16 & F32 Direct-rw K_SG=8 (nr <= 512, R in [32, 512]) ----
bool metal_a10_1pass_bf16_fits(int64_t ni, int64_t no, int64_t rows) noexcept;
bool metal_a10_1pass_bf16_mul_f16(const void* w_bf16, const void* x_h, float* y,
                                  int64_t ni, int64_t no, int64_t rows, void* stream);
bool metal_a10_1pass_f32rw_fits(const void* w_f32, int64_t ni, int64_t no, int64_t rows) noexcept;
bool metal_a10_1pass_f32rw_mul_f16(const void* w_f32, const void* x_h, float* y,
                                   int64_t ni, int64_t no, int64_t rows, void* stream);

// ---- 2C: 1-Pass INT8 K_SG=4 / K_SG=2 (nr <= 2048, R in [128, 512], single + paired) ----
bool metal_a10_1pass_i8_fits(int64_t m, int64_t n, int64_t k) noexcept;
bool metal_a10_1pass_i8_mul(const void* x_i8, const void* xs, const void* w_i8, const void* ws,
                            float* y, int64_t m, int64_t n, int64_t k, void* stream);
bool metal_a10_1pass_i8_mul_pair(const void* x_i8, const void* xs,
                                 const void* w1_i8, const void* ws1,
                                 const void* w2_i8, const void* ws2,
                                 float* y1, float* y2,
                                 int64_t m, int64_t n1, int64_t n2, int64_t k, void* stream);

namespace metal_detail {

/// Read MSL source for dense_a10_1pass.metal (for compile-checks and parity tests).
const std::string& dense_a10_1pass_source();

/// Pure env/override/tier/autotune flag state for STRATA_METAL_A10_1PASS_FUSE (for unit tests on all Macs).
bool a10_1pass_fuse_flag_on() noexcept;

/// True iff dense_a10_1pass pipeline compilation has been attempted (false when OFF or ineligible).
bool a10_1pass_fuse_pipelines_probed() noexcept;

/// Raw direct-kernel launchers for L1 parity tests (bypass policy gate).
void a10_1pass_q8k8_raw(const void* w, const void* x_h, float* y,
                        int64_t ni, int64_t no, int64_t rows, void* stream);
void a10_1pass_bf16_raw(const char* kname, int tm, int tn,
                        const void* w_bf16, const void* x_h, float* y,
                        int64_t ni, int64_t no, int64_t rows, void* stream);
void a10_1pass_f32rw_raw(const char* kname, int tm,
                         const void* w_f32, const void* x_h, float* y,
                         int64_t ni, int64_t no, int64_t rows, void* stream);
void a10_1pass_i8_raw(const char* kname, int tm, int tn,
                      const void* x_i8, const void* xs,
                      const void* w1_i8, const void* ws1,
                      const void* w2_i8, const void* ws2,
                      float* y1, float* y2,
                      int64_t m, int64_t n1, int64_t n2, int64_t k, void* stream);

}  // namespace metal_detail
}  // namespace strata::poly
