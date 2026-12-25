// metal/src/poly/m41_prefill.hpp - Opt-in Apple11 Metal 4.1 (MTLLanguageVersion4_1)
// hardware zero-LUT F16 x MXFP4 -> F32 (STRATA_METAL_M41_MXFP4=1|force, default OFF) and
// native direct-store FP8 x FP8 -> F32 (STRATA_METAL_M41_FP8=1, default OFF) dense prefill.
#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly::metal_detail {

enum class M41Fp8Tile : int { Auto = 0, Tile64x64Sg2 = 1, Tile128x64Sg4 = 2 };

struct M41Fp8Choice {
    int tm = 64;
    int tn = 64;
    int sg = 2;
    int group_m = 8;
};

constexpr float kM41Fp8Alpha = 16.0f;
constexpr float kM41Fp8InvAlpha = 0.0625f;

/// Pure env/override flag state for STRATA_METAL_M41_MXFP4 (default false).
bool metal_m41_mxfp4_flag_on() noexcept;

/// True iff STRATA_METAL_M41_MXFP4 is set to "force" (or override == 2).
bool metal_m41_mxfp4_force_on() noexcept;

/// True when opt-in Apple11 Metal 4.1 hardware MXFP4 prefill is active:
/// requires flag_on() && hw_topo().is_apple11 && gpu::metal::optimize() && lazy MSL 4.1 probe.
bool metal_m41_mxfp4_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_M41_MXFP4 (-1 = env, 0 = off, 1 = on, 2 = force).
void metal_m41_mxfp4_set_override(int mode) noexcept;

/// Pure env/override flag state for STRATA_METAL_M41_FP8 (default false).
bool metal_m41_fp8_flag_on() noexcept;

/// True when opt-in Apple11 Metal 4.1 native FP8 prefill is active:
/// requires flag_on() && hw_topo().is_apple11 && gpu::metal::optimize() && lazy MSL 4.1 probe.
bool metal_m41_fp8_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_M41_FP8 (-1 = env, 0 = off, 1 = on).
void metal_m41_fp8_set_override(int mode) noexcept;

/// Test-only runtime tile override for FP8 GEMM (Auto = heuristic selector).
void metal_m41_fp8_set_tile_override(M41Fp8Tile tile) noexcept;

/// Thread-local RAII guard to keep Mmq::mul()'s FP16 fallback from re-entering try_dispatch_m41_fp8_gemm().
struct ScopedSuppressM41Fp8 {
    bool prev = false;
    explicit ScopedSuppressM41Fp8(bool suppress = true) noexcept;
    ~ScopedSuppressM41Fp8() noexcept;
    ScopedSuppressM41Fp8(const ScopedSuppressM41Fp8&) = delete;
    ScopedSuppressM41Fp8& operator=(const ScopedSuppressM41Fp8&) = delete;
};

/// Read-only concatenated MSL prep source (quant_block_source() + m41_prefill.metal, without STRATA_METAL_M41_NAX).
const std::string& m41_prefill_source();

/// Read-only Apple11 MSL 4.1 NAX source ("#define STRATA_METAL_M41_NAX 1\n" + m41_prefill_source()).
const std::string& m41_prefill_nax_source();

/// Closed-form tile selector for Apple11 native direct-store FP8 GEMM (group_m is always 8).
M41Fp8Choice pick_m41_fp8_tile(int m, int n, int k, int gpu_cores) noexcept;

// ---- Part A: GGML block_mxfp4 -> Apple11 planar repack & hardware F16 x MXFP4 -> F32 GEMM ----

/// CPU reference repack from GGML split-half block_mxfp4 [n_out, n_in/32] into Apple11 planar
/// lo_first adjacent-pair nibbles [n_out, n_in/2] + separate UE8M0 scale plane [n_out, n_in/32].
void repack_mxfp4_ggml_to_a11_cpu(const void* src_gguf, void* dst_data, void* dst_scales,
                                  int64_t n_in, int64_t n_out);

/// GPU repack kernel matching repack_mxfp4_ggml_to_a11_cpu bit-for-bit.
void m41_repack_mxfp4_ggml_to_planar_gpu(const void* src_ggml, void* dst_data, void* dst_scales,
                                         int64_t n_in, int64_t n_out, void* stream);

/// Direct Apple11 Metal 4.1 hardware F16 x MXFP4 -> F32 GEMM on planar data + UE8M0 scale plane.
/// force_tile: 0 = auto (32x64_sg2 for m < 128, 64x64_sg4 for m >= 128), 1 = 32x64_sg2, 2 = 64x64_sg4.
void m41_gemm_f16_mxfp4_planar(const void* a_f16, const void* b_data, const void* b_scales,
                               float* y_f32, int m, int n, int k, void* stream, int force_tile = 0);

/// Opt-in Mmq::mul hook for GGML MXFP4 (type == 39): on-the-fly repack inside DqStore + hardware MXFP4 GEMM.
bool try_dispatch_m41_mxfp4_mul(const void* w_ggml, int64_t nr, int64_t nc,
                                const void* x_f16, int64_t total, float* y_f32, void* stream);

// ---- Part B: Balanced alpha=16 1-pass FP8 E4M3FN quantizers & native FP8 x FP8 -> F32 GEMM ----

/// CPU reference IEEE/OCP E4M3FN encoder (round-to-nearest-even, saturating +-448.0, zero NaN output).
uint8_t m41_f32_to_fp8_e4m3_cpu(float x) noexcept;

/// CPU reference IEEE/OCP E4M3FN decoder.
float m41_fp8_e4m3_to_f32_cpu(uint8_t b) noexcept;

/// 1-pass GPU quantizer: F16 -> FP8 E4M3FN scaled by 1/16 (activations) or 16 (weights).
void m41_quantize_half_to_fp8_a16(const void* src_f16, void* dst_fp8, int64_t count,
                                  bool is_weight, void* stream);

/// 1-pass GPU quantizer: BF16 -> FP8 E4M3FN scaled by 1/16 (activations) or 16 (weights).
void m41_quantize_bf16_to_fp8_a16(const void* src_bf16, void* dst_fp8, int64_t count,
                                  bool is_weight, void* stream);

/// 1-pass GPU dequant-to-FP8 for supported GGML quant types (W * 16.0 -> FP8 E4M3FN).
bool m41_dq_quant_to_fp8_a16(const void* w_quant, int type, int64_t nr, int64_t nc,
                             void* dst_fp8, void* stream);

/// Direct Apple11 Metal 4.1 native direct-store FP8 x FP8 -> F32 GEMM (Swizzle-M GROUP_M=8).
void m41_gemm_fp8_direct(const void* a_fp8, const void* b_fp8, float* y_f32,
                         int m, int n, int k, void* stream);

/// Opt-in Mmq::mul hook for native FP8 prefill (skips planar-packed tensors, NVFP4, and F32).
bool try_dispatch_m41_fp8_mul(const void* w, int type, int64_t nr, int64_t nc,
                              const void* x_f16, int64_t total, float* y_f32, void* stream);

/// Opt-in mm_gemm_ex hook for F16 / F16_BF16 / BF16 native FP8 dense prefill.
bool try_dispatch_m41_fp8_gemm(const void* a, const void* b, float* y,
                               int m, int n, int k, bool is_a_bf16, bool is_b_bf16, void* stream);

}  // namespace strata::poly::metal_detail
