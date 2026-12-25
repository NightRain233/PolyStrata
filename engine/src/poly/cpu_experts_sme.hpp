// src/poly/cpu_experts_sme.hpp - Apple Silicon SME2 (Accelerate BNNS FP16) concurrent MoE prefill runner.
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#if defined(STRATA_HAS_METAL_SME)

namespace strata::poly {

/// Returns true if dequant_rows_f16() supports this GGUF quant type id (all 22 GGUF quant types + F32/F16/BF16).
bool sme_can_dequant(int quant_type) noexcept;

/// Parallel NEON dequantization of `rows` rows (each `row_bytes` bytes in `src`, `cols` weights per row) to FP16.
/// Matches half(strata::quant::dequant_row(...)) bit-for-bit across all supported quant types.
void dequant_rows_f16(int quant_type, const void* src, size_t row_bytes, __fp16* dst, int rows, int cols);

/// Returns true if built with ARM SME2 FMOPA support and running on Apple Silicon with
/// FEAT_SME, FEAT_SME2, SME_F16F32, and SVL == 64 bytes.
bool sme_fmopa_supported() noexcept;

/// Parses tri-state STRATA_POLY_SME_FMOPA: nullptr/empty/"auto" (case-insensitive) -> -1 (auto policy),
/// 1/on/true/yes -> 1, 0/off/false/no or any unrecognized value -> 0 (fail-closed to BNNS).
int parse_sme_fmopa_env(const char* raw) noexcept;

/// Parses STRATA_METAL_AUTOTUNE (noexcept, matching metal_autotune_enabled()):
/// nullptr/empty/1/on/true/yes/auto/refresh (case-insensitive) -> true;
/// 0/off/false/no or any unrecognized value -> false (fail-closed).
bool parse_sme_autotune_env(const char* raw) noexcept;

/// Parses a macOS product version prefix (e.g. "27.2.1" -> 27, "26.7.3" -> 26, "27" -> 27).
/// Fails closed to 0 on null/empty, leading whitespace/sign, non-digit characters, or out-of-range values.
int parse_macos_major_version(const char* raw) noexcept;

/// Resolves whether direct ARM SME2 FMOPA should be active for the given inputs:
/// unsupported -> false; env_tri == 0 -> false; env_tri == 1 -> true;
/// env_tri < 0 (auto) -> autotune_on && macos_major >= 27; any other value -> false.
bool resolve_sme_fmopa_enabled(int env_tri, bool supported, bool autotune_on, int macos_major) noexcept;

/// Returns the cached macOS major version from sysctlbyname("kern.osproductversion"), or 0 on error/non-Apple.
int sme_macos_major_version() noexcept;

/// Returns true if the direct ARM SME2 FMOPA (FP16 x FP16 -> FP32) matmul backend is active.
/// Honors sme_set_fmopa_override_for_test() first, then tri-state STRATA_POLY_SME_FMOPA
/// (-1=auto [unset/empty/auto], 0=off, 1=on; invalid fails closed to 0). In auto mode, enables
/// FMOPA only on macOS >= 27 when STRATA_METAL_AUTOTUNE is enabled (unset/empty/on by default;
/// invalid fails closed to off), keeping macOS < 27 default-OFF. Always requires sme_fmopa_supported().
bool sme_fmopa_enabled() noexcept;

/// Test-only runtime override for sme_fmopa_enabled(): -1 = follow env, 0 = force off, 1 = force on.
void sme_set_fmopa_override_for_test(int mode) noexcept;

struct SmeExpertJob {
    int expert_id = 0;
    const void* w_gate = nullptr;
    const void* w_up = nullptr;
    const void* w_down = nullptr;
    int gu_type = 0;
    int u_type = 0;
    int d_type = 0;
    size_t gu_row_bytes = 0;
    size_t u_row_bytes = 0;
    size_t d_row_bytes = 0;
    const int32_t* tok_rows = nullptr;
    const float* tok_weights = nullptr;
    int m_rows = 0;
    float gate_scale = 1.0f;
    float up_scale = 1.0f;
    float down_scale = 1.0f;
};

/// Optional per-stage timing breakdown (populated only when passed non-null to run_experts()).
struct SmeTimings {
    double gather_ms = 0.0;
    double dequant_ms = 0.0;
    double matmul_ms = 0.0;
    double act_ms = 0.0;
    double scatter_ms = 0.0;
};

/// Runs routed MoE experts on Apple Silicon CPU using parallel NEON dequant-to-FP16 with either cached Accelerate
/// BNNS FP16 SME2 BroadcastMatMul filters (with clean cblas_sgemm FP32 fallback) or direct ARM SME2 FMOPA when
/// sme_fmopa_enabled() is true.
class SmePrefillRunner {
public:
    SmePrefillRunner();
    ~SmePrefillRunner();
    SmePrefillRunner(const SmePrefillRunner&) = delete;
    SmePrefillRunner& operator=(const SmePrefillRunner&) = delete;

    /// Executes `n_jobs` experts and scatter-accumulates (+=) weighted outputs into `out_cpu[tok * n_embd + j]`.
    /// Caller must zero `out_cpu` before calling if starting a fresh sum.
    void run_experts(const SmeExpertJob* jobs, int n_jobs,
                     const float* xn_host, int n_tokens,
                     int n_embd, int n_ff,
                     float limit, bool gelu, float situ_beta, float situ_lb,
                     float* out_cpu,
                     bool force_fp32 = false,
                     SmeTimings* timings = nullptr);

    /// Same as run_experts(), reading pre-quantized FP16 activations `xn_host_f16[tok * n_embd]` directly
    /// (zero FP32->FP16 conversion on the FP16 BNNS path; NEON FP16->FP32 conversion on the FP32 fallback path).
    void run_experts_f16(const SmeExpertJob* jobs, int n_jobs,
                         const __fp16* xn_host_f16, int n_tokens,
                         int n_embd, int n_ff,
                         float limit, bool gelu, float situ_beta, float situ_lb,
                         float* out_cpu,
                         bool force_fp32 = false,
                         SmeTimings* timings = nullptr);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace strata::poly

#endif  // defined(STRATA_HAS_METAL_SME)
