#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::kernels {
struct NativeMmvqMany;
struct MmvqSlots;
}

namespace strata::poly {

/// Returns true iff STRATA_METAL_FAST_MATH=1 is set (default 0, opt-in).
/// Strictly allowlisted to pure linear GEMV kernels; never used for norms, activations, softmax, or GDN.
bool metal_fast_math_enabled() noexcept;

// ---- 16B-Aligned Planar TileQ8_0_K8, TileQ6K_N8 & TileQ*K_N16 Repack Library (0 Extra Bytes) ----

enum class PlanarPackFormat : uint8_t {
    None = 0,
    Q8_0_K8 = 2,
    Q6_K_N8 = 3,
    Q4_K_N16 = 4,
    Q5_K_N16 = 5,
    Q6_K_N16 = 6,
};

inline bool is_planar_moe_n16_format(PlanarPackFormat fmt) noexcept {
    return fmt == PlanarPackFormat::Q4_K_N16 ||
           fmt == PlanarPackFormat::Q5_K_N16 ||
           fmt == PlanarPackFormat::Q6_K_N16;
}

/// Alignment (16B) and shape (n_in >= 256, n_in % 256 == 0, n_out >= 1) eligibility checks.
bool metal_planar_q8_k8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept;
bool metal_planar_q6_n8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept;

/// Returns true iff Apple10 MPP matmul2d<16, 16, 32> COOP_K4 planar kernels are supported on this GPU.
bool metal_planar_pack_a10_available() noexcept;

/// Lazy probe verifying pure-MSL TileQ6K_N8 repack + GEMV pipelines compile in poly_repack_q8.
/// Fail-closed (returns false on compilation failure); 0 compile overhead when TileQ6K_N8 is off.
bool metal_planar_q6_n8_msl_ready() noexcept;

/// Extended thread-safe planar format registry (lock-free atomic fast path when empty).
bool metal_planar_pack_registry_active() noexcept;
void metal_planar_pack_register(const void* dev_ptr, size_t bytes, PlanarPackFormat fmt,
                                int64_t n_in, int64_t n_out);
/// Register a strided expert matrix range [dev_ptr, dev_ptr + (n_exp - 1) * stride_bytes + elem_bytes)
/// as a single registry entry so intervening gate/up matrices never false-match.
void metal_planar_pack_register_strided(const void* dev_ptr, size_t elem_bytes, size_t stride_bytes,
                                        int64_t n_exp, PlanarPackFormat fmt,
                                        int64_t n_in, int64_t n_out);
void metal_planar_pack_unregister_range(const void* base, size_t bytes);
void metal_planar_pack_clear_registry();
PlanarPackFormat metal_planar_pack_query(const void* dev_ptr) noexcept;
PlanarPackFormat metal_planar_pack_query_entry(const void* dev_ptr, int64_t* n_in_out = nullptr,
                                               int64_t* n_out_out = nullptr,
                                               const void** base_out = nullptr) noexcept;

// ---- Line 25: STRATA_METAL_PLANAR_Q8_K8 (0-VRAM In-Place TileQ8_0_K8 for GR & Dense) ----

enum PlanarQ8K8Mode : int {
    kPlanarQ8K8Off = 0,
    kPlanarQ8K8Hc = 1,
    kPlanarQ8K8Dense = 2,
    kPlanarQ8K8All = 3,
    kPlanarQ8K8DenseNarrow = 4,
};

/// Parse STRATA_METAL_PLANAR_Q8_K8: unset/"0"/"off"/"false"/"no"/invalid -> 0, "hc" -> 1, "dense" -> 2, "1"/"all" -> 3, "dense_narrow"/"narrow" -> 4.
int metal_planar_q8_k8_mode() noexcept;

/// Returns true iff STRATA_METAL_PLANAR_Q8_K8 is explicitly set to a falsy/off value (e.g. "0"/"off"/"false"/"no"),
/// disabling all TileQ8_0_K8 repacking including hc_* GR weights.
bool metal_planar_q8_k8_explicit_off() noexcept;

/// Returns true iff STRATA_METAL_PLANAR_Q8_K8 is explicitly set in the environment to a non-off value
/// (mode != kPlanarQ8K8Off), independent of hardware tier defaults.
bool metal_planar_q8_k8_explicit_on() noexcept;

/// Load-time mutual exclusion guard for TileQ8_0_K8 environment compatibility
/// (checks !metal_optimize and has_dense_requant, independent of STRATA_METAL_PLANAR_Q8_K8 mode).
bool metal_planar_q8_k8_env_allowed(bool metal_optimize, bool has_dense_requant, bool warn = true) noexcept;

/// Load-time mutual exclusion guard for STRATA_METAL_PLANAR_Q8_K8.
bool metal_planar_q8_k8_allowed(bool metal_optimize, bool has_dense_requant, bool warn = true) noexcept;

/// Hard abort invoked when any non-planar-aware dispatch entry receives a registered TileQ8_0_K8 tensor.
[[noreturn]] void metal_planar_q8_k8_abort_unsupported(const char* entry_point, const void* ptr) noexcept;

inline void metal_planar_q8_k8_guard(const char* entry_point, int ggml_type, const void* ptr) noexcept {
    if (__builtin_expect(ggml_type == 8 && ptr != nullptr && metal_planar_pack_registry_active(), 0)) {
        if (metal_planar_pack_query(ptr) == PlanarPackFormat::Q8_0_K8) {
            metal_planar_q8_k8_abort_unsupported(entry_point, ptr);
        }
    }
}

/// Coalesced Q8_1-input GEMV kernels for TileQ8_0_K8 (fast_math=false; chunks rows > 8 by 8).
void planar_q8_k8_mmvq(const void* w_k8, const void* x_q8_1, float* y, int ni, int no, int rows, void* stream);
void planar_q8_k8_mmvq_many(const kernels::NativeMmvqMany& m, int ni, int rows, void* stream);

// ---- Hardcore 2 Planar MVP Step P1: STRATA_METAL_PLANAR_Q6K (0-VRAM In-Place TileQ6K_N8) ----

enum PlanarQ6KMode : int {
    kPlanarQ6KOff = 0,
    kPlanarQ6KMoe = 1,
    kPlanarQ6KHead = 2,
    kPlanarQ6KAll = 3,
};

/// Parse STRATA_METAL_PLANAR_Q6K: unset/"0"/invalid -> 0, "moe" -> 1, "head" -> 2, "1"/"all" -> 3.
int metal_planar_q6k_mode() noexcept;

/// Opt-in gate (STRATA_METAL_PLANAR_Q6K_TM32_FT1, default false):
/// Dispatches full-tile overlap TM32 TileQ6K_N8 kernel for non-indexed planar Q6_K rows 17..32
/// when no >= 16, (no & 3) == 0, and y_f32 is 16B aligned.
bool metal_planar_q6k_tm32_ft1_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_PLANAR_Q6K_TM32_FT1 (-1 = env default, 0 = off, 1 = on).
void metal_planar_q6k_tm32_ft1_set_override(int v) noexcept;

/// Tier-aware opt-in gate (STRATA_METAL_Q6N8_WIDE_HEAD; default ON on apple10-ultra-96g+ under
/// STRATA_METAL_AUTOTUNE=1, OFF on all other tiers):
/// Dispatches wide-N (TN=32) cooperative row-major [rows, no] TileQ6K_N8 kernels for non-indexed
/// planar Q6_K rows 33..64 (when r64/r256 enabled) and rows 65..128 (when r256 enabled).
bool metal_q6n8_wide_head_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_Q6N8_WIDE_HEAD (-1 = env default, 0 = off, 1 = on).
void metal_q6n8_wide_head_set_override(int v) noexcept;

/// Tier-aware opt-in gate (STRATA_METAL_Q6N8_WIDE_HEAD_R256; default ON on apple10-ultra-96g+ under
/// STRATA_METAL_AUTOTUNE=1, OFF on all other tiers; requires metal_q6n8_wide_head_enabled()):
/// splits non-indexed planar Q6_K rows in [129, 256] (when r256 enabled) into [0, 128) + [128, rows)
/// so both chunks use wide-N sm128/wt64 kernels.
bool metal_q6n8_wide_head_r256_enabled() noexcept;

/// Test-only runtime override for STRATA_METAL_Q6N8_WIDE_HEAD_R256 (-1 = env default, 0 = off, 1 = on).
void metal_q6n8_wide_head_r256_set_override(int v) noexcept;

/// Tier-aware gate for Apple10 TileQ6K_N8 small-M (M=1..8, sk==1) fast path:
/// default ON strictly on apple10-64g+ non-Muse under STRATA_METAL_AUTOTUNE && !STRATA_METAL_FORCE_M3.
/// Returns false whenever !metal_planar_pack_a10_available() or metal_force_m3_enabled().
bool metal_q6n8_smallm_enabled() noexcept;

/// Test-only runtime override for Apple10 TileQ6K_N8 small-M fast path (-1 = tier default, 0 = off, 1 = on).
void metal_q6n8_smallm_set_override(int v) noexcept;

/// Pre-compile enabled repack fast-path pipelines (zero compile cost when disabled).
void warm_repack_pipelines();

/// Load-time gating & mutual exclusion for STRATA_METAL_PLANAR_Q6K.
/// Intentionally allows opt_.metal_balanced when big_ram_ok (metal_small_ram_cap() == SIZE_MAX);
/// shrink_cache() and D2H copies guard planar_q6_n8 layers directly.
int metal_planar_q6k_allowed(bool metal_optimize, bool all_cached, bool has_dense_requant,
                             bool is_split, bool big_ram_ok, bool moe_a10_ok, bool moe_mpp_a10_ok,
                             bool has_sme_runner, bool warn = true) noexcept;

/// Hard abort invoked when any non-planar-aware dispatch entry receives a registered TileQ6K_N8 tensor.
[[noreturn]] void metal_planar_q6_n8_abort_unsupported(const char* entry_point, const void* ptr) noexcept;

inline void metal_planar_q6_n8_guard(const char* entry_point, int ggml_type, const void* ptr) noexcept {
    if (__builtin_expect(ggml_type == 14 && ptr != nullptr && metal_planar_pack_registry_active(), 0)) {
        if (metal_planar_pack_query(ptr) == PlanarPackFormat::Q6_K_N8) {
            metal_planar_q6_n8_abort_unsupported(entry_point, ptr);
        }
    }
}

/// Hard abort if a device slot pointer table (e.g. d_slots_ + il * n_expert_) points to a registered
/// TileQ6K_N8 down matrix at `table[0] + offset`. No-op when registry is inactive or type != 14.
void metal_planar_q6_n8_guard_table(const char* entry_point, int ggml_type,
                                    const void* const* table_dev, uint64_t offset,
                                    int n_entries = 1, const int32_t* ids_dev = nullptr) noexcept;

// ---- STRATA_METAL_PLANAR_MOE_N16 (0 B In-Place TileQ4K_N16 / TileQ5K_N16 / TileQ6K_N16 Routed MoE) ----

/// Default-ON (=1) on verified Layer 2 apple10-64g+ (under STRATA_METAL_AUTOTUNE + Metal4Mpp + !FORCE_M3);
/// opt-in (=1) on other Apple10 tiers; =2/midbatch opt-in on apple10-ultra-96g+; strictly OFF elsewhere.
bool metal_planar_moe_n16_enabled() noexcept;

/// Parse effective STRATA_METAL_PLANAR_MOE_N16 mode (override > explicit env > tier default):
///   0 = off (explicit 0/off/false/no/unrecognized, or unset on non-apple10-64g+ / FORCE_M3 / !Metal4Mpp)
///   1 = planar N16 routed MoE (explicit 1/on/true/yes, or unset default-ON on apple10-64g+)
///   2 = planar N16 + Apple10 Ultra mid-batch ICB DN R=12..31, Hybrid R=32..64, Dense R=33..48 (explicit 2/midbatch)
int metal_planar_moe_n16_mode() noexcept;

/// Effective flag check for STRATA_METAL_PLANAR_MOE_N16 >= 1 (override > env > tier default).
bool metal_planar_moe_n16_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_PLANAR_MOE_N16 >= 2 ("2"/"midbatch").
bool metal_planar_moe_n16_midbatch_flag_on() noexcept;

/// Test-only runtime override for STRATA_METAL_PLANAR_MOE_N16
/// (-1 = env default, 0 = off, 1 = planar N16, 2 = planar N16 + mid-batch).
void metal_planar_moe_n16_set_override(int v) noexcept;

// ---- STRATA_METAL_HEAD_Q6K_N16 (0 B In-Place TileQ6K_N16 TK=64 Target LM Head) ----

/// Opt-in Default-OFF switch (STRATA_METAL_HEAD_Q6K_N16=1).
/// Strictly requires Apple10 + Metal 4 MPP backend + !metal_force_m3_enabled() +
/// (metal_planar_q6k_mode() & kPlanarQ6KHead) != 0 (so STRATA_METAL_AUTOTUNE=0 cleanly disables it).
bool metal_head_q6k_n16_enabled() noexcept;

/// Pure env/override check for STRATA_METAL_HEAD_Q6K_N16 (for policy tests on all Macs).
bool metal_head_q6k_n16_flag_on() noexcept;

/// Test-only runtime override for STRATA_METAL_HEAD_Q6K_N16 (-1 = env default, 0 = off, 1 = on).
void metal_head_q6k_n16_set_override(int v) noexcept;

/// Lazy probe verifying pure-MSL Q6_K_N16 repack + Apple10 Q6_K_N16 LM head pipelines compile.
/// Fail-closed (returns false on compilation failure); 0 compile overhead when OFF.
bool metal_head_q6k_n16_ready() noexcept;

/// Alignment (16B), ggml_type in {12, 13, 14}, and shape (n_in >= 256, n_in % 256 == 0, n_out >= 16, n_out % 16 == 0).
bool metal_planar_moe_n16_eligible(const void* ptr, int ggml_type, int64_t n_in, int64_t n_out) noexcept;

/// Load-time gating & mutual exclusion for STRATA_METAL_PLANAR_MOE_N16.
bool metal_planar_moe_n16_allowed(bool metal_optimize, bool all_cached, bool has_dense_requant,
                                  bool is_split, bool big_ram_ok, bool moe_a10_ok, bool moe_mpp_a10_ok,
                                  bool has_sme_runner, bool warn = true) noexcept;

/// Pre-compile and validate all pure-MSL Tile*K_N16 repack + Q8_1 fallback pipelines for (gu_type, d_type).
bool metal_planar_moe_n16_repack_ready(int gu_type, int d_type) noexcept;

/// True when GPU in-place repack for (ggml_type, n_in) exceeds 32 KiB TGSM and requires host_view CPU fallback.
bool metal_planar_moe_n16_needs_host_view(int ggml_type, int64_t n_in) noexcept;

/// Expected PlanarPackFormat for a ggml_type in {12, 13, 14} (PlanarPackFormat::None otherwise).
inline PlanarPackFormat planar_moe_n16_expected_format(int ggml_type) noexcept {
    if (ggml_type == 12) return PlanarPackFormat::Q4_K_N16;
    if (ggml_type == 13) return PlanarPackFormat::Q5_K_N16;
    if (ggml_type == 14) return PlanarPackFormat::Q6_K_N16;
    return PlanarPackFormat::None;
}

/// Hard abort invoked when any non-planar-aware dispatch entry receives a registered Tile*K_N16 tensor.
[[noreturn]] void metal_planar_moe_n16_abort_unsupported(const char* entry_point, const void* ptr) noexcept;

inline void metal_planar_moe_n16_guard(const char* entry_point, int ggml_type, const void* ptr) noexcept {
    if (__builtin_expect((ggml_type == 12 || ggml_type == 13 || ggml_type == 14) &&
                         ptr != nullptr && metal_planar_pack_registry_active(), 0)) {
        if (is_planar_moe_n16_format(metal_planar_pack_query(ptr))) {
            metal_planar_moe_n16_abort_unsupported(entry_point, ptr);
        }
    }
}

/// Hard abort if a device slot pointer table points to a registered Tile*K_N16 matrix at `table[i] + offset`.
void metal_planar_moe_n16_guard_table(const char* entry_point, int ggml_type,
                                      const void* const* table_dev, uint64_t offset,
                                      int n_entries = 1, const int32_t* ids_dev = nullptr) noexcept;

/// Non-aborting inspection helper for Mmq::mul_at / moe_i8: scans `at_dev` (offsets relative to `w_base`, or raw
/// 64-bit device pointers when `w_base == nullptr` on segmented slabs) and returns the first offending planar pointer.
const void* metal_planar_moe_n16_find_in_at(const void* w_base, const int64_t* at_dev,
                                            int n_entries, bool check_q6_n8 = false) noexcept;

/// Hard abort if `at_dev` (with optional `w_base`) references any registered Tile*K_N16 (or Q6_K_N8 for type 14).
void metal_planar_moe_n16_guard_at(const char* entry_point, int ggml_type,
                                   const void* w_base, const int64_t* at_dev,
                                   int n_entries) noexcept;

/// Pure-MSL Tile*K_N16 routed MoE GEMV reading Q8_1 activations (native_mmvq_ids fallback for Q4_K/Q5_K/Q6_K).
void planar_n16_ids_q8_1(int ggml_type, const void* const* table, const int32_t* ids, uint64_t offset,
                         const void* x_q8_1, size_t x_stride, int x_every,
                         float* y, size_t y_stride, int count, int ni, int no,
                         void* stream, bool fast_math = false);

/// Pure-MSL Tile*K_N16 direct Q8_1 GEMV (native_mmvq fallback for Q4_K/Q5_K/Q6_K, no % 16 == 0).
void planar_n16_mmvq(int ggml_type, const void* w_n16, const void* x_q8_1, float* y,
                     int ni, int no, int n_rows, void* stream, bool fast_math = false);

/// Pure-MSL Tile*K_N16 multi-slot Q8_1 GEMV (native_mmvq_slots fallback, count=1..8, no % 16 == 0).
void planar_n16_mmvq_slots(int ggml_type, const kernels::MmvqSlots& a, int count, int ni, int no,
                           void* stream, bool fast_math = false);

/// Pre-allocate per-stream FP16 activation scratch for planar_q6_n8_gemm_f32[_indexed] before graph capture.
/// Returns false (no throw) if the stream is capturing or allocation fails. Never called when head repack is off.
bool metal_planar_q6_n8_ensure_f16_scratch(void* stream, size_t elems) noexcept;

/// Pure-MSL TileQ6K_N8 routed MoE down GEMV reading Q8_1 activations (M=1..3 / fallback for native_mmvq_ids).
void planar_q6_n8_ids_q8_1(const void* const* table, const int32_t* ids, uint64_t offset,
                           const void* x_q8_1, size_t x_stride, int x_every,
                           float* y, size_t y_stride, int count, int ni, int no,
                           void* stream, bool fast_math = false);

/// Pure-MSL TileQ6K_N8 GEMV reading Q8_1 activations (for native_mmvq / rows >= 1 fallback).
void planar_q6_n8_mmvq(const void* w_n8, const void* x_q8_1, float* y, int ni, int no, int rows,
                       void* stream, bool fast_math = false);

/// Pure-MSL TileQ6K_N8 multi-slot GEMV reading Q8_1 activations (count=1..8 independent slots in one dispatch).
void planar_q6_n8_mmvq_slots(const kernels::MmvqSlots& a, int count, int ni, int no,
                             void* stream, bool fast_math = false);

/// Convenience FP32-input wrappers (convert small 1..32 row activations to FP16, then dispatch
/// planar_q6_n8_gemm_f16[_indexed]). Reuses metal_dense_a10_to_half when available, else tiny stream ring.
void planar_q6_n8_gemm_f32(const void* w_n8, const float* x_f32, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f32_indexed(const void* w_n8, const int32_t* row_ids, int n_sel, int no_full,
                                   const float* x_f32, float* y_f32,
                                   int ni, int rows, void* stream, bool fast_math = false);

/// Apple10 Metal 4 TileQ6K_N16 TK=64 LM head GEMM (FP16 and FP32 convenience wrappers; chunks rows > 32 by 32).
void planar_q6_n16_gemm_f16(const void* w_n16, const void* x_f16, float* y_f32,
                            int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n16_gemm_f16_indexed(const void* w_n16, const int32_t* row_ids, int n_sel, int no_full,
                                    const void* x_f16, float* y_f32,
                                    int ni, int rows, void* stream, bool fast_math = false);
void planar_q6_n16_gemm_f32(const void* w_n16, const float* x_f32, float* y_f32,
                            int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n16_gemm_f32_indexed(const void* w_n16, const int32_t* row_ids, int n_sel, int no_full,
                                    const float* x_f32, float* y_f32,
                                    int ni, int rows, void* stream, bool fast_math = false);

// ---- Apple10 MuseGlimmer 0-VRAM Planar Q4_K N=16 (TileQ4K_N16) ----

constexpr int64_t kPlanarQ4kN16MaxNi = 32768;

/// Apple10 MuseGlimmer 0-VRAM TileQ4K_N16 weight repack gate (tier default or test override;
/// default ON strictly for MuseGlimmer on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE).
bool metal_muse_planar_q4k_n16_enabled() noexcept;
/// Pure tier/override flag resolver for muse_planar_q4k_n16 (never probes pipelines).
bool metal_muse_planar_q4k_n16_flag_on() noexcept;
/// Test-only runtime override for muse_planar_q4k_n16 (-1 = tier default, 0 = off, 1 = on).
void set_muse_planar_q4k_n16_for_test(int mode) noexcept;
/// Apple10 MuseGlimmer 0-VRAM TileQ4K_N16 non-tied output.weight head repack gate
/// (tier default or test override; requires metal_muse_planar_q4k_n16_enabled()).
bool metal_muse_planar_q4k_n16_head_enabled() noexcept;
/// Pure tier/override flag resolver for muse_planar_q4k_n16_head (never probes pipelines).
bool metal_muse_planar_q4k_n16_head_flag_on() noexcept;
/// Test-only runtime override for muse_planar_q4k_n16_head (-1 = tier default, 0 = off, 1 = on).
void set_muse_planar_q4k_n16_head_for_test(int mode) noexcept;
/// Fast lock-free atomic check: true iff at least one TileQ4K_N16 tensor is registered.
bool metal_planar_q4k_n16_registry_active() noexcept;
/// Shape eligibility check for TileQ4K_N16: n_in in [256, 32768] (multiple of 256),
/// n_out in [16, INT_MAX / 2] (multiple of 16, preventing 2*n_out overflow in fused gate+up).
bool metal_planar_q4k_n16_shape_eligible(int64_t n_in, int64_t n_out) noexcept;
/// Hard abort invoked when any non-planar-aware dispatch entry receives a registered TileQ4K_N16 tensor.
[[noreturn]] void metal_planar_q4k_n16_abort_unsupported(const char* where, const void* w) noexcept;

inline void metal_planar_q4k_n16_guard(const char* entry_point, int ggml_type, const void* ptr) noexcept {
    if (__builtin_expect(ggml_type == 12 && ptr != nullptr && metal_planar_pack_registry_active(), 0)) {
        if (metal_planar_pack_query(ptr) == PlanarPackFormat::Q4_K_N16) {
            metal_planar_q4k_n16_abort_unsupported(entry_point, ptr);
        }
    }
}

/// CPU streaming repacks (0 extra bytes, bit-exact with GPU in-place repacks).
void repack_q8_0_to_k8_cpu(const void* src_gguf, void* dst_k8, int64_t n_in, int64_t n_out);
void repack_q8_0_to_k8_inplace_cpu(void* buf, int64_t n_in, int64_t n_out);
void repack_q6_k_to_n8_cpu(const void* src_gguf, void* dst_n8, int64_t n_in, int64_t n_out);
void repack_q6_k_to_n8_inplace_cpu(void* buf, int64_t n_in, int64_t n_out);
void repack_q4_k_to_n16_cpu(const void* src_gguf, void* dst_n16, int64_t n_in, int64_t n_out);
void repack_q4_k_to_n16_cpu_mt(const void* src_raw, void* dst_n16, int64_t n_in, int64_t n_out);
void repack_q4_k_to_n16_inplace_cpu(void* buf, int64_t n_in, int64_t n_out);
void repack_q5_k_to_n16_cpu(const void* src_gguf, void* dst_n16, int64_t n_in, int64_t n_out);
void repack_q5_k_to_n16_inplace_cpu(void* buf, int64_t n_in, int64_t n_out);
void repack_q6_k_to_n16_cpu(const void* src_gguf, void* dst_n16, int64_t n_in, int64_t n_out);
void repack_q6_k_to_n16_inplace_cpu(void* buf, int64_t n_in, int64_t n_out);

/// GPU in-place repacks (0 B extra VRAM; supports 2D and 3D strided expert tensors).
/// Requires 16B-aligned `dev_ptr` and (when n_exp > 1 or non-zero) 16B-aligned `exp_stride_bytes`.
/// When stripe TGSM exceeds 32 KiB, synchronizes `stream` and falls back to CPU in-place repack.
void repack_q8_0_to_k8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void repack_q6_k_to_n8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void repack_q4_k_to_n16_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                    int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void repack_q5_k_to_n16_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                    int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void repack_q6_k_to_n16_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                    int64_t n_exp = 1, size_t exp_stride_bytes = 0);

/// 128-bit coalesced FP16 dequantization of TileQ8_0_K8 and TileQ6K_N8 [nr, nc] -> FP16 [nr, nc].
void planar_q8_k8_dq_to_f16(const void* w_k8, void* dst_f16, int64_t nr, int64_t nc, void* stream);
void planar_q6_n8_dq_to_f16(const void* w_n8, void* dst_f16, int64_t nr, int64_t nc, void* stream);

/// Planar FP16-input GEMV (M=1, all Macs) & Apple10 matmul2d<16, 16, 32> GEMM (M=2..16; M1-M4 fallback).
void planar_q8_k8_gemm_f16(const void* w_k8, const void* x_f16, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f16(const void* w_n8, const void* x_f16, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f16_indexed(const void* w_n8, const int32_t* row_ids, int n_sel, int no_full,
                                   const void* x_f16, float* y_f32,
                                   int ni, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_moe_gemm_f16(const void* w_n8_3d, size_t exp_stride_bytes,
                               const int32_t* expert_ids, int n_active,
                               const void* x_f16, float* y_f32,
                               int ni, int no, int rows, void* stream,
                               bool fast_math = false, bool x_per_expert = true);

/// Apples-to-apples raw GGML baselines (identical tile, grid, Split-K, and SIMD structure).
void raw_ggml_q8_0_gemm_f16_ref(const void* w_ggml, const void* x_f16, float* y_f32,
                                int ni, int no, int rows, void* stream, bool fast_math = false);
void raw_ggml_q6_k_gemm_f16_ref(const void* w_ggml, const void* x_f16, float* y_f32,
                                int ni, int no, int rows, void* stream, bool fast_math = false);
void raw_ggml_q6_k_moe_gemm_f16_ref(const void* w_ggml_3d, size_t exp_stride_bytes,
                                    const int32_t* expert_ids, int n_active,
                                    const void* x_f16, float* y_f32,
                                    int ni, int no, int rows, void* stream,
                                    bool fast_math = false, bool x_per_expert = true);

namespace metal_detail {
/// Pure env/override check for STRATA_METAL_PLANAR_Q6K_TM32_FT1 (for policy tests on all Macs).
bool planar_q6k_tm32_ft1_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_Q6N8_WIDE_HEAD (for policy tests on all Macs).
bool q6n8_wide_head_flag_on() noexcept;

/// Pure env/override check for STRATA_METAL_Q6N8_WIDE_HEAD_R256 (for policy tests on all Macs).
bool q6n8_wide_head_r256_flag_on() noexcept;

/// Pure tier/override policy check for Apple10 TileQ6K_N8 small-M fast path (for synthetic MetalHwTopo tests).
bool q6n8_smallm_flag_on() noexcept;

/// Compile-only verification of all Apple10 MPP matmul2d planar pipelines (Safe + Fast).
/// Used by unit tests on macOS 26+ (including non-Apple10 M1-M4); never called on production paths.
bool verify_planar_pack_a10_pipelines_compile(std::string* err_out = nullptr);

/// Test/bench-only M=1 kernel selector for planar_q6_n16_gemm_f16 (0 = default auto, 1 = m1_k2, 2 = m1_k4, 3 = gemm_k4).
void planar_q6_n16_m1_mode_set_override(int mode) noexcept;

/// Source for poly_repack_q6k_n8_smallm (Apple10 TileQ6K_N8 M=1..8 fast path).
const std::string& repack_q6k_n8_smallm_source();

/// Monotonic counter of poly_repack_q6k_n8_smallm dispatches (for unit tests).
uint64_t q6n8_smallm_dispatch_count_for_test() noexcept;

/// Direct test entry for poly_repack_q6k_n8_smallm kernels (rows in 1..8, no >= 1, ni >= 256, ni % 256 == 0).
/// force_k_sg: 0 = auto (m1/m2 SIMT, 3..4 or nb<4 tm8_k2, 5..8 & nb>=4 tm8_k4), 2 = tm8_k2, 4 = tm8_k4.
bool planar_q6_n8_smallm_raw(const void* w_n8, const void* x_f16, float* y_f32,
                             int ni, int no, int rows, void* stream, int force_k_sg = 0);
}  // namespace metal_detail

}  // namespace strata::poly
