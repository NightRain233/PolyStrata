#pragma once
// Host-facing Metal TileQ8_0_K8 / TileQ6K_N8 / TileQ*K_N16 load-time repack & registry helpers (Metal builds only).
#include <cstddef>
#include <cstdint>

namespace strata::poly {

bool metal_fast_math_enabled() noexcept;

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

enum PlanarQ6KMode : int {
    kPlanarQ6KOff = 0,
    kPlanarQ6KMoe = 1,
    kPlanarQ6KHead = 2,
    kPlanarQ6KAll = 3,
};

enum PlanarQ8K8Mode : int {
    kPlanarQ8K8Off = 0,
    kPlanarQ8K8Hc = 1,
    kPlanarQ8K8Dense = 2,
    kPlanarQ8K8All = 3,
    kPlanarQ8K8DenseNarrow = 4,
};

bool metal_planar_q8_k8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept;
int metal_planar_q8_k8_mode() noexcept;
bool metal_planar_q8_k8_explicit_off() noexcept;
bool metal_planar_q8_k8_explicit_on() noexcept;
bool metal_planar_q8_k8_allowed(bool metal_optimize, bool has_dense_requant, bool warn = true) noexcept;
[[noreturn]] void metal_planar_q8_k8_abort_unsupported(const char* entry_point, const void* ptr) noexcept;
void repack_q8_0_to_k8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp = 1, size_t exp_stride_bytes = 0);

bool metal_planar_q6_n8_eligible(const void* ptr, int64_t n_in, int64_t n_out) noexcept;
bool metal_planar_pack_a10_available() noexcept;
bool metal_planar_q6_n8_msl_ready() noexcept;
bool metal_planar_pack_registry_active() noexcept;
void metal_planar_pack_register(const void* dev_ptr, size_t bytes, PlanarPackFormat fmt,
                                int64_t n_in, int64_t n_out);
void metal_planar_pack_register_strided(const void* dev_ptr, size_t elem_bytes, size_t stride_bytes,
                                        int64_t n_exp, PlanarPackFormat fmt,
                                        int64_t n_in, int64_t n_out);
void metal_planar_pack_unregister_range(const void* base, size_t bytes);
PlanarPackFormat metal_planar_pack_query(const void* dev_ptr) noexcept;
PlanarPackFormat metal_planar_pack_query_entry(const void* dev_ptr, int64_t* n_in_out = nullptr,
                                               int64_t* n_out_out = nullptr,
                                               const void** base_out = nullptr) noexcept;
int metal_planar_q6k_mode() noexcept;
int metal_planar_q6k_allowed(bool metal_optimize, bool all_cached, bool has_dense_requant,
                             bool is_split, bool big_ram_ok, bool moe_a10_ok, bool moe_mpp_a10_ok,
                             bool has_sme_runner, bool warn = true) noexcept;
bool metal_planar_q6_n8_ensure_f16_scratch(void* stream, size_t elems) noexcept;
[[noreturn]] void metal_planar_q6_n8_abort_unsupported(const char* entry_point, const void* ptr) noexcept;
void repack_q6_k_to_n8_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                   int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void planar_q6_n8_ids_q8_1(const void* const* table, const int32_t* ids, uint64_t offset,
                           const void* x_q8_1, size_t x_stride, int x_every,
                           float* y, size_t y_stride, int count, int ni, int no,
                           void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f16(const void* w_n8, const void* x_f16, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f32(const void* w_n8, const float* x_f32, float* y_f32,
                           int ni, int no, int rows, void* stream, bool fast_math = false);
void planar_q6_n8_gemm_f32_indexed(const void* w_n8, const int32_t* row_ids, int n_sel, int no_full,
                                   const float* x_f32, float* y_f32,
                                   int ni, int rows, void* stream, bool fast_math = false);
bool metal_q6n8_smallm_enabled() noexcept;
void metal_q6n8_smallm_set_override(int v) noexcept;
void warm_repack_pipelines();

// ---- Opt-in Apple10 Planar MoE N16 (0 B in-place TileQ4K_N16 / TileQ5K_N16 / TileQ6K_N16) ----

bool metal_planar_moe_n16_enabled() noexcept;
bool metal_planar_moe_n16_flag_on() noexcept;
void metal_planar_moe_n16_set_override(int v) noexcept;
bool metal_planar_moe_n16_eligible(const void* ptr, int ggml_type, int64_t n_in, int64_t n_out) noexcept;
bool metal_planar_moe_n16_allowed(bool metal_optimize, bool all_cached, bool has_dense_requant,
                                  bool is_split, bool big_ram_ok, bool moe_a10_ok, bool moe_mpp_a10_ok,
                                  bool has_sme_runner, bool warn = true) noexcept;
bool metal_planar_moe_n16_repack_ready(int gu_type, int d_type) noexcept;
bool metal_planar_moe_n16_needs_host_view(int ggml_type, int64_t n_in) noexcept;
[[noreturn]] void metal_planar_moe_n16_abort_unsupported(const char* entry_point, const void* ptr) noexcept;
void repack_q4_k_to_n16_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                    int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void repack_q5_k_to_n16_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                    int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void repack_q6_k_to_n16_inplace_gpu(void* dev_ptr, int64_t n_in, int64_t n_out, void* stream,
                                    int64_t n_exp = 1, size_t exp_stride_bytes = 0);
void planar_n16_ids_q8_1(int ggml_type, const void* const* table, const int32_t* ids, uint64_t offset,
                         const void* x_q8_1, size_t x_stride, int x_every,
                         float* y, size_t y_stride, int count, int ni, int no,
                         void* stream, bool fast_math = false);

// ---- Opt-in Apple10 Planar Q6_K_N16 TK=64 Target LM Head ----

bool metal_head_q6k_n16_enabled() noexcept;
bool metal_head_q6k_n16_flag_on() noexcept;
void metal_head_q6k_n16_set_override(int v) noexcept;
bool metal_head_q6k_n16_ready() noexcept;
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
bool metal_muse_planar_q4k_n16_enabled() noexcept;
bool metal_muse_planar_q4k_n16_flag_on() noexcept;
void set_muse_planar_q4k_n16_for_test(int mode) noexcept;
bool metal_muse_planar_q4k_n16_head_enabled() noexcept;
bool metal_muse_planar_q4k_n16_head_flag_on() noexcept;
void set_muse_planar_q4k_n16_head_for_test(int mode) noexcept;
bool metal_planar_q4k_n16_registry_active() noexcept;
bool metal_planar_q4k_n16_shape_eligible(int64_t n_in, int64_t n_out) noexcept;
[[noreturn]] void metal_planar_q4k_n16_abort_unsupported(const char* where, const void* w) noexcept;
void repack_q4_k_to_n16_cpu(const void* src_gguf, void* dst_n16, int64_t n_in, int64_t n_out);
void repack_q4_k_to_n16_cpu_mt(const void* src_raw, void* dst_n16, int64_t n_in, int64_t n_out);
void repack_q4_k_to_n16_inplace_cpu(void* buf, int64_t n_in, int64_t n_out);

}  // namespace strata::poly
