// metal/src/poly/qsa_a10_nvfp4_mpp.hpp - Opt-in Apple10 Metal 4 matmul2d FP16 MPP
// multi-sequence NVFP4-G16 QSA decode attention (R <= 256 via device-side descriptors).
// Feature flag defaults OFF (0); allocates 0 GPU bytes and compiles 0 pipelines on
// non-Apple10 or when disabled.
#pragma once

#include "qsa_a10.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

/// Opt-in Apple10 Metal 4 matmul2d FP16 MPP NVFP4 multi-seq QSA attend toggle
/// (STRATA_METAL_QSA_A10_NVFP4_MPP, default OFF / 0; requires Apple10 Metal4Mpp && optimize()).
bool metal_qsa_a10_nvfp4_mpp_enabled() noexcept;
void metal_qsa_a10_nvfp4_mpp_set_override(int v) noexcept;

/// Apple10 Ultra solo sparse NVFP4 QSA V4 MPP attend toggle (+0 env switches;
/// strictly apple10-ultra-96g+ under autotune && !force_m3 && metal_mtl4_enabled() &&
/// metal_qsa_a10_nvfp4_mpp_enabled() && metal_qsa_decode_v4_enabled()).
bool metal_qsa_a10_solo_nvfp4_v4_enabled() noexcept;

/// Apple10 Metal 4 NVFP4 QSA homogeneous <=4K shared-prefix SLC-hot FP16 pre-dequant +
/// calibrated split-K toggle (STRATA_METAL_QSA_NVFP4_PFX_F16: -1=auto [apple10-ultra-96g+ ON, OFF elsewhere],
/// 0=off, 1=on; requires Apple10 Metal4Mpp, !force_m3, && optimize()).
bool metal_qsa_a10_nvfp4_pfx_f16_enabled() noexcept;
void metal_qsa_a10_nvfp4_pfx_f16_set_override(int v) noexcept;

/// Pre-compile enabled NVFP4 MPP QSA pipelines (no-op when disabled; 0 GPU bytes).
void q4_qsa_a10_nvfp4_mpp_warm_pipelines();

/// Pre-warm per-stream Q_h (and optional homogeneous <=4K FP16 prefix scratch when `max_pfx_len > 0`
/// and pfx_f16 is enabled) outside Metal graph capture so `R <= 64` inline `setBytes` calls capture
/// with zero allocations. No-op (0 GPU bytes) when disabled or while `stream` is capturing.
void q4_qsa_a10_nvfp4_mpp_warm_stream(void* stream, int max_rows, int n_kv, int max_pfx_len = 0) noexcept;

/// Returns true iff `stream` already has a warmed Q_h buffer >= qsa_a10_nvfp4_mpp_qh_bytes(rows, n_kv)
/// so capture-time `q4_qsa_a10_attend_seqs_nvfp4_mpp_try(..., d_groups_override)` cannot decline for missing Q_h.
bool q4_qsa_a10_nvfp4_mpp_stream_ready(void* stream, int rows, int n_kv) noexcept;

/// Release any lazy descriptor-ring / Q_h / scratch allocations owned by `stream` (no-op when unused).
void q4_qsa_a10_nvfp4_mpp_release_stream(void* stream) noexcept;

namespace metal_detail {
struct QsaA10SeqsGroupDesc;
}  // namespace metal_detail

/// Opt-in gated host-descriptor launcher for R <= 256 multi-sequence NVFP4 QSA attend (1-seg & 2-seg CoW).
/// Automatically pairs adjacent rows from the same sequence (qt in {1, 2}) into device-half-Q TM=16 NK=32 SG=8 MPP
/// tiles with parallel sortedness validation and exact per-row fallback.
/// Uses a lazy per-stream 64-slot descriptor ring + lazy Q_h buffer (0 B when disabled) and reuses caller's part_buf
/// when it fits. When `d_groups_override != nullptr` (`n_groups_override > 0`), reads paired descriptors from that
/// caller-owned UMA device buffer (padded with `{row0=-1, qt=0}` to `n_groups_override`) so a single captured Metal 4
/// graph can serve variable waterfill group counts without rebuilding. Returns true iff launched; false to fall back.
bool q4_qsa_a10_attend_seqs_nvfp4_mpp_try(const float* q, const metal_detail::QsaA10SeqsDevDesc* h_descs,
                                          int rows, bool use_cow,
                                          const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                          const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                          float* part_buf, size_t part_floats,
                                          int dim, int n_head, int n_kv, float scale, void* stream,
                                          const metal_detail::QsaA10SeqsGroupDesc* d_groups_override = nullptr,
                                          int n_groups_override = 0);

namespace metal_detail {

/// Paired same-sequence group descriptor (48 bytes, 8-byte aligned) for device-half-Q KQT<=2 MPP kernel.
struct QsaA10SeqsGroupDesc {
    static constexpr int kMaxGroups = QsaA10SeqsDevDesc::kMaxRows;
    const void* k_data = nullptr;
    const void* v_data = nullptr;
    const void* pfx_k_data = nullptr;
    const void* pfx_v_data = nullptr;
    int32_t pfx_len = 0;
    int32_t row0 = 0;
    int32_t qt = 0;   // 1 or 2 contiguous rows sharing identical KV pointers & pfx_len
    int32_t pad = 0;
};
static_assert(sizeof(QsaA10SeqsGroupDesc) == 48, "QsaA10SeqsGroupDesc size mismatch");

/// Lazily compiles the device-half-Q TM=16 NK=32 SG=8 Metal 4 MPP NVFP4 library (0 B GPU alloc).
bool qsa_a10_nvfp4_mpp_qdev_ready() noexcept;

/// Pure env/override/tier-default check for STRATA_METAL_QSA_NVFP4_PFX_F16 (for policy tests on all Macs).
bool qsa_a10_nvfp4_pfx_f16_flag_on() noexcept;

/// Lazily compiles the 2 homogeneous-prefix FP16 pre-dequant + pipelined FP16 prefix gather Metal 4 MPP kernels (0 B GPU alloc).
bool qsa_a10_nvfp4_mpp_pfx_f16_ready() noexcept;

/// Embedded/read MSL source for qsa_a10_nvfp4_mpp_v4.metal (V4 Split-K decode attention).
const std::string& qsa_a10_nvfp4_mpp_v4_source();

/// Lazily verifies the 1-TG Metal 4 cooperative-tensor layout probe and compiles the 5 V4 decode pipelines (0 B extra VRAM).
/// Returns false (fail-closed to baseline V3) on non-Apple10, non-Metal4Mpp, FORCE_M3, or layout probe failure.
bool qsa_a10_nvfp4_mpp_v4_ready() noexcept;

/// Maximum paired group count carried inline via Metal `setBytes` (<= 4096 B, 0 host syncs, ICB-safe).
inline constexpr int kQsaMppInlineMaxGroups = 64;

/// Maximum prefix length (tokens), minimum group count, and transient FP16 scratch cap (16 MiB).
inline constexpr int kQsaNvfp4PfxF16MaxLen = 4096;
inline constexpr int kQsaNvfp4PfxF16MinGroups = 16;
inline constexpr size_t kQsaNvfp4PfxF16MaxBytes = 16ULL * 1024ULL * 1024ULL;

/// Required transient FP16 scratch bytes for [2, n_kv, align_up(pfx_len, 32), 256] half (0 if ineligible).
inline size_t qsa_a10_nvfp4_mpp_pfx_f16_bytes(int pfx_len, int n_kv) noexcept {
    if (pfx_len <= 0 || pfx_len > kQsaNvfp4PfxF16MaxLen || n_kv <= 0) return 0ULL;
    const size_t pfx_stride = size_t(((pfx_len + 31) / 32) * 32);
    const size_t bytes = 2ULL * size_t(n_kv) * pfx_stride * 256ULL * sizeof(uint16_t);
    return (bytes <= kQsaNvfp4PfxF16MaxBytes) ? bytes : 0ULL;
}

/// Pure split-count heuristic helper for unit tests (baseline vs calibrated when QSA_NVFP4_PFX_F16 is enabled).
int qsa_a10_nvfp4_mpp_pick_splits_for_test(int n_groups, int n_kv, int sel_cap,
                                           int gpu_cores, bool calibrated) noexcept;

/// Pure split-count heuristic helper for Apple10 Ultra Decode V4 (R<=16 -> s16, 17<=R<=24 -> s12, 25<=R<=32 -> s8, >32 -> calibrated).
int qsa_a10_nvfp4_mpp_pick_v4_splits_for_test(int rows, int n_groups, int n_kv, int sel_cap,
                                              int gpu_cores) noexcept;

/// Current per-stream lazy FP16 prefix scratch allocation in bytes (0 when unused/OFF/released).
size_t qsa_a10_nvfp4_mpp_stream_pfx_f16_bytes_for_test(void* stream) noexcept;

/// Current per-stream lazy V4 row_flags allocation in bytes (0 when unused/OFF/released).
size_t qsa_a10_nvfp4_mpp_stream_row_flags_bytes_for_test(void* stream) noexcept;

/// Minimum bytes needed for the caller-provided device-half Q_h staging buffer [n_kv, rows+2, 8, 256].
inline size_t qsa_a10_nvfp4_mpp_qh_bytes(int rows, int n_kv) noexcept {
    return size_t(n_kv) * size_t(rows + 2) * 8ULL * 256ULL * sizeof(uint16_t);
}

/// Minimum bytes needed for the caller-provided device uint32 row_flags staging buffer [rows] (16-byte aligned).
inline size_t qsa_a10_nvfp4_mpp_row_flags_bytes(int rows) noexcept {
    if (rows <= 0) return 0ULL;
    return (size_t(rows) * sizeof(uint32_t) + 15ULL) & ~15ULL;
}

/// Direct raw launcher for device-half-Q KQT<=2 TM=16 NK=32 SG=8 MPP NVFP4 QSA attend (ICB capture-safe).
/// `d_groups` holds `n_groups` device-mapped QsaA10SeqsGroupDesc entries covering [0, rows).
/// `q_h_buf` must be >= qsa_a10_nvfp4_mpp_qh_bytes(rows, n_kv) bytes and 16-byte aligned.
bool qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_raw(const float* q, void* q_h_buf, size_t q_h_bytes,
                                                const QsaA10SeqsGroupDesc* d_groups, int n_groups,
                                                const void* const* kv_refs, size_t n_kv_refs,
                                                int rows, bool use_cow,
                                                const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                                const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                                float* part_buf, size_t part_floats,
                                                int dim, int n_head, int n_kv, float scale, void* stream,
                                                int force_splits = 0, bool merge_v2 = true);

/// Direct raw launcher for homogeneous-prefix FP16 pre-dequant + pipelined FP16 prefix gather QSA attend (ICB capture-safe).
/// Precondition: ALL `d_groups[0..n_groups)` entries must share identical `(pfx_k_nv4, pfx_v_nv4, pfx_len)`.
/// Pre-dequants [pfx_k_nv4, pfx_v_nv4] (pfx_len <= 4096) into caller-provided `pfx_f16_buf`
/// (>= qsa_a10_nvfp4_mpp_pfx_f16_bytes(pfx_len, n_kv), 16-byte aligned), then dispatches pack_q +
/// q4_qsa_a10_attend_seqs_mpp_nvfp4_qdev_cow_f16pfx + merge.
bool qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    void* pfx_f16_buf, size_t pfx_f16_bytes,
    const void* pfx_k_nv4, const void* pfx_v_nv4, int pfx_len,
    const QsaA10SeqsGroupDesc* d_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits = 0, bool merge_v2 = true);

/// Direct raw inline-setBytes launchers (`n_groups <= kQsaMppInlineMaxGroups`, 0 descriptor ring, ICB-safe).
bool qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_inline_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    const QsaA10SeqsGroupDesc* h_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows, bool use_cow,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits = 0, bool merge_v2 = true);

bool qsa_a10_attend_seqs_dev_nvfp4_mpp_qdev_pfx_f16_inline_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    void* pfx_f16_buf, size_t pfx_f16_bytes,
    const void* pfx_k_nv4, const void* pfx_v_nv4, int pfx_len,
    const QsaA10SeqsGroupDesc* h_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits = 0, bool merge_v2 = true);

/// Direct raw launchers for Apple10 Ultra Decode V4 (device-ring and inline setBytes, ICB-safe).
/// `row_flags_buf` must be >= qsa_a10_nvfp4_mpp_row_flags_bytes(rows) bytes and 16-byte aligned;
/// all non-null KV pool pointers must be 16-byte aligned.
bool qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    void* row_flags_buf, size_t row_flags_bytes,
    const QsaA10SeqsGroupDesc* d_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows, bool use_cow,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits = 0, bool merge_v2 = true);

bool qsa_a10_attend_seqs_dev_nvfp4_mpp_v4_inline_raw(
    const float* q, void* q_h_buf, size_t q_h_bytes,
    void* row_flags_buf, size_t row_flags_bytes,
    const QsaA10SeqsGroupDesc* h_groups, int n_groups,
    const void* const* kv_refs, size_t n_kv_refs,
    int rows, bool use_cow,
    const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
    const float* qg, void* out_xh, float* out_f32, void* q8_out,
    float* part_buf, size_t part_floats,
    int dim, int n_head, int n_kv, float scale, void* stream,
    int force_splits = 0, bool merge_v2 = true);

}  // namespace metal_detail
}  // namespace strata::poly
