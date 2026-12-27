// metal/src/poly/qsa_a10_q8_mpp.hpp - Opt-in Apple10 Metal 4 matmul2d FP16 MPP
// multi-sequence Q8_0 QSA decode attention (R <= 512 via device-side descriptors).
// Feature flag defaults OFF (0); allocates 0 GPU bytes and compiles 0 pipelines on
// non-Apple10 or when disabled.
#pragma once

#include "qsa_a10.hpp"

#include <cstddef>
#include <cstdint>
#include <string>

namespace strata::poly {

namespace metal_detail {
struct QsaA10Q8SeqsDevDesc;
}  // namespace metal_detail

/// Tier-aware Apple10 Metal 4 matmul2d FP16 MPP Q8_0 multi-seq QSA attend toggle
/// (STRATA_METAL_QSA_A10_Q8_MPP; default ON on apple10-ultra-96g+ under STRATA_METAL_AUTOTUNE=1,
/// OFF on all other tiers; requires Apple10 Metal4Mpp && optimize()).
bool metal_qsa_a10_q8_mpp_enabled() noexcept;
void metal_qsa_a10_q8_mpp_set_override(int v) noexcept;

/// Pre-compile enabled Q8_0 MPP QSA pipelines (no-op when disabled; 0 GPU bytes).
void q4_qsa_a10_q8_mpp_warm_pipelines();

/// Release any lazy descriptor-ring / Q_h / scratch allocations owned by `stream` (no-op when unused).
void q4_qsa_a10_q8_mpp_release_stream(void* stream) noexcept;

/// Opt-in gated host-descriptor launcher for R <= 512 multi-sequence Q8_0 QSA attend (1-seg & 2-seg CoW).
/// Automatically pairs adjacent rows from the same sequence (qt in {1, 2}) into device-half-Q TM=16 NK=32 SG=8 MPP
/// tiles with parallel sortedness validation and exact per-row fallback.
/// Uses a lazy per-stream 64-slot descriptor ring + lazy Q_h buffer (0 B when disabled) and reuses caller's part_buf
/// when it fits. Returns true iff launched; false to fall back safely to existing paths.
bool q4_qsa_a10_attend_seqs_q8_mpp_try(const float* q, const metal_detail::QsaA10Q8SeqsDevDesc* h_descs,
                                       int rows, bool use_cow,
                                       const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                       const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                       float* part_buf, size_t part_floats,
                                       int dim, int n_head, int n_kv, float scale, void* stream);

namespace metal_detail {

/// Per-row device-side Q8_0 1-seg / 2-seg CoW descriptor (72 bytes, 8-byte aligned).
/// Supports up to kMaxRows = 512 rows in a single Metal dispatch (eliminating Q4MetalKvSeqs::kMax = 32 chunking).
struct QsaA10Q8SeqsDevDesc {
    static constexpr int kMaxRows = 512;
    const void* k_data = nullptr;
    const void* k_scales = nullptr;
    const void* v_data = nullptr;
    const void* v_scales = nullptr;
    const void* pfx_k_data = nullptr;
    const void* pfx_k_scales = nullptr;
    const void* pfx_v_data = nullptr;
    const void* pfx_v_scales = nullptr;
    int32_t pfx_len = 0;
    int32_t pad = 0;
};
static_assert(sizeof(QsaA10Q8SeqsDevDesc) == 72, "QsaA10Q8SeqsDevDesc size mismatch");

/// Paired same-sequence group descriptor (80 bytes, 8-byte aligned) for device-half-Q KQT<=2 Q8_0 MPP kernel.
struct QsaA10Q8SeqsGroupDesc {
    static constexpr int kMaxGroups = QsaA10Q8SeqsDevDesc::kMaxRows;
    const void* k_data = nullptr;
    const void* k_scales = nullptr;
    const void* v_data = nullptr;
    const void* v_scales = nullptr;
    const void* pfx_k_data = nullptr;
    const void* pfx_k_scales = nullptr;
    const void* pfx_v_data = nullptr;
    const void* pfx_v_scales = nullptr;
    int32_t pfx_len = 0;
    int32_t row0 = 0;
    int32_t qt = 0;   // 1 or 2 contiguous rows sharing identical KV pointers & pfx_len
    int32_t pad = 0;
};
static_assert(sizeof(QsaA10Q8SeqsGroupDesc) == 80, "QsaA10Q8SeqsGroupDesc size mismatch");

/// Read MSL source for qsa_a10_q8_mpp.metal (for runtime dispatch and compile-checks).
const std::string& qsa_a10_q8_mpp_source();

/// Pure env/override/tier-default check for STRATA_METAL_QSA_A10_Q8_MPP (for policy tests on all Macs).
bool qsa_a10_q8_mpp_flag_on() noexcept;

/// Lazily compiles the device-half-Q TM=16 NK=32 SG=8 Metal 4 MPP Q8_0 library (0 B GPU alloc).
bool qsa_a10_q8_mpp_qdev_ready() noexcept;

/// Minimum bytes needed for the caller-provided device-half Q_h staging buffer [n_kv, rows+2, 8, 256].
inline size_t qsa_a10_q8_mpp_qh_bytes(int rows, int n_kv) noexcept {
    return size_t(n_kv) * size_t(rows + 2) * 8ULL * 256ULL * sizeof(uint16_t);
}

/// Direct raw launcher for device-half-Q KQT<=2 TM=16 NK=32 SG=8 MPP Q8_0 QSA attend (ICB capture-safe).
/// `d_groups` holds `n_groups` device-mapped QsaA10Q8SeqsGroupDesc entries covering [0, rows).
/// `q_h_buf` must be >= qsa_a10_q8_mpp_qh_bytes(rows, n_kv) bytes and 16-byte aligned.
bool qsa_a10_attend_seqs_dev_q8_mpp_qdev_raw(const float* q, void* q_h_buf, size_t q_h_bytes,
                                             const QsaA10Q8SeqsGroupDesc* d_groups, int n_groups,
                                             const void* const* kv_refs, size_t n_kv_refs,
                                             int rows, bool use_cow,
                                             const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                                             const float* qg, void* out_xh, float* out_f32, void* q8_out,
                                             float* part_buf, size_t part_floats,
                                             int dim, int n_head, int n_kv, float scale, void* stream,
                                             int force_splits = 0, bool merge_v2 = true);

}  // namespace metal_detail
}  // namespace strata::poly
