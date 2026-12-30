// metal/src/poly/gdn_decode_a10.hpp - Apple10 2-dispatch coalesced float4 fused GDN+Conv decode.
#pragma once

#include <cstdint>

namespace strata::poly {

struct GdnDecodeA10Seqs {
    static constexpr int kMaxSeqs = 32;
    float* past[kMaxSeqs]{};
    float* snap_past[kMaxSeqs]{};
    float* state[kMaxSeqs]{};
    float* snap_state[kMaxSeqs]{};
    int32_t first[kMaxSeqs]{};
    int32_t rows[kMaxSeqs]{};
    uint32_t snap_bits[kMaxSeqs]{};
    int32_t n_seqs = 0;
    uint64_t snap_stride = 0;
};

/// Pre-compile pipelines and pre-allocate the per-stream 16 KiB head_done buffer before Metal graph capture.
/// Instant no-op (0 B allocated, 0 compiles) when metal_apple10_64g_fast_enabled() is false.
void metal_gdn_decode_a10_warm(void* stream) noexcept;

/// Release the per-stream 16 KiB head_done scratch buffer (synchronizing only `stream`).
/// Safe no-op when `stream == nullptr`, unallocated, or capturing.
void metal_gdn_decode_a10_release_stream(void* stream) noexcept;

/// 2-dispatch coalesced float4 fused Conv4+SiLU + Q/K L2-norm + alpha/beta gates + GDN state
/// recurrence + RMSNorm*o_norm*gate(z) (optional direct Q8_1 emission for B.wo).
/// Supports C=1 (rows=1..4) and C=2..32 multi-sequence decode (rows_per_seq=1..4).
/// Returns false without mutating buffers if hardware tier, shape, alignment, or capture guards fail.
bool metal_gdn_decode_a10_try(
    const float* proj, const float* conv_w, float* qkv,
    float* alpha, float* beta, const float* dt, const float* a_vec,
    const GdnDecodeA10Seqs& seqs,
    const float* z, const float* o_norm,
    float* gated_io, void* q8_out,
    int s_dim, int v_heads, int k_heads, int total_rows,
    float eps, bool map_repeat, bool sigmoid_gate, void* stream);

}  // namespace strata::poly
