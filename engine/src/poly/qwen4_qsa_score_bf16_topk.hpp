// src/poly/qwen4_qsa_score_bf16_topk.hpp - SM80+ CUDA BF16 QSA score matrix + vectorized uint32_t/uint64_t Top-K
// (QT=64 FP16-acc MMA scorer -> 4B-aligned bf16x2 uint16_t score buffer -> uint2 vectorized BF16 load +
// packed uint32_t keys/cand for max_blocks <= 65536 and uint64_t keys/cand for 65536 < max_blocks <= 1048576;
// +0 B extra VRAM via caller scratch; 100% CUDA Graph safe).
//
// Zero new env switches: controlled by hardware-tier whitelist (cuda_qsa_score_bf16 on verified
// sm120-96g-linux), STRATA_QSA_SELECT_V2 (mode 1/3; mode 0/2 rolls back), and STRATA_CUDA_AUTOTUNE=0.
// Clean inline no-op stubs on Metal/SYCL/HIP/STRATA_NO_GPU/STRATA_POLY_NO_SM80_CUDA.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

namespace strata::poly {

inline constexpr int kQsaScoreBf16TopkU32MaxBlocks = 65536;
inline constexpr int kQsaScoreBf16TopkMaxBlocks = 1048576;
inline constexpr int kQsaScoreBf16TopkBlocks = 512;
inline constexpr int kQsaScoreBf16Part = 4096;
inline constexpr int kQsaScoreBf16MaxChunk = 4096;
inline constexpr size_t kQsaScoreBf16CandAlign = 256u;

/// Rounded 4-element BF16 score stride guaranteeing 4B-aligned bf16x2 stores (including odd
/// max_blocks tail padding) and 8B-aligned uint2 (4 x BF16) Top-K loads.
inline constexpr int q4_qsa_score_bf16_stride(int max_blocks) noexcept {
    return (max_blocks > 0) ? ((max_blocks + 3) & ~3) : 0;
}

/// True iff Phase-1 BF16 score + Top-K is allowed for the caller's idx_pool layout:
/// FP32 idx_pool is always allowed; FP16 idx_pool requires single-segment (`pfx_blocks == 0`)
/// and FP16 Tensor Core eligibility (`fp16_tc_allowed`), so explicit STRATA_POLY_IDX_POOL_FP16_TC=0
/// is always respected and never runs BF16 TC on an FP16 pool.
inline constexpr bool q4_qsa_score_bf16_topk_pool_allowed(bool idx_pool_fp16, int pfx_blocks,
                                                          bool fp16_tc_allowed) noexcept {
    return !idx_pool_fp16 || (pfx_blocks == 0 && fp16_tc_allowed);
}

#if defined(__CUDACC__)
#define STRATA_QSA_BF16_HD __host__ __device__ __forceinline__
#else
#define STRATA_QSA_BF16_HD inline
#endif

/// Order-preserving 16-bit BF16 score encoding guaranteed >= 0x0001u (NaN -> 0x0001u < -inf 0x007Fu,
/// -0.0 normalized to +0.0 0x8000u), so packed uint32_t/uint64_t key != 0 even at max block ID.
STRATA_QSA_BF16_HD uint32_t q4_qsa_bf16_order_u16(uint32_t raw) noexcept {
    const uint32_t norm = (raw == 0x8000u) ? 0u : (raw & 0xFFFFu);
    const uint32_t ord = (norm & 0x8000u) ? ((~norm) & 0xFFFFu) : (norm | 0x8000u);
    return ((norm & 0x7FFFu) > 0x7F80u) ? 1u : ord;
}

/// Packed uint32_t Top-K key for nv <= 65536: descending BF16 score, ascending block-ID tie-break.
STRATA_QSA_BF16_HD uint32_t q4_qsa_block_key_bf16_u32(uint32_t raw, int b) noexcept {
    return (q4_qsa_bf16_order_u16(raw) << 16) | (0xFFFFu - static_cast<uint32_t>(b));
}

/// Packed uint64_t Top-K key for nv > 65536: descending BF16 score in [47:32] (>= 0x0001u, strictly
/// non-zero for every valid b >= 0), ascending block-ID tie-break in [31:0].
STRATA_QSA_BF16_HD uint64_t q4_qsa_block_key_bf16_u64(uint32_t raw, int b) noexcept {
    return (static_cast<uint64_t>(q4_qsa_bf16_order_u16(raw)) << 32) |
           (0xFFFFFFFFu - static_cast<uint32_t>(b));
}

#undef STRATA_QSA_BF16_HD

/// Pure host planner for slicing caller scratch (`plan.score_buf` / `awork_`) into a contiguous
/// BF16 score buffer followed by a 256B-aligned uint32_t/uint64_t Top-K candidate buffer (+0 B extra VRAM).
struct QsaScoreBf16ChunkPlan {
    bool valid = false;
    bool use_u64_keys = false;
    int score_stride = 0;
    int parts = 0;
    int chunk_rows = 0;
    size_t score_bytes = 0;
    size_t cand_offset = 0;
    size_t cand_bytes = 0;
    size_t total_bytes = 0;
};

inline constexpr size_t q4_qsa_score_bf16_align_up(size_t n, size_t align) noexcept {
    return (n + (align - 1u)) & ~(align - 1u);
}

inline QsaScoreBf16ChunkPlan plan_q4_qsa_score_bf16_chunk(int rows, int max_blocks,
                                                          size_t scratch_bytes,
                                                          size_t l2_score_cap_bytes) noexcept {
    QsaScoreBf16ChunkPlan p{};
    if (rows <= 0 || max_blocks <= 0 || max_blocks > kQsaScoreBf16TopkMaxBlocks || scratch_bytes == 0u) {
        return p;
    }
    const bool use_u64 = (max_blocks > kQsaScoreBf16TopkU32MaxBlocks);
    const int score_stride = q4_qsa_score_bf16_stride(max_blocks);
    const int parts = std::max(1, (max_blocks + kQsaScoreBf16Part - 1) / kQsaScoreBf16Part);
    if (score_stride <= 0 || parts <= 0) return p;

    constexpr size_t kSizeMax = std::numeric_limits<size_t>::max();
    if (static_cast<size_t>(score_stride) > kSizeMax / sizeof(uint16_t)) return p;
    const size_t score_row_bytes = static_cast<size_t>(score_stride) * sizeof(uint16_t);

    const size_t cand_elem_bytes = use_u64 ? sizeof(uint64_t) : sizeof(uint32_t);
    size_t cand_row_bytes = 0u;
    if (parts > 1) {
        const size_t parts_sz = static_cast<size_t>(parts);
        constexpr size_t kTopkSz = static_cast<size_t>(kQsaScoreBf16TopkBlocks);
        if (parts_sz > kSizeMax / kTopkSz) return p;
        const size_t cand_elems = parts_sz * kTopkSz;
        if (cand_elems > kSizeMax / cand_elem_bytes) return p;
        cand_row_bytes = cand_elems * cand_elem_bytes;
    }
    const size_t pad = (parts > 1) ? kQsaScoreBf16CandAlign : 0u;
    if (score_row_bytes > kSizeMax - cand_row_bytes) return p;
    const size_t row_total = score_row_bytes + cand_row_bytes;
    if (row_total == 0u || pad > kSizeMax - row_total || scratch_bytes < pad + row_total) {
        return p;
    }
    const size_t scratch_fit = (scratch_bytes - pad) / row_total;
    const size_t l2_fit = (l2_score_cap_bytes >= score_row_bytes) ? (l2_score_cap_bytes / score_row_bytes) : 1u;
    size_t fit = std::min(scratch_fit, l2_fit);
    if (fit > static_cast<size_t>(kQsaScoreBf16MaxChunk)) fit = static_cast<size_t>(kQsaScoreBf16MaxChunk);
    if (fit > static_cast<size_t>(rows)) fit = static_cast<size_t>(rows);
    if (fit == 0u) return p;

    // Align non-final chunks to ADA_QT=64 (or 32 when 32 <= fit < 64) for full query-tile wave fill.
    size_t chunk = fit;
    if (fit < static_cast<size_t>(rows)) {
        if (fit >= 64u) chunk = (fit / 64u) * 64u;
        else if (fit >= 32u) chunk = (fit / 32u) * 32u;
    }
    if (chunk == 0u) chunk = 1u;

    if (chunk > kSizeMax / score_row_bytes) return p;
    const size_t score_bytes = chunk * score_row_bytes;
    if (parts > 1 && score_bytes > kSizeMax - (kQsaScoreBf16CandAlign - 1u)) return p;
    const size_t cand_offset = (parts > 1) ? q4_qsa_score_bf16_align_up(score_bytes, kQsaScoreBf16CandAlign) : 0u;
    if (cand_row_bytes > 0u && chunk > kSizeMax / cand_row_bytes) return p;
    const size_t cand_bytes = chunk * cand_row_bytes;
    if (parts > 1 && cand_offset > kSizeMax - cand_bytes) return p;
    const size_t total_bytes = (parts > 1) ? (cand_offset + cand_bytes) : score_bytes;
    if (total_bytes > scratch_bytes) return p;

    p.valid = true;
    p.use_u64_keys = use_u64;
    p.score_stride = score_stride;
    p.parts = parts;
    p.chunk_rows = static_cast<int>(chunk);
    p.score_bytes = score_bytes;
    p.cand_offset = cand_offset;
    p.cand_bytes = cand_bytes;
    p.total_bytes = total_bytes;
    return p;
}

#if defined(STRATA_NO_GPU) || defined(STRATA_POLY_NO_SM80_CUDA) || \
    defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool q4_qsa_score_bf16_topk_enabled() noexcept { return false; }
inline bool q4_qsa_score_bf16_topk_ready(void* = nullptr) noexcept { return false; }
inline void q4_qsa_score_bf16_topk_set_override(int) noexcept {}
inline void q4_qsa_score_bf16_topk_preload(void* = nullptr) noexcept {}

inline bool q4_qsa_score_bf16_topk_run(const float*, const void*, const void*, int,
                                       void*, size_t, size_t,
                                       int32_t*, int, int32_t*,
                                       int, int, int, int, int,
                                       int64_t, int, void*, bool = false) noexcept {
    return false;
}

#else

/// True when the SM80+ BF16 QSA score + uint32_t/uint64_t Top-K path is active (via test override or
/// whitelisted active CUDA tier defaults with STRATA_CUDA_AUTOTUNE enabled).
bool q4_qsa_score_bf16_topk_enabled() noexcept;

/// True when enabled AND the current CUDA device/stream can launch the SM80+ BF16 score/Top-K
/// kernels (capture-safe: fails closed during cold stream capture without poisoning state).
bool q4_qsa_score_bf16_topk_ready(void* stream = nullptr) noexcept;

/// Test-only override: -1 = default/tier-auto, 0 = force off, 1 = force on. Reads no env var.
void q4_qsa_score_bf16_topk_set_override(int mode) noexcept;

/// Preloads all SM80+ BF16 score + uint32_t/uint64_t Top-K cubins on the current device so
/// CUDA_MODULE_LOADING=LAZY never stalls the first prefill prompt. Capture-safe no-op if unsupported.
void q4_qsa_score_bf16_topk_preload(void* stream = nullptr) noexcept;

/// Runs decoupled Phase-1 QSA scoring (BF16 uint16_t score buffer) + vectorized Top-K
/// (`uint32_t` keys for `max_blocks <= 65536`, `uint64_t` keys for `65536 < max_blocks <= 1048576`)
/// across `rows` queries starting at `pos` using strictly caller-provided `scratch_buf` (+0 B VRAM).
/// Supports single-segment and 2-segment KV CoW (`pfx_pool` + `pfx_blocks`, including pure-prefix
/// `idx_pool == nullptr`), and leaves `pool_f16` extensible for future FP16 idx_pool input.
/// Fails closed (returns false without launching any kernel) if disabled, unsupported,
/// `max_blocks > 1048576`, `top_blocks != 512`, misaligned, or scratch cannot fit at least 1 row.
bool q4_qsa_score_bf16_topk_run(const float* idx_q, const void* idx_pool,
                                const void* pfx_pool, int pfx_blocks,
                                void* scratch_buf, size_t scratch_bytes, size_t l2_score_cap_bytes,
                                int32_t* sel_ids, int sel_cap, int32_t* sel_count,
                                int max_blocks, int top_blocks, int idx_heads, int idx_dim, int idx_block,
                                int64_t pos, int rows, void* stream, bool pool_f16 = false) noexcept;

#endif

}  // namespace strata::poly
