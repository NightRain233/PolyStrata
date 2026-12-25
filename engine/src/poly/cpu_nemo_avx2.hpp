// src/poly/cpu_nemo_avx2.hpp - Poly-owned AVX2 / AVX-VNNI 4-row x4 & exact zero-skipping sparse down kernels
// for NemoChonk / MoE CPU experts (IQ2_XXS, IQ1_S, IQ2_XS, IQ2_S, Q2_K, MXFP4) and vectorized sqrelu.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

// Exact non-zero activation bitmask for zero-skipping sparse down projections (0 ULP diff vs dense).
// Supports up to 16384 hidden dims (64 Q8_K blocks of 256 or 512 Q8_0 blocks of 32).
struct ActSparseMask {
    static constexpr int kMaxQ8KBlocks = 64;
    static constexpr int kMaxQ80Blocks = 512;

    bool valid = false;
    bool is_q8_0 = false;   // false: Q8_K (256 vals/blk), true: Q8_0 (32 vals/blk)
    int nb_total = 0;
    int nb_nz = 0;
    int nz32_count = 0;     // Q8_K: total active 32-val groups across all blocks (max nb_total * 8)
    uint16_t nz_blk[kMaxQ80Blocks];     // indices of blocks with >=1 non-zero activation
    uint8_t nz32[kMaxQ8KBlocks];        // Q8_K: bit g (0..7) = 1 iff 32-val group g has >=1 non-zero int8
    uint32_t nz8[kMaxQ8KBlocks];        // Q8_K: bit k (0..31) = 1 iff 8-val sub-group k has >=1 non-zero int8
};

// Build exact sparse mask from a quantized block_q8_K row (32-byte int8 chunks; 292 bytes/block).
// Layout of block_q8_K: float d (offset 0, 4 B); int8_t qs[256] (offset 4, 256 B); int16_t bsums[16] (offset 260, 32 B).
void build_act_sparse_mask_q8_k(const void* q8_k_row, int n, ActSparseMask& out) noexcept;

// Build exact sparse mask from a quantized block_q8_0 row (34 bytes/block: uint16_t d, int8_t qs[32]).
void build_act_sparse_mask_q8_0(const void* q8_0_row, int n, ActSparseMask& out) noexcept;

// True when `type` has a Poly-owned AVX2 / AVX-VNNI x4 + sparse-down kernel.
bool cpu_nemo_x4_supported(int type) noexcept;

// True when exact zero-skipping sparse down is enabled (default ON; STRATA_POLY_CPU_SPARSE_DOWN=0 disables).
bool cpu_nemo_sparse_down_enabled() noexcept;

// Compute 4 weight rows against 1 quantized activation row (mask == nullptr -> dense, mask != nullptr -> exact zero-skip).
void cpu_nemo_dot_x4(int type, int n, float* out4, const void* w_base, size_t row_bytes,
                     const void* act, const ActSparseMask* mask) noexcept;

// Compute 1 weight row against 1 quantized activation row with exact zero-skipping (mask != nullptr).
void cpu_nemo_dot_1_sparse(int type, int n, float* out1, const void* w_row,
                           const void* act, const ActSparseMask& mask) noexcept;

// Compute 1 IQ1_S (type 19) weight row against m (1..16) Q8_K activation rows, tiling by 8 tokens so each
// 50-byte IQ1_S block and its iq1s_grid lookups are decoded ONCE per 8 tokens (0-ULP vs strata::quant::dot_kernel).
void cpu_nemo_dot_iq1_s_rows(int n, int rows, float* s, const void* w, const void* const* a) noexcept;

// Vectorized sqrelu(s) = (max(0, limit * tanh(s / limit)))^2 for s = us[q] * up_scale (q = 0..span-1).
void cpu_nemo_sqrelu(int span, const float* us, float up_scale, float limit, float* dst) noexcept;

namespace detail {
void cpu_nemo_dot_x4_avx2(int type, int n, float* out4, const void* w_base, size_t row_bytes,
                          const void* act, const ActSparseMask* mask) noexcept;
void cpu_nemo_dot_1_sparse_avx2(int type, int n, float* out1, const void* w_row,
                                const void* act, const ActSparseMask& mask) noexcept;
void cpu_nemo_dot_iq1_s_rows_avx2(int n, int rows, float* s, const void* w, const void* const* a) noexcept;
void cpu_nemo_sqrelu_avx2(int span, const float* us, float up_scale, float limit, float* dst) noexcept;

#ifdef STRATA_POLY_HAVE_CPU_IQ8_VNNI
void cpu_nemo_dot_x4_avxvnni(int type, int n, float* out4, const void* w_base, size_t row_bytes,
                             const void* act, const ActSparseMask* mask) noexcept;
void cpu_nemo_dot_1_sparse_avxvnni(int type, int n, float* out1, const void* w_row,
                                   const void* act, const ActSparseMask& mask) noexcept;
void cpu_nemo_dot_iq1_s_rows_avxvnni(int n, int rows, float* s, const void* w, const void* const* a) noexcept;
#endif
}  // namespace detail

}  // namespace strata::poly
