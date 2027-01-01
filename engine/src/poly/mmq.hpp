// src/poly/mmq.hpp - llama.cpp's quantized matrix products (ggml-cuda mmq.cuh, MIT) for the prompt path: the rows
// of many tokens against matrices that stay in their GGUF type.  Built for the types the model's GGUFs keep
// their matrices in: the K-quants, the I-quants and the older Q4, Q5 and Q8.
//
// Every call enqueues on the given CUDA stream.  Pointers are device pointers.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

class Mmq {
public:
    Mmq();
    ~Mmq();
    Mmq(const Mmq&) = delete;
    Mmq& operator=(const Mmq&) = delete;

    /// This build multiplies ggml_type, and the card has a tile for a matrix of [w_rows, w_cols] of it.
    static bool fits(int ggml_type, int64_t w_rows, int64_t w_cols);
    /// Bytes of `rows` rows of `cols` values as quantize() writes them.
    static size_t q8_bytes(int64_t rows, int64_t cols);
    /// quantize() keeps the rows' block sums in halves for a matrix of ggml_type (guard_half_sums()).
    static bool half_sums(int ggml_type);
    /// A row's product with a matrix of ggml_type is the same to the bit however the rows are split between
    /// launches.  Not on a card where llama.cpp splits a tile's sum between blocks by the launch's tile count
    /// (stream-k: NVIDIA from Volta, AMD CDNA): there another split adds the partial sums in another order.
    static bool split_exact(int ggml_type, int64_t w_rows);
    /// mul() takes `from` for a matrix of ggml_type with w_cols columns: rows quantized once, read by index.
    static bool reads_by_index(int ggml_type, int64_t w_cols);
    /// quantize() writes the rows for a matrix of ggml_type with w_cols columns as gemm_iq_i8_quantize does
    /// (strata/kernels/iq_kernels.hpp), so that a kernel of the caller's may write them in its place.
    static bool int8(int ggml_type, int64_t w_cols);
    /// quantize() and mul() / mul_at() take the two-term NVFP4 path (nvfp4_x2.hpp) for this matrix on Blackwell sm_120.
    static bool nvfp4(int ggml_type, int64_t w_cols);
    /// True when STRATA_POLY_NVFP4_FAST=1 opt-in Blackwell NVFP4 prefill fast path is active.
    static bool nvfp4_fast();
    /// True when Blackwell sm_120a 128x128 planar-activation two-term NVFP4 prefill path is active.
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    static bool nvfp4_sm120_active() { return false; }
#else
    static bool nvfp4_sm120_active();
#endif

    /// Fused SwiGLU + clamp -> two-term NVFP4 activation quantization (STRATA_POLY_NVFP4_SWIGLU_FUSE=1).
    /// Returns true if the fused Blackwell sm_120 NVFP4 path launched (writing `xq` directly from interleaved
    /// [rows, 2 * n_ff] gate|up rows); returns false when !nvfp4(ggml_type, n_ff) or on non-sm_120 / non-CUDA builds.
    static bool swiglu_nvfp4(const float* gu, void* xq, int ggml_type, int n_ff, int64_t rows, float limit,
                             float g_scale, float u_scale, const int32_t* ex_ids, const float* g_scales,
                             const float* u_scales, void* stream);

    /// The rows of a product with a matrix of ggml_type: row i of xq is row ids[i] of x, or row i when ids is null.
    /// x has ld floats a row, 16-byte aligned.  The rows are interleaved in xq, so a product takes the xq of one
    /// call whole.
    static void quantize(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld,
                         int64_t rows, void* stream);
    /// Direct BF16-input quantization for NVFP4 x2 on CUDA SM120+ (returns false on unsupported paths so caller
    /// converts BF16 -> FP32 and falls back to quantize()).
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    static bool quantize_bf16(const uint16_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) {
        return false;
    }
#else
    static bool quantize_bf16(const uint16_t* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld,
                              int64_t rows, void* stream);
#endif
    /// True when quantize_slice() can write pack slices directly into a pre-sized total_rows xq buffer (e.g. NVFP4 x2).
    static bool supports_quantize_slice(int ggml_type, int64_t cols);
    /// Quantize `pack_rows` rows of x directly into [row_offset, row_offset + pack_rows) of a `total_rows` xq buffer.
    static void quantize_slice(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld,
                               int64_t pack_rows, int64_t row_offset, int64_t total_rows, void* stream);
    /// True when quantize_bf16_slice() can write BF16 pack slices directly into a pre-sized total_rows xq buffer.
    static bool supports_quantize_bf16_slice(int ggml_type, int64_t cols);
    /// Quantize `pack_rows` BF16 rows (`uint16_t`) of x directly into [row_offset, row_offset + pack_rows) of a
    /// `total_rows` xq buffer.
    static void quantize_bf16_slice(const uint16_t* x_bf16, const int32_t* ids, void* xq, int ggml_type, int64_t cols,
                                    int64_t ld, int64_t pack_rows, int64_t row_offset, int64_t total_rows,
                                    void* stream);

    /// ids values past a matrix's last row that mul() may read: llama.cpp's tiles load the ids of a whole tile of up
    /// to 128 rows, also where the matrix has fewer.  They are read, never used.
    static constexpr int64_t kIdsTail = 128;

    /// One launch over n matrices of [w_rows, w_cols], `stride` bytes apart from w: matrix e times the rows
    /// [bounds[e], bounds[e + 1]) of xq, which quantize() wrote with total_rows rows.  Row i's product goes to row
    /// ids[i] of dst, ld_dst floats a row; ids has kIdsTail readable values behind the rows of the last matrix.
    /// bounds (n + 1 values) and ids are on the device.  max_rows is the most rows one of the matrices has.  With
    /// one matrix, bounds and ids may both be null: it takes every row, and row i goes to row i.  With `from`
    /// (reads_by_index()), row i of the product is row from[i] of xq.  Throws std::runtime_error.
    void mul(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
             const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
             int64_t ld_dst, void* stream, const int32_t* from = nullptr);

    /// mul() over n matrices that need not lie `stride` apart: matrix e at w + at[e] bytes (n values on the device,
    /// multiples of 16), for a matrix of ggml_type with w_cols columns where int8() is true.  Set `at_aligned16 = true`
    /// ONLY when every `at[e]` offset is host-verified 16-byte aligned (default `false`; required on Ada sm_89 for
    /// 2-CTA/SM v2 dispatch and bit-exact parity with `mul()`).  Each row's product is mul()'s to the bit: it does not
    /// depend on which matrices share the launch.  Throws std::runtime_error.
    void mul_at(const void* w, const int64_t* at, int ggml_type, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                int64_t ld_dst, void* stream, const int32_t* from = nullptr, bool at_aligned16 = false);

    /// Fused NVFP4 product + weighted atomic scatter-add: multiplies like mul() and atomically adds row r scaled by
    /// row_w[r] into row row_tok[r] of dst (ld_dst floats a row). Returns false when unsupported on this backend,
    /// tensor type, shape, or arguments.
    bool mul_scatter(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                     const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                     int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from = nullptr) const;

    /// Fused NVFP4 product at 64-bit byte offsets `at[0..n-1]` from `w` + weighted atomic scatter-add into row
    /// row_tok[r] of dst (ld_dst floats a row).  Set `at_aligned16 = true` ONLY when every `at[e]` offset is
    /// host-verified 16-byte aligned (default `false`; required on Ada sm_89 for 2-CTA/SM v2 dispatch).  Returns false
    /// when unsupported on this backend, tensor type, shape, or arguments.
    bool mul_at_scatter(const void* w, const int64_t* at, int ggml_type, int64_t w_rows, int64_t w_cols, int n,
                        const void* xq, const int32_t* bounds, const int32_t* row_tok, const float* row_w,
                        int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream,
                        const int32_t* from = nullptr, bool at_aligned16 = false) const;

    /// GPU MoE routing grouper + flattened tile-plan builder for all-cached NVFP4 prefill (Blackwell sm_120).
    /// Returns false when unsupported on this backend or with invalid arguments.
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    static bool nvfp4_group_route(const int32_t*, const float*, const float*, int, int, int, int32_t*, int32_t*,
                                  int32_t*, float*, int32_t*, uint32_t*, int32_t*, int, void*) {
        return false;
    }
    static bool nvfp4_group_route_128(const int32_t*, const float*, const float*, int, int, int, int32_t*, int32_t*,
                                      int32_t*, float*, int32_t*, uint32_t*, int32_t*, int, void*) {
        return false;
    }
    static bool quantize_planar(const float*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) {
        return false;
    }
    static bool quantize_planar_bf16(const uint16_t*, const int32_t*, void*, int, int64_t, int64_t, int64_t, void*) {
        return false;
    }
    bool mul_at_flat(const void*, const int64_t*, int, int64_t, int64_t, const void*, const int32_t*, const uint32_t*,
                     const int32_t*, int, const int32_t*, int64_t, float*, int64_t, void*,
                     const int32_t* = nullptr, bool = false) const {
        return false;
    }
    bool mul_at_flat_128(const void*, const int64_t*, int, int64_t, int64_t, const void*, const int32_t*,
                         const uint32_t*, const int32_t*, int, const int32_t*, int64_t, float*, int64_t, void*,
                         const int32_t* = nullptr, bool = false) const {
        return false;
    }
    bool mul_at_flat_swiglu(const void*, const int64_t*, int, int64_t, int64_t, const void*, const int32_t*,
                            const uint32_t*, const int32_t*, int, int64_t, float*, int64_t, float, float, float,
                            const float*, const float*, void*, const int32_t* = nullptr, bool = false) const {
        return false;
    }
    bool mul_at_flat_swiglu_128(const void*, const int64_t*, int, int64_t, int64_t, const void*, const int32_t*,
                                const uint32_t*, const int32_t*, int, int64_t, float*, int64_t, float, float, float,
                                const float*, const float*, void*, const int32_t* = nullptr, bool = false) const {
        return false;
    }
    bool mul_at_flat_swiglu_128_bf16(const void*, const int64_t*, int, int64_t, int64_t, const void*, const int32_t*,
                                     const uint32_t*, const int32_t*, int, int64_t, uint16_t*, int64_t, float, float,
                                     float, const float*, const float*, void*, const int32_t* = nullptr,
                                     bool = false) const {
        return false;
    }
    bool mul_at_scatter_flat(const void*, const int64_t*, int, int64_t, int64_t, const void*, const int32_t*,
                             const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t, float*,
                             int64_t, void*, const int32_t* = nullptr, bool = false) const {
        return false;
    }
    bool mul_at_scatter_flat_128(const void*, const int64_t*, int, int64_t, int64_t, const void*, const int32_t*,
                                 const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t, float*,
                                 int64_t, void*, const int32_t* = nullptr, bool = false) const {
        return false;
    }
#else
    static bool nvfp4_group_route(const int32_t* d_ids, const float* d_wts, const float* d_s_down, int n_expert,
                                  int n_used, int n_tok, int32_t* d_bounds, int32_t* d_offsets, int32_t* d_tok,
                                  float* d_row_w, int32_t* d_ex, uint32_t* d_tiles, int32_t* d_num_tiles, int max_tiles,
                                  void* stream);

    static bool nvfp4_group_route_128(const int32_t* d_ids, const float* d_wts, const float* d_s_down, int n_expert,
                                      int n_used, int n_tok, int32_t* d_bounds, int32_t* d_offsets, int32_t* d_tok,
                                      float* d_row_w, int32_t* d_ex, uint32_t* d_tiles, int32_t* d_num_tiles,
                                      int max_tiles, void* stream);

    static bool quantize_planar(const float* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols, int64_t ld,
                                int64_t rows, void* stream);

    static bool quantize_planar_bf16(const uint16_t* x, const int32_t* ids, void* xq, int ggml_type, int64_t cols,
                                     int64_t ld, int64_t rows, void* stream);

    /// Single-launch flattened-tile NVFP4 product at 64-bit byte offsets `at[e]` indexed by expert ID `e` in `tiles`.
    /// Set `at_aligned16 = true` ONLY when every `at[e]` offset is verified 16-byte aligned.
    /// Returns false when unsupported on this backend, tensor type, shape, or arguments.
    bool mul_at_flat(const void* w, const int64_t* at, int ggml_type, int64_t w_rows, int64_t w_cols, const void* xq,
                     const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                     const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                     const int32_t* from = nullptr, bool at_aligned16 = false) const;

    /// Blackwell sm_120a 128x128 planar-activation flattened-tile NVFP4 product at 64-bit byte offsets `at[e]`.
    /// Set `at_aligned16 = true` ONLY when every `at[e]` offset is verified 16-byte aligned.
    bool mul_at_flat_128(const void* w, const int64_t* at, int ggml_type, int64_t w_rows, int64_t w_cols,
                         const void* xq, const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles,
                         int max_tiles, const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst,
                         void* stream, const int32_t* from = nullptr, bool at_aligned16 = false) const;

    /// Single-launch flattened-tile NVFP4 paired Gate+Up product with fused FP32 SwiGLU + clamp epilogue
    /// (`n_ff % 64 == 0`), writing FP32 SwiGLU directly into `dst`. Returns false when unsupported.
    bool mul_at_flat_swiglu(const void* w, const int64_t* at, int ggml_type, int64_t n_ff, int64_t w_cols,
                            const void* xq, const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles,
                            int max_tiles, int64_t total_rows, float* dst, int64_t ld_dst, float limit, float g_scale,
                            float u_scale, const float* g_scales, const float* u_scales, void* stream,
                            const int32_t* from = nullptr, bool at_aligned16 = false) const;

    /// Blackwell sm_120a 128x128 planar-activation paired Gate+Up product with fused FP32 SwiGLU + clamp epilogue.
    /// Set `at_aligned16 = true` ONLY when every `at[e]` offset is verified 16-byte aligned.
    bool mul_at_flat_swiglu_128(const void* w, const int64_t* at, int ggml_type, int64_t n_ff, int64_t w_cols,
                                const void* xq, const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles,
                                int max_tiles, int64_t total_rows, float* dst, int64_t ld_dst, float limit,
                                float g_scale, float u_scale, const float* g_scales, const float* u_scales,
                                void* stream, const int32_t* from = nullptr, bool at_aligned16 = false) const;

    /// Blackwell sm_120a 128x128 planar-activation paired Gate+Up product with fused SFU SwiGLU + clamp epilogue
    /// writing BF16 (`uint16_t`) into `dst_bf16` (`n_ff % 64 == 0`, `ld_dst % 8 == 0`, `dst_bf16` 16-byte aligned).
    /// Set `at_aligned16 = true` ONLY when every `at[e]` offset is verified 16-byte aligned.
    bool mul_at_flat_swiglu_128_bf16(const void* w, const int64_t* at, int ggml_type, int64_t n_ff, int64_t w_cols,
                                     const void* xq, const int32_t* bounds, const uint32_t* tiles,
                                     const int32_t* num_tiles, int max_tiles, int64_t total_rows, uint16_t* dst_bf16,
                                     int64_t ld_dst, float limit, float g_scale, float u_scale, const float* g_scales,
                                     const float* u_scales, void* stream, const int32_t* from = nullptr,
                                     bool at_aligned16 = false) const;

    /// Single-launch flattened-tile NVFP4 product at 64-bit byte offsets `at[e]` + fused weighted atomic scatter-add
    /// into row row_tok[r] of dst (ld_dst floats a row). Returns false when unsupported on this backend, tensor type,
    /// shape, or arguments.
    bool mul_at_scatter_flat(const void* w, const int64_t* at, int ggml_type, int64_t w_rows, int64_t w_cols,
                             const void* xq, const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles,
                             int max_tiles, const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst,
                             int64_t ld_dst, void* stream, const int32_t* from = nullptr,
                             bool at_aligned16 = false) const;

    /// Blackwell sm_120a 128x128 planar-activation row_tile-major scatter-add NVFP4 Down projection.
    /// Set `at_aligned16 = true` ONLY when every `at[e]` offset is verified 16-byte aligned.
    bool mul_at_scatter_flat_128(const void* w, const int64_t* at, int ggml_type, int64_t w_rows, int64_t w_cols,
                                 const void* xq, const int32_t* bounds, const uint32_t* tiles,
                                 const int32_t* num_tiles, int max_tiles, const int32_t* row_tok, const float* row_w,
                                 int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                                 const int32_t* from = nullptr, bool at_aligned16 = false) const;
#endif

#if defined(STRATA_GPU_SYCL)
    /// mul_swiglu() takes a gate_up matrix of ggml_type [w_rows, w_cols] (gate rows, then as many up rows).
    static bool swiglu_fits(int ggml_type, int64_t w_rows, int64_t w_cols);
    /// mul() of such a matrix (ids as mul()'s, no `from`) whose products go straight through swiglu_clamp_i8_rows() with
    /// no expert scales: its halves into xq_out as that kernel writes them for out_rows rows, the floats not written.
    void mul_swiglu(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                    const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, void* xq_out,
                    int64_t out_rows, float limit, void* stream);
    /// mul_half() takes a matrix of ggml_type [w_rows, w_cols] (STRATA_SYCL_MOE_HALF=1 only: a change of bits).
    static bool half_fits(int ggml_type, int64_t w_rows, int64_t w_cols);
    /// mul() (ids as mul()'s, no `from`) with each sum written as a half into dst_halves, ld_dst halves a row.
    void mul_half(const void* w, int ggml_type, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                  const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, void* dst_halves,
                  int64_t ld_dst, void* stream);
#endif

    /// What a mul() with a matrix of ggml_type, [w_rows, w_cols], of up to `rows` rows takes on the card beside its
    /// arguments: floats for its products when they go to dst by ids or to rows not 16-byte aligned (ld_dst), and
    /// halves for the matrix on the BLAS path, which also takes the BLAS library.
    struct Work {
        size_t floats = 0, halves = 0;
    };
    static Work work(int ggml_type, int64_t w_rows, int64_t w_cols, int64_t rows, bool by_ids, int64_t ld_dst);
    /// The largest Work of the caller's products, from its own buffers, and its cuBLAS handle (a cublasHandle_t):
    /// given before the first mul(), so that a product allocates nothing.  Without them mul() allocates its own,
    /// outside what the caller counted.  `blas` stays the caller's to destroy; a product sets it to its stream.
    void give(float* y, size_t floats, void* dq, size_t halves, void* blas);
    /// Explicit cuBLAS workspace attached after every cublasSetStream (STRATA_POLY_TRIM_STACK=1).
    void set_blas_workspace(void* ws, size_t bytes) {
        blas_ws_ = ws;
        blas_ws_bytes_ = bytes;
    }

    /// mul()'s bounds lie in `dev`, a copy of `host` (`bytes` long) that the caller has filled for the call before
    /// it calls mul(): a product that sizes its launches on the host reads them there (mmq_own.cu's BLAS path).
    void mirror(const void* dev, const void* host, size_t bytes) {
        mirror_dev_ = dev;
        mirror_host_ = host;
        mirror_bytes_ = bytes;
    }

private:
    void* ctx_ = nullptr;   ///< llama.cpp's launch context: a small scratch pool
    const void* mirror_dev_ = nullptr;
    const void* mirror_host_ = nullptr;
    size_t mirror_bytes_ = 0;
    void* blas_ws_ = nullptr;
    size_t blas_ws_bytes_ = 0;
};

}  // namespace strata::poly
