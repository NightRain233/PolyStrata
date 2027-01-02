// src/poly/muse_kernels.hpp - Dedicated CUDA kernels for Muse Glimmer 1.5:
//   - 2-segment KV CoW Flash-Decoding & 8-warp Shared-Prefix Cascade Attention (FP16 & Q8_0 2-stage cp.async)
//   - Split-K G=16 D=128 Flash-Decoding (FP16, Q8_0, Q8_0 v2) & G=16 Flash128 prompt attention
//   - Multi-CTA ring/2-segment KV stores
//   - Single-launch fused post-norm + add + pre-norm (+ optional Q8_1), fast head_norm_rope, and GPU embed gather
//
// All declarations live inside engine/src/poly/ to preserve 0-byte diff on upstream Strata core headers.
// Compiles cleanly with inline no-op stubs on non-CUDA backends (Metal / SYCL / HIP / NO_GPU).
#pragma once

#include "strata/poly/kernels.hpp"

#include <cstddef>
#include <cstdint>

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(STRATA_NO_GPU)
#define STRATA_POLY_MUSE_CUDA_KERNELS 1
#else
#define STRATA_POLY_MUSE_CUDA_KERNELS 0
#endif

namespace strata::poly {

struct MuseRowCachesPfx {
    static constexpr int kMax = RowCaches::kMax;
    int8_t* codes[kMax] = {};
    uint16_t* scales[kMax] = {};
    long long pfx_len[kMax] = {};
    size_t rs = 0;
};

struct MuseRowHalvesPfx {
    static constexpr int kMax = RowHalves::kMax;
    uint16_t* rows[kMax] = {};
    long long pfx_len[kMax] = {};
};

/// Multi-sequence 2-segment G=16 D=128 FlashDecoding descriptor (FP16 and Q8_0 2-stage cp.async).
struct MuseSeqs2Seg {
    static constexpr int kMax = AttnSeqs::kMax;
    int n = 0;
    const float* q[kMax] = {};
    float* out[kMax] = {};
    float* score[kMax] = {};
    const int8_t* kc[kMax] = {};
    const uint16_t* ks[kMax] = {};
    const int8_t* vc[kMax] = {};
    const uint16_t* vs[kMax] = {};
    const int8_t* pfx_kc[kMax] = {};
    const uint16_t* pfx_ks[kMax] = {};
    const int8_t* pfx_vc[kMax] = {};
    const uint16_t* pfx_vs[kMax] = {};
    const long long* at[kMax] = {};
    long long pfx_len[kMax] = {};
    int keys[kMax] = {};
    int tokens[kMax] = {};
    size_t rs = 0;
    bool f16 = false;
};

/// 8-warp Shared-Prefix Cascade Attention group descriptor (Global !B.swa, G=16, D=128, FP16 & Q8_0).
struct MuseCascadeGroup {
    static constexpr int kMaxRows = 256;
    const void* pfx_kc = nullptr;
    const uint16_t* pfx_ks = nullptr;
    const void* pfx_vc = nullptr;
    const uint16_t* pfx_vs = nullptr;
    int64_t pfx_len = 0;

    int n_rows = 0;
    const float* q[kMaxRows] = {};
    float* out[kMaxRows] = {};
    float* part[kMaxRows] = {};

    int n_seqs = 0;
    const void* sfx_kc[kMaxRows] = {};
    const uint16_t* sfx_ks[kMaxRows] = {};
    const void* sfx_vc[kMaxRows] = {};
    const uint16_t* sfx_vs[kMaxRows] = {};
    const long long* at[kMaxRows] = {};
    int seq_row0[kMaxRows] = {};
    int seq_tokens[kMaxRows] = {};
    int seq_sfx_sized[kMaxRows] = {};

    int sk_pfx = 1;
    int sk_sfx = 1;
    size_t rs = 0;
    bool f16 = false;
    void* d_desc = nullptr;
};

// ---- CUDA + HIP cross-TU declarations (inline stubs on Metal / SYCL / GFX906 / NO_GPU) ----
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(STRATA_NO_GPU)

/// Active state of fast constant-table head_norm_rope (active_cuda_tier_defaults().fast_head_norm_rope or test override).
bool fast_head_norm_rope_enabled() noexcept;

/// Test override for fast_head_norm_rope: -1 = tier default, 0 = OFF, 1 = ON.
void set_fast_head_norm_rope_for_test(int mode) noexcept;

/// Launches 1-warp (dim=128 NoPE/NORM/NEOX) or general sincosf pair-per-thread head_norm_rope.
void launch_head_norm_rope_fast(const float* x, int x_stride, const float* w, float* y, int dim, int heads, int n_rot,
                                float theta_scale, const float* freq, long long pos, int rows, float eps,
                                const int* axes, int sections, const long long* at, int at_stride, void* stream);

/// True when `cuda_embed_gather` supports GGUF `tok_type` at hidden width `n_embd`.
bool cuda_embed_gather_type_supported(uint32_t tok_type, int n_embd) noexcept;

/// Gathers `rows` token rows from device `tok_embd_dev` into `dst[rows, streams, n_embd]` with `scale`.
void cuda_embed_gather(const void* tok_embd_dev, uint32_t tok_type, size_t row_bytes, uint64_t n_vocab,
                       const int32_t* d_tokens, float* dst, int n_embd, int streams, int rows, float scale,
                       void* stream);

/// Multi-sequence Q8_0 / FP16 KV stores with ring wraparound.
void store_q8_rows_ring(const float* x, const RowCaches& caches, int n, const long long* at, int rows, int ring,
                        void* stream);
void store_f16_rows_ring(const float* x, const RowHalves& caches, int n, const long long* at, int rows, int ring,
                         void* stream);

/// Active state of G=16 D=128 FlashDecoding (default ON on SM80+ CUDA, C++ test override).
bool flash_dec_g16_enabled() noexcept;

/// Test override for G=16 D=128 FlashDecoding: -1 = default ON, 0 = OFF, 1 = ON.
void set_flash_dec_g16_for_test(int mode) noexcept;

/// Active state of Muse Q8_0 decode v2 (active_cuda_tier_defaults().muse_q8_decode_v2 or test override).
bool muse_q8_decode_v2_enabled() noexcept;

/// Test override for Muse Q8_0 decode v2: -1 = tier default, 0 = OFF, 1 = ON.
void set_muse_q8_decode_v2_for_test(int mode) noexcept;

/// Plans and launches multi-sequence G=16 D=128 FlashDecoding (FP16 & Q8_0, optional SWA window/ring).
bool attend_seqs_g16_plan(AttnSeqs& seqs, float* score, size_t score_floats, int chunk, int dim, int n_head,
                          int kv_heads, int window, int ring);
void attend_seqs_g16(const AttnSeqs& seqs, int dim, int n_head, int kv_heads, float scale, int window, int ring,
                     void* stream);

#else

inline bool fast_head_norm_rope_enabled() noexcept { return false; }
inline void set_fast_head_norm_rope_for_test(int) noexcept {}
inline void launch_head_norm_rope_fast(const float*, int, const float*, float*, int, int, int, float, const float*,
                                       long long, int, float, const int*, int, const long long*, int, void*) {}
inline bool cuda_embed_gather_type_supported(uint32_t, int) noexcept { return false; }
inline void cuda_embed_gather(const void*, uint32_t, size_t, uint64_t, const int32_t*, float*, int, int, int, float,
                              void*) {}
inline void store_q8_rows_ring(const float*, const RowCaches&, int, const long long*, int, int, void*) {}
inline void store_f16_rows_ring(const float*, const RowHalves&, int, const long long*, int, int, void*) {}
inline bool flash_dec_g16_enabled() noexcept { return false; }
inline void set_flash_dec_g16_for_test(int) noexcept {}
inline bool muse_q8_decode_v2_enabled() noexcept { return false; }
inline void set_muse_q8_decode_v2_for_test(int) noexcept {}
inline bool attend_seqs_g16_plan(AttnSeqs&, float*, size_t, int, int, int, int, int, int) { return false; }
inline void attend_seqs_g16(const AttnSeqs&, int, int, int, float, int, int, void*) {}

#endif

// ---- CUDA-only declarations (inline stubs on Metal / SYCL / HIP / GFX906 / NO_GPU) ----
#if STRATA_POLY_MUSE_CUDA_KERNELS

/// True when CUDA device `dev` (or current device if < 0) is SM80+ and the binary contains SM80+ PTX.
bool muse_sm80_supported(int dev = -1) noexcept;

/// Active state of Muse Cascade Attention (active_cuda_tier_defaults().muse_cascade_attn or test override).
bool muse_cascade_attn_enabled() noexcept;

/// Test override for Muse Cascade Attention: -1 = tier default, 0 = OFF, 1 = ON.
void set_muse_cascade_attn_for_test(int mode) noexcept;

/// Active state of exact-FP32 multi-wave sk_pfx alignment in shared-prefix cascade attention
/// (active_cuda_tier_defaults().muse_cascade_wave_align or test override).
bool muse_cascade_wave_align_enabled() noexcept;

/// Test override for cascade multi-wave sk_pfx alignment: -1 = tier default, 0 = OFF, 1 = ON.
void set_muse_cascade_wave_align_for_test(int mode) noexcept;

/// 2-segment-safe FP16 variant of store_f16_at: subtracts pfx_len from *at + trow (skips if < 0).
void store_f16_at_pfx(const float* x, uint16_t* cache, int n, const long long* at, int rows, int ring,
                      int64_t pfx_len, void* stream);

/// Multi-CTA (1 CTA/row, 1 warp/32-float block) Q8_0 store for multi-seq step() with per-row pfx_len support.
void store_q8_rows_ring_pfx(const float* x, const MuseRowCachesPfx& caches, int n, const long long* at, int rows,
                            int ring, void* stream);

/// Multi-seq FP16 store with per-row pfx_len support.
void store_f16_rows_ring_pfx(const float* x, const MuseRowHalvesPfx& caches, int n, const long long* at, int rows,
                             int ring, void* stream);

/// Single-sequence 2-segment G=16 D=128 FlashDecoding (FP16 & Q8_0 2-stage cp.async).
/// Supports dynamic device `at` (CUDA Graph safe, rows 1..16) and arbitrary `rows >= 1` when `at == nullptr`
/// (internally chunked in blocks of <= 16 rows). Returns false only if hardware/shape/alignment/scratch fails.
bool attend_g16_2seg(const float* q, const uint16_t* pfx_k16, const uint16_t* pfx_v16, const uint16_t* sfx_k16,
                     const uint16_t* sfx_v16, const int8_t* pfx_kc, const uint16_t* pfx_ks, const int8_t* pfx_vc,
                     const uint16_t* pfx_vs, const int8_t* sfx_kc, const uint16_t* sfx_ks, const int8_t* sfx_vc,
                     const uint16_t* sfx_vs, bool is_q8, int64_t pfx_len, int64_t pos, int rows, float* score,
                     size_t score_floats, float* out, int dim, int n_head, int kv_heads, float scale, int window,
                     int ring, const long long* at, int room, void* stream);

bool attend_seqs_g16_2seg_plan(MuseSeqs2Seg& a, float* score, size_t score_floats, int dim, int n_head, int kv_heads,
                               int window, int ring);
void attend_seqs_g16_2seg(const MuseSeqs2Seg& a, int dim, int n_head, int kv_heads, float scale, int window, int ring,
                          void* stream);

/// Plans split factors (sk_pfx, sk_sfx) and assigns per-row scratch slices in `score` for a Cascade group.
/// Returns false if hardware/shape/alignment/scratch does not qualify (caller falls back to attend_seqs_g16_2seg).
bool muse_cascade_group_plan(MuseCascadeGroup& grp, float* score, size_t score_floats, int dim, int n_head,
                             int kv_heads);

/// Launches Kernel A (8-warp shared prefix), Kernel B (per-seq dynamic-at private suffix), and Kernel C (LSE join).
void muse_cascade_group_run(const MuseCascadeGroup& grp, int dim, int n_head, int kv_heads, float scale, void* stream);

/// Thin dispatch hook called from `kernels.cu::attend()` for G=16 D=128 FlashDecoding (FP16, Q8_0, Q8_0 v2).
/// Returns true if handled; false falls back to `kernels.cu`'s stock path unchanged.
bool try_attend_g16_muse(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos, int rows,
                         float* score, float* out, int dim, int n_head, int kv_heads, float scale, void* stream,
                         int window, int ring, bool whole, const long long* at, int room, size_t score_floats,
                         Kvq8 kq8, Kvq8 vq8, const float* sinks, float* ml_out);

/// Test-only direct launcher comparing the stock Q8_0 decode v2 kernel (`use_k64_m16=false`) against the
/// SM89-24G KEYS=64 / single-read M=16 Q8_0 decode v2 kernels (`use_k64_m16=true`, 57 splits).
bool attend_g16_q8_v2_sm89_for_test(const float* q, int64_t pos, int rows, float* score, float* out, int dim,
                                    int n_head, int kv_heads, float scale, void* stream, int ring,
                                    const long long* at, int room, size_t score_floats, Kvq8 kq8, Kvq8 vq8,
                                    const float* sinks, bool use_k64_m16);

/// Read-only test query for the current device's k64 dynamic SMEM initialization state (0=cold, 1=ready, -1=disabled).
int fdec_v2_k64_smem_state_for_test() noexcept;

/// Thin dispatch hook called from `kernels.cu::attend_batch()` for G=16 D=128 Flash128 V2 / Flash128 G16 (FP16 & Q8_0).
/// Returns true if handled; false falls back to `kernels.cu`'s stock path unchanged.
bool try_attend_batch_flash128_muse(const float* q, const uint16_t* kcache, const uint16_t* vcache, int64_t pos,
                                    int rows, float* out, int dim, int n_head, int kv_heads, float scale, void* stream,
                                    int window, int ring, Kvq8 kq8, Kvq8 vq8, const float* sinks);

/// Single-launch fused post-norm + residual add (+ optional strided DFlash2 tap store) + pre-norm + Q8_1 quantization
/// (n_embd <= 8192, n_embd % 32 == 0).
void muse_post_add_pre_rms_norm_q8_1(const float* y_in, const float* w_post, float post_eps,
                                     float* r, const float* w_pre, float pre_eps,
                                     float* xn, void* xq_q8_1, int n_embd, int rows, void* stream,
                                     float* tap_dst = nullptr, int64_t tap_stride = 0);

/// Single-launch fused post-norm + residual add (+ optional strided DFlash2 tap store) + pre-norm into FP32 `xn`
/// (n_embd <= 8192, n_embd % 32 == 0).
void muse_post_add_pre_rms_norm_f32(const float* y_in, const float* w_post, float post_eps,
                                    float* r, const float* w_pre, float pre_eps,
                                    float* xn, int n_embd, int rows, void* stream,
                                    float* tap_dst = nullptr, int64_t tap_stride = 0);

/// Single-launch CUDA fused residual add (optional) + RMSNorm into FP32 `xn` (zero HBM reload for n_embd <= 8192).
void add_rms_norm_f32(float* r, const float* add, const float* w, float* xn, int n_embd, int rows, float eps,
                      void* stream);

#else

inline bool muse_sm80_supported(int = -1) noexcept { return false; }
inline bool muse_cascade_attn_enabled() noexcept { return false; }
inline void set_muse_cascade_attn_for_test(int) noexcept {}
inline bool muse_cascade_wave_align_enabled() noexcept { return false; }
inline void set_muse_cascade_wave_align_for_test(int) noexcept {}
inline void store_f16_at_pfx(const float*, uint16_t*, int, const long long*, int, int, int64_t, void*) {}
inline void store_q8_rows_ring_pfx(const float*, const MuseRowCachesPfx&, int, const long long*, int, int, void*) {}
inline void store_f16_rows_ring_pfx(const float*, const MuseRowHalvesPfx&, int, const long long*, int, int, void*) {}
inline bool attend_g16_2seg(const float*, const uint16_t*, const uint16_t*, const uint16_t*, const uint16_t*,
                            const int8_t*, const uint16_t*, const int8_t*, const uint16_t*, const int8_t*,
                            const uint16_t*, const int8_t*, const uint16_t*, bool, int64_t, int64_t, int, float*,
                            size_t, float*, int, int, int, float, int, int, const long long*, int, void*) {
    return false;
}
inline bool attend_seqs_g16_2seg_plan(MuseSeqs2Seg&, float*, size_t, int, int, int, int, int) { return false; }
inline void attend_seqs_g16_2seg(const MuseSeqs2Seg&, int, int, int, float, int, int, void*) {}
inline bool muse_cascade_group_plan(MuseCascadeGroup&, float*, size_t, int, int, int) { return false; }
inline void muse_cascade_group_run(const MuseCascadeGroup&, int, int, int, float, void*) {}
inline bool try_attend_g16_muse(const float*, const uint16_t*, const uint16_t*, int64_t, int, float*, float*, int, int,
                                int, float, void*, int, int, bool, const long long*, int, size_t, Kvq8, Kvq8,
                                const float*, float*) {
    return false;
}
inline bool attend_g16_q8_v2_sm89_for_test(const float*, int64_t, int, float*, float*, int, int, int, float, void*,
                                           int, const long long*, int, size_t, Kvq8, Kvq8, const float*, bool) {
    return false;
}
inline int fdec_v2_k64_smem_state_for_test() noexcept { return 0; }
inline bool try_attend_batch_flash128_muse(const float*, const uint16_t*, const uint16_t*, int64_t, int, float*, int,
                                           int, int, float, void*, int, int, Kvq8, Kvq8, const float*) {
    return false;
}
inline void muse_post_add_pre_rms_norm_q8_1(const float*, const float*, float, float*, const float*, float, float*,
                                            void*, int, int, void*, float* = nullptr, int64_t = 0) {}
inline void muse_post_add_pre_rms_norm_f32(const float*, const float*, float, float*, const float*, float, float*, int,
                                           int, void*, float* = nullptr, int64_t = 0) {}
inline void add_rms_norm_f32(float*, const float*, const float*, float*, int, int, float, void*) {}

#endif

}  // namespace strata::poly
