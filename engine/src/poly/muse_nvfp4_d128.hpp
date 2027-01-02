// src/poly/muse_nvfp4_d128.hpp - Opt-in CUDA SM80+ Tensor-Core NVFP4-G16 D=128 G=16 attention,
// 2-segment KV CoW, multi-sequence decode, and 8-warp Shared-Prefix Cascade Attention kernels
// for Muse Glimmer 1.5 (`--kv nvfp4`); graduated ON for sm120-96g-linux autotune (override STRATA_CUDA_MUSE_NVFP4_D128=0|1).
//
// All declarations live inside engine/src/poly/ to preserve 0-byte diff on upstream Strata core headers.
// Compiles cleanly as no-op stubs on Metal / SYCL / HIP / GFX906 / NO_GPU.
#pragma once

#include "muse_kernels.hpp"

#include <cstddef>
#include <cstdint>

namespace strata::poly::muse_nvfp4_d128 {

struct RowsPfx {
    static constexpr int kMax = RowCaches::kMax;
    uint8_t* k[kMax] = {};
    uint8_t* v[kMax] = {};
    long long pfx_len[kMax] = {};
};

struct Seqs2Seg {
    static constexpr int kMax = AttnSeqs::kMax;
    int n = 0;
    const float* q[kMax] = {};
    float* out[kMax] = {};
    float* score[kMax] = {};
    const uint8_t* sfx_k[kMax] = {};
    const uint8_t* sfx_v[kMax] = {};
    const uint8_t* pfx_k[kMax] = {};
    const uint8_t* pfx_v[kMax] = {};
    const long long* at[kMax] = {};
    long long pfx_len[kMax] = {};
    int keys[kMax] = {};
    int tokens[kMax] = {};
};

struct CascadeGroup {
    static constexpr int kMaxRows = 256;
    const uint8_t* pfx_k = nullptr;
    const uint8_t* pfx_v = nullptr;
    int64_t pfx_len = 0;

    int n_rows = 0;
    const float* q[kMaxRows] = {};
    float* out[kMaxRows] = {};
    float* part[kMaxRows] = {};

    int n_seqs = 0;
    const uint8_t* sfx_k[kMaxRows] = {};
    const uint8_t* sfx_v[kMaxRows] = {};
    const long long* at[kMaxRows] = {};
    int seq_row0[kMaxRows] = {};
    int seq_tokens[kMaxRows] = {};
    int seq_sfx_sized[kMaxRows] = {};

    int sk_pfx = 1;
    int sk_sfx = 1;
    void* d_desc = nullptr;
};

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_HIP_GFX906) || defined(STRATA_NO_GPU)

inline bool enabled() noexcept { return false; }
inline void set_enabled_for_test(int) noexcept {}
inline int override_for_test() noexcept { return -1; }
inline int env_value() noexcept { return -1; }
inline bool prewarm_fdec_wave(void* = nullptr) noexcept { return false; }

inline void store_rows_pfx(const float*, const float*, const RowsPfx&, int, int, const long long*, int, void*) {}

inline bool fattn_2seg(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int64_t, int64_t,
                       int, float*, size_t, float*, int, int, int, float, void*) {
    return false;
}

inline bool fdec_2seg(const float*, const uint8_t*, const uint8_t*, const uint8_t*, const uint8_t*, int64_t, int64_t,
                      int, float*, size_t, float*, int, int, int, float, const long long*, int, void*) {
    return false;
}

inline bool attend_seqs_2seg_plan(Seqs2Seg&, float*, size_t, int, int, int) { return false; }
inline void attend_seqs_2seg(const Seqs2Seg&, int, int, int, float, void*) {}

inline bool cascade_group_plan(CascadeGroup&, float*, size_t, int, int, int) { return false; }
inline void cascade_group_run(const CascadeGroup&, int, int, int, float, void*) {}

#else

/// True when STRATA_CUDA_MUSE_NVFP4_D128 is enabled via test override, explicit env (=1),
/// or active CUDA tier default (sm120-96g-linux Muse-Glimmer autotune).
bool enabled() noexcept;

/// Test override for STRATA_CUDA_MUSE_NVFP4_D128: -1 = read env/tier default, 0 = force OFF, 1 = force ON.
void set_enabled_for_test(int mode) noexcept;

/// Returns current test override (-1, 0, or 1).
int override_for_test() noexcept;

/// Returns cached tri-state STRATA_CUDA_MUSE_NVFP4_D128 env value (-1 unset/empty, 0 falsy, 1 truthy).
int env_value() noexcept;

/// Pre-warms the opt-in 50 KiB dynamic SMEM attribute for fdec_2seg wave k64 outside CUDA Graph capture.
/// Returns true iff wave k64 is enabled and its opt-in SMEM attribute is ready on the active device.
bool prewarm_fdec_wave(void* stream = nullptr) noexcept;

/// Fused multi-row NVFP4-G16 K/V store for multi-seq step() with per-row pfx_len CoW protection.
void store_rows_pfx(const float* k, const float* v, const RowsPfx& caches, int n_kv, int head_dim, const long long* at,
                    int rows, void* stream);

/// Causal D=128 G=16 prefill over 1-segment or 2-segment NVFP4-G16 KV with adaptive Split-K.
bool fattn_2seg(const float* q, const uint8_t* pfx_k, const uint8_t* pfx_v, const uint8_t* sfx_k, const uint8_t* sfx_v,
                int64_t pfx_len, int64_t pos, int rows, float* score, size_t score_floats, float* out, int dim,
                int n_head, int kv_heads, float scale, void* stream);

/// Causal D=128 G=16 decode (and chunked 16-row prefill when at==nullptr) over 1-segment or 2-segment NVFP4-G16 KV.
/// CUDA Graph capturable when at != nullptr (rows <= 16, static 26 KiB SMEM).
bool fdec_2seg(const float* q, const uint8_t* pfx_k, const uint8_t* pfx_v, const uint8_t* sfx_k, const uint8_t* sfx_v,
               int64_t pfx_len, int64_t pos, int rows, float* score, size_t score_floats, float* out, int dim,
               int n_head, int kv_heads, float scale, const long long* at, int room, void* stream);

/// Plans per-sequence Split-K scratch slices in `score` for multi-sequence 2-segment NVFP4-G16 decode.
bool attend_seqs_2seg_plan(Seqs2Seg& a, float* score, size_t score_floats, int dim, int n_head, int kv_heads);

/// Launches multi-sequence 2-segment NVFP4-G16 D=128 G=16 decode (and LSE join when max_splits > 1).
void attend_seqs_2seg(const Seqs2Seg& a, int dim, int n_head, int kv_heads, float scale, void* stream);

/// Plans split factors (sk_pfx, sk_sfx) and per-row scratch slices in `score` for an NVFP4 Cascade group.
bool cascade_group_plan(CascadeGroup& grp, float* score, size_t score_floats, int dim, int n_head, int kv_heads);

/// Launches Kernel A (8-warp shared NVFP4 prefix), Kernel B (dynamic-at private NVFP4 suffix), and Kernel C (LSE join).
void cascade_group_run(const CascadeGroup& grp, int dim, int n_head, int kv_heads, float scale, void* stream);

#endif

}  // namespace strata::poly::muse_nvfp4_d128
