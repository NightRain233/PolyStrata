// src/poly/prefill_nvfp4_gemm.hpp - Opt-in Blackwell sm_120+ cuBLASLt dynamic NVFP4 (VEC16_UE4M3)
// dense prefill GEMM (STRATA_POLY_NVFP4_PREFILL=0|1, default from active CUDA tier defaults).
//
// Accelerates quantized dense prefill projections (Q4_K, Q5_K, Q6_K, Q8_0) on NVIDIA Blackwell GPUs (CC >= 12.0,
// CUDA >= 12.8 cuBLASLt) by fusing GGUF weight dequant directly into NVFP4 (E2M1 + 128x4-swizzled UE4M3
// block-16 scales), quantizing FP32 activations (or fused Norm/SwiGLU gate*up) with zero-copy SameX epoch reuse,
// and dispatching native Blackwell FP4 Tensor Core GEMMs.
//
// Scratch buffers are allocated lazily with VRAM headroom checks and freed via release_scratch() in Engine::end_read()
// so decode pays 0 bytes of VRAM overhead unless kept via tier default (>= 4 GiB free) or test override.
// Compiles cleanly as a no-op stub on Metal, SYCL, HIP, GFX906, NO_GPU, and CUDA < 12.8.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::nvfp4_prefill {

/// Metadata for one cuBLASLt heuristic candidate used by NVFP4 algorithm selection.
struct Nvfp4AlgoCand {
    bool valid = false;
    size_t workspace_bytes = 0;
    int splitk_num = 1;
};

/// Deterministic non-timed NVFP4 fallback selector:
/// - When `no_streamk == true`: Pass 0 = (ws==0 && sk==1); Pass 1 = (ws==0 && sk>=0);
///   Pass 2 = (ws==0); Pass 3 = any valid (ws <= ws_bytes).
/// - When `no_streamk == false`: Pass 0 = (ws==0); Pass 1 = any valid (ws <= ws_bytes).
/// Returns the winning candidate index in [0, count), or -1 if none qualify.
inline int select_nvfp4_fallback_algo_index(const Nvfp4AlgoCand* cands, int count, size_t ws_bytes,
                                            bool no_streamk) noexcept {
    if (!cands || count <= 0) return -1;
    if (no_streamk) {
        for (int pass = 0; pass < 4; ++pass) {
            for (int i = 0; i < count; ++i) {
                if (!cands[i].valid || cands[i].workspace_bytes > ws_bytes) continue;
                if (pass == 0 && !(cands[i].workspace_bytes == 0u && cands[i].splitk_num == 1)) continue;
                if (pass == 1 && !(cands[i].workspace_bytes == 0u && cands[i].splitk_num >= 0)) continue;
                if (pass == 2 && !(cands[i].workspace_bytes == 0u)) continue;
                return i;
            }
        }
        return -1;
    }
    for (int pass = 0; pass < 2; ++pass) {
        const bool want_ws_zero = (pass == 0);
        for (int i = 0; i < count; ++i) {
            if (!cands[i].valid || cands[i].workspace_bytes > ws_bytes) continue;
            if ((cands[i].workspace_bytes == 0u) != want_ws_zero) continue;
            return i;
        }
    }
    return -1;
}

/// Collect up to `max_out` candidate indices for NVFP4 timed benchmarking when `no_streamk == true`:
/// skips `splitk_num < 0` (Stream-K) whenever at least one valid `splitk_num >= 0` candidate exists.
inline int collect_nvfp4_no_streamk_timed_indices(const Nvfp4AlgoCand* cands, int count, size_t ws_bytes,
                                                  int* out_indices, int max_out) noexcept {
    if (!cands || count <= 0 || !out_indices || max_out <= 0) return 0;
    bool has_nonneg_sk = false;
    for (int i = 0; i < count; ++i) {
        if (cands[i].valid && cands[i].workspace_bytes <= ws_bytes && cands[i].splitk_num >= 0) {
            has_nonneg_sk = true;
            break;
        }
    }
    int n_out = 0;
    for (int i = 0; i < count && n_out < max_out; ++i) {
        if (!cands[i].valid || cands[i].workspace_bytes > ws_bytes) continue;
        if (has_nonneg_sk && cands[i].splitk_num < 0) continue;
        out_indices[n_out++] = i;
    }
    return n_out;
}

/// Projection shape descriptor for exact per-projection prefill scratch preallocation.
struct PreallocProj {
    int n_in = 0;
    int n_out = 0;
    bool uses_y_bf16 = true;
};

/// Monotonic throttle for automatic `cudaMemGetInfo()` headroom checks inside `release_scratch()`.
/// Only re-queries live free VRAM when `>= kIntervalNs` (5 seconds) have elapsed since the last healthy check,
/// caching the last healthy decision; resets whenever scratch is freed or explicitly invalidated.
struct KeepScratchHeadroomThrottle {
    static constexpr int64_t kIntervalNs = int64_t(5) * 1000 * 1000 * 1000;

    bool has_healthy_check = false;
    int64_t last_healthy_ns = 0;

    bool can_skip_check(int64_t now_ns) const noexcept {
        if (!has_healthy_check) return false;
        const int64_t elapsed = now_ns - last_healthy_ns;
        return elapsed >= 0 && elapsed < kIntervalNs;
    }

    void record_check(int64_t now_ns, bool healthy) noexcept {
        if (healthy) {
            has_healthy_check = true;
            last_healthy_ns = now_ns;
        } else {
            reset();
        }
    }

    void reset() noexcept {
        has_healthy_check = false;
        last_healthy_ns = 0;
    }
};

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_HIP_GFX906) || defined(STRATA_NO_GPU)

inline bool device_supported() noexcept { return false; }
inline int nvfp4_mode() noexcept { return 0; }
inline bool enabled() noexcept { return false; }
inline void set_nvfp4_override(int) noexcept {}

inline bool keep_scratch_enabled() noexcept { return false; }
inline void set_keep_scratch_override(int) noexcept {}
inline bool nvfp4_no_streamk_enabled() noexcept { return false; }
inline void set_nvfp4_no_streamk_override(int) noexcept {}
inline int nvfp4_gu_tile_n() noexcept { return 0; }
inline void set_nvfp4_gu_tile_n_override(int) noexcept {}
inline int nvfp4_min_rows() noexcept { return 256; }
inline void set_nvfp4_min_rows_override(int) noexcept {}
inline bool fuse_norm_enabled() noexcept { return false; }
inline void set_fuse_norm_override(int) noexcept {}

inline bool takes(int, int, int, int) noexcept { return false; }
inline void warm(void* = nullptr) noexcept {}
inline bool preallocate(int, const PreallocProj*, size_t, void* = nullptr) noexcept { return false; }
inline bool preallocate(int, int, int, void* = nullptr) noexcept { return false; }

inline bool run(int, const void*, const float*, float*, int, int, int, void*, uint64_t = 0, float = 1.0f) {
    return false;
}
inline bool run_ffn_swiglu(int, const void*, float, int, const void*, float, int, const void*, float, const float*,
                           void*, size_t, void*, size_t, float*, int, int, int, int, void*, uint64_t = 0) {
    return false;
}
inline bool run_swiglu_down(int, const void*, const float*, const float*, float*, int, int, int, void*,
                            float = 1.0f) {
    return false;
}

inline void invalidate_x_cache() noexcept {}
inline void release_scratch(int = -1) noexcept {}
inline void force_release_scratch(int = -1) noexcept {}
inline void release_all(int = -1) noexcept {}
inline size_t scratch_bytes(int = -1) noexcept { return 0; }

inline bool can_fuse_norm_nvfp4(uint32_t, int, int, int) noexcept { return false; }
inline bool prepare_external_x_nvfp4(int, int, int, float, uint8_t**, uint8_t**, int*, void*) noexcept {
    return false;
}
inline void commit_external_x_nvfp4(int, const void*, int, int, float, void*, uint64_t = 0) noexcept {}
inline bool muse_post_add_pre_rms_norm_nvfp4_launch(int, const float*, const float*, float, float*, const float*,
                                                    float, const void*, int, int, float, uint64_t, void*) noexcept {
    return false;
}
inline bool add_rms_norm_nvfp4_launch(int, float*, const float*, const float*, float, const void*, int, int, float,
                                      uint64_t, void*) noexcept {
    return false;
}

#else

/// True when compiled with CUDA >= 12.8 cuBLASLt NVFP4 support and the active CUDA GPU is sm_120+ (ignores env).
bool device_supported() noexcept;

/// Active dynamic NVFP4 prefill mode: 0 = OFF, 1 = ON.
/// Precedence: test override -> STRATA_POLY_NVFP4_PREFILL env -> active_cuda_tier_defaults().nvfp4_prefill_mode > 0.
int nvfp4_mode() noexcept;

/// True when `device_supported()` and `nvfp4_mode() > 0`.
bool enabled() noexcept;

/// Test override for NVFP4 prefill: -1 = read env/tier default, 0 = force OFF, >= 1 = force ON.
void set_nvfp4_override(int mode) noexcept;

/// True when reusable prefill scratch is retained across `release_scratch()` calls
/// (C++ test override wins; unset falls back to active_cuda_tier_defaults().nvfp4_keep_scratch).
bool keep_scratch_enabled() noexcept;
void set_keep_scratch_override(int mode) noexcept;

/// True when cuBLASLt Stream-K (`SPLITK_NUM < 0`) candidates are rejected for NVFP4 GEMMs
/// (C++ test override wins; unset falls back to active_cuda_tier_defaults().nvfp4_no_streamk).
bool nvfp4_no_streamk_enabled() noexcept;
void set_nvfp4_no_streamk_override(int mode) noexcept;

/// Effective N-strip tile height for large NVFP4 projections (C++ test override or active_cuda_tier_defaults()).
/// Returns 0 (disabled) or a multiple of 128 >= 1024.
int nvfp4_gu_tile_n() noexcept;
void set_nvfp4_gu_tile_n_override(int tile_n) noexcept;

/// Effective minimum rows for NVFP4 `takes()` (C++ test override or active_cuda_tier_defaults()).
/// Returns 256 when unset/0, otherwise clamped to [128, 256].
int nvfp4_min_rows() noexcept;
void set_nvfp4_min_rows_override(int min_rows) noexcept;

/// True when single-launch fused Norm -> NVFP4 quantization is enabled (default true; C++ test override only).
bool fuse_norm_enabled() noexcept;
void set_fuse_norm_override(int mode) noexcept;

/// True when `enabled()` and the matrix type/shape is eligible:
///   - ggml_type in {12 (Q4_K), 13 (Q5_K), 14 (Q6_K), 8 (Q8_0)}
///   - rows >= nvfp4_min_rows() (in [128, 256]), n_in >= 512, (n_in % 256) == 0, n_out >= 256, (n_out % 128) == 0
bool takes(int ggml_type, int n_in, int n_out, int rows) noexcept;

/// Eagerly initializes cuBLASLt, loads Blackwell NVFP4 kernels/cubins, and frees all temporary warm buffers so the
/// first prefill prompt incurs zero cold-start stall and 0 bytes decode VRAM.
void warm(void* stream = nullptr) noexcept;

/// Pre-allocates high-water prefill scratch buffers (`ws`, `x_fp4`, `x_sf`, `w_fp4`, `w_sf`, `y_bf16`) sized to the
/// exact maximum across `projs[0..n_projs)` for `max_rows` using a single `cudaMemGetInfo` check (enforcing a 4 GiB
/// headroom floor when auto-promoted, or 96 MiB when explicitly overridden).
bool preallocate(int max_rows, const PreallocProj* projs, size_t n_projs, void* stream = nullptr) noexcept;

/// Convenience overload for a single projection `{max_in, max_out, /*uses_y_bf16=*/true}`.
bool preallocate(int max_rows, int max_in, int max_out, void* stream = nullptr) noexcept;

/// Computes y[rows, n_out] = scale * (x[rows, n_in] * W[n_out, n_in]^T) via Blackwell cuBLASLt NVFP4 (VEC16_UE4M3).
/// Returns false without modifying `y` if unsupported, capturing a CUDA Graph, or VRAM headroom is insufficient.
bool run(int ggml_type, const void* w, const float* x, float* y, int n_in, int n_out, int rows, void* stream,
         uint64_t same_x_epoch = 0, float scale = 1.0f);

/// Fused dense SwiGLU FFN via Blackwell NVFP4:
///   y[rows, n_out] = down_scale * ((silu(gate_scale * (x * W_gate^T)) * (up_scale * (x * W_up^T))) * W_down^T)
/// Writes `gate` and `up` directly as CUDA_R_16BF into caller's scratch buffers (`g_scratch`, `u_scratch`, padded to
/// `rows_pad16 = (rows + 15) & ~15`), fuses BF16 SwiGLU directly into NVFP4, and runs `down` into FP32 `y`.
bool run_ffn_swiglu(int gate_type, const void* w_gate, float gate_scale, int up_type, const void* w_up,
                    float up_scale, int down_type, const void* w_down, float down_scale, const float* x,
                    void* g_scratch, size_t g_bytes, void* u_scratch, size_t u_bytes, float* y, int n_in, int n_ff,
                    int n_out, int rows, void* stream, uint64_t same_x_epoch = 0);

/// Fused SwiGLU -> NVFP4 + down-projection:
///   y[rows, n_embd] = scale * ((silu(gate) * up) * W_down[n_embd, n_ff]^T)
bool run_swiglu_down(int ggml_type, const void* w_down, const float* gate, const float* up, float* y, int n_ff,
                     int n_embd, int rows, void* stream, float scale = 1.0f);

/// Invalidates any cached SameX quantized activation on the active device.
void invalidate_x_cache() noexcept;

/// Frees reusable prefill scratch buffers on `device` (`device < 0` uses active device). Call from Engine::end_read()
/// so decode pays 0 bytes VRAM unless retained via test override or auto-promoted with >= 4 GiB live free VRAM.
void release_scratch(int device = -1) noexcept;

/// Unconditionally frees all reusable prefill scratch on `device` (`device < 0` uses active device),
/// bypassing keep_scratch_enabled(), for dense elastic VRAM shed.
void force_release_scratch(int device = -1) noexcept;

/// Releases all transient scratch buffers on `device` (`device < 0` uses active device). Call from Engine::~Engine().
void release_all(int device = -1) noexcept;

/// Current allocated prefill scratch bytes on `device` (`device < 0` uses active CUDA device).
size_t scratch_bytes(int device = -1) noexcept;

/// True when fused Norm -> NVFP4 activation quantization can replace FP32 `xn` write + quant_f32_to_nvfp4
/// for a projection of type `next_w_type` and shape `(rows, n_in, n_out)`.
bool can_fuse_norm_nvfp4(uint32_t next_w_type, int rows, int n_in, int n_out) noexcept;

/// Ensures `DeviceState` NVFP4 activation scratch is allocated and cross-stream synced for `rows x k`, returning
/// device pointers `(out_x_fp4, out_x_sf)` and `out_k_sc_pad`.
bool prepare_external_x_nvfp4(int device, int rows, int k, float x_cap, uint8_t** out_x_fp4, uint8_t** out_x_sf,
                              int* out_k_sc_pad, void* stream) noexcept;

/// Registers externally quantized NVFP4 activations in the per-device SameX cache under `x_tag`.
void commit_external_x_nvfp4(int device, const void* x_tag, int rows, int k, float x_cap, void* stream,
                             uint64_t same_x_epoch = 0) noexcept;

/// Single-launch fused Muse post-norm + residual add + pre-norm + NVFP4 quantization directly into `DeviceState`
/// scratch (0-ULP bit-exact to `muse_post_add_pre_rms_norm_f32` + `quant_f32_to_nvfp4_kernel`).
bool muse_post_add_pre_rms_norm_nvfp4_launch(int device, const float* y_in, const float* w_post, float post_eps,
                                             float* r, const float* w_pre, float pre_eps, const void* x_tag,
                                             int n_embd, int rows, float x_cap, uint64_t same_x_epoch,
                                             void* stream) noexcept;

/// Single-launch fused residual add (optional, when `add != nullptr`) + RMSNorm + NVFP4 quantization directly into
/// `DeviceState` scratch (0-ULP bit-exact to `add_rms_norm_f32` + `quant_f32_to_nvfp4_kernel`).
bool add_rms_norm_nvfp4_launch(int device, float* r, const float* add, const float* w, float eps, const void* x_tag,
                               int n_embd, int rows, float x_cap, uint64_t same_x_epoch, void* stream) noexcept;

#endif

/// Effective minimum rows for the currently active prefill path (`nvfp4_min_rows()` when NVFP4 is active, else 256).
inline int min_rows_active() noexcept {
    return (nvfp4_mode() > 0) ? nvfp4_min_rows() : 256;
}

}  // namespace strata::poly::nvfp4_prefill
