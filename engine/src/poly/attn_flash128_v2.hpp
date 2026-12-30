// src/poly/attn_flash128_v2.hpp - Opt-in Blackwell/Ampere+ Flash128 V2 prompt attention kernels (G=16, D=128)
// for FP16 and Q8_0 KV caches (STRATA_POLY_FLASH128_V2=0|1|2, default OFF=0).
//
// Modes:
//   0 = OFF (default; caller runs unmodified baseline attn_flash128_kernel)
//   1 = safe:
//         FP16 KV: V1_FASTEXP_EDGE_F16 (8W, 68 KiB dbl-buf cp.async, fast_exp2 + hoisted interior/edge mask; sm_80+)
//         Q8_0 KV: V7A_V2_Q8_INT8_QK_F16ACC_PV_8W (8W, 42.5 KiB 2-stage K + CTA-coop V->FP16 swz16 SMEM `vh_f16` +
//                  ks->FP32, INT8 m16n8k32 QK^T + FP16-acc m16n8k16 PV -> FP32 O + Global Split-K; sm_80+)
//   2 = fp8 (Blackwell/Ada sm_89+; cleanly falls back to mode 1 on sm_80..sm_86):
//         FP16 KV: V5_FP8_F32ACC_8W (8W, 48 KiB overlapped cp.async + dynamic per-tile K/V scaling -> E4M3 SMEM,
//                  m16n8k32.f32.e4m3.e4m3.f32 for both QK^T and PV + Global Split-K)
//         Q8_0 KV: V5_Q8_TO_FP8_8W (8W, 33 KiB overlapped raw int8+scales cp.async + dynamic per-tile K/V scaling ->
//                  E4M3 SMEM, m16n8k32.f32.e4m3.e4m3.f32 for both QK^T and PV + Global Split-K)
//
// Split-K scratch is allocated lazily per device with VRAM headroom checks (256 MiB floor) and released via
// release_scratch() in Engine::end_read() and Engine::~Engine(). Compiles cleanly as a no-op stub on HIP/Metal/SYCL.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly::attn_flash128_v2 {

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_HIP_GFX906) || defined(STRATA_NO_GPU)

inline int mode() noexcept { return 0; }
inline void set_mode_for_test(int) noexcept {}
inline void set_force_splitk_for_test(int) noexcept {}
inline bool device_supported_safe() noexcept { return false; }
inline bool device_supported_fp8() noexcept { return false; }

inline bool try_launch(const float*, const uint16_t*, const uint16_t*, float*, int, int, int, int64_t, float, int, int,
                       const float*, float, const int8_t*, const uint16_t*, size_t, size_t, const int8_t*,
                       const uint16_t*, size_t, size_t, void*) noexcept {
    return false;
}

inline bool try_launch_2seg(const float*, const uint16_t*, const uint16_t*, float*, int, int, int, int64_t, float, int,
                            int, const float*, float, const int8_t*, const uint16_t*, size_t, size_t, const int8_t*,
                            const uint16_t*, size_t, size_t, const uint16_t*, const uint16_t*, const int8_t*,
                            const uint16_t*, const int8_t*, const uint16_t*, int64_t, void*) noexcept {
    return false;
}

inline void release_scratch(int = -1) noexcept {}
inline size_t scratch_bytes(int = -1) noexcept { return 0; }

#else

/// Active requested mode from test override or STRATA_POLY_FLASH128_V2 env (0=off, 1=safe, 2=fp8).
int mode() noexcept;

/// Test override for STRATA_POLY_FLASH128_V2: -1 = read env, 0 = off, 1 = safe, 2 = fp8.
void set_mode_for_test(int mode) noexcept;

/// Test override for Split-K factor on Global (window == 0): 0 = auto, 2..16 = force split factor.
void set_force_splitk_for_test(int sk) noexcept;

/// True when active CUDA device supports mode 1 (sm >= 80, non-HIP).
bool device_supported_safe() noexcept;

/// True when active CUDA device supports mode 2 FP8 TC (sm >= 89, non-HIP).
bool device_supported_fp8() noexcept;

/// Attempts to dispatch Flash128 V2 for causal G=16, D=128 attention (FP16 or Q8_0 KV).
/// Returns false without modifying `out` when mode == 0, unsupported hardware/shape, rows < 256 (or < 16 for
/// Global pos >= 4096), sinks != nullptr, softcap > 0, stream is capturing a CUDA Graph, or alignment fails.
bool try_launch(const float* q, const uint16_t* kcache, const uint16_t* vcache, float* out, int rows, int n_head,
                int kv_heads, int64_t pos, float scale, int window, int ring, const float* sinks, float softcap,
                const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss, const int8_t* vcodes,
                const uint16_t* vscales, size_t vrs, size_t vss, void* stream) noexcept;

/// 2-segment KV CoW variant of try_launch (FP16 and Q8_0 KV, Mode 1 and Mode 2, Global Split-K).
/// When pfx_len <= 0, forwards directly to single-segment path with zero overhead.
/// When pfx_len > 0 (requires window == 0 && ring == 0), keys < pfx_len read pfx_*[key] and
/// keys >= pfx_len read sfx[key - pfx_len].
bool try_launch_2seg(const float* q, const uint16_t* kcache, const uint16_t* vcache, float* out, int rows, int n_head,
                     int kv_heads, int64_t pos, float scale, int window, int ring, const float* sinks, float softcap,
                     const int8_t* kcodes, const uint16_t* kscales, size_t krs, size_t kss, const int8_t* vcodes,
                     const uint16_t* vscales, size_t vrs, size_t vss, const uint16_t* pfx_kcache,
                     const uint16_t* pfx_vcache, const int8_t* pfx_kcodes, const uint16_t* pfx_kscales,
                     const int8_t* pfx_vcodes, const uint16_t* pfx_vscales, int64_t pfx_len, void* stream) noexcept;

/// Frees reusable Split-K scratch on `device` (`device < 0` uses active CUDA device).
/// Safe to call from Engine::end_read() and Engine::~Engine().
void release_scratch(int device = -1) noexcept;

/// Current allocated Split-K scratch bytes on `device` (`device < 0` uses active CUDA device).
size_t scratch_bytes(int device = -1) noexcept;

#endif

}  // namespace strata::poly::attn_flash128_v2
