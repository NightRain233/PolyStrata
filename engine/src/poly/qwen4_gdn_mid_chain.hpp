// src/poly/qwen4_gdn_mid_chain.hpp - Cross-generation CUDA SM80+/SM120 persistent 1-kernel
// GDN read-only mid-chain (q8_planes wqkv_gate+beta_alpha + conv4/SiLU/L2/gates/recurrence +
// RMSNorm*sigmoid/Q8_1 + q8_planes wo).
//
// Pure C++17 header with zero CUDA, OS, or heavy headers. Unconditionally inline-false stubs
// on Metal, HIP, and SYCL.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Maximum verify-window tokens supported by the persistent GDN mid-chain kernel.
inline constexpr int kGdnMidChainMaxRows = 8;

/// Supported dynamic CTA grid range (clamped to device multiprocessor count).
inline constexpr int kGdnMidChainMinCtas = 64;
inline constexpr int kGdnMidChainMaxCtas = 256;

/// uint32_t flag slots required per GDN layer:
///   [0..771]    Phase-1 tile flags (st_rel = epoch)
///   [772]       rec32 completion counter (red_rel_inc; synced by rec128 CTA 0 to epoch * 32)
///   [773..900]  rec128 per-Rec-CTA completion flags (st_rel = epoch)
///   [901..1028] rec128 per-sibling sq-ready flags (st_rel = epoch)
///   [1029..1031] padding (16B alignment for sq buffer)
///   [1032..2055] rec128 partial sum-of-squares fp32 buffer (32 heads * 4 splits * 8 rows)
inline constexpr int kGdnMidChainFlagsPerLayer = 2056;

/// Arguments for a single Qwen4 GDN layer read-only mid-chain pass (T = 1..8).
/// All q8_planes weight buffers, xq_in, and yq must be 16-byte aligned.
struct GdnMidChainArgs {
    const void* wqg_planes = nullptr;  ///< q8_planes [12288 x 2048]
    const void* wba_planes = nullptr;  ///< q8_planes [64 x 2048]
    const void* wo_planes = nullptr;   ///< q8_planes [2048 x 4096]
    const float* conv_w = nullptr;     ///< [8192 x 4] fp32
    const float* past = nullptr;       ///< [8192 x 3] fp32 (read-only)
    const float* dt = nullptr;         ///< [32] fp32
    const float* a = nullptr;          ///< [32] fp32
    const float* state = nullptr;      ///< [32 x 128 x 128] fp32 (read-only)
    const float* o_norm = nullptr;     ///< [128] fp32
    const void* xq_in = nullptr;       ///< Q8_1 [rows, 2048/32]
    float* qkv_gate = nullptr;         ///< [rows, 12288] fp32
    float* beta_alpha = nullptr;       ///< [rows, 64] fp32
    float* ro_raw_qkv = nullptr;       ///< [rows, 8192] fp32
    float* qkv_out = nullptr;          ///< [rows, 8192] fp32
    float* alpha_out = nullptr;        ///< [rows, 32] fp32
    float* beta_out = nullptr;         ///< [rows, 32] fp32
    void* yq = nullptr;                ///< Q8_1 [rows, 4096/32]
    float* bo = nullptr;               ///< [rows, 2048] fp32
    uint32_t* flags = nullptr;         ///< [kGdnMidChainFlagsPerLayer] uint32_t (zeroed before epoch=1)
    uint32_t epoch = 1u;               ///< monotonically increasing non-zero epoch < 2^27 (1 after memset 0; avoids rec32 epoch*32 wrap)
    int rows = 0;                      ///< verify tokens in [1..kGdnMidChainMaxRows]
    float eps = 1e-6f;                 ///< RMSNorm / L2 epsilon
    int grid_override = 0;             ///< test-only explicit CTA count (0 = auto clamp(mp_count, 64, 256))
    bool residency_verified = false;   ///< true only when caller verified all_cached() && !split_ (gates rec128)
};

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__) || \
    defined(STRATA_POLY_NO_SM80_CUDA)

inline bool gdn_mid_chain_supported(int, int, int, int, int) noexcept { return false; }
inline bool gdn_mid_chain_warm(int = -1) noexcept { return false; }
inline bool gdn_mid_chain_run(const GdnMidChainArgs&, void*) noexcept { return false; }
inline uint64_t gdn_mid_chain_rec32_launches_for_test() noexcept { return 0; }
inline uint64_t gdn_mid_chain_rec128_launches_for_test() noexcept { return 0; }
inline void gdn_mid_chain_reset_launch_counts_for_test() noexcept {}
inline bool gdn_mid_chain_rec128_compiled_for_test(int = -1) noexcept { return false; }

#else

/// True iff `device` (or active CUDA device if < 0) is SM80+, has >= kGdnMidChainMinCtas
/// multiprocessors, sufficient dynamic opt-in shared memory, and geometry matches Qwen4 GDN
/// (n_embd=2048, k_heads=16, v_heads=32, s_dim=128).
bool gdn_mid_chain_supported(int device, int n_embd, int k_heads, int v_heads, int s_dim) noexcept;

/// Pre-warms dynamic shared memory opt-in attribute outside CUDA Graph capture.
/// Returns true iff the kernel is ready to launch on `device` (or active device if < 0).
bool gdn_mid_chain_warm(int device = -1) noexcept;

/// Launches the persistent 1-kernel GDN mid-chain on `stream`.
/// Capture-safe: never calls cudaFuncSetAttribute during CUDA Graph capture; fails closed (returns
/// false without launching) if preconditions are unmet or device was not warmed before capture.
bool gdn_mid_chain_run(const GdnMidChainArgs& args, void* stream) noexcept;

/// Test-only host-side launch counters and SM90+ PTX/cubin probe verifying rec32 vs rec128 dispatch routing.
uint64_t gdn_mid_chain_rec32_launches_for_test() noexcept;
uint64_t gdn_mid_chain_rec128_launches_for_test() noexcept;
void gdn_mid_chain_reset_launch_counts_for_test() noexcept;
bool gdn_mid_chain_rec128_compiled_for_test(int device = -1) noexcept;

#endif

}  // namespace strata::poly
