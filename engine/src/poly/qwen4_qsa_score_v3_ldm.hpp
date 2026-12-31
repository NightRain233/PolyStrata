// src/poly/qwen4_qsa_score_v3_ldm.hpp - CUDA SM80+ V3-LDM BF16 QSA prompt scorer
// (reusable per-device BF16 idx_pool scratch + cp.async.cg + XOR-swizzled ldmatrix.x4 + float4 epilogue).
//
// Zero new env switches: controlled by existing STRATA_QSA_SELECT_V2 (mode 1/3) and
// STRATA_CUDA_AUTOTUNE rollback. Clean inline no-op stubs on Metal/SYCL/HIP.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

inline bool q4_qsa_select_v2_bf16_mode() noexcept { return false; }
inline void q4_qsa_score_v3_ldm_override(int) noexcept {}

class QsaScoreBf16PoolScope {
public:
    QsaScoreBf16PoolScope(const float*, const float*, int, int, void*, bool = true) noexcept {}
    ~QsaScoreBf16PoolScope() noexcept = default;
    QsaScoreBf16PoolScope(const QsaScoreBf16PoolScope&) = delete;
    QsaScoreBf16PoolScope& operator=(const QsaScoreBf16PoolScope&) = delete;
    bool active() const noexcept { return false; }
};

inline bool q4_qsa_score_v3_ldm_try(const float*, const float*, const float*, int,
                                    float*, int, int, int, int, int,
                                    int64_t, int, void*, const long long* = nullptr) noexcept {
    return false;
}

#else

/// True when STRATA_QSA_SELECT_V2 is active in BF16 TC mode (mode 1 or 3; false when OFF or mode 2 3xTF32).
bool q4_qsa_select_v2_bf16_mode() noexcept;

/// Test-only override for V3-LDM BF16 QSA scorer: -1 = default/auto, 0 = force off (fall back to
/// block_scores_bf16_kernel), 1 = force on. No environment variable is read.
void q4_qsa_score_v3_ldm_override(int mode) noexcept;

/// RAII scope that converts FP32 QSA idx_pool[0..max_blocks) (single-segment or 2-segment KV CoW)
/// once into reusable per-device BF16 scratch and binds it via thread_local for all chunked
/// q4_qsa_score_v2 calls within the scope. Fails closed (active() == false) on any precondition
/// mismatch, stream capture, or tight VRAM (< 512 MiB headroom), leaving callers unaffected.
class QsaScoreBf16PoolScope {
public:
    QsaScoreBf16PoolScope(const float* idx_pool, const float* pfx_pool, int pfx_blocks,
                          int max_blocks, void* stream, bool enable = true) noexcept;
    ~QsaScoreBf16PoolScope() noexcept;
    QsaScoreBf16PoolScope(const QsaScoreBf16PoolScope&) = delete;
    QsaScoreBf16PoolScope& operator=(const QsaScoreBf16PoolScope&) = delete;
    bool active() const noexcept { return active_; }

    struct Binding {
        int dev = -1;
        const float* idx_pool = nullptr;
        const float* pfx_pool = nullptr;
        int pfx_blocks = 0;
        int max_blocks = 0;
        const uint16_t* bf16_buf = nullptr;
        void* stream = nullptr;
    };

private:
    int dev_ = -1;
    void* stream_ = nullptr;
    bool active_ = false;
    const Binding* prev_tls_ = nullptr;
    Binding binding_{};
};

/// Tries to launch the SM80+ V3-LDM BF16 QSA prompt scorer (0-ULP bit-exact vs block_scores_bf16_kernel).
/// Uses the active QsaScoreBf16PoolScope buffer when (dev, idx_pool, pfx_pool, pfx_blocks, max_blocks, stream)
/// match exactly; otherwise converts on-demand when no scope is active and rows >= 64 && conv_blocks >= 512
/// (where conv_blocks = clamp((pos + rows) / idx_block, 0, max_blocks)).
/// Returns false cleanly (never throws) if disabled/autotune-off, unsupported, capturing, mismatched scope,
/// or insufficient VRAM.
bool q4_qsa_score_v3_ldm_try(const float* idx_q, const float* idx_pool,
                             const float* pfx_pool, int pfx_blocks,
                             float* score, int score_stride,
                             int max_blocks, int idx_heads, int idx_dim, int idx_block,
                             int64_t pos, int rows, void* stream, const long long* at = nullptr) noexcept;

#endif

}  // namespace strata::poly
