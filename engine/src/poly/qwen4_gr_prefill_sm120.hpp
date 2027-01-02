// src/poly/qwen4_gr_prefill_sm120.hpp - Blackwell sm_120 L2-tiled Gated-Residual prefill
// (A1v2: fused BF16 residual-update + RMSNorm + INT8 quant + 4-row FP16 hc_inject dot,
//  warp-specialized 64x64 BK=128 TMA INT8 hc_down + fused *0.25f + SiLU -> BF16,
//  and L2-hot BF16 TC gr_up_mean -> block-32 q8_planes activation tile).
//
// Pure C++17 header (zero CUDA/OS/heavy headers). Compiles to inline no-op/false stubs on
// Metal, SYCL, and HIP builds.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace strata::poly {

/// Owned SM120 GR prefill weight cache + reusable m_tile=2048 activation scratch.
/// Stores pre-repacked `hc_down[256, 8192]` INT8 (g=1 per-row or g=256 grouped) +
/// `w_inject_f16[4, 8192]` FP16 + pre-built 2D TMA tensor-map descriptors in a single
/// contiguous VRAM slab guarded by >= 4 GiB free-VRAM headroom.
class GrPrefillSm120Cache {
public:
    static constexpr int kTileM = 2048;
    static constexpr int kMinRows = 4096;
    static constexpr int kHc = 4;
    static constexpr int kNEmbd = 2048;
    static constexpr int kHcDim = 8192;
    static constexpr int kHcLr = 256;
    static constexpr int kDownInjectRows = kHcLr + kHc;  // 260

    struct Spec {
        const void* w_down_inject_planes = nullptr;  ///< kTypeQ8Planes (16B aligned) or raw Q8_0 [260, 8192]
        int n_out = 0;
        int n_in = 0;
        bool is_q8_0 = false;                        ///< false: kTypeQ8Planes; true: raw GGML Q8_0 (34 B / 32 elems)
    };

    struct RunArgs {
        const void* w_down_inject_planes = nullptr;  ///< key into cached hc_down/w_inject
        uint16_t* r_bf16 = nullptr;                  ///< [n, 4, 2048] BF16 residual (in/out), 16B aligned
        const float* r_f32_init = nullptr;           ///< optional [n, 4, 2048] FP32 init (exclusive w/ block_out)
        const void* block_out = nullptr;             ///< optional [n, 2048] BF16 (bo_bf16) or FP32
        bool bo_bf16 = false;
        const float* prev_inj = nullptr;             ///< [n, 4] FP32 (required when block_out != nullptr)
        const float* w_norm = nullptr;               ///< [4, 2048] FP32, 16B aligned
        const uint16_t* w_up_bf16 = nullptr;         ///< [8192, 256] BF16 (gr_wup_), 16B aligned
        float* gr_inv = nullptr;                     ///< [n, 4] FP32 output (1 / rms per stream), 16B aligned
        uint16_t* gr_lob_tile = nullptr;             ///< reusable [>= min(n, 2048), 256] BF16 scratch (gr_lob_)
        float* out_inj = nullptr;                    ///< [n, 4] FP32 output, 16B aligned
        void* out_mixed = nullptr;                   ///< [n, 2048] FP32 (mode 1) or BF16 (mode 2), nullptr if 0
        int mixed_mode = 0;                          ///< 0=skip mixed, 1=FP32, 2=BF16
        void* q8_act_out = nullptr;                  ///< prefill_q8 block-32 act_bytes(n, 2048), 16B aligned
        int n = 0;                                   ///< tokens: >= 4096 and multiple of 128, or 2048 when allow_single_tile
        float eps = 1e-6f;
        void* stream = nullptr;
        bool allow_single_tile = false;              ///< opt-in single-tile n == kTileM (2048); keeps n < kMinRows (other than 2048) rejected
    };

    struct alignas(64) TmaDesc {
        unsigned long long w[16]{};
    };

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(GGML_USE_HIP) || defined(__HIPCC__) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
    GrPrefillSm120Cache() noexcept = default;
    ~GrPrefillSm120Cache() noexcept = default;
    GrPrefillSm120Cache(const GrPrefillSm120Cache&) = delete;
    GrPrefillSm120Cache& operator=(const GrPrefillSm120Cache&) = delete;

    static bool device_supported() noexcept { return false; }
    size_t build(const Spec*, size_t, void*, int = 0) noexcept { return 0; }
    void clear() noexcept {}
    bool has(const void*) const noexcept { return false; }
    size_t vram_bytes() const noexcept { return 0; }
    size_t entry_count() const noexcept { return 0; }
    bool can_run(const RunArgs&) const noexcept { return false; }
    bool run(const RunArgs&) const { return false; }
#else
    GrPrefillSm120Cache() noexcept = default;
    ~GrPrefillSm120Cache() noexcept;
    GrPrefillSm120Cache(const GrPrefillSm120Cache&) = delete;
    GrPrefillSm120Cache& operator=(const GrPrefillSm120Cache&) = delete;

    /// True when the active GPU is CUDA SM100+/SM120+ with TMA driver entry point, SM100+ compiled
    /// binary image for every kernel variant, and sufficient opt-in dynamic SMEM. Always false on SM89.
    static bool device_supported() noexcept;

    /// Builds (idempotently) cached `hc_down[256, 8192]` INT8 + `w_inject_f16[4, 8192]` FP16 + TMA
    /// descriptors and the reusable `m_tile=2048` activation scratch inside a single headroom-checked slab.
    /// `gsize_override == 0` uses `prefill_q8::q8_prefill_grp()` (supports 1 or 256).
    /// Returns number of newly cached GR entries (0 if unsupported, OOM, or already cached).
    size_t build(const Spec* specs, size_t count, void* stream, int gsize_override = 0) noexcept;

    /// Releases all owned VRAM slabs and clears the lookup map.
    void clear() noexcept;

    /// True if `w_down_inject_planes` is cached and tile scratch is ready.
    bool has(const void* w_down_inject_planes) const noexcept;

    /// Total GPU VRAM owned by this cache (weight slabs + reusable tile scratch).
    size_t vram_bytes() const noexcept { return vram_bytes_; }

    /// Number of cached GR blocks.
    size_t entry_count() const noexcept { return entries_.size(); }

    /// Pure pre-launch validation (zero GPU work, zero state mutation).
    bool can_run(const RunArgs& args) const noexcept;

    /// Executes the 3-kernel L2-tiled GR prefill pipeline in `m_tile=2048` chunks.
    /// Returns false without mutating outputs when preconditions are not met.
    bool run(const RunArgs& args) const;

private:
    struct Entry {
        const int8_t* down_codes = nullptr;     ///< [256, 8192] int8, 16B aligned
        const void* down_scales = nullptr;      ///< g==1: float[256]; g==256: uint16_t[32][256]
        const uint16_t* inject_f16 = nullptr;   ///< [4, 8192] fp16, 16B aligned
        TmaDesc w_tmap{};                       ///< 2D TMA descriptor for down_codes [256, 8192] box {128, 64}
        int gsize = 0;                          ///< 1 or 256
    };

    std::vector<void*> slabs_;
    std::unordered_map<const void*, Entry> entries_;
    void* tile_act_buf_ = nullptr;              ///< owned inside slabs_ (codes [2048, 8192] + scales)
    TmaDesc tile_act_tmap_{};                   ///< pre-built 2D TMA descriptor for tile_act_buf_ [2048, 8192]
    size_t vram_bytes_ = 0;
#endif
};

}  // namespace strata::poly
