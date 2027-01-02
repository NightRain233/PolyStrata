// metal/src/poly/attn_q8_mpp.hpp - Apple10 Metal 4 MPP Flash-Decode Q8_0 / NVFP4 Attention
// and Metal 3/4 NVFP4 Flash-Prefill for dim == 128, GQA per in [4, 32], rows in [1, 16].
// Allocates 0 bytes VRAM and compiles 0 Metal 4 pipelines when disabled or on non-Apple10 GPUs.
#pragma once

#include "strata/poly/kernels.hpp"
#include <cstddef>
#include <cstdint>

namespace MTL {
class ComputePipelineState;
}  // namespace MTL

namespace strata::poly {

namespace metal_detail {
struct MetalHwTopo;
}  // namespace metal_detail

/// Solo Q8_0 devq (Q_TILE in {64, 128}, D=128) kernel variant chosen by hardware tier.
enum class SoloAttnQ8DevqKernel : int {
    Baseline_64x64 = 0,      // poly_attention_128_q8_mpp_q64_k64_devq (unmeasured tiers / AUTOTUNE=0 / FORCE_M3=1)
    V3_64x32_16k = 1,        // poly_attention_128_q8_mpp_q64_k32_16k_devq (verified Apple10 fallback if V5/V4 fail)
    V1_64x64_PrefetchV = 2,  // poly_attention_128_q8_mpp_q64_k64_devq_pv  (legacy companion kernel)
    V4_64x32_RegSm = 3,      // poly_attention_128_q8_v4_regsm_devq (verified Apple10 Ultra 96G+, Pro 64G+ fallback if V5 fails; 13.75 KiB zero-sS)
    V5_64x32_RegCp = 4,      // poly_attention_128_q8_v5_64x32_regcp (verified Apple10 Pro 64G+, 8.50 KiB zero-sP/sFac)
    V5_128x32_RegCp = 5,     // poly_attention_128_q8_v5_128x32_regcp (verified Apple10 Pro 64G+, 8.50 KiB 8-SG 2x KV reuse)
};

struct SoloAttnQ8DevqPlan {
    SoloAttnQ8DevqKernel kernel = SoloAttnQ8DevqKernel::Baseline_64x64;
    int q_tile = 64;
    int threads = 128;
    int splits = 1;
};

/// Pure deterministic kernel + split-count planner for solo Q8_0 devq (D=128).
/// Strict hardware-tier whitelist: verified Apple10 Pro 64G+ (!is_ultra, GQA=16) ->
/// V5_128x32_RegCp (Q_TILE=128, 256 thr) when m_tot >= 128 && ((m_tot % 128) == 0 || m_tot >= 256),
/// else V5_64x32_RegCp (Q_TILE=64, 128 thr);
/// verified Apple10 Ultra 96G+ (GQA=16) -> V4_64x32_RegSm targeting cores*3 TGs clamped to [1, 32]
/// (Solo Global keys > 4096 only; Ultra Solo SWA keys <= 4096 stays untouched on q32_k32);
/// all other tiers, GQA != 16, AUTOTUNE=0, or FORCE_M3=1 remain byte-identical to baseline.
SoloAttnQ8DevqPlan plan_solo_attn_q8_devq(const metal_detail::MetalHwTopo& topo,
                                          bool autotune, bool force_m3,
                                          int n_kv, int m_tot, int gqa,
                                          int64_t keys, int max_splits_by_buf) noexcept;

/// Shared thread-safe Apple10 Metal 4 V5 zero-sP/zero-sFac register-cP pipeline bundle
/// (single compiled library `poly_muse_attn_q8_v5` + one-time cooperative-tensor layout probe).
struct MuseAttnQ8V5Pipes {
    MTL::ComputePipelineState* solo_64 = nullptr;
    MTL::ComputePipelineState* solo_128 = nullptr;
    MTL::ComputePipelineState* cow_64 = nullptr;
    MTL::ComputePipelineState* cow_128 = nullptr;
    MTL::ComputePipelineState* batch_64 = nullptr;
    bool ready = false;
};

/// Returns the shared V5 register-cP pipeline bundle if ready.
/// Capture-safe: when `allow_probe` is false (e.g. caller stream is capturing), never compiles
/// pipelines or submits the synchronous layout probe; returns the cached bundle iff previously
/// probed and ready, otherwise returns `{ready=false}` (fail-closed cleanly to V4/V3/baseline).
MuseAttnQ8V5Pipes muse_attn_q8_v5_pipes(bool allow_probe = true) noexcept;

/// Diagnostic getter for tests (false while V5 library/probe has not been touched).
bool muse_attn_q8_v5_pipelines_probed() noexcept;

/// Shared thread-safe Apple10 Metal 4 V4_64x32_regsm pipeline bundle (single compiled library
/// `poly_muse_attn_q8_v4` + one-time cooperative-tensor layout probe).
struct MuseAttnQ8V4Pipes {
    MTL::ComputePipelineState* cow = nullptr;
    MTL::ComputePipelineState* batch = nullptr;
    MTL::ComputePipelineState* solo = nullptr;
    bool ready = false;
};

/// Returns the shared V4_64x32_regsm pipeline bundle if ready.
/// Capture-safe: when `allow_probe` is false (e.g. caller stream is capturing), never compiles
/// pipelines or submits the synchronous layout probe; returns the cached bundle iff previously
/// probed and ready, otherwise returns `{ready=false}` (fail-closed cleanly to V3/baseline).
MuseAttnQ8V4Pipes muse_attn_q8_v4_pipes(bool allow_probe = true) noexcept;

/// Diagnostic getter for tests (false while V4_64x32_regsm library/probe has not been touched).
bool muse_attn_q8_v4_pipelines_probed() noexcept;

/// Diagnostic getter for tests (false while companion V3/V1 solo pipelines have not been probed).
bool attn_q8_mpp_v3_pipelines_probed() noexcept;

/// Pure override/tier check for attn_q8_mpp (never compiles pipelines).
bool metal_attn_q8_mpp_flag_on() noexcept;

/// Pure override/tier check for flash128_gqa_dkv (never compiles pipelines).
bool metal_flash128_gqa_dkv_flag_on() noexcept;

/// Test-only runtime override for flash128_gqa_dkv (-1 = tier default, 0 = off, 1 = on).
void metal_flash128_gqa_dkv_set_override(int mode) noexcept;

/// Release prefill-only FlashKv16Store scratch on `stream` (no-op while capturing; 0 B persistent VRAM after end_read).
void metal_flash_kv16_release_stream(void* stream) noexcept;

/// Total device bytes currently held in FlashKv16Store across all streams.
size_t metal_flash_kv16_allocated_bytes() noexcept;

/// True iff attn_q8_mpp (tier default or test override) is enabled,
/// running on Apple10 with gpu::metal::optimize() and !force_m3, and Metal 4 MPP attention pipelines compiled cleanly.
/// Returns false with 0 compile / 0 alloc overhead when OFF or on non-Apple10.
bool metal_attn_q8_mpp_enabled() noexcept;

/// Prewarm enabled Metal 4 attention pipelines (flash128_gqa_dkv and attn_q8_mpp) on startup.
/// Zero-cost no-op when disabled, non-Apple10, optimize=false, or STRATA_METAL_FORCE_M3=1.
void warm_attention_pipelines() noexcept;

/// Pure deterministic gate for pre-probing V4_64x32_regsm during warm_attention_pipelines().
/// Strict hardware-tier whitelist: autotune && !force_m3 && is_apple10_verified_tier(topo).
bool should_warm_attn_q8_v4(const metal_detail::MetalHwTopo& topo,
                            bool autotune, bool force_m3) noexcept;

/// Runtime override for attn_q8_mpp (-1 = tier default, 0 = off, 1 = on).
void metal_attn_q8_mpp_set_override(int mode) noexcept;

/// Attempt to dispatch Apple10 Metal 4 MPP Flash-Decode Q8_0 attention for dim == 128.
/// Supports both eager `pos` (`at == nullptr`) and captured Metal graphs (`at != nullptr`),
/// causal masking, optional PolyTreeSpec16 ancestor masking (`d_tree16 != nullptr`),
/// sliding window (`window > 0`), and ring buffers (`ring > 0`).
/// Returns true iff dispatched; returns false without side effects to fall back cleanly.
bool try_attend_128_q8_mpp(const float* q, int64_t pos, int rows, float* out,
                           int dim, int heads, int kv, float scale, void* stream,
                           int window, int ring, bool whole, const long long* at, int room,
                           Kvq8 kq, Kvq8 vq, const float* sinks, float* ml_out,
                           const void* d_tree16 = nullptr);

/// True iff Apple10 Metal 4 MPP Flash-Decode NVFP4 attention is enabled
/// (STRATA_METAL_ATTN_NVFP4_MPP: 0 = off, 1 = on, unset = autotune && apple10 && optimize && !force_m3).
/// Compiles 0 pipelines and allocates 0 bytes until called.
bool metal_attn_nvfp4_mpp_enabled() noexcept;
void metal_attn_nvfp4_mpp_set_override(int mode) noexcept;

/// Attempt Apple10 Metal 4 MPP Flash-Decode NVFP4-G16 attention (dim == 128, linear Global KV, no ring/window,
/// optional PolyTreeSpec16 ancestor masking via `d_tree16`).
bool try_attend_128_nvfp4_mpp(const float* q, int64_t pos, int rows, float* out,
                              int dim, int heads, int kv, float scale, void* stream,
                              const long long* at, int room,
                              const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                              const void* d_tree16 = nullptr);

/// Attempt fast Metal prefill over NVFP4-G16 KV (dim == 128, linear Global KV):
/// dequantizes NVFP4-G16 -> exact IEEE FP16 in flash_kv16_store() (pure Metal 3, fast_math=false)
/// and delegates to attend_batch() (Metal 4 Flash-DKV / Flash-128 / Metal 3 Flash-MMA).
bool try_attend_batch_128_nvfp4(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                                int64_t pos, int rows, float* score, size_t score_n, float* awork,
                                float* out, int dim, int heads, int kv, float scale, void* stream);

}  // namespace strata::poly
