// metal/src/poly/muse_attn_batch_a10.hpp - Apple10 Metal 4 MPP Batched Multi-Slot Attention,
// Fused Batched K+V Store, and 13L Global 2-Segment CoW Cascade Attention for Muse Glimmer
// (head_dim == 128, GQA in {4, 8, 16, 32}, KV formats fp16 / q8_0 / nvfp4).
// Controlled by verified tier defaults (metal_tier_defaults_now()) and C++ test overrides;
// compiles 0 pipelines and allocates 0 bytes of scratch when OFF, FORCE_M3=1, or non-Apple10.
#pragma once

#include <cstddef>
#include <cstdint>

namespace strata::poly {

namespace metal_detail {
struct MetalHwTopo;
}  // namespace metal_detail

/// True iff muse_attn_batch (tier default or test override) is ON, gpu::metal::optimize(),
/// hw_topo().is_apple10, mm_backend() == MmBackend::Metal4Mpp, and pipelines compile cleanly.
/// Returns false with 0 compile / 0 alloc overhead when OFF or on non-Apple10.
bool metal_muse_attn_batch_enabled() noexcept;

/// Runtime override for muse_attn_batch (-1 = tier default, 0 = off, 1 = on).
void metal_muse_attn_batch_set_override(int v) noexcept;

/// True iff muse_kv_cow (tier default or test override) is ON, gpu::metal::optimize(),
/// hw_topo().is_apple10, mm_backend() == MmBackend::Metal4Mpp, and pipelines compile cleanly.
/// Returns false with 0 compile / 0 alloc overhead when OFF or on non-Apple10.
bool metal_muse_kv_cow_enabled() noexcept;

/// Runtime override for muse_kv_cow (-1 = tier default, 0 = off, 1 = on).
void metal_muse_kv_cow_set_override(int v) noexcept;

/// True iff muse_attn_batch_devq (tier default or test override) is ON,
/// gpu::metal::optimize(), hw_topo().is_apple10, mm_backend() == MmBackend::Metal4Mpp, and devq pipelines compile.
/// Compiles 0 extra pipelines and allocates 0 bytes of scratch when OFF, FORCE_M3=1, or non-Apple10.
bool metal_muse_attn_batch_devq_enabled() noexcept;

/// Runtime override for muse_attn_batch_devq (-1 = tier default, 0 = off, 1 = on).
void metal_muse_attn_batch_devq_set_override(int v) noexcept;

/// Pure override/tier-default checks (never probe pipelines or allocate scratch).
bool metal_muse_attn_batch_flag_on() noexcept;
bool metal_muse_kv_cow_flag_on() noexcept;
bool metal_muse_attn_batch_devq_flag_on() noexcept;

/// Diagnostic getters for tests (0 bytes / false while default-OFF).
size_t muse_attn_batch_scratch_allocated_bytes() noexcept;
bool muse_attn_batch_pipelines_probed() noexcept;
bool muse_attn_batch_devq_pipelines_probed() noexcept;
bool muse_attn_q8_v3_pipelines_probed() noexcept;

/// Deterministic test helper exposing hardware-aware devq split selector (ns in {1, 2, 4}).
int metal_muse_attn_batch_pick_devq_splits_for_test(
    int n_slots, int n_kv, int n_q_tiles_max, int64_t max_klen,
    int max_splits_by_buf, int cores) noexcept;

enum class MuseKvFmt : int { Fp16 = 0, Q8_0 = 1, Nvfp4 = 2 };

/// CoW shared-prefix Q8_0 devq (Q_TILE in {64, 128}, D=128) kernel variant chosen by hardware tier.
enum class MuseCowPfxQ8Kernel : int {
    Baseline_64x64 = 0,      // muse_cow_pfx_q8_q64_k64_devq[_pv] (unmeasured tiers / AUTOTUNE=0 / FORCE_M3=1)
    V3_64x32_16k = 1,        // muse_cow_pfx_q8_q64_k32_16k_devq  (verified Apple10 fallback if V5/V4 fail)
    V1_64x64_PrefetchV = 2,  // muse_cow_pfx_q8_q64_k64_devq_v1   (legacy companion kernel)
    V4_64x32_RegSm = 3,      // muse_cow_pfx_q8_v4_regsm_devq     (verified Apple10 Ultra 96G+, Pro 64G+ fallback if V5 fails; 13.75 KiB zero-sS)
    V5_64x32_RegCp = 4,      // muse_cow_pfx_q8_v5_64x32_regcp    (verified Apple10 Pro 64G+, 8.50 KiB zero-sP/sFac)
    V5_128x32_RegCp = 5,     // muse_cow_pfx_q8_v5_128x32_regcp   (verified Apple10 Pro 64G+, 8.50 KiB 8-SG 2x KV reuse)
};

struct MuseCowPfxQ8Plan {
    MuseCowPfxQ8Kernel kernel = MuseCowPfxQ8Kernel::Baseline_64x64;
    int q_tile = 64;
    int threads = 128;
    int splits = 1;
};

/// Pure deterministic kernel + split-count planner for CoW shared-prefix attention.
/// Strict hardware-tier whitelist: verified Apple10 Pro 64G+ (!is_ultra, Q8_0 devq, GQA=16) ->
/// V5_128x32_RegCp (Q_TILE=128, 256 thr) when m_tot >= 256 and padded_m fits q_pack scratch,
/// else V5_64x32_RegCp (Q_TILE=64, 128 thr, <= 4*cores TGs);
/// verified Apple10 Ultra 96G+ (Q8_0 devq, GQA=16) -> V4_64x32_RegSm targeting <= 4*cores TGs
/// capped at 16 splits once 16*base_tgs >= 3*cores (4x32k -> 16 / 192 TGs; 8x32k -> 16 / 256 TGs;
/// 16x32k R=16 -> 32 / 256 TGs; R=48 -> 10 / 240 TGs);
/// all other tiers, non-Q8_0, non-devq, GQA!=16, AUTOTUNE=0, or FORCE_M3=1 stay byte-identical.
MuseCowPfxQ8Plan plan_muse_cow_pfx_q8(const metal_detail::MetalHwTopo& topo,
                                      bool autotune, bool force_m3,
                                      MuseKvFmt fmt, bool use_devq, int gqa,
                                      int n_kv, int m_tot, int64_t pfx_len,
                                      int max_splits) noexcept;

/// Batched non-CoW Q8_0 (SWA / non-CoW Global) devq kernel variant chosen by hardware tier.
enum class MuseBatchNonCowQ8Kernel : int {
    Baseline = 0,        // existing noncow devq (q32_k64) or TGQ path
    V4_64x32_RegSm = 1,  // muse_batch_attn_q8_v4_regsm_devq (verified Apple10 Ultra 96G+, Pro 64G+ fallback if V5 fails; Q=64 K=32 13.75 KiB)
    V5_64x32_RegCp = 2,  // muse_batch_attn_q8_v5_64x32_regcp (verified Apple10 Pro 64G+, Q=64 K=32 8.50 KiB)
};

struct MuseBatchNonCowQ8Plan {
    MuseBatchNonCowQ8Kernel kernel = MuseBatchNonCowQ8Kernel::Baseline;
    int q_tile = 0;
    int q_tiles_max = 0;
    int q_stride_m = 0;
    int splits = 1;
};

/// Pure deterministic planner for batched non-CoW Q8_0 attention (SWA / non-CoW Global).
/// Strict hardware-tier whitelist: verified Apple10 Pro 64G+ (!is_ultra, max_m_tot>=64 -> V5_64x32_RegCp)
/// and verified Apple10 Ultra 96G+ (max_m_tot>=32 -> V4_64x32_RegSm; max_m_tot<32 stays on Baseline q16_k32)
/// with autotune, !force_m3, Q8_0, devq enabled, GQA=16, n_slots>=2, max_klen>=1024, and qpack fit <= 4 MiB
/// (Q_TILE=64, K_TILE=32, floor <= 4*cores TGs, splits clamped to [1, min(16, max_klen/128, max_splits)]).
/// All other tiers and shapes return Baseline (byte-identical to existing devq / TGQ path).
MuseBatchNonCowQ8Plan plan_muse_batch_swa_q8_noncow(const metal_detail::MetalHwTopo& topo,
                                                    bool autotune, bool force_m3,
                                                    MuseKvFmt fmt, bool use_devq, int gqa,
                                                    int n_slots, int n_kv, int max_m_tot,
                                                    int64_t max_klen, int max_splits_by_buf) noexcept;

struct MuseSlotKvDesc {
    int32_t seq_id = 0;
    int32_t row_off = 0;        // first row index in q/k/v/out [0..total_rows)
    int32_t n_tokens = 0;       // contiguous tokens for this slot (1..64, or >64 for single-seq suffix prefill)
    int64_t pos0 = 0;           // starting logical position of row_off
    int64_t pfx_len = 0;        // 0 for SWA or non-CoW Global; >0 (multiple of 64) for Global CoW
    // Prefix (read-only when pfx_len > 0)
    const void* pfx_k = nullptr;     // fp16 keys / q8 k_codes / nvfp4 k_nvfp4
    const void* pfx_ks = nullptr;    // q8 k_scales (nullptr for fp16/nvfp4)
    const void* pfx_v = nullptr;
    const void* pfx_vs = nullptr;
    // Suffix (or full buffer when pfx_len == 0; SWA ring when ring > 0)
    void* sfx_k = nullptr;
    void* sfx_ks = nullptr;
    void* sfx_v = nullptr;
    void* sfx_vs = nullptr;
};

/// Fused batched K+V store (ALL slots in 1 dispatch) + Batched Multi-Slot MPP Attention /
/// 2-Segment Global CoW Cascade MPP Attention (`fp16`, `q8_0`, `nvfp4`) for head_dim == 128.
/// Supports total_rows >= 1 (chunks internally if total_rows > 256, e.g. single-seq suffix prefill),
/// up to 64 slots per call, GQA = n_head / n_kv in {4, 8, 16, 32}, SWA (window > 0, ring > 0) or
/// Global (window == 0, ring == 0, optional 2-segment CoW).
/// Returns false (issuing 0 dispatches) if unsupported, disabled, or during stream capture with unallocated scratch.
bool metal_muse_batch_store_and_attend(
    const float* q, const float* k_in, const float* v_in, float* out,
    const MuseSlotKvDesc* slots, int n_slots, int total_rows,
    MuseKvFmt fmt, int n_head, int n_kv, int head_dim,
    float scale, int window, int ring, void* stream);

/// Direct fused batched K+V store primitive (for unit tests & microbench).
bool metal_muse_batch_kv_store(
    const float* k_in, const float* v_in,
    const MuseSlotKvDesc* slots, int n_slots, int total_rows,
    MuseKvFmt fmt, int n_kv, int head_dim, int ring, void* stream);

/// Direct batched multi-slot / 2-segment CoW Cascade MPP attention primitive (for unit tests & microbench).
bool metal_muse_batch_attend_only(
    const float* q, float* out,
    const MuseSlotKvDesc* slots, int n_slots, int total_rows,
    MuseKvFmt fmt, int n_head, int n_kv, int head_dim,
    float scale, int window, int ring, void* stream);

}  // namespace strata::poly
