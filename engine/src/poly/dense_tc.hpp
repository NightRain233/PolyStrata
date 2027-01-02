// src/poly/dense_tc.hpp - Tensor Core dense prefill GEMM dispatcher:
//  1) W8A8 Q8_0 INT8 Tensor Core GEMM (STRATA_POLY_Q8_TC, prefill_q8_gemm.cu)
//  2) Opt-in quantized dense weight -> q8_planes INT8 TC GEMM (STRATA_POLY_DENSE_Q8_REQUANT=1, dense_q8_requant.cu)
//  3) BF16 Tensor Core cuBLAS GEMM for large dense prefill projections (STRATA_POLY_DENSE_TC)
//
// Scratch buffers are allocated lazily with VRAM headroom checks and freed in end_read() so decode
// pays zero VRAM overhead.
#pragma once

#include <cstddef>
#include <cstdint>
#include <unordered_map>
#include <vector>

namespace strata::poly {

/// Pure policy gate for zero-permanent-VRAM on-the-fly `q8_planes -> G256` INT8 TC prefill on Ada `sm_89`.
/// Activated via `STRATA_POLY_Q8_PREFILL_GRP=256` or tier default `q8_prefill_grp=256` on verified
/// `sm89-24g-linux-partial` (stays OFF on `sm89-24g-linux-resident` Qwen4 NVFP4); requires
/// `STRATA_CUDA_AUTOTUNE != 0`, Ada `sm_89`, `n >= 1024`, and non-capturing stream.
inline constexpr bool dense_tc_sm89_onthefly_g256_eligible(bool is_sm89, bool autotune_on, int grp_env_mode,
                                                           bool gemm_grp256_ok, int n, int n_in, int sum_n_out,
                                                           bool recording) noexcept {
    return is_sm89 && autotune_on && (grp_env_mode == 256) && gemm_grp256_ok && !recording &&
           n >= 1024 && n_in >= 256 && (n_in % 256) == 0 && sum_n_out >= 1024;
}

class DenseTc {
public:
    /// `keep_scratch`: reserve() may allocate the prompt scratch once and keep it (Qwen4, STRATA_POLY_DENSE_TC_KEEP=1;
    /// see reserve()).  Otherwise it is allocated in each read and freed at its end, as before.
    explicit DenseTc(bool keep_scratch = false) noexcept;
    ~DenseTc();
    DenseTc(const DenseTc&) = delete;
    DenseTc& operator=(const DenseTc&) = delete;

    /// True when STRATA_POLY_DENSE_TC is enabled (default ON on SM80+, =0 rolls back).
    static bool enabled() noexcept;

    /// True when STRATA_POLY_DENSE_Q8_REQUANT=1 is enabled (opt-in default OFF; CUDA SM80+ on-the-fly
    /// quantized dense weight -> q8_planes INT8 TC prefill GEMM for Q4_K/Q5_K/Q6_K/IQ4_XS/NVFP4).
    static bool q8_requant_enabled() noexcept;

    /// Test override for STRATA_POLY_DENSE_Q8_REQUANT: -1 = read env, 0 = force OFF, 1 = force ON.
    static void q8_requant_override(int mode) noexcept;

    /// Minimum batch size `n` routed through q8_requant (default min_rows(), min 32).
    static int q8_requant_min_rows() noexcept;

    /// True when q8_requant is enabled and supports `ggml_type` (Q4_K/Q5_K/Q6_K/IQ4_XS, and NVFP4 when not deferred).
    static bool is_q8_requant_type(int ggml_type) noexcept;

    /// Effective q8_requant block-group size (32, 128, or 256) for `(ggml_type, n_in, n)`.
    static int effective_q8_requant_grp(int ggml_type, int n_in, int n) noexcept;

    /// Minimum batch size `n` routed through DenseTc (default 128).
    static int min_rows() noexcept;

    /// True when this device (SM80+ CUDA) and matrix geometry/type are eligible for DenseTc.
    bool supported(int ggml_type, int n_in, int n_out, int n) const noexcept;

    /// Pure eligibility gate for SM80+ cuBLAS TF32 acceleration of small F32 prefill projections
    /// (e.g. ssm_alpha 2048x32 and ffn_gate_inp 2048x256).
    static constexpr bool f32_small_tf32_eligible(int n_in, int n_out, int per, int n) noexcept {
        return per == n_out && n >= 128 && n_out >= 32 && n_out <= 256 && n_in >= 256 && (n_in % 16) == 0;
    }

    /// Computes y[n, n_out] = x[n, n_in] * W[n_out, n_in]^T using cuBLAS TF32 Tensor Core GEMM
    /// for small F32 prefill projections on SM80+ CUDA (zero scratch VRAM).
    /// Caller must bind `blas` to `stream` ahead of time (matching DenseTc::mul and gemm_f32).
    /// Returns false without modifying `y` if unsupported or cuBLAS fails (caller falls back to gemm_f32()).
    bool mul_f32_tf32(void* blas, const float* w, const float* x, float* y,
                      int n_in, int n_out, int n, void* stream) const noexcept;

    /// Computes y[n, n_out] = x[n, n_in] * W[n_out, n_in]^T (alpha = 1.0f; caller applies Dev::scale).
    /// Returns false without modifying `y` if unsupported or VRAM headroom is insufficient.
    bool mul(void* blas, int ggml_type, const void* w, int n_in, int n_out,
             const float* x, float* y, int n, void* stream);

    /// Computes BF16 router GEMM y_router = x * W_router^T while fusing the 1-row BF16 shared-expert
    /// gate dot product y_shgate[t] = dot(x[t], w_shgate_bf16) into the f32->bf16 activation conversion pass.
    /// Returns false without modifying outputs if unsupported or unaligned.
    bool mul_bf16_with_shgate(void* blas, const void* w_router, int n_in, int n_out,
                              const void* w_shgate_bf16, const float* x,
                              float* y_router, float* y_shgate, int n, void* stream);

    /// Computes BF16 router GEMM y_router = x_bf16 * W_router^T directly from already-BF16 activations
    /// (zero f32->bf16 conversion or x_bf16_ scratch) alongside y_shgate[t] = dot(x_bf16[t], w_shgate_bf16).
    /// Returns false without modifying outputs if unsupported or unaligned.
    bool mul_bf16_with_shgate_bf16(void* blas, const void* w_router, int n_in, int n_out,
                                   const void* w_shgate_bf16, const uint16_t* x_bf16,
                                   float* y_router, float* y_shgate, int n, void* stream);

    /// Computes y1 = s1 * (x * W1^T) and y2 = s2 * (x * W2^T), converting/quantizing `x` once.
    /// Returns false without modifying `y1`/`y2` if either matrix is ineligible or VRAM headroom is insufficient.
    bool mul_pair(void* blas,
                  int type1, const void* w1, float scale1, int n_out1,
                  int type2, const void* w2, float scale2, int n_out2,
                  int n_in, const float* x, float* y1, float* y2, int n, void* stream);

    /// Fused 2-segment raw Q8_0 prefill GEMM sharing one quantized activation plane, allowing narrow
    /// segments (`n_out1 >= 1`, `n_out2 >= 1`, e.g. unmerged gated-residual down + inject).
    /// Returns false without modifying `y1`/`y2` if unsupported or VRAM headroom is insufficient.
    bool mul_q8_0_pair(const void* w1, float scale1, int n_out1,
                       const void* w2, float scale2, int n_out2,
                       int n_in, const float* x, float* y1, float* y2, int n, void* stream);

    /// Fused 1..3 q8_planes prefill GEMM sharing one quantized activation plane (e.g. Q/K/V or QKV_gate + beta_alpha).
    /// Optional `seg_bf16[0..n_seg-1]` selects Epilogue::StoreBF16 per segment (nullptr = all FP32 Store).
    bool mul_q8_planes_multi(const void* const* ws, const float* scales, const int* n_outs, float* const* ys,
                             int n_seg, int n_in, const float* x, int n, void* stream,
                             const bool* seg_bf16 = nullptr);

    /// Fused 1..3 q8_planes prefill GEMM against an already-populated `q8_act_` plane (skips quantize_f32 and
    /// leaves `q8_act_epoch()` unchanged; lazily ensures `q8_wscale_` for any matrix without a pre-transposed scale).
    /// Optional `seg_bf16[0..n_seg-1]` selects Epilogue::StoreBF16 per segment (nullptr = all FP32 Store).
    bool mul_q8_planes_multi_prepared(const void* const* ws, const float* scales, const int* n_outs, float* const* ys,
                                      int n_seg, int n_in, int n, void* stream,
                                      const bool* seg_bf16 = nullptr);

    /// Monotonic counter incremented on every mutation or invalidation of `q8_act_` (prepare, quantize, release).
    uint64_t q8_act_epoch() const noexcept { return q8_act_epoch_; }

    /// Reserves `q8_act_` (and `q8_wscale_` when `max_planes_n_out > 0`) for caller-populated prefill_q8 activations.
    /// Returns `q8_act_` on success, else nullptr.
    void* prepare_q8_act(int n, int n_in, int max_planes_n_out, void* stream) noexcept;

    /// Runs W8A8 INT8 Tensor Core GEMM against an already-populated `q8_act_` plane (no re-quantization).
    /// Supports `kTypeQ8Planes` (`n_out >= 32`, using pre-transposed scale if registered else `q8_wscale_`)
    /// and `Q8_0` (`n_out >= 1`). Optional `row_gate` fuses per-token sigmoid scaling in the GEMM epilogue;
    /// optional `out_bf16` writes BF16 output via Epilogue::StoreBF16.
    bool mul_q8_prepared(int ggml_type, const void* w, float scale, int n_in, int n_out,
                         float* y, int n, void* stream, const float* row_gate = nullptr,
                         bool out_bf16 = false);

    /// Reserves `q8_act_` for caller-populated group-aware (`gsize` in {32, 128, 256}) q8_requant activations
    /// and verifies minimum requant weight-tile VRAM headroom. Returns `q8_act_` on success, else nullptr.
    void* prepare_q8_requant_act(int n, int n_in, int gsize, void* stream) noexcept;

    /// Runs q8_requant INT8 TC GEMM against an already-populated `q8_act_` plane (`gsize` in {32, 128, 256}).
    bool mul_q8_requant_prepared_act(int ggml_type, const void* w, float scale, int n_in, int n_out,
                                     float* y, int n, int gsize, void* stream);

    /// Runs fused 2-matrix q8_requant INT8 TC GEMM against an already-populated `q8_act_` plane (`gsize` in {32, 128, 256}).
    bool mul_pair_q8_requant_prepared_act(int type1, const void* w1, float scale1, int n_out1,
                                          int type2, const void* w2, float scale2, int n_out2,
                                          int n_in, float* y1, float* y2, int n, int gsize, void* stream);

    /// Registers a caller-owned static pre-transposed FP16 scale plane [n_in / 32][scale_plane_ld(n_out)]
    /// (16-byte aligned) for a `kTypeQ8Planes` weight pointer so prefill GEMMs skip per-call transpose_scales().
    /// Caller must call clear_pretransposed_scales() before freeing backing storage.
    void register_pretransposed_scale(const void* w_planes, const uint16_t* sc_t);

    /// Clears all registered pre-transposed scale pointers (non-owning).
    void clear_pretransposed_scales() noexcept;

    /// Returns true if a static pre-transposed scale plane is registered for `w_planes`.
    bool has_pretransposed_scale(const void* w_planes) const noexcept;

    /// Spec for building prefill-only grouped/per-row INT8 weight replicas (`build_prefill_grp_cache` /
    /// `prepare_transient_layer_ws_tma`).
    struct PrefillGrpSpec {
        const void* w_planes = nullptr;
        int n_out = 0;
        int n_in = 0;
        bool allow_narrow_seg = false;  ///< true only for narrow companion segments fused with a wide matrix (e.g. GDN beta_alpha)
        int ggml_type = -1;             ///< -1 or kTypeQ8Planes = q8_planes; else GGML K-quant type via dense_q8_requant
        int gsize = 0;                  ///< 0 = use caller's gsize parameter; 1 or 256 overrides per-entry group size
    };

    /// Builds prefill-only grouped/per-row INT8 weight replicas in one contiguous GPU slab when
    /// SM90+/SM120 warp-specialized BK=128 TMA INT8 prefill is enabled (original decode `q8_planes` untouched).
    void build_prefill_grp_cache(const PrefillGrpSpec* specs, size_t count, void* stream);

    /// Releases all prefill-only grouped/per-row INT8 weight slabs and clears the lookup table.
    void clear_prefill_grp_weights() noexcept;

    /// Returns true if a prefill-only grouped/per-row INT8 replica is cached for `w_planes`.
    bool has_prefill_grp(const void* w_planes) const noexcept;

    /// Total GPU bytes held by prefill-only grouped/per-row INT8 weight slabs (0 when empty).
    size_t prefill_grp_vram_bytes() const noexcept { return prefill_grp_bytes_; }

    /// Prepares a single reusable per-layer transient `ws_tma_i8` (`gsize == 1` or `256`) weight scratch buffer
    /// (<= 48 MiB) for window-outer prefill (0 B permanent Decode VRAM; fails closed returning false without throwing).
    /// Supports both `kTypeQ8Planes` (`gsize` 1 or 256) and K-quant matrices (`is_q8_requant_type`, `gsize == 256`).
    bool prepare_transient_layer_ws_tma(const PrefillGrpSpec* specs, int count, int gsize, void* stream) noexcept;

    /// Dispatches 1..3 segments strictly through `transient_grp_map_` -> `ws_tma_i8_gemm_segmented(...)`.
    /// Never falls through to `q8_planes` transpose/gemm; returns false cleanly on any miss, `n < 256`,
    /// group-size mismatch, grid-ineligible shape, or scratch allocation failure.
    bool try_mul_transient_ws_tma_multi(const void* const* ws, const float* scales, const int* n_outs, float* const* ys,
                                        int n_seg, int n_in, const float* x, int n, void* stream,
                                        const bool* seg_bf16 = nullptr, bool prepared_b32_act = false);

    /// Clears the per-layer transient `ws_tma_i8` map, and optionally frees the reusable GPU scratch buffer.
    void clear_transient_layer_ws_tma(bool free_buf = false) noexcept;

    /// Returns true if a transient per-layer `ws_tma_i8` replica is active for `w_planes`.
    bool has_transient_ws_tma(const void* w_planes) const noexcept;

    /// Current allocated bytes of the reusable per-layer transient `ws_tma_i8` scratch buffer (0 when freed).
    size_t q8_layer_ws_tma_bytes() const noexcept { return q8_layer_ws_tma_bytes_; }

    /// A dense matrix of the model (at upload): reserve() sizes the scratch from the ones DenseTc may take.
    /// Set `can_repack_q8_planes` to false for Q8_0 matrices that are never repacked to q8_planes (e.g. output.weight)
    /// so note() records activation width (`note_q8_in_`) without inflating transposed-scale scratch (`note_q8_sc_`).
    void note(int ggml_type, int n_in, int n_out, bool can_repack_q8_planes = true) noexcept;

    /// Allocates the scratch for prompt batches of up to `max_rows` rows of the noted matrices and keeps it: called
    /// at load, before the expert cache takes the card.  Allocated lazily in each read, the scratch must find VRAM
    /// past a headroom the expert cache does not leave, and a read that does not find it runs every dense matrix
    /// DenseTc would take on the slower kernels (Q8_0 planes on their decode kernel, ~9x slower at 1,024 rows).
    /// Nothing unless the constructor's keep_scratch; all or nothing.
    void reserve(int max_rows) noexcept;

    /// True when any prefill scratch buffer is allocated that release() would free (not reserve()'s).
    bool has_scratch() const noexcept {
        return (q8_req_w_ != nullptr || q8_req_sc_ != nullptr || q8_act_grp_ != nullptr ||
                q8_wgrp_scratch_ != nullptr || q8_layer_ws_tma_buf_ != nullptr) ||
               (q8_act_ != nullptr && q8_act_bytes_ > kept_q8_act_bytes_) ||
               (!kept_ && (x_bf16_ != nullptr || w_bf16_ != nullptr || q8_act_ != nullptr ||
                           q8_wscale_ != nullptr));
    }

    /// Current allocated bytes of the Q8 activation plane and temporary requantized weight scratch (for tests).
    size_t q8_act_bytes() const noexcept { return q8_act_bytes_; }
    size_t q8_req_bytes() const noexcept { return q8_req_w_bytes_ + q8_req_sc_bytes_; }

    /// Total prefill scratch bytes (including kept reserve() buffers) reclaimable by release_for_elastic().
    size_t elastic_scratch_bytes() const noexcept {
        return x_bytes_ + w_bytes_ + q8_act_bytes_ + q8_wscale_bytes_ +
               q8_req_w_bytes_ + q8_req_sc_bytes_ + q8_act_grp_bytes_ +
               q8_wgrp_scratch_bytes_ + q8_layer_ws_tma_bytes_;
    }

    /// Frees lazy prefill scratch buffers (called from Engine::end_read() so decode keeps 100% VRAM).
    void release() noexcept;

    /// Unconditionally releases ALL prefill scratch (including reserve()'s kept buffers) for elastic VRAM shed.
    /// Returns true if kept scratch had been reserved so caller can re-reserve() on vision return.
    bool release_for_elastic() noexcept;

private:
    size_t dynamic_q8_req_cap(size_t full_codes_bytes) const noexcept;
    bool ensure_x(size_t bytes, void* stream) noexcept;
    bool ensure_w(size_t bytes, void* stream) noexcept;
    bool ensure_q8_act(size_t bytes, void* stream) noexcept;
    bool ensure_q8_act_grp(size_t bytes, void* stream) noexcept;
    bool ensure_q8_wgrp(size_t bytes, void* stream) noexcept;
    void invalidate_q8_wgrp_cache() noexcept;
    bool ensure_q8_wscale(size_t bytes, void* stream) noexcept;
    bool try_mul_q8_planes_sm89_g256(const void* const* ws, const float* scales, const int* n_outs, float* const* ys,
                                     int n_seg, int n_in, const float* x_or_null, int n, void* stream,
                                     const bool* seg_bf16, const float* row_gate, bool single_out_bf16);
    bool can_alloc_q8_req(size_t w_bytes, size_t sc_bytes) const noexcept;
    bool ensure_q8_req(size_t w_bytes, size_t sc_bytes, void* stream) noexcept;
    bool mul_q8_requant_prepared(int ggml_type, const void* w, float scale,
                                 int n_in, int n_out, float* y, int n, int gsize, void* stream);
    bool mul_prepared(void* blas, int ggml_type, const void* w, float scale,
                      int n_in, int n_out, float* y, int n, void* stream);
    const uint16_t* find_pretransposed_scale(const void* w_planes) const noexcept;

    bool sm80_ = false;
    [[maybe_unused]] bool sm89_ = false;
    bool keep_ = false;     // reserve() may keep the scratch (constructor)
    bool kept_ = false;     // it has: release() leaves it
    int note_bf16_in_ = 0;      // the widest matrix noted for the BF16 path (its activation rows)
    size_t note_bf16_w_ = 0;    // ... and the largest one's BF16 weights
    int note_q8_in_ = 0;        // the widest Q8_0 matrix noted (its activation rows)
    size_t note_q8_sc_ = 0;     // ... and its largest transposed scale plane
    size_t w_cap_bytes_ = size_t(16) << 20;
    uint16_t* x_bf16_ = nullptr;
    size_t x_bytes_ = 0;
    uint16_t* w_bf16_ = nullptr;
    size_t w_bytes_ = 0;
    void* q8_act_ = nullptr;
    size_t q8_act_bytes_ = 0;
    uint64_t q8_act_epoch_ = 0;
    size_t kept_q8_act_bytes_ = 0;   // baseline q8_act_bytes_ reserved for native Q8_0 (0 when none reserved)
    uint16_t* q8_wscale_ = nullptr;
    size_t q8_wscale_bytes_ = 0;
    int8_t* q8_req_w_ = nullptr;
    size_t q8_req_w_bytes_ = 0;
    uint16_t* q8_req_sc_ = nullptr;
    size_t q8_req_sc_bytes_ = 0;
    std::unordered_map<const void*, const uint16_t*> pretransposed_scales_;

    struct PrefillGrpEntry {
        const int8_t* codes = nullptr;
        const void* scales = nullptr;
        int n_out = 0;
        int n_in = 0;
        int gsize = 0;
    };
    const std::unordered_map<const void*, PrefillGrpEntry>* active_ws_tma_grp_map() const noexcept;
    std::vector<void*> prefill_grp_slabs_;
    size_t prefill_grp_bytes_ = 0;
    std::unordered_map<const void*, PrefillGrpEntry> prefill_grp_map_;
    void* q8_layer_ws_tma_buf_ = nullptr;
    size_t q8_layer_ws_tma_bytes_ = 0;
    std::unordered_map<const void*, PrefillGrpEntry> transient_grp_map_;
    void* q8_act_grp_ = nullptr;
    size_t q8_act_grp_bytes_ = 0;
    uint64_t q8_act_grp_epoch_ = 0;
    int q8_act_grp_gsize_ = 0;
    int q8_act_grp_rows_ = 0;
    int q8_act_grp_cols_ = 0;
    void* q8_wgrp_scratch_ = nullptr;
    size_t q8_wgrp_scratch_bytes_ = 0;
    // Host-only multi-entry bump-arena tag for repacked G256 weights resident in `q8_wgrp_scratch_` (0 B extra VRAM).
    static constexpr int kQ8WGrpCacheMaxSegs = 8;
    static constexpr int kQ8WGrpCacheMaxEntries = 8;
    struct Q8WGrpCacheEntry {
        const void* ws[kQ8WGrpCacheMaxSegs] = {};
        int n_outs[kQ8WGrpCacheMaxSegs] = {};
        size_t c_off[kQ8WGrpCacheMaxSegs] = {};
        size_t sc_off[kQ8WGrpCacheMaxSegs] = {};
        int n_seg = 0;
        int n_in = 0;
    };
    Q8WGrpCacheEntry q8_wgrp_cache_[kQ8WGrpCacheMaxEntries] = {};
    int q8_wgrp_cache_count_ = 0;
    size_t q8_wgrp_cache_used_ = 0;
    void* q8_wgrp_cache_base_ = nullptr;
    void* q8_wgrp_cache_stream_ = nullptr;
};

}  // namespace strata::poly
