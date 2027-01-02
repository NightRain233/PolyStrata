// src/poly/muse_nvfp4_dense.hpp - Persistent native ModelOpt QAT NVFP4 dense linear engine
// for Muse-Glimmer-1.5-30B target and wide NVFP4 DFlash-2 drafter on Blackwell sm_120+ (sm_121a GB10 UMA).
//
// Keeps a single zero-duplication weight arena in cuBLASLt-native format (contiguous adjacent-nibble E2M1
// [N_pad128, K/2] + 128x4-swizzled UE4M3 block-16 scales [N_pad128, K_sc_pad16]), executing:
//   - M == 1 (and optional test-only head_f32 M <= 16 lm_head): custom FP32-activation
//     GEMV directly on the persistent (d_fp4, d_sf) arena (exact W4A32, 0 B stack, CUDA Graph safe).
//   - M >= 2: pre-cached cuBLASLt NVFP4 (sk=1, ws=0B preferred, POINTER_MODE_DEVICE) with fused
//     SwiGLU -> NVFP4 activation quantization, strip4096 for large M >= 1024 && N > 8192, and
//     100% CUDA Graph capture/replay parity with zero host sync.
//
// Compiles cleanly as zero-cost stubs on Metal / SYCL / HIP / GFX906 / NO_GPU / CUDA < 12.8.
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>

namespace strata::poly::muse_nvfp4_dense {

struct Nvfp4Matrix {
    uint8_t* d_fp4 = nullptr;        ///< [n_out_pad128, n_in / 2] adjacent-nibble E2M1 (tail rows >= n_out zeroed)
    uint8_t* d_sf = nullptr;         ///< [n_out_pad128, k_sc_pad16] 128x4-swizzled UE4M3 scales
    int n_out = 0;                   ///< logical output rows
    int n_out_pad128 = 0;            ///< (n_out + 127) & ~127
    int n_in = 0;                    ///< input features (multiple of 64)
    int k_sc_pad16 = 0;              ///< (((n_in / 16) + 3) / 4) * 4
    float w_scale = 1.0f;            ///< global weight_scale_2 multiplier
    float in_scale = 0.0f;           ///< static input_scale (g_x) when has_in_scale == true
    bool has_in_scale = false;       ///< true -> static input_scale (skip dynamic amax)
    float* d_static_alpha = nullptr; ///< device float = in_scale * w_scale when has_in_scale
    int pair_n = 0;                  ///< > 0 when gate/up rows are interleaved in [gate(ns), up(ns)] pairs of <= pair_n

    bool valid() const noexcept { return d_fp4 != nullptr && d_sf != nullptr && n_out > 0 && n_in > 0; }
};

/// Zero-copy row sub-slice of an Nvfp4Matrix. Requires `row0 % 128 == 0` so 128x4 scale swizzle
/// advances by an exact whole number of 128-row tiles (`row0 * k_sc_pad16` bytes).
inline Nvfp4Matrix slice_rows(const Nvfp4Matrix& m, int row0, int n_rows) noexcept {
    Nvfp4Matrix s{};
    if (!m.valid() || (row0 & 127) != 0 || row0 < 0 || n_rows <= 0 || row0 + n_rows > m.n_out) return s;
    s.d_fp4 = m.d_fp4 + static_cast<size_t>(row0) * static_cast<size_t>(m.n_in >> 1);
    s.d_sf = m.d_sf + static_cast<size_t>(row0) * static_cast<size_t>(m.k_sc_pad16);
    s.n_out = n_rows;
    s.n_out_pad128 = (n_rows + 127) & ~127;
    s.n_in = m.n_in;
    s.k_sc_pad16 = m.k_sc_pad16;
    s.w_scale = m.w_scale;
    s.in_scale = m.in_scale;
    s.has_in_scale = m.has_in_scale;
    s.d_static_alpha = m.d_static_alpha;
    return s;
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_HIP_GFX906) || defined(STRATA_NO_GPU)

inline bool enabled() noexcept { return false; }
inline void set_enabled_for_test(int) noexcept {}
inline int override_for_test() noexcept { return -1; }
inline int env_value() noexcept { return -1; }
inline bool head_f32_enabled() noexcept { return false; }
inline void set_head_f32_for_test(int) noexcept {}
inline bool sm120_plan_enabled(int = 0) noexcept { return false; }
inline void set_sm120_plan_for_test(int) noexcept {}
inline bool sm121_l2_prefill_enabled(int = 0) noexcept { return false; }
inline void set_sm121_l2_prefill_for_test(int) noexcept {}
inline bool device_supported(int = 0) noexcept { return false; }

inline void split_qkv_gate(const float*, float*, float*, float*, float*, int, int, int, void*) {}
inline void split_qkv(const float*, float*, float*, float*, int, int, int, void*) {}
inline void split_2way(const float*, float*, float*, int, int, int, void*) {}

class Nvfp4LinearCtx {
public:
    Nvfp4LinearCtx() = default;
    ~Nvfp4LinearCtx() = default;
    Nvfp4LinearCtx(const Nvfp4LinearCtx&) = delete;
    Nvfp4LinearCtx& operator=(const Nvfp4LinearCtx&) = delete;
    Nvfp4LinearCtx(Nvfp4LinearCtx&&) noexcept = default;
    Nvfp4LinearCtx& operator=(Nvfp4LinearCtx&&) noexcept = default;

    void reset() noexcept {}
    void begin_pass(int, int, bool = false) {}
    void end_upload(void*) {}
    size_t arena_bytes() const noexcept { return 0; }
    size_t scratch_bytes() const noexcept { return 0; }
    size_t release_scratch() noexcept { return 0; }
    bool restore_scratch(std::string* = nullptr) noexcept { return true; }
    size_t released_scratch_bytes() const noexcept { return 0; }
    size_t shed_arena_vmm(size_t, void*, const std::function<void()>&) { return 0; }
    bool restore_arena_vmm(void*, std::string* = nullptr) { return true; }
    size_t arena_shed_bytes() const noexcept { return 0; }
    size_t arena_vmm_mapped_bytes() const noexcept { return 0; }
    bool arena_vmm_active() const noexcept { return false; }
    int sm_count() const noexcept { return 0; }
    bool sm120_plan_active() const noexcept { return false; }
    uint64_t narrow_tc_launches_for_test() const noexcept { return 0; }
    bool replay_narrow_tc_strided_for_test(const Nvfp4Matrix&, float*, int, int, void*, int = 0) { return false; }
    size_t y_pad_cap_for_test(int = 0) const noexcept { return 0; }
    size_t nv4_plan_count_for_test() const noexcept { return 0; }
    int bf16_last_bench_tried_for_test() const noexcept { return 0; }
    size_t bf16_plan_ws_bytes_for_test(int, int, int) const noexcept { return 0; }
    bool sm121_l2_prefill_active() const noexcept { return false; }
    bool sm121_pad16_active() const noexcept { return false; }
    uint32_t* slot_amax_u32(int = 0) const noexcept { return nullptr; }

    Nvfp4Matrix reserve_or_upload_ggml(int, const void*, int, int, float, float, bool, void*) { return {}; }
    Nvfp4Matrix reserve_or_upload_ggml_fused(int, const void* const*, const int*, int, int, float, float, bool, void*) {
        return {};
    }
    Nvfp4Matrix reserve_or_upload_ggml_paired(int, const void*, const void*, int, int, int, float, float, bool, void*) {
        return {};
    }
    Nvfp4Matrix reserve_or_upload_modelopt(int, const void* const*, const void* const*, const int*, int, int, float,
                                           void*) {
        return {};
    }
    void prewarm(int, int, int, const int*, int, const int*, int, void*, bool = false, int = 1, bool = true) {}
    void prewarm_sm121_prefill(int, int, int, int, int, int, const int*, int, void*, bool = false) {}
    void ensure_bf16_plan(int, int, int, void* = nullptr, bool = false) {}
    void matmul(const Nvfp4Matrix&, const float*, float*, int, void*, int = 0, bool = false) {}
    void matmul_from_bf16(const Nvfp4Matrix&, const void*, bool, void*, bool, int, void*, int = 0) {}
    void swiglu_down(const Nvfp4Matrix&, const float*, float*, float*, int, int, void*, int = 0) {}
    void ffn_paired_l2_prefill(const Nvfp4Matrix&, const Nvfp4Matrix&, const void*, bool, const float*, float, float*,
                               const float*, float, void*, bool, int, int, void*, int = 0) {}
    void ffn_paired_decode(const Nvfp4Matrix&, const Nvfp4Matrix&, const float*, float*, float*, float*, int, int,
                           void*, int = 0) {}
    bool bf16_matmul_f32(const void*, const float*, float*, int, int, int, void*, int = 0) { return false; }
};

#else

/// True when STRATA_CUDA_MUSE_NVFP4_DENSE is enabled via test override, explicit env (=1),
/// or active CUDA tier default (sm121-gb10-128g-uma Muse-Glimmer autotune).
bool enabled() noexcept;

/// Test override for STRATA_CUDA_MUSE_NVFP4_DENSE: -1 = read env/tier default, 0 = force OFF, 1 = force ON.
void set_enabled_for_test(int mode) noexcept;

/// Returns current test override (-1, 0, or 1).
int override_for_test() noexcept;

/// Returns cached tri-state STRATA_CUDA_MUSE_NVFP4_DENSE env value (-1 unset/empty, 0 falsy, 1 truthy).
int env_value() noexcept;

/// Test-only W4A32 lm_head path for M <= 16 (default false; controlled via set_head_f32_for_test()).
bool head_f32_enabled() noexcept;
void set_head_f32_for_test(int mode) noexcept;

/// True when high-SM sm_120 full-width + Stream-K/benchmarked cuBLASLt plan selection is enabled
/// (STRATA_CUDA_MUSE_NVFP4_SM120_PLAN=0|1; default cuda_autotune_enabled() && cuda_muse_nvfp4_high_sm_device()).
bool sm120_plan_enabled(int sm_count) noexcept;

/// Test override for STRATA_CUDA_MUSE_NVFP4_SM120_PLAN: -1 = read env/default, 0 = force OFF, 1 = force ON.
void set_sm120_plan_for_test(int mode) noexcept;

/// True when verified sm121-gb10-128g-uma optimizations are enabled (L2-hot N-paired FFN, fused
/// non-GEMM prefill, and double-buffered pinned ping-pong NVFP4 upload staging; C++-only test
/// override or cuda_autotune_enabled() && !sm120_plan_enabled(sm_count) &&
/// is_cuda_sm121_gb10_128g_uma_hw(cuda_hw_topo())).
bool sm121_l2_prefill_enabled(int sm_count = 0) noexcept;

/// Test override for sm121_l2_prefill_enabled(): -1 = auto, 0 = force OFF, 1 = force ON.
void set_sm121_l2_prefill_for_test(int mode) noexcept;

/// True when compiled with cuBLASLt NVFP4 (CUDA >= 12.8, non-HIP) and `device` is SM 12.0+.
bool device_supported(int device = 0) noexcept;

/// Fused GPU split of `[M, q_dim + 2*kv_dim + q_dim]` into `(q, k, v, gate)`.
void split_qkv_gate(const float* src, float* q, float* k, float* v, float* gate,
                    int M, int q_dim, int kv_dim, void* stream);

/// Fused GPU split of `[M, q_dim + 2*kv_dim]` into `(q, k, v)`.
void split_qkv(const float* src, float* q, float* k, float* v,
               int M, int q_dim, int kv_dim, void* stream);

/// Fused GPU split of `[M, n_a + n_b]` into `(a, b)`.
void split_2way(const float* src, float* a, float* b, int M, int n_a, int n_b, void* stream);

class Nvfp4LinearCtx {
public:
    Nvfp4LinearCtx();
    ~Nvfp4LinearCtx();
    Nvfp4LinearCtx(const Nvfp4LinearCtx&) = delete;
    Nvfp4LinearCtx& operator=(const Nvfp4LinearCtx&) = delete;
    Nvfp4LinearCtx(Nvfp4LinearCtx&&) noexcept;
    Nvfp4LinearCtx& operator=(Nvfp4LinearCtx&&) noexcept;

    /// Releases all GPU weight arena, scratch, and cached cuBLASLt descriptors.
    void reset() noexcept;

    /// Two-pass upload lifecycle:
    /// - pass == 0: resets reservation counters (zero allocations).
    /// - pass == 1: allocates single contiguous weight arena + static alpha table + temporary upload staging
    ///   (double-buffered `cudaHostAlloc` pinned ping-pong staging is whitelisted to `sm121-gb10-128g-uma`
    ///   when `sm121_l2_prefill_enabled(sm_count)` is true; other tiers use the device `d_stage` / direct H2D path).
    void begin_pass(int pass, int device, bool use_vmm = false);

    /// Commits batched static `d_static_alphas` to device, synchronizes `stream`, and frees the
    /// temporary upload staging buffers. Must be called after pass-1 uploads and before any
    /// `prewarm*()` or GEMM execution (calling `prewarm()`, `prewarm_sm121_prefill()`, `matmul()`,
    /// `matmul_from_bf16()`, `swiglu_down()`, `ffn_paired_l2_prefill()`, or `ffn_paired_decode()`
    /// while an upload is pending throws `std::logic_error`).
    void end_upload(void* stream);

    size_t arena_bytes() const noexcept;
    size_t scratch_bytes() const noexcept;
    size_t release_scratch() noexcept;
    bool restore_scratch(std::string* err_out = nullptr) noexcept;
    size_t released_scratch_bytes() const noexcept;
    size_t shed_arena_vmm(size_t target_bytes, void* stream, const std::function<void()>& before_unmap_cb);
    bool restore_arena_vmm(void* stream, std::string* err_out = nullptr);
    size_t arena_shed_bytes() const noexcept;
    size_t arena_vmm_mapped_bytes() const noexcept;
    bool arena_vmm_active() const noexcept;
    int sm_count() const noexcept;
    bool sm120_plan_active() const noexcept;
    uint64_t narrow_tc_launches_for_test() const noexcept;
    /// Test-only helper: replays the native sm_120a narrow-M TC kernel with an explicit `y_ldc`
    /// using the already-quantized activation slot from the immediately preceding `matmul()` call.
    bool replay_narrow_tc_strided_for_test(const Nvfp4Matrix& w, float* d_y, int M, int y_ldc,
                                           void* stream, int slot = 0);
    size_t y_pad_cap_for_test(int slot = 0) const noexcept;
    size_t nv4_plan_count_for_test() const noexcept;
    int bf16_last_bench_tried_for_test() const noexcept;
    size_t bf16_plan_ws_bytes_for_test(int M, int N, int K) const noexcept;
    bool sm121_l2_prefill_active() const noexcept;
    bool sm121_pad16_active() const noexcept;
    uint32_t* slot_amax_u32(int slot = 0) const noexcept;

    /// Reserve (pass 0) or repack & upload (pass 1) a single ggml kTypeNVFP4 (40) host matrix.
    Nvfp4Matrix reserve_or_upload_ggml(int pass, const void* host_ggml, int n_out, int n_in,
                                       float w_scale, float in_scale, bool has_in_scale, void* stream);

    /// Reserve (pass 0) or row-concatenate & repack (pass 1) multiple ggml kTypeNVFP4 host matrices into one arena entry.
    Nvfp4Matrix reserve_or_upload_ggml_fused(int pass, const void* const* host_parts, const int* part_rows,
                                             int n_parts, int n_in, float w_scale, float in_scale,
                                             bool has_in_scale, void* stream);

    /// Reserve (pass 0) or repack & upload (pass 1) two `[n_half, n_in]` ggml kTypeNVFP4 matrices interleaved as
    /// `[a_chunk(ns_p), b_chunk(ns_p)]` pairs of width `<= pair_n` (0 extra arena bytes vs fused upload).
    Nvfp4Matrix reserve_or_upload_ggml_paired(int pass, const void* host_a, const void* host_b,
                                              int n_half, int pair_n, int n_in, float w_scale,
                                              float in_scale, bool has_in_scale, void* stream);

    /// Reserve (pass 0) or directly upload (pass 1) ModelOpt safetensors NVFP4 (adjacent U8 E2M1 + linear F8_E4M3 scales).
    Nvfp4Matrix reserve_or_upload_modelopt(int pass, const void* const* host_fp4_parts,
                                           const void* const* host_sf_parts, const int* part_rows,
                                           int n_parts, int n_in, float w_scale, void* stream);

    /// Pre-allocate scratch for `n_slots` (1 or 2) and pre-cache cuBLASLt NVFP4 algos BEFORE CUDA Graph capture.
    /// `nk_pairs` is `[n_out_0, n_in_0, n_out_1, n_in_1, ...]`.
    /// When `allow_bench == false` (hot-path calls), misses use heuristic selection without synchronous benchmarking.
    void prewarm(int max_m, int max_k, int max_n_pad128, const int* nk_pairs, int n_shapes,
                 const int* m_buckets, int n_m_buckets, void* stream, bool with_bf16 = false, int n_slots = 1,
                 bool allow_bench = true);

    /// Allocate SM121 L2-paired prefill scratch and prewarm/benchmark (sk >= 0 only) BF16-output cuBLASLt plans.
    /// When `q_dim == 0 || qkvg_n == 0` (decode-only paired fallback), skips prefill-only scratch and prefill plans.
    /// Set `need_dyn_gu_bf16 = true` when any paired `w_gate_up` lacks static `in_scale` so `d_gu_bf16_tile`
    /// guarantees `>= mp16 * n_embd * sizeof(bf16)` for dynamic-scale norm staging.
    void prewarm_sm121_prefill(int max_m, int n_embd, int q_dim, int qkvg_n, int n_ff, int pair_n,
                               const int* decode_m_buckets, int n_decode_m, void* stream,
                               bool need_dyn_gu_bf16 = false);

    /// Pre-cache a cuBLASLt BF16 -> FP32 plan for `(M, N, K)` before CUDA Graph capture.
    void ensure_bf16_plan(int M, int N, int K, void* stream = nullptr, bool allow_bench = false);

    /// Execute `Y[M, N] = X[M, K] @ W[N, K]^T` on `stream` (CUDA Graph safe when prewarmed).
    /// `slot` selects independent scratch (`0` for primary stream, `1` for concurrent auxiliary stream).
    void matmul(const Nvfp4Matrix& w, const float* d_x, float* d_y, int M, void* stream,
                int slot = 0, bool force_gemv_m1 = false);

    /// Execute `Y[M, N] = X_bf16[M, K] @ W[N, K]^T` from BF16 activation `d_x_bf16`, writing BF16 or FP32 `d_y`.
    void matmul_from_bf16(const Nvfp4Matrix& w, const void* d_x_bf16, bool amax_already_in_slot,
                          void* d_y, bool y_is_bf16, int M, void* stream, int slot = 0);

    /// Fused `H = silu(gate) * up` (from `[M, 2*n_ff]` row-concatenated `d_gate_up`) followed by NVFP4 `w_down`.
    /// When `M == 1`, writes `H` into `d_h_m1` (or internal scratch if nullptr) and runs W4A32 GEMV.
    void swiglu_down(const Nvfp4Matrix& w_down, const float* d_gate_up, float* d_y, float* d_h_m1,
                     int M, int n_ff, void* stream, int slot = 0);

    /// SM121 L2-hot N-paired FFN prefill: fused Post-Attn Norm + FP32 residual add + Pre-FFN Norm -> NVFP4 ->
    /// paired BF16 `w_gate_up` tiles -> streaming paired-tile SwiGLU NVFP4 -> `w_down` into `d_fo` (tiled in `m_tile=2048`).
    void ffn_paired_l2_prefill(const Nvfp4Matrix& w_gate_up, const Nvfp4Matrix& w_down,
                               const void* d_ao, bool ao_is_bf16,
                               const float* w_post_attn, float post_eps,
                               float* d_r,
                               const float* w_ffn_norm, float pre_eps,
                               void* d_fo, bool fo_is_bf16,
                               int M, int n_ff, void* stream, int slot = 0);

    /// Paired-layout FFN execution for `M == 1` (exact W4A32 GEMV) and `M >= 2` (full-width BF16 gate_up +
    /// paired BF16 SwiGLU -> NVFP4 -> FP32 `w_down`, 100% CUDA Graph capture/replay safe).
    void ffn_paired_decode(const Nvfp4Matrix& w_gate_up, const Nvfp4Matrix& w_down,
                           const float* d_xn, float* d_gu_buf, float* d_fo, float* d_h_m1,
                           int M, int n_ff, void* stream, int slot = 0);

    /// Execute `Y_f32[M, N] = X_f32[M, K] @ W_bf16[N, K]^T` via cuBLASLt BF16 Tensor Cores.
    /// Returns false if unsupported or heuristic failed (caller falls back cleanly).
    bool bf16_matmul_f32(const void* d_w_bf16, const float* d_x_f32, float* d_y_f32,
                         int M, int N, int K, void* stream, int slot = 0);

private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

#endif

}  // namespace strata::poly::muse_nvfp4_dense
