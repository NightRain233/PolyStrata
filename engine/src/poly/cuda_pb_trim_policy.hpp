// src/poly/cuda_pb_trim_policy.hpp - Pure C++17 policy for CUDA-only prompt scratch trims
// and calibrated solo prompt-batch overhead estimation (zero CUDA/OS/env dependencies).
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

/// Inputs for the three CUDA-native Qwen4 prompt scratch trims inside `Qwen4::assign_scratch()`.
/// Strictly gated on `is_cuda_native && two_scratch && buf_rows >= stage_rows && !dump && autotune_on`
/// so Metal, HIP, SYCL, non-VMM/decode layouts, `--dump-layers`, and `STRATA_CUDA_AUTOTUNE=0` stay 100% byte-identical.
struct CudaPromptScratchTrimInputs {
    bool is_cuda_native = false;
    bool two_scratch = false;
    int buf_rows = 0;
    int stage_rows = 32;
    bool dump = false;
    bool autotune_on = false;
    int batch = 0;
    int window = 0;

    // Model & Qwen4 geometry
    int n_embd = 0;
    int hc = 0;
    int hc_dim = 0;
    bool has_ple = false;
    int conv_dim = 0;
    int d_inner = 0;
    int s_dim = 0;
    int k_heads = 0;
    int v_heads = 0;

    // Runtime feature & hardware state
    int sm_major = 0;
    bool gdn_prompt_enabled = false;
    bool gdn_state_bf16 = false;
    bool all_gdn_blocks_fused_ok = false;
    size_t gdn_work_bytes = 0;
    int8_t gr_up_scratch_latched = -1;
    bool prefill_bf16_act_enabled = false;
};

struct CudaPromptScratchTrimPlan {
    bool ple_inplace_gate = false;
    bool gdn_prompt_trim = false;
    bool gr_gate_half_bf16 = false;
    size_t gr_gate_floats = 0;
    size_t proj_floats = 0;
    size_t qkv_floats = 0;
    size_t z_floats = 0;
    size_t ple_tmp_floats = 0;
};

inline constexpr bool cuda_prompt_trim_base_ok(bool is_cuda_native, bool two_scratch, int buf_rows,
                                               int stage_rows, bool dump, bool autotune_on) noexcept {
    return is_cuda_native && two_scratch && buf_rows >= stage_rows && stage_rows > 0 && !dump && autotune_on;
}

/// Pure planner for Qwen4's three orthogonal CUDA-only prompt scratch trims:
///   Trim 1: In-place `ple_gated_ = ple_k_` in `q4_ple_gate_norm_kernel` (`ple_tmp`: `3*hc_dim + n_embd` -> `2*hc_dim + n_embd`).
///   Trim 2: Solo SM80+ fused GDN prompt arena trim (`proj_=0`, `z_=0`, `qkv_` sized to `max(gdn_work_bytes, min(n,15)*conv_dim)`).
///           Keeps `qkv_gate_` and `gated_` full FP32 so `n<128`, `in_pass_mark`, and non-Q8 fallbacks remain 100% safe.
///   Trim 3: Half-width BF16 `gr_gate_` (`(n * hc_dim + 1) / 2` floats) when `gr_up_scratch_latched == 1` and
///           `prefill_bf16_act_enabled` (paired with fail-closed chunking in unfused `gr_up` fallback).
inline constexpr CudaPromptScratchTrimPlan plan_cuda_qwen4_prompt_trim(const CudaPromptScratchTrimInputs& in) noexcept {
    CudaPromptScratchTrimPlan out{};
    const size_t n = in.buf_rows > 0 ? static_cast<size_t>(in.buf_rows) : 0u;
    const size_t hc_dim = in.hc_dim > 0 ? static_cast<size_t>(in.hc_dim) : 0u;
    const size_t n_embd = in.n_embd > 0 ? static_cast<size_t>(in.n_embd) : 0u;
    const size_t conv_dim = in.conv_dim > 0 ? static_cast<size_t>(in.conv_dim) : 0u;
    const size_t d_inner = in.d_inner > 0 ? static_cast<size_t>(in.d_inner) : 0u;

    // Baseline untrimmed sizes (100% identical to pre-trim assign_scratch()).
    out.gr_gate_floats = n * hc_dim;
    out.proj_floats = n * conv_dim;
    out.qkv_floats = n * conv_dim;
    out.z_floats = n * d_inner;
    out.ple_tmp_floats = in.has_ple ? (3u * n * hc_dim + n * n_embd) : 0u;

    if (!cuda_prompt_trim_base_ok(in.is_cuda_native, in.two_scratch, in.buf_rows, in.stage_rows, in.dump,
                                  in.autotune_on)) {
        return out;
    }

    // Trim 1: In-place ple_gated_ = ple_k_ (block_sum_256 syncs before gated writes; ple_k is dead afterward).
    if (in.has_ple && hc_dim > 0) {
        out.ple_inplace_gate = true;
        out.ple_tmp_floats = 2u * n * hc_dim + n * n_embd;
    }

    // Trim 2: Solo SM80+ fused GDN prompt trim (n=1..15 uses q4_gdn_decode_fused; n>=16 uses q4_gdn_prompt_fused*).
    // Require window < stage_rows so speculative window() with snap_bits!=0 never enters gdn() under prompt_scratch_.
    // Neither path touches proj_ or z_, and qkv_ only needs max(q4_gdn_prompt_work_bytes, min(n,15) * conv_dim).
    const bool gdn_ok = in.batch == 0 && in.window < in.stage_rows && in.gdn_prompt_enabled && !in.gdn_state_bf16 &&
                        in.sm_major >= 8 && in.s_dim == 128 && in.k_heads == 16 &&
                        (in.v_heads == 32 || in.v_heads == 48) && conv_dim > 0 && d_inner > 0 &&
                        (((conv_dim + d_inner) & 3u) == 0u) && in.all_gdn_blocks_fused_ok && in.gdn_work_bytes > 0u;
    if (gdn_ok) {
        const size_t work_floats = (in.gdn_work_bytes + sizeof(float) - 1u) / sizeof(float);
        const size_t full_qkv = n * conv_dim;
        if (work_floats <= full_qkv) {
            const size_t dec_rows = n < 15u ? n : 15u;
            const size_t dec_floats = dec_rows * conv_dim;
            const size_t need_qkv = work_floats > dec_floats ? work_floats : dec_floats;
            out.gdn_prompt_trim = true;
            out.proj_floats = 0u;
            out.z_floats = 0u;
            out.qkv_floats = need_qkv < full_qkv ? need_qkv : full_qkv;
        }
    }

    // Trim 3: Half-width BF16 gr_gate_ (exact fit for [n, hc_dim] BF16 residual and [n, n_embd] FP32 DFlash2 tap).
    if (in.gr_up_scratch_latched == 1 && in.prefill_bf16_act_enabled && in.hc >= 2 && in.n_embd > 0 &&
        in.hc_dim == in.hc * in.n_embd) {
        out.gr_gate_half_bf16 = true;
        out.gr_gate_floats = (n * hc_dim + 1u) / 2u;
    }

    return out;
}

/// Trim 4: Single-half `r_` in `Engine::shared_scratch()` when solo CUDA-native `all_cached` call-major prefill
/// guarantees `Engine::read()` never uses the layer-major ping-pong second half (`r0 + part`).
inline constexpr int resolve_cuda_shared_scratch_r_halves(bool is_cuda_native, bool two_scratch, int buf_rows,
                                                          int stage_rows, bool dump, bool autotune_on,
                                                          int read_rows, int rows, bool all_cached, int batch,
                                                          bool split, bool moe_agg) noexcept {
    if (read_rows <= rows) return 1;
    if (cuda_prompt_trim_base_ok(is_cuda_native, two_scratch, buf_rows, stage_rows, dump, autotune_on) &&
        all_cached && batch == 0 && !split && !moe_agg) {
        return 1;
    }
    return 2;
}

/// Fail-closed row chunk cap when unfused `lin(w.up, gr_lo_, gr_gate_, n)` runs with a half-width `gr_gate_`.
/// Returns 0 if `gr_gate_floats > 0` cannot fit even a single `hc_dim` FP32 row (caller must fail closed).
inline constexpr int cuda_gr_gate_chunk_rows(size_t gr_gate_floats, int hc_dim, int n) noexcept {
    if (n <= 0) return 0;
    if (hc_dim <= 0 || gr_gate_floats == 0u) return n;
    const size_t cap = gr_gate_floats / static_cast<size_t>(hc_dim);
    if (cap == 0u) return 0;
    return cap < static_cast<size_t>(n) ? static_cast<int>(cap) : n;
}

/// Calibrated post-trim solo prompt-batch VRAM overhead estimate for `sm89-24g-linux-resident` NVFP4.
/// Accounts for:
///   - trimmed `prompt_map_` (`hx_/hf_/mq_/mq2_/mqx_` + post-trim `scratch_batch_` + fixed `extra_bytes`)
///   - settled `work_map_` (`0` after `reconcile_settled_cuda_mmq()` when `settled_work_reclaimed`)
///   - `DenseTc` prompt scratch + `base_alloc` + post-cache bit-plane LM head (`278 MiB`).
struct Nvfp4AdaPbOverheadInputs {
    size_t pb = 0;
    size_t prompt_trimmed_bytes = 0;
    size_t shared_sc_bytes = 0;
    size_t extra_bytes = 0;
    size_t q_max = 0;
    size_t window = 2;
    size_t n_vocab = 0;
    bool settled_work_reclaimed = true;
    size_t trimmed_scratch_kib_per_row = 208u;  // calibrated post-trim Qwen4-35B scratch_batch_ atop #1679 (measured 1,068/818/568/316 MiB @ 4096/3072/2048/1024)
};

/// Conservative fraction (5/8) of the draft MoE layer's VRAM that #1679's elastic-KV draft-evict-first
/// policy can transiently lend during solo read() without evicting any trunk expert (0 under explicit --vram-reserve-mib).
inline constexpr uint64_t cuda_elastic_draft_pb_credit_bytes(uint64_t draft_expert_vram_bytes,
                                                             bool explicit_reserve) noexcept {
    return explicit_reserve ? 0u : (draft_expert_vram_bytes * 5u) / 8u;
}

inline constexpr uint64_t estimate_nvfp4_ada_solo_pb_overhead_bytes(const Nvfp4AdaPbOverheadInputs& in) noexcept {
    if (in.pb == 0u) return 0u;
    const size_t floor_sc = in.pb * (in.trimmed_scratch_kib_per_row << 10);
    const size_t scratch_est = in.shared_sc_bytes > floor_sc ? in.shared_sc_bytes : floor_sc;
    const size_t q_eff = in.q_max > 8192u ? in.q_max : 8192u;
    const size_t work_est = in.settled_work_reclaimed ? 0u : (in.pb * q_eff * sizeof(float));
    // DenseTc::reserve() keeps Q8 activation planes (~13/8 B/elem + 5 MiB; 57/44/31 MiB @ 4096/3072/2048 for q_max=8192,
    // scaling linearly for wider models such as q_max=16384).
    const size_t dense_tc_est = in.pb * ((in.q_max * 13u + 7u) / 8u) + (size_t(5) << 20);
    const size_t win_eff = in.window > 2u ? in.window : 2u;
    const size_t base_alloc = win_eff * in.n_vocab * sizeof(float) + (size_t(48) << 20) + in.pb * (size_t(4) << 10);
    constexpr size_t kLmHeadAllowance = size_t(278) << 20;
    return static_cast<uint64_t>(in.prompt_trimmed_bytes + in.extra_bytes + scratch_est + work_est + dense_tc_est +
                                 base_alloc + kLmHeadAllowance);
}

}  // namespace strata::poly
