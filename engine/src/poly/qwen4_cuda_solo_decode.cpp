// src/poly/qwen4_cuda_solo_decode.cpp - CUDA SM80+/SM120 solo decode & side-stream overlap
// helpers for Qwen4 (Pillar D2 side_st_ moe_shared // moe_card overlap, Pillar D4A persistent
// 1-kernel GDN mid-chain, and moved CUDA BF16 residual flush helpers).
#include "qwen4.hpp"
#include "cuda_sm120_solo_decode_policy.hpp"
#include "strata/poly/kernels.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
#include "moe_grouped.hpp"
#include "moe_nvfp4_sm120.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_gdn_mid_chain.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#endif

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

namespace strata::poly {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)

void Qwen4::prepare_cuda_solo_decode_for_capture() {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    // Pillar D2: pre-allocate private side_st_ Q8_1 buffer (<= 9.2 KiB for solo 1..kStageRows) and
    // pre-warm q8_planes decode + split-K scratch outside capture (0 B when disabled or AUTOTUNE=0).
    if (poly::cuda_shexp_side_overlap_enabled() && n_ff_shexp_ > 0 && (n_ff_shexp_ % 32) == 0) {
        prefill_q8::warm_mmvq();
        if (side_st_) prefill_q8::warm_shexp_splitk(side_st_);
        const size_t need = static_cast<size_t>(kStageRows) * kernels::native_q8_1_bytes(n_ff_shexp_);
        if (!cuda_sh_q8_ || cuda_sh_q8_bytes_ < need) {
            void* p = nullptr;
            if (cudaMalloc(&p, need) == cudaSuccess && p) {
                if (cuda_sh_q8_) cudaFree(cuda_sh_q8_);
                cuda_sh_q8_ = p;
                cuda_sh_q8_bytes_ = need;
            } else {
                (void) cudaGetLastError();
            }
        }
    }

    // Pillar D4A: pre-warm dynamic SMEM attribute and allocate per-GDN-layer flag buffer (~93 KiB)
    // outside capture (0 B allocated when disabled or STRATA_CUDA_AUTOTUNE=0).
    if (poly::cuda_gdn_mid_chain_enabled() && n_gdn_slots_ > 0 &&
        poly::gdn_mid_chain_supported(device_, n_embd_, k_heads_, v_heads_, s_dim_)) {
        if (poly::gdn_mid_chain_warm(device_)) {
            const size_t need = static_cast<size_t>(n_gdn_slots_) *
                                static_cast<size_t>(poly::kGdnMidChainFlagsPerLayer) * sizeof(uint32_t);
            if (!d_gdn_mid_flags_ || d_gdn_mid_flags_bytes_ < need) {
                uint32_t* p = nullptr;
                if (cudaMalloc(&p, need) == cudaSuccess && p) {
                    if (st_) (void) cudaMemsetAsync(p, 0, need, cs(st_));
                    else (void) cudaMemset(p, 0, need);
                    if (d_gdn_mid_flags_) cudaFree(d_gdn_mid_flags_);
                    d_gdn_mid_flags_ = p;
                    d_gdn_mid_flags_bytes_ = need;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
    }
#endif
}

void Qwen4::release_cuda_solo_decode_scratch() noexcept {
#if !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (cuda_sh_q8_) {
        (void) cudaFree(cuda_sh_q8_);
        cuda_sh_q8_ = nullptr;
        cuda_sh_q8_bytes_ = 0;
    }
    if (d_gdn_mid_flags_) {
        (void) cudaFree(d_gdn_mid_flags_);
        d_gdn_mid_flags_ = nullptr;
        d_gdn_mid_flags_bytes_ = 0;
    }
    cuda_gdn_mid_flags_ready_ = false;
#endif
}

bool Qwen4::try_cuda_shexp_side_overlap(const Layer& L, int il, int n) {
#if defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    (void) L;
    (void) il;
    (void) n;
    return false;
#else
    if (!poly::cuda_shexp_side_overlap_enabled() || !side_st_ || !ev_side_fork_ || !ev_side_done_ ||
        hip_sh_side_pending_) {
        return false;
    }
    if (!all_cached() || bell_ || opt_.dump || L.mixed() || gelu_ || situ_beta_ > 0.f ||
        ffn_xq_skipped_ || !xq_ || !fo_ || !sg_) {
        return false;
    }
    if (il < 0 || il >= n_layer_ || !L.moe || batched(L, n) || !card_routes() || !d_slots_ || ecard_ ||
        L.card != 1 || n * n_used_ > card_rows()) {
        return false;
    }
    // Restrict D2 side_st_ overlap strictly to solo whole-graph decode (n in 1..kStageRows-1,
    // moe_sum_later(n) == true): avoids high-priority preemption regressions on SM-saturated
    // concurrent batches (in_step_) and guarantees moe_shared + moe_card + layer_tail share one graph.
    if (!whole_rec_ || in_step_ || in_read_ || direct_ || block_pass_) return false;
    if (n < 1 || n >= kStageRows || !moe_sum_later(n)) return false;

    // fuse_sh_gate guarantees sg_ was already computed on st_ during router_scores().
    if (!fuse_sh_gate(L, il, n)) return false;

    if (!L.sh_gate.p || !L.sh_up.p || !L.sh_down.p ||
        L.sh_gate.type != prefill_q8::kTypeQ8Planes || L.sh_up.type != prefill_q8::kTypeQ8Planes ||
        L.sh_down.type != prefill_q8::kTypeQ8Planes ||
        L.sh_gate.scale != 1.0f || L.sh_up.scale != 1.0f || L.sh_down.scale != 1.0f ||
        L.sh_gate.n_in != n_embd_ || L.sh_up.n_in != n_embd_ ||
        L.sh_gate.n_out != n_ff_shexp_ || L.sh_up.n_out != n_ff_shexp_ ||
        L.sh_down.n_in != n_ff_shexp_ || L.sh_down.n_out != n_embd_ ||
        (n_embd_ & 255) != 0 || (n_ff_shexp_ & 255) != 0 ||
        (reinterpret_cast<uintptr_t>(xq_) & 15u) != 0u) {
        return false;
    }

    // Require moe_card() to take a concurrent routed-MoE path (SM120 NVFP4, SM80+/SM89 fused K/IQ,
    // or native_mmvq_ids such as type-40 NVFP4) that never aliases cuda_sh_q8_ or fo_.
    const int rr = n * n_used_;
    const bool nvfp4_ok =
        !L.mxfp8_slots && moe_nvfp4_sm120_enabled() &&
        moe_nvfp4_sm120_supported((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_, n, n_used_, st_);
    const bool fused_ok =
        !L.mxfp8_slots && poly_moe_fused_enabled() &&
        poly_moe_fused_supported((int) L.gu_type, (int) L.d_type, n_embd_, n_ff_exp_) &&
        rr <= kPolyMoeMaxGroupSlots;
    const bool native_ok =
        !L.mxfp8_slots &&
        kernels::native_mmvq_ids_supported((int) L.gu_type) &&
        kernels::native_mmvq_ids_supported((int) L.u_type) &&
        kernels::native_mmvq_ids_supported((int) L.d_type);
    if (!nvfp4_ok && !fused_ok && !native_ok) return false;

    const size_t need = static_cast<size_t>(n) * kernels::native_q8_1_bytes(n_ff_shexp_);
    if (!cuda_sh_q8_ || cuda_sh_q8_bytes_ < need) {
        if (recording_) return false;
        prefill_q8::warm_mmvq();
        if (side_st_) prefill_q8::warm_shexp_splitk(side_st_);
        const size_t alloc_bytes = static_cast<size_t>(kStageRows) * kernels::native_q8_1_bytes(n_ff_shexp_);
        void* p = nullptr;
        if (cudaMalloc(&p, alloc_bytes) != cudaSuccess || !p) {
            (void) cudaGetLastError();
            return false;
        }
        if (cuda_sh_q8_) cudaFree(cuda_sh_q8_);
        cuda_sh_q8_ = p;
        cuda_sh_q8_bytes_ = alloc_bytes;
    }

    SideJoinGuard sh_guard{*this, false};
    side_fork();
    sh_guard.active = true;
    const bool ok = prefill_q8::mmvq_swiglu_q8_1(L.sh_gate.p, L.sh_gate.scale, L.sh_up.p, L.sh_up.scale,
                                                 xq_, cuda_sh_q8_, n_embd_, n_ff_shexp_, n,
                                                 clamp_shexp_[(size_t) il], side_st_);
    if (ok) {
        prefill_q8::mmvq(L.sh_down.p, cuda_sh_q8_, fo_, n_ff_shexp_, n_embd_, n, side_st_, L.sh_down.scale);
        sh_guard.active = false;
        hip_sh_side_pending_ = true;
        return true;
    }
    sh_guard.active = false;
    side_join();
    return false;
#endif
}

bool Qwen4::try_cuda_gdn_mid_chain_ro(const Block& B, const CacheSlot& S, int n) {
#if defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    (void) B;
    (void) S;
    (void) n;
    return false;
#else
    if (!poly::cuda_gdn_mid_chain_enabled()) return false;
    if (!ro_verify_ || tree_verify_ || tree16_verify_ || rows_of_ != nullptr || step_ro_verify_ ||
        gdn_state_bf16_ || opt_.dump || attn_xq_skipped_ || split_ || loop_on() || lo_ != 0) {
        return false;
    }
    if (n < 1 || n > poly::kGdnMidChainMaxRows || n > gdn_ro_max_rows_ || !d_gdn_ro_ ||
        S.gdn_ro_idx < 0 || static_cast<size_t>(S.gdn_ro_idx) >= h_gdn_ro_.size() || gdn_ro_count_ <= 0) {
        return false;
    }
    if (!xq_ || !qkv_gate_ || !beta_alpha_ || !q8_ || !ao_ || !S.past || !S.s ||
        !B.conv.p || !B.dt.p || !B.a.p || !B.o_norm.p) {
        return false;
    }
    if (!B.wqkv_gate.p || !B.beta_alpha.p || !B.wo.p ||
        B.wqkv_gate.type != prefill_q8::kTypeQ8Planes || B.beta_alpha.type != prefill_q8::kTypeQ8Planes ||
        B.wo.type != prefill_q8::kTypeQ8Planes ||
        B.wqkv_gate.scale != 1.0f || B.beta_alpha.scale != 1.0f || B.wo.scale != 1.0f ||
        B.wqkv_gate.n_in != n_embd_ || B.wqkv_gate.n_out != (conv_dim_ + d_inner_) ||
        B.beta_alpha.n_in != n_embd_ || B.beta_alpha.n_out != (2 * v_heads_) ||
        B.wo.n_in != d_inner_ || B.wo.n_out != n_embd_) {
        return false;
    }
    if (!poly::gdn_mid_chain_supported(device_, n_embd_, k_heads_, v_heads_, s_dim_)) return false;

    const size_t flag_bytes = static_cast<size_t>(gdn_ro_count_) *
                              static_cast<size_t>(poly::kGdnMidChainFlagsPerLayer) * sizeof(uint32_t);
    if (!d_gdn_mid_flags_ || d_gdn_mid_flags_bytes_ < flag_bytes) {
        if (recording_) return false;
        if (!poly::gdn_mid_chain_warm(device_)) return false;
        uint32_t* p = nullptr;
        if (cudaMalloc(&p, flag_bytes) != cudaSuccess || !p) {
            (void) cudaGetLastError();
            return false;
        }
        if (d_gdn_mid_flags_) cudaFree(d_gdn_mid_flags_);
        d_gdn_mid_flags_ = p;
        d_gdn_mid_flags_bytes_ = flag_bytes;
    }

    if (recording_ && !whole_rec_) {
        uint32_t* const layer_flags =
            d_gdn_mid_flags_ + static_cast<size_t>(S.gdn_ro_idx) * poly::kGdnMidChainFlagsPerLayer;
        ck(cudaMemsetAsync(layer_flags, 0,
                           static_cast<size_t>(poly::kGdnMidChainFlagsPerLayer) * sizeof(uint32_t), cs(st_)),
           "gdn mid chain layer flags");
    } else if (S.gdn_ro_idx == 0 || !cuda_gdn_mid_flags_ready_) {
        ck(cudaMemsetAsync(d_gdn_mid_flags_, 0, flag_bytes, cs(st_)), "gdn mid chain flags");
        cuda_gdn_mid_flags_ready_ = true;
    }

    const Q4GdnRoLayer& rl = h_gdn_ro_[static_cast<size_t>(S.gdn_ro_idx)];
    GdnMidChainArgs args{};
    args.wqg_planes = B.wqkv_gate.p;
    args.wba_planes = B.beta_alpha.p;
    args.wo_planes = B.wo.p;
    args.conv_w = fp(B.conv);
    args.past = S.past;
    args.dt = fp(B.dt);
    args.a = fp(B.a);
    args.state = S.s;
    args.o_norm = fp(B.o_norm);
    args.xq_in = xq_;
    args.qkv_gate = qkv_gate_;
    args.beta_alpha = beta_alpha_;
    args.ro_raw_qkv = rl.raw_qkv;
    args.qkv_out = rl.qkv;
    args.alpha_out = rl.alpha;
    args.beta_out = rl.beta;
    args.yq = q8_;
    args.bo = ao_;
    args.flags = d_gdn_mid_flags_ + static_cast<size_t>(S.gdn_ro_idx) * poly::kGdnMidChainFlagsPerLayer;
    args.epoch = 1u;
    args.rows = n;
    args.eps = rms_eps_;
    return poly::gdn_mid_chain_run(args, st_);
#endif
}

void Qwen4::flush_cuda_r_bf16() {
    if (!cuda_r_bf16_live_) return;
    const int n = cuda_r_bf16_rows_;
    float* r_dst = cuda_r_bf16_r_ptr_ ? cuda_r_bf16_r_ptr_ : r_;
    cuda_r_bf16_live_ = false;
    cuda_r_bf16_rows_ = 0;
    cuda_r_bf16_r_ptr_ = nullptr;
    if (n > 0 && r_dst && gr_gate_) {
        q4_bf16_to_f32(gr_gate_, r_dst, (size_t) n * (size_t) hc_dim_, st_);
    }
}

void Qwen4::flush_cuda_ao_bf16() {
    if (!cuda_ao_bf16_live_) return;
    const int n = cuda_ao_bf16_rows_;
    cuda_ao_bf16_live_ = false;
    cuda_ao_bf16_rows_ = 0;
    if (n > 0 && ao_) {
        void* scratch = (gr_xn_ != nullptr && n <= buf_rows_) ? static_cast<void*>(gr_xn_) : nullptr;
        q4_bf16_to_f32_inplace(ao_, scratch, (size_t) n * (size_t) n_embd_, st_);
    }
}

void Qwen4::flush_cuda_xn_bf16() {
    if (!cuda_xn_bf16_live_) return;
    const int n = cuda_xn_bf16_rows_;
    cuda_xn_bf16_live_ = false;
    cuda_xn_bf16_rows_ = 0;
    if (n > 0 && xn_) {
        void* scratch = (gr_xn_ != nullptr && n <= buf_rows_) ? static_cast<void*>(gr_xn_) : nullptr;
        q4_bf16_to_f32_inplace(xn_, scratch, (size_t) n * (size_t) n_embd_, st_);
    }
}

void Qwen4::flush_cuda_bf16_all() {
    flush_cuda_r_bf16();
    flush_cuda_ao_bf16();
    flush_cuda_xn_bf16();
}
#endif

}  // namespace strata::poly
