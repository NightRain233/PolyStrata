// src/poly/qwen4_cuda_qsa_prefill.cpp - Decoupled L2-resident QSA prefill execution helpers
// for Qwen4::attn(), Qwen4::attn_run_stream() / attn_stream_qsa_batch() (CUDA), and
// Qwen4::layer_head_pack() (all backends; decoupled path active strictly on verified CUDA
// tiers via cuda_qsa_prefill_plan.hpp).
#include "qwen4.hpp"
#include "cuda_hw_topo.hpp"
#include "cuda_qsa_prefill_plan.hpp"
#include "poly_env.hpp"
#include "qwen4_qsa_score_bf16_topk.hpp"
#include "qwen4_qsa_score_v3_ldm.hpp"
#include "runtime.hpp"
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
#include "dense_tc.hpp"
#include "prefill_q8_fuse_policy.hpp"
#include "prefill_q8_gemm.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

namespace strata::poly {
namespace {

size_t cuda_qsa_device_l2_bytes() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return 0u;
    }
    static std::atomic<int64_t> cached[64];
    int64_t v = cached[dev].load(std::memory_order_relaxed);
    if (v == 0) {
        int l2 = 0;
        if (cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev) != cudaSuccess || l2 <= 0) {
            cudaGetLastError();
            v = -1;
        } else {
            v = static_cast<int64_t>(l2);
        }
        cached[dev].store(v, std::memory_order_relaxed);
    }
    return v > 0 ? static_cast<size_t>(v) : 0u;
#else
    return 0u;
#endif
}

template <class ScorePoolFn>
void run_cuda_qsa_phase1_select(
    const float* idx_q_base, const void* idx_pool, const float* pfx_idx_pool, int pfx_blocks,
    float* score_buf, size_t scratch_bytes, size_t l2_cap_bytes, int score_chunk,
    int32_t* sel_ids, int sel_cap, int32_t* sel_count,
    int max_blocks, int top_blocks, int idx_heads, int idx_dim, int idx_block,
    int64_t pos_base, int n_rows, bool recording, bool idx_pool_fp16, bool fp16_tc_allowed,
    void* st, ScorePoolFn&& score_pool_fn) {
    const size_t iq = static_cast<size_t>(idx_heads) * static_cast<size_t>(idx_dim);
    const bool bf16_topk_done =
        q4_qsa_score_bf16_topk_enabled() &&
        !recording &&
        q4_qsa_score_bf16_topk_pool_allowed(idx_pool_fp16, pfx_blocks, fp16_tc_allowed) &&
        idx_dim == 128 && idx_heads == 4 &&
        top_blocks == kQsaScoreBf16TopkBlocks &&
        max_blocks <= kQsaScoreBf16TopkMaxBlocks &&
        q4_qsa_select_v2_bf16_mode() &&
        q4_qsa_score_bf16_topk_ready(st) &&
        q4_qsa_score_bf16_topk_run(
            idx_q_base, idx_pool, pfx_idx_pool, pfx_blocks,
            score_buf, scratch_bytes, l2_cap_bytes,
            sel_ids, sel_cap, sel_count,
            max_blocks, top_blocks, idx_heads, idx_dim, idx_block,
            pos_base, n_rows, st, /*pool_f16=*/idx_pool_fp16);
    if (!bf16_topk_done) {
        const bool use_bf16_pool = !idx_pool_fp16 && !recording &&
                                   score_chunk > 16 &&
                                   idx_dim == 128 && idx_heads == 4 &&
                                   q4_qsa_select_v2_bf16_mode();
        QsaScoreBf16PoolScope bf16_scope(
            use_bf16_pool ? static_cast<const float*>(idx_pool) : nullptr,
            use_bf16_pool ? pfx_idx_pool : nullptr,
            use_bf16_pool ? pfx_blocks : 0,
            max_blocks, st, use_bf16_pool);
        for (int off = 0; off < n_rows; off += score_chunk) {
            const int cm = std::min(score_chunk, n_rows - off);
            score_pool_fn(idx_q_base + static_cast<size_t>(off) * iq, pos_base + off, cm);
            q4_qsa_topk(score_buf, max_blocks,
                        sel_ids + static_cast<size_t>(off) * static_cast<size_t>(sel_cap),
                        sel_cap, sel_count + off, top_blocks, idx_block, pos_base + off, cm, st, nullptr);
        }
    }
}

}  // namespace

bool Qwen4::try_cuda_qsa_decoupled_select(const Block& B, const void* pool_base,
#if defined(STRATA_POLY_HAS_KV_COW)
                                          const QsaKv2Seg* pfx_p,
#endif
                                          const float* iq_base, int64_t pos_base, int n_qsa,
                                          int max_blocks, int top_blocks) {
    const bool decoupled_on = q4_cuda_qsa_decoupled_enabled();
    const size_t l2_cap = (decoupled_on && !recording_)
        ? q4_cuda_qsa_score_l2_cap_floats(cuda_qsa_device_l2_bytes())
        : kCudaQsaScoreL2CapFloats;
    const size_t awork_floats = cuda_qsa_awork_floats(buf_rows_, n_head_, head_dim_, kStageRows);
    const bool awork_ok = awork_ != nullptr && ((reinterpret_cast<uintptr_t>(awork_) & 15u) == 0u);
    const auto plan = plan_cuda_qsa_decoupled(
        decoupled_on, recording_, /*has_at=*/false, /*is_hk_rec=*/false,
        n_qsa, max_blocks, buf_rows_, qsa_sel_cap_, qsa_sel_ids_ != nullptr && qsa_sel_count_ != nullptr,
        score_, score_floats_, awork_, awork_floats, awork_ok, l2_cap);
    if (!plan.active) return false;

    const float* pfx_idx_pool = nullptr;
    int pfx_blocks = 0;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (pfx_p && pfx_p->pfx_blocks > 0) {
        pfx_idx_pool = static_cast<const float*>(pfx_p->idx_pool);
        pfx_blocks = pfx_p->pfx_blocks;
    }
#endif
    const size_t scratch_bytes =
        (plan.score_buf == awork_ ? awork_floats : score_floats_) * sizeof(float);
    const bool fp16_pool = idx_pool_fp16();
    const bool fp16_tc_allowed = fp16_pool && cuda_detail::resolve_cuda_idx_pool_fp16_tc_enabled(
        env::env_nonempty_str("STRATA_POLY_IDX_POOL_FP16_TC"),
        cuda_detail::active_cuda_tier_defaults().idx_pool_fp16_tc,
        idx_pool_fp16_tc_latched_ == 1);
    run_cuda_qsa_phase1_select(
        iq_base, pool_base, pfx_idx_pool, pfx_blocks,
        plan.score_buf, scratch_bytes, l2_cap * sizeof(float), plan.score_chunk,
        qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
        max_blocks, top_blocks, idx_heads_, idx_dim_, B.idx_block,
        pos_base, n_qsa, recording_, fp16_pool, fp16_tc_allowed, st_,
        [&](const float* q_ptr, int64_t chunk_pos, int cm) {
            qsa_score_pool(q_ptr, pool_base, plan.score_buf, max_blocks, max_blocks,
                           B.idx_block, chunk_pos, cm, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                           , pfx_p
#endif
                           );
        });
    return true;
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
void Qwen4::run_cuda_qsa_stream_batch_flat(const Block& B, const CacheSlot& CS, int64_t pos, int n,
                                           const float* q, float* out, const float* iq_base, const void* pool_base,
                                           const float* qg, void* q8_out, bool* gated_done,
                                           void* q8p_act, bool qg_bf16, bool* q8p_done) {
    if (gated_done) *gated_done = false;
    if (q8p_done) *q8p_done = false;
    const int top_blocks = qsa_top_blocks(B.idx_block);
    const int max_blocks = (int) ((pos + n) / B.idx_block);
    const size_t iq = (size_t) idx_heads_ * idx_dim_;

    // Phase 1: L2-sized decoupled score + top-k (BF16 score + uint32 Top-K when eligible, else score_pool + top-k),
    // falling back cleanly to the stock score_ chunk loop when !plan.active (e.g. STRATA_CUDA_AUTOTUNE=0).
    if (!try_cuda_qsa_decoupled_select(B, pool_base,
#if defined(STRATA_POLY_HAS_KV_COW)
                                       nullptr,
#endif
                                       iq_base, pos, n, max_blocks, top_blocks)) {
        const int score_chunk = std::max(
            1, std::min({n, buf_rows_, (int) (score_floats_ / (size_t) std::max(1, max_blocks))}));
        for (int off = 0; off < n; off += score_chunk) {
            const int m = std::min(score_chunk, n - off);
            qsa_score_pool(iq_base + (size_t) off * iq, pool_base, score_, std::max(1, max_blocks), max_blocks,
                           B.idx_block, pos + off, m, nullptr);
            q4_qsa_topk(score_, std::max(1, max_blocks), qsa_sel_ids_ + (size_t) off * (size_t) qsa_sel_cap_,
                        qsa_sel_cap_, qsa_sel_count_ + off, top_blocks, B.idx_block, pos + off, m, st_, nullptr);
        }
    }

    // Phase 2: single-launch flat NVFP4 attend (optionally direct into prefill_q8 q8p_act with BF16 qg).
    const int kv_hint = (int) std::min<int64_t>(pos + n, INT_MAX);
    hk_flat_.attend_nvfp4(CS.hk_mirror_slot, q, out, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_, score_,
                          score_floats_, head_dim_, n_head_, n_kv_, n, attn_scale_, kv_hint, st_, qg, q8_out,
                          gated_done, q8p_act, q8p_act ? n : 0, 0, qg_bf16, q8p_done);
}
#endif

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
bool Qwen4::try_cuda_batch_hk_attn_run_stream(Block& B, CacheSlot& S, int slot_idx, int64_t pos,
                                              int64_t first, int n, const int32_t* axes, bool q_wo) {
    if (!batch_hostkv_on() || B.idx_block <= 0) return false;

    bool qsa_qk_bf16 = false;
    if (!recording_ && !opt_.dump && !q_wo && n >= 128 &&
        q4_qsa_v3_enabled() && can_use_prefill_bf16_act(S.il, n) && dense_tc_ != nullptr &&
        B.wq.p && B.wk.p && B.wv.p &&
        B.wq.type == prefill_q8::kTypeQ8Planes && B.wk.type == prefill_q8::kTypeQ8Planes &&
        B.wv.type == prefill_q8::kTypeQ8Planes &&
        B.wq.n_in == n_embd_ && B.wk.n_in == n_embd_ && B.wv.n_in == n_embd_ &&
        head_dim_ > 0 && (head_dim_ & 3) == 0 && (head_dim_ % 32) == 0 &&
        qg_ != nullptr && kraw_ != nullptr && v_ != nullptr &&
        ((reinterpret_cast<uintptr_t>(qg_) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(kraw_) & 15u) == 0u)) {
        const void* wp[3] = {B.wq.p, B.wk.p, B.wv.p};
        const float sc[3] = {B.wq.scale, B.wk.scale, B.wv.scale};
        const int no[3] = {B.wq.n_out, B.wk.n_out, B.wv.n_out};
        float* ys[3] = {qg_, kraw_, v_};
        const bool seg_bf16[3] = {true, true, false};
        if (cuda_xn_q8p_matches(xn_, n, n_embd_)) {
            qsa_qk_bf16 = dense_tc_->mul_q8_planes_multi_prepared(wp, sc, no, ys, 3, n_embd_, n, st_, seg_bf16);
        } else {
            flush_bf16_xn();
            qsa_qk_bf16 = dense_tc_->mul_q8_planes_multi(wp, sc, no, ys, 3, n_embd_, xn_, n, st_, seg_bf16);
        }
    }

    if (qsa_qk_bf16) {
        q4_head_norm_rope_bf16(reinterpret_cast<const uint16_t*>(qg_), 2 * head_dim_, fp(B.q_norm), q_,
                               head_dim_, n_head_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                               nullptr, axes, sections_, nullptr);
        q4_head_norm_rope_bf16(reinterpret_cast<const uint16_t*>(kraw_), head_dim_, fp(B.k_norm), k_,
                               head_dim_, n_kv_, n_rot_, theta_scale_, first, n, rms_eps_, st_,
                               nullptr, axes, sections_, nullptr);
        attn_store(B, S, pos, n, /*kv_proj_done=*/true, /*k_rope_done=*/true);
    } else {
        lin(B.wq, xn_, qg_, n, attn_xq_skipped_ ? nullptr : xq_);
        head_norm_rope(qg_, 2 * head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, n_rot_, theta_scale_, first, n,
                       rms_eps_, st_, nullptr, axes, sections_, nullptr);
        attn_store(B, S, pos, n);
    }

    bool attn_gated_done = false;
    if (pos + n <= kv_ring() && pos + n <= qsa_dense_limit(B.idx_block)) {
        attn_stream_dense(S, slot_idx, pos, n, q_, att_, bound_);
    } else {
        head_norm_rope(idx_qraw_, idx_dim_, fp(B.idx_q_norm), idx_q_, idx_dim_, idx_heads_, n_rot_,
                       theta_scale_, first, n, rms_eps_, st_, nullptr, axes, sections_, nullptr);
        const size_t hq = (size_t) n_head_ * head_dim_;
        const bool flat_ready = qsa_sel_ids_ && qsa_sel_count_ && qsa_sel_cap_ > 0 &&
                                hk_flat_.can_attend(S.hk_mirror_slot, bound_, pos + n, n, buf_rows_);
        void* qsa_q8p_act = nullptr;
        bool q8p_done = false;
        if (flat_ready &&
            !recording_ && !opt_.dump && !q_wo && q4_qsa_v3_enabled() &&
            prefill_q8_fuse_enabled() && n >= 128 && dense_tc_ && B.wo.p && ao_ &&
            (B.wo.type == prefill_q8::kTypeQ8Planes || B.wo.type == 8u) &&
            B.wo.n_in == (int) hq && B.wo.n_out == n_embd_ &&
            (hq % 32u) == 0u && hq >= 64u &&
            (B.wo.type != prefill_q8::kTypeQ8Planes ||
             (B.wo.n_out >= 32 && ((reinterpret_cast<uintptr_t>(B.wo.p) & 15u) == 0u))) &&
            nvfp4_kv() && q4_qsa_pair_nvfp4_enabled()) {
            const int wo_sc_n_out =
                (B.wo.type == prefill_q8::kTypeQ8Planes && !dense_tc_->has_pretransposed_scale(B.wo.p))
                    ? B.wo.n_out
                    : 0;
            qsa_q8p_act = dense_tc_->prepare_q8_act(n, (int) hq, wo_sc_n_out, st_);
        }
        if (flat_ready) {
            run_cuda_qsa_stream_batch_flat(B, S, pos, n, q_, att_, idx_q_, idx_pool_ptr(S),
                                           qg_, q_wo ? q8_ : nullptr, &attn_gated_done,
                                           qsa_q8p_act, qsa_qk_bf16, &q8p_done);
        } else {
            attn_stream_qsa_batch(B, S, bound_, pos, n, q_, att_, nullptr, nullptr,
                                  qsa_qk_bf16 ? nullptr : qg_, q_wo ? q8_ : nullptr, &attn_gated_done);
        }
        if (q8p_done) {
            prefill_q8::zero_act_scale_tail(qsa_q8p_act, n, (int64_t) hq, st_);
            const bool want_ao_bf16 =
                cuda_r_bf16_live_ && cuda_r_bf16_rows_ == n && can_use_prefill_bf16_act(S.il, n) &&
                ((reinterpret_cast<uintptr_t>(ao_) & 15u) == 0u);
            if (!dense_tc_->mul_q8_prepared((int) B.wo.type, B.wo.p, B.wo.scale,
                                            B.wo.n_in, B.wo.n_out, ao_, n, st_,
                                            /*row_gate=*/nullptr, /*out_bf16=*/want_ao_bf16)) {
                throw std::logic_error("attn_run_stream: mul_q8_prepared(B.wo) failed after attend_nvfp4(q8p)");
            }
            if (want_ao_bf16) {
                cuda_ao_bf16_live_ = true;
                cuda_ao_bf16_rows_ = n;
            }
            return true;
        }
    }

    if (attn_gated_done) {
        lin(B.wo, att_, ao_, n, q_wo ? q8_ : nullptr);
    } else if (q_wo) {
        q4_mul_sigmoid_q8_1(att_, qg_, q8_, head_dim_, n_head_, n, st_);
        lin(B.wo, att_, ao_, n, q8_);
    } else if (qsa_qk_bf16) {
        q4_mul_sigmoid_bf16_gate(att_, reinterpret_cast<const uint16_t*>(qg_) + head_dim_,
                                 head_dim_, n * n_head_, 2 * head_dim_, st_);
        lin(B.wo, att_, ao_, n);
    } else {
        mul_sigmoid(att_, qg_ + head_dim_, head_dim_, n * n_head_, 2 * head_dim_, false, st_);
        lin(B.wo, att_, ao_, n);
    }
    return true;
}

bool Qwen4::try_cuda_qsa_decoupled_attn(const Block& B, const CacheSlot& S,
#if defined(STRATA_POLY_HAS_KV_COW)
                                        const QsaKv2Seg* pfx_p,
#endif
                                        const Kvq8& kq8, const Kvq8& vq8,
                                        const uint16_t* kc, const uint16_t* vc,
                                        int64_t pos, int n, int qsa_start,
                                        int max_blocks, int top_blocks, bool q_wo, bool qsa_qk_bf16,
                                        void*& qsa_q8p_act, bool& try_v3_fused, bool& all_v3_fused) {
    const int n_qsa = n - qsa_start;
    const size_t hq = (size_t) n_head_ * head_dim_;
    const size_t iq = (size_t) idx_heads_ * idx_dim_;

    // Phase 1: decoupled L2-resident score + top-k across all n_qsa queries into qsa_sel_ids_[0..n_qsa-1].
    if (!try_cuda_qsa_decoupled_select(B, idx_pool_ptr(S),
#if defined(STRATA_POLY_HAS_KV_COW)
                                       pfx_p,
#endif
                                       idx_q_ + (size_t) qsa_start * iq, pos + qsa_start, n_qsa,
                                       max_blocks, top_blocks)) {
        return false;
    }

    // Phase 2: single-launch attend across all n_qsa rows.
    const float* const q_sub = q_ + (size_t) qsa_start * hq;
    const float* const qg_sub = qsa_qk_bf16
        ? reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(qg_) + (size_t) qsa_start * (2 * hq))
        : (qg_ + (size_t) qsa_start * (2 * hq));
    const int kv_hint = (int) std::min<int64_t>(pos + n, INT_MAX);

    if (qsa_q8p_act != nullptr) {
        const bool ok_q8p = nvfp4_kv()
            ? q4_qsa_attend_v3(q_sub, nullptr, nullptr, Kvq8{}, Kvq8{},
                               S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                               nullptr, score_, score_floats_, head_dim_, n_head_, n_kv_, n_qsa,
                               attn_scale_, 0, st_, qg_sub, nullptr, kv_hint
#if defined(STRATA_POLY_HAS_KV_COW)
                               , pfx_p
#endif
                               , /*sel_sorted=*/true, qsa_q8p_act, n, qsa_start, qsa_qk_bf16)
            : q4_qsa_attend_v3(q_sub, kc, vc, kq8, vq8,
                               nullptr, nullptr, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                               nullptr, score_, score_floats_, head_dim_, n_head_, n_kv_, n_qsa,
                               attn_scale_, 0, st_, qg_sub, nullptr, kv_hint
#if defined(STRATA_POLY_HAS_KV_COW)
                               , pfx_p
#endif
                               , /*sel_sorted=*/true, qsa_q8p_act, n, qsa_start, qsa_qk_bf16);
        if (ok_q8p) return true;
        qsa_q8p_act = nullptr;
    }

    if (try_v3_fused) {
        void* const q8_sub = q_wo ? (static_cast<uint8_t*>(q8_) + (size_t) qsa_start * (hq >> 5) * 36) : nullptr;
        float* const out_sub = q_wo ? nullptr : (att_ + (size_t) qsa_start * hq);
        const bool ok = nvfp4_kv()
            ? q4_qsa_attend_v3(q_sub, nullptr, nullptr, Kvq8{}, Kvq8{},
                               S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                               out_sub, score_, score_floats_, head_dim_, n_head_, n_kv_, n_qsa,
                               attn_scale_, 0, st_, qg_sub, q8_sub, kv_hint
#if defined(STRATA_POLY_HAS_KV_COW)
                               , pfx_p
#endif
                               , /*sel_sorted=*/true, nullptr, 0, 0, qsa_qk_bf16)
            : q4_qsa_attend_v3(q_sub, kc, vc, kq8, vq8,
                               nullptr, nullptr, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                               out_sub, score_, score_floats_, head_dim_, n_head_, n_kv_, n_qsa,
                               attn_scale_, 0, st_, qg_sub, q8_sub, kv_hint
#if defined(STRATA_POLY_HAS_KV_COW)
                               , pfx_p
#endif
                               , /*sel_sorted=*/true, nullptr, 0, 0, qsa_qk_bf16);
        if (ok) {
            all_v3_fused = true;
            return true;
        }
        try_v3_fused = false;
        all_v3_fused = false;
    }

    // Unfused fallback reusing Phase 1 selections (zero redundant score+topk).
    all_v3_fused = false;
    if (nvfp4_kv()) {
        q4_qsa_attend_nvfp4(q_sub, S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                            att_ + (size_t) qsa_start * hq, score_, score_floats_, head_dim_,
                            n_head_, n_kv_, n_qsa, attn_scale_, 0, st_
#if defined(STRATA_POLY_HAS_KV_COW)
                            , pfx_p
#endif
                            );
    } else {
        q4_qsa_attend(q_sub, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                      att_ + (size_t) qsa_start * hq, score_, score_floats_, head_dim_,
                      n_head_, n_kv_, n_qsa, attn_scale_, 0, st_
#if defined(STRATA_POLY_HAS_KV_COW)
                      , pfx_p
#endif
                      );
    }
    return true;
}
#endif

void Qwen4::run_cuda_qsa_pack_call(const Block& B, const CacheSlot& S,
#if defined(STRATA_POLY_HAS_KV_COW)
                                   const QsaKv2Seg* pfx_p,
#endif
                                   const Kvq8& kq8, const Kvq8& vq8,
                                   const uint16_t* kc, const uint16_t* vc,
                                   const float* c_idx_q, const float* c_q, float* c_att,
                                   int64_t cpos, int m) {
    const int top_blocks = qsa_top_blocks(B.idx_block);
    const int max_blocks = (int) ((cpos + m) / B.idx_block);
    const size_t hq = (size_t) n_head_ * head_dim_;
    const size_t iq = (size_t) idx_heads_ * idx_dim_;

    if (try_cuda_qsa_decoupled_select(B, idx_pool_ptr(S),
#if defined(STRATA_POLY_HAS_KV_COW)
                                      pfx_p,
#endif
                                      c_idx_q, cpos, m, max_blocks, top_blocks)) {
        if (nvfp4_kv()) {
            q4_qsa_attend_nvfp4(c_q, S.k_nvfp4, S.v_nvfp4, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                c_att, score_, score_floats_, head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_
#if defined(STRATA_POLY_HAS_KV_COW)
                                , pfx_p
#endif
                                );
        } else {
            q4_qsa_attend(c_q, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                          c_att, score_, score_floats_, head_dim_, n_head_, n_kv_, m, attn_scale_, 0, st_
#if defined(STRATA_POLY_HAS_KV_COW)
                          , pfx_p
#endif
                          );
        }
        return;
    }

    const int q_chunk = std::max(1, std::min(m, (int) (score_floats_ / std::max(1, max_blocks))));
    for (int off = 0; off < m; off += q_chunk) {
        const int cm = std::min(q_chunk, m - off);
        qsa_score_pool(c_idx_q + (size_t) off * iq, idx_pool_ptr(S), score_, max_blocks, max_blocks,
                       B.idx_block, cpos + off, cm, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                       , pfx_p
#endif
                       );
        q4_qsa_topk(score_, max_blocks, qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                    top_blocks, B.idx_block, cpos + off, cm, st_, nullptr);
        if (nvfp4_kv()) {
            q4_qsa_attend_nvfp4(c_q + (size_t) off * hq, S.k_nvfp4, S.v_nvfp4,
                                qsa_sel_ids_, qsa_sel_cap_, qsa_sel_count_,
                                c_att + (size_t) off * hq, score_, score_floats_,
                                head_dim_, n_head_, n_kv_, cm, attn_scale_, 0, st_
#if defined(STRATA_POLY_HAS_KV_COW)
                                , pfx_p
#endif
                                );
        } else {
            q4_qsa_attend(c_q + (size_t) off * hq, kc, vc, kq8, vq8, qsa_sel_ids_, qsa_sel_cap_,
                          qsa_sel_count_, c_att + (size_t) off * hq, score_, score_floats_,
                          head_dim_, n_head_, n_kv_, cm, attn_scale_, 0, st_
#if defined(STRATA_POLY_HAS_KV_COW)
                          , pfx_p
#endif
                          );
        }
    }
}

}  // namespace strata::poly
