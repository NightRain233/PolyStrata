// src/poly/qwen4_cuda_qsa_prefill.cpp - Decoupled L2-resident QSA prefill execution helpers
// for Qwen4::attn() (CUDA) and Qwen4::layer_head_pack() (all backends; decoupled path active
// strictly on verified CUDA tiers via cuda_qsa_prefill_plan.hpp).
#include "qwen4.hpp"
#include "cuda_qsa_prefill_plan.hpp"
#include "qwen4_qsa_score_v3_ldm.hpp"
#include "runtime.hpp"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstddef>
#include <cstdint>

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

}  // namespace

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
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
    const bool decoupled_on = q4_cuda_qsa_decoupled_enabled();
    const size_t l2_cap = (decoupled_on && !recording_)
        ? q4_cuda_qsa_score_l2_cap_floats(cuda_qsa_device_l2_bytes())
        : kCudaQsaScoreL2CapFloats;
    const auto plan = plan_cuda_qsa_decoupled(
        decoupled_on, recording_, /*has_at=*/false, /*is_hk_rec=*/false,
        n_qsa, max_blocks, buf_rows_, qsa_sel_cap_, qsa_sel_ids_ != nullptr && qsa_sel_count_ != nullptr,
        score_, score_floats_, awork_,
        cuda_qsa_awork_floats(buf_rows_, n_head_, head_dim_, kStageRows),
        awork_ != nullptr && ((reinterpret_cast<uintptr_t>(awork_) & 15u) == 0u), l2_cap);
    if (!plan.active) return false;

    const size_t hq = (size_t) n_head_ * head_dim_;
    const size_t iq = (size_t) idx_heads_ * idx_dim_;

    // Phase 1: decoupled L2-resident score + top-k across all n_qsa queries into qsa_sel_ids_[0..n_qsa-1].
    {
        const bool use_bf16_pool = !idx_pool_fp16() && !recording_ &&
                                   plan.score_chunk > 16 &&
                                   idx_dim_ == 128 && idx_heads_ == 4 &&
                                   q4_qsa_select_v2_bf16_mode();
        const float* pfx_idx_pool = nullptr;
        int pfx_blocks = 0;
#if defined(STRATA_POLY_HAS_KV_COW)
        if (pfx_p && pfx_p->pfx_blocks > 0) {
            pfx_idx_pool = static_cast<const float*>(pfx_p->idx_pool);
            pfx_blocks = pfx_p->pfx_blocks;
        }
#endif
        QsaScoreBf16PoolScope bf16_scope(
            use_bf16_pool ? static_cast<const float*>(idx_pool_ptr(S)) : nullptr,
            use_bf16_pool ? pfx_idx_pool : nullptr,
            use_bf16_pool ? pfx_blocks : 0,
            max_blocks, st_, use_bf16_pool);
        for (int off = qsa_start; off < n; off += plan.score_chunk) {
            const int cm = std::min(plan.score_chunk, n - off);
            const int sel_off = off - qsa_start;
            qsa_score_pool(idx_q_ + (size_t) off * iq, idx_pool_ptr(S), plan.score_buf, max_blocks, max_blocks,
                           B.idx_block, pos + off, cm, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                           , pfx_p
#endif
                           );
            q4_qsa_topk(plan.score_buf, max_blocks,
                        qsa_sel_ids_ + (size_t) sel_off * (size_t) qsa_sel_cap_,
                        qsa_sel_cap_, qsa_sel_count_ + sel_off, top_blocks, B.idx_block, pos + off, cm, st_, nullptr);
        }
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

    const bool decoupled_on = q4_cuda_qsa_decoupled_enabled();
    const size_t l2_cap = (decoupled_on && !recording_)
        ? q4_cuda_qsa_score_l2_cap_floats(cuda_qsa_device_l2_bytes())
        : kCudaQsaScoreL2CapFloats;
    const auto plan = plan_cuda_qsa_decoupled(
        decoupled_on, recording_, /*has_at=*/false, /*is_hk_rec=*/false,
        m, max_blocks, buf_rows_, qsa_sel_cap_, qsa_sel_ids_ != nullptr && qsa_sel_count_ != nullptr,
        score_, score_floats_, awork_,
        cuda_qsa_awork_floats(buf_rows_, n_head_, head_dim_, kStageRows),
        awork_ != nullptr && ((reinterpret_cast<uintptr_t>(awork_) & 15u) == 0u), l2_cap);
    if (plan.active) {
        {
            const bool use_bf16_pool = !idx_pool_fp16() && !recording_ &&
                                       plan.score_chunk > 16 &&
                                       idx_dim_ == 128 && idx_heads_ == 4 &&
                                       q4_qsa_select_v2_bf16_mode();
            const float* pfx_idx_pool = nullptr;
            int pfx_blocks = 0;
#if defined(STRATA_POLY_HAS_KV_COW)
            if (pfx_p && pfx_p->pfx_blocks > 0) {
                pfx_idx_pool = static_cast<const float*>(pfx_p->idx_pool);
                pfx_blocks = pfx_p->pfx_blocks;
            }
#endif
            QsaScoreBf16PoolScope bf16_scope(
                use_bf16_pool ? static_cast<const float*>(idx_pool_ptr(S)) : nullptr,
                use_bf16_pool ? pfx_idx_pool : nullptr,
                use_bf16_pool ? pfx_blocks : 0,
                max_blocks, st_, use_bf16_pool);
            for (int off = 0; off < m; off += plan.score_chunk) {
                const int cm = std::min(plan.score_chunk, m - off);
                qsa_score_pool(c_idx_q + (size_t) off * iq, idx_pool_ptr(S), plan.score_buf, max_blocks, max_blocks,
                               B.idx_block, cpos + off, cm, nullptr
#if defined(STRATA_POLY_HAS_KV_COW)
                               , pfx_p
#endif
                               );
                q4_qsa_topk(plan.score_buf, max_blocks, qsa_sel_ids_ + (size_t) off * (size_t) qsa_sel_cap_,
                            qsa_sel_cap_, qsa_sel_count_ + off, top_blocks, B.idx_block, cpos + off, cm, st_, nullptr);
            }
        }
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
