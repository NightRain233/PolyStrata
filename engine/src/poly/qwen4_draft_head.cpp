// src/poly/qwen4_draft_head.cpp - Qwen4 MTP curated draft head projection, 2-tier Tier-0/Tier-1
// fallback, and draft guess selection / stochastic draw publication.
#include "qwen4.hpp"
#include "draft_head_q4.hpp"
#if !defined(STRATA_GPU_METAL)
#include "draft_head_screen.hpp"
#include "mtp_draft_tier0.hpp"
#endif
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {

#if defined(STRATA_GPU_METAL)

bool Qwen4::pick_guess(Likeliest* out) {
    mtp_tier0_active_rows_ = 0;
    if (!mtp_dvocab_) return false;
    likeliest(logits_, mtp_head_rows_, out, st_);
    likeliest_remap_ids(out, 1, mtp_dvocab_, mtp_head_rows_, st_);
    return true;
}

#else

void Qwen4::curated_head(float* logits, int rows, bool fast_tc) {
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906)
    if (!mtp_head_sub_) {
        if (fast_tc) {
            q4_draft_head_indexed_gemv_fast(output_.p, output_.type, mtp_dvocab_, xn_, xq_, logits, n_embd_,
                                            mtp_head_rows_, rows, st_);
        } else {
            q4_draft_head_indexed_gemv(output_.p, output_.type, mtp_dvocab_, xn_, xq_, logits, n_embd_,
                                       mtp_head_rows_, rows, st_);
        }
        if (output_.scale != 1.0f) axpy(logits, output_.scale, logits, rows * mtp_head_rows_, false, st_);
        return;
    }
#else
    (void) fast_tc;
#endif
    Dev head = output_;
    head.p = mtp_head_sub_;
    head.n_out = mtp_head_rows_;
    lin(head, xn_, logits, rows, xq_);
}

void Qwen4::curated_head_slice(int row_off, int row_count, float* logits) {
    if (row_off < 0 || row_count <= 0 || row_off + row_count > mtp_head_rows_ || !logits) return;
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906)
    if (!mtp_head_sub_ && mtp_dvocab_) {
        q4_draft_head_indexed_gemv(output_.p, output_.type, mtp_dvocab_ + row_off, xn_, xq_, logits, n_embd_,
                                   row_count, 1, st_);
        if (output_.scale != 1.0f) axpy(logits, output_.scale, logits, row_count, false, st_);
        return;
    }
#endif
    if (row_off == 0 && row_count == mtp_head_rows_) {
        curated_head(logits, 1);
    }
}

bool Qwen4::pick_guess(Likeliest* out) {
    const int tier0 = mtp_tier0_active_rows_;
    mtp_tier0_active_rows_ = 0;
#if defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || \
    defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    (void) tier0;
#endif
    mtp_drew_stochastic_ = false;
    const auto& dctx = dflash2_draw_context();
    const bool want_stoch = (dctx.temperature > 0.0f);
    if (mtp_screen_active_ && shared_screen_table_) {
        if (want_stoch) {
            ensure_mtp_leviathan_scratch();
            draft_head_screen_topk(shared_screen_table_, output_.p, output_.type, xq_, xn_, n_embd_,
                                   shared_screen_rows_, 1, 16, output_.scale, shared_screen_dvocab_,
                                   mtp_screen_scratch_, mtp_top_val_, mtp_top_tok_, st_);
            draft_head_screen_sample_topk16(mtp_top_val_, mtp_top_tok_, 16, dctx.temperature, dctx.seed,
                                            dctx.counter + (uint64_t) mtp_draw_slot_, &out->token, &out->prob,
                                            d_mtp_q_ids_, d_mtp_q_p_, st_);
            ck(cudaMemcpyAsync(h_mtp_q_ids_, d_mtp_q_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
               "mtp q_ids d2h");
            ck(cudaMemcpyAsync(h_mtp_q_p_, d_mtp_q_p_, 16 * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
               "mtp q_p d2h");
            mtp_drew_stochastic_ = true;
            return true;
        }
        draft_head_screen_top1(shared_screen_table_, output_.p, output_.type, xq_, xn_, n_embd_, shared_screen_rows_,
                               output_.scale, shared_screen_dvocab_, mtp_screen_scratch_, &out->token, nullptr,
                               &out->prob, st_);
        return true;
    }
    if (head2_) {
        q4_head2_pick(head2_, output_.p, xn_, head2_rows_, head2_scratch_, out, st_);
        return true;
    }
    if (want_stoch) {
        ensure_mtp_leviathan_scratch();
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        if (mtp_dvocab_ && !mtp_head_sub_ && tier0 > 0 && tier0 < mtp_head_rows_) {
            curated_head_slice(tier0, mtp_head_rows_ - tier0, logits_ + tier0);
            mtp_logits_rows_ = mtp_head_rows_;
        }
#endif
        const int64_t nrows = mtp_logits_rows_ > 0 ? mtp_logits_rows_ : (int64_t) Engine::draft_rows();
        q4_mtp_logits_topk16_sample(logits_, mtp_dvocab_, nrows, dctx.temperature, dctx.seed,
                                    dctx.counter + (uint64_t) mtp_draw_slot_, mtp_topk_scratch_, out, d_mtp_q_ids_,
                                    d_mtp_q_p_, st_);
        ck(cudaMemcpyAsync(h_mtp_q_ids_, d_mtp_q_ids_, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, cs(st_)),
           "mtp q_ids d2h");
        ck(cudaMemcpyAsync(h_mtp_q_p_, d_mtp_q_p_, 16 * sizeof(float), cudaMemcpyDeviceToHost, cs(st_)),
           "mtp q_p d2h");
        mtp_drew_stochastic_ = true;
        return true;
    }
    if (mtp_dvocab_) {
#if !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        if (!mtp_head_sub_ && tier0 > 0 && tier0 < mtp_head_rows_) {
            if (out == h_guess_) {
                q4_likeliest_remap(logits_, tier0, mtp_dvocab_, out, st_);
                sync_st("mtp_tier0");
                if (mtp_draft_tier0_needs_fallback(out->prob)) {
                    curated_head_slice(tier0, mtp_head_rows_ - tier0, logits_ + tier0);
                    mtp_logits_rows_ = mtp_head_rows_;
                    q4_likeliest_remap(logits_, mtp_head_rows_, mtp_dvocab_, out, st_);
                }
                return true;
            }
            curated_head_slice(tier0, mtp_head_rows_ - tier0, logits_ + tier0);
            mtp_logits_rows_ = mtp_head_rows_;
        }
#endif
        q4_likeliest_remap(logits_, mtp_head_rows_, mtp_dvocab_, out, st_);
        return true;
    }
    return false;
}

void Qwen4::on_draft_picked(int i) {
    if (!mtp_drew_stochastic_) return;
    mtp_drew_stochastic_ = false;
    if (i < 0 || i >= DFlash2Drafter::kMaxDrafts || !h_mtp_q_ids_ || !h_mtp_q_p_) return;
    auto& dctx = dflash2_draw_context();
    std::memcpy(dctx.q_ids + (size_t) i * 16u, h_mtp_q_ids_, 16u * sizeof(int32_t));
    std::memcpy(dctx.q_p + (size_t) i * 16u, h_mtp_q_p_, 16u * sizeof(float));
    dctx.n_drafts = std::max(dctx.n_drafts, i + 1);
    dctx.top_k = 16;
    dctx.valid = true;
}

#endif

}  // namespace strata::poly
