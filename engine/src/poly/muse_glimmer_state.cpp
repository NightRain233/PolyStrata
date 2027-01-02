// src/poly/muse_glimmer_state.cpp - Meta Muse Glimmer 1.5 KV cache allocation, scratch layout,
// snapshot state save/load, sequence lifecycle hooks, and DFlash2 tap-ring / solo draft orchestration.
#include "muse_glimmer.hpp"

#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "runtime.hpp"
#include "vram_physical.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/attn_q8_mpp.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/muse_attn_batch_a10.hpp"
#include "../../metal/src/poly/muse_tree16_a10.hpp"
#endif

#include <algorithm>
#include <climits>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

int MuseGlimmer::widest() const { return std::max({n_embd_, n_head_ * head_dim_, n_ff_}); }

void MuseGlimmer::alloc_caches() {
    ring_ = window_ > 0 ? std::min(opt_.max_context, window_ + rows_) : 0;
    keep_ = window_ > 0 ? std::min(window_, ring_) : 0;
    swa_wm_.ensure(std::max<int>({opt_.batch + 1, bound_ + 1, 1}));

    int n_full = 0, n_swa = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (!runs(il)) continue;
        if (blocks_[(size_t) il].swa) ++n_swa;
        else ++n_full;
    }
    n_full_ = n_full;
    n_swa_ = n_swa;
#if defined(STRATA_GPU_METAL)
    if (again_ == SIZE_MAX && kv_cow_alloc_latched_ < 0) {
        kv_cow_alloc_latched_ = kv_cow_eligible_at_alloc() ? 1 : 0;
    }
    if (tree16_en_ && !split_ && opt_.metal_optimize && metal_detail::hw_topo().is_apple10 && !d_tree16_) {
        d_tree16_ = (PolyTreeSpec16*) dmalloc(sizeof(PolyTreeSpec16), "muse tree16 verify PolyTreeSpec16");
        h_tree16_pin_ = (PolyTreeSpec16*) hmalloc(sizeof(PolyTreeSpec16), "muse tree16 verify host PolyTreeSpec16");
        fill_linear_poly_tree16(h_tree16_pin_, 16);
        h2d(d_tree16_, h_tree16_pin_, sizeof(PolyTreeSpec16));
    }
#endif

    const size_t row = (size_t) n_kv_ * (size_t) head_dim_;
    const size_t scales = (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t);
    if (!caches_shared_init_) {
        caches_shared_init_ = true;
        if (nvfp4_kv()) {
            std::fprintf(stderr,
                         "strata-poly: muse-glimmer nvfp4 KV cache: %zu bytes/row/side Global NVFP4 (%d Global), "
                         "%zu bytes/row/side SWA Q8_0 (%d SWA ring=%d)\n",
                         kv_nvfp4_bytes_per_row(n_kv_, head_dim_), n_full_, row + scales, n_swa_, ring_);
        } else if (q8()) {
            std::fprintf(stderr,
                         "strata-poly: muse-glimmer q8_0 KV cache: %zu bytes/row/side (%d SWA ring=%d, %d Global)\n",
                         row + scales, n_swa_, ring_, n_full_);
        }
    }
#if defined(STRATA_POLY_HAS_KV_COW) && STRATA_POLY_MUSE_CUDA_KERNELS
    if (again_ == SIZE_MAX && kv_cow_alloc_latched_ < 0) {
        kv_cow_alloc_latched_ = kv_cow_eligible_at_alloc() ? 1 : 0;
    }
#endif

    if (swa_q8()) {
        size_t codes = 0, all_scales = 0;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            if (runs(il) && blocks_[(size_t) il].swa) {
                codes += 2 * (size_t) ring_ * row;
                all_scales += 2 * (size_t) ring_ * scales;
            }
        }
        uint8_t* rc = codes ? (uint8_t*) seq_alloc(codes, "the attention cache") : nullptr;
        uint8_t* rs = all_scales ? (uint8_t*) seq_alloc(all_scales, "the attention cache") : nullptr;
        const size_t nv4_row = nvfp4_kv() ? kv_nvfp4_bytes_per_row(n_kv_, head_dim_) : 0;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            Block& B = blocks_[(size_t) il];
            if (!runs(il)) continue;
            if (B.swa) {
                B.k_codes = (int8_t*) rc;
                rc += (size_t) ring_ * row;
                B.k_scales = (uint16_t*) rs;
                rs += (size_t) ring_ * scales;
                B.v_codes = (int8_t*) rc;
                rc += (size_t) ring_ * row;
                B.v_scales = (uint16_t*) rs;
                rs += (size_t) ring_ * scales;
            } else if (nvfp4_kv()) {
#if defined(STRATA_POLY_HAS_KV_COW)
                const bool cow_elig = kv_cow_eligible_at_alloc();
#if !defined(STRATA_GPU_METAL)
                if (!cow_elig) {
                    B.k_nvfp4 = (uint8_t*) kv_alloc(nv4_row, 1);
                    B.v_nvfp4 = (uint8_t*) kv_alloc(nv4_row, 1);
                } else
#endif
                {
                    KvCowAllocGuard cow_guard(alloc_for_kv_cow_, cow_elig);
                    B.k_buf_idx = kv_cow_next_buf_idx();
                    B.k_nvfp4 = (uint8_t*) kv_alloc(nv4_row, 1);
                    B.v_buf_idx = kv_cow_next_buf_idx();
                    B.v_nvfp4 = (uint8_t*) kv_alloc(nv4_row, 1);
                }
#else
                B.k_nvfp4 = (uint8_t*) kv_alloc(nv4_row, 1);
                B.v_nvfp4 = (uint8_t*) kv_alloc(nv4_row, 1);
#endif
            } else {
#if defined(STRATA_POLY_HAS_KV_COW)
                KvCowAllocGuard cow_guard(alloc_for_kv_cow_, kv_cow_eligible_at_alloc());
                B.k_buf_idx = kv_cow_next_buf_idx();
                B.k_codes = (int8_t*) kv_alloc(row, 1);
                B.ks_buf_idx = kv_cow_next_buf_idx();
                B.k_scales = (uint16_t*) kv_alloc(scales, 1);
                B.v_buf_idx = kv_cow_next_buf_idx();
                B.v_codes = (int8_t*) kv_alloc(row, 1);
                B.vs_buf_idx = kv_cow_next_buf_idx();
                B.v_scales = (uint16_t*) kv_alloc(scales, 1);
#else
                B.k_codes = (int8_t*) kv_alloc(row, 1);
                B.k_scales = (uint16_t*) kv_alloc(scales, 1);
                B.v_codes = (int8_t*) kv_alloc(row, 1);
                B.v_scales = (uint16_t*) kv_alloc(scales, 1);
#endif
            }
        }
        chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * (size_t) opt_.max_context), 1,
                                          (size_t) rows_);
        return;
    }

    size_t rings = 0;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (runs(il) && blocks_[(size_t) il].swa) rings += 2 * (size_t) ring_ * row;
    }
    uint16_t* kv = rings ? (uint16_t*) seq_alloc(rings * sizeof(uint16_t), "the attention cache") : nullptr;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        Block& B = blocks_[(size_t) il];
        if (!runs(il)) continue;
        if (B.swa) {
            B.keys = kv;
            kv += (size_t) ring_ * row;
            B.vals = kv;
            kv += (size_t) ring_ * row;
        } else {
#if defined(STRATA_POLY_HAS_KV_COW)
            KvCowAllocGuard cow_guard(alloc_for_kv_cow_, kv_cow_eligible_at_alloc());
            B.k_buf_idx = kv_cow_next_buf_idx();
            B.keys = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
            B.v_buf_idx = kv_cow_next_buf_idx();
            B.vals = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
#else
            B.keys = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
            B.vals = (uint16_t*) kv_alloc(row * sizeof(uint16_t), 1);
#endif
        }
    }
    chunk_ = (int) std::clamp<size_t>(kScoreFloats / ((size_t) n_head_ * (size_t) opt_.max_context), 1,
                                      (size_t) rows_);
}

void MuseGlimmer::assign_scratch() {
    const size_t n = (size_t) buf_rows_;
    const size_t heads = n * (size_t) n_head_ * (size_t) head_dim_;
    const size_t kv = n * (size_t) n_kv_ * (size_t) head_dim_;
    if (has_fused_qkv_) qkv_ = fbuf(heads + 2 * kv);
    qraw_ = fbuf(heads);
    q_ = fbuf(heads);
    kraw_ = fbuf(kv);
    k_ = fbuf(kv);
    v_ = fbuf(kv);
    gate_ = fbuf(heads);
    att_ = fbuf(heads);
    score_n_ = (size_t) chunk_ * (size_t) n_head_ * (size_t) opt_.max_context;
#if !defined(STRATA_GPU_SYCL)
    score_n_ = std::max(score_n_, attend_split_floats(chunk_, n_head_, opt_.max_context, head_dim_));
#endif
#if STRATA_POLY_MUSE_CUDA_KERNELS
    const int bw_cap = batch_window_rows_cap();
    if (bw_cap > 32) {
        score_n_ = std::max<size_t>(score_n_, 8192u + (size_t) bw_cap * (size_t) n_head_ * 8u * 130u);
    }
#endif
    score_ = fbuf(score_n_);
    if (buf_rows_ >= kStageRows) awork_ = fbuf(heads + heads / 2 + 1 + 3 * n * (size_t) n_head_);
    if (buf_rows_ >= kStageRows && swa_q8()) {
        work_halves_ = kQ8WorkRows * (size_t) n_kv_ * (size_t) head_dim_;
        q8w_ = fbuf((2 * work_halves_ + 1) / 2);
    }
    if (nvfp4_dense_on_) {
        const size_t ff_rows = n * (size_t) n_ff_;
        const bool gu_contiguous = (g_ != nullptr && u_ != nullptr && u_ == g_ + ff_rows);
        nv4_gu_buf_ = gu_contiguous ? g_ : fbuf(2u * ff_rows);
        const size_t qkvg_w = (size_t) (2 * n_head_ + 2 * n_kv_) * (size_t) head_dim_;
        nv4_qkvg_buf_ = (qkvg_w <= 2u * (size_t) n_ff_) ? nv4_gu_buf_ : fbuf(n * qkvg_w);
    } else {
        nv4_gu_buf_ = nullptr;
        nv4_qkvg_buf_ = nullptr;
    }
}

int MuseGlimmer::head_key(int il, int n) const {
    int k = 0;
    if (!blocks_[(size_t) il].swa) {
#if defined(STRATA_POLY_HAS_KV_COW)
        k = (seq_kv_cow_pfx_len(bound_) > 0 ? 64 : 0) + room_key(n);
#else
        k = room_key(n);
#endif
    }
#if defined(STRATA_POLY_MUSE_CO_DF2)
    if (df2_step_capture_) k += 256;
#endif
#if defined(STRATA_GPU_METAL)
    if (tree16_verify_) k += 512;
#endif
    return k;
}

#if defined(STRATA_GPU_METAL)
bool MuseGlimmer::tree16_verify_eligible() const {
    return tree16_en_ && df2_ != nullptr &&
           df2_->block_size() >= 3 && df2_->config().selector_rank == 256 &&
           opt_.metal_optimize && !opt_.dump && !split_ && !next_ && !pass_ &&
           head_dim_ == 128 && n_kv_ > 0 && n_head_ > 0 &&
           (n_head_ % n_kv_) == 0 && (n_head_ / n_kv_) >= 4 && (n_head_ / n_kv_) <= 32 &&
           swa_q8() && !any_swa_rope_freqs_ &&
           metal_detail::hw_topo().is_apple10 &&
           !metal_detail::metal_force_m3_enabled() &&
           poly::metal_attn_q8_mpp_enabled() &&
           (!nvfp4_kv() || poly::metal_attn_nvfp4_mpp_enabled());
}

bool MuseGlimmer::tree16_verify_supported() const {
    return tree16_verify_eligible() && d_tree16_ != nullptr;
}

int MuseGlimmer::tree16_window_cap() const {
    return (tree16_verify_eligible() && rows_ >= tree16_max_nodes_) ? tree16_max_nodes_ : 0;
}

bool MuseGlimmer::tree16_verify_active(int t) const {
    if (!tree16_request_allowed_ || !tree16_verify_supported()) return false;
    if (t < 2 || t > tree16_max_nodes_ || t > 16 ||
        t > rows_ || t > buf_rows_ || t > std::min(wlogits_rows_, d_picks_rows_)) {
        return false;
    }
    if ((size_t) t * 2u > h_at_stride_) return false;
    if (ring_ != 0 && ring_ < 16) return false;
    if (bound_ < 0 || bound_ >= sequences() || seq_kv_cow_pfx_len(bound_) != 0) return false;
    if (rows_of_ || in_read_ || df2_in_replay_ || !images_.empty()) return false;
    if (dflash2_draw_context().temperature > 0.0f && !tree16_residual_en_) return false;
    return pos_ + t <= opt_.max_context;
}

const PolyTreeSpec16* MuseGlimmer::block_tree16() const {
    if (!tree16_request_allowed_ || dflash2_draw_context().temperature > 0.0f) return nullptr;
    if (!df2_ || !df2_->tree16_mode()) return nullptr;
    const PolyTreeSpec16* ts = df2_->last_tree16();
    if (!ts || ts->is_linear || !tree16_verify_active((int) ts->n)) return nullptr;
    return ts;
}

void MuseGlimmer::prepare_tree16_verify(const PolyTreeSpec16& tree) {
    if (!d_tree16_ || !h_tree16_pin_) return;
    *h_tree16_pin_ = tree;
    if (auto* hv = static_cast<PolyTreeSpec16*>(gpu::host_view(d_tree16_))) {
        std::memcpy(hv, &tree, sizeof(PolyTreeSpec16));
    } else {
        ck(cudaMemcpyAsync(d_tree16_, h_tree16_pin_, sizeof(PolyTreeSpec16), cudaMemcpyHostToDevice, cs(st_)),
           "muse tree16 spec h2d");
    }
}

void MuseGlimmer::commit_ro_verify_tree(int n, const PolyCommitPath& path) {
    if (n <= 0) return;
    if (n > 16) throw std::invalid_argument("MuseGlimmer::commit_ro_verify_tree: n > 16");
    if (bound_ < 0 || bound_ >= sequences()) {
        throw std::logic_error("MuseGlimmer::commit_ro_verify_tree: invalid bound sequence");
    }
    bool need_compact = false;
    for (int i = 0; i < n; ++i) {
        if ((int) path.idx[i] != i) {
            need_compact = true;
            break;
        }
    }
    if (!need_compact) return;

    std::vector<poly::MuseKvCompactLayer> layers;
    layers.reserve((size_t) std::max(0, hi_ - lo_));
    const int64_t cow_pfx = seq_kv_cow_pfx_len(bound_);
    for (int il = lo_; il < hi_; ++il) {
        if (!runs(il)) continue;
        const Block& B = blocks_[(size_t) il];
        poly::MuseKvCompactLayer L{};
        if (B.swa) {
            L.ring = ring_;
            L.pfx_len = 0;
            if (swa_q8()) {
                L.kv_mode = 1;
                L.k_buf = seq_buf(bound_, B.k_codes);
                L.k_scale = seq_buf(bound_, B.k_scales);
                L.v_buf = seq_buf(bound_, B.v_codes);
                L.v_scale = seq_buf(bound_, B.v_scales);
            } else {
                L.kv_mode = 0;
                L.k_buf = seq_buf(bound_, B.keys);
                L.v_buf = seq_buf(bound_, B.vals);
            }
        } else {
            L.ring = 0;
            L.pfx_len = cow_pfx;
            const MuseKv2Seg seg = cow_pfx > 0 ? kv2seg_of(bound_, B) : MuseKv2Seg{};
            if (nvfp4_kv()) {
                L.kv_mode = 2;
                L.k_buf = seg.sfx_k ? seg.sfx_k : seq_buf(bound_, B.k_nvfp4);
                L.v_buf = seg.sfx_v ? seg.sfx_v : seq_buf(bound_, B.v_nvfp4);
            } else if (swa_q8()) {
                L.kv_mode = 1;
                L.k_buf = seg.sfx_k ? seg.sfx_k : seq_buf(bound_, B.k_codes);
                L.k_scale = seg.sfx_ks ? seg.sfx_ks : seq_buf(bound_, B.k_scales);
                L.v_buf = seg.sfx_v ? seg.sfx_v : seq_buf(bound_, B.v_codes);
                L.v_scale = seg.sfx_vs ? seg.sfx_vs : seq_buf(bound_, B.v_scales);
            } else {
                L.kv_mode = 0;
                L.k_buf = seg.sfx_k ? seg.sfx_k : seq_buf(bound_, B.keys);
                L.v_buf = seg.sfx_v ? seg.sfx_v : seq_buf(bound_, B.vals);
            }
        }
        layers.push_back(L);
    }
    if (!layers.empty()) {
        poly::muse_kv_compact_all_layers(layers.data(), (int) layers.size(), n_kv_, head_dim_, pos_, n, path, st_);
    }
    if (df2_ != nullptr && df2_->landing() != nullptr) {
        q4_compact_rows_f32(df2_->landing(), (size_t) df2_->n_taps() * (size_t) n_embd_, n, path, st_);
    }
}
#endif

bool MuseGlimmer::can_record(int n) const {
#if defined(STRATA_GPU_METAL)
    if (seq_kv_cow_pfx_len(bound_) > 0) return false;
    if (in_step_ &&
        (ro_step_verify_ || df2_step_capture_ || poly::metal_muse_attn_batch_enabled() || supports_kv_cow_prefix())) {
        return false;
    }
    if (df2_ && (in_read_ || df2_in_replay_ || n > DFlash2Drafter::kLandingRows)) return false;
#elif defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (df2_) {
        if (in_read_ || df2_in_replay_) return false;
#if defined(STRATA_POLY_MUSE_CO_DF2)
        const bool batch_tap_mode = (ro_step_verify_ || df2_step_capture_);
#else
        const bool batch_tap_mode = ro_step_verify_;
#endif
        const int tap_cap = (batch_tap_mode && supports_batch_df2() && df2_batch_landing_)
                                ? df2_batch_landing_cap_
                                : DFlash2Drafter::kLandingRows;
        if (n > tap_cap) return false;
    }
#else
    if (df2_ && (in_read_ || df2_in_replay_ || n > DFlash2Drafter::kLandingRows)) return false;
#endif
    return true;
}

size_t MuseGlimmer::card_row_bytes() const {
    if (nvfp4_kv()) return (size_t) n_full_ * 2 * kv_nvfp4_bytes_per_row(n_kv_, head_dim_);
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * (size_t) head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t) : 0;
    return (size_t) n_full_ * 2 * (code_row + scale_row);
}

void MuseGlimmer::save_card_rows(int64_t first, int64_t n, uint8_t* dst) {
    if (first < 0 || n < 0 || first + n > opt_.max_context) {
        throw std::logic_error("save_rows: the rows are outside the context");
    }
    if (n == 0) {
        sync_st("save rows");
        return;
    }
#if defined(STRATA_POLY_HAS_KV_COW)
    const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
    const auto save_2seg = [&](const void* pfx_p, const void* sfx_p, size_t row_b, const char* tag) {
        const int64_t end = first + n;
        if (first < pfx_len) {
            if (!pfx_p) throw std::logic_error("save_rows: missing kv_cow prefix buffer");
            const int64_t m1 = std::min<int64_t>(end, pfx_len) - first;
            ck(cudaMemcpyAsync(dst, static_cast<const uint8_t*>(pfx_p) + (size_t) first * row_b,
                               (size_t) m1 * row_b, cudaMemcpyDeviceToHost, cs(st_)),
               tag);
            dst += (size_t) m1 * row_b;
        }
        if (end > pfx_len) {
            if (!sfx_p) throw std::logic_error("save_rows: missing kv_cow suffix buffer");
            const int64_t s0 = std::max<int64_t>(first, pfx_len) - pfx_len;
            const int64_t m2 = end - std::max<int64_t>(first, pfx_len);
            ck(cudaMemcpyAsync(dst, static_cast<const uint8_t*>(sfx_p) + (size_t) s0 * row_b,
                               (size_t) m2 * row_b, cudaMemcpyDeviceToHost, cs(st_)),
               tag);
            dst += (size_t) m2 * row_b;
        }
    };
#endif
    if (nvfp4_kv()) {
        const size_t nv4_row = kv_nvfp4_bytes_per_row(n_kv_, head_dim_);
        const size_t at_b = (size_t) first * nv4_row;
        const size_t n_b = (size_t) n * nv4_row;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            const Block& B = blocks_[(size_t) il];
            if (!runs(il) || B.swa) continue;
#if defined(STRATA_POLY_HAS_KV_COW)
            if (pfx_len > 0 && B.k_buf_idx != SIZE_MAX) {
                const auto kk = kv_cow_buf_view(bound_, B.k_buf_idx);
                const auto vv = kv_cow_buf_view(bound_, B.v_buf_idx);
                if (!kk.pfx && !kk.sfx) continue;
                save_2seg(kk.pfx, kk.sfx, nv4_row, "save rows k_nvfp4");
                save_2seg(vv.pfx, vv.sfx, nv4_row, "save rows v_nvfp4");
                continue;
            }
#endif
            if (B.k_nvfp4 == nullptr || B.v_nvfp4 == nullptr) continue;
            ck(cudaMemcpyAsync(dst, B.k_nvfp4 + at_b, n_b, cudaMemcpyDeviceToHost, cs(st_)), "save rows k_nvfp4");
            dst += n_b;
            ck(cudaMemcpyAsync(dst, B.v_nvfp4 + at_b, n_b, cudaMemcpyDeviceToHost, cs(st_)), "save rows v_nvfp4");
            dst += n_b;
        }
        sync_st("save rows");
        return;
    }
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * (size_t) head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t at_c = (size_t) first * code_row, at_s = (size_t) first * scale_row;
    const size_t n_c = (size_t) n * code_row, n_s = (size_t) n * scale_row;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.swa) continue;
#if defined(STRATA_POLY_HAS_KV_COW)
        if (pfx_len > 0) {
            const MuseKv2Seg seg = kv2seg_of(bound_, B);
            if (seg.pfx_len > 0) {
                if (is_q8) {
                    save_2seg(seg.pfx_k, seg.sfx_k, code_row, "save rows k_codes");
                    save_2seg(seg.pfx_ks, seg.sfx_ks, scale_row, "save rows k_scales");
                    save_2seg(seg.pfx_v, seg.sfx_v, code_row, "save rows v_codes");
                    save_2seg(seg.pfx_vs, seg.sfx_vs, scale_row, "save rows v_scales");
                } else {
                    save_2seg(seg.pfx_k, seg.sfx_k, code_row, "save rows");
                    save_2seg(seg.pfx_v, seg.sfx_v, code_row, "save rows");
                }
                continue;
            }
        }
#endif
        if (!(is_q8 ? B.k_codes != nullptr : B.keys != nullptr)) continue;
        if (is_q8) {
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.k_codes + at_c, n_c, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows k_codes");
            dst += n_c;
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.k_scales + at_s, n_s, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows k_scales");
            dst += n_s;
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.v_codes + at_c, n_c, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows v_codes");
            dst += n_c;
            ck(cudaMemcpyAsync(dst, (const uint8_t*) B.v_scales + at_s, n_s, cudaMemcpyDeviceToHost, cs(st_)),
               "save rows v_scales");
            dst += n_s;
        } else {
            for (const uint16_t* cache : {B.keys, B.vals}) {
                ck(cudaMemcpyAsync(dst, (const uint8_t*) cache + at_c, n_c, cudaMemcpyDeviceToHost, cs(st_)),
                   "save rows");
                dst += n_c;
            }
        }
    }
    sync_st("save rows");
}

void MuseGlimmer::load_card_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
    if (from < 0 || first < from || n < 0 || first + n > from + count || first + n > opt_.max_context) {
        throw std::logic_error("load_rows: the rows are outside what was saved");
    }
#if defined(STRATA_POLY_HAS_KV_COW)
    if (n > 0 && seq_kv_cow_pfx_len(bound_) > 0 && first < seq_kv_cow_pfx_len(bound_)) {
        materialize_bound_kv_cow_prefix(seq_kv_cow_pfx_len(bound_));
    }
#endif
    cover(first + n);
    if (n == 0) return;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (df2_ && supports_batch_df2()) invalidate_df2_slot(bound_, /*reset_to_zero=*/false);
    else
#endif
        invalidate_df2(/*reset_to_zero=*/false);
#if defined(STRATA_POLY_HAS_KV_COW)
    const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
    const int64_t dst_row = pfx_len > 0 ? (first - pfx_len) : first;
#else
    const int64_t dst_row = first;
#endif
    if (nvfp4_kv()) {
        const size_t nv4_row = kv_nvfp4_bytes_per_row(n_kv_, head_dim_);
        const size_t at_b = (size_t) dst_row * nv4_row;
        const size_t n_b = (size_t) n * nv4_row;
        const size_t sk_b = (size_t) (first - from) * nv4_row;
        const size_t all_b = (size_t) count * nv4_row;
        bool copied = false;
        for (int il = 0; il < (int) blocks_.size(); ++il) {
            const Block& B = blocks_[(size_t) il];
            if (!runs(il) || B.swa || B.k_nvfp4 == nullptr || B.v_nvfp4 == nullptr) continue;
            h2d(B.k_nvfp4 + at_b, src + sk_b, n_b);
            src += all_b;
            h2d(B.v_nvfp4 + at_b, src + sk_b, n_b);
            src += all_b;
            copied = true;
        }
        if (copied) sync_st("load rows");
        return;
    }
    const bool is_q8 = q8();
    const size_t code_row = (size_t) n_kv_ * (size_t) head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t at_c = (size_t) dst_row * code_row, at_s = (size_t) dst_row * scale_row;
    const size_t n_c = (size_t) n * code_row, n_s = (size_t) n * scale_row;
    const size_t sk_c = (size_t) (first - from) * code_row, sk_s = (size_t) (first - from) * scale_row;
    const size_t all_c = (size_t) count * code_row, all_s = (size_t) count * scale_row;
    bool copied = false;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || B.swa || !(is_q8 ? B.k_codes != nullptr : B.keys != nullptr)) continue;
        if (is_q8) {
            h2d((uint8_t*) B.k_codes + at_c, src + sk_c, n_c);
            src += all_c;
            h2d((uint8_t*) B.k_scales + at_s, src + sk_s, n_s);
            src += all_s;
            h2d((uint8_t*) B.v_codes + at_c, src + sk_c, n_c);
            src += all_c;
            h2d((uint8_t*) B.v_scales + at_s, src + sk_s, n_s);
            src += all_s;
            copied = true;
        } else {
            for (uint16_t* cache : {B.keys, B.vals}) {
                h2d((uint8_t*) cache + at_c, src + sk_c, n_c);
                src += all_c;
            }
            copied = true;
        }
    }
    if (copied) sync_st("load rows");
}

template <class F>
void MuseGlimmer::window_runs(int64_t pos, F&& f) const {
    if (keep_ <= 0 || ring_ <= 0) return;
    for (int64_t p = std::max<int64_t>(0, pos - keep_); p < pos;) {
        const int64_t at = p % ring_, m = std::min<int64_t>(pos - p, ring_ - at);
        f((size_t) (p - (pos - keep_)), (size_t) at, (size_t) m);
        p += m;
    }
}

size_t MuseGlimmer::extra_bytes() const {
    if (n_swa_ == 0 || keep_ <= 0) return 0;
    const bool is_q8 = swa_q8();
    const size_t code_row = (size_t) n_kv_ * (size_t) head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t) : 0;
    return (size_t) n_swa_ * 2 * (size_t) keep_ * (code_row + scale_row);
}

void MuseGlimmer::save_ring(int il, int64_t pos, uint8_t* rings) {
    const bool is_q8 = swa_q8();
    const size_t code_row = (size_t) n_kv_ * (size_t) head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t) : 0;
    const size_t whole = 2 * (size_t) keep_ * (code_row + scale_row);
    uint8_t* dst = rings;
    for (int j = 0; j < il; ++j) {
        if (runs(j) && blocks_[(size_t) j].swa) dst += whole;
    }
    const Block& B = blocks_[(size_t) il];
    const auto copy_side = [&](const uint8_t* cache, size_t one_row) {
        std::memset(dst, 0, (size_t) keep_ * one_row);
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            ck(cudaMemcpyAsync(dst + slot * one_row, cache + at * one_row, m * one_row, cudaMemcpyDeviceToHost,
                               cs(st_)),
               "save state");
        });
        dst += (size_t) keep_ * one_row;
    };
    if (is_q8) {
        copy_side((const uint8_t*) B.k_codes, code_row);
        copy_side((const uint8_t*) B.k_scales, scale_row);
        copy_side((const uint8_t*) B.v_codes, code_row);
        copy_side((const uint8_t*) B.v_scales, scale_row);
        return;
    }
    copy_side((const uint8_t*) B.keys, code_row);
    copy_side((const uint8_t*) B.vals, code_row);
}

void MuseGlimmer::save_layer(int il, int64_t pos, uint8_t* dst) {
    if (!runs(il) || !blocks_[(size_t) il].swa) return;
    save_ring(il, pos, dst + state_n_ * sizeof(float));
}

void MuseGlimmer::save_extra_only(uint8_t* dst) {
    if (!dst || n_swa_ <= 0 || keep_ <= 0) return;
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        if (runs(il) && blocks_[(size_t) il].swa) save_ring(il, pos_, dst);
    }
    ck(cudaStreamSynchronize(cs(st_)), "save state");
}

bool MuseGlimmer::burst_needs_extra(int t) const {
    return extra_bytes() > 0 && swa_burst_needs_extra(pos_, t, ring_, keep_);
}

int64_t MuseGlimmer::live_trim_floor() const {
    int64_t local = INT64_MAX;
    if (state_n_ == 0 && !draft_) {
        local = (ring_ <= 0 || n_swa_ <= 0) ? (card_state_bytes() == 0 ? 0 : INT64_MAX)
                                            : swa_wm_.floor(bound_, keep_);
    }
    return next_ ? std::max(local, next_->live_trim_floor()) : local;
}

void MuseGlimmer::restore_extra_only(const uint8_t* src, int64_t pos) {
    if (!src || n_swa_ <= 0 || keep_ <= 0) return;
    const bool is_q8 = swa_q8();
    const size_t code_row = (size_t) n_kv_ * (size_t) head_dim_ * (is_q8 ? 1 : sizeof(uint16_t));
    const size_t scale_row = is_q8 ? (size_t) n_kv_ * (size_t) (head_dim_ / 32) * sizeof(uint16_t) : 0;
    bool copied = false;
    const auto load_ring = [&](uint8_t* cache, size_t one_row) {
        window_runs(pos, [&](size_t slot, size_t at, size_t m) {
            h2d(cache + at * one_row, src + slot * one_row, m * one_row);
            copied = true;
        });
        src += (size_t) keep_ * one_row;
    };
    for (int il = 0; il < (int) blocks_.size(); ++il) {
        const Block& B = blocks_[(size_t) il];
        if (!runs(il) || !B.swa) continue;
        if (is_q8) {
            load_ring((uint8_t*) B.k_codes, code_row);
            load_ring((uint8_t*) B.k_scales, scale_row);
            load_ring((uint8_t*) B.v_codes, code_row);
            load_ring((uint8_t*) B.v_scales, scale_row);
        } else {
            load_ring((uint8_t*) B.keys, code_row);
            load_ring((uint8_t*) B.vals, code_row);
        }
    }
    if (copied) sync_st("load state");
}

void MuseGlimmer::load_extra(const uint8_t* src, int64_t pos) {
    if (!src) {
        if (ring_ > 0 && n_swa_ > 0) {
            if (pos > pos_) throw std::logic_error("load_state: live rewind position exceeds current pos()");
            if (pos < live_trim_floor()) {
                throw std::logic_error("load_state: live rewind position is below live_trim_floor()");
            }
        }
#if defined(STRATA_GPU_METAL)
        if (df2_ && supports_batch_df2()) {
            if (try_rewind_df2_slot_metal(pos)) return;
            invalidate_df2_slot(bound_, /*reset_to_zero=*/false);
            return;
        }
#elif defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
        if (df2_ && supports_batch_df2()) {
            invalidate_df2_slot(bound_, /*reset_to_zero=*/false);
            return;
        }
#endif
        invalidate_df2(/*reset_to_zero=*/false);
        return;
    }
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (df2_ && supports_batch_df2()) invalidate_df2_slot(bound_, /*reset_to_zero=*/false);
    else
#endif
        invalidate_df2(/*reset_to_zero=*/false);
    restore_extra_only(src, pos);
    if (ring_ > 0 && n_swa_ > 0) swa_wm_.note_load(bound_, pos, keep_);
}

void MuseGlimmer::on_burst_rollback() {
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    df2_ring_owner_seq_ = -1;
#endif
}

void MuseGlimmer::on_reset() {
    swa_wm_.reset(bound_);
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (df2_ && supports_batch_df2()) {
        invalidate_df2_slot(bound_, /*reset_to_zero=*/true);
        return;
    }
#endif
    if (df2_ && (df2_owner_seq_ == bound_ || df2_owner_seq_ < 0)) {
        invalidate_df2(/*reset_to_zero=*/true);
    }
}

void MuseGlimmer::on_copy_seq(int from, int to) {
    if (from == to) return;
    swa_wm_.copy(to, from);
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (df2_ && supports_batch_df2()) {
        batch_df2_copy_seq(from, to);
        return;
    }
#endif
    if (df2_ && (df2_owner_seq_ == to || df2_owner_seq_ == from)) {
        invalidate_df2(/*reset_to_zero=*/false);
    }
}

void MuseGlimmer::on_seq_write(int seq, int64_t end_pos) {
    if (n_swa_ > 0) swa_wm_.note_write(seq, end_pos, ring_);
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (df2_ && supports_batch_df2() && seq >= 0 && seq < (int) df2_seqs_.size()) {
        if (df2_seqs_[(size_t) seq].synced_pos >= 0 && end_pos < df2_seqs_[(size_t) seq].synced_pos) {
            invalidate_df2_slot(seq, /*reset_to_zero=*/false);
        }
    }
#endif
}

void MuseGlimmer::on_keep_truncate(int64_t new_pos, int, int) {
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (df2_ && supports_batch_df2() && bound_ >= 0 && bound_ < (int) df2_seqs_.size()) {
        if (df2_seqs_[(size_t) bound_].synced_pos >= 0 && new_pos < df2_seqs_[(size_t) bound_].synced_pos) {
            invalidate_df2_slot(bound_, /*reset_to_zero=*/false);
        }
    }
#else
    (void) new_pos;
#endif
}

void MuseGlimmer::begin_step(const int32_t*, int) {
    if (!df2_) return;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (supports_batch_df2()) {
        if (!in_step_ && !df2_in_replay_) {
#if defined(STRATA_POLY_MUSE_CO_DF2)
            flush_co_read_deferred();
#endif
            flush_df2_all_pending(/*only_solo=*/true, /*only_batch=*/false);
            flush_df2_seq_pending(bound_);
        }
        if (!in_read_ && df2_ring_dirty_) flush_df2_ring_slot();
        return;
    }
#endif
    if (df2_pending_n_ > 0 && !df2_in_replay_) {
        if (df2_owner_seq_ == bound_) flush_df2_pending();
        else invalidate_df2(/*reset_to_zero=*/false);
    }
    if (!in_read_ && df2_ring_dirty_) flush_df2_ring();
}

bool MuseGlimmer::prepare_step_host_only(const int32_t* tokens, int n, const void** h_extra, void** d_extra,
                                         int* extra_words) {
    if (h_extra) *h_extra = nullptr;
    if (d_extra) *d_extra = nullptr;
    if (extra_words) *extra_words = 0;
    begin_step(tokens, n);
    return true;
}

void MuseGlimmer::read_begins(const int32_t*, int) {
    if (!df2_) return;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (supports_batch_df2()) {
#if defined(STRATA_POLY_MUSE_CO_DF2)
        flush_co_read_deferred();
#endif
        ensure_df2_seqs();
        flush_df2_seq_pending(bound_);
        if (df2_ring_dirty_ && df2_ring_owner_seq_ != bound_) {
            flush_df2_ring_slot();
        }
        return;
    }
#endif
    if (df2_pending_n_ > 0) {
        if (df2_owner_seq_ == bound_) flush_df2_pending();
        else invalidate_df2(/*reset_to_zero=*/false);
    }
    if (df2_ring_dirty_ && df2_owner_seq_ != bound_) {
        invalidate_df2(/*reset_to_zero=*/false);
    }
}

void MuseGlimmer::invalidate_df2(bool reset_to_zero) {
    if (!df2_) return;
    std::string err;
    (void) df2_->early_commit_sync(err);
    (void) df2_->context_wait(err);
    df2_->reset();
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_fused_pos0_ = 0;
    df2_fused_n_ = 0;
    fused_draft_ready_ = false;
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
    prompt_end_hint_ = -1;
    df2_warm_tokens_ = 0;
    if (reset_to_zero) {
        df2_owner_seq_ = bound_;
        df2_synced_pos_ = 0;
    } else {
        df2_owner_seq_ = -1;
        df2_synced_pos_ = -1;
    }
}

void MuseGlimmer::ensure_df2_owner_for_pos(int64_t pos0) {
    if (!df2_) return;
    if (df2_owner_seq_ == bound_ && df2_synced_pos_ == pos0) return;
    std::string err;
    (void) df2_->early_commit_sync(err);
    (void) df2_->context_wait(err);
    df2_pending_n_ = 0;
    df2_fused_pos0_ = 0;
    df2_fused_n_ = 0;
    fused_draft_ready_ = false;
    df2_->reset();
    df2_owner_seq_ = bound_;
    df2_synced_pos_ = pos0;
    df2_warm_tokens_ = 0;
}

bool MuseGlimmer::df2_needs_seed() const {
    if (!df2_) return false;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (supports_batch_df2()) {
#if defined(STRATA_POLY_MUSE_CO_DF2)
        if (co_df2_deferred_upload_) {
            for (const auto& e : co_df2_seqs_) {
                if (e.seq == bound_) {
                    return e.end_pos != pos_ || e.keep_n <= 0;
                }
            }
        }
#endif
        if (bound_ < 0 || bound_ >= (int) df2_seqs_.size()) return true;
        const auto& st = df2_seqs_[(size_t) bound_];
        return st.synced_pos != pos_ || st.warm_tokens <= 0;
    }
#endif
    return df2_owner_seq_ != bound_ || df2_synced_pos_ != pos_ || df2_warm_tokens_ <= 0;
}

void MuseGlimmer::init_df2_tap_ring() {
    if (!df2_ || d_df2_ring_ || h_df2_ring_) return;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    if (df2_gpu_ring_enabled()) {
        const int cap = df2_->config().use_sliding_window
                            ? std::min<int>(df2_->config().sliding_window, kDf2Ring)
                            : kDf2Ring;
        const size_t ring_bytes = (size_t) cap * tap_floats * sizeof(float);
        constexpr uint64_t kDf2GpuRingHeadroom = uint64_t(4) << 30;
        size_t free_b = 0, total_b = 0;
        uint64_t free_avail = 0;
        if (cap > 0 && ring_bytes > 0 &&
            cudaSetDevice(device_) == cudaSuccess &&
            cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
            (free_avail = static_cast<uint64_t>(vram_cap_free_bytes(sizing_free_bytes(free_b), device_))) >=
                kDf2GpuRingHeadroom &&
            static_cast<uint64_t>(ring_bytes) <= free_avail - kDf2GpuRingHeadroom) {
            void* dev_ring = nullptr;
            if (cudaMalloc(&dev_ring, ring_bytes) == cudaSuccess && dev_ring != nullptr) {
                d_df2_ring_ = static_cast<float*>(dev_ring);
                df2_ring_cap_ = cap;
                df2_ring_dev_owned_ = true;
                track_dev_alloc(dev_ring, ring_bytes);
                std::fprintf(stderr,
                             "strata-poly: MuseGlimmer DFlash2 GPU-resident tap ring (%d rows, %.1f MiB VRAM)\n",
                             df2_ring_cap_, (double) ring_bytes / 1048576.0);
                return;
            }
            (void) cudaGetLastError();
        } else {
            (void) cudaGetLastError();
        }
    }
    (void) cudaSetDevice(device_);
    float* h_ring = (float*) hmalloc((size_t) kDf2Ring * tap_floats * sizeof(float),
                                     "MuseGlimmer DFlash2 prompt tap ring");
    float* d_stage = (float*) dmalloc((size_t) kDf2StageRows * tap_floats * sizeof(float),
                                      "MuseGlimmer DFlash2 prompt tap stage");
    df2_ring_cap_ = kDf2Ring;
    h_df2_ring_ = h_ring;
    d_df2_stage_ = d_stage;
#endif
}

void MuseGlimmer::record_df2_tap(int slot, int n) {
    const int nt = df2_->n_taps();
    if (!in_read_ && !df2_in_replay_ && n <= DFlash2Drafter::kLandingRows) {
        float* dst = df2_->landing() + (size_t) slot * (size_t) n_embd_;
        DFlash2Drafter::tap_copy_rows(r_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
        return;
    }
    if (recording_ || df2_in_replay_) return;
    if (!d_df2_ring_ && !h_df2_ring_) init_df2_tap_ring();

    const int64_t keep = df2_->config().use_sliding_window
                             ? std::min<int64_t>(df2_->config().sliding_window, df2_ring_cap_)
                             : df2_ring_cap_;
    const bool skip_early =
        in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos_ + n) <= (prompt_end_hint_ - keep);
    if (skip_early) return;

    const int64_t p0 = pos_;
    int off = 0;
    if (in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0) {
        const int64_t need_from = prompt_end_hint_ - keep;
        if (need_from > p0) off = (int) std::min<int64_t>(n, need_from - p0);
    }
    const int64_t p_start = p0 + off;
    if (d_df2_ring_) {
        while (off < n) {
            const int rslot = (int) ((p0 + off) % df2_ring_cap_);
            const int m = std::min(n - off, df2_ring_cap_ - rslot);
            float* dst = d_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
            const float* src = r_ + (size_t) off * (size_t) n_embd_;
            DFlash2Drafter::tap_copy_rows(src, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, m, st_);
            off += m;
        }
    } else {
        const size_t dpitch = (size_t) nt * (size_t) n_embd_ * sizeof(float);
        const size_t spitch = (size_t) n_embd_ * sizeof(float);
        while (off < n) {
            const int rslot = (int) ((p0 + off) % df2_ring_cap_);
            const int m = std::min(n - off, df2_ring_cap_ - rslot);
            float* dst = h_df2_ring_ + ((size_t) rslot * (size_t) nt + (size_t) slot) * (size_t) n_embd_;
            const float* src = r_ + (size_t) off * (size_t) n_embd_;
            ck(cudaMemcpy2DAsync(dst, dpitch, src, spitch, spitch, (size_t) m, cudaMemcpyDeviceToHost, cs(st_)),
               "muse_glimmer df2 tap d2h");
            off += m;
        }
    }
    if (p_start < p0 + n) {
        df2_ring_dirty_ = true;
        if (df2_ring_start_ < 0 || p_start < df2_ring_start_) df2_ring_start_ = p_start;
        if (p0 + n > df2_ring_end_) df2_ring_end_ = p0 + n;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
        df2_ring_owner_seq_ = bound_;
#endif
    }
}

void MuseGlimmer::flush_df2_pending() {
    if (!df2_ || df2_pending_n_ <= 0) return;
    ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "muse_glimmer df2 wait tap");
    std::string err;
    if (!df2_->context(df2_->landing(), df2_pending_n_, df2_pending_pos0_, err)) {
        throw std::runtime_error("MuseGlimmer DFlash2 context flush failed: " + err);
    }
    df2_pending_n_ = 0;
}

void MuseGlimmer::flush_df2_ring() {
    if (!df2_ || !df2_ring_dirty_) return;
    if (df2_owner_seq_ == bound_) {
        if (df2_ring_start_ >= 0 && df2_ring_end_ > df2_ring_start_) {
            upload_df2_ring(df2_ring_start_, df2_ring_end_ - df2_ring_start_);
        } else {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        }
    } else {
        invalidate_df2(/*reset_to_zero=*/false);
    }
}

void MuseGlimmer::upload_df2_ring(int64_t pos0, int64_t n) {
    if (!df2_ || n <= 0) return;
    if (!d_df2_ring_ && !h_df2_ring_) init_df2_tap_ring();
    const size_t tap_floats = (size_t) df2_->n_taps() * (size_t) n_embd_;
    const int64_t keep = df2_->config().use_sliding_window
                             ? std::min<int64_t>(df2_->config().sliding_window, df2_ring_cap_)
                             : df2_ring_cap_;
    const int64_t end = pos0 + n;
    int64_t cur = std::max(pos0, end - keep);
    std::string err;
    if (d_df2_ring_) {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer df2 ring tap event");
        ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "muse_glimmer df2 ring wait tap");
        while (cur < end) {
            const int rslot = (int) (cur % df2_ring_cap_);
            const int m = (int) std::min<int64_t>(end - cur, (int64_t) (df2_ring_cap_ - rslot));
            if (!df2_->context(d_df2_ring_ + (size_t) rslot * tap_floats, m, cur, err)) {
                throw std::runtime_error("MuseGlimmer DFlash2 prefill context failed: " + err);
            }
            cur += m;
        }
        df2_ring_dirty_ = false;
        df2_ring_start_ = -1;
        df2_ring_end_ = 0;
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "muse_glimmer df2 ring sync");
    struct StreamSyncGuard {
        cudaStream_t st = nullptr;
        bool active = false;
        ~StreamSyncGuard() {
            if (active && st) (void) cudaStreamSynchronize(st);
        }
    } df2_sync{cs(df2_->stream()), true};
    while (cur < end) {
        const int rslot = (int) (cur % df2_ring_cap_);
        const int m = (int) std::min<int64_t>({(int64_t) kDf2StageRows, end - cur, (int64_t) (df2_ring_cap_ - rslot)});
        stream_copy_1d(d_df2_stage_, h_df2_ring_ + (size_t) rslot * tap_floats,
                       (size_t) m * tap_floats * sizeof(float), cudaMemcpyHostToDevice, df2_->stream(),
                       "muse_glimmer df2 stage h2d");
        if (!df2_->context(d_df2_stage_, m, cur, err)) {
            throw std::runtime_error("MuseGlimmer DFlash2 prefill context failed: " + err);
        }
        cur += m;
    }
    df2_sync.active = false;
    ck(cudaStreamSynchronize(cs(df2_->stream())), "muse_glimmer df2 stage sync");
    df2_ring_dirty_ = false;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
}

void MuseGlimmer::on_read_done(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (supports_batch_df2()) {
        batch_df2_on_read_done(pos0, n);
        return;
    }
#endif
    ensure_df2_owner_for_pos(pos0);
    flush_df2_pending();
    const bool defer_df2 = df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
    if (!defer_df2 && df2_ring_dirty_) {
        const int64_t p0 = df2_ring_start_ >= 0 ? df2_ring_start_ : pos0;
        const int64_t pe = df2_ring_end_ > p0 ? df2_ring_end_ : (pos0 + n);
        upload_df2_ring(p0, pe - p0);
    }
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void MuseGlimmer::on_end_read() {
    prompt_end_hint_ = -1;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (df2_ && supports_batch_df2()) {
#if defined(STRATA_POLY_MUSE_CO_DF2)
        flush_co_read_deferred();
#endif
        if (df2_ring_dirty_) flush_df2_ring_slot();
        return;
    }
#endif
    if (df2_ && df2_ring_dirty_) {
        if (df2_pending_n_ > 0) {
            if (df2_owner_seq_ == bound_) flush_df2_pending();
            else invalidate_df2(/*reset_to_zero=*/false);
        }
        flush_df2_ring();
    }
}

void MuseGlimmer::on_keep_replay(bool active) { df2_in_replay_ = active; }

void MuseGlimmer::on_keep(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (supports_batch_df2()) {
        batch_df2_on_keep(pos0, n);
        return;
    }
#endif
    if (df2_fused_n_ > 0) {
        const bool exact = (df2_fused_pos0_ == pos0 && n == df2_fused_n_);
        df2_fused_n_ = 0;
        if (exact) {
            df2_pending_n_ = 0;
            df2_synced_pos_ = pos0 + n;
            df2_warm_tokens_ += n;
            return;
        }
        clear_fused_draft();
        df2_->reset();
        df2_pending_n_ = 0;
        df2_synced_pos_ = -1;
        df2_warm_tokens_ = 0;
        return;
    }
    ensure_df2_owner_for_pos(pos0);
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer ev_df2_tap");
    df2_pending_pos0_ = pos0;
    df2_pending_n_ = n;
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void MuseGlimmer::on_eval_abort() {
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (df2_ && supports_batch_df2()) {
        invalidate_df2_slot(bound_, /*reset_to_zero=*/false);
        return;
    }
#endif
    invalidate_df2(/*reset_to_zero=*/false);
}

void MuseGlimmer::on_before_step(const int* seqs, int n, bool with_guesses) {
#if defined(STRATA_POLY_MUSE_CO_DF2)
    df2_step_capture_ = false;
#else
    (void) with_guesses;
#endif
    if (!df2_) return;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (ro_step_verify_) return;
    if (supports_batch_df2()) {
#if defined(STRATA_POLY_MUSE_CO_DF2)
        const bool co_df2_step_ok = co_df2_enabled();
#if defined(STRATA_GPU_METAL)
        const int max_c = batch_df2_max_active_seqs();
        const bool c_ok = (max_c == 0 || n <= max_c);
#else
        const bool c_ok = (n <= batch_df2_max_active_seqs());
#endif
        if (co_df2_step_ok && !with_guesses && n > 0 && seqs != nullptr && c_ok) {
            ensure_ro_step_verify();
#if defined(STRATA_GPU_METAL)
            const int df2_limit =
                (df2_->n_slot_rings() > 1) ? df2_->n_slot_rings() : DFlash2Drafter::kMaxSlotRings;
#else
            const int df2_limit = DFlash2Drafter::kMaxSlotRings;
#endif
            bool ok = (df2_batch_landing_ != nullptr && n <= df2_batch_landing_cap_);
            for (int i = 0; ok && i < n; ++i) {
                const int s = seqs[i];
                if (s < 0 || s >= (int) df2_seqs_.size() || s >= df2_limit) ok = false;
            }
            if (ok) {
                flush_co_read_deferred();
                df2_fused_n_ = 0;
                clear_fused_draft();
                if (df2_ring_dirty_) flush_df2_ring_slot();
                flush_df2_all_pending(/*only_solo=*/false, /*only_batch=*/false);
                df2_step_capture_ = true;
                return;
            }
        }
#endif
        ensure_df2_seqs();
        for (int i = 0; i < n; ++i) {
            invalidate_df2_slot(seqs[i], /*reset_to_zero=*/false);
        }
        return;
    }
#endif
    for (int i = 0; i < n; ++i) {
        if (seqs[i] == df2_owner_seq_) {
            invalidate_df2(/*reset_to_zero=*/false);
            return;
        }
    }
}

void MuseGlimmer::on_after_step(const int* seqs, const int64_t* pos0, int n) {
#if defined(STRATA_POLY_MUSE_CO_DF2)
    if (!df2_step_capture_) return;
    df2_step_capture_ = false;
    if (!df2_ || !supports_batch_df2() || !seqs || !pos0 || n <= 0) return;
    ensure_df2_seqs();
    ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer ev_df2_tap");
    for (int i = 0; i < n; ++i) {
        const int s = seqs[i];
        if (s < 0 || s >= (int) df2_seqs_.size()) continue;
        MuseDf2SeqState& st = df2_seqs_[(size_t) s];
        if (st.pending_n > 0) {
            df2_->reset_slot(s);
            st = MuseDf2SeqState{};
        }
        ensure_win_df2_slot_for_pos(s, pos0[i]);
        st.pending_pos0 = pos0[i];
        st.pending_n = 1;
        st.pending_row_off = i;
        st.pending_from_batch = true;
        st.synced_pos = pos0[i] + 1;
        st.warm_tokens += 1;
    }
#else
    (void) seqs;
    (void) pos0;
    (void) n;
#endif
}

void MuseGlimmer::on_step_abort() {
#if defined(STRATA_POLY_MUSE_CO_DF2)
    df2_step_capture_ = false;
#endif
}

bool MuseGlimmer::step_captures_taps() const {
#if defined(STRATA_POLY_MUSE_CO_DF2)
    return df2_step_capture_;
#else
    return false;
#endif
}

void MuseGlimmer::on_eval_done(int64_t pos0, int n) {
    if (!df2_ || n <= 0) return;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (supports_batch_df2()) {
        batch_df2_on_eval_done(pos0, n);
        return;
    }
#endif
    ensure_df2_owner_for_pos(pos0);
    const bool defer_df2 =
        in_read_ && df2_->config().use_sliding_window && prompt_end_hint_ > 0 && (pos0 + n) < prompt_end_hint_;
    if (defer_df2) {
        if (df2_pending_n_ > 0) flush_df2_pending();
    } else if (df2_ring_dirty_) {
        if (df2_pending_n_ > 0) flush_df2_pending();
        const int64_t p0 = df2_ring_start_ >= 0 ? df2_ring_start_ : pos0;
        const int64_t pe = df2_ring_end_ > p0 ? std::min(df2_ring_end_, pos0 + n) : (pos0 + n);
        if (pe > p0) {
            upload_df2_ring(p0, pe - p0);
        } else {
            df2_ring_dirty_ = false;
            df2_ring_start_ = -1;
            df2_ring_end_ = 0;
        }
    } else if (!in_read_ && n <= DFlash2Drafter::kLandingRows) {
        ck(cudaEventRecord((cudaEvent_t) ev_df2_tap_, cs(st_)), "muse_glimmer ev_df2_tap");
        df2_pending_pos0_ = pos0;
        df2_pending_n_ = n;
    }
    df2_synced_pos_ = pos0 + n;
    df2_warm_tokens_ += n;
}

void MuseGlimmer::guess_block(int32_t token) {
    block_n_ = 0;
    if (!df2_) return;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    if (supports_batch_df2()) {
        batch_df2_guess_solo(token);
        return;
    }
#endif
    ensure_df2_owner_for_pos(pos_);
    if (df2_ring_dirty_) flush_df2_ring();
#if defined(STRATA_GPU_METAL)
    const bool want_greedy_tree16 = tree16_request_allowed_ && tree16_verify_active(tree16_max_nodes_) &&
                                    dflash2_draw_context().temperature <= 0.0f;
    const bool want_res_tree16 = tree16_request_allowed_ && tree16_residual_en_ &&
                                 tree16_verify_active(tree16_max_nodes_) &&
                                 dflash2_draw_context().temperature > 0.0f;
    const int max_win = std::max(opt_.window, (want_greedy_tree16 || want_res_tree16) ? tree16_max_nodes_ : 0);
#else
    const int max_win = opt_.window;
#endif
    const int room = (int) std::min<int64_t>(max_win - 1, opt_.max_context - pos_ - 1);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return;
#if defined(STRATA_GPU_METAL)
    const bool eff_tree16 = want_greedy_tree16 && nd >= 2;
    if (eff_tree16 != df2_->tree16_mode()) {
        df2_->set_tree16_mode(eff_tree16, tree16_max_nodes_, tree16_temp_, tree16_decay_, tree16_width_);
    }
#endif
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);

    int n_new = 0;
    int64_t pos0 = pos_;
    const float* taps = nullptr;
    if (df2_pending_n_ > 0) {
        if (df2_pending_pos0_ + df2_pending_n_ == pos_) {
            ck(cudaStreamWaitEvent(cs(df2_->stream()), (cudaEvent_t) ev_df2_tap_, 0), "muse_glimmer df2 wait tap");
            if (df2_pending_n_ <= DFlash2Drafter::kMaxBlockRows) {
                n_new = df2_pending_n_;
                pos0 = df2_pending_pos0_;
                taps = df2_->landing();
            } else {
                std::string cerr;
                if (!df2_->context_async(df2_->landing(), df2_pending_n_, df2_pending_pos0_, cerr)) {
                    throw std::runtime_error("MuseGlimmer DFlash2 landing context failed: " + cerr);
                }
            }
        }
        df2_pending_n_ = 0;
    }

    int32_t toks[PolyTreeSpec16::kMaxN] = {};
    float probs[PolyTreeSpec16::kMaxN] = {};
    std::string err;
    if (!df2_->draft(taps, n_new, pos0, token, toks, probs, err)) {
        throw std::runtime_error("MuseGlimmer DFlash2 draft failed: " + err);
    }
#if defined(STRATA_GPU_METAL)
    const PolyTreeSpec16* ts16 = eff_tree16 ? df2_->last_tree16() : nullptr;
    const int out_n = ts16 ? std::clamp((int) ts16->n - 1, 0, max_win - 1) : std::min(room, nd);
#else
    const int out_n = nd;
#endif
    for (int i = 0; i < out_n; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = out_n;
}

}  // namespace strata::poly
