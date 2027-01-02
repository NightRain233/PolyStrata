// src/poly/muse_glimmer_exec.cpp - Meta Muse Glimmer 1.5 dense layer execution:
// QKV/Gate/Wo/FFN projections, KV store, single/multi-row/2-seg CoW/Cascade attention,
// and packed prefill layer execution.
#include "muse_glimmer.hpp"

#include "fattn.hpp"
#include "gguf_types.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "muse_nvfp4_d128.hpp"
#include "muse_prefill_fuse.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "runtime.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/attn_q8_mpp.hpp"
#include "../../metal/src/poly/dense_a10.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/muse_attn_batch_a10.hpp"
#include "../../metal/src/poly/quantized.hpp"
#include "../../metal/src/poly/repack.hpp"
#elif !defined(STRATA_GPU_SYCL)
#if !defined(STRATA_USE_HIP)
#include "attn_flash128_v2.hpp"
#include "dense_tc.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_q8_gemm.hpp"
#endif
#include "wide_mmvq.hpp"
#endif

#include <algorithm>
#include <climits>
#include <cmath>
#include <stdexcept>
#include <vector>

namespace strata::poly {

void MuseGlimmer::project_qkv_gate(const Block& B, int n, const float*& q_in, const float*& k_in, const float*& v_out,
                                   const void* xq_in, bool xq_is_half, int q8_req_gsize) {
    const int q_dim = n_head_ * head_dim_;
    const int kv_dim = n_kv_ * head_dim_;
    if (nvfp4_dense_on_) {
        (void) xq_in;
        (void) xq_is_half;
        (void) q8_req_gsize;
        if (B.nv4_qkv_gate.valid() && nv4_qkvg_buf_ != nullptr) {
            nvfp4_ctx_.matmul(B.nv4_qkv_gate, xn_, nv4_qkvg_buf_, n, st_);
            if (n == 1) {
                q_in = nv4_qkvg_buf_;
                k_in = nv4_qkvg_buf_ + q_dim;
                v_out = nv4_qkvg_buf_ + q_dim + kv_dim;
                ck(cudaMemcpyAsync(gate_, nv4_qkvg_buf_ + q_dim + 2 * kv_dim, (size_t) q_dim * sizeof(float),
                                   cudaMemcpyDeviceToDevice, cs(st_)), "muse_nvfp4 gate m1");
            } else {
                muse_nvfp4_dense::split_qkv_gate(nv4_qkvg_buf_, qraw_, kraw_, v_, gate_, n, q_dim, kv_dim, st_);
                q_in = qraw_;
                k_in = kraw_;
                v_out = v_;
            }
            return;
        }
        if (B.nv4_qkv.valid() && qkv_ != nullptr) {
            nvfp4_ctx_.matmul(B.nv4_qkv, xn_, qkv_, n, st_);
            nvfp4_ctx_.matmul(B.nv4_gate, xn_, gate_, n, st_);
            if (n == 1) {
                q_in = qkv_;
                k_in = qkv_ + q_dim;
                v_out = qkv_ + q_dim + kv_dim;
            } else {
                muse_nvfp4_dense::split_qkv(qkv_, qraw_, kraw_, v_, n, q_dim, kv_dim, st_);
                q_in = qraw_;
                k_in = kraw_;
                v_out = v_;
            }
            return;
        }
        nvfp4_ctx_.matmul(B.nv4_q, xn_, qraw_, n, st_);
        nvfp4_ctx_.matmul(B.nv4_k, xn_, kraw_, n, st_);
        nvfp4_ctx_.matmul(B.nv4_v, xn_, v_, n, st_);
        nvfp4_ctx_.matmul(B.nv4_gate, xn_, gate_, n, st_);
        q_in = qraw_;
        k_in = kraw_;
        v_out = v_;
        return;
    }
#if defined(STRATA_POLY_NVFP4_ADA) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (nvfp4_ada_dense_active() && can_use_nvfp4_ada_scratch(n, n_embd_)) {
        auto is_ada_proj = [&](const Dev& d) noexcept {
            return d.p != nullptr && d.type == kTypeNVFP4 && d.n_in == n_embd_ && d.n_out > 0;
        };
        if (B.wqkv.p) {
            const bool qkv_nv4 = is_ada_proj(B.wqkv);
            const bool gate_nv4 = is_ada_proj(B.wgate);
            if (qkv_nv4 || gate_nv4) {
                materialize_deferred_xn(xn_, n);
                if (nvfp4_ada::quantize_f32(xn_, nullptr, g_, n_embd_, n_embd_, n, st_)) {
                    const bool qkv_done =
                        qkv_nv4 && nvfp4_ada::dense_gemm_f16(B.wqkv.p, B.wqkv.scale, g_, qkv_, n, B.wqkv.n_out,
                                                             n_embd_, st_);
                    const bool gate_done =
                        gate_nv4 && nvfp4_ada::dense_gemm_f16(B.wgate.p, B.wgate.scale, g_, gate_, n, B.wgate.n_out,
                                                              n_embd_, st_);
                    if (!qkv_done) {
                        if (xq_is_half) lin_half(B.wqkv, xn_, qkv_, n, xq_in);
                        else lin(B.wqkv, xn_, qkv_, n, xq_in);
                    }
                    if (!gate_done) {
                        if (xq_is_half) lin_half(B.wgate, xn_, gate_, n, xq_in);
                        else lin(B.wgate, xn_, gate_, n, xq_in);
                    }
                    const int qkv_dim = q_dim + 2 * kv_dim;
                    if (n == 1) {
                        q_in = qkv_;
                        k_in = qkv_ + q_dim;
                        v_out = qkv_ + q_dim + kv_dim;
                    } else {
                        const size_t pitch = (size_t) qkv_dim * sizeof(float);
                        const size_t q_bytes = (size_t) q_dim * sizeof(float);
                        const size_t kv_bytes = (size_t) kv_dim * sizeof(float);
                        ck(cudaMemcpy2DAsync(qraw_, q_bytes, qkv_, pitch, q_bytes, (size_t) n,
                                             cudaMemcpyDeviceToDevice, cs(st_)),
                           "muse_glimmer qkv split q");
                        ck(cudaMemcpy2DAsync(kraw_, kv_bytes, qkv_ + q_dim, pitch, kv_bytes, (size_t) n,
                                             cudaMemcpyDeviceToDevice, cs(st_)),
                           "muse_glimmer qkv split k");
                        ck(cudaMemcpy2DAsync(v_, kv_bytes, qkv_ + q_dim + kv_dim, pitch, kv_bytes, (size_t) n,
                                             cudaMemcpyDeviceToDevice, cs(st_)),
                           "muse_glimmer qkv split v");
                        q_in = qraw_;
                        k_in = kraw_;
                        v_out = v_;
                    }
                    return;
                }
            }
        } else {
            const bool q_nv4 = is_ada_proj(B.wq);
            const bool k_nv4 = is_ada_proj(B.wk);
            const bool v_nv4 = is_ada_proj(B.wv);
            const bool gate_nv4 = is_ada_proj(B.wgate);
            if (q_nv4 || k_nv4 || v_nv4 || gate_nv4) {
                materialize_deferred_xn(xn_, n);
                if (nvfp4_ada::quantize_f32(xn_, nullptr, g_, n_embd_, n_embd_, n, st_)) {
                    const bool q_done =
                        q_nv4 && nvfp4_ada::dense_gemm_f16(B.wq.p, B.wq.scale, g_, qraw_, n, B.wq.n_out, n_embd_, st_);
                    const bool k_done =
                        k_nv4 && nvfp4_ada::dense_gemm_f16(B.wk.p, B.wk.scale, g_, kraw_, n, B.wk.n_out, n_embd_, st_);
                    const bool v_done =
                        v_nv4 && nvfp4_ada::dense_gemm_f16(B.wv.p, B.wv.scale, g_, v_, n, B.wv.n_out, n_embd_, st_);
                    const bool gate_done =
                        gate_nv4 && nvfp4_ada::dense_gemm_f16(B.wgate.p, B.wgate.scale, g_, gate_, n, B.wgate.n_out,
                                                              n_embd_, st_);
                    if (!q_done) {
                        if (xq_is_half) lin_half(B.wq, xn_, qraw_, n, xq_in);
                        else lin(B.wq, xn_, qraw_, n, xq_in);
                    }
                    if (!k_done) {
                        if (xq_is_half) lin_half(B.wk, xn_, kraw_, n, xq_in);
                        else lin(B.wk, xn_, kraw_, n, xq_in);
                    }
                    if (!v_done) {
                        if (xq_is_half) lin_half(B.wv, xn_, v_, n, xq_in);
                        else lin(B.wv, xn_, v_, n, xq_in);
                    }
                    if (!gate_done) {
                        if (xq_is_half) lin_half(B.wgate, xn_, gate_, n, xq_in);
                        else lin(B.wgate, xn_, gate_, n, xq_in);
                    }
                    q_in = qraw_;
                    k_in = kraw_;
                    v_out = v_;
                    return;
                }
            }
        }
    }
#endif
    if (B.wqkv.p) {
        (void) q8_req_gsize;
        const int qkv_dim = q_dim + 2 * kv_dim;
        if (xq_is_half) lin_half(B.wqkv, xn_, qkv_, n, xq_in);
        else lin(B.wqkv, xn_, qkv_, n, xq_in);
        if (xq_is_half) lin_half(B.wgate, xn_, gate_, n, xq_in);
        else lin(B.wgate, xn_, gate_, n, xq_in);
        if (n == 1) {
            q_in = qkv_;
            k_in = qkv_ + q_dim;
            v_out = qkv_ + q_dim + kv_dim;
        } else {
            const size_t pitch = (size_t) qkv_dim * sizeof(float);
            const size_t q_bytes = (size_t) q_dim * sizeof(float);
            const size_t kv_bytes = (size_t) kv_dim * sizeof(float);
            ck(cudaMemcpy2DAsync(qraw_, q_bytes, qkv_, pitch, q_bytes, (size_t) n, cudaMemcpyDeviceToDevice, cs(st_)),
               "muse_glimmer qkv split q");
            ck(cudaMemcpy2DAsync(kraw_, kv_bytes, qkv_ + q_dim, pitch, kv_bytes, (size_t) n, cudaMemcpyDeviceToDevice,
                                 cs(st_)),
               "muse_glimmer qkv split k");
            ck(cudaMemcpy2DAsync(v_, kv_bytes, qkv_ + q_dim + kv_dim, pitch, kv_bytes, (size_t) n,
                                 cudaMemcpyDeviceToDevice, cs(st_)),
               "muse_glimmer qkv split v");
            q_in = qraw_;
            k_in = kraw_;
            v_out = v_;
        }
        return;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (q8_req_gsize > 0 && !recording_ && !opt_.dump && !draft_graph_rec_ &&
        !(in_step_ && cuda_step_r64_active() && n <= cuda_step_r64_cap()) &&
        dense_tc_ != nullptr) {
        const bool qg_done = dense_tc_->mul_pair_q8_requant_prepared_act(
            (int) B.wq.type, B.wq.p, B.wq.scale, q_dim,
            (int) B.wgate.type, B.wgate.p, B.wgate.scale, q_dim,
            n_embd_, qraw_, gate_, n, q8_req_gsize, st_);
        if (qg_done) {
            const bool kv_done = attn_kv_matches_q8_req_grp(B, n, q8_req_gsize) &&
                dense_tc_->mul_pair_q8_requant_prepared_act(
                    (int) B.wk.type, B.wk.p, B.wk.scale, kv_dim,
                    (int) B.wv.type, B.wv.p, B.wv.scale, kv_dim,
                    n_embd_, kraw_, v_, n, q8_req_gsize, st_);
            if (!kv_done) {
                lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_in, xq_is_half);
            }
            q_in = qraw_;
            k_in = kraw_;
            v_out = v_;
            return;
        }
    }
    const bool step_wide_nv4_qkv =
        in_step_ && ((cuda_step_r64_active() && n <= cuda_step_r64_cap()) || (ro_step_verify_ && n <= 64));
    const bool nv4_r64_qkv =
        step_wide_nv4_qkv &&
        B.wq.p != nullptr && B.wgate.p != nullptr && B.wk.p != nullptr && B.wv.p != nullptr &&
        B.wq.type == kTypeNVFP4 && B.wgate.type == kTypeNVFP4 &&
        B.wk.type == kTypeNVFP4 && B.wv.type == kTypeNVFP4 &&
        wide_mmvq::nvfp4_ro_step_wide_eligible(
            (int) B.wq.type, n_embd_, n, opt_.dump, wide_mmvq::enabled(), wide_mmvq::device_supported(),
            nvfp4_prefill::takes((int) B.wq.type, n_embd_, q_dim, n) ||
                nvfp4_prefill::takes((int) B.wk.type, n_embd_, kv_dim, n),
            ((reinterpret_cast<uintptr_t>(B.wq.p) | reinterpret_cast<uintptr_t>(B.wgate.p) |
              reinterpret_cast<uintptr_t>(B.wk.p) | reinterpret_cast<uintptr_t>(B.wv.p)) & 3u) == 0u,
            q8_ != nullptr && (size_t) n * kernels::native_q8_1_bytes(n_embd_) <= q8_bytes_);
    if (!opt_.dump && n >= 2 && (n < kStageRows || nv4_r64_qkv) &&
        ((xq_in != nullptr && !xq_is_half) || nv4_r64_qkv) &&
        wide_mmvq::enabled() && wide_mmvq::fast_wide_explicit_enabled()) {
        const void* many_xq = (!xq_is_half) ? xq_in : nullptr;
        if (many_xq == nullptr && nv4_r64_qkv && wide_mmvq::device_supported()) {
            materialize_deferred_xn(xn_, n);
            kernels::native_quantize_q8_1(xn_, q8_, n_embd_ * n, 1, st_);
            many_xq = q8_;
        }
        auto ok_seg = [](const Dev& d) {
            return d.p != nullptr;
        };
        if (many_xq != nullptr && ok_seg(B.wq) && ok_seg(B.wgate) && ok_seg(B.wk) && ok_seg(B.wv) &&
            B.wq.type == B.wgate.type && B.wq.type == B.wk.type && B.wq.type == B.wv.type) {
            const wide_mmvq::ManySeg segs[4] = {
                {B.wq.p, qraw_, q_dim, B.wq.scale},
                {B.wgate.p, gate_, q_dim, B.wgate.scale},
                {B.wk.p, kraw_, kv_dim, B.wk.scale},
                {B.wv.p, v_, kv_dim, B.wv.scale},
            };
            if (wide_mmvq::run_many((int) B.wq.type, segs, 4, many_xq, n_embd_, n, st_)) {
                q_in = qraw_;
                k_in = kraw_;
                v_out = v_;
                return;
            }
        }
        bool qg_done = false;
        if (many_xq != nullptr && ok_seg(B.wq) && ok_seg(B.wgate) && B.wq.type == B.wgate.type) {
            const wide_mmvq::ManySeg segs[2] = {
                {B.wq.p, qraw_, q_dim, B.wq.scale},
                {B.wgate.p, gate_, q_dim, B.wgate.scale},
            };
            qg_done = wide_mmvq::run_many((int) B.wq.type, segs, 2, many_xq, n_embd_, n, st_);
        }
        if (!qg_done) {
            if (many_xq == q8_) many_xq = nullptr;
            lin_pair(B.wq, B.wgate, xn_, qraw_, gate_, n, xq_in, xq_is_half);
        }
        bool kv_done = false;
        if (many_xq != nullptr && ok_seg(B.wk) && ok_seg(B.wv) && B.wk.type == B.wv.type) {
            const wide_mmvq::ManySeg segs[2] = {
                {B.wk.p, kraw_, kv_dim, B.wk.scale},
                {B.wv.p, v_, kv_dim, B.wv.scale},
            };
            kv_done = wide_mmvq::run_many((int) B.wk.type, segs, 2, many_xq, n_embd_, n, st_);
        }
        if (!kv_done) lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_in, xq_is_half);
        q_in = qraw_;
        k_in = kraw_;
        v_out = v_;
        return;
    }
#elif defined(STRATA_GPU_METAL)
    (void) q8_req_gsize;
    if (!opt_.dump && opt_.metal_optimize && n >= 1 && n <= poly::metal_dense_a10_q4k_n16_max_rows_now() &&
        poly::metal_planar_q4k_n16_registry_active()) {
        auto ok_n16 = [&](const Dev& d) {
            return d.p != nullptr && d.scale == 1.0f && (int) d.type == 12 &&
                   d.n_in == n_embd_ &&
                   poly::metal_planar_pack_query(d.p) == poly::PlanarPackFormat::Q4_K_N16;
        };
        if (ok_n16(B.wq) && ok_n16(B.wgate) && ok_n16(B.wk) && ok_n16(B.wv) &&
            B.wq.n_out == q_dim && B.wgate.n_out == q_dim &&
            B.wk.n_out == kv_dim && B.wv.n_out == kv_dim) {
            const void* ws[4] = {B.wq.p, B.wgate.p, B.wk.p, B.wv.p};
            float* ys[4] = {qraw_, gate_, kraw_, v_};
            const int n_outs[4] = {q_dim, q_dim, kv_dim, kv_dim};
            const void* xh = (xq_is_half && xq_in != nullptr)
                                 ? xq_in
                                 : prepare_a10_half_x(xn_, n_embd_, n);
            if (xh != nullptr &&
                poly::metal_dense_a10_q4k_n16_mul_many_f16(ws, xh, ys, n_outs, 4, n_embd_, n, 1.0f, st_)) {
                q_in = qraw_;
                k_in = kraw_;
                v_out = v_;
                return;
            }
        }
    }
    if (!opt_.dump && opt_.metal_optimize &&
        metal_detail::is_apple10_verified_tier(metal_detail::hw_topo()) &&
        poly::metal_dense_a10_enabled() && poly::metal_dense_a10_q4k_hoist_enabled() &&
        n >= 2 && n <= (poly::metal_dense_a10_q4k_wide_enabled() ? 64 : 16)) {
        auto ok_q4k = [&](const Dev& d) {
            return d.p != nullptr && d.scale == 1.0f &&
                   (int) d.type == 12 && d.n_in == n_embd_ &&
                   (!poly::metal_planar_q4k_n16_registry_active() ||
                    poly::metal_planar_pack_query(d.p) != poly::PlanarPackFormat::Q4_K_N16);
        };
        if (ok_q4k(B.wq) && ok_q4k(B.wgate) && ok_q4k(B.wk) && ok_q4k(B.wv) &&
            B.wq.n_out == q_dim && B.wgate.n_out == q_dim &&
            B.wk.n_out == kv_dim && B.wv.n_out == kv_dim) {
            const void* ws[4] = {B.wq.p, B.wgate.p, B.wk.p, B.wv.p};
            float* ys[4] = {qraw_, gate_, kraw_, v_};
            const int n_outs[4] = {q_dim, q_dim, kv_dim, kv_dim};
            if (poly::metal_dense_a10_many_fits(12, n_embd_, n_outs, 4, n)) {
                const void* xh = (xq_is_half && xq_in != nullptr)
                                     ? xq_in
                                     : prepare_a10_half_x(xn_, n_embd_, n);
                if (xh != nullptr &&
                    poly::metal_dense_a10_mul_many_f16(12, ws, xh, ys, n_outs, 4, n_embd_, n, st_)) {
                    q_in = qraw_;
                    k_in = kraw_;
                    v_out = v_;
                    return;
                }
            }
        }
    }
#else
    (void) q8_req_gsize;
#endif
    {
        SameX same(*this);
        lin_pair(B.wq, B.wgate, xn_, qraw_, gate_, n, xq_in, xq_is_half);
        lin_pair(B.wk, B.wv, xn_, kraw_, v_, n, xq_in, xq_is_half);
    }
    q_in = qraw_;
    k_in = kraw_;
    v_out = v_;
}

void MuseGlimmer::project_wo(const Block& B, int n) {
    if (nvfp4_dense_on_ && B.nv4_wo.valid()) {
        nvfp4_ctx_.matmul(B.nv4_wo, att_, ao_, n, st_);
        return;
    }
#if defined(STRATA_POLY_NVFP4_ADA) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (nvfp4_ada_dense_active() && B.wo.p && B.wo.type == kTypeNVFP4) {
        const int q_dim = n_head_ * head_dim_;
        const size_t ff_bytes = (size_t) buf_rows_ * (size_t) n_ff_ * sizeof(float);
        if (can_use_nvfp4_ada_scratch(n, q_dim) &&
            nvfp4_ada::dense_gemm_f32(B.wo.p, B.wo.scale, att_, ao_, n, n_embd_, q_dim, st_, g_, ff_bytes)) {
            return;
        }
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const bool step_wide_nv4_wo =
        in_step_ && ((cuda_step_r64_active() && n <= cuda_step_r64_cap()) || (ro_step_verify_ && n <= 64));
    const bool wo_r64_nv4 =
        step_wide_nv4_wo && B.wo.p != nullptr &&
        wide_mmvq::nvfp4_ro_step_wide_eligible(
            (int) B.wo.type, B.wo.n_in, n, opt_.dump, wide_mmvq::enabled(), wide_mmvq::device_supported(),
            nvfp4_prefill::takes((int) B.wo.type, B.wo.n_in, B.wo.n_out, n),
            (reinterpret_cast<uintptr_t>(B.wo.p) & 3u) == 0u,
            q8_ != nullptr && (size_t) n * kernels::native_q8_1_bytes(B.wo.n_in) <= q8_bytes_);
    if (!opt_.dump && n >= 2 && (n < kStageRows || wo_r64_nv4) &&
        B.wo.p != nullptr && B.wo.type == kTypeNVFP4 && B.wo.scale != 1.0f &&
        (reinterpret_cast<uintptr_t>(B.wo.p) & 3u) == 0u &&
        wide_mmvq::enabled() && wide_mmvq::device_supported() &&
        B.wo.n_in > 0 && (B.wo.n_in % 256) == 0 &&
        (int64_t) B.wo.n_in * (int64_t) n <= (int64_t) INT32_MAX &&
        !(dense_tc_ && !recording_ && !draft_graph_rec_ && !step_wide_nv4_wo &&
          dense_tc_->supported((int) B.wo.type, B.wo.n_in, B.wo.n_out, n)) &&
        !nvfp4_prefill::takes((int) B.wo.type, B.wo.n_in, B.wo.n_out, n) &&
        q8_ != nullptr && (size_t) n * kernels::native_q8_1_bytes(B.wo.n_in) <= q8_bytes_) {
        kernels::native_quantize_q8_1(att_, q8_, B.wo.n_in * n, 1, st_);
        if (wide_mmvq::run((int) B.wo.type, B.wo.p, q8_, ao_, B.wo.n_in, B.wo.n_out, n, st_, true, B.wo.scale)) {
            return;
        }
    }
#endif
    lin(B.wo, att_, ao_, n);
}

void MuseGlimmer::project_ffn(const Block& B, int n, const void* ffn_xq, bool ffn_half, int ffn_q8_g) {
    if (nvfp4_dense_on_ && B.nv4_ffn_down.valid()) {
        (void) ffn_xq;
        (void) ffn_half;
        (void) ffn_q8_g;
        if (B.nv4_gate_up.valid() && nv4_gu_buf_ != nullptr) {
            if (B.nv4_gate_up.pair_n > 0) {
                nvfp4_ctx_.ffn_paired_decode(B.nv4_gate_up, B.nv4_ffn_down, xn_, nv4_gu_buf_, fo_, h_, n, n_ff_, st_);
            } else {
                nvfp4_ctx_.matmul(B.nv4_gate_up, xn_, nv4_gu_buf_, n, st_);
                nvfp4_ctx_.swiglu_down(B.nv4_ffn_down, nv4_gu_buf_, fo_, h_, n, n_ff_, st_);
            }
            return;
        }
        nvfp4_ctx_.matmul(B.nv4_ffn_gate, xn_, g_, n, st_);
        nvfp4_ctx_.matmul(B.nv4_ffn_up, xn_, u_, n, st_);
        swiglu_clamp(g_, u_, h_, n * n_ff_, INFINITY, st_);
        nvfp4_ctx_.matmul(B.nv4_ffn_down, h_, fo_, n, st_);
        return;
    }
#if defined(STRATA_POLY_NVFP4_ADA) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (nvfp4_ada_dense_active() && g_ != nullptr && u_ != nullptr && h_ != nullptr) {
        auto is_ada_ffn = [&](const Dev& d, int expect_in) noexcept {
            return d.p != nullptr && d.type == kTypeNVFP4 && d.n_in == expect_in && d.n_out > 0;
        };
        const bool gate_nv4 = is_ada_ffn(B.ffn_gate, n_embd_);
        const bool up_nv4 = is_ada_ffn(B.ffn_up, n_embd_);
        const bool down_nv4 = is_ada_ffn(B.ffn_down, n_ff_);
        const size_t ff_bytes =
            (buf_rows_ > 0 && n_ff_ > 0) ? ((size_t) buf_rows_ * (size_t) n_ff_ * sizeof(float)) : 0u;
        if ((gate_nv4 || up_nv4) && ((reinterpret_cast<uintptr_t>(h_) & 15u) == 0u) &&
            can_use_nvfp4_ada_scratch(n, n_embd_)) {
            materialize_deferred_xn(xn_, n);
            if (nvfp4_ada::quantize_f32(xn_, nullptr, h_, n_embd_, n_embd_, n, st_)) {
                const bool g_done =
                    gate_nv4 &&
                    nvfp4_ada::dense_gemm_f16(B.ffn_gate.p, B.ffn_gate.scale, h_, g_, n, n_ff_, n_embd_, st_);
                const bool u_done =
                    up_nv4 &&
                    nvfp4_ada::dense_gemm_f16(B.ffn_up.p, B.ffn_up.scale, h_, u_, n, n_ff_, n_embd_, st_);
                if (!g_done) {
                    if (ffn_half) lin_half(B.ffn_gate, xn_, g_, n, ffn_xq);
                    else lin(B.ffn_gate, xn_, g_, n, ffn_xq);
                }
                if (!u_done) {
                    if (ffn_half) lin_half(B.ffn_up, xn_, u_, n, ffn_xq);
                    else lin(B.ffn_up, xn_, u_, n, ffn_xq);
                }
                swiglu_clamp(g_, u_, h_, n * n_ff_, INFINITY, st_);
                if (!(down_nv4 && can_use_nvfp4_ada_scratch(n, n_ff_) &&
                      nvfp4_ada::dense_gemm_f32(B.ffn_down.p, B.ffn_down.scale, h_, fo_, n, n_embd_, n_ff_, st_, g_,
                                                ff_bytes))) {
                    lin(B.ffn_down, h_, fo_, n);
                }
                return;
            }
        } else if (!gate_nv4 && !up_nv4 && down_nv4 && can_use_nvfp4_ada_scratch(n, n_ff_)) {
            materialize_deferred_xn(xn_, n);
            {
                SameX same(*this);
                lin_pair(B.ffn_gate, B.ffn_up, xn_, g_, u_, n, ffn_xq, ffn_half);
            }
            swiglu_clamp(g_, u_, h_, n * n_ff_, INFINITY, st_);
            if (!nvfp4_ada::dense_gemm_f32(B.ffn_down.p, B.ffn_down.scale, h_, fo_, n, n_embd_, n_ff_, st_, g_,
                                           ff_bytes)) {
                lin(B.ffn_down, h_, fo_, n);
            }
            return;
        }
    }
#endif
    dense_ffn_fused(B.ffn_gate, B.ffn_up, B.ffn_down, xn_, ffn_xq, ffn_half, fo_, n, /*gelu=*/false, INFINITY,
                    ffn_q8_g);
}

void MuseGlimmer::store(const float* x, const Block& B, int64_t pos, int n, bool value) {
    const int width = n_kv_ * head_dim_;
#if defined(STRATA_POLY_HAS_KV_COW) && STRATA_POLY_MUSE_CUDA_KERNELS
    const int64_t pfx_len = (!B.swa && !nvfp4_kv()) ? seq_kv_cow_pfx_len(bound_) : 0;
#else
    constexpr int64_t pfx_len = 0;
#endif
    if (swa_q8()) {
        int8_t* codes = value ? B.v_codes : B.k_codes;
        uint16_t* scales = value ? B.v_scales : B.k_scales;
        if (recording_) {
#if defined(STRATA_POLY_HAS_KV_COW) && STRATA_POLY_MUSE_CUDA_KERNELS
            if (pfx_len > 0) return store_q8_at_pfx(x, codes, scales, width, at_, n, 0, pfx_len, st_);
#endif
            return store_q8_at(x, codes, scales, width, at_, n, B.swa ? ring_ : 0, st_);
        }
        if (!B.swa) {
            if (pfx_len > 0) {
                if (pos < pfx_len) throw std::logic_error("KV CoW: write inside read-only prefix");
                pos -= pfx_len;
            }
            return store_q8(x, codes, scales, width, pos, n, st_);
        }
        const int at = (int) (pos % ring_), head = std::min(n, ring_ - at);
        store_q8(x, codes, scales, width, at, head, st_);
        if (head < n) store_q8(x + (size_t) head * (size_t) width, codes, scales, width, 0, n - head, st_);
        return;
    }
    uint16_t* cache = value ? B.vals : B.keys;
    if (recording_) {
#if defined(STRATA_POLY_HAS_KV_COW) && STRATA_POLY_MUSE_CUDA_KERNELS
        if (pfx_len > 0) return store_f16_at_pfx(x, cache, width, at_, n, 0, pfx_len, st_);
#endif
        return store_f16_at(x, cache, width, at_, n, B.swa ? ring_ : 0, st_);
    }
    if (!B.swa) {
        if (pfx_len > 0) {
            if (pos < pfx_len) throw std::logic_error("KV CoW: write inside read-only prefix");
            pos -= pfx_len;
        }
        return store_f16(x, cache, width, pos, n, st_);
    }
    const int at = (int) (pos % ring_), head = std::min(n, ring_ - at);
    store_f16(x, cache, width, at, head, st_);
    if (head < n) store_f16(x + (size_t) head * (size_t) width, cache, width, 0, n - head, st_);
}

void MuseGlimmer::store_kv_pair(const float* k_ptr, const float* v_ptr, const Block& B, int64_t pos, int n) {
    if (!B.swa && nvfp4_kv()) {
#if defined(STRATA_POLY_HAS_KV_COW) && STRATA_POLY_MUSE_CUDA_KERNELS
        const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
        if (!recording_ && pfx_len > 0 && pos < pfx_len) {
            throw std::logic_error("KV CoW: write inside read-only prefix");
        }
        if (recording_) {
            q4_kv_store_nvfp4_at(k_ptr, v_ptr, B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, at_, n, 0, st_, pfx_len);
        } else {
            q4_kv_store_nvfp4(k_ptr, v_ptr, B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, pos, n, st_, 0, pfx_len);
        }
#else
        if (recording_) q4_kv_store_nvfp4_at(k_ptr, v_ptr, B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, at_, n, 0, st_);
        else            q4_kv_store_nvfp4(k_ptr, v_ptr, B.k_nvfp4, B.v_nvfp4, n_kv_, head_dim_, pos, n, st_, 0);
#endif
        return;
    }
    store(k_ptr, B, pos, n, false);
    store(v_ptr, B, pos, n, true);
}

void MuseGlimmer::run_single_attn(const Block& B, const float* q_ptr, float* att_ptr, int64_t pos, int n) {
#if defined(STRATA_GPU_METAL)
    const long long* const at = (recording_ || tree16_verify_) ? at_ : nullptr;
    const void* const t16 = tree16_verify_ ? static_cast<const void*>(d_tree16_) : nullptr;
#else
    const long long* const at = recording_ ? at_ : nullptr;
#endif
    if (!B.swa && nvfp4_kv()) {
#if STRATA_POLY_MUSE_CUDA_KERNELS
#if defined(STRATA_POLY_HAS_KV_COW)
        const bool has_live_cow = (seq_kv_cow_pfx_len(bound_) > 0);
#else
        constexpr bool has_live_cow = false;
#endif
        if (muse_nvfp4_d128::enabled() || has_live_cow) {
#if defined(STRATA_POLY_HAS_KV_COW)
            const MuseKv2Seg seg = kv2seg_of(bound_, B);
#else
            const MuseKv2Seg seg{};
#endif
            const uint8_t* const sfx_k = seg.sfx_k ? static_cast<const uint8_t*>(seg.sfx_k) : B.k_nvfp4;
            const uint8_t* const sfx_v = seg.sfx_v ? static_cast<const uint8_t*>(seg.sfx_v) : B.v_nvfp4;
            const uint8_t* const pfx_k = static_cast<const uint8_t*>(seg.pfx_k);
            const uint8_t* const pfx_v = static_cast<const uint8_t*>(seg.pfx_v);
            const int64_t pfx_len = seg.pfx_len;
            if (!at && n >= 16 &&
                muse_nvfp4_d128::fattn_2seg(q_ptr, pfx_k, pfx_v, sfx_k, sfx_v, pfx_len, pos, n, score_, score_n_,
                                            att_ptr, head_dim_, n_head_, n_kv_, attn_scale_, st_)) {
                return;
            }
            if (muse_nvfp4_d128::fdec_2seg(q_ptr, pfx_k, pfx_v, sfx_k, sfx_v, pfx_len, pos, n, score_, score_n_,
                                           att_ptr, head_dim_, n_head_, n_kv_, attn_scale_, at, at ? room(n) : 0,
                                           st_)) {
                return;
            }
            if (pfx_len > 0) {
                throw std::logic_error("KV CoW: NVFP4 2-segment attention kernel unavailable");
            }
        }
#endif
#if defined(STRATA_GPU_METAL)
        if (t16 != nullptr) {
            const int sized = !at ? 0 : room(n);
            if (!try_attend_128_nvfp4_mpp(q_ptr, pos, n, att_ptr, head_dim_, n_head_, n_kv_, attn_scale_, st_, at,
                                          sized, B.k_nvfp4, B.v_nvfp4, t16)) {
                throw std::runtime_error("MuseGlimmer: Tree16 NVFP4 MPP attention failed");
            }
            return;
        }
        const bool allow_batch_gt16 =
            opt_.metal_optimize &&
            head_dim_ == 128 &&
            !metal_detail::metal_force_m3_enabled() &&
            metal_detail::metal_autotune_enabled() &&
            metal_detail::is_apple10_verified_tier(metal_detail::hw_topo()) &&
            metal_flash128_gqa_dkv_flag_on();
        const bool use_batch_attn = (n >= (allow_batch_gt16 ? 17 : kStageRows)) && !at;
        if (use_batch_attn) {
            if (!try_attend_batch_128_nvfp4(q_ptr, B.k_nvfp4, B.v_nvfp4, pos, n, score_, score_n_, awork_, att_ptr,
                                            head_dim_, n_head_, n_kv_, attn_scale_, st_)) {
                q4_attend_nvfp4(q_ptr, B.k_nvfp4, B.v_nvfp4, pos, n, att_ptr, score_, score_n_, head_dim_, n_head_,
                                n_kv_, attn_scale_, st_, false, nullptr, 0, 0, nullptr);
            }
        } else {
            const int sized = !at ? 0 : room(n);
            if (!try_attend_128_nvfp4_mpp(q_ptr, pos, n, att_ptr, head_dim_, n_head_, n_kv_, attn_scale_, st_, at,
                                          sized, B.k_nvfp4, B.v_nvfp4)) {
                q4_attend_nvfp4(q_ptr, B.k_nvfp4, B.v_nvfp4, pos, n, att_ptr, score_, score_n_, head_dim_, n_head_,
                                n_kv_, attn_scale_, st_, false, at, sized, 0, nullptr);
            }
        }
#else
        if (n >= kStageRows && !at) {
#if !defined(STRATA_GPU_SYCL)
            if (!fattn_nvfp4(q_ptr, B.k_nvfp4, B.v_nvfp4, pos, n, att_ptr, head_dim_, n_head_, n_kv_, attn_scale_,
                             score_, score_n_, st_)) {
                q4_attend_nvfp4(q_ptr, B.k_nvfp4, B.v_nvfp4, pos, n, att_ptr, score_, score_n_, head_dim_, n_head_,
                                n_kv_, attn_scale_, st_, false, nullptr, 0, 0, nullptr);
            }
#else
            q4_attend_nvfp4(q_ptr, B.k_nvfp4, B.v_nvfp4, pos, n, att_ptr, score_, score_n_, head_dim_, n_head_, n_kv_,
                            attn_scale_, st_, false, nullptr, 0, 0, nullptr);
#endif
        } else {
            const int sized = !at ? 0 : room(n);
#if !defined(STRATA_GPU_SYCL)
            if (!fdec_nvfp4(q_ptr, B.k_nvfp4, B.v_nvfp4, pos, n, at, sized, att_ptr, head_dim_, n_head_, n_kv_,
                            attn_scale_, score_, score_n_, st_)) {
                q4_attend_nvfp4(q_ptr, B.k_nvfp4, B.v_nvfp4, pos, n, att_ptr, score_, score_n_, head_dim_, n_head_,
                                n_kv_, attn_scale_, st_, false, at, sized, 0, nullptr);
            }
#else
            q4_attend_nvfp4(q_ptr, B.k_nvfp4, B.v_nvfp4, pos, n, att_ptr, score_, score_n_, head_dim_, n_head_, n_kv_,
                            attn_scale_, st_, false, at, sized, 0, nullptr);
#endif
        }
#endif
        return;
    }
    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const bool is_q8 = swa_q8();
#if STRATA_POLY_MUSE_CUDA_KERNELS
#if defined(STRATA_POLY_HAS_KV_COW)
    const MuseKv2Seg seg = !B.swa ? kv2seg_of(bound_, B) : MuseKv2Seg{};
    if (!B.swa && seg.pfx_len > 0) {
        if (!recording_ && n > 16 && attn_flash128_v2::mode() > 0) {
            flash128_v2_dirty_ = true;
            const size_t kv_rs = (size_t) n_kv_ * (size_t) head_dim_;
            const size_t kv_ss = kv_rs >> 5;
            if (attn_flash128_v2::try_launch_2seg(
                    q_ptr, is_q8 ? nullptr : static_cast<const uint16_t*>(seg.sfx_k),
                    is_q8 ? nullptr : static_cast<const uint16_t*>(seg.sfx_v), att_ptr, n, n_head_, n_kv_, pos,
                    attn_scale_, /*window=*/0, /*ring=*/0, /*sinks=*/nullptr, /*softcap=*/0.0f,
                    is_q8 ? static_cast<const int8_t*>(seg.sfx_k) : nullptr, is_q8 ? seg.sfx_ks : nullptr, kv_rs,
                    kv_ss, is_q8 ? static_cast<const int8_t*>(seg.sfx_v) : nullptr, is_q8 ? seg.sfx_vs : nullptr,
                    kv_rs, kv_ss, is_q8 ? nullptr : static_cast<const uint16_t*>(seg.pfx_k),
                    is_q8 ? nullptr : static_cast<const uint16_t*>(seg.pfx_v),
                    is_q8 ? static_cast<const int8_t*>(seg.pfx_k) : nullptr, is_q8 ? seg.pfx_ks : nullptr,
                    is_q8 ? static_cast<const int8_t*>(seg.pfx_v) : nullptr, is_q8 ? seg.pfx_vs : nullptr,
                    seg.pfx_len, st_)) {
                return;
            }
        }
        const int sized = at ? room(n) : 0;
        const bool ok = attend_g16_2seg(
            q_ptr, is_q8 ? nullptr : static_cast<const uint16_t*>(seg.pfx_k),
            is_q8 ? nullptr : static_cast<const uint16_t*>(seg.pfx_v),
            is_q8 ? nullptr : static_cast<const uint16_t*>(seg.sfx_k),
            is_q8 ? nullptr : static_cast<const uint16_t*>(seg.sfx_v),
            is_q8 ? static_cast<const int8_t*>(seg.pfx_k) : nullptr, is_q8 ? seg.pfx_ks : nullptr,
            is_q8 ? static_cast<const int8_t*>(seg.pfx_v) : nullptr, is_q8 ? seg.pfx_vs : nullptr,
            is_q8 ? static_cast<const int8_t*>(seg.sfx_k) : nullptr, is_q8 ? seg.sfx_ks : nullptr,
            is_q8 ? static_cast<const int8_t*>(seg.sfx_v) : nullptr, is_q8 ? seg.sfx_vs : nullptr,
            is_q8, seg.pfx_len, pos, n, score_, score_n_, att_ptr, head_dim_, n_head_, n_kv_, attn_scale_, 0, 0, at,
            sized, st_);
        if (!ok) throw std::logic_error("KV CoW: 2-segment attention kernel unavailable");
        return;
    }
#endif
    if (!at && !B.swa && attn_flash128_v2::mode() > 0 && n >= 16 && n < kStageRows && pos >= 4096) {
        if (!recording_) flash128_v2_dirty_ = true;
        const size_t kv_rs = (size_t) n_kv_ * (size_t) head_dim_;
        const size_t kv_ss = kv_rs >> 5;
        if (attn_flash128_v2::try_launch(
                q_ptr, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, att_ptr, n, n_head_, n_kv_, pos,
                attn_scale_, /*window=*/0, /*ring=*/0, /*sinks=*/nullptr, /*softcap=*/0.0f,
                is_q8 ? B.k_codes : nullptr, is_q8 ? B.k_scales : nullptr, kv_rs, kv_ss,
                is_q8 ? B.v_codes : nullptr, is_q8 ? B.v_scales : nullptr, kv_rs, kv_ss, st_)) {
            return;
        }
    }
#endif
    const Kvq8 kq = is_q8 ? Kvq8{B.k_codes, B.k_scales} : Kvq8{};
    const Kvq8 vq = is_q8 ? Kvq8{B.v_codes, B.v_scales} : Kvq8{};
#if defined(STRATA_GPU_METAL)
    if (t16 != nullptr) {
        const int sized = !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n);
        if (!try_attend_128_q8_mpp(q_ptr, pos, n, att_ptr, head_dim_, n_head_, n_kv_, attn_scale_, st_,
                                   window, ring, false, at, sized, kq, vq, nullptr, nullptr, t16)) {
            throw std::runtime_error("MuseGlimmer: Tree16 Q8_0 MPP attention failed");
        }
        return;
    }
    const bool allow_batch_gt16 =
        opt_.metal_optimize &&
        head_dim_ == 128 &&
        !metal_detail::metal_force_m3_enabled() &&
        metal_detail::metal_autotune_enabled() &&
        metal_detail::is_apple10_verified_tier(metal_detail::hw_topo()) &&
        metal_flash128_gqa_dkv_flag_on();
    const bool use_batch_attn = (n >= (allow_batch_gt16 ? 17 : kStageRows)) && !at;
#else
    const bool use_batch_attn = (n >= kStageRows && !at);
#endif
    if (use_batch_attn) {
        uint16_t* kw = is_q8 ? (uint16_t*) q8w_ : nullptr;
        uint16_t* vw = (is_q8 && kw != nullptr) ? (kw + work_halves_) : nullptr;
        attend_batch(blas_, q_ptr, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, score_n_,
                     awork_, att_ptr, head_dim_, n_head_, n_kv_, attn_scale_, st_, window, ring, false, kq, vq, kw, vw,
                     is_q8 ? work_halves_ : 0);
    } else {
        const int sized = !at ? 0 : B.swa ? std::min(window_ + n - 1, opt_.max_context) : room(n);
        attend(q_ptr, is_q8 ? nullptr : B.keys, is_q8 ? nullptr : B.vals, pos, n, score_, chunk_, att_ptr, head_dim_,
               n_head_, n_kv_, attn_scale_, st_, window, ring, false, at, sized, score_n_, kq, vq, nullptr, score_n_);
    }
}

void MuseGlimmer::attn(Block& B, int64_t pos, int n, const void* xq_in, bool xq_is_half, int q8_req_gsize) {
    if (rows_of_) return attn_rows(B, n, xq_in, xq_is_half, q8_req_gsize);
    const int q_dim = n_head_ * head_dim_;
    const float *q_in = nullptr, *k_in = nullptr, *v_out = nullptr;
    project_qkv_gate(B, n, q_in, k_in, v_out, xq_in, xq_is_half, q8_req_gsize);

    // SWA layers: QK-norm + adjacent-pair NORM RoPE (rot = -n_rot_). Global layers: QK-norm + NoPE (rot = 0).
    const int rot = B.swa ? -n_rot_ : 0;
    const float* const freq = B.swa ? fp(B.rope_freqs) : nullptr;
#if defined(STRATA_GPU_METAL)
    const long long* const at = (recording_ || tree16_verify_) ? at_ : nullptr;
    if (B.swa && tree16_verify_ && at != nullptr) {
        head_norm_rope_rows(q_in, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, rot, theta_scale_, n, rms_eps_, st_,
                            1, at + 1);
        head_norm_rope_rows(k_in, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, rot, theta_scale_, n, rms_eps_, st_,
                            1, at + 1);
    } else
#else
    const long long* const at = recording_ ? at_ : nullptr;
#endif
    {
        const long long* const rot_at = at ? at + 1 : nullptr;
        head_norm_rope(q_in, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, rot, theta_scale_, pos, n, rms_eps_, st_,
                       freq, nullptr, 1, rot_at);
        head_norm_rope(k_in, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, rot, theta_scale_, pos, n, rms_eps_, st_,
                       freq, nullptr, 1, rot_at);
    }

#if defined(STRATA_GPU_METAL)
    if (!B.swa && seq_kv_cow_pfx_len(bound_) > 0) {
        const int64_t pfx_len = seq_kv_cow_pfx_len(bound_);
        if (pos < pfx_len) {
            throw std::logic_error("MuseGlimmer::attn: pos < kv_cow_pfx_len (unmaterialized prefix)");
        }
        MuseSlotKvDesc slot{};
        slot.seq_id = bound_;
        slot.row_off = 0;
        slot.n_tokens = n;
        slot.pos0 = pos;
        slot.pfx_len = pfx_len;
        MuseKvFmt fmt = MuseKvFmt::Fp16;
        if (nvfp4_kv()) {
            fmt = MuseKvFmt::Nvfp4;
            const auto kk = kv_cow_buf_view(bound_, B.k_buf_idx);
            const auto vv = kv_cow_buf_view(bound_, B.v_buf_idx);
            slot.pfx_k = kk.pfx; slot.sfx_k = kk.sfx;
            slot.pfx_v = vv.pfx; slot.sfx_v = vv.sfx;
        } else if (q8()) {
            fmt = MuseKvFmt::Q8_0;
            const auto kc = kv_cow_buf_view(bound_, B.k_buf_idx);
            const auto ks = kv_cow_buf_view(bound_, B.ks_buf_idx);
            const auto vc = kv_cow_buf_view(bound_, B.v_buf_idx);
            const auto vs = kv_cow_buf_view(bound_, B.vs_buf_idx);
            slot.pfx_k = kc.pfx; slot.sfx_k = kc.sfx;
            slot.pfx_ks = ks.pfx; slot.sfx_ks = ks.sfx;
            slot.pfx_v = vc.pfx; slot.sfx_v = vc.sfx;
            slot.pfx_vs = vs.pfx; slot.sfx_vs = vs.sfx;
        } else {
            fmt = MuseKvFmt::Fp16;
            const auto kk = kv_cow_buf_view(bound_, B.k_buf_idx);
            const auto vv = kv_cow_buf_view(bound_, B.v_buf_idx);
            slot.pfx_k = kk.pfx; slot.sfx_k = kk.sfx;
            slot.pfx_v = vv.pfx; slot.sfx_v = vv.sfx;
        }
        if (!poly::metal_muse_batch_store_and_attend(q_, k_, v_out, att_, &slot, 1, n, fmt,
                                                     n_head_, n_kv_, head_dim_, attn_scale_, 0, 0, st_)) {
            throw std::runtime_error("MuseGlimmer::attn: Metal 2-segment CoW attention dispatch failed");
        }
        mul_sigmoid(att_, gate_, q_dim, n, q_dim, /*one_gate=*/false, st_);
        project_wo(B, n);
        return;
    }
#endif

    store_kv_pair(k_, v_out, B, pos, n);
    run_single_attn(B, q_, att_, pos, n);

    mul_sigmoid(att_, gate_, q_dim, n, q_dim, /*one_gate=*/false, st_);
    project_wo(B, n);
}

void MuseGlimmer::attn_rows(Block& B, int n, const void* xq_in, bool xq_is_half, int q8_req_gsize) {
    const int q_dim = n_head_ * head_dim_;
    const size_t hq = (size_t) q_dim;
    const size_t kv = (size_t) n_kv_ * (size_t) head_dim_;
    const float *q_in = nullptr, *k_in = nullptr, *v_out = nullptr;
    project_qkv_gate(B, n, q_in, k_in, v_out, xq_in, xq_is_half, q8_req_gsize);

    bool hoisted_rope = false;
    if (!B.swa) {
        // Global layers are NoPE: QK-norm alone has no per-row position dependence.
        head_norm_rope(q_in, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, 0, 1.f, 0, n, rms_eps_, st_);
        head_norm_rope(k_in, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, 0, 1.f, 0, n, rms_eps_, st_);
        hoisted_rope = true;
    }
#if !defined(STRATA_GPU_SYCL)
    else if (!B.rope_freqs.p) {
        head_norm_rope_rows(q_in, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, -n_rot_, theta_scale_, n, rms_eps_,
                            st_, 1, at_ + 1);
        head_norm_rope_rows(k_in, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, -n_rot_, theta_scale_, n, rms_eps_,
                            st_, 1, at_ + 1);
        hoisted_rope = true;
    }
#endif

    const int window = B.swa ? window_ : 0, ring = B.swa ? ring_ : 0;
    const bool is_nvfp4 = !B.swa && nvfp4_kv();
    const bool is_q8 = swa_q8();
#if defined(STRATA_GPU_METAL)
    bool any_cow = false;
    if (!B.swa) {
        for (int i = 0; i < n; ++i) {
            if (seq_kv_cow_pfx_len(rows_of_[i].seq) > 0) {
                any_cow = true;
                break;
            }
        }
    }
    if (hoisted_rope && (poly::metal_muse_attn_batch_enabled() || (any_cow && kv_cow_on())) &&
        head_dim_ == 128 && n_kv_ > 0 && n_head_ > 0 && (n_head_ % n_kv_) == 0) {
        const MuseKvFmt fmt = is_nvfp4 ? MuseKvFmt::Nvfp4 : (is_q8 ? MuseKvFmt::Q8_0 : MuseKvFmt::Fp16);
        MuseSlotKvDesc stack_slots[64];
        std::vector<MuseSlotKvDesc> heap_slots;
        int n_slots = 0;
        bool ok = true;
        for (int i = 0, m = 1; i < n; i += m) {
            const Row& r = rows_of_[i];
            m = 1;
            while (i + m < n && rows_of_[i + m].seq == r.seq && rows_of_[i + m].pos == r.pos + m) ++m;
            MuseSlotKvDesc s{};
            s.seq_id = r.seq;
            s.row_off = i;
            s.n_tokens = m;
            s.pos0 = r.pos;
            if (!B.swa && B.k_buf_idx != SIZE_MAX) {
                const int64_t plen = seq_kv_cow_pfx_len(r.seq);
                s.pfx_len = plen;
                if (plen > 0 && r.pos < plen) {
                    ok = false;
                    break;
                }
                if (is_nvfp4) {
                    const auto kk = kv_cow_buf_view(r.seq, B.k_buf_idx);
                    const auto vv = kv_cow_buf_view(r.seq, B.v_buf_idx);
                    s.pfx_k = kk.pfx; s.sfx_k = kk.sfx;
                    s.pfx_v = vv.pfx; s.sfx_v = vv.sfx;
                } else if (is_q8) {
                    const auto kc = kv_cow_buf_view(r.seq, B.k_buf_idx);
                    const auto ks = kv_cow_buf_view(r.seq, B.ks_buf_idx);
                    const auto vc = kv_cow_buf_view(r.seq, B.v_buf_idx);
                    const auto vs = kv_cow_buf_view(r.seq, B.vs_buf_idx);
                    s.pfx_k = kc.pfx; s.sfx_k = kc.sfx;
                    s.pfx_ks = ks.pfx; s.sfx_ks = ks.sfx;
                    s.pfx_v = vc.pfx; s.sfx_v = vc.sfx;
                    s.pfx_vs = vs.pfx; s.sfx_vs = vs.sfx;
                } else {
                    const auto kk = kv_cow_buf_view(r.seq, B.k_buf_idx);
                    const auto vv = kv_cow_buf_view(r.seq, B.v_buf_idx);
                    s.pfx_k = kk.pfx; s.sfx_k = kk.sfx;
                    s.pfx_v = vv.pfx; s.sfx_v = vv.sfx;
                }
            } else {
                s.pfx_len = 0;
                if (is_nvfp4) {
                    s.sfx_k = seq_buf(r.seq, B.k_nvfp4);
                    s.sfx_v = seq_buf(r.seq, B.v_nvfp4);
                } else if (is_q8) {
                    s.sfx_k = seq_buf(r.seq, B.k_codes);
                    s.sfx_ks = seq_buf(r.seq, B.k_scales);
                    s.sfx_v = seq_buf(r.seq, B.v_codes);
                    s.sfx_vs = seq_buf(r.seq, B.v_scales);
                } else {
                    s.sfx_k = seq_buf(r.seq, B.keys);
                    s.sfx_v = seq_buf(r.seq, B.vals);
                }
            }
            if (heap_slots.empty() && n_slots < 64) {
                stack_slots[n_slots++] = s;
            } else {
                if (heap_slots.empty()) {
                    heap_slots.assign(stack_slots, stack_slots + n_slots);
                }
                heap_slots.push_back(s);
                ++n_slots;
            }
        }
        if (ok && n_slots > 0) {
            const MuseSlotKvDesc* ptr = heap_slots.empty() ? stack_slots : heap_slots.data();
            bool all_dispatched = true;
            for (int off = 0; off < n_slots; off += 64) {
                const int cnt = std::min(64, n_slots - off);
                if (!poly::metal_muse_batch_store_and_attend(q_, k_, v_out, att_, ptr + off, cnt, n, fmt,
                                                             n_head_, n_kv_, head_dim_, attn_scale_, window, ring,
                                                             st_)) {
                    all_dispatched = false;
                    break;
                }
            }
            if (all_dispatched) {
                mul_sigmoid(att_, gate_, q_dim, n, q_dim, /*one_gate=*/false, st_);
                lin(B.wo, att_, ao_, n);
                return;
            }
        }
        if (any_cow) {
            throw std::runtime_error("MuseGlimmer::attn_rows: Metal 2-segment CoW attention dispatch failed");
        }
    } else if (any_cow) {
        throw std::runtime_error("MuseGlimmer::attn_rows: 2-segment CoW prefix active without Metal CoW path");
    }
#endif
#if STRATA_POLY_MUSE_CUDA_KERNELS
    bool any_nv4_cow = false;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (is_nvfp4) {
        for (int r = 0; r < n; ++r) {
            if (seq_kv_cow_pfx_len(rows_of_[r].seq) > 0) {
                any_nv4_cow = true;
                break;
            }
        }
    }
#endif
    if (is_nvfp4 && (muse_nvfp4_d128::enabled() || any_nv4_cow) && muse_sm80_supported(device_) && hoisted_rope &&
        head_dim_ == 128 && n_head_ == n_kv_ * 16) {
        const bool cascade_on = muse_cascade_attn_enabled();
        struct Nv4RunInfo {
            int seq = 0;
            int start = 0;
            int m = 0;
            int sized = 0;
            const uint8_t* pfx_k = nullptr;
            const uint8_t* pfx_v = nullptr;
            uint8_t* sfx_k = nullptr;
            uint8_t* sfx_v = nullptr;
            int64_t pfx_len = 0;
        };

        auto append_to_nv4_2seg = [&](muse_nvfp4_d128::Seqs2Seg& dst, const Nv4RunInfo& ri) {
            const int k = dst.n++;
            dst.q[k] = q_ + (size_t) ri.start * hq;
            dst.out[k] = att_ + (size_t) ri.start * hq;
            dst.sfx_k[k] = ri.sfx_k;
            dst.sfx_v[k] = ri.sfx_v;
            dst.pfx_k[k] = ri.pfx_k;
            dst.pfx_v[k] = ri.pfx_v;
            dst.pfx_len[k] = static_cast<long long>(ri.pfx_len);
            dst.at[k] = at_ + 2 * ri.start;
            dst.keys[k] = ri.sized;
            dst.tokens[k] = ri.m;
        };

        auto run_nv4_2seg_batch = [&](muse_nvfp4_d128::Seqs2Seg& seqs2) {
            if (seqs2.n <= 0) return;
            if (muse_nvfp4_d128::attend_seqs_2seg_plan(seqs2, score_, score_n_, head_dim_, n_head_, n_kv_)) {
                muse_nvfp4_d128::attend_seqs_2seg(seqs2, head_dim_, n_head_, n_kv_, attn_scale_, st_);
                return;
            }
            for (int k = 0; k < seqs2.n; ++k) {
                bool all_ok = true;
                for (int off = 0; off < seqs2.tokens[k]; off += 16) {
                    const int c = std::min(16, seqs2.tokens[k] - off);
                    if (!muse_nvfp4_d128::fdec_2seg(seqs2.q[k] + (size_t) off * hq, seqs2.pfx_k[k], seqs2.pfx_v[k],
                                                    seqs2.sfx_k[k], seqs2.sfx_v[k], seqs2.pfx_len[k], 0, c, score_,
                                                    score_n_, seqs2.out[k] + (size_t) off * hq, head_dim_, n_head_,
                                                    n_kv_, attn_scale_, seqs2.at[k] + 2 * off, seqs2.keys[k], st_)) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) continue;
                if (seqs2.pfx_len[k] > 0) {
                    throw std::logic_error("KV CoW: NVFP4 2-segment multi-seq fallback unavailable");
                }
                q4_attend_nvfp4(seqs2.q[k], seqs2.sfx_k[k], seqs2.sfx_v[k], 0, seqs2.tokens[k], seqs2.out[k], score_,
                                score_n_, head_dim_, n_head_, n_kv_, attn_scale_, st_, false, seqs2.at[k],
                                seqs2.keys[k], 0, nullptr);
            }
        };

        auto push_nv4_solo = [&](muse_nvfp4_d128::Seqs2Seg& solo, const Nv4RunInfo& ri) {
            if (solo.n == muse_nvfp4_d128::Seqs2Seg::kMax) {
                run_nv4_2seg_batch(solo);
                solo = muse_nvfp4_d128::Seqs2Seg{};
            }
            append_to_nv4_2seg(solo, ri);
        };

        const int outer_max = cascade_on ? muse_nvfp4_d128::CascadeGroup::kMaxRows : RowCaches::kMax;
        for (int c0 = 0; c0 < n;) {
            const int c1 = next_attn_rows_chunk_end(rows_of_, n, c0, outer_max);
            for (int sc0 = c0; sc0 < c1; sc0 += muse_nvfp4_d128::RowsPfx::kMax) {
                const int scn = std::min(muse_nvfp4_d128::RowsPfx::kMax, c1 - sc0);
                muse_nvfp4_d128::RowsPfx rows_pfx;
                for (int r = 0; r < scn; ++r) {
                    const int s = rows_of_[sc0 + r].seq;
#if defined(STRATA_POLY_HAS_KV_COW)
                    const MuseKv2Seg seg = kv2seg_of(s, B);
#else
                    const MuseKv2Seg seg{};
#endif
                    rows_pfx.k[r] = static_cast<uint8_t*>(seg.sfx_k ? seg.sfx_k : seq_buf(s, B.k_nvfp4));
                    rows_pfx.v[r] = static_cast<uint8_t*>(seg.sfx_v ? seg.sfx_v : seq_buf(s, B.v_nvfp4));
                    rows_pfx.pfx_len[r] = static_cast<long long>(seg.pfx_len);
                }
                muse_nvfp4_d128::store_rows_pfx(k_ + (size_t) sc0 * kv, v_out + (size_t) sc0 * kv, rows_pfx, n_kv_,
                                                head_dim_, at_ + 2 * sc0, scn, st_);
            }

            Nv4RunInfo runs_arr[muse_nvfp4_d128::CascadeGroup::kMaxRows];
            int n_runs = 0;
            for (int i = c0, m = 1; i < c1; i += m) {
                const Row& r = rows_of_[i];
                m = 1;
                while (i + m < c1 && rows_of_[i + m].seq == r.seq && rows_of_[i + m].pos == r.pos + m) ++m;
                const int64_t keep = pos_;
                pos_ = r.pos;
                const int sized = room(m);
                pos_ = keep;
                Nv4RunInfo& ri = runs_arr[n_runs++];
                ri.seq = r.seq;
                ri.start = i;
                ri.m = m;
                ri.sized = sized;
#if defined(STRATA_POLY_HAS_KV_COW)
                const MuseKv2Seg seg = kv2seg_of(r.seq, B);
#else
                const MuseKv2Seg seg{};
#endif
                ri.sfx_k = static_cast<uint8_t*>(seg.sfx_k ? seg.sfx_k : seq_buf(r.seq, B.k_nvfp4));
                ri.sfx_v = static_cast<uint8_t*>(seg.sfx_v ? seg.sfx_v : seq_buf(r.seq, B.v_nvfp4));
                ri.pfx_k = static_cast<const uint8_t*>(seg.pfx_k);
                ri.pfx_v = static_cast<const uint8_t*>(seg.pfx_v);
                ri.pfx_len = seg.pfx_len;
            }

            if (cascade_on) {
                muse_nvfp4_d128::Seqs2Seg solo;
                bool consumed[muse_nvfp4_d128::CascadeGroup::kMaxRows] = {};
                for (int a = 0; a < n_runs; ++a) {
                    if (consumed[a]) continue;
                    const Nv4RunInfo& ra = runs_arr[a];
                    if (ra.pfx_k == nullptr || ra.pfx_v == nullptr || ra.pfx_len < 256) {
                        consumed[a] = true;
                        push_nv4_solo(solo, ra);
                        continue;
                    }
                    int grp_runs[muse_nvfp4_d128::CascadeGroup::kMaxRows];
                    int grp_n = 0;
                    int grp_rows = 0;
                    for (int b = a; b < n_runs; ++b) {
                        if (consumed[b]) continue;
                        const Nv4RunInfo& rb = runs_arr[b];
                        if (rb.pfx_k == ra.pfx_k && rb.pfx_v == ra.pfx_v && rb.pfx_len == ra.pfx_len) {
                            grp_runs[grp_n++] = b;
                            grp_rows += rb.m;
                        }
                    }
                    if (grp_rows < 2) {
                        consumed[a] = true;
                        push_nv4_solo(solo, ra);
                        continue;
                    }
                    muse_nvfp4_d128::CascadeGroup grp;
                    grp.pfx_k = ra.pfx_k;
                    grp.pfx_v = ra.pfx_v;
                    grp.pfx_len = ra.pfx_len;
                    for (int j = 0; j < grp_n; ++j) {
                        const Nv4RunInfo& ri = runs_arr[grp_runs[j]];
                        const int s_idx = grp.n_seqs++;
                        grp.seq_row0[s_idx] = grp.n_rows;
                        grp.seq_tokens[s_idx] = ri.m;
                        grp.seq_sfx_sized[s_idx] = std::max(0, ri.sized - (int) ri.pfx_len);
                        grp.sfx_k[s_idx] = ri.sfx_k;
                        grp.sfx_v[s_idx] = ri.sfx_v;
                        grp.at[s_idx] = at_ + 2 * ri.start;
                        for (int t = 0; t < ri.m; ++t) {
                            const int r_idx = grp.n_rows++;
                            grp.q[r_idx] = q_ + (size_t) (ri.start + t) * hq;
                            grp.out[r_idx] = att_ + (size_t) (ri.start + t) * hq;
                        }
                        consumed[grp_runs[j]] = true;
                    }
                    if (muse_nvfp4_d128::cascade_group_plan(grp, score_, score_n_, head_dim_, n_head_, n_kv_)) {
                        muse_nvfp4_d128::cascade_group_run(grp, head_dim_, n_head_, n_kv_, attn_scale_, st_);
                    } else {
                        for (int j = 0; j < grp_n; ++j) push_nv4_solo(solo, runs_arr[grp_runs[j]]);
                    }
                }
                run_nv4_2seg_batch(solo);
            } else {
                muse_nvfp4_d128::Seqs2Seg all_seqs;
                for (int a = 0; a < n_runs; ++a) push_nv4_solo(all_seqs, runs_arr[a]);
                run_nv4_2seg_batch(all_seqs);
            }
            c0 = c1;
        }

        mul_sigmoid(att_, gate_, q_dim, n, q_dim, /*one_gate=*/false, st_);
        project_wo(B, n);
        return;
    }
    bool any_cow = false;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (!B.swa && !is_nvfp4) {
        for (int r = 0; r < n; ++r) {
            if (seq_kv_cow_pfx_len(rows_of_[r].seq) > 0) {
                any_cow = true;
                break;
            }
        }
    }
#endif
    const bool cascade_on = muse_cascade_attn_enabled() && muse_sm80_supported(device_);
    if (!is_nvfp4 && (any_cow || cascade_on) && hoisted_rope && head_dim_ == 128 &&
        n_head_ == n_kv_ * 16) {
        struct RunInfo {
            int seq = 0;
            int start = 0;
            int m = 0;
            int sized = 0;
            MuseKv2Seg seg{};
        };

        auto append_to_2seg = [&](MuseSeqs2Seg& dst, const RunInfo& ri) {
            const int k = dst.n++;
            dst.q[k] = q_ + (size_t) ri.start * hq;
            dst.out[k] = att_ + (size_t) ri.start * hq;
            dst.kc[k] = static_cast<const int8_t*>(ri.seg.sfx_k);
            dst.ks[k] = ri.seg.sfx_ks;
            dst.vc[k] = static_cast<const int8_t*>(ri.seg.sfx_v);
            dst.vs[k] = ri.seg.sfx_vs;
            dst.pfx_kc[k] = static_cast<const int8_t*>(ri.seg.pfx_k);
            dst.pfx_ks[k] = ri.seg.pfx_ks;
            dst.pfx_vc[k] = static_cast<const int8_t*>(ri.seg.pfx_v);
            dst.pfx_vs[k] = ri.seg.pfx_vs;
            dst.pfx_len[k] = (long long) ri.seg.pfx_len;
            dst.at[k] = at_ + 2 * ri.start;
            dst.keys[k] = ri.sized;
            dst.tokens[k] = ri.m;
        };

        auto run_2seg_batch = [&](MuseSeqs2Seg& seqs2) {
            if (seqs2.n <= 0) return;
            if (attend_seqs_g16_2seg_plan(seqs2, score_, score_n_, head_dim_, n_head_, n_kv_, window, ring)) {
                attend_seqs_g16_2seg(seqs2, head_dim_, n_head_, n_kv_, attn_scale_, window, ring, st_);
                return;
            }
            for (int k = 0; k < seqs2.n; ++k) {
                bool ok = true;
                for (int off = 0; off < seqs2.tokens[k]; off += 16) {
                    const int c = std::min(16, seqs2.tokens[k] - off);
                    if (!attend_g16_2seg(
                            seqs2.q[k] + (size_t) off * hq,
                            is_q8 ? nullptr : reinterpret_cast<const uint16_t*>(seqs2.pfx_kc[k]),
                            is_q8 ? nullptr : reinterpret_cast<const uint16_t*>(seqs2.pfx_vc[k]),
                            is_q8 ? nullptr : reinterpret_cast<const uint16_t*>(seqs2.kc[k]),
                            is_q8 ? nullptr : reinterpret_cast<const uint16_t*>(seqs2.vc[k]),
                            is_q8 ? seqs2.pfx_kc[k] : nullptr, is_q8 ? seqs2.pfx_ks[k] : nullptr,
                            is_q8 ? seqs2.pfx_vc[k] : nullptr, is_q8 ? seqs2.pfx_vs[k] : nullptr,
                            is_q8 ? seqs2.kc[k] : nullptr, is_q8 ? seqs2.ks[k] : nullptr,
                            is_q8 ? seqs2.vc[k] : nullptr, is_q8 ? seqs2.vs[k] : nullptr,
                            is_q8, seqs2.pfx_len[k], 0, c, score_, score_n_, seqs2.out[k] + (size_t) off * hq,
                            head_dim_, n_head_, n_kv_, attn_scale_, window, ring, seqs2.at[k] + 2 * off,
                            seqs2.keys[k], st_)) {
                        ok = false;
                        break;
                    }
                }
                if (!ok) {
                    if (seqs2.pfx_len[k] > 0) {
                        throw std::logic_error("KV CoW: 2-segment multi-seq fallback unavailable");
                    }
                    const uint16_t* kch = is_q8 ? nullptr : reinterpret_cast<const uint16_t*>(seqs2.kc[k]);
                    const uint16_t* vch = is_q8 ? nullptr : reinterpret_cast<const uint16_t*>(seqs2.vc[k]);
                    const Kvq8 kq = is_q8 ? Kvq8{seqs2.kc[k], seqs2.ks[k]} : Kvq8{};
                    const Kvq8 vq = is_q8 ? Kvq8{seqs2.vc[k], seqs2.vs[k]} : Kvq8{};
                    attend(seqs2.q[k], kch, vch, 0, seqs2.tokens[k], score_, chunk_, seqs2.out[k], head_dim_, n_head_,
                           n_kv_, attn_scale_, st_, window, ring, false, seqs2.at[k], seqs2.keys[k], score_n_, kq, vq,
                           nullptr, score_n_);
                }
            }
        };

        auto push_2seg_solo = [&](MuseSeqs2Seg& solo, const RunInfo& ri) {
            if (solo.n == MuseSeqs2Seg::kMax) {
                run_2seg_batch(solo);
                solo = MuseSeqs2Seg{};
                solo.f16 = !is_q8;
            }
            append_to_2seg(solo, ri);
        };

        const int outer_max = (!B.swa && cascade_on) ? MuseCascadeGroup::kMaxRows : RowCaches::kMax;
        for (int c0 = 0; c0 < n;) {
            const int c1 = next_attn_rows_chunk_end(rows_of_, n, c0, outer_max);
            for (int sc0 = c0; sc0 < c1; sc0 += RowCaches::kMax) {
                const int scn = std::min(RowCaches::kMax, c1 - sc0);
                if (is_q8) {
                    MuseRowCachesPfx keys, vals;
                    for (int r = 0; r < scn; ++r) {
                        const int s = rows_of_[sc0 + r].seq;
                        const MuseKv2Seg seg = !B.swa ? kv2seg_of(s, B) : MuseKv2Seg{};
                        keys.codes[r] = (int8_t*) (!B.swa && seg.sfx_k ? seg.sfx_k : seq_buf(s, B.k_codes));
                        keys.scales[r] = (!B.swa && seg.sfx_ks ? seg.sfx_ks : (uint16_t*) seq_buf(s, B.k_scales));
                        keys.pfx_len[r] = (long long) seg.pfx_len;
                        vals.codes[r] = (int8_t*) (!B.swa && seg.sfx_v ? seg.sfx_v : seq_buf(s, B.v_codes));
                        vals.scales[r] = (!B.swa && seg.sfx_vs ? seg.sfx_vs : (uint16_t*) seq_buf(s, B.v_scales));
                        vals.pfx_len[r] = (long long) seg.pfx_len;
                    }
                    store_q8_rows_ring_pfx(k_ + (size_t) sc0 * kv, keys, (int) kv, at_ + 2 * sc0, scn, ring, st_);
                    store_q8_rows_ring_pfx(v_out + (size_t) sc0 * kv, vals, (int) kv, at_ + 2 * sc0, scn, ring, st_);
                } else {
                    MuseRowHalvesPfx keys, vals;
                    for (int r = 0; r < scn; ++r) {
                        const int s = rows_of_[sc0 + r].seq;
                        const MuseKv2Seg seg = !B.swa ? kv2seg_of(s, B) : MuseKv2Seg{};
                        keys.rows[r] = (uint16_t*) (!B.swa && seg.sfx_k ? seg.sfx_k : seq_buf(s, B.keys));
                        keys.pfx_len[r] = (long long) seg.pfx_len;
                        vals.rows[r] = (uint16_t*) (!B.swa && seg.sfx_v ? seg.sfx_v : seq_buf(s, B.vals));
                        vals.pfx_len[r] = (long long) seg.pfx_len;
                    }
                    store_f16_rows_ring_pfx(k_ + (size_t) sc0 * kv, keys, (int) kv, at_ + 2 * sc0, scn, ring, st_);
                    store_f16_rows_ring_pfx(v_out + (size_t) sc0 * kv, vals, (int) kv, at_ + 2 * sc0, scn, ring, st_);
                }
            }

            RunInfo runs_arr[MuseCascadeGroup::kMaxRows];
            int n_runs = 0;
            for (int i = c0, m = 1; i < c1; i += m) {
                const Row& r = rows_of_[i];
                m = 1;
                while (i + m < c1 && rows_of_[i + m].seq == r.seq && rows_of_[i + m].pos == r.pos + m) ++m;
                const int64_t keep = pos_;
                pos_ = r.pos;
                const int sized = B.swa ? std::min(window_ + m - 1, opt_.max_context) : room(m);
                pos_ = keep;
                RunInfo& ri = runs_arr[n_runs++];
                ri.seq = r.seq;
                ri.start = i;
                ri.m = m;
                ri.sized = sized;
                if (!B.swa) {
                    ri.seg = kv2seg_of(r.seq, B);
                    if (is_q8) {
                        if (!ri.seg.sfx_k) ri.seg.sfx_k = seq_buf(r.seq, B.k_codes);
                        if (!ri.seg.sfx_ks) ri.seg.sfx_ks = (uint16_t*) seq_buf(r.seq, B.k_scales);
                        if (!ri.seg.sfx_v) ri.seg.sfx_v = seq_buf(r.seq, B.v_codes);
                        if (!ri.seg.sfx_vs) ri.seg.sfx_vs = (uint16_t*) seq_buf(r.seq, B.v_scales);
                    } else {
                        if (!ri.seg.sfx_k) ri.seg.sfx_k = seq_buf(r.seq, B.keys);
                        if (!ri.seg.sfx_v) ri.seg.sfx_v = seq_buf(r.seq, B.vals);
                    }
                } else {
                    if (is_q8) {
                        ri.seg.sfx_k = seq_buf(r.seq, B.k_codes);
                        ri.seg.sfx_ks = (uint16_t*) seq_buf(r.seq, B.k_scales);
                        ri.seg.sfx_v = seq_buf(r.seq, B.v_codes);
                        ri.seg.sfx_vs = (uint16_t*) seq_buf(r.seq, B.v_scales);
                    } else {
                        ri.seg.sfx_k = seq_buf(r.seq, B.keys);
                        ri.seg.sfx_v = seq_buf(r.seq, B.vals);
                    }
                }
            }

            if (!B.swa && cascade_on) {
                MuseSeqs2Seg solo;
                solo.f16 = !is_q8;
                bool consumed[MuseCascadeGroup::kMaxRows] = {};
                for (int a = 0; a < n_runs; ++a) {
                    if (consumed[a]) continue;
                    const RunInfo& ra = runs_arr[a];
                    if (ra.seg.pfx_k == nullptr || ra.seg.pfx_len < 256) {
                        consumed[a] = true;
                        push_2seg_solo(solo, ra);
                        continue;
                    }
                    int grp_runs[MuseCascadeGroup::kMaxRows];
                    int grp_n = 0;
                    int grp_rows = 0;
                    for (int b = a; b < n_runs; ++b) {
                        if (consumed[b]) continue;
                        const RunInfo& rb = runs_arr[b];
                        if (rb.seg.pfx_k == ra.seg.pfx_k && rb.seg.pfx_v == ra.seg.pfx_v &&
                            rb.seg.pfx_ks == ra.seg.pfx_ks && rb.seg.pfx_vs == ra.seg.pfx_vs &&
                            rb.seg.pfx_len == ra.seg.pfx_len) {
                            grp_runs[grp_n++] = b;
                            grp_rows += rb.m;
                        }
                    }
                    if (grp_rows < 2) {
                        consumed[a] = true;
                        push_2seg_solo(solo, ra);
                        continue;
                    }
                    MuseCascadeGroup grp;
                    grp.f16 = !is_q8;
                    grp.pfx_kc = ra.seg.pfx_k;
                    grp.pfx_ks = ra.seg.pfx_ks;
                    grp.pfx_vc = ra.seg.pfx_v;
                    grp.pfx_vs = ra.seg.pfx_vs;
                    grp.pfx_len = ra.seg.pfx_len;
                    for (int j = 0; j < grp_n; ++j) {
                        const RunInfo& ri = runs_arr[grp_runs[j]];
                        const int s_idx = grp.n_seqs++;
                        grp.seq_row0[s_idx] = grp.n_rows;
                        grp.seq_tokens[s_idx] = ri.m;
                        grp.seq_sfx_sized[s_idx] = std::max(0, ri.sized - (int) ri.seg.pfx_len);
                        grp.sfx_kc[s_idx] = ri.seg.sfx_k;
                        grp.sfx_ks[s_idx] = ri.seg.sfx_ks;
                        grp.sfx_vc[s_idx] = ri.seg.sfx_v;
                        grp.sfx_vs[s_idx] = ri.seg.sfx_vs;
                        grp.at[s_idx] = at_ + 2 * ri.start;
                        for (int t = 0; t < ri.m; ++t) {
                            const int r_idx = grp.n_rows++;
                            grp.q[r_idx] = q_ + (size_t) (ri.start + t) * hq;
                            grp.out[r_idx] = att_ + (size_t) (ri.start + t) * hq;
                        }
                        consumed[grp_runs[j]] = true;
                    }
                    if (muse_cascade_group_plan(grp, score_, score_n_, head_dim_, n_head_, n_kv_)) {
                        muse_cascade_group_run(grp, head_dim_, n_head_, n_kv_, attn_scale_, st_);
                    } else {
                        for (int j = 0; j < grp_n; ++j) push_2seg_solo(solo, runs_arr[grp_runs[j]]);
                    }
                }
                run_2seg_batch(solo);
            } else {
                MuseSeqs2Seg all_seqs;
                all_seqs.f16 = !is_q8;
                for (int a = 0; a < n_runs; ++a) push_2seg_solo(all_seqs, runs_arr[a]);
                run_2seg_batch(all_seqs);
            }
            c0 = c1;
        }

        mul_sigmoid(att_, gate_, q_dim, n, q_dim, /*one_gate=*/false, st_);
        project_wo(B, n);
        return;
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!is_nvfp4 && hoisted_rope) {
        struct ChunkPlan {
            int c0 = 0;
            int c1 = 0;
            bool use_g16 = false;
            AttnSeqs seqs{};
        };
        ChunkPlan stack_plans[4];
        std::vector<ChunkPlan> heap_plans;
        int n_plans = 0;
        bool all_chunks_ok = true;
        for (int c0 = 0; c0 < n && all_chunks_ok;) {
            const int c1 = next_attn_rows_chunk_end(rows_of_, n, c0, RowCaches::kMax);
            ChunkPlan cp{};
            cp.c0 = c0;
            cp.c1 = c1;
            cp.seqs.f16 = !is_q8;
            bool all = true;
            for (int i = c0, m = 1; i < c1 && all; i += m) {
                const Row& r = rows_of_[i];
                m = 1;
                while (i + m < c1 && rows_of_[i + m].seq == r.seq && rows_of_[i + m].pos == r.pos + m) ++m;
                const int64_t keep = pos_;
                pos_ = r.pos;
                const int sized = B.swa ? std::min(window_ + m - 1, opt_.max_context) : room(m);
                pos_ = keep;
                const int k = cp.seqs.n++;
                cp.seqs.q[k] = q_ + (size_t) i * hq;
                cp.seqs.out[k] = att_ + (size_t) i * hq;
                if (is_q8) {
                    cp.seqs.kc[k] = (const int8_t*) seq_buf(r.seq, B.k_codes);
                    cp.seqs.ks[k] = (const uint16_t*) seq_buf(r.seq, B.k_scales);
                    cp.seqs.vc[k] = (const int8_t*) seq_buf(r.seq, B.v_codes);
                    cp.seqs.vs[k] = (const uint16_t*) seq_buf(r.seq, B.v_scales);
                } else {
                    cp.seqs.kc[k] = (const int8_t*) seq_buf(r.seq, B.keys);
                    cp.seqs.vc[k] = (const int8_t*) seq_buf(r.seq, B.vals);
                }
                cp.seqs.at[k] = at_ + 2 * i;
                cp.seqs.keys[k] = sized;
                cp.seqs.tokens[k] = m;
                all = cp.seqs.n < AttnSeqs::kMax || i + m >= c1;
            }
            const bool use_g16 =
                all && attend_seqs_g16_plan(cp.seqs, score_, score_n_, chunk_, head_dim_, n_head_, n_kv_, window, ring);
            const bool use_std =
                !use_g16 && all && window == 0 && ring == 0 &&
                attend_seqs_plan(cp.seqs, score_, score_n_, chunk_, head_dim_, n_head_, n_kv_);
            if (use_g16 || use_std) {
                cp.use_g16 = use_g16;
                if (heap_plans.empty() && n_plans < 4) {
                    stack_plans[n_plans++] = cp;
                } else {
                    if (heap_plans.empty()) heap_plans.assign(stack_plans, stack_plans + n_plans);
                    heap_plans.push_back(cp);
                    ++n_plans;
                }
            } else {
                all_chunks_ok = false;
            }
            c0 = c1;
        }
        if (all_chunks_ok && n_plans > 0) {
            const ChunkPlan* plans_ptr = heap_plans.empty() ? stack_plans : heap_plans.data();
            for (int p = 0; p < n_plans; ++p) {
                const ChunkPlan& cp = plans_ptr[p];
                const int cn = cp.c1 - cp.c0;
                if (is_q8) {
                    RowCaches keys, vals;
                    for (int r = 0; r < cn; ++r) {
                        keys.codes[r] = (int8_t*) seq_buf(rows_of_[cp.c0 + r].seq, B.k_codes);
                        keys.scales[r] = (uint16_t*) seq_buf(rows_of_[cp.c0 + r].seq, B.k_scales);
                        vals.codes[r] = (int8_t*) seq_buf(rows_of_[cp.c0 + r].seq, B.v_codes);
                        vals.scales[r] = (uint16_t*) seq_buf(rows_of_[cp.c0 + r].seq, B.v_scales);
                    }
                    store_q8_rows_ring(k_ + (size_t) cp.c0 * kv, keys, (int) kv, at_ + 2 * cp.c0, cn, ring, st_);
                    store_q8_rows_ring(v_out + (size_t) cp.c0 * kv, vals, (int) kv, at_ + 2 * cp.c0, cn, ring, st_);
                } else {
                    RowHalves keys, vals;
                    for (int r = 0; r < cn; ++r) {
                        keys.rows[r] = (uint16_t*) seq_buf(rows_of_[cp.c0 + r].seq, B.keys);
                        vals.rows[r] = (uint16_t*) seq_buf(rows_of_[cp.c0 + r].seq, B.vals);
                    }
                    store_f16_rows_ring(k_ + (size_t) cp.c0 * kv, keys, (int) kv, at_ + 2 * cp.c0, cn, ring, st_);
                    store_f16_rows_ring(v_out + (size_t) cp.c0 * kv, vals, (int) kv, at_ + 2 * cp.c0, cn, ring, st_);
                }
                if (cp.use_g16) attend_seqs_g16(cp.seqs, head_dim_, n_head_, n_kv_, attn_scale_, window, ring, st_);
                else attend_seqs(cp.seqs, head_dim_, n_head_, n_kv_, attn_scale_, st_);
            }
            mul_sigmoid(att_, gate_, q_dim, n, q_dim, /*one_gate=*/false, st_);
            project_wo(B, n);
            return;
        }
    }
#endif
    for (int i = 0, m = 1; i < n; i += m) {
        const Row& r = rows_of_[i];
        const long long* ai = at_ + 2 * i;
        m = 1;
        while (i + m < n && rows_of_[i + m].seq == r.seq && rows_of_[i + m].pos == r.pos + m) ++m;
        if (!hoisted_rope) {
            head_norm_rope(q_in + (size_t) i * hq, head_dim_, fp(B.q_norm), q_ + (size_t) i * hq, head_dim_, n_head_,
                           -n_rot_, theta_scale_, 0, m, rms_eps_, st_, fp(B.rope_freqs), nullptr, 1, ai + 1);
            head_norm_rope(k_in + (size_t) i * kv, head_dim_, fp(B.k_norm), k_ + (size_t) i * kv, head_dim_, n_kv_,
                           -n_rot_, theta_scale_, 0, m, rms_eps_, st_, fp(B.rope_freqs), nullptr, 1, ai + 1);
        }
        if (is_nvfp4) {
            const int64_t keep = pos_;
            pos_ = r.pos;
            const int sized = room(m);
            pos_ = keep;
#if STRATA_POLY_MUSE_CUDA_KERNELS
#if defined(STRATA_POLY_HAS_KV_COW)
            const bool seq_has_cow = (seq_kv_cow_pfx_len(r.seq) > 0);
#else
            constexpr bool seq_has_cow = false;
#endif
            if (muse_nvfp4_d128::enabled() || seq_has_cow) {
#if defined(STRATA_POLY_HAS_KV_COW)
                const MuseKv2Seg seg = kv2seg_of(r.seq, B);
#else
                const MuseKv2Seg seg{};
#endif
                uint8_t* const sfx_k = static_cast<uint8_t*>(seg.sfx_k ? seg.sfx_k : seq_buf(r.seq, B.k_nvfp4));
                uint8_t* const sfx_v = static_cast<uint8_t*>(seg.sfx_v ? seg.sfx_v : seq_buf(r.seq, B.v_nvfp4));
                const uint8_t* const pfx_k = static_cast<const uint8_t*>(seg.pfx_k);
                const uint8_t* const pfx_v = static_cast<const uint8_t*>(seg.pfx_v);
                const int64_t pfx_len = seg.pfx_len;
#if defined(STRATA_POLY_HAS_KV_COW)
                q4_kv_store_nvfp4_at(k_ + (size_t) i * kv, v_out + (size_t) i * kv, sfx_k, sfx_v, n_kv_, head_dim_, ai,
                                     m, 0, st_, pfx_len);
#else
                q4_kv_store_nvfp4_at(k_ + (size_t) i * kv, v_out + (size_t) i * kv, sfx_k, sfx_v, n_kv_, head_dim_, ai,
                                     m, 0, st_);
#endif
                bool all_ok = true;
                for (int off = 0; off < m; off += 16) {
                    const int c = std::min(16, m - off);
                    if (!muse_nvfp4_d128::fdec_2seg(q_ + (size_t) (i + off) * hq, pfx_k, pfx_v, sfx_k, sfx_v, pfx_len,
                                                    r.pos + off, c, score_, score_n_, att_ + (size_t) (i + off) * hq,
                                                    head_dim_, n_head_, n_kv_, attn_scale_, ai + 2 * off, sized,
                                                    st_)) {
                        all_ok = false;
                        break;
                    }
                }
                if (all_ok) continue;
                if (pfx_len > 0) {
                    throw std::logic_error("KV CoW: NVFP4 2-segment attn_rows fallback unavailable");
                }
                q4_attend_nvfp4(q_ + (size_t) i * hq, sfx_k, sfx_v, r.pos, m, att_ + (size_t) i * hq, score_, score_n_,
                                head_dim_, n_head_, n_kv_, attn_scale_, st_, false, ai, sized, 0, nullptr);
                continue;
            }
#endif
            uint8_t* knv = (uint8_t*) seq_buf(r.seq, B.k_nvfp4);
            uint8_t* vnv = (uint8_t*) seq_buf(r.seq, B.v_nvfp4);
            q4_kv_store_nvfp4_at(k_ + (size_t) i * kv, v_out + (size_t) i * kv, knv, vnv, n_kv_, head_dim_, ai, m, 0,
                                 st_);
#if defined(STRATA_GPU_METAL)
            if (!try_attend_128_nvfp4_mpp(q_ + (size_t) i * hq, r.pos, m, att_ + (size_t) i * hq, head_dim_, n_head_,
                                          n_kv_, attn_scale_, st_, ai, sized, knv, vnv)) {
                q4_attend_nvfp4(q_ + (size_t) i * hq, knv, vnv, r.pos, m, att_ + (size_t) i * hq, score_, score_n_,
                                head_dim_, n_head_, n_kv_, attn_scale_, st_, false, ai, sized, 0, nullptr);
            }
#elif !defined(STRATA_GPU_SYCL)
            if (!fdec_nvfp4(q_ + (size_t) i * hq, knv, vnv, r.pos, m, ai, sized, att_ + (size_t) i * hq, head_dim_,
                            n_head_, n_kv_, attn_scale_, score_, score_n_, st_)) {
                q4_attend_nvfp4(q_ + (size_t) i * hq, knv, vnv, r.pos, m, att_ + (size_t) i * hq, score_, score_n_,
                                head_dim_, n_head_, n_kv_, attn_scale_, st_, false, ai, sized, 0, nullptr);
            }
#else
            q4_attend_nvfp4(q_ + (size_t) i * hq, knv, vnv, r.pos, m, att_ + (size_t) i * hq, score_, score_n_,
                            head_dim_, n_head_, n_kv_, attn_scale_, st_, false, ai, sized, 0, nullptr);
#endif
            continue;
        }
        const int64_t keep = pos_;
        pos_ = r.pos;
        const int sized = B.swa ? std::min(window_ + m - 1, opt_.max_context) : room(m);
        pos_ = keep;
#if STRATA_POLY_MUSE_CUDA_KERNELS && defined(STRATA_POLY_HAS_KV_COW)
        const MuseKv2Seg seg = !B.swa ? kv2seg_of(r.seq, B) : MuseKv2Seg{};
        if (!B.swa && seg.pfx_len > 0) {
            if (is_q8) {
                store_q8_at_pfx(k_ + (size_t) i * kv, static_cast<int8_t*>(seg.sfx_k), seg.sfx_ks, (int) kv, ai, m, 0,
                                seg.pfx_len, st_);
                store_q8_at_pfx(v_out + (size_t) i * kv, static_cast<int8_t*>(seg.sfx_v), seg.sfx_vs, (int) kv, ai, m,
                                0, seg.pfx_len, st_);
            } else {
                store_f16_at_pfx(k_ + (size_t) i * kv, static_cast<uint16_t*>(seg.sfx_k), (int) kv, ai, m, 0,
                                 seg.pfx_len, st_);
                store_f16_at_pfx(v_out + (size_t) i * kv, static_cast<uint16_t*>(seg.sfx_v), (int) kv, ai, m, 0,
                                 seg.pfx_len, st_);
            }
            bool ok = true;
            for (int off = 0; off < m; off += 16) {
                const int c = std::min(16, m - off);
                if (!attend_g16_2seg(
                        q_ + (size_t) (i + off) * hq,
                        is_q8 ? nullptr : static_cast<const uint16_t*>(seg.pfx_k),
                        is_q8 ? nullptr : static_cast<const uint16_t*>(seg.pfx_v),
                        is_q8 ? nullptr : static_cast<const uint16_t*>(seg.sfx_k),
                        is_q8 ? nullptr : static_cast<const uint16_t*>(seg.sfx_v),
                        is_q8 ? static_cast<const int8_t*>(seg.pfx_k) : nullptr, is_q8 ? seg.pfx_ks : nullptr,
                        is_q8 ? static_cast<const int8_t*>(seg.pfx_v) : nullptr, is_q8 ? seg.pfx_vs : nullptr,
                        is_q8 ? static_cast<const int8_t*>(seg.sfx_k) : nullptr, is_q8 ? seg.sfx_ks : nullptr,
                        is_q8 ? static_cast<const int8_t*>(seg.sfx_v) : nullptr, is_q8 ? seg.sfx_vs : nullptr,
                        is_q8, seg.pfx_len, r.pos + off, c, score_, score_n_, att_ + (size_t) (i + off) * hq,
                        head_dim_, n_head_, n_kv_, attn_scale_, 0, 0, ai + 2 * off, sized, st_)) {
                    ok = false;
                    break;
                }
            }
            if (!ok) throw std::logic_error("KV CoW: 2-segment attn_rows fallback unavailable");
            continue;
        }
#endif
        uint16_t* kch = is_q8 ? nullptr : (uint16_t*) seq_buf(r.seq, B.keys);
        uint16_t* vch = is_q8 ? nullptr : (uint16_t*) seq_buf(r.seq, B.vals);
        const Kvq8 kq = is_q8 ? Kvq8{(int8_t*) seq_buf(r.seq, B.k_codes), (uint16_t*) seq_buf(r.seq, B.k_scales)}
                              : Kvq8{};
        const Kvq8 vq = is_q8 ? Kvq8{(int8_t*) seq_buf(r.seq, B.v_codes), (uint16_t*) seq_buf(r.seq, B.v_scales)}
                              : Kvq8{};
        if (is_q8) {
            store_q8_at(k_ + (size_t) i * kv, (int8_t*) kq.codes, (uint16_t*) kq.scales, (int) kv, ai, m, ring, st_);
            store_q8_at(v_out + (size_t) i * kv, (int8_t*) vq.codes, (uint16_t*) vq.scales, (int) kv, ai, m, ring, st_);
        } else {
            store_f16_at(k_ + (size_t) i * kv, kch, (int) kv, ai, m, ring, st_);
            store_f16_at(v_out + (size_t) i * kv, vch, (int) kv, ai, m, ring, st_);
        }
        attend(q_ + (size_t) i * hq, kch, vch, r.pos, m, score_, chunk_, att_ + (size_t) i * hq, head_dim_, n_head_,
               n_kv_, attn_scale_, st_, window, ring, false, ai, sized, score_n_, kq, vq, nullptr, score_n_);
    }

    mul_sigmoid(att_, gate_, q_dim, n, q_dim, /*one_gate=*/false, st_);
    project_wo(B, n);
}

void MuseGlimmer::layer_head(Layer& L, int il, int n) {
    Block& B = blocks_[(size_t) il];
    const int all = n * n_embd_;

    if (il == 0) {
        hip_xn_f16_rows_ = 0;
        rms_norm(r_, nullptr, xn_, n_embd_, n, rms_eps_, st_);
        copy2(xn_, r_, all, nullptr, nullptr, 0, st_);
        dbg("embd_norm", -1, r_, n_embd_);
    }

    bool defer_tap_this = false;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const bool sm121_pf_fast =
        nv4_sm121_pf_ready_ && !recording_ && !rows_of_ && !in_step_ && !opt_.dump && n > 256 &&
        nv4_qkvg_buf_ != nullptr && nv4_gu_buf_ != nullptr && qraw_ != nullptr;
    if (sm121_pf_fast) {
        const int q_dim = n_head_ * head_dim_;
        const int kv_dim = n_kv_ * head_dim_;
        const int qkvg_stride = 2 * q_dim + 2 * kv_dim;
        const bool prev_deferred = (il > lo_ && can_defer_post_ffn(il - 1, n));
        uint32_t* const amax_slot = nvfp4_ctx_.slot_amax_u32(0);

        // 1. Pre-Attn Norm (+ deferred Post-FFN Norm + FP32 residual add) -> BF16 xn_ (+ amax) -> BF16 qkvg
        const bool qkvg_dyn = !B.nv4_qkv_gate.has_in_scale;
        if (prev_deferred) {
            muse_prefill_fuse::muse_post_add_pre_norm_amax_bf16(
                fo_, /*y_is_bf16=*/true, fp(blocks_[(size_t) (il - 1)].post_ffn), post_norm_eps_,
                r_, fp(L.attn_norm), rms_eps_, xn_, qkvg_dyn ? amax_slot : nullptr, n_embd_, n, st_);
        } else {
            muse_prefill_fuse::muse_pre_norm_amax_bf16(
                r_, fp(L.attn_norm), rms_eps_, xn_, qkvg_dyn ? amax_slot : nullptr, n_embd_, n, st_);
        }
        nvfp4_ctx_.matmul_from_bf16(B.nv4_qkv_gate, xn_, /*amax_already_in_slot=*/qkvg_dyn,
                                    nv4_qkvg_buf_, /*y_is_bf16=*/true, n, st_);

        // 2. Strided BF16 QK-RMSNorm + RoPE/NoPE + V extract -> KV store -> Attention
        const int rot = B.swa ? -n_rot_ : 0;
        const float* const freq = B.swa ? fp(B.rope_freqs) : nullptr;
        muse_prefill_fuse::muse_qk_norm_rope_v_extract_bf16_strided(
            nv4_qkvg_buf_, qkvg_stride, fp(B.q_norm), fp(B.k_norm), q_, k_, v_,
            n_head_, n_kv_, head_dim_, rot, theta_scale_, freq, pos_, n, rms_eps_, st_);
        store_kv_pair(k_, v_, B, pos_, n);
        run_single_attn(B, q_, att_, pos_, n);

        // 3. Fused att * sigmoid(BF16 strided gate) -> BF16 qraw_ (+ amax) -> BF16 ao_
        const bool wo_dyn = !B.nv4_wo.has_in_scale;
        muse_prefill_fuse::muse_mul_sigmoid_bf16_gate_to_bf16_amax(
            att_, nv4_qkvg_buf_, qkvg_stride, q_dim + 2 * kv_dim, qraw_,
            wo_dyn ? amax_slot : nullptr, q_dim, n, st_);
        nvfp4_ctx_.matmul_from_bf16(B.nv4_wo, qraw_, /*amax_already_in_slot=*/wo_dyn,
                                    ao_, /*y_is_bf16=*/true, n, st_);

        // 4. L2-Hot N-Paired FFN (fused Post-Attn Norm + FP32 residual add + Pre-FFN Norm -> NVFP4 ->
        // paired BF16 gate/up -> streaming SwiGLU NVFP4 -> BF16 fo_)
        nvfp4_ctx_.ffn_paired_l2_prefill(
            B.nv4_gate_up, B.nv4_ffn_down, ao_, /*ao_is_bf16=*/true,
            fp(B.post_attn), post_norm_eps_, r_, fp(L.ffn_norm), rms_eps_,
            fo_, /*fo_is_bf16=*/true, n, n_ff_, st_);

        // 5. Materialize Post-FFN Norm + FP32 residual add on DF2 tap / final / co-read layers
        if (!can_defer_post_ffn(il, n)) {
            muse_prefill_fuse::muse_post_norm_add_r_bf16(
                fo_, fp(B.post_ffn), post_norm_eps_, r_, n_embd_, n, st_);
        }
    } else
#endif
    {
#if defined(STRATA_GPU_METAL)
    const bool fuse_norm = fuse_norm_enabled();
    constexpr bool fuse_post_pre = false;
    constexpr bool fuse_post_pre_pf = false;
    const bool fuse_post_pre_metal =
        fuse_norm && opt_.metal_optimize && !opt_.dump &&
        n_embd_ <= 8192 && (n_embd_ & 31) == 0 &&
        ((planar_q4k_n16_tensors_ > 0 && n >= 1 && n <= poly::metal_dense_a10_q4k_n16_max_rows_now()) ||
         (n >= 2 && n <= (poly::metal_dense_a10_q4k_wide_enabled() ? 64 : 16) &&
          poly::metal_dense_a10_enabled() && poly::metal_dense_a10_q4k_hoist_enabled()));
    void* const xh_fuse = fuse_post_pre_metal
                              ? poly::metal_dense_a10_xh_buf(n_embd_, n, /*use_sh_slot=*/false, st_)
                              : nullptr;
    void* mqx_fuse = nullptr;
    if (xh_fuse == nullptr && fuse_norm && opt_.metal_optimize && !opt_.dump &&
        !in_step_ && !recording_ && n >= kStageRows && n <= 65535 &&
        n_embd_ <= 8192 && (n_embd_ & 31) == 0 && mmq_ != nullptr &&
        !prompt_lent_ && !work_lent_ && mm_rows_active(n_embd_) &&
        metal_detail::metal_autotune_enabled() && !metal_detail::metal_force_m3_enabled() &&
        metal_detail::is_apple10_verified_tier(metal_detail::hw_topo())) {
        ensure_metal_mqx_buffer(n);
        if (mqx_ != nullptr && (size_t) n * (size_t) n_embd_ * sizeof(uint16_t) <= mqx_bytes_) {
            mqx_fuse = mqx_;
        }
    }
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const bool fuse_norm = fuse_norm_enabled();
    const bool ada_nv4_all =
        nvfp4_ada_dense_active() && all_blocks_nvfp4_ &&
        can_use_nvfp4_ada_scratch(n, n_embd_) && can_use_nvfp4_ada_scratch(n, n_ff_);
    const bool nv4_dense_like = nvfp4_dense_on_ || ada_nv4_all;
    const bool fuse_post_pre_nv4_dense =
        fuse_norm && nv4_dense_like && !opt_.dump && n_embd_ <= 8192 && (n_embd_ & 31) == 0;
    const bool fuse_post_pre =
        !nv4_dense_like && fuse_norm && n < kStageRows && !opt_.dump && n_embd_ <= 8192 && (n_embd_ & 31) == 0 &&
        xq_ != nullptr && wide_mmvq::fast_wide_explicit_enabled();
    const bool fuse_post_pre_pf =
        !nv4_dense_like && fuse_norm && !recording_ && !opt_.dump && n_embd_ <= 8192 && (n_embd_ & 31) == 0 &&
        ((nvfp4_prefill::enabled() && n >= nvfp4_prefill::min_rows_active()) ||
         (n >= 256 && dense_tc_ != nullptr && DenseTc::enabled() && DenseTc::q8_requant_enabled() &&
          prefill_q8::q8_tc_enabled()));
#else
    constexpr bool fuse_post_pre_nv4_dense = false;
    constexpr bool fuse_post_pre = false;
    constexpr bool fuse_post_pre_pf = false;
#endif

    const bool prev_deferred = (il > lo_ && can_defer_post_ffn(il - 1, n));
    float* prev_tap_dst = nullptr;
    int64_t prev_tap_stride = 0;
    if (prev_deferred) {
        (void) direct_df2_tap_target(il - 1, n, prev_tap_dst, prev_tap_stride);
    }
    {
        SameX same(*this);
        DeferredXnGuard deferred_xn(*this);
        bool attn_half = false;
        const void* attn_xq = nullptr;
        int attn_q8_g = 0;
#if defined(STRATA_GPU_METAL)
        if (xh_fuse != nullptr && prev_deferred) {
            set_a10_held_x(nullptr, nullptr, 0, 0);
            metal_detail::muse_post_add_pre_rms_norm_half(
                fo_, fp(blocks_[(size_t) (il - 1)].post_ffn), post_norm_eps_,
                r_, fp(L.attn_norm), rms_eps_, xn_, xh_fuse, n_embd_, n, st_,
                prev_tap_dst, prev_tap_stride);
            set_a10_held_x(xn_, xh_fuse, n_embd_, n);
            attn_xq = xh_fuse;
            attn_half = true;
        } else if (mqx_fuse != nullptr && prev_deferred) {
            drop_held_x();
            metal_detail::muse_post_add_pre_rms_norm_half(
                fo_, fp(blocks_[(size_t) (il - 1)].post_ffn), post_norm_eps_,
                r_, fp(L.attn_norm), rms_eps_, xn_, mqx_fuse, n_embd_, n, st_,
                prev_tap_dst, prev_tap_stride);
            if (same_x_ > 0 && quantize_once()) hold_x(xn_, n_embd_, n, -1, mqx_fuse);
            attn_xq = mqx_fuse;
            attn_half = true;
        } else
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
        const bool can_fuse_attn_nv4 = [&] {
            if (!fuse_post_pre_pf || opt_.dump || nvfp4_prefill::nvfp4_mode() <= 0) return false;
            if (B.wqkv.p) {
                return B.wqkv.n_in == n_embd_ && B.wgate.n_in == n_embd_ &&
                       nvfp4_prefill::can_fuse_norm_nvfp4(B.wqkv.type, n, B.wqkv.n_in, B.wqkv.n_out) &&
                       nvfp4_prefill::can_fuse_norm_nvfp4(B.wgate.type, n, B.wgate.n_in, B.wgate.n_out);
            }
            return B.wq.p && B.wgate.p && B.wk.p && B.wv.p &&
                   B.wq.n_in == n_embd_ && B.wgate.n_in == n_embd_ &&
                   B.wk.n_in == n_embd_ && B.wv.n_in == n_embd_ &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.wq.type, n, B.wq.n_in, B.wq.n_out) &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.wgate.type, n, B.wgate.n_in, B.wgate.n_out) &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.wk.type, n, B.wk.n_in, B.wk.n_out) &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.wv.type, n, B.wv.n_in, B.wv.n_out);
        }();
        if (can_fuse_attn_nv4) nvfp4_prefill_dirty_ = true;
        const int attn_q8_cand = fuse_post_pre_pf ? attn_q8_req_grp(B, n) : 0;
        const bool kv_uses_q8_req = attn_q8_cand > 0 && attn_kv_matches_q8_req_grp(B, n, attn_q8_cand);
        if (fuse_post_pre_nv4_dense && prev_deferred) {
            muse_post_add_pre_rms_norm_f32(fo_, fp(blocks_[(size_t) (il - 1)].post_ffn), post_norm_eps_,
                                           r_, fp(L.attn_norm), rms_eps_, xn_, n_embd_, n, st_,
                                           prev_tap_dst, prev_tap_stride);
            attn_xq = nullptr;
        } else if (nv4_dense_like && !prev_deferred) {
            rms_norm(r_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
            attn_xq = nullptr;
        } else if (fuse_post_pre && prev_deferred) {
            muse_post_add_pre_rms_norm_q8_1(fo_, fp(blocks_[(size_t) (il - 1)].post_ffn), post_norm_eps_,
                                            r_, fp(L.attn_norm), rms_eps_, xn_, xq_, n_embd_, n, st_,
                                            prev_tap_dst, prev_tap_stride);
            attn_xq = xq_;
        } else if (can_fuse_attn_nv4 && prev_deferred &&
                   nvfp4_prefill::muse_post_add_pre_rms_norm_nvfp4_launch(
                       device_, fo_, fp(blocks_[(size_t) (il - 1)].post_ffn), post_norm_eps_,
                       r_, fp(L.attn_norm), rms_eps_, xn_, n_embd_, n, /*x_cap=*/0.0f,
                       nvfp4_same_x_epoch(), st_)) {
            if (prev_tap_dst != nullptr) {
                DFlash2Drafter::tap_copy_rows(r_, n_embd_, prev_tap_dst, prev_tap_stride, n_embd_, n, st_);
            }
            deferred_xn.arm(fp(L.attn_norm), n, rms_eps_);
            attn_xq = nullptr;
        } else if (can_fuse_attn_nv4 && !prev_deferred &&
                   nvfp4_prefill::add_rms_norm_nvfp4_launch(
                       device_, r_, nullptr, fp(L.attn_norm), rms_eps_, xn_, n_embd_, n, /*x_cap=*/0.0f,
                       nvfp4_same_x_epoch(), st_)) {
            deferred_xn.arm(fp(L.attn_norm), n, rms_eps_);
            attn_xq = nullptr;
        } else if (attn_q8_cand > 0 &&
                   [&] {
                       void* const act = dense_tc_->prepare_q8_requant_act(n, n_embd_, attn_q8_cand, st_);
                       if (!act) return false;
                       float* const xn_dst = kv_uses_q8_req ? nullptr : xn_;
                       if (prev_deferred) {
                           prefill_q8::post_add_pre_rms_norm_quantize_q8(
                               fo_, fp(blocks_[(size_t) (il - 1)].post_ffn), post_norm_eps_,
                               r_, fp(L.attn_norm), rms_eps_, xn_dst, act, n_embd_, n, attn_q8_cand, st_);
                       } else {
                           prefill_q8::add_rms_norm_quantize_q8(
                               r_, nullptr, fp(L.attn_norm), rms_eps_, xn_dst, act, n_embd_, n, attn_q8_cand, st_);
                       }
                       return true;
                   }()) {
            if (prev_tap_dst != nullptr) {
                DFlash2Drafter::tap_copy_rows(r_, n_embd_, prev_tap_dst, prev_tap_stride, n_embd_, n, st_);
            }
            if (kv_uses_q8_req) deferred_xn.arm(fp(L.attn_norm), n, rms_eps_);
            attn_xq = nullptr;
            attn_q8_g = attn_q8_cand;
        } else if (fuse_post_pre_pf && prev_deferred) {
            muse_post_add_pre_rms_norm_f32(fo_, fp(blocks_[(size_t) (il - 1)].post_ffn), post_norm_eps_,
                                           r_, fp(L.attn_norm), rms_eps_, xn_, n_embd_, n, st_,
                                           prev_tap_dst, prev_tap_stride);
            attn_xq = nullptr;
        } else
#endif
        {
            attn_xq = norm_proj_in(r_, prev_deferred ? cur_ : nullptr, fp(L.attn_norm), xn_, xq_, attn_half, n);
            if (prev_tap_dst != nullptr) {
                DFlash2Drafter::tap_copy_rows(r_, n_embd_, prev_tap_dst, prev_tap_stride, n_embd_, n, st_);
            }
        }
        dbg("attn_in", il, xn_, n_embd_);
        attn(B, pos_, n, attn_xq, attn_half, attn_q8_g);
    }

    {
        SameX same(*this);
        DeferredXnGuard deferred_xn(*this);
        bool ffn_half = false;
        const void* ffn_xq = nullptr;
        int ffn_q8_g = 0;
#if defined(STRATA_GPU_METAL)
        if (xh_fuse != nullptr) {
            set_a10_held_x(nullptr, nullptr, 0, 0);
            metal_detail::muse_post_add_pre_rms_norm_half(
                ao_, fp(B.post_attn), post_norm_eps_,
                r_, fp(L.ffn_norm), rms_eps_, xn_, xh_fuse, n_embd_, n, st_);
            set_a10_held_x(xn_, xh_fuse, n_embd_, n);
            ffn_xq = xh_fuse;
            ffn_half = true;
        } else if (mqx_fuse != nullptr) {
            drop_held_x();
            metal_detail::muse_post_add_pre_rms_norm_half(
                ao_, fp(B.post_attn), post_norm_eps_,
                r_, fp(L.ffn_norm), rms_eps_, xn_, mqx_fuse, n_embd_, n, st_);
            if (same_x_ > 0 && quantize_once()) hold_x(xn_, n_embd_, n, -1, mqx_fuse);
            ffn_xq = mqx_fuse;
            ffn_half = true;
        } else
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
        const bool can_fuse_ffn_nv4 = [&] {
            if (!fuse_post_pre_pf || opt_.dump || nvfp4_prefill::nvfp4_mode() <= 0) return false;
            const int n_ff = B.ffn_down.n_in;
            return g_ != nullptr && u_ != nullptr && buf_rows_ >= n &&
                   B.ffn_gate.p && B.ffn_up.p && B.ffn_down.p &&
                   B.ffn_gate.n_in == n_embd_ && B.ffn_up.n_in == n_embd_ &&
                   B.ffn_gate.n_out == n_ff && B.ffn_up.n_out == n_ff &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.ffn_gate.type, n, n_embd_, n_ff) &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.ffn_up.type, n, n_embd_, n_ff) &&
                   nvfp4_prefill::takes((int) B.ffn_down.type, n_ff, B.ffn_down.n_out, n);
        }();
        if (can_fuse_ffn_nv4) nvfp4_prefill_dirty_ = true;
        const int ffn_q8_cand = fuse_post_pre_pf ? ffn_q8_req_grp(B, n) : 0;
        if (fuse_post_pre_nv4_dense) {
            muse_post_add_pre_rms_norm_f32(ao_, fp(B.post_attn), post_norm_eps_,
                                           r_, fp(L.ffn_norm), rms_eps_, xn_, n_embd_, n, st_);
            ffn_xq = nullptr;
        } else if (fuse_post_pre) {
            muse_post_add_pre_rms_norm_q8_1(ao_, fp(B.post_attn), post_norm_eps_,
                                            r_, fp(L.ffn_norm), rms_eps_, xn_, xq_, n_embd_, n, st_);
            ffn_xq = xq_;
        } else if (can_fuse_ffn_nv4 &&
                   nvfp4_prefill::muse_post_add_pre_rms_norm_nvfp4_launch(
                       device_, ao_, fp(B.post_attn), post_norm_eps_,
                       r_, fp(L.ffn_norm), rms_eps_, xn_, n_embd_, n, /*x_cap=*/0.0f,
                       nvfp4_same_x_epoch(), st_)) {
            deferred_xn.arm(fp(L.ffn_norm), n, rms_eps_);
            ffn_xq = nullptr;
        } else if (ffn_q8_cand > 0 &&
                   [&] {
                       void* const act = dense_tc_->prepare_q8_requant_act(n, n_embd_, ffn_q8_cand, st_);
                       if (!act) return false;
                       prefill_q8::post_add_pre_rms_norm_quantize_q8(
                           ao_, fp(B.post_attn), post_norm_eps_,
                           r_, fp(L.ffn_norm), rms_eps_, nullptr, act, n_embd_, n, ffn_q8_cand, st_);
                       return true;
                   }()) {
            deferred_xn.arm(fp(L.ffn_norm), n, rms_eps_);
            ffn_xq = nullptr;
            ffn_q8_g = ffn_q8_cand;
        } else if (fuse_post_pre_pf) {
            muse_post_add_pre_rms_norm_f32(ao_, fp(B.post_attn), post_norm_eps_,
                                           r_, fp(L.ffn_norm), rms_eps_, xn_, n_embd_, n, st_);
            ffn_xq = nullptr;
        } else
#endif
        {
            rms_norm(ao_, fp(B.post_attn), cur_, n_embd_, n, post_norm_eps_, st_);
            dbg("attn", il, cur_, n_embd_);
            ffn_xq = norm_proj_in(r_, cur_, fp(L.ffn_norm), xn_, xq_, ffn_half, n);
        }
        dbg("ffn_in", il, xn_, n_embd_);
        project_ffn(B, n, ffn_xq, ffn_half, ffn_q8_g);
    }

    const bool defer_this = can_defer_post_ffn(il, n);
    float* this_tap_dst = nullptr;
    int64_t this_tap_stride = 0;
    defer_tap_this = defer_this && direct_df2_tap_target(il, n, this_tap_dst, this_tap_stride);
#if defined(STRATA_GPU_METAL)
    const bool skip_post_ffn = (xh_fuse != nullptr || mqx_fuse != nullptr) && defer_this;
#else
    const bool skip_post_ffn = (fuse_post_pre || fuse_post_pre_pf || fuse_post_pre_nv4_dense) && defer_this;
#endif
    if (!skip_post_ffn) {
        rms_norm(fo_, fp(B.post_ffn), cur_, n_embd_, n, post_norm_eps_, st_);
        dbg("ffn", il, cur_, n_embd_);
        if (!defer_this) {
            axpy(cur_, 1.f, r_, all, true, st_);
        }
    }
    }

    if (!defer_tap_this) {
        if (df2_ && !rows_of_ && !in_step_ && !in_co_read_ && !block_pass_ && il < (int) df2_tap_slot_.size()) {
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0) record_df2_tap(slot, n);
        }
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
#if defined(STRATA_POLY_MUSE_CO_DF2)
        else if (df2_ && (ro_step_verify_ || df2_step_capture_) && supports_batch_df2() && !in_co_read_ && !block_pass_ &&
                 df2_batch_landing_ && n <= df2_batch_landing_cap_ && il < (int) df2_tap_slot_.size()) {
#else
        else if (df2_ && ro_step_verify_ && supports_batch_df2() && !in_co_read_ && !block_pass_ &&
                 df2_batch_landing_ && n <= df2_batch_landing_cap_ && il < (int) df2_tap_slot_.size()) {
#endif
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0) {
                const int nt = df2_->n_taps();
                float* dst = df2_batch_landing_ + (size_t) slot * (size_t) n_embd_;
                DFlash2Drafter::tap_copy_rows(r_, n_embd_, dst, (int64_t) nt * n_embd_, n_embd_, n, st_);
            }
        }
#if defined(STRATA_POLY_MUSE_CO_DF2)
        else if (df2_ && in_co_read_ && co_df2_active_ && !block_pass_ && il < (int) df2_tap_slot_.size()) {
            const int slot = df2_tap_slot_[(size_t) il];
            if (slot >= 0) record_co_read_df2_tap(bound_, pos_, n, slot, r_);
        }
#endif
#endif
    }
}

bool MuseGlimmer::layer_head_pack(Layer& L, int il, const Pack& pk, float* pack_r) {
    if (!pack_prefill_enabled() || pk.n < 2 || pk.m <= 0 || pk.m > buf_rows_ || pk.m > rows_ ||
        il < 0 || il >= n_layer_ || opt_.dump || Engine::pass_ != nullptr || recording_ ||
        rows_of_ != nullptr || (df2_ && !in_co_read_)) {
        return false;
    }
    for (int c = pk.first; c < pk.first + pk.n; ++c) {
        if (calls_[(size_t) c].m <= 0) return false;
    }

    Block& B = blocks_[(size_t) il];
    r_ = pack_r;
    tok_ = nullptr;
    const int n = pk.m;
    const int all = n * n_embd_;
    const int q_dim = n_head_ * head_dim_;
    const int kv_dim = n_kv_ * head_dim_;

    if (il == 0) {
        hip_xn_f16_rows_ = 0;
        rms_norm(r_, nullptr, xn_, n_embd_, n, rms_eps_, st_);
        copy2(xn_, r_, all, nullptr, nullptr, 0, st_);
    }

#if STRATA_POLY_MUSE_CUDA_KERNELS
    const bool fuse_norm = fuse_norm_enabled();
    const bool ada_nv4_all =
        nvfp4_ada_dense_active() && all_blocks_nvfp4_ &&
        can_use_nvfp4_ada_scratch(n, n_embd_) && can_use_nvfp4_ada_scratch(n, n_ff_);
    const bool nv4_dense_like = nvfp4_dense_on_ || ada_nv4_all;
    const bool fuse_post_pre_nv4_dense =
        fuse_norm && nv4_dense_like && !opt_.dump && n_embd_ <= 8192 && (n_embd_ & 31) == 0;
    const bool fuse_post_pre =
        !nv4_dense_like && fuse_norm && n < kStageRows && !opt_.dump && n_embd_ <= 8192 && (n_embd_ & 31) == 0 &&
        xq_ != nullptr && wide_mmvq::fast_wide_explicit_enabled();
    const bool fuse_post_pre_pf =
        !nv4_dense_like && fuse_norm && !opt_.dump && n_embd_ <= 8192 && (n_embd_ & 31) == 0 &&
        ((nvfp4_prefill::enabled() && n >= nvfp4_prefill::min_rows_active()) ||
         (n >= 256 && dense_tc_ != nullptr && DenseTc::enabled() && DenseTc::q8_requant_enabled() &&
          prefill_q8::q8_tc_enabled()));
#endif

    const float *q_in = nullptr, *k_in = nullptr, *v_out = nullptr;
    {
        SameX same(*this);
        DeferredXnGuard deferred_xn(*this);
        bool attn_half = false;
        const void* attn_xq = nullptr;
        int attn_q8_g = 0;
#if STRATA_POLY_MUSE_CUDA_KERNELS
        const bool can_fuse_attn_nv4 = [&] {
            if (!fuse_post_pre_pf || opt_.dump || nvfp4_prefill::nvfp4_mode() <= 0) return false;
            if (B.wqkv.p) {
                return B.wqkv.n_in == n_embd_ && B.wgate.n_in == n_embd_ &&
                       nvfp4_prefill::can_fuse_norm_nvfp4(B.wqkv.type, n, B.wqkv.n_in, B.wqkv.n_out) &&
                       nvfp4_prefill::can_fuse_norm_nvfp4(B.wgate.type, n, B.wgate.n_in, B.wgate.n_out);
            }
            return B.wq.p && B.wgate.p && B.wk.p && B.wv.p &&
                   B.wq.n_in == n_embd_ && B.wgate.n_in == n_embd_ &&
                   B.wk.n_in == n_embd_ && B.wv.n_in == n_embd_ &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.wq.type, n, B.wq.n_in, B.wq.n_out) &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.wgate.type, n, B.wgate.n_in, B.wgate.n_out) &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.wk.type, n, B.wk.n_in, B.wk.n_out) &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.wv.type, n, B.wv.n_in, B.wv.n_out);
        }();
        if (can_fuse_attn_nv4) nvfp4_prefill_dirty_ = true;
        const int attn_q8_cand = fuse_post_pre_pf ? attn_q8_req_grp(B, n) : 0;
        const bool kv_uses_q8_req = attn_q8_cand > 0 && attn_kv_matches_q8_req_grp(B, n, attn_q8_cand);
        if (nv4_dense_like) {
            rms_norm(r_, fp(L.attn_norm), xn_, n_embd_, n, rms_eps_, st_);
            attn_xq = nullptr;
        } else if (can_fuse_attn_nv4 &&
            nvfp4_prefill::add_rms_norm_nvfp4_launch(
                device_, r_, nullptr, fp(L.attn_norm), rms_eps_, xn_, n_embd_, n, /*x_cap=*/0.0f,
                nvfp4_same_x_epoch(), st_)) {
            deferred_xn.arm(fp(L.attn_norm), n, rms_eps_);
            attn_xq = nullptr;
        } else if (attn_q8_cand > 0 &&
                   [&] {
                       void* const act = dense_tc_->prepare_q8_requant_act(n, n_embd_, attn_q8_cand, st_);
                       if (!act) return false;
                       float* const xn_dst = kv_uses_q8_req ? nullptr : xn_;
                       prefill_q8::add_rms_norm_quantize_q8(
                           r_, nullptr, fp(L.attn_norm), rms_eps_, xn_dst, act, n_embd_, n, attn_q8_cand, st_);
                       return true;
                   }()) {
            if (kv_uses_q8_req) deferred_xn.arm(fp(L.attn_norm), n, rms_eps_);
            attn_xq = nullptr;
            attn_q8_g = attn_q8_cand;
        } else
#endif
        {
            attn_xq = norm_proj_in(r_, nullptr, fp(L.attn_norm), xn_, xq_, attn_half, n);
        }
        project_qkv_gate(B, n, q_in, k_in, v_out, attn_xq, attn_half, attn_q8_g);
    }

    const int rot = B.swa ? -n_rot_ : 0;
    const float* const freq = B.swa ? fp(B.rope_freqs) : nullptr;
#if defined(STRATA_GPU_METAL)
    if (!B.swa) {
        // Global (NoPE) layer: hoist Q/K head RMSNorm across all packed rows in 2 batched dispatches,
        // then run a single batched 2-segment CoW / multi-slot store+attend dispatch when eligible.
        head_norm_rope(q_in, head_dim_, fp(B.q_norm), q_, head_dim_, n_head_, 0, 1.f, 0, n, rms_eps_, st_, nullptr);
        head_norm_rope(k_in, head_dim_, fp(B.k_norm), k_, head_dim_, n_kv_, 0, 1.f, 0, n, rms_eps_, st_, nullptr);

        bool any_cow = false;
        int max_call_m = 0;
        for (int c = pk.first; c < pk.first + pk.n; ++c) {
            const Call& call = calls_[(size_t) c];
            if (B.k_buf_idx != SIZE_MAX && seq_kv_cow_pfx_len(call.seq) > 0) any_cow = true;
            if (call.m > max_call_m) max_call_m = call.m;
        }

        const bool devq_on = poly::metal_muse_attn_batch_devq_enabled();
        bool batch_done = false;
        int dispatched_end = 0;
        if ((any_cow || poly::metal_muse_attn_batch_enabled()) &&
            head_dim_ == 128 && n_kv_ > 0 && n_head_ > 0 && (n_head_ % n_kv_) == 0 &&
            (any_cow || max_call_m <= (devq_on ? 64 : 32))) {
            const bool is_nvfp4 = nvfp4_kv();
            const bool is_q8 = !is_nvfp4 && swa_q8();
            const MuseKvFmt fmt = is_nvfp4 ? MuseKvFmt::Nvfp4 : (is_q8 ? MuseKvFmt::Q8_0 : MuseKvFmt::Fp16);
            MuseSlotKvDesc stack_slots[64];
            std::vector<MuseSlotKvDesc> heap_slots;
            int n_slots = 0;
            for (int c = pk.first; c < pk.first + pk.n; ++c) {
                const Call& call = calls_[(size_t) c];
                MuseSlotKvDesc s{};
                s.seq_id = call.seq;
                s.row_off = int(call.at - pk.at);
                s.n_tokens = call.m;
                s.pos0 = call.pos;
                if (B.k_buf_idx != SIZE_MAX) {
                    const int64_t plen = seq_kv_cow_pfx_len(call.seq);
                    s.pfx_len = plen;
                    if (plen > 0 && call.pos < plen) {
                        throw std::logic_error("MuseGlimmer::layer_head_pack: pos < kv_cow_pfx_len");
                    }
                    if (is_nvfp4) {
                        const auto kk = kv_cow_buf_view(call.seq, B.k_buf_idx);
                        const auto vv = kv_cow_buf_view(call.seq, B.v_buf_idx);
                        s.pfx_k = kk.pfx; s.sfx_k = kk.sfx;
                        s.pfx_v = vv.pfx; s.sfx_v = vv.sfx;
                    } else if (is_q8) {
                        const auto kc = kv_cow_buf_view(call.seq, B.k_buf_idx);
                        const auto ks = kv_cow_buf_view(call.seq, B.ks_buf_idx);
                        const auto vc = kv_cow_buf_view(call.seq, B.v_buf_idx);
                        const auto vs = kv_cow_buf_view(call.seq, B.vs_buf_idx);
                        s.pfx_k = kc.pfx; s.sfx_k = kc.sfx;
                        s.pfx_ks = ks.pfx; s.sfx_ks = ks.sfx;
                        s.pfx_v = vc.pfx; s.sfx_v = vc.sfx;
                        s.pfx_vs = vs.pfx; s.sfx_vs = vs.sfx;
                    } else {
                        const auto kk = kv_cow_buf_view(call.seq, B.k_buf_idx);
                        const auto vv = kv_cow_buf_view(call.seq, B.v_buf_idx);
                        s.pfx_k = kk.pfx; s.sfx_k = kk.sfx;
                        s.pfx_v = vv.pfx; s.sfx_v = vv.sfx;
                    }
                } else {
                    s.pfx_len = 0;
                    if (is_nvfp4) {
                        s.sfx_k = seq_buf(call.seq, B.k_nvfp4);
                        s.sfx_v = seq_buf(call.seq, B.v_nvfp4);
                    } else if (is_q8) {
                        s.sfx_k = seq_buf(call.seq, B.k_codes);
                        s.sfx_ks = seq_buf(call.seq, B.k_scales);
                        s.sfx_v = seq_buf(call.seq, B.v_codes);
                        s.sfx_vs = seq_buf(call.seq, B.v_scales);
                    } else {
                        s.sfx_k = seq_buf(call.seq, B.keys);
                        s.sfx_v = seq_buf(call.seq, B.vals);
                    }
                }
                if (heap_slots.empty() && n_slots < 64) {
                    stack_slots[n_slots++] = s;
                } else {
                    if (heap_slots.empty()) {
                        heap_slots.assign(stack_slots, stack_slots + n_slots);
                    }
                    heap_slots.push_back(s);
                    ++n_slots;
                }
            }
            if (n_slots > 0) {
                const MuseSlotKvDesc* ptr = heap_slots.empty() ? stack_slots : heap_slots.data();
                bool all_dispatched = true;
                for (int off = 0; off < n_slots; off += 64) {
                    const int cnt = std::min(64, n_slots - off);
                    if (!poly::metal_muse_batch_store_and_attend(q_, k_, v_out, att_, ptr + off, cnt, n, fmt,
                                                                 n_head_, n_kv_, head_dim_, attn_scale_, 0, 0, st_)) {
                        all_dispatched = false;
                        break;
                    }
                    dispatched_end = off + cnt;
                }
                batch_done = all_dispatched;
            }
            if (!batch_done && any_cow) {
                throw std::runtime_error("MuseGlimmer::layer_head_pack: Metal 2-segment CoW attention dispatch failed");
            }
        } else if (any_cow) {
            throw std::runtime_error("MuseGlimmer::layer_head_pack: 2-segment CoW prefix active without Metal CoW path");
        }

        if (!batch_done) {
            struct BoundGuard {
                MuseGlimmer* self;
                int saved;
                ~BoundGuard() {
                    if (self->bound_ != saved) {
                        try {
                            self->hold(saved);
                        } catch (...) {}
                    }
                }
            } bound_guard{this, bound_};
            for (int c = pk.first + dispatched_end; c < pk.first + pk.n; ++c) {
                const Call& call = calls_[(size_t) c];
                const size_t off = (size_t) (call.at - pk.at);
                if (call.seq != bound_) hold(call.seq);
                store_kv_pair(k_ + off * (size_t) kv_dim, v_out + off * (size_t) kv_dim, B, call.pos, call.m);
                run_single_attn(B, q_ + off * (size_t) q_dim, att_ + off * (size_t) q_dim, call.pos, call.m);
            }
        }
    } else {
        // SWA layer on Metal: gate batched SWA store+attend strictly on metal_muse_attn_batch_devq_enabled()
        // so non-Ultra tiers (e.g. apple10-64g+) and AUTOTUNE=0/DEVQ=0 stay byte-identical to the per-call loop.
        int max_call_m = 0;
        for (int c = pk.first; c < pk.first + pk.n; ++c) {
            if (calls_[(size_t) c].m > max_call_m) max_call_m = calls_[(size_t) c].m;
        }
        const bool swa_batch_ok =
            poly::metal_muse_attn_batch_enabled() &&
            poly::metal_muse_attn_batch_devq_enabled() &&
            head_dim_ == 128 && n_kv_ > 0 && n_head_ > 0 && (n_head_ % n_kv_) == 0 &&
            window_ > 0 && ring_ > 0 && max_call_m <= 64;
        if (swa_batch_ok) {
            for (int c = pk.first; c < pk.first + pk.n; ++c) {
                const Call& call = calls_[(size_t) c];
                const size_t off = (size_t) (call.at - pk.at);
                head_norm_rope(q_in + off * (size_t) q_dim, head_dim_, fp(B.q_norm), q_ + off * (size_t) q_dim,
                               head_dim_, n_head_, rot, theta_scale_, call.pos, call.m, rms_eps_, st_, freq);
                head_norm_rope(k_in + off * (size_t) kv_dim, head_dim_, fp(B.k_norm), k_ + off * (size_t) kv_dim,
                               head_dim_, n_kv_, rot, theta_scale_, call.pos, call.m, rms_eps_, st_, freq);
            }

            int dispatched_end = 0;
            const bool is_q8 = swa_q8();
            const MuseKvFmt fmt = is_q8 ? MuseKvFmt::Q8_0 : MuseKvFmt::Fp16;
            MuseSlotKvDesc stack_slots[64];
            std::vector<MuseSlotKvDesc> heap_slots;
            int n_slots = 0;
            for (int c = pk.first; c < pk.first + pk.n; ++c) {
                const Call& call = calls_[(size_t) c];
                MuseSlotKvDesc s{};
                s.seq_id = call.seq;
                s.row_off = int(call.at - pk.at);
                s.n_tokens = call.m;
                s.pos0 = call.pos;
                s.pfx_len = 0;
                if (is_q8) {
                    s.sfx_k = seq_buf(call.seq, B.k_codes);
                    s.sfx_ks = seq_buf(call.seq, B.k_scales);
                    s.sfx_v = seq_buf(call.seq, B.v_codes);
                    s.sfx_vs = seq_buf(call.seq, B.v_scales);
                } else {
                    s.sfx_k = seq_buf(call.seq, B.keys);
                    s.sfx_v = seq_buf(call.seq, B.vals);
                }
                if (heap_slots.empty() && n_slots < 64) {
                    stack_slots[n_slots++] = s;
                } else {
                    if (heap_slots.empty()) {
                        heap_slots.assign(stack_slots, stack_slots + n_slots);
                    }
                    heap_slots.push_back(s);
                    ++n_slots;
                }
            }
            if (n_slots > 0) {
                const MuseSlotKvDesc* ptr = heap_slots.empty() ? stack_slots : heap_slots.data();
                for (int off = 0; off < n_slots; off += 64) {
                    const int cnt = std::min(64, n_slots - off);
                    if (!poly::metal_muse_batch_store_and_attend(q_, k_, v_out, att_, ptr + off, cnt, n, fmt,
                                                                 n_head_, n_kv_, head_dim_, attn_scale_,
                                                                 window_, ring_, st_)) {
                        break;
                    }
                    dispatched_end = off + cnt;
                }
            }

            if (dispatched_end < pk.n) {
                struct BoundGuard {
                    MuseGlimmer* self;
                    int saved;
                    ~BoundGuard() {
                        if (self->bound_ != saved) {
                            try {
                                self->hold(saved);
                            } catch (...) {}
                        }
                    }
                } bound_guard{this, bound_};
                for (int c = pk.first + dispatched_end; c < pk.first + pk.n; ++c) {
                    const Call& call = calls_[(size_t) c];
                    const size_t off = (size_t) (call.at - pk.at);
                    if (call.seq != bound_) hold(call.seq);
                    store_kv_pair(k_ + off * (size_t) kv_dim, v_out + off * (size_t) kv_dim, B, call.pos, call.m);
                    run_single_attn(B, q_ + off * (size_t) q_dim, att_ + off * (size_t) q_dim, call.pos, call.m);
                }
            }
        } else {
            struct BoundGuard {
                MuseGlimmer* self;
                int saved;
                ~BoundGuard() {
                    if (self->bound_ != saved) {
                        try {
                            self->hold(saved);
                        } catch (...) {}
                    }
                }
            } bound_guard{this, bound_};
            for (int c = pk.first; c < pk.first + pk.n; ++c) {
                const Call& call = calls_[(size_t) c];
                const size_t off = (size_t) (call.at - pk.at);
                if (call.seq != bound_) hold(call.seq);
                head_norm_rope(q_in + off * (size_t) q_dim, head_dim_, fp(B.q_norm), q_ + off * (size_t) q_dim,
                               head_dim_, n_head_, rot, theta_scale_, call.pos, call.m, rms_eps_, st_, freq);
                head_norm_rope(k_in + off * (size_t) kv_dim, head_dim_, fp(B.k_norm), k_ + off * (size_t) kv_dim,
                               head_dim_, n_kv_, rot, theta_scale_, call.pos, call.m, rms_eps_, st_, freq);
                store_kv_pair(k_ + off * (size_t) kv_dim, v_out + off * (size_t) kv_dim, B, call.pos, call.m);
                run_single_attn(B, q_ + off * (size_t) q_dim, att_ + off * (size_t) q_dim, call.pos, call.m);
            }
        }
    }
#else
    {
        struct BoundGuard {
            MuseGlimmer* self;
            int saved;
            ~BoundGuard() {
                if (self->bound_ != saved) {
                    try {
                        self->hold(saved);
                    } catch (...) {}
                }
            }
        } bound_guard{this, bound_};
        for (int c = pk.first; c < pk.first + pk.n; ++c) {
            const Call& call = calls_[(size_t) c];
            const size_t off = (size_t) (call.at - pk.at);
            if (call.seq != bound_) hold(call.seq);
            head_norm_rope(q_in + off * (size_t) q_dim, head_dim_, fp(B.q_norm), q_ + off * (size_t) q_dim, head_dim_,
                           n_head_, rot, theta_scale_, call.pos, call.m, rms_eps_, st_, freq);
            head_norm_rope(k_in + off * (size_t) kv_dim, head_dim_, fp(B.k_norm), k_ + off * (size_t) kv_dim, head_dim_,
                           n_kv_, rot, theta_scale_, call.pos, call.m, rms_eps_, st_, freq);
            store_kv_pair(k_ + off * (size_t) kv_dim, v_out + off * (size_t) kv_dim, B, call.pos, call.m);
            run_single_attn(B, q_ + off * (size_t) q_dim, att_ + off * (size_t) q_dim, call.pos, call.m);
        }
    }
#endif

    mul_sigmoid(att_, gate_, q_dim, n, q_dim, /*one_gate=*/false, st_);
    project_wo(B, n);

    {
        SameX same(*this);
        DeferredXnGuard deferred_xn(*this);
        bool ffn_half = false;
        const void* ffn_xq = nullptr;
        int ffn_q8_g = 0;
#if STRATA_POLY_MUSE_CUDA_KERNELS
        const bool can_fuse_ffn_nv4 = [&] {
            if (!fuse_post_pre_pf || opt_.dump || nvfp4_prefill::nvfp4_mode() <= 0) return false;
            const int n_ff = B.ffn_down.n_in;
            return g_ != nullptr && u_ != nullptr && buf_rows_ >= n &&
                   B.ffn_gate.p && B.ffn_up.p && B.ffn_down.p &&
                   B.ffn_gate.n_in == n_embd_ && B.ffn_up.n_in == n_embd_ &&
                   B.ffn_gate.n_out == n_ff && B.ffn_up.n_out == n_ff &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.ffn_gate.type, n, n_embd_, n_ff) &&
                   nvfp4_prefill::can_fuse_norm_nvfp4(B.ffn_up.type, n, n_embd_, n_ff) &&
                   nvfp4_prefill::takes((int) B.ffn_down.type, n_ff, B.ffn_down.n_out, n);
        }();
        if (can_fuse_ffn_nv4) nvfp4_prefill_dirty_ = true;
        const int ffn_q8_cand = fuse_post_pre_pf ? ffn_q8_req_grp(B, n) : 0;
        if (fuse_post_pre_nv4_dense) {
            muse_post_add_pre_rms_norm_f32(ao_, fp(B.post_attn), post_norm_eps_,
                                           r_, fp(L.ffn_norm), rms_eps_, xn_, n_embd_, n, st_);
            ffn_xq = nullptr;
        } else if (fuse_post_pre) {
            muse_post_add_pre_rms_norm_q8_1(ao_, fp(B.post_attn), post_norm_eps_,
                                            r_, fp(L.ffn_norm), rms_eps_, xn_, xq_, n_embd_, n, st_);
            ffn_xq = xq_;
        } else if (can_fuse_ffn_nv4 &&
                   nvfp4_prefill::muse_post_add_pre_rms_norm_nvfp4_launch(
                       device_, ao_, fp(B.post_attn), post_norm_eps_,
                       r_, fp(L.ffn_norm), rms_eps_, xn_, n_embd_, n, /*x_cap=*/0.0f,
                       nvfp4_same_x_epoch(), st_)) {
            deferred_xn.arm(fp(L.ffn_norm), n, rms_eps_);
            ffn_xq = nullptr;
        } else if (ffn_q8_cand > 0 &&
                   [&] {
                       void* const act = dense_tc_->prepare_q8_requant_act(n, n_embd_, ffn_q8_cand, st_);
                       if (!act) return false;
                       prefill_q8::post_add_pre_rms_norm_quantize_q8(
                           ao_, fp(B.post_attn), post_norm_eps_,
                           r_, fp(L.ffn_norm), rms_eps_, nullptr, act, n_embd_, n, ffn_q8_cand, st_);
                       return true;
                   }()) {
            deferred_xn.arm(fp(L.ffn_norm), n, rms_eps_);
            ffn_xq = nullptr;
            ffn_q8_g = ffn_q8_cand;
        } else if (fuse_post_pre_pf) {
            muse_post_add_pre_rms_norm_f32(ao_, fp(B.post_attn), post_norm_eps_,
                                           r_, fp(L.ffn_norm), rms_eps_, xn_, n_embd_, n, st_);
            ffn_xq = nullptr;
        } else
#endif
        {
            rms_norm(ao_, fp(B.post_attn), cur_, n_embd_, n, post_norm_eps_, st_);
            ffn_xq = norm_proj_in(r_, cur_, fp(L.ffn_norm), xn_, xq_, ffn_half, n);
        }
        project_ffn(B, n, ffn_xq, ffn_half, ffn_q8_g);
    }

    rms_norm(fo_, fp(B.post_ffn), cur_, n_embd_, n, post_norm_eps_, st_);
    axpy(cur_, 1.f, r_, all, true, st_);
#if defined(STRATA_POLY_MUSE_CO_DF2)
    if (df2_ && in_co_read_ && co_df2_active_ && !block_pass_ && il < (int) df2_tap_slot_.size()) {
        const int slot = df2_tap_slot_[(size_t) il];
        if (slot >= 0) {
            for (int c = pk.first; c < pk.first + pk.n; ++c) {
                const Call& call = calls_[(size_t) c];
                const size_t off = (size_t) (call.at - pk.at);
                record_co_read_df2_tap(call.seq, call.pos, call.m, slot, r_ + off * (size_t) n_embd_);
            }
        }
    }
#endif
    return true;
}

}  // namespace strata::poly
