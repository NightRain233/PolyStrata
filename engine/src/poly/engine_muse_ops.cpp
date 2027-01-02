// src/poly/engine_muse_ops.cpp - Engine:: methods and dispatch fast paths supporting
// Muse-Glimmer-1.5-30B (dense shape loading, NVFP4 dynamic prefill, Metal Q4_K planar/wide/hoist,
// CUDA GPU-embed solo/prefill, and scratch lifecycle). Extracted from engine.cpp to stay below
// the monolith file cap while keeping all non-Muse models byte-identical.
#include "engine_internal.hpp"

#include "dflash2_poly.hpp"
#include "gguf_types.hpp"
#include "mmq.hpp"
#include "muse_kernels.hpp"
#include "phase_prof.hpp"
#include "qwen4_kernels.hpp"
#include "runtime.hpp"
#include "vram_physical.hpp"
#include "strata/core/conversation_memory.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "strata/gpu/metal.hpp"
#include "strata/poly/metal_repack.hpp"
#include "../../metal/src/poly/attn_q8_mpp.hpp"
#include "../../metal/src/poly/dense_a10.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/quantized.hpp"
#elif !defined(STRATA_GPU_SYCL)
#include "attn_flash128_v2.hpp"
#include "cuda_hw_topo.hpp"
#include "dense_tc.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_q8_gemm.hpp"
#include "wide_mmvq.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

namespace strata::poly {

// Guard rail: Qwen4's legacy DFlash2 contract assumes kMaxDrafts == 7; Muse uses kMaxBlockDrafts == 15.
static_assert(DFlash2Drafter::kMaxDrafts == 7, "Qwen4 DFlash2 kMaxDrafts must remain 7");

std::string Engine::model_arch() const {
    if (!gg_) return {};
    const MetaValue* arch = gg_->get("general.architecture");
    return arch ? arch->s : std::string{};
}

float Engine::input_scale(const TensorInfo& t, bool& has_scale) const {
    has_scale = false;
    static const std::string w = ".weight";
    if (t.type != kTypeNVFP4 || t.name.size() <= w.size() ||
        t.name.compare(t.name.size() - w.size(), w.size(), w) != 0) {
        return 0.0f;
    }
    const TensorInfo* s = home(t).find(t.name.substr(0, t.name.size() - w.size()) + ".in_scale");
    if (!s || s->type != kTypeF32 || s->elements() != 1) return 0.0f;
    float v = 0.0f;
    std::memcpy(&v, home(*s).data(*s), sizeof v);
    if (!std::isfinite(v) || !(v > 0.0f)) return 0.0f;
    has_scale = true;
    return v;
}

void Engine::record_uma_uploaded(const TensorInfo& t) {
    const size_t bytes = home(t).payload(t);
    if (bytes == 0) return;
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_balanced) engine_detail::drop_file_pages(home(t).data(t), bytes);
#elif defined(__linux__) && defined(STRATA_USE_HIP)
    if (engine_detail::is_hip_igpu(device_) && engine_detail::hip_uma_drop_mode() != 0)
        uma_uploaded_.emplace_back((const uint8_t*) home(t).data(t), bytes);
#elif defined(__linux__) && !defined(STRATA_GPU_SYCL)
    if (cuda_detail::is_cuda_uma(device_) && cuda_detail::cuda_uma_drop_mode() != 0) {
        const auto* src = (const uint8_t*) home(t).data(t);
        if (src != tok_embd_) uma_uploaded_.emplace_back(src, bytes);
    }
#else
    (void) t;
#endif
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
uint64_t Engine::nvfp4_same_x_epoch() noexcept {
    if (recording_ || same_x_ <= 0) return 0;
    static std::atomic<uint64_t> next_epoch{1};
    while (!nvfp4_x_epoch_) nvfp4_x_epoch_ = next_epoch.fetch_add(1, std::memory_order_relaxed);
    return nvfp4_x_epoch_;
}

void Engine::invalidate_nvfp4_x_epoch() noexcept {
    nvfp4_x_epoch_ = 0;
    nvfp4_prefill::invalidate_x_cache();
}
#endif

bool Engine::load_shape_muse_dense() {
    const MetaValue* arch = gg_->get("general.architecture");
    const bool dense_muse_glimmer = arch && (arch->s == "muse-glimmer" || arch->s == "muse_glimmer");
    if (!dense_muse_glimmer) return false;
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };
    const auto is_int_meta = [](const MetaValue& v) {
        return v.is_num() && v.type != MetaType::BOOL && v.type != MetaType::F32 && v.type != MetaType::F64;
    };
    const MetaValue* exp_cnt = meta_in(*gg_, "expert_count");
    need(!exp_cnt || (is_int_meta(*exp_cnt) && exp_cnt->u == 0), "muse-glimmer cannot have routed experts");
    n_expert_ = 0;
    n_used_ = 0;
    n_ff_exp_ = 0;
    n_ff_shexp_ = 0;
    n_ff_ = shape_i("feed_forward_length");
    need(n_ff_ > 0 && n_ff_ % 32 == 0, "bad feed_forward_length");
    if (block_ && block_ != gg_.get()) {
        const TensorInfo* gate = tensor(n_layer_, "ffn_gate.weight");
        const bool ok = gate && gate->shape.size() == 2 &&
                        (int64_t) gate->shape[0] == n_embd_ && (int64_t) gate->shape[1] == n_ff_;
        if (!ok) {
            throw std::runtime_error(opt_.draft_model + " is not a file of this model: its block's FFN gate does not "
                                     "match [" + std::to_string(n_embd_) + ", " + std::to_string(n_ff_) + "]");
        }
    }
    return true;
}

bool Engine::has_muse_dense_tiles() const {
    if (n_moe_ != 0 || rows_ < kStageRows) return false;
    for (const Dev& d : mats_) {
        if (Mmq::fits((int) d.type, d.n_out, d.n_in)) return true;
    }
#if defined(STRATA_GPU_METAL)
    // On Metal, upload() omits BF16 from mats_ while lin_raw() uses mqx_ for BF16 prefill GEMM.
    if (bf16_max_ > 0) return true;
#endif
    return false;
}

void Engine::maybe_promote_muse_prompt_batch() {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    // Verified CUDA tiers (sm120-96g-linux & sm121-gb10-128g-uma -> 4096, sm89-24g-linux-resident -> 2048
    // for Muse-Glimmer) promote default prompt_batch post-weight/post-drafter and before
    // dense_tc_->reserve() / alloc() when --prompt-batch was not passed explicitly and live free VRAM
    // clears the tier headroom floor (>8 GiB for 4096, >3 GiB for 2048 so post-alloc free stays safely
    // >2 GiB on 24 GiB cards).
    if (!opt_.dump && !opt_.prompt_batch_explicit && opt_.prompt_batch == 1024) {
        const int tier_pb = cuda_detail::active_cuda_tier_defaults().muse_prompt_batch;
        const uint64_t min_free = cuda_detail::muse_prompt_batch_prealloc_min_free_bytes(tier_pb);
        if (tier_pb > opt_.prompt_batch && opt_.max_context >= tier_pb && min_free > 0) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
                if (vram_physical_) free_b = sizing_free_bytes(free_b);
#if defined(__linux__)
                if (!vram_physical_ && cuda_detail::is_cuda_uma(device_) && cuda_detail::cuda_uma_drop_mode() != 0) {
                    free_b = cuda_detail::cuda_uma_effective_free_bytes(
                        free_b, total_b, strata::core::available_host_bytes(), true);
                }
#endif
                if (static_cast<uint64_t>(free_b) > min_free) {
                    opt_.prompt_batch = tier_pb;
                }
            } else {
                (void) cudaGetLastError();
            }
        }
    }
#endif
}

void Engine::release_muse_prefill_scratch(bool full_destroy) noexcept {
#if defined(STRATA_GPU_METAL)
    if (full_destroy) {
        poly::metal_flash_kv16_release_stream(st_);
    } else if (!in_read_ && !gpu::stream_capturing(static_cast<gpu::Stream>(st_)) &&
               poly::metal_flash_kv16_allocated_bytes() > 0) {
        try {
            if (st_) sync_st("metal flash_kv16 release");
        } catch (...) {
        }
        poly::metal_flash_kv16_release_stream(st_);
    }
    nvfp4_prefill_dirty_ = false;
    flash128_v2_dirty_ = false;
#elif !defined(STRATA_GPU_SYCL)
    if (full_destroy) {
        nvfp4_prefill::release_all(device_);
        attn_flash128_v2::release_scratch(device_);
        nvfp4_prefill_dirty_ = false;
        flash128_v2_dirty_ = false;
        return;
    }
    if (nvfp4_prefill_dirty_) {
        nvfp4_prefill_dirty_ = false;
        nvfp4_prefill::release_scratch(device_);
    }
    if (flash128_v2_dirty_) {
        flash128_v2_dirty_ = false;
        attn_flash128_v2::release_scratch(device_);
    }
#else
    (void) full_destroy;
    nvfp4_prefill_dirty_ = false;
    flash128_v2_dirty_ = false;
#endif
}

bool Engine::try_lin_pair_muse(const Dev& w1, const Dev& w2, const float* x, float* y1, float* y2, int n,
                               const void* xq, bool xq_is_half, const void* xh_in) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    (void) xh_in;
    if (!recording_ && !opt_.dump && w1.n_in == w2.n_in &&
        nvfp4_prefill::takes((int) w1.type, w1.n_in, w1.n_out, n) &&
        nvfp4_prefill::takes((int) w2.type, w2.n_in, w2.n_out, n)) {
        nvfp4_prefill_dirty_ = true;
        SameX same(*this);
        const uint64_t ep = nvfp4_same_x_epoch();
        if (nvfp4_prefill::run((int) w1.type, w1.p, x, y1, w1.n_in, w1.n_out, n, st_, ep, w1.scale)) {
            if (nvfp4_prefill::run((int) w2.type, w2.p, x, y2, w2.n_in, w2.n_out, n, st_, ep, w2.scale)) {
                return true;
            }
            materialize_deferred_xn(x, n);
            lin(w2, x, y2, n, xq_is_half ? nullptr : xq);
            return true;
        }
    }
    materialize_deferred_xn(x, n);
    return false;
#elif defined(STRATA_GPU_METAL)
    if (__builtin_expect(poly::metal_planar_pack_registry_active() &&
                         ((int) w1.type == 12 || (int) w2.type == 12),
                         0)) {
        const bool w1_n16 = ((int) w1.type == 12 && w1.p != nullptr &&
                             poly::metal_planar_pack_query(w1.p) == poly::PlanarPackFormat::Q4_K_N16);
        const bool w2_n16 = ((int) w2.type == 12 && w2.p != nullptr &&
                             poly::metal_planar_pack_query(w2.p) == poly::PlanarPackFormat::Q4_K_N16);
        if (w1_n16 || w2_n16) {
            const void* const pair_xh = xh_in ? xh_in : ((xq_is_half && xq != nullptr) ? xq : nullptr);
            const int n16_max_r = poly::metal_dense_a10_q4k_n16_max_rows_now();
            if (w1_n16 && w2_n16 && n >= 1 && n <= n16_max_r &&
                w1.scale == 1.0f && w2.scale == 1.0f && w1.n_in == w2.n_in) {
                const void* xh = pair_xh ? pair_xh : prepare_a10_half_x(x, w1.n_in, n);
                if (!xh && same_x_ > 0 && held_x_ == x && held_xq_ != nullptr &&
                    held_cols_ == w1.n_in && held_n_ == n && mm_rows_active(w1.n_in)) {
                    xh = held_xq_;
                }
                if (!xh && x != nullptr && metal_parallel_depth_ == 0) {
                    xh = poly::metal_dense_a10_to_half(x, w1.n_in, n, st_, /*use_sh_slot=*/true);
                }
                if (xh != nullptr) {
                    const void* ws[2] = {w1.p, w2.p};
                    float* ys[2] = {y1, y2};
                    const int n_outs[2] = {w1.n_out, w2.n_out};
                    if (poly::metal_dense_a10_q4k_n16_mul_many_f16(ws, xh, ys, n_outs, 2, w1.n_in, n, 1.0f, st_)) {
                        return true;
                    }
                }
            }
            SameX same(*this);
            if (pair_xh != nullptr) {
                if (quantize_once() && n >= kStageRows && w1.n_in == w2.n_in &&
                    mm_rows_active(w1.n_in) && held_xq_ != pair_xh) {
                    hold_x(x, w1.n_in, n, -1, pair_xh);
                }
                lin_half(w1, x, y1, n, pair_xh);
                lin_half(w2, x, y2, n, pair_xh);
            } else {
                lin(w1, x, y1, n, xq);
                lin(w2, x, y2, n, xq);
            }
            return true;
        }
    }
    if (opt_.metal_optimize && n >= 17 && n <= 64 &&
        w1.p && w2.p && (int) w1.type == 12 && (int) w2.type == 12 &&
        w1.n_in == w2.n_in && w1.scale == 1.0f && w2.scale == 1.0f &&
        poly::metal_dense_a10_q4k_wide_enabled()) {
        const void* ws[2] = {w1.p, w2.p};
        const int n_outs[2] = {w1.n_out, w2.n_out};
        if (poly::metal_dense_a10_many_fits(12, w1.n_in, n_outs, 2, n)) {
            const void* const pair_xh = xh_in ? xh_in : ((xq_is_half && xq != nullptr) ? xq : nullptr);
            if (const void* xh = pair_xh ? pair_xh : prepare_a10_half_x(x, w1.n_in, n)) {
                float* ys[2] = {y1, y2};
                if (poly::metal_dense_a10_mul_many_f16(12, ws, xh, ys, n_outs, 2, w1.n_in, n, st_)) {
                    return true;
                }
            }
        }
    }
    return false;
#else
    (void) w1; (void) w2; (void) x; (void) y1; (void) y2; (void) n; (void) xq; (void) xq_is_half; (void) xh_in;
    return false;
#endif
}

bool Engine::try_norm_proj_in_muse(float* r, const float* add, const float* w, float* xn, float eff_eps, int n,
                                   const void*& out_ptr, bool& xq_is_half) {
#if defined(STRATA_GPU_METAL)
    const int n16_max_r = poly::metal_dense_a10_q4k_n16_max_rows_now();
    const bool a10_q4k_norm_ok =
        (planar_q4k_n16_tensors_ > 0 && n >= 1 && n <= n16_max_r) ||
        (n >= 2 && n <= 64 && norm_proj_in_q4k_eligible() &&
         poly::metal_dense_a10_enabled() && poly::metal_dense_a10_q4k_hoist_enabled() &&
         (n <= 16 || poly::metal_dense_a10_q4k_wide_enabled()));
    if (!opt_.dump && opt_.metal_optimize && same_x_ > 0 &&
        (n_embd_ % 32) == 0 && xn != nullptr && w != nullptr && a10_q4k_norm_ok) {
        if (void* xh = poly::metal_dense_a10_xh_buf(n_embd_, n, /*use_sh_slot=*/false, st_)) {
            set_a10_held_x(nullptr, nullptr, 0, 0);
            metal_detail::add_rms_norm_half(r, add, w, xn, xh, n_embd_, n, eff_eps, st_);
            set_a10_held_x(xn, xh, n_embd_, n);
            xq_is_half = true;
            out_ptr = xh;
            return true;
        }
    }
    return false;
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    (void) xq_is_half;
    if (!recording_ && !opt_.dump && same_x_ > 0 &&
        ((nvfp4_prefill::enabled() && n >= nvfp4_prefill::min_rows_active()) ||
         (n >= 256 && dense_tc_ != nullptr && DenseTc::enabled() && DenseTc::q8_requant_enabled() &&
          prefill_q8::q8_tc_enabled())) &&
        xn != nullptr) {
        add_rms_norm_f32(r, add, w, xn, n_embd_, n, eff_eps, st_);
        out_ptr = nullptr;
        return true;
    }
    return false;
#else
    (void) r; (void) add; (void) w; (void) xn; (void) eff_eps; (void) n; (void) out_ptr; (void) xq_is_half;
    return false;
#endif
}

bool Engine::try_dense_ffn_fused_muse(const Dev& gate, const Dev& up, const Dev& down, const float* x, const void* xq,
                                      bool xq_is_half, float* y, int n, bool gelu, float clamp, int q8_req_gsize) {
    const int n_in = gate.n_in;
    const int n_ff = down.n_in;
    const bool no_clamp = !std::isfinite(clamp) || clamp <= 0.0f;
    const float eff_clamp = no_clamp ? INFINITY : clamp;
#if defined(STRATA_GPU_METAL)
    (void) q8_req_gsize;
    const bool n16_reg = poly::metal_planar_q4k_n16_registry_active();
    const bool gate_n16 = n16_reg && (int) gate.type == 12 && gate.p != nullptr &&
                          poly::metal_planar_pack_query(gate.p) == poly::PlanarPackFormat::Q4_K_N16;
    const bool up_n16 = n16_reg && (int) up.type == 12 && up.p != nullptr &&
                        poly::metal_planar_pack_query(up.p) == poly::PlanarPackFormat::Q4_K_N16;
    const bool down_n16 = n16_reg && (int) down.type == 12 && down.p != nullptr &&
                          poly::metal_planar_pack_query(down.p) == poly::PlanarPackFormat::Q4_K_N16;
    const bool any_n16 = gate_n16 || up_n16 || down_n16;
    const int n16_max_r = poly::metal_dense_a10_q4k_n16_max_rows_now();
    if (!opt_.dump && opt_.metal_optimize && n >= 1 && n <= n16_max_r && !gelu && no_clamp &&
        gate_n16 && up_n16 && down_n16 &&
        gate.scale == 1.0f && up.scale == 1.0f &&
        gate.n_in == n_in && up.n_in == n_in &&
        gate.n_out == n_ff && up.n_out == n_ff) {
        const void* xh = (xq_is_half && xq != nullptr) ? xq : prepare_a10_half_x(x, n_in, n);
        const size_t h_cap_bytes = (h_ != nullptr && buf_rows_ > 0)
            ? size_t(buf_rows_) * size_t(std::max({n_ff_, n_ff_shexp_, 2 * n_ff_exp_})) * sizeof(float)
            : 0u;
        const bool h_fits = (h_ != nullptr && buf_rows_ >= n &&
                             size_t(n) * size_t(n_ff) * sizeof(uint16_t) <= h_cap_bytes);
        const bool is_ultra = metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo());
        const bool esg4_shape_ok = (n <= 64) ||
            ((n_ff % 32) == 0 && n_ff < 65536 && down.n_out < 65536 && (down.n_out % 64) == 0);
        const bool w4_fused_r32 =
            ((n >= 17 && n <= 32) || (!is_ultra && n >= 33 && n <= n16_max_r)) &&
            esg4_shape_ok && poly::metal_muse_q4k_w4_enabled();
        if (w4_fused_r32 && xh != nullptr && h_fits &&
            poly::metal_dense_a10_q4k_n16_gu_swiglu_f16(gate.p, up.p, xh, h_, n_in, n_ff, n, st_) &&
            poly::metal_dense_a10_q4k_n16_mul_f16(down.p, h_, y, n_ff, down.n_out, n, down.scale, st_)) {
            return true;
        }
        const bool prefer_split = (n >= 17 && n <= 32) || (n >= 49 && n <= 64);
        if (prefer_split && xh != nullptr && g_ != nullptr && u_ != nullptr && buf_rows_ >= n) {
            void* xh_down = poly::metal_dense_a10_xh_buf(n_ff, n, /*use_sh_slot=*/true, st_);
            if (xh_down != nullptr && xh_down != xh) {
                const void* ws[2] = {gate.p, up.p};
                float* ys[2] = {g_, u_};
                const int n_outs[2] = {n_ff, n_ff};
                if (poly::metal_dense_a10_q4k_n16_mul_many_f16(ws, xh, ys, n_outs, 2, n_in, n, 1.0f, st_)) {
                    drop_held_x();
                    if (swiglu_clamp_half(g_, u_, xh_down, n * n_ff, eff_clamp, st_) &&
                        poly::metal_dense_a10_q4k_n16_mul_f16(
                            down.p, xh_down, y, n_ff, down.n_out, n, down.scale, st_)) {
                        return true;
                    }
                }
            }
        }
        if (!w4_fused_r32 && n <= 64 && xh != nullptr && h_fits &&
            poly::metal_dense_a10_q4k_n16_gu_swiglu_f16(gate.p, up.p, xh, h_, n_in, n_ff, n, st_) &&
            poly::metal_dense_a10_q4k_n16_mul_f16(down.p, h_, y, n_ff, down.n_out, n, down.scale, st_)) {
            return true;
        }
    }
    if (!any_n16 && !opt_.dump && opt_.metal_optimize &&
        metal_detail::is_apple10_verified_tier(metal_detail::hw_topo()) &&
        poly::metal_dense_a10_enabled() && poly::metal_dense_a10_q4k_wide_enabled() &&
        n >= 17 && n <= 64 && !gelu && no_clamp &&
        gate.p != nullptr && up.p != nullptr && down.p != nullptr &&
        (int) gate.type == 12 && (int) up.type == 12 && (int) down.type == 12 &&
        gate.scale == 1.0f && up.scale == 1.0f &&
        gate.n_in == n_in && up.n_in == n_in &&
        gate.n_out == n_ff && up.n_out == n_ff &&
        g_ != nullptr && u_ != nullptr && buf_rows_ >= n &&
        ((reinterpret_cast<uintptr_t>(down.p) & 15u) == 0u) &&
        poly::metal_dense_a10_q4k_hoist_gu_swiglu_supported(
            (int) gate.type, (int) up.type, (int) down.type, n_in, n_ff, down.n_out, n)) {
        const void* xh = (xq_is_half && xq != nullptr) ? xq : prepare_a10_half_x(x, n_in, n);
        void* xh_down = poly::metal_dense_a10_xh_buf(n_ff, n, /*use_sh_slot=*/true, st_);
        if (xh != nullptr && xh_down != nullptr && xh_down != xh) {
            const void* ws[2] = {gate.p, up.p};
            float* ys[2] = {g_, u_};
            const int n_outs[2] = {n_ff, n_ff};
            if (poly::metal_dense_a10_mul_many_f16(12, ws, xh, ys, n_outs, 2, n_in, n, st_)) {
                drop_held_x();
                if (swiglu_clamp_half(g_, u_, xh_down, n * n_ff, eff_clamp, st_) &&
                    poly::metal_dense_a10_q4k_hoist_mul_f16(
                        down.p, xh_down, y, n_ff, down.n_out, n, down.scale, st_)) {
                    return true;
                }
            }
        }
    }
    if (!any_n16 && !opt_.dump && opt_.metal_optimize && !gelu && no_clamp && h_ != nullptr && buf_rows_ >= n &&
        gate.p != nullptr && up.p != nullptr && down.p != nullptr &&
        gate.n_in == up.n_in && gate.n_out == n_ff && up.n_out == n_ff &&
        gate.scale == 1.0f && up.scale == 1.0f &&
        poly::metal_dense_a10_q4k_hoist_gu_swiglu_supported(
            (int) gate.type, (int) up.type, (int) down.type, n_in, n_ff, down.n_out, n)) {
        const void* xh = (xq_is_half && xq != nullptr) ? xq : prepare_a10_half_x(x, n_in, n);
        if (poly::metal_dense_a10_q4k_hoist_gu_swiglu_f16(
                gate.p, up.p, x, xh, h_, n_in, n_ff, n, st_) &&
            poly::metal_dense_a10_q4k_hoist_mul_f16(
                down.p, h_, y, n_ff, down.n_out, n, down.scale, st_)) {
            return true;
        }
    }
    if (down_n16) {
        // Planar Q4_K_N16 down weights cannot use native Q8_1 MMVQ; run generic path via lin_raw(Q4_K_N16),
        // fusing SwiGLU/GeGLU directly to FP16 mqx_ for prefill (n >= kStageRows) to avoid FP32 h_ round-trip.
        lin_pair(gate, up, x, g_, u_, n, xq, xq_is_half);
        if (!opt_.dump && !in_step_ && !recording_ && n >= kStageRows && mmq_ != nullptr &&
            !prompt_lent_ && !work_lent_ && mm_rows_active(n_ff)) {
            ensure_metal_mqx_buffer(n);
        }
        const bool down_takes_half =
            !opt_.dump && !in_step_ && !recording_ && n >= kStageRows &&
            mmq_ != nullptr && mqx_ != nullptr && !prompt_lent_ && !work_lent_ &&
            mm_rows_active(n_ff) &&
            (size_t) n * (size_t) n_ff * sizeof(uint16_t) <= mqx_bytes_ &&
            (int64_t) n * (int64_t) n_ff <= (int64_t) INT32_MAX &&
            down.p != nullptr && down.type != kTypeF32 && down.type != kTypeBF16 &&
            Mmq::fits((int) down.type, down.n_out, down.n_in) &&
            !(half_sum_guard_ && Mmq::half_sums((int) down.type));
        if (down_takes_half) {
            drop_held_x();
            if (gelu) {
                metal_detail::geglu_half(g_, u_, static_cast<uint16_t*>(mqx_), (int64_t) n * (int64_t) n_ff, st_);
                lin_half(down, h_, y, n, mqx_);
                return true;
            }
            if (swiglu_clamp_half(g_, u_, mqx_, n * n_ff, eff_clamp, st_)) {
                lin_half(down, h_, y, n, mqx_);
                return true;
            }
        }
        if (gelu) geglu(g_, u_, h_, n * n_ff, st_);
        else swiglu_clamp(g_, u_, h_, n * n_ff, eff_clamp, st_);
        lin(down, h_, y, n);
        return true;
    }
    return false;
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (!recording_ && !opt_.dump && !gelu && no_clamp &&
        g_ != nullptr && u_ != nullptr && buf_rows_ >= n &&
        gate.n_in == n_in && up.n_in == n_in &&
        gate.n_out == n_ff && up.n_out == n_ff &&
        nvfp4_prefill::takes((int) gate.type, n_in, n_ff, n) &&
        nvfp4_prefill::takes((int) up.type, n_in, n_ff, n) &&
        nvfp4_prefill::takes((int) down.type, n_ff, down.n_out, n)) {
        nvfp4_prefill_dirty_ = true;
        const size_t gu_bytes = (size_t) buf_rows_ * (size_t) n_ff * sizeof(float);
        const uint64_t ep = same_x_ > 0 ? nvfp4_same_x_epoch() : 0;
        if (nvfp4_prefill::run_ffn_swiglu(
                (int) gate.type, gate.p, gate.scale,
                (int) up.type, up.p, up.scale,
                (int) down.type, down.p, down.scale,
                x, g_, gu_bytes, u_, gu_bytes, y,
                n_in, n_ff, down.n_out, n, st_, ep)) {
            return true;
        }
    }
    bool gu_done = false;
    if (q8_req_gsize > 0 && !recording_ && !opt_.dump && !draft_graph_rec_ &&
        !(in_step_ && cuda_step_r64_active() && n <= cuda_step_r64_cap()) &&
        dense_tc_ != nullptr && g_ != nullptr && u_ != nullptr && buf_rows_ >= n &&
        gate.p != nullptr && up.p != nullptr &&
        gate.n_in == n_in && up.n_in == n_in && gate.n_out == n_ff && up.n_out == n_ff) {
        gu_done = dense_tc_->mul_pair_q8_requant_prepared_act(
            (int) gate.type, gate.p, gate.scale, n_ff,
            (int) up.type, up.p, up.scale, n_ff,
            n_in, g_, u_, n, q8_req_gsize, st_);
    }
    const bool step_wide_nv4 =
        in_step_ && ((cuda_step_r64_active() && n <= cuda_step_r64_cap()) || (ro_step_verify_ && n <= 64));
    if (!gu_done) {
        materialize_deferred_xn(x, n);
        const void* const gu_xq = xq_is_half ? nullptr : xq;
        const bool nv4_r64_gu =
            step_wide_nv4 && gate.p != nullptr && up.p != nullptr &&
            gate.type == kTypeNVFP4 && up.type == kTypeNVFP4 &&
            wide_mmvq::nvfp4_ro_step_wide_eligible(
                (int) gate.type, n_in, n, opt_.dump, wide_mmvq::enabled(), wide_mmvq::device_supported(),
                nvfp4_prefill::takes((int) gate.type, n_in, n_ff, n) ||
                    nvfp4_prefill::takes((int) up.type, n_in, n_ff, n),
                ((reinterpret_cast<uintptr_t>(gate.p) | reinterpret_cast<uintptr_t>(up.p)) & 3u) == 0u,
                q8_ != nullptr && (size_t) n * kernels::native_q8_1_bytes(n_in) <= q8_bytes_);
        if (!opt_.dump && n >= 2 && (n < kStageRows || nv4_r64_gu) &&
            (gu_xq != nullptr || nv4_r64_gu) &&
            gate.p != nullptr && up.p != nullptr &&
            gate.type == up.type &&
            gate.n_in == n_in && up.n_in == n_in &&
            gate.n_out == n_ff && up.n_out == n_ff &&
            wide_mmvq::enabled() && wide_mmvq::fast_wide_explicit_enabled()) {
            const void* many_xq = gu_xq;
            if (many_xq == nullptr && nv4_r64_gu && wide_mmvq::device_supported()) {
                kernels::native_quantize_q8_1(x, q8_, n_in * n, 1, st_);
                many_xq = q8_;
            }
            if (many_xq != nullptr) {
                const wide_mmvq::ManySeg segs[2] = {
                    {gate.p, g_, n_ff, gate.scale},
                    {up.p, u_, n_ff, up.scale},
                };
                gu_done = wide_mmvq::run_many((int) gate.type, segs, 2, many_xq, n_in, n, st_);
            }
        }
        if (!gu_done) lin_pair(gate, up, x, g_, u_, n, gu_xq);
    }
    if (!recording_ && !opt_.dump && !gelu && no_clamp &&
        nvfp4_prefill::takes((int) down.type, n_ff, down.n_out, n)) {
        nvfp4_prefill_dirty_ = true;
        if (nvfp4_prefill::run_swiglu_down((int) down.type, down.p, g_, u_, y, n_ff, down.n_out, n, st_, down.scale)) {
            return true;
        }
    }
    const bool nv4_r64_down =
        step_wide_nv4 && down.p != nullptr &&
        wide_mmvq::nvfp4_ro_step_wide_eligible(
            (int) down.type, n_ff, n, opt_.dump, wide_mmvq::enabled(), wide_mmvq::device_supported(),
            nvfp4_prefill::takes((int) down.type, n_ff, down.n_out, n),
            (reinterpret_cast<uintptr_t>(down.p) & 3u) == 0u,
            q8_ != nullptr && (size_t) n * kernels::native_q8_1_bytes(n_ff) <= q8_bytes_);
    if (!recording_ && !opt_.dump && !draft_graph_rec_ && !nv4_r64_down &&
        !(in_step_ && cuda_step_r64_active() && n <= cuda_step_r64_cap()) &&
        !gelu && down.p != nullptr &&
        g_ != nullptr && u_ != nullptr && buf_rows_ >= n &&
        dense_tc_ != nullptr && DenseTc::enabled() && DenseTc::q8_requant_enabled() &&
        DenseTc::is_q8_requant_type((int) down.type) && n >= DenseTc::q8_requant_min_rows() &&
        dense_tc_->supported((int) down.type, n_ff, down.n_out, n) &&
        !nvfp4_prefill::takes((int) down.type, n_ff, down.n_out, n)) {
        const int gsize_dn = DenseTc::effective_q8_requant_grp((int) down.type, n_ff, n);
        if (void* q8_act_dn = dense_tc_->prepare_q8_requant_act(n, n_ff, gsize_dn, st_)) {
            prefill_q8::swiglu_clamp_quantize_q8(g_, u_, n, n_ff, eff_clamp, gsize_dn, q8_act_dn, st_);
            if (dense_tc_->mul_q8_requant_prepared_act((int) down.type, down.p, down.scale, n_ff, down.n_out,
                                                       y, n, gsize_dn, st_)) {
                return true;
            }
        }
    }
    const bool down_q8_ok =
        !opt_.dump && !gelu && no_clamp && n >= 1 && (n < kStageRows || nv4_r64_down) &&
        wide_mmvq::enabled() && wide_mmvq::fast_wide_explicit_enabled() &&
        down.p != nullptr &&
        down.type != kTypeF32 && down.type != kTypeBF16 &&
        kernels::native_mmvq_supported((int) down.type) &&
        !(dense_tc_ && !recording_ && !draft_graph_rec_ && !nv4_r64_down &&
          !(in_step_ && cuda_step_r64_active() && n <= cuda_step_r64_cap()) &&
          dense_tc_->supported((int) down.type, n_ff, down.n_out, n)) &&
        (n_ff % 32) == 0 && (int64_t) n_ff * (int64_t) n <= (int64_t) INT32_MAX &&
        q8_ != nullptr && (size_t) n * kernels::native_q8_1_bytes(n_ff) <= q8_bytes_;
    if (down_q8_ok) {
        kernels::native_swiglu_quantize_q8_1(g_, u_, q8_, n_ff * n, 1, st_);
        if (down.scale != 1.0f &&
            wide_mmvq::run((int) down.type, down.p, q8_, y, n_ff, down.n_out, n, st_, true, down.scale)) {
            return true;
        }
        lin(down, h_, y, n, q8_);
        return true;
    }
    if (gelu) geglu(g_, u_, h_, n * n_ff, st_);
    else swiglu_clamp(g_, u_, h_, n * n_ff, eff_clamp, st_);
    lin(down, h_, y, n);
    return true;
#else
    (void) gate; (void) up; (void) down; (void) x; (void) xq; (void) xq_is_half;
    (void) y; (void) n; (void) gelu; (void) clamp; (void) q8_req_gsize;
    (void) n_in; (void) n_ff; (void) eff_clamp;
    return false;
#endif
}

bool Engine::try_lin_raw_muse_pre(const Dev& w, const float* x, float* y, int n, int rows_per_x) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!recording_ && !opt_.dump && (rows_per_x == 0 || rows_per_x == w.n_out) &&
        nvfp4_prefill::takes((int) w.type, w.n_in, w.n_out, n)) {
        nvfp4_prefill_dirty_ = true;
        const uint64_t ep = same_x_ > 0 ? nvfp4_same_x_epoch() : 0;
        if (nvfp4_prefill::run((int) w.type, w.p, x, y, w.n_in, w.n_out, n, st_, ep, 1.0f)) return true;
    }
    materialize_deferred_xn(x, n);
    return false;
#else
    (void) w; (void) x; (void) y; (void) n; (void) rows_per_x;
    return false;
#endif
}

bool Engine::try_lin_raw_muse_metal(const Dev& w, const float* x, float* y, int n, const void* xq, int rows_per_x,
                                    bool xq_is_half) {
#if defined(STRATA_GPU_METAL)
    if (__builtin_expect((int) w.type == 12 && w.p != nullptr && poly::metal_planar_pack_registry_active() &&
                         poly::metal_planar_pack_query(w.p) == poly::PlanarPackFormat::Q4_K_N16,
                         0)) {
        if (rows_per_x != 0 && rows_per_x != w.n_out) {
            poly::metal_planar_q4k_n16_abort_unsupported("Engine::lin_raw(grouped)", w.p);
        }
        if (n >= 1 && n <= 64) {
            const void* xh = (xq_is_half && xq != nullptr) ? xq : prepare_a10_half_x(x, w.n_in, n);
            if (!xh && same_x_ > 0 && held_x_ == x && held_xq_ != nullptr &&
                held_cols_ == w.n_in && held_n_ == n && mm_rows_active(w.n_in)) {
                xh = held_xq_;
            }
            if (!xh && x != nullptr && metal_parallel_depth_ == 0) {
                xh = poly::metal_dense_a10_to_half(x, w.n_in, n, st_, /*use_sh_slot=*/true);
            }
            if (!xh && x != nullptr && metal_parallel_depth_ == 0 && n >= kStageRows) {
                xh = prepare_half_x(x, w.n_in, n, /*require_mm_rows=*/false);
            }
            if (!xh || !poly::metal_dense_a10_q4k_n16_mul_f16(
                           w.p, xh, y, w.n_in, w.n_out, n, /*scale=*/1.0f, st_)) {
                poly::metal_planar_q4k_n16_abort_unsupported("Engine::lin_raw(n<=64)", w.p);
            }
            return true;
        }
        const int n16_max_r = poly::metal_dense_a10_q4k_n16_max_rows_now();
        if (n > 64 && n <= n16_max_r && w.n_out < 65536 && (w.n_out % 64) == 0) {
            const void* xh = (xq_is_half && xq != nullptr) ? xq : prepare_a10_half_x(x, w.n_in, n);
            if (!xh && same_x_ > 0 && held_x_ == x && held_xq_ != nullptr &&
                held_cols_ == w.n_in && held_n_ == n && mm_rows_active(w.n_in)) {
                xh = held_xq_;
            }
            if (!xh && x != nullptr && metal_parallel_depth_ == 0 && n >= kStageRows &&
                !prompt_lent_ && !work_lent_ && (!recording_ || mqx_ != nullptr)) {
                xh = prepare_half_x(x, w.n_in, n, /*require_mm_rows=*/false);
            }
            if (xh != nullptr && poly::metal_dense_a10_q4k_n16_mul_f16(
                                     w.p, xh, y, w.n_in, w.n_out, n, /*scale=*/1.0f, st_)) {
                return true;
            }
        }
        if (!mmq_ || prompt_lent_ || work_lent_) {
            poly::metal_planar_q4k_n16_abort_unsupported("Engine::lin_raw(n>64 mmq unavailable)", w.p);
        }
        const bool keep = quantize_once() && same_x_ > 0;
        const void* x_in = nullptr;
        if (xq_is_half && xq != nullptr) {
            x_in = xq;
        } else if (keep && held_x_ == x && held_xq_ != nullptr &&
                   held_cols_ == w.n_in && held_n_ == n && mm_rows_active(w.n_in)) {
            x_in = held_xq_;
        } else {
            x_in = prepare_half_x(x, w.n_in, n, /*require_mm_rows=*/false);
            if (x_in != nullptr && keep) {
                held_x_ = x;
                held_xq_ = x_in;
                held_cols_ = w.n_in;
                held_n_ = n;
                held_type_ = (int) w.type;
            }
        }
        if (!x_in) {
            poly::metal_planar_q4k_n16_abort_unsupported("Engine::lin_raw(n>64 x_in)", w.p);
        }
        mmq_->mul(w.p, 12, w.n_out, w.n_in, 0, 1, x_in, nullptr, nullptr, n, n, y, w.n_out, st_);
        return true;
    }
    if (opt_.metal_optimize && n >= 17 && n <= 64 && (int) w.type == 12 &&
        (xq == nullptr || xq_is_half || (xq == xq_ && x == xn_)) &&
        (rows_per_x == 0 || rows_per_x == w.n_out) &&
        w.scale == 1.0f && w.p != nullptr &&
        poly::metal_dense_a10_q4k_wide_enabled() &&
        poly::metal_dense_a10_fits(12, w.n_in, w.n_out, n)) {
        const void* xh = (xq_is_half && xq) ? xq : prepare_a10_half_x(x, w.n_in, n);
        if (xh && poly::metal_dense_a10_mul_f16(12, w.p, xh, y, w.n_in, w.n_out, n, st_)) {
            return true;
        }
    }
    return false;
#else
    (void) w; (void) x; (void) y; (void) n; (void) xq; (void) rows_per_x; (void) xq_is_half;
    return false;
#endif
}

bool Engine::check_run_muse_skip_sync(const int32_t* tokens, int n) const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    return !pass_ && n >= 256 && !opt_.dump && n_swap_ == 0 && !tree_verify_ && !windowed_ && !ro_verify_ &&
           can_gpu_embed_rows(tokens, pos_, n);
#else
    (void) tokens; (void) n;
    return false;
#endif
}

bool Engine::try_run_muse_gpu_embed(const int32_t* tokens, int n, bool skipped_eval_sync) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    bool used_gpu_embed = false;
    if (skipped_eval_sync) {
        used_gpu_embed = try_gpu_embed_rows(tokens, pos_, n, r_);
        if (!used_gpu_embed) {
            sync_st("eval");
        }
    }
#if !defined(STRATA_USE_HIP)
    if (!used_gpu_embed && !pass_ && use_cuda_solo_gpu_embed() && n < kStageRows && d_tok_embd_ && d_tok_ids_ &&
        h_tok_ids_ && n <= tok_ids_cap_) {
        bool ok = true;
        for (int t = 0; t < n; ++t) {
            if (image_at(pos_ + t)) {
                ok = false;
                break;
            }
            if (tokens[t] < 0 || tokens[t] >= n_vocab_)
                throw std::runtime_error("a token id is outside the vocabulary");
        }
        if (ok) {
            std::memcpy(h_tok_ids_, tokens, (size_t) n * sizeof(int32_t));
            copy2(h_tok_ids_, d_tok_ids_, n, nullptr, nullptr, 0, st_);
            mark_hr_copy();
            if (tok_type_ == kTypeNVFP4) {
                cuda_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, r_, n_embd_,
                                  streams(), n, embed_scale(), st_);
            } else {
                q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, r_, n_embd_,
                                streams(), n, embed_scale(), st_);
            }
            used_gpu_embed = true;
        }
    }
#endif
    return used_gpu_embed;
#else
    (void) tokens; (void) n; (void) skipped_eval_sync;
    return false;
#endif
}

bool Engine::muse_cuda_mmq_small_ok(const Dev& w, int n) const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (n >= kStageRows) return true;
    const int mmq_min = std::clamp(cuda_mmq_min_rows(w), 1, kStageRows);
    return n >= mmq_min && !prompt_lent_ && !work_lent_ && mqx_ != nullptr &&
           Mmq::int8((int) w.type, w.n_in) &&
           Mmq::q8_bytes((int64_t) n, (int64_t) w.n_in) <= mqx_bytes_;
#else
    (void) w;
    return n >= kStageRows;
#endif
}

bool Engine::nv4_ro_step_wide_eligible(const Dev& w, int n) const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    return w.p != nullptr &&
           wide_mmvq::nvfp4_ro_step_wide_eligible(
               (int) w.type, w.n_in, n, opt_.dump, wide_mmvq::enabled(), wide_mmvq::device_supported(),
               nvfp4_prefill::takes((int) w.type, w.n_in, w.n_out, n),
               (reinterpret_cast<uintptr_t>(w.p) & 3u) == 0u,
               q8_ != nullptr && n >= 0 && (size_t) n * kernels::native_q8_1_bytes(w.n_in) <= q8_bytes_);
#else
    (void) w;
    (void) n;
    return false;
#endif
}

bool Engine::nv4_ro_step_wide_pair_eligible(const Dev& w1, const Dev& w2, int n) const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    return w1.p != nullptr && w2.p != nullptr && w1.n_in == w2.n_in &&
           w1.type == kTypeNVFP4 && w2.type == kTypeNVFP4 &&
           wide_mmvq::nvfp4_ro_step_wide_eligible(
               (int) w1.type, w1.n_in, n, opt_.dump, wide_mmvq::enabled(), wide_mmvq::device_supported(),
               nvfp4_prefill::takes((int) w1.type, w1.n_in, w1.n_out, n) ||
                   nvfp4_prefill::takes((int) w2.type, w2.n_in, w2.n_out, n),
               ((reinterpret_cast<uintptr_t>(w1.p) | reinterpret_cast<uintptr_t>(w2.p)) & 3u) == 0u,
               q8_ != nullptr && n >= 0 && (size_t) n * kernels::native_q8_1_bytes(w1.n_in) <= q8_bytes_);
#else
    (void) w1;
    (void) w2;
    (void) n;
    return false;
#endif
}

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
bool Engine::cuda_full_graph_gpu_embed_ready() const noexcept {
#if !defined(STRATA_USE_HIP)
    return use_cuda_solo_gpu_embed() &&
           d_tok_embd_ != nullptr && d_tok_ids_ != nullptr && h_tok_ids_ != nullptr && tok_ids_cap_ >= 1;
#else
    return false;
#endif
}

void Engine::cuda_full_graph_emit_embed(const void* h_extra, void* d_extra, int extra_words, int at_words) {
#if !defined(STRATA_USE_HIP)
    if (h_extra && d_extra && extra_words > 0) {
        copy3(h_tok_ids_, d_tok_ids_, 1, h_at_, at_, at_words, h_extra, d_extra, extra_words, st_);
    } else {
        copy2(h_tok_ids_, d_tok_ids_, 1, h_at_, at_, at_words, st_);
    }
    if (tok_type_ == kTypeNVFP4) {
        cuda_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, r_, n_embd_,
                          streams(), 1, embed_scale(), st_);
    } else {
        q4_embed_gather(d_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, d_tok_ids_, r_, n_embd_,
                        streams(), 1, embed_scale(), st_);
    }
#else
    (void) h_extra; (void) d_extra; (void) extra_words; (void) at_words;
#endif
}
#endif

#if defined(STRATA_GPU_METAL)
Engine::MetalMuseLoadGuard::MetalMuseLoadGuard(Engine* e) noexcept
    : self(e), is_root(e != nullptr && !(e->split_ && (e->workers_ != nullptr || e->lo_ > 0))) {}

void Engine::MetalMuseLoadGuard::arm_arch(const Shards& gg) noexcept {
    if (!is_root || !self) return;
    const MetaValue* arch = gg.get("general.architecture");
    const bool is_muse = arch && (arch->s == "muse-glimmer" || arch->s == "muse_glimmer");
    if (!armed) {
        had_prev = self->owns_metal_muse_glimmer_ && metal_detail::find_metal_muse_glimmer_owner(self, prev);
        armed = true;
    }
    metal_detail::register_metal_muse_glimmer_owner(self, is_muse);
}

void Engine::MetalMuseLoadGuard::commit() noexcept {
    if (is_root && self) {
        self->owns_metal_muse_glimmer_ = true;
        armed = false;
    }
}

Engine::MetalMuseLoadGuard::~MetalMuseLoadGuard() {
    if (!armed || !self) return;
    if (had_prev) metal_detail::register_metal_muse_glimmer_owner(self, prev);
    else metal_detail::unregister_metal_muse_glimmer_owner(self);
}

bool Engine::try_upload_metal_planar_q4k_n16(const TensorInfo* t, const std::string& name, uint32_t type, int64_t n_in,
                                             int64_t n_out, size_t bytes, const Dev& d, bool& drop_handled) {
    drop_handled = false;
    if (type == 12u /* GGML_TYPE_Q4_K */ && opt_.metal_optimize && opt_.dense_requant.empty() && !split_ &&
        allow_planar_q4k_n16_tensor(name) &&
        (name != "output.weight" || t->name == "output.weight") &&
        metal_planar_q4k_n16_shape_eligible(n_in, n_out) &&
        (reinterpret_cast<uintptr_t>(d.p) & 15ULL) == 0ULL &&
        bytes == size_t(n_out) * size_t(n_in / 256) * 144ULL &&
        metal_muse_planar_q4k_n16_enabled()) {
        if (void* hp = gpu::host_view(d.p)) {
            const auto t0 = std::chrono::steady_clock::now();
            repack_q4_k_to_n16_cpu_mt(home(*t).data(*t), hp, n_in, n_out);
            planar_q4k_n16_ms_ +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
            metal_planar_pack_register(d.p, bytes, PlanarPackFormat::Q4_K_N16, n_in, n_out);
            ++planar_q4k_n16_tensors_;
            planar_q4k_n16_bytes_ += bytes;
            if (opt_.metal_balanced) {
                if (metal_dense_batch_drop_) {
                    metal_dense_record_drop(home(*t).data(*t), bytes);
                    drop_handled = true;
                } else {
                    engine_detail::drop_file_pages(home(*t).data(*t), bytes);
                }
            }
            return true;
        }
    }
    return false;
}

void Engine::resolve_metal_muse_kv_format() {
    if (opt_.kv_format != KvFmt::kAuto) return;
    const MetaValue* arch = gg_->get("general.architecture");
    if (!opt_.basinkv && arch && (arch->s == "muse-glimmer" || arch->s == "muse_glimmer")) {
        const MetaValue* heads = meta_in(*gg_, "attention.head_count_kv");
        const MetaValue* hq = meta_in(*gg_, "attention.head_count");
        const MetaValue* emb = meta_in(*gg_, "embedding_length");
        const MetaValue* key = meta_in(*gg_, "attention.key_length");
        const MetaValue* value = meta_in(*gg_, "attention.value_length");
        const uint64_t n_kv = heads ? heads->u : (hq ? hq->u : 0);
        const uint64_t k_dim = key ? key->u : (emb && hq && hq->u > 0 ? emb->u / hq->u : 0);
        const uint64_t v_dim = value ? value->u : k_dim;
        opt_.kv_format = n_kv > 0 && k_dim > 0 && k_dim % 32 == 0 && v_dim == k_dim
                             ? KvFmt::kQ8_0 : KvFmt::kFp16;
    }
}
#endif

bool Engine::dense_vram_elastic() const noexcept {
    if (n_moe_ != 0) return false;
#if defined(STRATA_GPU_METAL)
    const bool local_elastic = true;
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
      !defined(__HIP_PLATFORM_AMD__)
    const bool local_elastic = dense_vmm_.active() || arch_dense_vram_elastic();
#else
    const bool local_elastic = false;
#endif
    return local_elastic && (!next_ || next_->dense_vram_elastic());
}

void Engine::sync_dense_restore_pending() noexcept {
    if (next_) next_->sync_dense_restore_pending();
    dense_restore_pending_ =
        (dense_shed_bytes_ > 0 || arch_dense_needs_restore() || (next_ && next_->dense_restore_pending_));
}

void Engine::invalidate_dense_graphs() {
    for (void* g : graphs_) {
        phase_prof_unregister_graph_work(g);
        ck(cudaGraphExecDestroy((cudaGraphExec_t) g), "invalidating dense graphs");
    }
    graphs_.clear();
    clear_arch_graphs();
    on_drop_recordings();
    for (Layer& l : layers_) {
        l.heads.clear();
        l.shared.clear();
        l.tail.clear();
        l.card_moe.clear();
        l.rows_heads.clear();
        l.rows_tails.clear();
        l.card = -1;
    }
    passes_.clear();
    pass_used_.clear();
    full_eval_passes_.clear();
    full_window_passes_.clear();
    full_graph_synced_ = false;
    step_passes_.clear();
    step_wkey_hits_.clear();
    step_used_.clear();
    rec_made_.clear();
#if defined(STRATA_GPU_METAL)
    st_host_srcs_idle_ = false;
    metal_bell_chunk_slots_.clear();
#endif
#if defined(STRATA_USE_HIP)
    hip_draft_graphs_.clear();
#endif
    tail_ = tail_picks_ = tail_picks_logits_ = tail_topk_ = nullptr;
    for (Seq& q : seqs_) {
        q.heads.clear();
        q.passes.clear();
        q.pass_used.clear();
        q.full_eval_passes.clear();
        q.full_window_passes.clear();
        q.tail = q.tail_picks = q.tail_picks_logits = q.tail_topk = nullptr;
    }
    recorded_ = false;
}

void Engine::ensure_dense_resident_or_throw() {
    if (!dense_restore_pending_) return;
    resize_cache(-1, /*vision_return=*/true, /*defer_grow=*/false);
    sync_dense_restore_pending();
    if (dense_restore_pending_) {
        throw std::runtime_error("dense VRAM state remains shed or suspended (" +
                                 std::to_string(dense_shed_bytes() >> 20) +
                                 " MiB); cannot execute forward pass");
    }
}

void Engine::resize_dense_vram(int mib, bool vision_return) {
    if (n_moe_ != 0) return;
    struct ShedSyncGuard {
        Engine& e;
        ~ShedSyncGuard() noexcept {
            e.dense_shed_bytes_ = e.dense_vmm_.shed_bytes() + e.arch_dense_shed_bytes();
            e.sync_dense_restore_pending();
        }
    } shed_sync{*this};

    OnCard here(device_, split_);
    for (void* s : {st_, up_, rs_, swap_st_, side_st_}) {
        if (s) ck(cudaStreamSynchronize(cs(s)), "dense elastic stream sync");
    }
    sync_arch_streams();

    const int prev_reserve_mib = reserve_mib_;
    const int base_mib = asked_reserve_mib_ >= 0 ? std::max(asked_reserve_mib_, 256) : 256;
    const int target_mib = (mib < 0) ? base_mib : mib;
    const bool has_pending = (dense_shed_bytes_ > 0 || arch_dense_needs_restore() || dense_elastic_tier1_shed_);
    const bool is_restore = vision_return || mib < 0 || (has_pending && target_mib < prev_reserve_mib);

#if defined(STRATA_GPU_METAL)
    opt_.vram_reserve_mib = (mib < 0) ? asked_reserve_mib_ : mib;
    reserve_mib_ = target_mib;
    if (is_restore) {
        dense_elastic_tier1_shed_ = false;
        dense_shed_bytes_ = 0;
        return;
    }
    // Metal Tier-1a: release transient prefill scratch & dense i8 wcache (0 graph cost).
    release_muse_prefill_scratch(false);
    metal_detail::metal_dense_i8_wcache_release_stream(st_);
    dense_elastic_tier1_shed_ = true;
    dense_shed_bytes_ = 0;
    return;
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
      !defined(__HIP_PLATFORM_AMD__)
    if (is_restore) {
        const auto t0 = std::chrono::steady_clock::now();
        const size_t before_shed = dense_shed_bytes_;
        std::string err;
        bool ok = true;
        if (dense_vmm_.active() && dense_vmm_.is_shed()) {
            if (!dense_vmm_.restore_all(st_, nullptr, 0, &err)) ok = false;
        }
        if (ok) {
            if (!restore_arch_dense_vram(st_, &err)) ok = false;
        }
        dense_shed_bytes_ = dense_vmm_.shed_bytes() + arch_dense_shed_bytes();
        if (!ok) {
            throw std::runtime_error("dense VRAM restore failed: " + (err.empty() ? std::string("unknown error") : err));
        }
        dense_elastic_tier1_shed_ = false;
        if (dense_tc_was_kept_ && dense_tc_) {
            dense_tc_->reserve(opt_.prompt_batch);
            dense_tc_was_kept_ = false;
        }
        opt_.vram_reserve_mib = (mib < 0) ? asked_reserve_mib_ : mib;
        reserve_mib_ = target_mib;
        if (before_shed > 0) {
            const double ms = std::chrono::duration<double, std::milli>(
                                  std::chrono::steady_clock::now() - t0)
                                  .count();
            std::fprintf(stderr, "strata-poly: dense VRAM elastic restore: %.1f MiB restored in %.1f ms\n",
                         static_cast<double>(before_shed) / 1048576.0, ms);
        }
        return;
    }

    auto query_free_bytes = [&]() -> uint64_t {
        size_t fb = 0, tb = 0;
        if (cudaMemGetInfo(&fb, &tb) != cudaSuccess) {
            (void) cudaGetLastError();
            return 0;
        }
        if (vram_physical_) fb = sizing_free_bytes(fb);
        fb = cuda_uma_clamp_free(fb, tb);
        fb = wddm_clamp_free_bytes(fb);
        return static_cast<uint64_t>(fb);
    };

    const uint64_t target_reserve_b = static_cast<uint64_t>(std::max(target_mib, 0)) << 20;
    uint64_t free_b = query_free_bytes();
    const size_t tier1a_est =
        (dense_tc_ ? dense_tc_->elastic_scratch_bytes() : 0u) + nvfp4_prefill::scratch_bytes(device_);
    const size_t tier1b_est = arch_dense_tier1b_avail_bytes();
    const size_t dense_avail = dense_vmm_.active() ? dense_vmm_.mapped_bytes() : 0u;
    const size_t nvfp4_avail = arch_dense_tier2_avail_bytes();

    const DenseElasticPlan plan = compute_dense_shed_plan(
        free_b, target_reserve_b, tier1a_est, tier1b_est, dense_avail, nvfp4_avail,
        DenseVmmBacking::kDefaultChunkBytes);

    // Tier-0: live free VRAM already satisfies target_reserve_b (0 ms graph cost, 0 D2H copy).
    if (plan.tier == DenseShedTier::None) {
        opt_.vram_reserve_mib = mib;
        reserve_mib_ = target_mib;
        return;
    }

    const auto t0 = std::chrono::steady_clock::now();

    // Tier-1a: release prefill scratch unconditionally (NEVER invalidates CUDA Graphs).
    if (dense_tc_) {
        if (dense_tc_->release_for_elastic()) dense_tc_was_kept_ = true;
    }
    nvfp4_prefill::force_release_scratch(device_);
    attn_flash128_v2::release_scratch(device_);
    nvfp4_prefill_dirty_ = false;
    flash128_v2_dirty_ = false;
    dense_elastic_tier1_shed_ = true;

    free_b = query_free_bytes();
    if (free_b >= target_reserve_b) {
        dense_shed_bytes_ = dense_vmm_.shed_bytes() + arch_dense_shed_bytes();
        opt_.vram_reserve_mib = mib;
        reserve_mib_ = target_mib;
        return;
    }

    // Tier-1b: invalidate CUDA Graphs + release reconstructible/zero-copy arch scratch & embeds.
    invalidate_dense_graphs();
    const size_t t1b_freed = shed_arch_dense_tier1b(st_);
    dense_shed_bytes_ = dense_vmm_.shed_bytes() + arch_dense_shed_bytes();

    free_b = query_free_bytes();
    if (free_b >= target_reserve_b) {
        opt_.vram_reserve_mib = mib;
        reserve_mib_ = target_mib;
        const double ms = std::chrono::duration<double, std::milli>(
                              std::chrono::steady_clock::now() - t0)
                              .count();
        std::fprintf(stderr,
                     "strata-poly: dense VRAM elastic Tier-1b shed: %.1f MiB freed, free=%llu MiB in %.1f ms\n",
                     static_cast<double>(t1b_freed) / 1048576.0,
                     static_cast<unsigned long long>(free_b >> 20), ms);
        return;
    }

    // Tier-2: shed tail chunks from dense_vmm_ and/or arch NVFP4 arena VMM (D2H + cuMemUnmap/cuMemRelease).
    const DenseElasticPlan p2 = compute_dense_shed_plan(
        free_b, target_reserve_b, 0, 0,
        dense_vmm_.active() ? dense_vmm_.mapped_bytes() : 0u,
        arch_dense_tier2_avail_bytes(),
        DenseVmmBacking::kDefaultChunkBytes);

    size_t t2_shed = 0;
    auto cb = [&]() { invalidate_dense_graphs(); };
    if (p2.shed_dense_bytes > 0 && dense_vmm_.active()) {
        t2_shed += dense_vmm_.shed_tail_bytes(p2.shed_dense_bytes, st_, cb);
    }
    if (p2.shed_nvfp4_bytes > 0) {
        t2_shed += shed_arch_dense_tier2(p2.shed_nvfp4_bytes, st_, cb);
    }
    dense_shed_bytes_ = dense_vmm_.shed_bytes() + arch_dense_shed_bytes();
    opt_.vram_reserve_mib = mib;
    reserve_mib_ = target_mib;

    const uint64_t after_free_b = query_free_bytes();
    const double ms = std::chrono::duration<double, std::milli>(
                          std::chrono::steady_clock::now() - t0)
                          .count();
    std::fprintf(stderr,
                 "strata-poly: dense VRAM elastic Tier-2 shed: t1b=%.1f MiB t2=%.1f MiB total_shed=%.1f MiB "
                 "free=%llu MiB in %.1f ms\n",
                 static_cast<double>(t1b_freed) / 1048576.0,
                 static_cast<double>(t2_shed) / 1048576.0,
                 static_cast<double>(dense_shed_bytes_) / 1048576.0,
                 static_cast<unsigned long long>(after_free_b >> 20), ms);
#else
    (void) prev_reserve_mib;
    (void) is_restore;
    opt_.vram_reserve_mib = (mib < 0) ? asked_reserve_mib_ : mib;
    reserve_mib_ = target_mib;
#endif
}

}  // namespace strata::poly
