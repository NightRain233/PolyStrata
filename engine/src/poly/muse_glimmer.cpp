// src/poly/muse_glimmer.cpp - Meta Muse Glimmer 1.5 dense hybrid SWA/Global Transformer
// (lifecycle, geometry/weight loading, DFlash2 drafter wiring, tier defaults & output head).
// Mathematical reference: strata-llama src/models/muse-glimmer.cpp and LLM_ARCH_MUSE_GLIMMER in llama-model.cpp.
#include "muse_glimmer.hpp"

#include "fattn.hpp"
#include "gguf_types.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "muse_nvfp4_d128.hpp"
#include "poly_env.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_ple_mtp.hpp"
#include "runtime.hpp"
#include "vram_physical.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#if defined(STRATA_GPU_METAL)
#include "../../metal/src/poly/attn_q8_mpp.hpp"
#include "../../metal/src/poly/dense_a10.hpp"
#include "../../metal/src/poly/df2_batch_a10.hpp"
#include "../../metal/src/poly/dflash2_a10_test.hpp"
#include "../../metal/src/poly/hw_topo.hpp"
#include "../../metal/src/poly/muse_attn_batch_a10.hpp"
#include "../../metal/src/poly/quantized.hpp"
#include "../../metal/src/poly/repack.hpp"
#include "muse_batch_df2_metal.hpp"
#elif !defined(STRATA_GPU_SYCL)
#if !defined(STRATA_USE_HIP)
#include "attn_flash128_v2.hpp"
#include "canon_wkey.hpp"
#include "cuda_hw_topo.hpp"
#include "dense_tc.hpp"
#include "draft_head_screen.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_q8_gemm.hpp"
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
#include "muse_batch_df2_cuda.hpp"
#endif
#endif
#include "wide_mmvq.hpp"
#endif

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <utility>

namespace strata::poly {
namespace {

std::atomic<int> g_muse_kv_cow_override{-1};
std::atomic<int> g_muse_pack_prefill_override{-1};
std::atomic<int> g_muse_df2_gpu_ring_override{-1};
std::atomic<int> g_muse_df2_gpu_embed_override{-1};
std::atomic<int> g_muse_fuse_norm_override{-1};
#if defined(STRATA_GPU_METAL)
std::atomic<int> g_muse_metal_tree16_mode{-1};
std::atomic<int> g_muse_metal_tree16_max_n{0};
std::atomic<int> g_muse_metal_tree16_width{0};
std::atomic<int> g_muse_metal_tree16_decay_milli{0};
#endif

bool is_int_or_bool(MetaType t) {
    switch (t) {
    case MetaType::BOOL:
    case MetaType::U8:
    case MetaType::I8:
    case MetaType::U16:
    case MetaType::I16:
    case MetaType::U32:
    case MetaType::I32:
    case MetaType::U64:
    case MetaType::I64:
        return true;
    default:
        return false;
    }
}

int64_t muse_df2_bind_rows(int64_t n_vocab, int opt_draft_vocab) {
    int64_t bind_rows = n_vocab;
    if (const char* dv = env::env_nonempty_str("STRATA_POLY_DF2_VOCAB")) {
        const int v = std::atoi(dv);
        if (v > 0 && v < n_vocab) bind_rows = v;
    } else if (opt_draft_vocab > 0 && opt_draft_vocab < n_vocab) {
        bind_rows = opt_draft_vocab;
    }
    return bind_rows;
}

}  // namespace

MuseGlimmer::~MuseGlimmer() {
    if (st_) (void) cudaStreamSynchronize(cs(st_));
    if (df2_ && df2_->rounds > 0) {
        if (df2_->batch_calls > 0) {
            if (df2_->ms_gpu > 0.0) {
                std::fprintf(
                    stderr,
                    "strata-poly: MuseGlimmer DFlash2 stats: %lld slot-rounds (%lld batch calls, %.3f ms/call wall, %.3f ms/call gpu, %.3f ms/slot-round wall, %.1f ms ctx)\n",
                    (long long) df2_->rounds, (long long) df2_->batch_calls,
                    df2_->ms_draft / (double) df2_->batch_calls,
                    df2_->ms_gpu / (double) df2_->batch_calls,
                    df2_->ms_draft / (double) df2_->rounds, df2_->ms_ctx);
            } else {
                std::fprintf(
                    stderr,
                    "strata-poly: MuseGlimmer DFlash2 stats: %lld slot-rounds (%lld batch calls, %.3f ms/call wall, %.3f ms/slot-round wall, %.1f ms ctx)\n",
                    (long long) df2_->rounds, (long long) df2_->batch_calls,
                    df2_->ms_draft / (double) df2_->batch_calls,
                    df2_->ms_draft / (double) df2_->rounds, df2_->ms_ctx);
            }
        } else if (df2_->ms_gpu > 0.0) {
            std::fprintf(
                stderr,
                "strata-poly: MuseGlimmer DFlash2 stats: %lld rounds, %.3f ms/round wall (%.3f ms/round gpu, %.1f ms ctx)\n",
                (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds,
                df2_->ms_gpu / (double) df2_->rounds, df2_->ms_ctx);
        } else {
            std::fprintf(stderr,
                         "strata-poly: MuseGlimmer DFlash2 stats: %lld rounds, %.3f ms/round wall (%.1f ms ctx)\n",
                         (long long) df2_->rounds, df2_->ms_draft / (double) df2_->rounds, df2_->ms_ctx);
        }
    }
    if (ev_df2_tap_) {
        cudaEventDestroy((cudaEvent_t) ev_df2_tap_);
        ev_df2_tap_ = nullptr;
    }
#if defined(STRATA_POLY_MUSE_CO_DF2)
    co_df2_active_ = false;
    co_df2_deferred_upload_ = false;
    co_df2_seqs_.clear();
    free_co_df2_dev_buf();
#endif
    df2_.reset();
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (df2_ring_dev_owned_ && d_df2_ring_) {
        (void) cudaSetDevice(device_);
        (void) cudaFree(d_df2_ring_);
        d_df2_ring_ = nullptr;
        df2_ring_dev_owned_ = false;
    }
    if (ev_cuda_tok_ids_) {
        (void) cudaSetDevice(device_);
        (void) cudaEventDestroy((cudaEvent_t) ev_cuda_tok_ids_);
        ev_cuda_tok_ids_ = nullptr;
    }
    if (cuda_d_tok_ids_) {
        (void) cudaSetDevice(device_);
        (void) cudaFree(cuda_d_tok_ids_);
        cuda_d_tok_ids_ = nullptr;
    }
    if (cuda_h_tok_ids_) {
        (void) cudaFreeHost(cuda_h_tok_ids_);
        cuda_h_tok_ids_ = nullptr;
    }
    cuda_tok_ids_cap_ = 0;
    cuda_tok_ids_pending_ = false;
    if (cuda_tok_embd_) {
        if (d_tok_embd_ == cuda_tok_embd_) d_tok_embd_ = nullptr;
        (void) cudaSetDevice(device_);
        if (cuda_tok_embd_vmm_.active()) {
            cuda_tok_embd_vmm_.reset();
        } else {
            (void) cudaFree(cuda_tok_embd_);
        }
        cuda_tok_embd_ = nullptr;
    }
#endif
}

void MuseGlimmer::begin_pass() {
    blocks_.assign(layers_.size(), Block{});
    rope_freqs_ = Dev{};
    rope_freqs_loaded_ = false;
    has_fused_qkv_ = false;
    has_q4k_proj_ = false;
    has_nvfp4_ada_dense_ = false;
    all_blocks_nvfp4_ = false;
    nvfp4_ada_on_ = false;
    n_full_ = 0;
    n_swa_ = 0;
    kv_cow_alloc_latched_ = -1;
    swa_wm_.clear();
#if defined(STRATA_GPU_METAL)
    any_swa_rope_freqs_ = false;
    d_tree16_ = nullptr;
    h_tree16_pin_ = nullptr;
#endif
#if defined(STRATA_POLY_MUSE_CO_DF2)
    df2_step_capture_ = false;
#endif
#if !defined(STRATA_GPU_METAL)
    d_tok_embd_ = nullptr;
    d_tok_ids_ = nullptr;
    h_tok_ids_ = nullptr;
    tok_ids_cap_ = 0;
#endif
    const int pass = (dense_ != nullptr) ? 1 : 0;
    nvfp4_pass_ = pass;
    if (pass == 0) {
        nvfp4_dense_on_ = check_nvfp4_dense_eligible();
        nv4_sm121_pf_ready_ = false;
        nvfp4_head_ = {};
        nvfp4_ctx_.reset();
    }
    if (nvfp4_dense_on_) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        const bool use_nv4_vmm = (n_moe_ == 0 && vmm_ && !opt_.dump);
#else
        const bool use_nv4_vmm = false;
#endif
        nvfp4_ctx_.begin_pass(pass, device_, use_nv4_vmm);
    }
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    df2_seqs_.clear();
    df2_batch_landing_ = nullptr;
    df2_batch_landing_cap_ = 0;
    df2_ring_owner_seq_ = -1;
    df2_ring_cache_.clear();
    df2_ring_save_tmp_.clear();
    df2_ring_cache_clock_ = 0;
#if defined(STRATA_POLY_MUSE_CO_DF2)
    co_df2_active_ = false;
    co_df2_deferred_upload_ = false;
    co_df2_seqs_.clear();
    free_co_df2_dev_buf();
#endif
#endif
}

void MuseGlimmer::set_kv_cow_for_test(int mode) noexcept {
    g_muse_kv_cow_override.store(mode, std::memory_order_relaxed);
}

void MuseGlimmer::set_pack_prefill_for_test(int mode) noexcept {
    g_muse_pack_prefill_override.store(mode, std::memory_order_relaxed);
}

void MuseGlimmer::set_df2_gpu_ring_for_test(int mode) noexcept {
    g_muse_df2_gpu_ring_override.store(mode, std::memory_order_relaxed);
}

void MuseGlimmer::set_df2_gpu_embed_for_test(int mode) noexcept {
    g_muse_df2_gpu_embed_override.store(mode, std::memory_order_relaxed);
}

void MuseGlimmer::set_fuse_norm_for_test(int mode) noexcept {
    g_muse_fuse_norm_override.store(mode, std::memory_order_relaxed);
}

void MuseGlimmer::set_cuda_batch_df2_for_test(int mode) noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    muse_batch_df2_cuda_detail::cuda_muse_batch_df2_override_slot().store(mode, std::memory_order_relaxed);
#else
    (void) mode;
#endif
}

void MuseGlimmer::set_cuda_batch_df2_caps_for_test(int max_c, int max_r, int max_w) noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    muse_batch_df2_cuda_detail::cuda_muse_batch_df2_max_c_override_slot().store(max_c, std::memory_order_relaxed);
    muse_batch_df2_cuda_detail::cuda_muse_batch_df2_max_r_override_slot().store(max_r, std::memory_order_relaxed);
    muse_batch_df2_cuda_detail::cuda_muse_batch_df2_max_w_override_slot().store(max_w, std::memory_order_relaxed);
#else
    (void) max_c;
    (void) max_r;
    (void) max_w;
#endif
}

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
void MuseGlimmer::set_cuda_df2_ring_cache_for_test(int mode) noexcept {
    (void) mode;
}
#endif

#if !defined(STRATA_GPU_METAL)
void MuseGlimmer::set_metal_batch_df2_caps_for_test(int max_c, int max_r, int max_w) noexcept {
    (void) max_c;
    (void) max_r;
    (void) max_w;
}
#endif

void MuseGlimmer::set_metal_tree16_for_test(int mode, int max_nodes, int max_width, float decay) noexcept {
#if defined(STRATA_GPU_METAL)
    if (mode < 0) {
        g_muse_metal_tree16_mode.store(-1, std::memory_order_relaxed);
        g_muse_metal_tree16_max_n.store(0, std::memory_order_relaxed);
        g_muse_metal_tree16_width.store(0, std::memory_order_relaxed);
        g_muse_metal_tree16_decay_milli.store(0, std::memory_order_relaxed);
        return;
    }
    g_muse_metal_tree16_mode.store(mode, std::memory_order_relaxed);
    g_muse_metal_tree16_max_n.store(max_nodes > 0 ? max_nodes : 0, std::memory_order_relaxed);
    g_muse_metal_tree16_width.store(max_width > 0 ? max_width : 0, std::memory_order_relaxed);
    const int dm = (std::isfinite(decay) && decay > 0.0f) ? (int) std::lround(decay * 1000.0f) : 0;
    g_muse_metal_tree16_decay_milli.store(dm, std::memory_order_relaxed);
#else
    (void) mode;
    (void) max_nodes;
    (void) max_width;
    (void) decay;
#endif
}

int MuseGlimmer::cuda_batch_df2_max_c_for_test(bool nvfp4_wide) noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return muse_batch_df2_cuda_detail::cuda_muse_batch_df2_max_c(nvfp4_wide);
#else
    (void) nvfp4_wide;
    return 0;
#endif
}

int MuseGlimmer::cuda_batch_df2_max_r_for_test(bool nvfp4_wide) noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return muse_batch_df2_cuda_detail::cuda_muse_batch_df2_max_r(nvfp4_wide);
#else
    (void) nvfp4_wide;
    return 0;
#endif
}

int MuseGlimmer::cuda_batch_df2_auto_w_for_test(int n_active, int max_r) noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return muse_batch_df2_cuda_detail::cuda_muse_batch_df2_auto_w(n_active, max_r);
#else
    (void) n_active;
    (void) max_r;
    return 0;
#endif
}

bool MuseGlimmer::co_df2_enabled() noexcept {
#if defined(STRATA_GPU_METAL)
    return muse_batch_df2_detail::metal_muse_co_df2_enabled();
#elif defined(STRATA_POLY_MUSE_CUDA_CO_DF2)
    return true;
#else
    return false;
#endif
}

bool MuseGlimmer::fuse_norm_enabled() noexcept {
    const int ov = g_muse_fuse_norm_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return true;
}

bool MuseGlimmer::check_nvfp4_dense_eligible() const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!muse_nvfp4_dense::enabled() || !muse_nvfp4_dense::device_supported(device_) ||
        opt_.dump || !opt_.dense_requant.empty() || split_ || next_ || lo_ != 0 || hi_ != n_layer_) {
        return false;
    }
    const int q_dim = n_head_ * head_dim_;
    const int kv_dim = n_kv_ * head_dim_;
    if (n_embd_ <= 0 || (n_embd_ & 63) != 0 || q_dim <= 0 || (q_dim & 63) != 0 ||
        kv_dim <= 0 || (kv_dim & 63) != 0 || n_ff_ <= 0 || (n_ff_ & 63) != 0) {
        return false;
    }
    const TensorInfo* head = gg_->find("output.weight");
    const TensorInfo* head_t = head ? head : gg_->find("token_embd.weight");
    if (!head_t || head_t->type != kTypeNVFP4) return false;
    for (int il = 0; il < n_layer_; ++il) {
        if (const TensorInfo* tqkv = tensor(il, "attn_qkv.weight")) {
            if (tqkv->type != kTypeNVFP4) return false;
        } else {
            const TensorInfo* tq = tensor(il, "attn_q.weight");
            const TensorInfo* tk = tensor(il, "attn_k.weight");
            const TensorInfo* tv = tensor(il, "attn_v.weight");
            if (!tq || !tk || !tv || tq->type != kTypeNVFP4 || tk->type != kTypeNVFP4 || tv->type != kTypeNVFP4) {
                return false;
            }
        }
        const TensorInfo* tg = tensor(il, "attn_gate.weight");
        const TensorInfo* to = tensor(il, "attn_output.weight");
        const TensorInfo* fg = tensor(il, "ffn_gate.weight");
        const TensorInfo* fu = tensor(il, "ffn_up.weight");
        const TensorInfo* fd = tensor(il, "ffn_down.weight");
        if (!tg || !to || !fg || !fu || !fd ||
            tg->type != kTypeNVFP4 || to->type != kTypeNVFP4 ||
            fg->type != kTypeNVFP4 || fu->type != kTypeNVFP4 || fd->type != kTypeNVFP4) {
            return false;
        }
    }
    return true;
#else
    return false;
#endif
}

bool MuseGlimmer::can_use_nvfp4_ada_scratch(int n, int cols) const noexcept {
    if (n <= 0 || cols < 64 || (cols & 63) != 0 || buf_rows_ <= 0 || n_ff_ <= 0 ||
        g_ == nullptr || ((reinterpret_cast<uintptr_t>(g_) & 15u) != 0u)) {
        return false;
    }
    const size_t ff_bytes = (size_t) buf_rows_ * (size_t) n_ff_ * sizeof(float);
    return ff_bytes >= nvfp4_ada::dense_xq_bytes(n, cols);
}

bool MuseGlimmer::pick_nvfp4_ada_scratch(const float* x, const float* y, int n, int n_in, int n_out,
                                         void*& out_ptr, size_t& out_bytes) const noexcept {
    out_ptr = nullptr;
    out_bytes = 0;
    if (n <= 0 || n_in < 64 || (n_in & 63) != 0 || n_out <= 0) return false;
    const size_t need = nvfp4_ada::dense_xq_bytes(n, n_in);
    if (need == 0) return false;
    const uintptr_t x_lo = reinterpret_cast<uintptr_t>(x);
    const size_t x_len = x ? ((size_t) n * (size_t) n_in * sizeof(float)) : 0u;
    const uintptr_t x_hi = x_lo + x_len;
    const uintptr_t y_lo = reinterpret_cast<uintptr_t>(y);
    const size_t y_len = y ? ((size_t) n * (size_t) n_out * sizeof(float)) : 0u;
    const uintptr_t y_hi = y_lo + y_len;
    const size_t ff_bytes =
        (buf_rows_ > 0 && n_ff_ > 0) ? ((size_t) buf_rows_ * (size_t) n_ff_ * sizeof(float)) : 0u;
    const struct {
        void* ptr;
        size_t bytes;
    } cands[4] = {
        {h_, ff_bytes},
        {g_, ff_bytes},
        {q8_, q8_bytes_},
        {xq_, xq_bytes_},
    };
    auto overlaps = [](uintptr_t a_lo, uintptr_t a_hi, uintptr_t b_lo, uintptr_t b_hi) noexcept {
        return a_lo < a_hi && b_lo < b_hi && a_lo < b_hi && b_lo < a_hi;
    };
    for (const auto& c : cands) {
        if (c.ptr == nullptr || c.bytes < need || ((reinterpret_cast<uintptr_t>(c.ptr) & 15u) != 0u)) {
            continue;
        }
        const uintptr_t c_lo = reinterpret_cast<uintptr_t>(c.ptr);
        const uintptr_t c_hi = c_lo + c.bytes;
        if (overlaps(c_lo, c_hi, x_lo, x_hi) || overlaps(c_lo, c_hi, y_lo, y_hi)) {
            continue;
        }
        out_ptr = c.ptr;
        out_bytes = c.bytes;
        return true;
    }
    return false;
}

bool MuseGlimmer::df2_gpu_ring_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    const int ov = g_muse_df2_gpu_ring_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return cuda_detail::active_cuda_tier_defaults().muse_df2_gpu_ring;
#else
    return false;
#endif
}

bool MuseGlimmer::kv_cow_on() noexcept {
#if defined(STRATA_GPU_METAL)
    const int ov = g_muse_kv_cow_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return poly::metal_muse_kv_cow_enabled();
#elif defined(STRATA_POLY_HAS_KV_COW) && STRATA_POLY_MUSE_CUDA_KERNELS
    const int ov = g_muse_kv_cow_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = []() noexcept {
        const char* v = env::env_nonempty_str("STRATA_POLY_MUSE_KV_COW");
        if (!v) return -1;
        return (v[0] == '1' && v[1] == '\0') ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
    return cuda_detail::active_cuda_tier_defaults().muse_kv_cow;
#else
    return false;
#endif
}

bool MuseGlimmer::pack_prefill_enabled() noexcept {
#if STRATA_POLY_MUSE_CUDA_KERNELS
    const int ov = g_muse_pack_prefill_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return cuda_detail::active_cuda_tier_defaults().muse_pack_prefill;
#elif defined(STRATA_GPU_METAL)
    const int ov = g_muse_pack_prefill_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    if (metal_detail::metal_force_m3_enabled()) return false;
    return metal_detail::metal_tier_defaults_now().muse_pack_prefill;
#else
    return false;
#endif
}

bool MuseGlimmer::norm_proj_in_q4k_eligible() const noexcept {
    return has_q4k_proj_;
}

#if defined(STRATA_GPU_METAL)
bool MuseGlimmer::allow_planar_q4k_n16_tensor(const std::string& name) const {
    if (name == "output.weight") {
        if (!poly::metal_muse_planar_q4k_n16_head_enabled()) return false;
        if (!opt_.draft_model.empty() && opt_.draft && opt_.window != 1) {
            const int64_t bind_rows = muse_df2_bind_rows(n_vocab_, opt_.draft_vocab);
            if (bind_rows != n_vocab_) {
                std::fprintf(stderr,
                             "strata-poly: planar Q4_K N16 head skipping output.weight "
                             "(trimmed DFlash2 bind_rows=%lld < n_vocab=%d)\n",
                             (long long) bind_rows, n_vocab_);
                return false;
            }
        }
        return true;
    }
    if (name.rfind("blk.", 0) != 0) return false;
    static constexpr const char* kSuffixes[] = {
        ".attn_q.weight",
        ".attn_k.weight",
        ".attn_v.weight",
        ".attn_gate.weight",
        ".attn_output.weight",
        ".attn_qkv.weight",
        ".ffn_gate.weight",
        ".ffn_up.weight",
        ".ffn_down.weight",
    };
    for (const char* suf : kSuffixes) {
        const size_t slen = std::strlen(suf);
        if (name.size() > slen && name.compare(name.size() - slen, slen, suf) == 0) {
            return true;
        }
    }
    return false;
}
#endif

bool MuseGlimmer::kv_cow_eligible_at_alloc() const noexcept {
#if defined(STRATA_GPU_METAL)
    const bool cow_on = (kv_cow_alloc_latched_ >= 0) ? (kv_cow_alloc_latched_ == 1) : kv_cow_on();
    if (!cow_on || head_dim_ != 128 || n_kv_ <= 0 || n_head_ <= 0 || (n_head_ % n_kv_) != 0 || n_full_ <= 0) {
        return false;
    }
    const int gqa = n_head_ / n_kv_;
    if (gqa != 4 && gqa != 8 && gqa != 16 && gqa != 32) return false;
    return opt_.metal_optimize &&
           opt_.metal_balanced &&
           opt_.kv_grow &&
           opt_.kv_resident == 0 &&
           !next_ && !split_ && !pass_;
#elif defined(STRATA_POLY_HAS_KV_COW) && STRATA_POLY_MUSE_CUDA_KERNELS
    const bool cow_on = (kv_cow_alloc_latched_ >= 0) ? (kv_cow_alloc_latched_ == 1) : kv_cow_on();
    return cow_on && (!nvfp4_kv() || muse_nvfp4_d128::enabled()) && muse_sm80_supported(device_) && vmm_ &&
           opt_.kv_grow && !next_ && !split_ && !opt_.basinkv && opt_.kv_resident == 0 &&
           head_dim_ == 128 && n_kv_ > 0 && n_head_ == n_kv_ * 16;
#else
    return false;
#endif
}

#if defined(STRATA_POLY_HAS_KV_COW)
bool MuseGlimmer::supports_kv_cow_prefix() const {
#if defined(STRATA_GPU_METAL)
    return kv_cow_alloc_latched_ == 1 && kv_cow_on() && kv_cow_eligible_at_alloc();
#elif STRATA_POLY_MUSE_CUDA_KERNELS
    return kv_cow_alloc_latched_ == 1 && kv_cow_on() && (!nvfp4_kv() || muse_nvfp4_d128::enabled()) &&
           muse_sm80_supported(device_) && vmm_ && opt_.kv_grow && !next_ && !split_ && !pass_ && win_ == 0 &&
           !opt_.basinkv && opt_.kv_resident == 0 &&
           n_full_ > 0 && head_dim_ == 128 && n_kv_ > 0 && n_head_ == n_kv_ * 16;
#else
    return false;
#endif
}

int64_t MuseGlimmer::kv_cow_idx_block() const {
    return supports_kv_cow_prefix() ? 64 : 0;
}

int64_t MuseGlimmer::kv_cow_min_len() const {
#if defined(STRATA_GPU_METAL)
    return supports_kv_cow_prefix() ? 512 : 0;
#else
    return 0;
#endif
}
#endif

MuseGlimmer::MuseKv2Seg MuseGlimmer::kv2seg_of(int seq, const Block& B) const noexcept {
    MuseKv2Seg v{};
#if defined(STRATA_POLY_HAS_KV_COW)
    if (B.swa || B.k_buf_idx == SIZE_MAX || B.v_buf_idx == SIZE_MAX) return v;
    const auto kv_k = kv_cow_buf_view(seq, B.k_buf_idx);
    const auto kv_v = kv_cow_buf_view(seq, B.v_buf_idx);
    v.sfx_k = kv_k.sfx;
    v.sfx_v = kv_v.sfx;
    if (!nvfp4_kv() && q8()) {
        if (B.ks_buf_idx == SIZE_MAX || B.vs_buf_idx == SIZE_MAX) return v;
        const auto kv_ks = kv_cow_buf_view(seq, B.ks_buf_idx);
        const auto kv_vs = kv_cow_buf_view(seq, B.vs_buf_idx);
        v.sfx_ks = static_cast<uint16_t*>(kv_ks.sfx);
        v.sfx_vs = static_cast<uint16_t*>(kv_vs.sfx);
        if (kv_k.pfx && kv_v.pfx && kv_ks.pfx && kv_vs.pfx && kv_k.pfx_len > 0) {
            v.pfx_k = kv_k.pfx;
            v.pfx_v = kv_v.pfx;
            v.pfx_ks = static_cast<const uint16_t*>(kv_ks.pfx);
            v.pfx_vs = static_cast<const uint16_t*>(kv_vs.pfx);
            v.pfx_len = kv_k.pfx_len;
        }
    } else {
        if (kv_k.pfx && kv_v.pfx && kv_k.pfx_len > 0) {
            v.pfx_k = kv_k.pfx;
            v.pfx_v = kv_v.pfx;
            v.pfx_len = kv_k.pfx_len;
        }
    }
#else
    (void) seq;
    (void) B;
#endif
    return v;
}

void MuseGlimmer::load_geometry() {
    check_tu_abi("muse_glimmer");
    load_shape();
    const TensorInfo* te = gg_->find("token_embd.weight");
    tok_embd_scale_ = te ? global_scale(*te) : 1.0f;
    auto find = [&](const char* key) { return meta_in(*gg_, key); };
    auto need = [](bool ok, const char* what) {
        if (!ok) throw std::runtime_error(std::string("unsupported model: ") + what);
    };

    need(n_expert_ == 0 && n_ff_ > 0, "muse-glimmer must be dense (n_expert == 0, n_ff > 0)");
    need(std::isfinite(rms_eps_) && rms_eps_ > 0.f, "bad attention.layer_norm_rms_epsilon");

    const TensorInfo* gate = tensor(0, "ffn_gate.weight");
    need(gate && gate->shape.size() == 2 && gate->shape[0] == (uint64_t) n_embd_ &&
             gate->shape[1] == (uint64_t) n_ff_,
         "bad blk.0.ffn_gate.weight shape");

    n_head_ = shape_i("attention.head_count");
    const MetaValue* hkv = find("attention.head_count_kv");
    n_kv_ = hkv ? (int) hkv->u : n_head_;
    const MetaValue* kl = find("attention.key_length");
    head_dim_ = kl ? (int) kl->u : (n_head_ > 0 ? n_embd_ / n_head_ : 0);
    const MetaValue* vl = find("attention.value_length");
    const int v_dim = vl ? (int) vl->u : head_dim_;

    need(n_head_ > 0 && n_head_ <= 256 && n_kv_ > 0 && (n_head_ % n_kv_) == 0, "bad attention.head_count(_kv)");
    need(head_dim_ > 0 && head_dim_ <= 256 && (head_dim_ % 32) == 0 && v_dim == head_dim_,
         "bad attention.key_length / value_length");
    if (nvfp4_kv()) {
        const int G = n_head_ / n_kv_;
        if ((head_dim_ % kKvNvfp4Group) != 0 || head_dim_ > 256 || G < 1 || G > 16) {
            throw std::runtime_error(
                "unsupported model: --kv nvfp4 requires head_dim <= 256 (multiple of 16) and GQA group size 1..16");
        }
    }

    const MetaValue* pne = find("attention.post_norm_rms_epsilon");
    if (!pne) pne = find("post_norm_eps");
    post_norm_eps_ = pne ? (float) pne->num() : 1e-8f;
    need(std::isfinite(post_norm_eps_) && post_norm_eps_ > 0.f, "bad attention.post_norm_rms_epsilon");

    window_ = shape_i("attention.sliding_window");
    need(window_ > 0, "bad attention.sliding_window");

    swa_.resize((size_t) n_layer_);
    if (const MetaValue* pattern = find("attention.sliding_window_pattern")) {
        if (pattern->type == MetaType::ARRAY) {
            need(pattern->count == (uint64_t) n_layer_ && pattern->items.size() == (size_t) n_layer_ &&
                     is_int_or_bool(pattern->elem),
                 "bad attention.sliding_window_pattern");
            for (int il = 0; il < n_layer_; ++il) {
                const MetaValue& item = pattern->items[(size_t) il];
                need(is_int_or_bool(item.type), "bad attention.sliding_window_pattern element");
                swa_[(size_t) il] = item.u != 0 ? 1 : 0;
            }
        } else {
            need(is_int_or_bool(pattern->type) && pattern->type != MetaType::BOOL && pattern->u > 0,
                 "bad attention.sliding_window_pattern");
            for (int il = 0; il < n_layer_; ++il) {
                swa_[(size_t) il] = (((uint64_t) il + 1) % pattern->u) != 0 ? 1 : 0;
            }
        }
    } else {
        for (int il = 0; il < n_layer_; ++il) {
            swa_[(size_t) il] = (((il + 1) % 4) != 0) ? 1 : 0;
        }
    }

    const MetaValue* rd = find("rope.dimension_count");
    n_rot_ = rd ? (int) rd->u : head_dim_;
    need(n_rot_ > 0 && n_rot_ <= head_dim_ && (n_rot_ % 2) == 0, "bad rope.dimension_count");

    if (const MetaValue* rst = find("rope.scaling.type")) {
        if (rst->type != MetaType::STRING || (!rst->s.empty() && rst->s != "none" && rst->s != "default")) {
            throw std::runtime_error("unsupported model: muse-glimmer rope.scaling.type=" +
                                     (rst->type == MetaType::STRING ? rst->s : std::string("<non-string>")));
        }
    }
    if (const MetaValue* rsf = find("rope.scaling.factor")) {
        const double fac = rsf->num();
        if (!std::isfinite(fac) || std::fabs(fac - 1.0) > 1e-6) {
            throw std::runtime_error("unsupported model: muse-glimmer rope.scaling.factor != 1.0");
        }
    }

    const MetaValue* fb_swa = find("rope.freq_base_swa");
    const MetaValue* fb = find("rope.freq_base");
    const double freq_base = fb_swa ? fb_swa->num() : (fb ? fb->num() : 500000.0);
    need(std::isfinite(freq_base) && freq_base > 0.0, "bad rope.freq_base(_swa)");
    theta_scale_ = (float) std::pow(freq_base, -2.0 / (double) n_rot_);

    const MetaValue* ls = find("logit_scale");
    logit_scale_ = ls ? (float) ls->num() : 1.0f;
    need(std::isfinite(logit_scale_) && logit_scale_ > 0.f, "bad logit_scale");

    const MetaValue* cap = find("final_logit_softcapping");
    softcap_ = cap ? (float) cap->num() : 0.0f;
    need(std::isfinite(softcap_) && softcap_ >= 0.f, "bad final_logit_softcapping");

    attn_scale_ = 1.0f / std::sqrt((float) head_dim_);
    clamp_shexp_.assign((size_t) n_layer_ + 1, INFINITY);
#if defined(STRATA_GPU_METAL)
    tree16_en_ = false;
    tree16_residual_en_ = false;
    tree16_max_nodes_ = 16;
    tree16_width_ = 3;
    tree16_temp_ = 1.0f;
    tree16_decay_ = 0.90f;
    {
        const int ov_mode = g_muse_metal_tree16_mode.load(std::memory_order_relaxed);
        SoloTree16Mode t16_mode = SoloTree16Mode::kOff;
        if (ov_mode >= 0) {
            t16_mode = (ov_mode == 2) ? SoloTree16Mode::kResidual
                                      : ((ov_mode == 1) ? SoloTree16Mode::kGreedyOnly : SoloTree16Mode::kOff);
        } else {
            t16_mode = parse_metal_tree_verify_env(env::env_str("STRATA_METAL_TREE_VERIFY"));
        }
        if (t16_mode != SoloTree16Mode::kOff) {
            tree16_en_ = true;
            tree16_residual_en_ = (t16_mode == SoloTree16Mode::kResidual);
            const int ov_max_n = g_muse_metal_tree16_max_n.load(std::memory_order_relaxed);
            if (ov_max_n > 0) {
                tree16_max_nodes_ = std::clamp(ov_max_n, 2, PolyTreeSpec16::kMaxN);
            } else {
                const char* max_n_raw = env::env_str("STRATA_METAL_TREE_MAX_N");
                tree16_max_nodes_ = (max_n_raw && *max_n_raw)
                                        ? resolve_solo_tree16_max_nodes(t16_mode, max_n_raw)
                                        : 16;
            }
            const int ov_w = g_muse_metal_tree16_width.load(std::memory_order_relaxed);
            if (ov_w > 0) {
                tree16_width_ = std::clamp(ov_w, 2, 4);
            } else if (const char* w_raw = env::env_str("STRATA_POLY_TREE_WIDTH"); w_raw && *w_raw) {
                tree16_width_ = std::clamp(std::atoi(w_raw), 2, 4);
            }
            const int ov_dm = g_muse_metal_tree16_decay_milli.load(std::memory_order_relaxed);
            if (ov_dm > 0) {
                tree16_decay_ = std::clamp(static_cast<float>(ov_dm) * 0.001f, 0.50f, 1.0f);
            } else if (const char* d_raw = env::env_str("STRATA_POLY_TREE_DECAY"); d_raw && *d_raw) {
                char* end = nullptr;
                const float v = std::strtof(d_raw, &end);
                if (end != d_raw && std::isfinite(v)) tree16_decay_ = std::clamp(v, 0.50f, 1.0f);
            }
            if (const char* t_raw = env::env_str("STRATA_POLY_TREE_TEMP"); t_raw && *t_raw) {
                char* end = nullptr;
                const float v = std::strtof(t_raw, &end);
                if (end != t_raw && std::isfinite(v)) tree16_temp_ = std::clamp(v, 0.05f, 4.0f);
            }
        }
    }
#endif
}

void MuseGlimmer::load_layer(int il) {
    Layer& L = layers_[(size_t) il];
    Block& B = blocks_[(size_t) il];
    auto f32 = [&](const char* n, int64_t a) { return upload(tensor(il, n), blk(il, n), a, 1, kF32); };
    auto mat = [&](const char* n, int64_t a, int64_t b) { return upload(tensor(il, n), blk(il, n), a, b, kAnyMat); };

    const int64_t q_dim = (int64_t) n_head_ * head_dim_;
    const int64_t kv_dim = (int64_t) n_kv_ * head_dim_;

    L.moe = false;
    L.fixed = true;
    B.swa = swa_[(size_t) il] != 0;

    L.attn_norm = f32("attn_norm.weight", n_embd_);
    B.post_attn = f32("post_attention_norm.weight", n_embd_);
    B.q_norm = f32("attn_q_norm.weight", head_dim_);
    B.k_norm = f32("attn_k_norm.weight", head_dim_);

    if (B.swa && n_rot_ > 0) {
        if (const TensorInfo* rf = tensor(il, "rope_freqs.weight")) {
            B.rope_freqs = upload(rf, blk(il, "rope_freqs.weight"), n_rot_ / 2, 1, kF32);
#if defined(STRATA_GPU_METAL)
            any_swa_rope_freqs_ = true;
#endif
        } else if (const TensorInfo* grf = gg_->find("rope_freqs.weight")) {
            if (!rope_freqs_loaded_) {
                rope_freqs_ = upload(grf, "rope_freqs.weight", n_rot_ / 2, 1, kF32);
                rope_freqs_loaded_ = true;
            }
            B.rope_freqs = rope_freqs_;
#if defined(STRATA_GPU_METAL)
            any_swa_rope_freqs_ = true;
#endif
        }
    }

    L.ffn_norm = f32("ffn_norm.weight", n_embd_);
    B.post_ffn = f32("post_ffw_norm.weight", n_embd_);

    if (nvfp4_dense_on_) {
        const int pass = nvfp4_pass_;
        auto check_mat = [&](const TensorInfo* t, const char* name, int64_t nin, int64_t nout) {
            if (!t || t->type != kTypeNVFP4 || t->shape.size() != 2 ||
                (int64_t) t->shape[0] != nin || (int64_t) t->shape[1] != nout) {
                throw std::runtime_error("muse_nvfp4_dense: bad tensor " + blk(il, name));
            }
        };
        auto up_one = [&](const TensorInfo* t, int64_t nin, int64_t nout) {
            const float ws = global_scale(*t);
            bool has_is = false;
            const float is = input_scale(*t, has_is);
            const void* src = (pass == 1) ? static_cast<const void*>(home(*t).data(*t)) : nullptr;
            auto m = nvfp4_ctx_.reserve_or_upload_ggml(pass, src, (int) nout, (int) nin, ws, is, has_is, st_);
            if (pass == 1) record_uma_uploaded(*t);
            return m;
        };

        const TensorInfo* tg = tensor(il, "attn_gate.weight");
        const TensorInfo* to = tensor(il, "attn_output.weight");
        check_mat(tg, "attn_gate.weight", n_embd_, q_dim);
        check_mat(to, "attn_output.weight", q_dim, n_embd_);

        if (const TensorInfo* tqkv = tensor(il, "attn_qkv.weight")) {
            check_mat(tqkv, "attn_qkv.weight", n_embd_, q_dim + 2 * kv_dim);
            has_fused_qkv_ = true;
            const float sqkv = global_scale(*tqkv), sg = global_scale(*tg);
            bool hqkv = false, hg = false;
            const float iqkv = input_scale(*tqkv, hqkv), ig = input_scale(*tg, hg);
            if (sqkv == sg && hqkv == hg && (!hqkv || iqkv == ig)) {
                const void* parts[2] = {
                    (pass == 1) ? static_cast<const void*>(home(*tqkv).data(*tqkv)) : nullptr,
                    (pass == 1) ? static_cast<const void*>(home(*tg).data(*tg)) : nullptr,
                };
                const int rows_p[2] = {(int) (q_dim + 2 * kv_dim), (int) q_dim};
                B.nv4_qkv_gate = nvfp4_ctx_.reserve_or_upload_ggml_fused(
                    pass, parts, rows_p, 2, (int) n_embd_, sqkv, iqkv, hqkv, st_);
                if (pass == 1) {
                    record_uma_uploaded(*tqkv);
                    record_uma_uploaded(*tg);
                }
            } else {
                B.nv4_qkv = up_one(tqkv, n_embd_, q_dim + 2 * kv_dim);
                B.nv4_gate = up_one(tg, n_embd_, q_dim);
            }
        } else {
            const TensorInfo* tq = tensor(il, "attn_q.weight");
            const TensorInfo* tk = tensor(il, "attn_k.weight");
            const TensorInfo* tv = tensor(il, "attn_v.weight");
            check_mat(tq, "attn_q.weight", n_embd_, q_dim);
            check_mat(tk, "attn_k.weight", n_embd_, kv_dim);
            check_mat(tv, "attn_v.weight", n_embd_, kv_dim);
            const float sq = global_scale(*tq), sk = global_scale(*tk), sv = global_scale(*tv), sg = global_scale(*tg);
            bool hq = false, hk = false, hv = false, hg = false;
            const float iq = input_scale(*tq, hq), ik = input_scale(*tk, hk),
                        iv = input_scale(*tv, hv), ig = input_scale(*tg, hg);
            if (sq == sk && sq == sv && sq == sg &&
                hq == hk && hq == hv && hq == hg && (!hq || (iq == ik && iq == iv && iq == ig))) {
                const void* parts[4] = {
                    (pass == 1) ? static_cast<const void*>(home(*tq).data(*tq)) : nullptr,
                    (pass == 1) ? static_cast<const void*>(home(*tk).data(*tk)) : nullptr,
                    (pass == 1) ? static_cast<const void*>(home(*tv).data(*tv)) : nullptr,
                    (pass == 1) ? static_cast<const void*>(home(*tg).data(*tg)) : nullptr,
                };
                const int rows_p[4] = {(int) q_dim, (int) kv_dim, (int) kv_dim, (int) q_dim};
                B.nv4_qkv_gate = nvfp4_ctx_.reserve_or_upload_ggml_fused(
                    pass, parts, rows_p, 4, (int) n_embd_, sq, iq, hq, st_);
                if (pass == 1) {
                    record_uma_uploaded(*tq);
                    record_uma_uploaded(*tk);
                    record_uma_uploaded(*tv);
                    record_uma_uploaded(*tg);
                }
            } else {
                B.nv4_q = up_one(tq, n_embd_, q_dim);
                B.nv4_k = up_one(tk, n_embd_, kv_dim);
                B.nv4_v = up_one(tv, n_embd_, kv_dim);
                B.nv4_gate = up_one(tg, n_embd_, q_dim);
            }
        }
        B.nv4_wo = up_one(to, q_dim, n_embd_);

        const TensorInfo* fg = tensor(il, "ffn_gate.weight");
        const TensorInfo* fu = tensor(il, "ffn_up.weight");
        const TensorInfo* fd = tensor(il, "ffn_down.weight");
        check_mat(fg, "ffn_gate.weight", n_embd_, n_ff_);
        check_mat(fu, "ffn_up.weight", n_embd_, n_ff_);
        check_mat(fd, "ffn_down.weight", n_ff_, n_embd_);
        const float sfg = global_scale(*fg), sfu = global_scale(*fu);
        bool hfg = false, hfu = false;
        const float ifg = input_scale(*fg, hfg), ifu = input_scale(*fu, hfu);
        if (sfg == sfu && hfg == hfu && (!hfg || ifg == ifu)) {
            const bool use_paired =
                nvfp4_ctx_.sm121_l2_prefill_active() && (n_ff_ & 127) == 0 && n_ff_ >= 128;
            if (use_paired) {
                const int pair_n = (n_ff_ >= 768) ? 768 : (int) n_ff_;
                B.nv4_gate_up = nvfp4_ctx_.reserve_or_upload_ggml_paired(
                    pass,
                    (pass == 1) ? static_cast<const void*>(home(*fg).data(*fg)) : nullptr,
                    (pass == 1) ? static_cast<const void*>(home(*fu).data(*fu)) : nullptr,
                    (int) n_ff_, pair_n, (int) n_embd_, sfg, ifg, hfg, st_);
            } else {
                const void* parts[2] = {
                    (pass == 1) ? static_cast<const void*>(home(*fg).data(*fg)) : nullptr,
                    (pass == 1) ? static_cast<const void*>(home(*fu).data(*fu)) : nullptr,
                };
                const int rows_p[2] = {(int) n_ff_, (int) n_ff_};
                B.nv4_gate_up = nvfp4_ctx_.reserve_or_upload_ggml_fused(
                    pass, parts, rows_p, 2, (int) n_embd_, sfg, ifg, hfg, st_);
            }
            if (pass == 1) {
                record_uma_uploaded(*fg);
                record_uma_uploaded(*fu);
            }
        } else {
            B.nv4_ffn_gate = up_one(fg, n_embd_, n_ff_);
            B.nv4_ffn_up = up_one(fu, n_embd_, n_ff_);
        }
        B.nv4_ffn_down = up_one(fd, n_ff_, n_embd_);
        return;
    }

    if (const TensorInfo* tqkv = tensor(il, "attn_qkv.weight")) {
        B.wqkv = upload(tqkv, blk(il, "attn_qkv.weight"), n_embd_, q_dim + 2 * kv_dim, kAnyMat);
        has_fused_qkv_ = true;
    } else {
        B.wq = mat("attn_q.weight", n_embd_, q_dim);
        B.wk = mat("attn_k.weight", n_embd_, kv_dim);
        B.wv = mat("attn_v.weight", n_embd_, kv_dim);
    }
    B.wgate = mat("attn_gate.weight", n_embd_, q_dim);
    B.wo = mat("attn_output.weight", q_dim, n_embd_);
    B.ffn_gate = mat("ffn_gate.weight", n_embd_, n_ff_);
    B.ffn_up = mat("ffn_up.weight", n_embd_, n_ff_);
    B.ffn_down = mat("ffn_down.weight", n_ff_, n_embd_);
}

bool MuseGlimmer::load_output_custom(const TensorInfo* head, bool pass1) {
    if (!nvfp4_dense_on_ || !head || head->type != kTypeNVFP4) return false;
    if (head->shape.size() != 2 || (int64_t) head->shape[0] != n_embd_ || (int64_t) head->shape[1] != n_vocab_) {
        throw std::runtime_error("muse_nvfp4_dense: bad output.weight shape");
    }
    const float ws = global_scale(*head);
    bool has_is = false;
    const float is = input_scale(*head, has_is);
    const void* src = pass1 ? static_cast<const void*>(home(*head).data(*head)) : nullptr;
    nvfp4_head_ = nvfp4_ctx_.reserve_or_upload_ggml(pass1 ? 1 : 0, src, n_vocab_, n_embd_, ws, is, has_is, st_);
    output_ = Dev{};
    output_.p = pass1 ? static_cast<void*>(nvfp4_head_.d_fp4) : nullptr;
    output_.type = head->type;
    output_.n_in = n_embd_;
    output_.n_out = n_vocab_;
    output_.scale = ws;
    if (pass1) {
        record_uma_uploaded(*head);
        nvfp4_ctx_.end_upload(st_);
        std::fprintf(stderr,
                     "strata-poly: MuseGlimmer native persistent NVFP4 dense arena loaded "
                     "(%.2f GiB VRAM, 0 duplicate dense bytes)\n",
                     (double) nvfp4_ctx_.arena_bytes() / 1073741824.0);
    }
    return true;
}

bool MuseGlimmer::try_lin_custom(const Dev& w, const float* x, float* y, int n) {
    if (nvfp4_dense_on_ && nvfp4_head_.valid() && w.p != nullptr && w.p == output_.p && x != nullptr) {
        materialize_deferred_xn(x, n);
        const muse_nvfp4_dense::Nvfp4Matrix head_mat =
            (w.n_out > 0 && w.n_out < nvfp4_head_.n_out)
                ? muse_nvfp4_dense::slice_rows(nvfp4_head_, 0, w.n_out)
                : nvfp4_head_;
        nvfp4_ctx_.matmul(head_mat, x, y, n, st_, 0, muse_nvfp4_dense::head_f32_enabled());
        return true;
    }
#if defined(STRATA_POLY_NVFP4_ADA) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (nvfp4_ada_dense_active() && w.p != nullptr && w.p == output_.p && w.type == kTypeNVFP4 &&
        x != nullptr && y != nullptr && n > 0 && w.n_out > 0 && w.n_in >= 64 && (w.n_in & 63) == 0) {
        materialize_deferred_xn(x, n);
        void* scratch = nullptr;
        size_t scratch_bytes = 0;
        if (pick_nvfp4_ada_scratch(x, y, n, w.n_in, w.n_out, scratch, scratch_bytes)) {
            if (nvfp4_ada::dense_gemm_f32(w.p, w.scale, x, y, n, w.n_out, w.n_in, st_, scratch, scratch_bytes)) {
                return true;
            }
        }
    }
#endif
    return false;
}

void MuseGlimmer::load_block_drafter() {
    if (opt_.draft_model.empty() || !opt_.draft || opt_.window <= 1 || dg_) return;
    if (split_ || next_) {
        std::fprintf(stderr, "strata-poly: MuseGlimmer DFlash2 drafter disabled (--layer-split is active)\n");
        return;
    }
    ck(cudaStreamSynchronize(cs(st_)), "muse_glimmer dflash2 load sync");

    DFlash2Drafter::LoadOptions opts;
    opts.target_n_layer = n_layer_;
    opts.target_n_embd = n_embd_;
    opts.target_n_vocab = n_vocab_;
    opts.ring_window_fallback = true;
    opts.default_is_causal = 0;
    opts.quant = DFlash2Drafter::WeightQuant::kAuto;

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP)
    const char* quant_env = env::env_nonempty_str("STRATA_POLY_DF2_QUANT");
    const bool has_quant_env = quant_env != nullptr;
#endif
    const char* cb_env = env::env_nonempty_str("STRATA_POLY_DF2_CB_Q4");
    const bool has_cb_env = cb_env != nullptr;
    bool tight_gpu = false;
#if defined(STRATA_GPU_METAL)
    uint64_t mem_bytes = metal_detail::hw_topo().host_ram_bytes;
    if (mem_bytes == 0) {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess) {
            mem_bytes = (uint64_t) prop.totalGlobalMem;
        } else {
            (void) cudaGetLastError();
        }
    }
    tight_gpu = mem_bytes > 0 && mem_bytes <= (uint64_t(24) << 30);
#else
    {
        cudaDeviceProp prop{};
        if (cudaGetDeviceProperties(&prop, device_) == cudaSuccess) {
            tight_gpu = prop.totalGlobalMem > 0 && prop.totalGlobalMem <= (size_t(12) << 30);
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    if (tight_gpu) {
        // On CUDA, WeightQuant::kAuto already chooses 4-bit (kQ4_0 for BF16 checkpoints, kNVFP4 for NVFP4 on SM120+),
        // so do not override kAuto to kQ4_0 (which would reject NVFP4 drafters on 8-12 GiB Blackwell GPUs).
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP)
        if (!has_quant_env) opts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
#endif
        if (!has_cb_env) opts.codebook_q4 = true;
    }
#if defined(STRATA_GPU_METAL)
    else if (opt_.metal_optimize && !has_quant_env && metal_detail::metal_tier_defaults_now().muse_df2_q4) {
        opts.quant = DFlash2Drafter::WeightQuant::kQ4_0;
    }
#endif
    if (has_cb_env) opts.codebook_q4 = (cb_env[0] == '1');

    auto d = std::make_unique<DFlash2Drafter>();
    std::string err;
    if (!d->load(opt_.draft_model, device_, err, opts)) {
        throw std::runtime_error("failed to load DFlash2 drafter (" + opt_.draft_model + "): " + err);
    }

    bool bound_embed = false;
#if defined(STRATA_GPU_METAL)
    if (d_tok_embd_) {
        const bool need_scale_fn = (tok_embd_scale_ != 1.0f);
        switch (tok_type_) {
        case 0u: case 1u: case 2u: case 6u: case 8u:
        case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
            if (!need_scale_fn) {
                bound_embed = d->bind_device_embed(d_tok_embd_, tok_type_, n_vocab_, err);
                break;
            }
            [[fallthrough]];
        default:
            if (q4_metal_gather_type_supported(tok_type_)) {
                const void* dev = d_tok_embd_;
                const uint32_t tt = tok_type_;
                const size_t trow = tok_row_;
                const uint64_t nv = (uint64_t) n_vocab_;
                const int ne = n_embd_;
                const float sc = tok_embd_scale_;
                bound_embed = d->bind_embed_fn(
                    [dev, tt, trow, nv, ne, sc](const int32_t* tok_dev, int n, float* out_dev, void* stream) {
                        q4_embed_gather(dev, tt, trow, nv, tok_dev, out_dev, ne, 1, n, sc, stream);
                    },
                    err);
            }
            break;
        }
    }
#endif
    if (!bound_embed) {
        const uint8_t* te = tok_embd_;
        const uint32_t tt = tok_type_;
        const size_t trow = tok_row_;
        const int ne = n_embd_;
        const int nv = n_vocab_;
        const float sc = tok_embd_scale_;
        if (!d->bind_host_embed(
                [te, tt, trow, ne, nv, sc](int32_t tok, float* out) {
                    if (tok < 0 || tok >= nv) {
                        std::memset(out, 0, (size_t) ne * sizeof(float));
                        return;
                    }
                    const uint8_t* src = te + (size_t) tok * trow;
                    if (tt == kTypeF32) std::memcpy(out, src, (size_t) ne * sizeof(float));
                    else type_to_floats(tt, src, out, ne);
                    if (sc != 1.0f) {
                        for (int i = 0; i < ne; ++i) out[i] *= sc;
                    }
                },
                err)) {
            throw std::runtime_error("failed to bind DFlash2 embeddings: " + err);
        }
    }

    const int64_t bind_rows = muse_df2_bind_rows(n_vocab_, opt_.draft_vocab);
    if (nvfp4_dense_on_ && nvfp4_head_.valid()) {
        const auto head_slice = muse_nvfp4_dense::slice_rows(nvfp4_head_, 0, (int) bind_rows);
        if (!d->bind_nvfp4_head(head_slice, err)) {
            throw std::runtime_error("failed to bind DFlash2 NVFP4 LM head: " + err);
        }
    } else {
        const std::vector<int32_t> no_vocab;
        if (!d->bind_head(output_.p, output_.type, bind_rows, no_vocab, err, output_.scale)) {
            throw std::runtime_error("failed to bind DFlash2 LM head: " + err);
        }
    }

#if defined(STRATA_GPU_METAL)
    muse_auto_window_clamped_ = false;
#endif
    if (window_was_auto_) {
        opt_.window = std::min({d->block_size(), opt_.prompt_batch, opt_.max_context});
#if defined(STRATA_GPU_METAL)
        if (metal_auto_window_ && opt_.metal_optimize && metal_detail::metal_autotune_enabled()) {
            const int tier_cap = metal_detail::metal_tier_defaults_now().muse_auto_window_cap;
            if (tier_cap > 0 && opt_.window > tier_cap) {
                opt_.window = tier_cap;
                muse_auto_window_clamped_ = true;
                std::fprintf(stderr,
                             "strata-poly: MuseGlimmer Metal tier default: auto --window %d "
                             "(override with --window N, STRATA_AUTO_WINDOW=0, or STRATA_METAL_AUTOTUNE=0)\n",
                             opt_.window);
            }
        }
#endif
    } else {
        opt_.window = std::min(opt_.window, d->block_size());
    }
    const int max_d = std::max(1, std::min(d->block_size() - 1, opt_.window - 1));
    d->set_max_drafts(max_d);
    if (!d->prepare(d->landing(), err)) {
        throw std::runtime_error("failed to prepare DFlash2 graphs: " + err);
    }

    df2_tap_slot_.assign((size_t) n_layer_, -1);
    const auto& taps = d->tap_layers();
    for (int s = 0; s < (int) taps.size(); ++s) {
        const int il = taps[(size_t) s];
        if (il >= 0 && il < n_layer_) df2_tap_slot_[(size_t) il] = s;
    }

    const size_t tap_floats = (size_t) d->n_taps() * (size_t) n_embd_;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (df2_ring_dev_owned_ && d_df2_ring_) {
        (void) cudaSetDevice(device_);
        (void) cudaFree(d_df2_ring_);
        d_df2_ring_ = nullptr;
        df2_ring_dev_owned_ = false;
    }
#endif
    df2_ring_cap_ = kDf2Ring;
    h_df2_ring_ = nullptr;
    d_df2_ring_ = nullptr;
    d_df2_stage_ = nullptr;
    df2_ring_dev_owned_ = false;
#if defined(STRATA_GPU_METAL)
    h_df2_ring_ =
        (float*) hmalloc((size_t) kDf2Ring * tap_floats * sizeof(float), "MuseGlimmer DFlash2 prompt tap ring");
    const bool df2_zero_blit = metal_detail::metal_autotune_enabled();
    if (df2_zero_blit) {
        void* dev_ring = nullptr;
        if (cudaHostGetDevicePointer(&dev_ring, h_df2_ring_, 0) == cudaSuccess && dev_ring) {
            d_df2_ring_ = static_cast<float*>(dev_ring);
        } else {
            (void) cudaGetLastError();
        }
    }
    if (!d_df2_ring_) {
        d_df2_stage_ = (float*) dmalloc((size_t) kDf2StageRows * tap_floats * sizeof(float),
                                        "MuseGlimmer DFlash2 prompt tap stage");
    }
#elif defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP)
    h_df2_ring_ =
        (float*) hmalloc((size_t) kDf2Ring * tap_floats * sizeof(float), "MuseGlimmer DFlash2 prompt tap ring");
    d_df2_stage_ = (float*) dmalloc((size_t) kDf2StageRows * tap_floats * sizeof(float),
                                    "MuseGlimmer DFlash2 prompt tap stage");
#else
    // CUDA: defer tap-ring allocation to post-cover() init_df2_tap_ring() in on_loaded()
    // so settled cuda_tier_defaults() and post-KV VRAM headroom decide d_df2_ring_ vs host+stage.
    (void) tap_floats;
#endif
    cudaEvent_t ev = nullptr;
    ck(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming), "muse_glimmer ev_df2_tap");
    ev_df2_tap_ = ev;
    df2_pending_pos0_ = 0;
    df2_pending_n_ = 0;
    df2_fused_pos0_ = 0;
    df2_fused_n_ = 0;
    df2_in_replay_ = false;
    df2_ring_dirty_ = false;
    prompt_end_hint_ = -1;
    df2_ring_start_ = -1;
    df2_ring_end_ = 0;
    df2_owner_seq_ = -1;
    df2_synced_pos_ = -1;
    df2_warm_tokens_ = 0;
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
    df2_seqs_.clear();
    df2_batch_landing_ = nullptr;
    df2_batch_landing_cap_ = 0;
    df2_ring_owner_seq_ = -1;
    df2_ring_cache_.clear();
    df2_ring_save_tmp_.clear();
    df2_ring_cache_clock_ = 0;
#endif

    std::fprintf(stderr,
                 "strata-poly: MuseGlimmer DFlash2 drafter loaded (%s%s, %d layers, block=%d, taps=%d, "
                 "head_vocab=%lld/%d, causal=%d, swa=%d/%d, %.1f MiB VRAM, capture=%.1f ms)\n",
                 d->weight_quant_name(), d->codebook_q4() ? "+cb_q4" : "", d->config().num_layers, d->block_size(),
                 d->n_taps(), (long long) bind_rows, n_vocab_, d->is_causal() ? 1 : 0,
                 d->config().use_sliding_window ? 1 : 0, d->config().sliding_window,
                 (double) d->vram_bytes() / 1048576.0, d->ms_capture);
    df2_ = std::move(d);
}

void MuseGlimmer::on_loaded() {
#if defined(STRATA_GPU_METAL)
    if (df2_ && d_tok_embd_ && !df2_->has_device_embed()) {
        std::string err;
        bool bound_ok = false;
        const bool need_scale_fn = (tok_embd_scale_ != 1.0f);
        switch (tok_type_) {
        case 0u: case 1u: case 2u: case 6u: case 8u:
        case 12u: case 13u: case 14u: case 20u: case 23u: case 30u:
            if (!need_scale_fn) {
                bound_ok = df2_->bind_device_embed(d_tok_embd_, tok_type_, n_vocab_, err);
                break;
            }
            [[fallthrough]];
        default:
            if (q4_metal_gather_type_supported(tok_type_)) {
                const void* dev = d_tok_embd_;
                const uint32_t tt = tok_type_;
                const size_t trow = tok_row_;
                const uint64_t nv = (uint64_t) n_vocab_;
                const int ne = n_embd_;
                const float sc = tok_embd_scale_;
                bound_ok = df2_->bind_embed_fn(
                    [dev, tt, trow, nv, ne, sc](const int32_t* tok_dev, int n, float* out_dev, void* stream) {
                        q4_embed_gather(dev, tt, trow, nv, tok_dev, out_dev, ne, 1, n, sc, stream);
                    },
                    err);
            }
            break;
        }
        if (bound_ok) {
            if (!df2_->prepare(df2_->landing(), err)) {
                throw std::runtime_error("failed to re-prepare MuseGlimmer DFlash2 graphs after GPU embed bind: " + err);
            }
            std::fprintf(stderr,
                         "strata-poly: MuseGlimmer DFlash2 bound zero-copy GPU token_embd (type=%u, 0 extra RAM)\n",
                         tok_type_);
        }
    }
#elif !defined(STRATA_GPU_SYCL)
    if (const char* env_gpu_emb = env::env_nonempty_str("STRATA_POLY_CUDA_GPU_EMBED")) {
        cuda_gpu_embed_ = (env_gpu_emb[0] != '0');
    } else {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        cuda_gpu_embed_ = cuda_detail::active_cuda_tier_defaults().cuda_gpu_embed;
#else
        cuda_gpu_embed_ = false;
#endif
    }
    const int df2_emb_ov = g_muse_df2_gpu_embed_override.load(std::memory_order_relaxed);
    bool df2_emb_on = false;
    if (df2_emb_ov >= 0) {
        df2_emb_on = (df2_emb_ov != 0);
    } else {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        df2_emb_on = cuda_detail::active_cuda_tier_defaults().df2_gpu_embed;
#else
        df2_emb_on = false;
#endif
    }
    const bool want_df2_emb = df2_ && !df2_->uses_device_embed() && df2_emb_on;
    if ((want_df2_emb || cuda_gpu_embed_) && tok_embd_ && n_vocab_ > 0 && tok_row_ > 0) {
        const bool type_ok = cuda_embed_gather_type_supported(tok_type_, n_embd_);
        const size_t emb_bytes = (size_t) n_vocab_ * tok_row_;
        constexpr size_t kMinFreeHeadroom = size_t(256) << 20;
        size_t free_b = 0, total_b = 0;
        size_t free_avail = 0;
        if (type_ok && emb_bytes > 0 &&
            cudaSetDevice(device_) == cudaSuccess &&
            cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
            (free_avail = sizing_free_bytes(free_b)) >= emb_bytes + kMinFreeHeadroom) {
            void* dev_emb = nullptr;
            bool emb_is_vmm = false;
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
            if (n_moe_ == 0 && vmm_ && !opt_.dump &&
                cuda_tok_embd_vmm_.reserve_and_map(device_, emb_bytes, /*reconstruct_from_host=*/true)) {
                dev_emb = cuda_tok_embd_vmm_.base_ptr();
                emb_is_vmm = true;
            }
#endif
            if (!dev_emb && cudaMalloc(&dev_emb, emb_bytes) != cudaSuccess) {
                (void) cudaGetLastError();
                dev_emb = nullptr;
            }
            if (dev_emb) {
                auto free_dev_emb = [&]() noexcept {
                    if (emb_is_vmm) cuda_tok_embd_vmm_.reset();
                    else (void) cudaFree(dev_emb);
                };
                bool upload_ok =
                    cudaMemcpyAsync(dev_emb, tok_embd_, emb_bytes, cudaMemcpyHostToDevice, cs(st_)) == cudaSuccess;
                if (upload_ok && emb_is_vmm && cuda_tok_embd_vmm_.reserved_bytes() > emb_bytes) {
                    upload_ok = cudaMemsetAsync(static_cast<uint8_t*>(dev_emb) + emb_bytes, 0,
                                                cuda_tok_embd_vmm_.reserved_bytes() - emb_bytes, cs(st_)) ==
                                cudaSuccess;
                }
                if (upload_ok && cudaStreamSynchronize(cs(st_)) == cudaSuccess) {
                    cuda_tok_embd_ = dev_emb;
                    if (want_df2_emb) {
                        std::string err;
                        bool bound_ok = false;
                        if (tok_type_ == kTypeNVFP4 || tok_embd_scale_ != 1.0f) {
                            const void* dev = dev_emb;
                            const uint32_t tt = tok_type_;
                            const size_t trow = tok_row_;
                            const uint64_t nv = (uint64_t) n_vocab_;
                            const int ne = n_embd_;
                            const float sc = tok_embd_scale_;
                            bound_ok = df2_->bind_embed_fn(
                                [dev, tt, trow, nv, ne, sc](const int32_t* tok_dev, int n, float* out_dev, void* stream) {
                                    cuda_embed_gather(dev, tt, trow, nv, tok_dev, out_dev, ne, 1, n, sc, stream);
                                },
                                err);
                        } else {
                            bound_ok = df2_->bind_device_embed(dev_emb, tok_type_, n_vocab_, err);
                        }
                        if (bound_ok) {
                            if (!df2_->prepare(df2_->landing(), err)) {
                                throw std::runtime_error(
                                    "failed to re-prepare MuseGlimmer DFlash2 graphs after GPU embed bind: " + err);
                            }
                            std::fprintf(stderr,
                                         "strata-poly: MuseGlimmer DFlash2 bound GPU token_embd "
                                         "(type=%u, %.1f MiB, %.1f GiB free)\n",
                                         tok_type_, (double) emb_bytes / 1048576.0,
                                         (double) (free_avail - emb_bytes) / 1073741824.0);
                        } else {
                            std::fprintf(stderr,
                                         "strata-poly: MuseGlimmer DFlash2 GPU token_embd bind failed (%s); "
                                         "keeping host embed\n",
                                         err.c_str());
                            if (!cuda_gpu_embed_) {
                                free_dev_emb();
                                cuda_tok_embd_ = nullptr;
                            }
                        }
                    } else {
                        std::fprintf(stderr,
                                     "strata-poly: MuseGlimmer prefill bound GPU token_embd "
                                     "(type=%u, %.1f MiB, %.1f GiB free)\n",
                                     tok_type_, (double) emb_bytes / 1048576.0,
                                     (double) (free_avail - emb_bytes) / 1073741824.0);
                    }
                } else {
                    (void) cudaGetLastError();
                    free_dev_emb();
                }
            }
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    // Wire GPU-resident token_embd into Engine::d_tok_embd_ so Solo run()/try_eval_full_graph() and Batch step()
    // gather embeddings directly on GPU via q4_embed_gather instead of CPU embed_rows() + H2D copy2().
    // Ownership stays strictly with cuda_tok_embd_ (freed in ~MuseGlimmer); d_tok_ids_/h_tok_ids_ are owned by Engine.
    if (cuda_gpu_embed_ && cuda_tok_embd_ && !split_ && lo_ == 0 &&
        (q4_embed_gather_supported(tok_type_, n_embd_) || cuda_embed_gather_type_supported(tok_type_, n_embd_))) {
        if (!d_tok_ids_ || !h_tok_ids_) {
            const int cap = std::max({rows_, opt_.window, opt_.batch, batch_window_rows_cap(), 64});
            d_tok_ids_ = (int32_t*) dmalloc((size_t) cap * sizeof(int32_t), "token ids");
            h_tok_ids_ = (int32_t*) hmalloc((size_t) cap * sizeof(int32_t), "token ids");
            tok_ids_cap_ = cap;
        }
        d_tok_embd_ = cuda_tok_embd_;
    }
#endif
#endif
    has_q4k_proj_ = false;
    for (const auto& b : blocks_) {
        if ((int) b.wq.type == 12 || (int) b.wqkv.type == 12 || (int) b.wgate.type == 12 ||
            (int) b.wo.type == 12 || (int) b.ffn_gate.type == 12 || (int) b.ffn_up.type == 12 ||
            (int) b.ffn_down.type == 12) {
            has_q4k_proj_ = true;
            break;
        }
    }
    has_nvfp4_ada_dense_ = false;
    all_blocks_nvfp4_ = false;
    nvfp4_ada_on_ = false;
#if defined(STRATA_POLY_NVFP4_ADA) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!nvfp4_dense_on_ && nvfp4_ada::device_supported(device_)) {
        auto is_ada_nv4 = [](const Dev& d) noexcept {
            return d.p != nullptr && d.type == kTypeNVFP4 && d.n_in >= 64 && (d.n_in & 63) == 0 && d.n_out > 0;
        };
        const int il_lo = std::max(0, lo_);
        const int il_hi = std::min(hi_, (int) blocks_.size());
        bool any_nv4 = is_ada_nv4(output_);
        bool all_nv4 = (il_lo < il_hi) && (n_embd_ & 63) == 0 &&
                       (((n_head_ * head_dim_) & 63) == 0) && (n_ff_ & 63) == 0;
        for (int il = il_lo; il < il_hi; ++il) {
            const auto& b = blocks_[(size_t) il];
            const bool qkv_any = b.wqkv.p ? is_ada_nv4(b.wqkv)
                                          : (is_ada_nv4(b.wq) || is_ada_nv4(b.wk) || is_ada_nv4(b.wv));
            const bool qkv_all = b.wqkv.p ? is_ada_nv4(b.wqkv)
                                          : (is_ada_nv4(b.wq) && is_ada_nv4(b.wk) && is_ada_nv4(b.wv));
            if (qkv_any || is_ada_nv4(b.wgate) || is_ada_nv4(b.wo) ||
                is_ada_nv4(b.ffn_gate) || is_ada_nv4(b.ffn_up) || is_ada_nv4(b.ffn_down)) {
                any_nv4 = true;
            }
            if (!(qkv_all && is_ada_nv4(b.wgate) && is_ada_nv4(b.wo) &&
                  is_ada_nv4(b.ffn_gate) && is_ada_nv4(b.ffn_up) && is_ada_nv4(b.ffn_down))) {
                all_nv4 = false;
            }
        }
        has_nvfp4_ada_dense_ = any_nv4;
        all_blocks_nvfp4_ = all_nv4;
        nvfp4_ada_on_ = !nvfp4_dense_on_ && !opt_.dump && has_nvfp4_ada_dense_ && nvfp4_ada::active();
        if (df2_ && nvfp4_ada_on_ && output_.type == kTypeNVFP4) {
            df2_->bind_head_gemm_fn([](const void* hw, float hs, const float* x, float* y, int M, int N, int K,
                                       void* st, void* scratch, size_t scratch_bytes) -> bool {
                return nvfp4_ada::dense_gemm_f32(hw, hs, x, y, M, N, K, st, scratch, scratch_bytes);
            });
            std::string err;
            if (!df2_->prepare(df2_->landing(), err)) {
                throw std::runtime_error(
                    "failed to re-prepare MuseGlimmer DFlash2 graphs after Ada NVFP4 head bind: " + err);
            }
        }
    }
#endif
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (nvfp4_dense_on_) {
        nvfp4_ctx_.end_upload(st_);
        std::vector<int> nk;
        int max_k = n_embd_;
        int max_n_pad = (n_embd_ + 127) & ~127;
        auto add_nk = [&](const muse_nvfp4_dense::Nvfp4Matrix& m) {
            if (!m.valid()) return;
            max_n_pad = std::max(max_n_pad, m.n_out_pad128);
            max_k = std::max(max_k, m.n_in);
            for (size_t i = 0; i + 1 < nk.size(); i += 2) {
                if (nk[i] == m.n_out && nk[i + 1] == m.n_in) return;
            }
            nk.push_back(m.n_out);
            nk.push_back(m.n_in);
        };
        for (const auto& b : blocks_) {
            add_nk(b.nv4_qkv_gate);
            add_nk(b.nv4_qkv);
            add_nk(b.nv4_q);
            add_nk(b.nv4_k);
            add_nk(b.nv4_v);
            add_nk(b.nv4_gate);
            add_nk(b.nv4_wo);
            add_nk(b.nv4_gate_up);
            add_nk(b.nv4_ffn_gate);
            add_nk(b.nv4_ffn_up);
            add_nk(b.nv4_ffn_down);
        }
        if (nvfp4_head_.valid()) {
            add_nk(nvfp4_head_);
        }
        const int max_m = std::min(4096, std::max({rows_, buf_rows_, opt_.prompt_batch, batch_window_rows_cap(),
                                                   opt_.window, 512}));
        std::vector<int> mb;
        mb.push_back(15);
        for (int m = 16; m <= std::min(max_m, 512); m += 16) mb.push_back(m);
        for (int m = 1024; m <= max_m; m += 512) mb.push_back(m);
        const auto t_pw0 = std::chrono::steady_clock::now();
        nvfp4_ctx_.prewarm(max_m, max_k, max_n_pad, nk.data(), (int) (nk.size() / 2),
                           mb.data(), (int) mb.size(), st_, /*with_bf16=*/false, /*n_slots=*/1);
        const double pw_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - t_pw0).count();
        std::fprintf(stderr,
                     "strata-poly: MuseGlimmer NVFP4 prewarm: sm_count=%d sm120_plan=%d max_m=%d shapes=%zu "
                     "buckets=%zu (%.1f ms)\n",
                     nvfp4_ctx_.sm_count(), nvfp4_ctx_.sm120_plan_active() ? 1 : 0,
                     max_m, nk.size() / 2, mb.size(), pw_ms);
        nv4_sm121_pf_ready_ = false;
        if (nvfp4_ctx_.sm121_l2_prefill_active() && !blocks_.empty()) {
            bool any_paired = false;
            bool any_dyn_gu = false;
            int pair_n_used = 0;
            bool all_ok = (n_embd_ <= 8192 && (n_embd_ & 63) == 0 &&
                           head_dim_ == 128 && (n_rot_ == 128 || n_rot_ == 0));
            for (const auto& b : blocks_) {
                if (b.nv4_gate_up.valid() && b.nv4_gate_up.pair_n > 0) {
                    any_paired = true;
                    pair_n_used = b.nv4_gate_up.pair_n;
                    if (!b.nv4_gate_up.has_in_scale) any_dyn_gu = true;
                }
                if (!b.nv4_qkv_gate.valid() || !b.nv4_wo.valid() ||
                    !b.nv4_gate_up.valid() || b.nv4_gate_up.pair_n <= 0 ||
                    !b.nv4_ffn_down.valid() || !b.nv4_ffn_down.has_in_scale) {
                    all_ok = false;
                }
            }
            if (any_paired && pair_n_used > 0) {
                const int q_dim = n_head_ * head_dim_;
                const int kv_dim = n_kv_ * head_dim_;
                const int qkvg_n = 2 * q_dim + 2 * kv_dim;
                std::vector<int> dec_mb;
                for (int m : mb) {
                    if (m <= 512) dec_mb.push_back(m);
                }
                const auto t_s2 = std::chrono::steady_clock::now();
                nvfp4_ctx_.prewarm_sm121_prefill(max_m, n_embd_, all_ok ? q_dim : 0, all_ok ? qkvg_n : 0,
                                                 n_ff_, pair_n_used, dec_mb.data(), (int) dec_mb.size(), st_,
                                                 /*need_dyn_gu_bf16=*/all_ok && any_dyn_gu);
                nv4_sm121_pf_ready_ = all_ok;
                const double s2_ms = std::chrono::duration<double, std::milli>(
                    std::chrono::steady_clock::now() - t_s2).count();
                std::fprintf(stderr,
                             "strata-poly: MuseGlimmer SM121 L2-paired prefill prewarm: ready=%d pair_n=%d max_m=%d (%.1f ms)\n",
                             nv4_sm121_pf_ready_ ? 1 : 0, pair_n_used, max_m, s2_ms);
            }
        }
    }
    init_df2_tap_ring();
    if (df2_) {
        df2_->warm_ctx_cublas();
    }
    if (!opt_.dump && !nvfp4_dense_on_ && nvfp4_prefill::enabled() && nvfp4_prefill::keep_scratch_enabled()) {
        if (cudaSetDevice(device_) == cudaSuccess) {
            nvfp4_prefill::warm(st_);
            const int max_rows =
                std::min(buf_rows_ > 0 ? std::min(opt_.prompt_batch, buf_rows_) : opt_.prompt_batch, 4096);
            std::vector<nvfp4_prefill::PreallocProj> projs;
            auto add_proj = [&](const Dev& w, bool uses_y_bf16) {
                if (!w.p || !nvfp4_prefill::takes((int) w.type, w.n_in, w.n_out, max_rows)) return;
                for (auto& existing : projs) {
                    if (existing.n_in == w.n_in && existing.n_out == w.n_out) {
                        existing.uses_y_bf16 = existing.uses_y_bf16 || uses_y_bf16;
                        return;
                    }
                }
                projs.push_back(nvfp4_prefill::PreallocProj{w.n_in, w.n_out, uses_y_bf16});
            };
            for (const auto& b : blocks_) {
                if (b.wqkv.p) {
                    add_proj(b.wqkv, /*uses_y_bf16=*/true);
                } else {
                    add_proj(b.wq, /*uses_y_bf16=*/true);
                    add_proj(b.wk, /*uses_y_bf16=*/true);
                    add_proj(b.wv, /*uses_y_bf16=*/true);
                }
                add_proj(b.wgate, /*uses_y_bf16=*/true);
                add_proj(b.wo, /*uses_y_bf16=*/true);
                const bool swiglu_ok =
                    g_ != nullptr && u_ != nullptr && buf_rows_ >= max_rows &&
                    b.ffn_gate.p && b.ffn_up.p && b.ffn_down.p &&
                    b.ffn_gate.n_in == n_embd_ && b.ffn_up.n_in == n_embd_ &&
                    b.ffn_gate.n_out == b.ffn_up.n_out && b.ffn_down.n_in == b.ffn_gate.n_out &&
                    nvfp4_prefill::takes((int) b.ffn_gate.type, b.ffn_gate.n_in, b.ffn_gate.n_out, max_rows) &&
                    nvfp4_prefill::takes((int) b.ffn_up.type, b.ffn_up.n_in, b.ffn_up.n_out, max_rows) &&
                    nvfp4_prefill::takes((int) b.ffn_down.type, b.ffn_down.n_in, b.ffn_down.n_out, max_rows);
                // When run_ffn_swiglu runs, gate/up write into caller's g_/u_ scratch rather than st.y_bf16.
                add_proj(b.ffn_gate, /*uses_y_bf16=*/!swiglu_ok);
                add_proj(b.ffn_up, /*uses_y_bf16=*/!swiglu_ok);
                add_proj(b.ffn_down, /*uses_y_bf16=*/true);
            }
            if (!projs.empty()) {
                if (nvfp4_prefill::preallocate(max_rows, projs.data(), projs.size(), st_)) {
                    nvfp4_prefill_dirty_ = true;
                }
            }
        } else {
            (void) cudaGetLastError();
        }
    }
#endif
    {
        std::string active;
        auto add_flag = [&](const char* name) {
            if (!active.empty()) active.push_back(',');
            active += name;
        };
#if defined(STRATA_GPU_METAL)
        const auto md = metal_detail::metal_tier_defaults_now();
        const bool m3_off = !metal_detail::metal_force_m3_enabled();
        const bool mpp_ok = opt_.metal_optimize && m3_off && metal_detail::hw_topo().is_apple10;
        const bool df2_is_q4 = (df2_ && std::strcmp(df2_->weight_quant_name(), "Q4_0") == 0);
        if (df2_is_q4) {
            add_flag((opt_.metal_optimize && md.muse_df2_q4) ? "muse_df2_q4" : "df2_quant=Q4_0");
        }
        if (mpp_ok && metal_detail::dense_a10_q4k_hoist_flag_on()) {
            add_flag("muse_q4k_mpp");
            if (metal_detail::dense_a10_q4k_m5u_flag_on()) add_flag("muse_q4k_m5u");
            if (metal_detail::dense_a10_q4k_wide_flag_on()) add_flag("muse_q4k_wide");
        }
        if (planar_q4k_n16_tensors_ > 0) {
            add_flag("planar_q4k_n16");
            if (output_.p && poly::metal_planar_pack_query(output_.p) == poly::PlanarPackFormat::Q4_K_N16) {
                add_flag("planar_q4k_n16_head");
            }
            if (mpp_ok && metal_muse_q4k_w4_flag_on()) add_flag("muse_q4k_w4");
        }
        if (mpp_ok && metal_muse_attn_batch_flag_on()) add_flag("muse_attn_batch");
        if (mpp_ok && metal_muse_attn_batch_devq_flag_on()) add_flag("muse_attn_batch_devq");
        if (mpp_ok && metal_muse_kv_cow_flag_on()) add_flag("muse_kv_cow");
        if (supports_batch_df2()) {
            add_flag("muse_batch_df2");
            if (muse_batch_df2_detail::metal_muse_co_df2_enabled()) add_flag("muse_co_df2");
            if (mpp_ok && metal_detail::df2_b16_adapt_flag_on()) {
                add_flag("df2_b16_adapt");
                if (metal_detail::df2_batch_b_eff_flag_on()) add_flag("df2_batch_b_eff");
            }
        }
        if (mpp_ok && df2_is_q4 && metal_detail::df2_a10_q4_enabled()) {
            add_flag("df2_a10_q4");
            const int occ_mode = metal_detail::df2_q4_occ_route_mode();
            if (occ_mode == 2) add_flag("df2_q4_occ_route=2");
            else if (occ_mode == 1) add_flag("df2_q4_occ_route=1");
        }
        if (mpp_ok && metal_detail::metal_fp16_slice_gemm_flag_on()) add_flag("fp16_slice_gemm");
        if (mpp_ok && metal_flash128_gqa_dkv_flag_on()) add_flag("flash128_gqa_dkv");
        if (mpp_ok && metal_attn_q8_mpp_flag_on()) add_flag("attn_q8_mpp");
        if (m3_off && md.bco_prefix_restore) add_flag("bco_prefix_restore");
        if (m3_off && md.coalesce_warm_unread) add_flag("coalesce_warm_unread");
        if (m3_off && md.coalesce_shared_prefix) add_flag("coalesce_shared_prefix");
        if (pack_prefill_enabled()) {
            add_flag("muse_pack_prefill");
        }
        if (tree16_en_ && tree16_verify_supported()) {
            add_flag(tree16_residual_en_ ? "muse_tree16_res" : "muse_tree16");
        }
        if (df2_) {
            if (metal_detail::df2_kv_fp16_enabled()) add_flag("df2_kv_fp16");
            if (metal_detail::df2_conv_vec_enabled()) add_flag("df2_conv_vec");
            if (metal_detail::df2_topk_vec4_enabled()) add_flag("df2_topk_vec4");
            if (metal_detail::df2_select_fast_enabled()) add_flag("df2_select_fast");
            if (muse_auto_window_clamped_) {
                const std::string wcap = "muse_auto_window=" + std::to_string(opt_.window);
                add_flag(wcap.c_str());
            }
        }
        if (mpp_ok) {
            poly::warm_attention_pipelines();
        }
#elif STRATA_POLY_MUSE_CUDA_KERNELS
        const bool nv4_d128 = nvfp4_kv() && muse_nvfp4_d128::enabled();
        if (kv_cow_on() && (!nvfp4_kv() || nv4_d128)) add_flag("muse_kv_cow");
        if (muse_cascade_attn_enabled() && (!nvfp4_kv() || nv4_d128)) add_flag("muse_cascade_attn");
        if (pack_prefill_enabled()) add_flag("muse_pack_prefill");
        if (wide_mmvq::fast_wide_explicit_enabled()) add_flag("muse_wide_fast");
        if (fast_head_norm_rope_enabled()) add_flag("fast_head_norm_rope");
        if (df2_b16_fast_enabled()) add_flag("df2_b16_fast");
        if (df2_ctx_batch_tc_enabled()) add_flag("df2_ctx_batch_tc");
#if !defined(STRATA_USE_HIP)
        if (draft_head_screen_enabled()) add_flag("draft_screen");
        if ((!nvfp4_kv() || swa_q8()) && attn_flash128_v2::mode() > 0) add_flag("flash128_v2");
        if (nvfp4_prefill::nvfp4_mode() > 0) add_flag("nvfp4_prefill");
        if (nvfp4_prefill::enabled() && nvfp4_prefill::keep_scratch_enabled()) add_flag("nvfp4_keep_scratch");
        if (d_df2_ring_ && df2_ring_dev_owned_) add_flag("muse_df2_gpu_ring");
        if (df2_ && df2_ctx_cublas_enabled()) add_flag("df2_ctx_cublas");
        const auto env_is_blank = [](const char* v) noexcept {
            if (!v) return true;
            while (*v == ' ' || *v == '\t' || *v == '\r' || *v == '\n') ++v;
            return *v == '\0';
        };
        if (default_dcut_min_slope() < 0.16 && env_is_blank(env::env_str("STRATA_POLY_DCUT_MIN_SLOPE"))) {
            add_flag("muse_dcut_low_slope");
        }
        if (!nvfp4_kv() && swa_q8() && muse_q8_decode_v2_enabled()) add_flag("muse_q8_decode_v2");
        const int q8_grp = prefill_q8::q8_prefill_grp();
        if (q8_grp > 32 && dense_tc_ != nullptr && DenseTc::enabled() &&
            prefill_q8::gemm_grp_supported(q8_grp)) {
            bool has_q8_req = false;
            for (const auto& b : blocks_) {
                if ((b.wq.p && DenseTc::is_q8_requant_type((int) b.wq.type)) ||
                    (b.wqkv.p && DenseTc::is_q8_requant_type((int) b.wqkv.type)) ||
                    (b.wgate.p && DenseTc::is_q8_requant_type((int) b.wgate.type)) ||
                    (b.wk.p && DenseTc::is_q8_requant_type((int) b.wk.type)) ||
                    (b.wv.p && DenseTc::is_q8_requant_type((int) b.wv.type)) ||
                    (b.wo.p && DenseTc::is_q8_requant_type((int) b.wo.type)) ||
                    (b.ffn_gate.p && DenseTc::is_q8_requant_type((int) b.ffn_gate.type)) ||
                    (b.ffn_up.p && DenseTc::is_q8_requant_type((int) b.ffn_up.type)) ||
                    (b.ffn_down.p && DenseTc::is_q8_requant_type((int) b.ffn_down.type))) {
                    has_q8_req = true;
                    break;
                }
            }
            if (has_q8_req) {
                add_flag(q8_grp == 128 ? "q8_prefill_grp=128" : "q8_prefill_grp=256");
            }
        }
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
        if (supports_batch_df2()) add_flag("muse_batch_df2");
#endif
        if (nvfp4_dense_on_) add_flag("muse_nvfp4_dense");
        if (nv4_sm121_pf_ready_) add_flag("muse_sm121_l2_prefill");
        if (nvfp4_ada_dense_active()) add_flag("muse_nvfp4_ada");
#endif
        if (nv4_d128) add_flag("nvfp4_d128");
        if (cuda_gpu_embed_) add_flag("cuda_gpu_embed");
        if (df2_ && df2_->uses_device_embed()) add_flag("df2_gpu_embed");
#endif
        std::fprintf(stderr, "strata-poly: MuseGlimmer active defaults: [%s]\n",
                     active.empty() ? "none" : active.c_str());
#if defined(STRATA_GPU_METAL)
        if (planar_q4k_n16_tensors_ > 0) {
            std::fprintf(stderr,
                         "strata-poly: MuseGlimmer planar TileQ4K_N16: %d tensors (%.2f GiB, 0 B extra VRAM, %.1f ms)\n",
                         planar_q4k_n16_tensors_,
                         double(planar_q4k_n16_bytes_) / double(1ULL << 30),
                         planar_q4k_n16_ms_);
        }
#endif
    }
}

bool MuseGlimmer::can_gpu_embed_rows(const int32_t* tokens, int64_t pos, int n) const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!cuda_gpu_embed_ || !cuda_tok_embd_ || !tokens || n < 256 || tok_row_ == 0 ||
        !cuda_embed_gather_type_supported(tok_type_, n_embd_)) {
        return false;
    }
    for (int t = 0; t < n; ++t) {
        if (image_at(pos + t) != nullptr) return false;
        if (tokens[t] < 0 || tokens[t] >= n_vocab_) return false;
    }
    return true;
#else
    (void) tokens;
    (void) pos;
    (void) n;
    return false;
#endif
}

bool MuseGlimmer::try_gpu_embed_rows(const int32_t* tokens, int64_t pos, int n, float* dst_dev) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
    if (!dst_dev || !can_gpu_embed_rows(tokens, pos, n)) return false;
    if (cudaSetDevice(device_) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (!ev_cuda_tok_ids_) {
        cudaEvent_t ev = nullptr;
        if (cudaEventCreateWithFlags(&ev, cudaEventDisableTiming) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        ev_cuda_tok_ids_ = ev;
    }
    if (cuda_tok_ids_pending_) {
        if (cudaEventSynchronize((cudaEvent_t) ev_cuda_tok_ids_) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        cuda_tok_ids_pending_ = false;
    }
    if (n > cuda_tok_ids_cap_) {
        const int want = std::max(n, rows_);
        const size_t bytes = (size_t) want * sizeof(int32_t);
        int32_t* new_d = nullptr;
        int32_t* new_h = nullptr;
        if (cudaMalloc(&new_d, bytes) != cudaSuccess || cudaMallocHost(&new_h, bytes) != cudaSuccess) {
            if (new_d) (void) cudaFree(new_d);
            if (new_h) (void) cudaFreeHost(new_h);
            (void) cudaGetLastError();
            return false;
        }
        if (cuda_d_tok_ids_) (void) cudaFree(cuda_d_tok_ids_);
        if (cuda_h_tok_ids_) (void) cudaFreeHost(cuda_h_tok_ids_);
        cuda_d_tok_ids_ = new_d;
        cuda_h_tok_ids_ = new_h;
        cuda_tok_ids_cap_ = want;
    }
    std::memcpy(cuda_h_tok_ids_, tokens, (size_t) n * sizeof(int32_t));
    if (cudaMemcpyAsync(cuda_d_tok_ids_, cuda_h_tok_ids_, (size_t) n * sizeof(int32_t), cudaMemcpyHostToDevice,
                        cs(st_)) != cudaSuccess ||
        cudaEventRecord((cudaEvent_t) ev_cuda_tok_ids_, cs(st_)) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    cuda_tok_ids_pending_ = true;
    cuda_embed_gather(cuda_tok_embd_, tok_type_, tok_row_, (uint64_t) n_vocab_, cuda_d_tok_ids_, dst_dev, n_embd_,
                      streams(), n, embed_scale(), st_);
    return true;
#else
    (void) tokens;
    (void) pos;
    (void) n;
    (void) dst_dev;
    return false;
#endif
}

bool MuseGlimmer::metal_df2_fuse_next_enabled() noexcept {
#if defined(STRATA_GPU_METAL)
    static const int env = [] {
        const char* v = env::env_nonempty_str("STRATA_METAL_DF2_FUSE_NEXT");
        if (v) return v[0] == '1' ? 1 : 0;
        return -1;
    }();
    return env >= 0 ? (env != 0) : metal_detail::hw_topo().is_apple10;
#else
    return false;
#endif
}

double MuseGlimmer::default_dcut_min_slope() const noexcept {
#if defined(STRATA_GPU_METAL)
    if (opt_.metal_optimize && metal_detail::metal_autotune_enabled() &&
        !metal_detail::metal_force_m3_enabled() &&
        metal_detail::is_apple10_verified_tier(metal_detail::hw_topo())) {
        return 0.002;
    }
#elif !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (cuda_detail::active_cuda_tier_defaults().muse_dcut_low_slope) {
        return nvfp4_sm120_plan_active() ? 0.002 : 0.02;
    }
#endif
    return Engine::default_dcut_min_slope();
}

bool MuseGlimmer::default_solo_leviathan_dcut() const noexcept {
    // Disabled by default: eliminates non-F0-measurable TVD distortion on SM120 96G and Apple10;
    // explicit STRATA_POLY_LEVIATHAN_DCUT=1 opt-in remains supported via leviathan_dcut_enabled().
    return false;
}

bool MuseGlimmer::default_full_draft_window() const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return nvfp4_dense_on_ && nvfp4_ctx_.sm121_pad16_active();
#else
    return false;
#endif
}

bool MuseGlimmer::step_wkey_uses_max_room(int R) const {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    // Whitelist strictly to the measured sm120-96g-linux Muse-Glimmer autotune tier
    // (muse_dcut_low_slope == true only on sm120-96g-linux Muse, false on GB10 / sm_89 / AUTOTUNE=0).
    if (!poly::cuda_canon_wkey_enabled() || !cuda_detail::active_cuda_tier_defaults().muse_dcut_low_slope) {
        return false;
    }
#if defined(STRATA_POLY_MUSE_CO_DF2)
    if (df2_step_capture_) return false;
#endif
    if (R < 1 || head_dim_ != 128 || n_kv_ <= 0 || n_head_ != n_kv_ * 16 ||
        ro_step_verify_tree_ || ro_step_verify_tree16_ ||
        q_ == nullptr || att_ == nullptr || score_ == nullptr || at_ == nullptr ||
        !muse_sm80_supported(device_)) {
        return false;
    }
    // Global layers in attn_rows() must take SM80+ dynamic-at[0] 2-segment / Cascade paths where `sized`
    // only chooses the captured Split-K count and kernels iterate live [0, at[0] + rows) without truncation.
    if (nvfp4_kv()) return muse_nvfp4_d128::enabled();
    return muse_cascade_attn_enabled();
#else
    (void) R;
    return false;
#endif
}

bool MuseGlimmer::can_fuse_draft() const {
#if defined(STRATA_GPU_METAL)
    if (!metal_df2_fuse_next_enabled() || !df2_ || !df2_->has_device_embed() ||
        win_tree_verify_ || win_tree16_verify_ || df2_->tree16_mode() ||
        !(dflash2_draw_context().temperature <= 0.0f))
        return false;
    if (bell_ || in_read_ || df2_ring_dirty_ || df2_in_replay_ || df2_pending_n_ > 0) return false;
    if (supports_batch_df2()) {
        if (bound_ != 0 || df2_seqs_.empty()) return false;
        const auto& s0 = df2_seqs_[0];
        return s0.pending_n == 0 && s0.synced_pos == pos_;
    }
    if (df2_owner_seq_ != bound_ || df2_synced_pos_ != pos_) return false;
    return true;
#else
    return false;
#endif
}

bool MuseGlimmer::fuse_draft_after_window(const int32_t* w, int t) {
#if defined(STRATA_GPU_METAL)
    if (!can_fuse_draft() || pass_ || !d_picks_ || !d_tok_ids_ || !w ||
        t < 1 || t > df2_->block_size() || t > DFlash2Drafter::kMaxBlockRows)
        return false;
    for (int i = 0; i < t; ++i) {
        if (w[i] < 0 || w[i] >= n_vocab_) return false;
    }
    const int room = (int) std::min<int64_t>(opt_.window - 1, opt_.max_context - pos_ - t);
    const int nd = std::min(room, df2_->block_size() - 1);
    if (nd < 1) return false;
    if (nd != df2_->max_drafts()) df2_->set_max_drafts(nd);
    if (!d_tok_embd_ && h_tok_ids_) {
        std::memcpy(h_tok_ids_, w, (size_t) t * sizeof(int32_t));
        copy2(h_tok_ids_, d_tok_ids_, t, nullptr, nullptr, 0, st_);
    }
    std::string err;
    if (!df2_->draft_fused_after_window(df2_->landing(), t, d_picks_, d_tok_ids_, pos_, st_, err)) {
        std::fprintf(stderr, "strata-poly: MuseGlimmer fused DFlash2 draft skipped (%s)\n", err.c_str());
        return false;
    }
    df2_pending_n_ = 0;
    df2_fused_pos0_ = pos_;
    df2_fused_n_ = t;  // refined to exact right+1 in on_fused_draft_synced()
    return true;
#else
    (void) w;
    (void) t;
    return false;
#endif
}

void MuseGlimmer::on_fused_draft_synced() {
#if defined(STRATA_GPU_METAL)
    if (!df2_ || !fused_draft_ready_) return;
    int32_t toks[DFlash2Drafter::kMaxBlockDrafts] = {};
    float probs[DFlash2Drafter::kMaxBlockDrafts] = {};
    int right = 0;
    int32_t anchor = 0;
    df2_->read_fused_draft(toks, probs, &right, &anchor);
    const int nd = df2_->max_drafts();
    for (int i = 0; i < nd; ++i) {
        h_block_[i].token = toks[i];
        h_block_[i].prob = probs[i];
    }
    block_n_ = nd;
    df2_fused_n_ = right + 1;
#endif
}

bool MuseGlimmer::direct_df2_tap_target(int il, int n, float*& dst, int64_t& stride) const noexcept {
    dst = nullptr;
    stride = 0;
    if (!df2_ || n <= 0 || n_embd_ <= 0 || in_co_read_ || block_pass_ ||
        il < lo_ || il + 1 >= hi_ || il >= (int) df2_tap_slot_.size()) {
        return false;
    }
    const int slot = df2_tap_slot_[(size_t) il];
    if (slot < 0) return false;
    const int nt = df2_->n_taps();
    if (nt <= 0) return false;
    const int64_t tap_stride = (int64_t) nt * (int64_t) n_embd_;
    if (!rows_of_ && !in_step_) {
        if (in_read_ || df2_in_replay_ || n > DFlash2Drafter::kLandingRows || !df2_->landing()) return false;
        float* const p = df2_->landing() + (size_t) slot * (size_t) n_embd_;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) != 0u || (tap_stride & 3) != 0) return false;
        dst = p;
        stride = tap_stride;
        return true;
    }
#if defined(STRATA_POLY_MUSE_BATCH_DF2_BACKEND)
#if defined(STRATA_POLY_MUSE_CO_DF2)
    const bool batch_tap = (ro_step_verify_ || df2_step_capture_);
#else
    const bool batch_tap = ro_step_verify_;
#endif
    if (batch_tap && supports_batch_df2() && df2_batch_landing_ && n <= df2_batch_landing_cap_) {
        float* const p = df2_batch_landing_ + (size_t) slot * (size_t) n_embd_;
        if ((reinterpret_cast<uintptr_t>(p) & 15u) != 0u || (tap_stride & 3) != 0) return false;
        dst = p;
        stride = tap_stride;
        return true;
    }
#endif
    return false;
}

bool MuseGlimmer::can_defer_post_ffn(int il, int n) const noexcept {
    if (il < lo_ || il + 1 >= hi_) return false;
    if (opt_.dump || in_co_read_ || active_pack_ != nullptr) return false;
#if defined(STRATA_GPU_METAL)
    if (agg_layer_head_) return false;
#endif
    if (df2_ && il < (int) df2_tap_slot_.size() && df2_tap_slot_[(size_t) il] >= 0) {
        float* tap_dst = nullptr;
        int64_t tap_stride = 0;
        return direct_df2_tap_target(il, n, tap_dst, tap_stride);
    }
    return true;
}

int MuseGlimmer::attn_q8_req_grp(const Block& B, int n) const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (opt_.dump || draft_graph_rec_ ||
        (in_step_ && cuda_step_r64_active() && n <= cuda_step_r64_cap()) ||
        dense_tc_ == nullptr || !DenseTc::enabled() || !DenseTc::q8_requant_enabled() ||
        !prefill_q8::q8_tc_enabled() || n < DenseTc::q8_requant_min_rows()) {
        return 0;
    }
    if (B.wqkv.p || !B.wq.p || !B.wgate.p || !B.wk.p || !B.wv.p) return 0;
    if (B.wq.n_in != n_embd_ || B.wgate.n_in != n_embd_ ||
        B.wk.n_in != n_embd_ || B.wv.n_in != n_embd_) return 0;
    auto ok_q8 = [&](const Dev& d) {
        return !nvfp4_prefill::takes((int) d.type, d.n_in, d.n_out, n) &&
               DenseTc::is_q8_requant_type((int) d.type) &&
               dense_tc_->supported((int) d.type, d.n_in, d.n_out, n);
    };
    if (!ok_q8(B.wq) || !ok_q8(B.wgate) || !ok_q8(B.wk) || !ok_q8(B.wv)) return 0;
    const int g = DenseTc::effective_q8_requant_grp((int) B.wq.type, n_embd_, n);
    if (g != DenseTc::effective_q8_requant_grp((int) B.wgate.type, n_embd_, n) ||
        g != DenseTc::effective_q8_requant_grp((int) B.wk.type, n_embd_, n) ||
        g != DenseTc::effective_q8_requant_grp((int) B.wv.type, n_embd_, n)) {
        return 0;
    }
    return g;
#else
    (void) B;
    (void) n;
    return 0;
#endif
}

int MuseGlimmer::ffn_q8_req_grp(const Block& B, int n) const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP)
    if (opt_.dump || draft_graph_rec_ ||
        (in_step_ && cuda_step_r64_active() && n <= cuda_step_r64_cap()) ||
        dense_tc_ == nullptr || !DenseTc::enabled() || !DenseTc::q8_requant_enabled() ||
        !prefill_q8::q8_tc_enabled() || n < DenseTc::q8_requant_min_rows()) {
        return 0;
    }
    const int n_ff = B.ffn_down.n_in;
    if (g_ == nullptr || u_ == nullptr || buf_rows_ < n) return 0;
    if (!B.ffn_gate.p || !B.ffn_up.p) return 0;
    if (B.ffn_gate.n_in != n_embd_ || B.ffn_up.n_in != n_embd_ ||
        B.ffn_gate.n_out != n_ff || B.ffn_up.n_out != n_ff) return 0;
    if (nvfp4_prefill::takes((int) B.ffn_gate.type, n_embd_, n_ff, n) ||
        nvfp4_prefill::takes((int) B.ffn_up.type, n_embd_, n_ff, n)) {
        return 0;
    }
    if (!DenseTc::is_q8_requant_type((int) B.ffn_gate.type) ||
        !DenseTc::is_q8_requant_type((int) B.ffn_up.type) ||
        !dense_tc_->supported((int) B.ffn_gate.type, n_embd_, n_ff, n) ||
        !dense_tc_->supported((int) B.ffn_up.type, n_embd_, n_ff, n)) {
        return 0;
    }
    const int g = DenseTc::effective_q8_requant_grp((int) B.ffn_gate.type, n_embd_, n);
    if (g != DenseTc::effective_q8_requant_grp((int) B.ffn_up.type, n_embd_, n)) return 0;
    return g;
#else
    (void) B;
    (void) n;
    return 0;
#endif
}

void MuseGlimmer::output_rows(int first, int rows, float* h) {
    if (h == xn_) hip_xn_f16_rows_ = 0;
    rms_norm(r_ + (size_t) first * (size_t) n_embd_, fp(out_norm_), h, n_embd_, rows, rms_eps_, st_);
}

void MuseGlimmer::finish_logits(float* logits, int rows) {
    const size_t total = (size_t) rows * (size_t) n_vocab_;
    if (total == 0) return;
    if (logit_scale_ != 1.f) {
        constexpr size_t kMaxChunk = (size_t) (INT_MAX / 2);
        for (size_t off = 0; off < total; off += kMaxChunk) {
            const int chunk = (int) std::min(kMaxChunk, total - off);
            axpy(logits + off, logit_scale_, logits + off, chunk, false, st_);
        }
    }
    if (softcap_ > 0.f) {
        softcap(logits, total, softcap_, st_);
    }
}

uint64_t MuseGlimmer::subsystem_vram_bytes() const {
    uint64_t total = 0;
    if (df2_) total = vram_saturating_add(total, df2_->vram_bytes());
    if (nvfp4_dense_on_) {
        const uint64_t arena_b = nvfp4_ctx_.arena_vmm_active()
                                     ? static_cast<uint64_t>(nvfp4_ctx_.arena_vmm_mapped_bytes())
                                     : static_cast<uint64_t>(nvfp4_ctx_.arena_bytes());
        total = vram_saturating_add(total, arena_b);
        total = vram_saturating_add(total, static_cast<uint64_t>(nvfp4_ctx_.scratch_bytes()));
    }
    if (cuda_tok_embd_vmm_.active()) {
        total = vram_saturating_add(total, static_cast<uint64_t>(cuda_tok_embd_vmm_.mapped_bytes()));
    } else if (cuda_tok_embd_ && n_vocab_ > 0 && tok_row_ > 0) {
        total = vram_saturating_add(total, static_cast<uint64_t>(static_cast<size_t>(n_vocab_) * tok_row_));
    }
    return total;
}

bool MuseGlimmer::arch_dense_vram_elastic() const noexcept {
    return nvfp4_ctx_.arena_vmm_active() || cuda_tok_embd_vmm_.active();
}

size_t MuseGlimmer::arch_dense_shed_bytes() const noexcept {
    return nvfp4_ctx_.arena_shed_bytes() + cuda_tok_embd_vmm_.shed_bytes() + nvfp4_ctx_.released_scratch_bytes();
}

bool MuseGlimmer::arch_dense_needs_restore() const noexcept {
    return arch_dense_shed_bytes() > 0 || df2_graphs_suspended_;
}

void MuseGlimmer::sync_arch_streams() {
    if (!df2_) return;
    std::string err;
    if (!df2_->early_commit_sync(err)) {
        throw std::runtime_error("dense elastic df2 early_commit_sync failed: " + err);
    }
    if (!df2_->context_wait(err)) {
        throw std::runtime_error("dense elastic df2 context_wait failed: " + err);
    }
    if (void* ds = df2_->stream()) {
        ck(cudaStreamSynchronize(cs(ds)), "dense elastic df2 stream sync");
    }
}

size_t MuseGlimmer::arch_dense_tier1b_avail_bytes() const noexcept {
    size_t avail = 0;
    if (nvfp4_dense_on_) avail += nvfp4_ctx_.scratch_bytes();
    if (cuda_tok_embd_vmm_.active()) avail += cuda_tok_embd_vmm_.mapped_bytes();
    return avail;
}

size_t MuseGlimmer::arch_dense_tier2_avail_bytes() const noexcept {
    return nvfp4_dense_on_ ? nvfp4_ctx_.arena_vmm_mapped_bytes() : 0u;
}

size_t MuseGlimmer::shed_arch_dense_tier1b(void* stream) {
    size_t freed = 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (df2_ && !df2_graphs_suspended_) {
        df2_->set_graphs_enabled(false);
        df2_graphs_suspended_ = true;
    }
    if (nvfp4_dense_on_) {
        freed += nvfp4_ctx_.release_scratch();
    }
    if (cuda_tok_embd_vmm_.active() && cuda_tok_embd_vmm_.mapped_bytes() > 0) {
        freed += cuda_tok_embd_vmm_.shed_tail_bytes(cuda_tok_embd_vmm_.mapped_bytes(), stream, nullptr);
    }
#else
    (void) stream;
#endif
    return freed;
}

size_t MuseGlimmer::shed_arch_dense_tier2(size_t target_bytes, void* stream,
                                          const std::function<void()>& before_unmap_cb) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    if (!nvfp4_dense_on_ || !nvfp4_ctx_.arena_vmm_active() || target_bytes == 0) return 0;
    auto wrapped_cb = [&]() {
        if (df2_ && !df2_graphs_suspended_) {
            df2_->set_graphs_enabled(false);
            df2_graphs_suspended_ = true;
        }
        if (before_unmap_cb) before_unmap_cb();
    };
    return nvfp4_ctx_.shed_arena_vmm(target_bytes, stream, wrapped_cb);
#else
    (void) target_bytes;
    (void) stream;
    (void) before_unmap_cb;
    return 0;
#endif
}

bool MuseGlimmer::restore_arch_dense_vram(void* stream, std::string* err_out) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    bool ok = true;
    if (nvfp4_dense_on_) {
        if (!nvfp4_ctx_.restore_arena_vmm(stream, err_out)) ok = false;
    }
    if (ok && cuda_tok_embd_vmm_.active() && cuda_tok_embd_vmm_.is_shed()) {
        const size_t emb_bytes = (n_vocab_ > 0 && tok_row_ > 0) ? (size_t) n_vocab_ * tok_row_ : 0u;
        if (!cuda_tok_embd_vmm_.restore_all(stream, tok_embd_, emb_bytes, err_out)) ok = false;
    }
    if (ok && nvfp4_dense_on_) {
        if (!nvfp4_ctx_.restore_scratch(err_out)) ok = false;
    }
    if (ok && df2_ && df2_graphs_suspended_) {
        if (opt_.graphs) {
            df2_->set_graphs_enabled(true);
            std::string err;
            if (!df2_->prepare(df2_->landing(), err)) {
                df2_->set_graphs_enabled(false);
                if (err_out && err_out->empty()) *err_out = "df2 re-prepare failed: " + err;
                return false;
            }
        }
        df2_graphs_suspended_ = false;
    }
    return ok;
#else
    (void) stream;
    (void) err_out;
    return true;
#endif
}

}  // namespace strata::poly
