// src/poly/cuda_qwen4_preload.cpp - Selective startup CUDA_MODULE_LOADING=LAZY cubin preloader for Qwen4.
#include "cuda_qwen4_preload.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_NO_GPU)

#if defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

namespace strata::poly {
void preload_qwen4_hot_cuda_modules(int, void*, void*) noexcept {}
}  // namespace strata::poly

#else  // CUDA

#include "qwen4_qsa_pair_f16pv_sm120.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "qwen4_qsa_score_bf16_topk.hpp"
#if defined(STRATA_POLY_NVFP4_ADA)
#include "mmq_nvfp4_ada.hpp"
#endif

#include <cuda_runtime.h>

#include <atomic>
#include <cstdint>

namespace strata::poly {

namespace qwen4_preload_detail {
void preload_qwen4_cubins() noexcept;
void preload_qwen4_kv_nvfp4_cubins() noexcept;
void preload_qwen4_qsa_idx_f16_cubins() noexcept;
void preload_qwen4_gdn_prompt_cubins() noexcept;
void preload_qwen4_qsa_pair_q8_f16pv_cubins() noexcept;
void preload_qwen4_qsa_pair_f16pv_cubins() noexcept;
void preload_qwen4_qsa_tc_cubins() noexcept;
void preload_qwen4_qsa_select_cubins() noexcept;
void preload_qwen4_qsa_score_v3_ldm_cubins() noexcept;
void preload_qwen4_qsa_topk_v2_cubins() noexcept;
#if !defined(STRATA_POLY_NO_SM80_CUDA)
void preload_qwen4_gr_planes_mma_cubins() noexcept;
#endif
void preload_prefill_q8_gemm_cubins() noexcept;
#if !defined(STRATA_POLY_NO_WS_TMA_I8)
void preload_prefill_i8_ws_tma_sm120_cubins() noexcept;
#endif
void preload_dense_tc_cubins() noexcept;
bool preload_dense_tc_cublas(void* blas) noexcept;
void preload_dense_q8_requant_cubins() noexcept;
void preload_kernels_cubins() noexcept;
void preload_gpu_topk_cubins() noexcept;
void preload_moe_kquant_tc_cubins() noexcept;
void preload_moe_iq2_tc_cubins() noexcept;
void preload_moe_q6k_q80_tc_cubins() noexcept;
#if defined(STRATA_POLY_NVFP4_ADA)
void preload_mmq_nvfp4_ada_cubins() noexcept;
void preload_mmq_own_cubins() noexcept;
#endif
}  // namespace qwen4_preload_detail

void preload_qwen4_hot_cuda_modules(int device, void* stream, void* blas) noexcept {
    if (!cuda_qwen4_lazy_preload_enabled()) {
        const bool want_mxf4qk = q4_qsa_pair_f16pv_sm120_enabled();
        const bool want_bf16_topk = q4_qsa_score_bf16_topk_enabled();
        if (!want_mxf4qk && !want_bf16_topk) return;
        // Never clobber a pre-existing sticky CUDA error.
        if (cudaPeekAtLastError() != cudaSuccess) return;
        int prev_dev = -1;
        const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
        if (device < 0) {
            if (!have_prev) {
                (void) cudaGetLastError();
                return;
            }
            device = prev_dev;
        }
        if (device < 0 || device >= 64) {
            (void) cudaGetLastError();
            return;
        }
        bool restore_dev = false;
        if (!have_prev || prev_dev != device) {
            if (cudaSetDevice(device) != cudaSuccess) {
                (void) cudaGetLastError();
                return;
            }
            restore_dev = have_prev;
        }
        bool capturing = false;
        if (stream != nullptr) {
            cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap) != cudaSuccess ||
                cap != cudaStreamCaptureStatusNone) {
                capturing = true;
            }
        }
        if (!capturing) {
            if (want_mxf4qk) {
                q4_qsa_pair_f16pv_sm120_preload(stream);
                (void) cudaGetLastError();
            }
            if (want_bf16_topk) {
                q4_qsa_score_bf16_topk_preload(stream);
            }
        }
        if (restore_dev) (void) cudaSetDevice(prev_dev);
        (void) cudaGetLastError();
        return;
    }

    // Never clobber a pre-existing sticky CUDA error.
    if (cudaPeekAtLastError() != cudaSuccess) return;

    int prev_dev = -1;
    const bool have_prev = (cudaGetDevice(&prev_dev) == cudaSuccess);
    if (device < 0) {
        if (!have_prev) {
            (void) cudaGetLastError();
            return;
        }
        device = prev_dev;
    }
    if (device < 0 || device >= 64) {
        (void) cudaGetLastError();
        return;
    }

    static std::atomic<uint64_t> preloaded_dev_mask{0};
    static std::atomic<uint64_t> preloaded_blas_mask{0};
    const uint64_t bit = uint64_t(1) << static_cast<unsigned>(device);
    const bool need_dev = (preloaded_dev_mask.load(std::memory_order_acquire) & bit) == 0u;
    const bool need_blas =
        (blas != nullptr) && ((preloaded_blas_mask.load(std::memory_order_acquire) & bit) == 0u);
    if (!need_dev && !need_blas) {
        (void) cudaGetLastError();
        return;
    }

    bool restore_dev = false;
    if (!have_prev || prev_dev != device) {
        if (cudaSetDevice(device) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
        restore_dev = have_prev;
    }

    // Never probe/allocate/sync or latch preload masks during active CUDA Graph capture.
    if (stream != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(static_cast<cudaStream_t>(stream), &cap) != cudaSuccess ||
            cap != cudaStreamCaptureStatusNone) {
            if (restore_dev) (void) cudaSetDevice(prev_dev);
            (void) cudaGetLastError();
            return;
        }
    }

    if (need_dev && (preloaded_dev_mask.fetch_or(bit, std::memory_order_acq_rel) & bit) == 0u) {
        qwen4_preload_detail::preload_qwen4_cubins();
        qwen4_preload_detail::preload_qwen4_kv_nvfp4_cubins();
        qwen4_preload_detail::preload_qwen4_qsa_idx_f16_cubins();
        qwen4_preload_detail::preload_qwen4_gdn_prompt_cubins();
        qwen4_preload_detail::preload_qwen4_qsa_pair_q8_f16pv_cubins();
        if (q4_qsa_pair_f16pv_sm120_enabled()) {
            (void) cudaGetLastError();
            q4_qsa_pair_f16pv_sm120_preload(stream);
        }
        qwen4_preload_detail::preload_qwen4_qsa_pair_f16pv_cubins();
        qwen4_preload_detail::preload_qwen4_qsa_tc_cubins();
        qwen4_preload_detail::preload_qwen4_qsa_select_cubins();
        qwen4_preload_detail::preload_qwen4_qsa_score_v3_ldm_cubins();
        qwen4_preload_detail::preload_qwen4_qsa_topk_v2_cubins();
#if !defined(STRATA_POLY_NO_SM80_CUDA)
        qwen4_preload_detail::preload_qwen4_gr_planes_mma_cubins();
#endif
        qwen4_preload_detail::preload_prefill_q8_gemm_cubins();
#if !defined(STRATA_POLY_NO_WS_TMA_I8)
        (void) cudaGetLastError();
        qwen4_preload_detail::preload_prefill_i8_ws_tma_sm120_cubins();
#endif
        qwen4_preload_detail::preload_dense_tc_cubins();
        qwen4_preload_detail::preload_dense_q8_requant_cubins();
        qwen4_preload_detail::preload_kernels_cubins();
        qwen4_preload_detail::preload_gpu_topk_cubins();
        qwen4_preload_detail::preload_moe_kquant_tc_cubins();
        qwen4_preload_detail::preload_moe_iq2_tc_cubins();
        qwen4_preload_detail::preload_moe_q6k_q80_tc_cubins();
#if defined(STRATA_POLY_NVFP4_ADA)
        (void) cudaGetLastError();
        (void) nvfp4_ada::device_supported(device);
        qwen4_preload_detail::preload_mmq_nvfp4_ada_cubins();
        qwen4_preload_detail::preload_mmq_own_cubins();
#endif
        if (q4_qsa_score_bf16_topk_enabled()) {
            (void) cudaGetLastError();
            q4_qsa_score_bf16_topk_preload(stream);
        }
        (void) cudaGetLastError();

        // Preload upstream Strata core native_mmvq.cu (native_quantize_q8_1_kernel) with 0-byte Strata core diff
        // using a tiny 256-byte scratch allocation freed immediately after synchronizing the 1-block launch.
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && free_b > (size_t(128) << 20)) {
            cudaStream_t use_stream = static_cast<cudaStream_t>(stream);
            cudaStream_t own_stream = nullptr;
            if (use_stream == nullptr) {
                if (cudaStreamCreateWithFlags(&own_stream, cudaStreamNonBlocking) == cudaSuccess) {
                    use_stream = own_stream;
                }
            }
            if (use_stream != nullptr) {
                void* scratch = nullptr;
                if (cudaMalloc(&scratch, 256u) == cudaSuccess && scratch != nullptr) {
                    if (cudaMemsetAsync(scratch, 0, 256u, use_stream) == cudaSuccess) {
                        try {
                            strata::kernels::native_quantize_q8_1(
                                static_cast<const float*>(scratch),
                                static_cast<uint8_t*>(scratch) + 128u, 32, 1, use_stream);
                        } catch (...) {
                        }
                        (void) cudaStreamSynchronize(use_stream);
                    }
                    (void) cudaFree(scratch);
                }
                if (own_stream != nullptr) {
                    (void) cudaStreamDestroy(own_stream);
                }
            }
        }
        (void) cudaGetLastError();
    }

    if (need_blas) {
        if (qwen4_preload_detail::preload_dense_tc_cublas(blas)) {
            (void) preloaded_blas_mask.fetch_or(bit, std::memory_order_acq_rel);
        }
    }

    if (restore_dev) (void) cudaSetDevice(prev_dev);
    (void) cudaGetLastError();
}

}  // namespace strata::poly

#endif  // CUDA
#endif  // !METAL && !SYCL && !NO_GPU
