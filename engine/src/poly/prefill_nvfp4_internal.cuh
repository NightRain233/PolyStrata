// src/poly/prefill_nvfp4_internal.cuh - Shared internal declarations between prefill_nvfp4_kernels.cu
// and prefill_nvfp4_gemm.cu. Zero heavy headers.
#pragma once

#include <cstddef>
#include <cstdint>

// Upstream engine/cmake/backends/cuda.cmake defines STRATA_CUBLASLT_MXFP8=1 when linking CUDA::cublasLt
// on CUDA >= 12.8; gate cuBLASLt + <cuda_fp4.h> NVFP4 compilation on that exact build capability.
#ifndef STRATA_CUBLASLT_NVFP4
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && defined(STRATA_CUBLASLT_MXFP8)

#include <cublasLt.h>
#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 13 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
#  if defined(__has_include)
#    if __has_include(<cuda_fp4.h>)
#      define STRATA_CUBLASLT_NVFP4 1
#    endif
#  else
#    define STRATA_CUBLASLT_NVFP4 1
#  endif
#endif

#endif  // !__HIPCC__ && !STRATA_USE_HIP && STRATA_CUBLASLT_MXFP8
#endif  // !STRATA_CUBLASLT_NVFP4

#ifndef STRATA_CUBLASLT_NVFP4
#  define STRATA_CUBLASLT_NVFP4 0
#endif

namespace strata::poly::nvfp4_prefill::detail {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ4_K = 12;
constexpr int kTypeQ5_K = 13;
constexpr int kTypeQ6_K = 14;

constexpr float kFixedWCap       = 64.0f;
constexpr float kFixedXCap       = 256.0f;
constexpr float kFixedXCapSwiglu = 4096.0f;
constexpr float kFixedGW         = kFixedWCap / (6.0f * 448.0f);
constexpr float kFixedGX         = kFixedXCap / (6.0f * 448.0f);
constexpr float kFixedGXSwiglu   = kFixedXCapSwiglu / (6.0f * 448.0f);

inline bool type_supported(int ggml_type) noexcept {
    return ggml_type == kTypeQ4_K || ggml_type == kTypeQ5_K || ggml_type == kTypeQ6_K || ggml_type == kTypeQ8_0;
}

inline size_t row_bytes_for_type(int ggml_type, int n_in) noexcept {
    switch (ggml_type) {
        case kTypeQ4_K: return static_cast<size_t>(n_in / 256) * 144u;
        case kTypeQ5_K: return static_cast<size_t>(n_in / 256) * 176u;
        case kTypeQ6_K: return static_cast<size_t>(n_in / 256) * 210u;
        case kTypeQ8_0: return static_cast<size_t>(n_in / 32)  * 34u;
        default:        return 0u;
    }
}

#if STRATA_CUBLASLT_NVFP4

bool launch_dequant_weight_nvfp4(int ggml_type, const void* w_base, int row0, int m_out, int n_in,
                                 uint8_t* dst_fp4, uint8_t* dst_sf, int k_sc_pad16, float g_w,
                                 cudaStream_t s) noexcept;

bool launch_quant_f32_to_nvfp4(const float* src, uint8_t* dst_fp4, uint8_t* dst_sf,
                               int rows, int rows_gemm, int rows_pad128, int n_in, int k_sc_pad16,
                               float g_x, cudaStream_t s) noexcept;

bool launch_swiglu_f32_to_nvfp4(const float* gate, const float* up, uint8_t* dst_fp4, uint8_t* dst_sf,
                                int rows, int rows_gemm, int rows_pad128, int n_ff, int k_sc_pad16,
                                float g_x, cudaStream_t s) noexcept;

bool launch_swiglu_bf16_to_nvfp4(const uint16_t* gate_bf16, const uint16_t* up_bf16, uint8_t* dst_fp4,
                                 uint8_t* dst_sf, int rows, int rows_gemm, int rows_pad128, int n_ff,
                                 int k_sc_pad16, float g_x, cudaStream_t s) noexcept;

bool launch_muse_post_add_pre_rms_norm_nvfp4(const float* y_in, const float* w_post, float post_eps,
                                             float* r, const float* w_pre, float pre_eps,
                                             uint8_t* dst_fp4, uint8_t* dst_sf, int n_embd, int rows,
                                             int rows_pad16, int rows_pad128, int k_sc_pad16, float g_x,
                                             cudaStream_t s) noexcept;

bool launch_add_rms_norm_nvfp4(float* r, const float* add, const float* w, float eps,
                               uint8_t* dst_fp4, uint8_t* dst_sf, int n_embd, int rows,
                               int rows_pad16, int rows_pad128, int k_sc_pad16, float g_x,
                               cudaStream_t s) noexcept;

bool launch_bf16_to_f32_scale(const uint16_t* src, float* dst, int rows_valid, int m_out, int ldy,
                              float scale, cudaStream_t s) noexcept;

#endif  // STRATA_CUBLASLT_NVFP4

}  // namespace strata::poly::nvfp4_prefill::detail
