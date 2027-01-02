// src/poly/dense_tc.cu - Tensor Core dense prefill GEMM dispatcher:
//  - W8A8 Q8_0 INT8 Tensor Core GEMM (STRATA_POLY_Q8_TC, prefill_q8_gemm.cu)
//  - BF16 Tensor Core cuBLAS GEMM for large dense prefill projections (STRATA_POLY_DENSE_TC)
#include "cuda_tier_query.hpp"
#include "dense_tc.hpp"
#include "dense_q8_requant.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "poly_env.hpp"
#include "prefill_i8_ws_tma_sm120.hpp"
#include "prefill_nvfp4_gemm.hpp"
#include "prefill_q8_gemm.hpp"
#include "vram_physical.hpp"
#include "strata/kernels/dequant_bf16.hpp"
#include "strata/kernels/iq_kernels.hpp"
#if defined(STRATA_USE_HIP)
#include "strata/kernels/hip_unsloth_wmma.hpp"
#endif
#if defined(STRATA_POLY_HIP_F16_WMMA)
#include "mmq_hip_wmma.hpp"
#endif

#include <cublas_v2.h>
#include <cuda_runtime.h>
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
#include <cuda_bf16.h>
#endif

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_set>

namespace strata::poly {
namespace {

constexpr int kTypeQ8_0_Id = 8;
constexpr int kTypeBF16_Id = 30;
constexpr int kTypeNVFP4_Id = 40;
constexpr int kTypeQ8Planes_Id = static_cast<int>(prefill_q8::kTypeQ8Planes);
constexpr size_t kVramHeadroomBytes = size_t(96) << 20;   // keep >= 96 MiB free on 8 GB cards
constexpr size_t kWTileTightBytes   = size_t(16) << 20;   // 16 MiB tile when free VRAM < 4 GiB
constexpr size_t kWTileWideBytes    = size_t(32) << 20;   // 32 MiB tile when free VRAM >= 4 GiB

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

std::atomic<int> g_q8_requant_override{-1};
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    !defined(STRATA_NO_GPU)
constexpr int kMaxCudaDevs = 64;
std::atomic<int> g_dev_sm120[kMaxCudaDevs];  // 0 = unknown, 1 = < sm_120, 2 = >= sm_120
#endif

bool is_sm120_plus_device() noexcept {
#if !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    !defined(STRATA_NO_GPU)
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= kMaxCudaDevs) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }
    int st = g_dev_sm120[dev].load(std::memory_order_acquire);
    if (st == 0) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess) {
            st = (major >= 12) ? 2 : 1;
            g_dev_sm120[dev].store(st, std::memory_order_release);
        } else {
            if (!pending) (void) cudaGetLastError();
            return false;
        }
    }
    return st == 2;
#else
    return false;
#endif
}

// NVFP4 (type 40) dense q8_requant must never hijack Blackwell SM120+ native FP4 TC,
// Ada sm_89 native W4A16 (nvfp4_ada::active(), e.g. Qwen4 MoE or STRATA_PREFILL_NVFP4=w4a16),
// or any explicit non-empty STRATA_PREFILL_NVFP4 override (fp16/w4a4/w4a4x2/w4a16/w4a8).
bool nvfp4_q8_requant_deferred() noexcept {
    if (nvfp4_ada::active()) return true;
    if (env::env_nonempty_str("STRATA_PREFILL_NVFP4") != nullptr) return true;
    if (is_sm120_plus_device()) return true;
    return false;
}

int type_block_vals(int t) noexcept {
    switch (t) {
        case 2:   // Q4_0
        case 6:   // Q5_0
        case 8:   // Q8_0
        case 20:  // IQ4_NL
        case 42:  // Q2_0
            return 32;
        case 11:  // Q3_K
        case 12:  // Q4_K
        case 13:  // Q5_K
        case 14:  // Q6_K
        case 23:  // IQ4_XS
            return 256;
        case kTypeBF16_Id:
            return 8;
        default:
            return 0;
    }
}

__device__ __forceinline__ uint16_t f32_to_bf16_rne(float v) {
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat16 b = __float2bfloat16_rn(v);
    return *reinterpret_cast<const uint16_t*>(&b);
#else
    uint32_t u = __float_as_uint(v);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);  // quiet NaN
    }
    const uint32_t bias = 0x00007fffu + ((u >> 16) & 1u);
    return static_cast<uint16_t>((u + bias) >> 16);
#endif
}

__global__ void __launch_bounds__(256)
f32_to_bf16_vec4_kernel(const float4* __restrict__ src, uint2* __restrict__ dst, size_t n4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n4) return;
    const float4 v = src[i];
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    out.x = *reinterpret_cast<const uint32_t*>(&b0);
    out.y = *reinterpret_cast<const uint32_t*>(&b1);
    dst[i] = out;
#else
    const uint32_t w0 = static_cast<uint32_t>(f32_to_bf16_rne(v.x)) |
                        (static_cast<uint32_t>(f32_to_bf16_rne(v.y)) << 16);
    const uint32_t w1 = static_cast<uint32_t>(f32_to_bf16_rne(v.z)) |
                        (static_cast<uint32_t>(f32_to_bf16_rne(v.w)) << 16);
    dst[i] = make_uint2(w0, w1);
#endif
}

__global__ void __launch_bounds__(256)
f32_to_bf16_scalar_kernel(const float* __restrict__ src, uint16_t* __restrict__ dst, size_t n) {
    const size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= n) return;
    dst[i] = f32_to_bf16_rne(src[i]);
}

// Fused f32->bf16 conversion + 1-row BF16 dot product (sh_gate_inp [1, K]) while x is hot in MALL.
// Grid: (rows), Block: 256. Each block converts 1 row of K floats (K4 = K/4 float4s) and reduces dot(x[row], w_bf16).
__global__ void __launch_bounds__(256)
f32_to_bf16_shgate_kernel(const float4* __restrict__ src,
                          uint2*        __restrict__ dst_bf16,
                          const uint2*  __restrict__ w_shgate_bf16,
                          float*        __restrict__ sg_out,
                          int rows, int K4) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(K4);
    float acc = 0.0f;
    for (int i = static_cast<int>(threadIdx.x); i < K4; i += 256) {
        const float4 v = src[base + i];
#if !defined(__HIPCC__) && defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
        const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
        const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
        uint2 out;
        out.x = *reinterpret_cast<const uint32_t*>(&b0);
        out.y = *reinterpret_cast<const uint32_t*>(&b1);
        dst_bf16[base + i] = out;
#else
        const uint32_t b0 = static_cast<uint32_t>(f32_to_bf16_rne(v.x)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne(v.y)) << 16);
        const uint32_t b1 = static_cast<uint32_t>(f32_to_bf16_rne(v.z)) |
                            (static_cast<uint32_t>(f32_to_bf16_rne(v.w)) << 16);
        dst_bf16[base + i] = make_uint2(b0, b1);
#endif
        const uint2 w = w_shgate_bf16[i];
        const float w0 = __uint_as_float((w.x & 0xFFFFu) << 16);
        const float w1 = __uint_as_float(w.x & 0xFFFF0000u);
        const float w2 = __uint_as_float((w.y & 0xFFFFu) << 16);
        const float w3 = __uint_as_float(w.y & 0xFFFF0000u);
        acc = fmaf(v.x, w0, acc);
        acc = fmaf(v.y, w1, acc);
        acc = fmaf(v.z, w2, acc);
        acc = fmaf(v.w, w3, acc);
    }
    __shared__ float smem[8];
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, warpSize);
    }
    const int lane = tid & (warpSize - 1);
    const int wave = tid / warpSize;
    const int nwaves = 256 / warpSize;
#else
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    constexpr int nwaves = 8;
#endif
    if (lane == 0) smem[wave] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int w = 0; w < nwaves; ++w) sum += smem[w];
        sg_out[row] = sum;
    }
}

// Standalone 1-row BF16 dot product (sh_gate_inp [1, K]) directly on already-BF16 activations (zero x_bf16_ write).
// Grid: (rows), Block: 256. Each block reduces dot(x_bf16[row], w_shgate_bf16) in FP32 (STACK:0 LOCAL:0).
template <bool USE_U4>
__global__ void __launch_bounds__(256)
bf16_shgate_only_kernel(const void* __restrict__ x_bf16,
                        const void* __restrict__ w_shgate_bf16,
                        float*      __restrict__ sg_out,
                        int rows, int K_vecs) {
    const int row = static_cast<int>(blockIdx.x);
    if (row >= rows) return;
    const size_t base = static_cast<size_t>(row) * static_cast<size_t>(K_vecs);
    float acc = 0.0f;
    if constexpr (USE_U4) {
        const uint4* xv = reinterpret_cast<const uint4*>(x_bf16) + base;
        const uint4* wv = reinterpret_cast<const uint4*>(w_shgate_bf16);
        for (int i = static_cast<int>(threadIdx.x); i < K_vecs; i += 256) {
            const uint4 x = xv[i];
            const uint4 w = wv[i];
            acc = fmaf(__uint_as_float((x.x & 0xFFFFu) << 16), __uint_as_float((w.x & 0xFFFFu) << 16), acc);
            acc = fmaf(__uint_as_float(x.x & 0xFFFF0000u),     __uint_as_float(w.x & 0xFFFF0000u),     acc);
            acc = fmaf(__uint_as_float((x.y & 0xFFFFu) << 16), __uint_as_float((w.y & 0xFFFFu) << 16), acc);
            acc = fmaf(__uint_as_float(x.y & 0xFFFF0000u),     __uint_as_float(w.y & 0xFFFF0000u),     acc);
            acc = fmaf(__uint_as_float((x.z & 0xFFFFu) << 16), __uint_as_float((w.z & 0xFFFFu) << 16), acc);
            acc = fmaf(__uint_as_float(x.z & 0xFFFF0000u),     __uint_as_float(w.z & 0xFFFF0000u),     acc);
            acc = fmaf(__uint_as_float((x.w & 0xFFFFu) << 16), __uint_as_float((w.w & 0xFFFFu) << 16), acc);
            acc = fmaf(__uint_as_float(x.w & 0xFFFF0000u),     __uint_as_float(w.w & 0xFFFF0000u),     acc);
        }
    } else {
        const uint2* xv = reinterpret_cast<const uint2*>(x_bf16) + base;
        const uint2* wv = reinterpret_cast<const uint2*>(w_shgate_bf16);
        for (int i = static_cast<int>(threadIdx.x); i < K_vecs; i += 256) {
            const uint2 x = xv[i];
            const uint2 w = wv[i];
            acc = fmaf(__uint_as_float((x.x & 0xFFFFu) << 16), __uint_as_float((w.x & 0xFFFFu) << 16), acc);
            acc = fmaf(__uint_as_float(x.x & 0xFFFF0000u),     __uint_as_float(w.x & 0xFFFF0000u),     acc);
            acc = fmaf(__uint_as_float((x.y & 0xFFFFu) << 16), __uint_as_float((w.y & 0xFFFFu) << 16), acc);
            acc = fmaf(__uint_as_float(x.y & 0xFFFF0000u),     __uint_as_float(w.y & 0xFFFF0000u),     acc);
        }
    }
    __shared__ float smem[8];
    const int tid = static_cast<int>(threadIdx.x);
#if defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    for (int off = warpSize >> 1; off > 0; off >>= 1) {
        acc += __shfl_xor(acc, off, warpSize);
    }
    const int lane = tid & (warpSize - 1);
    const int wave = tid / warpSize;
    const int nwaves = 256 / warpSize;
#else
    acc += __shfl_xor_sync(0xffffffffu, acc, 16);
    acc += __shfl_xor_sync(0xffffffffu, acc, 8);
    acc += __shfl_xor_sync(0xffffffffu, acc, 4);
    acc += __shfl_xor_sync(0xffffffffu, acc, 2);
    acc += __shfl_xor_sync(0xffffffffu, acc, 1);
    const int lane = tid & 31;
    const int wave = tid >> 5;
    constexpr int nwaves = 8;
#endif
    if (lane == 0) smem[wave] = acc;
    __syncthreads();
    if (tid == 0) {
        float sum = 0.0f;
        for (int w = 0; w < nwaves; ++w) sum += smem[w];
        sg_out[row] = sum;
    }
}

void launch_f32_to_bf16(const float* src, uint16_t* dst, size_t count, void* stream) {
    if (count == 0) return;
    const bool aligned = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) &&
                         ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) &&
                         ((count & 3u) == 0u);
    if (aligned) {
        const size_t n4 = count >> 2;
        const unsigned blocks = static_cast<unsigned>((n4 + 255u) >> 8);
        f32_to_bf16_vec4_kernel<<<blocks, 256, 0, cs(stream)>>>(
            reinterpret_cast<const float4*>(src), reinterpret_cast<uint2*>(dst), n4);
    } else {
        const unsigned blocks = static_cast<unsigned>((count + 255u) >> 8);
        f32_to_bf16_scalar_kernel<<<blocks, 256, 0, cs(stream)>>>(src, dst, count);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string("dense_tc f32_to_bf16: ") + cudaGetErrorString(e));
}

bool gemm_bf16_f32(void* blas, const uint16_t* w_bf16, const uint16_t* x_bf16, float* y_f32,
                   int m, int n, int k, int ldc, float alpha, void* stream) {
    const float beta = 0.0f;
#if defined(STRATA_POLY_HIP_F16_WMMA)
    static const bool use_bf16_wmma = env::env_flag_default("STRATA_POLY_HIP_BF16_WMMA", true);
    if (use_bf16_wmma &&
        hip_bf16_wmma_dense(w_bf16, x_bf16, y_f32, m, n, k, ldc, alpha, stream)) {
        return true;
    }
#endif
#if defined(STRATA_USE_HIP)
    static const bool use_wmma = env::env_flag_default("STRATA_POLY_HIP_DENSE_WMMA", true);
    if (use_wmma && alpha == 1.0f && ldc == m &&
        strata::kernels::hip_unsloth::hip_unsloth_wmma_gemm_bf16(
            x_bf16, k, w_bf16, k, y_f32, n, m, k, ldc, 0.0f, stream)) {
        return true;
    }
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N,
        m, n, k, &alpha,
        w_bf16, CUDA_R_16BF, k,
        x_bf16, CUDA_R_16BF, k,
        &beta,
        y_f32, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
#else
    (void) stream;
    const cublasStatus_t st = cublasGemmEx(
        static_cast<cublasHandle_t>(blas), CUBLAS_OP_T, CUBLAS_OP_N,
        m, n, k, &alpha,
        w_bf16, CUDA_R_16BF, k,
        x_bf16, CUDA_R_16BF, k,
        &beta,
        y_f32, CUDA_R_32F, ldc,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
#endif
    return st == CUBLAS_STATUS_SUCCESS;
}

}  // namespace

DenseTc::DenseTc(bool keep_scratch) noexcept {
#if !defined(STRATA_USE_HIP)
    int dev = 0, major = 0, minor = 0;
    if (cudaGetDevice(&dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        major >= 8) {
        sm80_ = true;
        sm89_ = (major == 8 && minor == 9);
        keep_ = keep_scratch;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= (size_t(16) << 30)) {
            w_cap_bytes_ = kWTileWideBytes;
        } else {
            (void) cudaGetLastError();
            w_cap_bytes_ = kWTileTightBytes;
        }
    } else {
        (void) cudaGetLastError();
    }
#else
    if (strata::kernels::hip_unsloth::hip_wmma_device_available()) {
        sm80_ = true;
        keep_ = keep_scratch;
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess && total_b >= (size_t(16) << 30)) {
            w_cap_bytes_ = kWTileWideBytes;
        } else {
            (void) cudaGetLastError();
            w_cap_bytes_ = kWTileTightBytes;
        }
    } else {
        (void) keep_scratch;
        sm80_ = false;
    }
#endif
}

DenseTc::~DenseTc() {
    clear_prefill_grp_weights();
    clear_transient_layer_ws_tma(/*free_buf=*/true);
    kept_ = false;
    kept_q8_act_bytes_ = 0;
    release();
}

bool DenseTc::enabled() noexcept {
    static const bool on = env::env_flag_default("STRATA_POLY_DENSE_TC", true);
    return on;
}

bool DenseTc::q8_requant_enabled() noexcept {
    const int ov = g_q8_requant_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const int env_v = []() noexcept {
        const char* v = env::env_nonempty_str("STRATA_POLY_DENSE_Q8_REQUANT");
        if (!v) return -1;
        return (v[0] == '1' && v[1] == '\0') ? 1 : 0;
    }();
    if (env_v >= 0) return env_v != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return STRATA_CUDA_TIER_BOOL("dense_q8_requant");
#else
    return false;
#endif
}

void DenseTc::q8_requant_override(int mode) noexcept {
    g_q8_requant_override.store(mode, std::memory_order_relaxed);
}

int DenseTc::q8_requant_min_rows() noexcept {
    return std::max(32, min_rows());
}

bool DenseTc::is_q8_requant_type(int ggml_type) noexcept {
    if (!q8_requant_enabled() || !prefill_q8::q8_tc_enabled() ||
        !dense_q8_requant::supported_type(ggml_type)) {
        return false;
    }
    if (ggml_type == kTypeNVFP4_Id && nvfp4_q8_requant_deferred()) return false;
    return true;
}

int DenseTc::effective_q8_requant_grp(int ggml_type, int n_in, int n) noexcept {
    // 1-bit IQ1_S (19) and IQ1_M (29) superblocks have 3-bit sub-block scales (1..15, 15x intra-superblock
    // dynamic range); forcing 256 values to share one INT8 scale causes a TF-KL cliff on mixed-quant models.
    // Always keep IQ1_S/IQ1_M on G=32 even when q8_prefill_grp=128/256 is enabled.
    if (ggml_type == 19 || ggml_type == 29) return 32;
    int g = prefill_q8::q8_prefill_grp_explicit_mode();
    if (g < 0) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
        // On partial-cache tiers (`cuda_moe_agg == true`, e.g. sm89-24g-linux-partial), tier default
        // `q8_prefill_grp == 256` targets zero-VRAM on-the-fly `q8_planes` prefill only; keep K-quant
        // `dense_q8_requant` on G=32 unless explicitly requested via STRATA_POLY_Q8_PREFILL_GRP so
        // unmeasured K-quant dense models do not inflate `dynamic_q8_req_cap()` to 144 MiB.
        g = STRATA_CUDA_TIER_BOOL("cuda_moe_agg") ? 32 : STRATA_CUDA_TIER_INT("q8_prefill_grp", 0);
#else
        g = 32;
#endif
    }
    if ((g == 128 || g == 256) && n >= 128 && n_in > 0 && (n_in % g) == 0 &&
        is_q8_requant_type(ggml_type) && prefill_q8::gemm_grp_supported(g)) {
        return g;
    }
    return 32;
}

int DenseTc::min_rows() noexcept {
    return 128;
}

bool DenseTc::supported(int ggml_type, int n_in, int n_out, int n) const noexcept {
    if (!sm80_ || !enabled()) return false;
    if ((ggml_type == kTypeQ8Planes_Id || ggml_type == kTypeQ8_0_Id) && prefill_q8::q8_tc_enabled()) {
        return n >= 32 && n_in >= 64 && n_out >= 32 && (n_in % 32) == 0;
    }
    if (ggml_type == kTypeBF16_Id) {
        return n >= 32 && n_in >= 256 && n_out >= 32 && (n_in % 8) == 0;
    }
    if (is_q8_requant_type(ggml_type)) {
        if (ggml_type == kTypeNVFP4_Id && nvfp4_prefill::takes(ggml_type, n_in, n_out, n)) return false;
        return n >= q8_requant_min_rows() && n_in >= 256 && n_out >= 32 && (n_in % 256) == 0;
    }
    if (n < min_rows()) return false;
    // Keep Strata's INT8 Tensor Core kernel (i8m_kernel) for quantized types it already handles;
    // only accelerate quantized dense projections that would otherwise fall back to slower paths.
    if (strata::kernels::gemm_iq_i8_takes(ggml_type, n_in)) return false;
    if (n_in < 256 || n_out < 256) return false;
    const int bv = type_block_vals(ggml_type);
    if (bv <= 0 || (n_in % bv) != 0) return false;
    return strata::kernels::dequant_bf16_supported(ggml_type);
}

namespace {

inline size_t effective_free_bytes(size_t free_b, size_t total_b) noexcept {
    free_b = strata::poly::sizing_free_bytes(free_b);
#if defined(__linux__) && !defined(STRATA_USE_HIP)
    strata::poly::cuda_detail::cuda_tier_query_register_anchor();
    free_b = strata::poly::cuda_detail::cuda_tier_uma_clamp_free(free_b, total_b);
#else
    (void) total_b;
#endif
    if (strata::poly::vram_cap_active()) {
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            dev = -1;
        }
        free_b = strata::poly::vram_cap_free_bytes(free_b, dev);
    }
    return free_b;
}

template <typename T>
bool ensure_scratch_buf(T*& ptr, size_t& cap, size_t bytes, bool kept, void* stream) noexcept {
    if (bytes <= cap && ptr) return true;
    auto has_headroom = [](size_t avail, size_t need) noexcept -> bool {
        return avail >= kVramHeadroomBytes && (avail - kVramHeadroomBytes) >= need;
    };
    if (kept && ptr) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
            !has_headroom(effective_free_bytes(free_b, total_b), bytes)) {
            (void) cudaGetLastError();
            return false;
        }
        void* p = nullptr;
        if (cudaMalloc(&p, bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (stream) cudaStreamSynchronize(cs(stream));
        cudaFree(ptr);
        ptr = static_cast<T*>(p);
        cap = bytes;
        return true;
    }
    if (ptr) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const size_t avail = effective_free_bytes(free_b, total_b);
        const size_t max_sz = std::numeric_limits<size_t>::max();
        const size_t potential = (avail > max_sz - cap) ? max_sz : (avail + cap);
        if (!has_headroom(potential, bytes)) {
            return false;
        }
        if (stream) cudaStreamSynchronize(cs(stream));
        cudaFree(ptr);
        ptr = nullptr;
        cap = 0;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        !has_headroom(effective_free_bytes(free_b, total_b), bytes)) {   // --vram-physical / Linux CUDA UMA
        (void) cudaGetLastError();
        return false;
    }
    void* p = nullptr;
    if (cudaMalloc(&p, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    ptr = static_cast<T*>(p);
    cap = bytes;
    return true;
}

}  // namespace

bool DenseTc::ensure_x(size_t bytes, void* stream) noexcept {
    return ensure_scratch_buf(x_bf16_, x_bytes_, bytes, kept_, stream);
}

bool DenseTc::ensure_w(size_t bytes, void* stream) noexcept {
    return ensure_scratch_buf(w_bf16_, w_bytes_, bytes, kept_, stream);
}

bool DenseTc::ensure_q8_act(size_t bytes, void* stream) noexcept {
    void* const prev = q8_act_;
    const bool ok = ensure_scratch_buf(q8_act_, q8_act_bytes_, bytes, kept_, stream);
    if (q8_act_ != prev) ++q8_act_epoch_;
    return ok;
}

bool DenseTc::ensure_q8_act_grp(size_t bytes, void* stream) noexcept {
    void* const prev = q8_act_grp_;
    const bool ok = ensure_scratch_buf(q8_act_grp_, q8_act_grp_bytes_, bytes, /*kept=*/false, stream);
    if (q8_act_grp_ != prev) {
        q8_act_grp_epoch_ = 0;
        q8_act_grp_gsize_ = 0;
        q8_act_grp_rows_ = 0;
        q8_act_grp_cols_ = 0;
    }
    return ok;
}

void DenseTc::invalidate_q8_wgrp_cache() noexcept {
    q8_wgrp_cache_count_ = 0;
    q8_wgrp_cache_used_ = 0;
    q8_wgrp_cache_base_ = nullptr;
    q8_wgrp_cache_stream_ = nullptr;
}

bool DenseTc::ensure_q8_wgrp(size_t bytes, void* stream) noexcept {
    constexpr size_t kQ8WGrpCapBytes = size_t(48) << 20;  // 48 MiB transient arena (0 B permanent / Decode VRAM)
    if (bytes == 0 || bytes > kQ8WGrpCapBytes) return false;
    void* const prev = q8_wgrp_scratch_;
    const size_t prev_bytes = q8_wgrp_scratch_bytes_;
    const bool ok = ensure_scratch_buf(q8_wgrp_scratch_, q8_wgrp_scratch_bytes_, bytes, /*kept=*/false, stream);
    if (q8_wgrp_scratch_ != prev || q8_wgrp_scratch_bytes_ != prev_bytes) {
        invalidate_q8_wgrp_cache();
    }
    return ok;
}

bool DenseTc::try_mul_q8_planes_sm89_g256(const void* const* ws, const float* scales, const int* n_outs,
                                          float* const* ys, int n_seg, int n_in, const float* x_or_null, int n,
                                          void* stream, const bool* seg_bf16, const float* row_gate,
                                          bool single_out_bf16) {
#if !defined(STRATA_USE_HIP)
    if (!sm89_ || !prefill_grp_map_.empty() || n_seg < 1 || n_seg > prefill_q8::kMaxSegments) return false;
    int sum_n_out = 0;
    for (int i = 0; i < n_seg; ++i) {
        if (!ws[i] || !ys[i] || n_outs[i] < 32 || (reinterpret_cast<uintptr_t>(ws[i]) & 15u) != 0u) return false;
        sum_n_out += n_outs[i];
    }
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    const bool recording = (cudaStreamIsCapturing(cs(stream), &cap_st) != cudaSuccess) ||
                           (cap_st != cudaStreamCaptureStatusNone);
    const bool autotune_on = cuda_detail::cuda_autotune_enabled();
    const int explicit_grp = prefill_q8::q8_prefill_grp_explicit_mode();
    const int eff_grp =
        (explicit_grp >= 0) ? explicit_grp : (autotune_on ? STRATA_CUDA_TIER_INT("q8_prefill_grp", 0) : 0);
    if (!dense_tc_sm89_onthefly_g256_eligible(sm89_, autotune_on, eff_grp,
                                              prefill_q8::gemm_grp_supported(256), n, n_in, sum_n_out, recording)) {
        return false;
    }

    constexpr size_t kQ8WGrpCapBytes = size_t(48) << 20;
    constexpr size_t kQ8WGrpSafetyHeadroom = kVramHeadroomBytes + (size_t(32) << 20);  // 128 MiB safety cushion
    const auto align16 = [](size_t v) noexcept { return (v + 15u) & ~size_t(15u); };
    size_t rel_c_off[prefill_q8::kMaxSegments] = {};
    size_t rel_sc_off[prefill_q8::kMaxSegments] = {};
    size_t entry_bytes = 0;
    for (int i = 0; i < n_seg; ++i) {
        const size_t cb = static_cast<size_t>(n_outs[i]) * static_cast<size_t>(n_in);
        const size_t scb = prefill_q8::scale_plane_bytes_grp(n_outs[i], n_in, 256);
        if (cb == 0 || scb == 0) return false;
        entry_bytes = align16(entry_bytes);
        rel_c_off[i] = entry_bytes;
        entry_bytes = align16(entry_bytes + cb);
        rel_sc_off[i] = entry_bytes;
        entry_bytes = align16(entry_bytes + scb);
        if (entry_bytes > kQ8WGrpCapBytes) return false;
    }
    const size_t need_act = prefill_q8::act_bytes_grp(n, n_in, 256);
    if (need_act == 0) return false;

    // Cross-stream fail-closed guard: never read or overwrite `q8_wgrp_scratch_` from a different stream
    // without synchronization (zero host sync, zero race; falls back cleanly to G32).
    if (q8_wgrp_cache_base_ != nullptr && q8_wgrp_cache_count_ > 0 && stream != q8_wgrp_cache_stream_) {
        return false;
    }

    const bool act_ready = (x_or_null == nullptr && q8_act_grp_ != nullptr && q8_act_grp_epoch_ != 0 &&
                            q8_act_grp_epoch_ == q8_act_epoch_ && q8_act_grp_gsize_ == 256 &&
                            q8_act_grp_rows_ == n && q8_act_grp_cols_ == n_in);
    const size_t need_new_act = (!act_ready && (q8_act_grp_ == nullptr || need_act > q8_act_grp_bytes_)) ? need_act : 0u;
    const size_t need_new_wgrp = (!q8_wgrp_scratch_ || q8_wgrp_scratch_bytes_ < kQ8WGrpCapBytes) ? kQ8WGrpCapBytes : 0u;
    if (need_new_act + need_new_wgrp > 0u) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        const size_t avail = effective_free_bytes(free_b, total_b);
        const size_t reclaim = (need_new_act > 0u ? q8_act_grp_bytes_ : 0u) +
                               (need_new_wgrp > 0u ? q8_wgrp_scratch_bytes_ : 0u);
        const size_t max_sz = std::numeric_limits<size_t>::max();
        const size_t potential = (avail > max_sz - reclaim) ? max_sz : (avail + reclaim);
        if (potential < need_new_act + need_new_wgrp ||
            (potential - (need_new_act + need_new_wgrp)) < kQ8WGrpSafetyHeadroom) {
            return false;
        }
    }

    // Require the full 48 MiB per-layer arena atomically; never fall back to a smaller single-entry slab
    // (which would thrash at 0% cache hit rate and starve G32/KV growth under tight VRAM).
    const bool wgrp_was_null = (q8_wgrp_scratch_ == nullptr);
    if (!ensure_q8_wgrp(kQ8WGrpCapBytes, stream)) return false;
    if (!act_ready && !ensure_q8_act_grp(need_act, stream)) {
        if (wgrp_was_null && q8_wgrp_scratch_) {
            cudaFree(q8_wgrp_scratch_);
            q8_wgrp_scratch_ = nullptr;
            q8_wgrp_scratch_bytes_ = 0;
            invalidate_q8_wgrp_cache();
        }
        return false;
    }

    if (x_or_null != nullptr) {
        q8_act_grp_epoch_ = 0;
        q8_act_grp_gsize_ = 0;
        q8_act_grp_rows_ = 0;
        q8_act_grp_cols_ = 0;
        prefill_q8::quantize_f32_grp(x_or_null, n, n_in, n_in, 256, q8_act_grp_, stream);
    } else if (!act_ready) {
        if (!prefill_q8::repack_act_b32_to_grp_sm80(q8_act_, n, n_in, 256, q8_act_grp_, stream)) return false;
        q8_act_grp_epoch_ = q8_act_epoch_;
        q8_act_grp_gsize_ = 256;
        q8_act_grp_rows_ = n;
        q8_act_grp_cols_ = n_in;
    }

    static_assert(prefill_q8::kMaxSegments <= kQ8WGrpCacheMaxSegs, "q8_wgrp_cache_ws_ capacity");
    int hit_idx = -1;
    if (q8_wgrp_cache_base_ != nullptr && q8_wgrp_cache_base_ == q8_wgrp_scratch_) {
        for (int e = 0; e < q8_wgrp_cache_count_; ++e) {
            const Q8WGrpCacheEntry& ent = q8_wgrp_cache_[e];
            if (ent.n_seg != n_seg || ent.n_in != n_in) continue;
            bool match = true;
            for (int i = 0; i < n_seg; ++i) {
                if (ent.ws[i] != ws[i] || ent.n_outs[i] != n_outs[i]) {
                    match = false;
                    break;
                }
            }
            if (match) {
                hit_idx = e;
                break;
            }
        }
    }

    uint8_t* wbase = static_cast<uint8_t*>(q8_wgrp_scratch_);
    size_t c_off[prefill_q8::kMaxSegments] = {};
    size_t sc_off[prefill_q8::kMaxSegments] = {};
    if (hit_idx >= 0) {
        const Q8WGrpCacheEntry& ent = q8_wgrp_cache_[hit_idx];
        for (int i = 0; i < n_seg; ++i) {
            c_off[i] = ent.c_off[i];
            sc_off[i] = ent.sc_off[i];
        }
    } else {
        if (q8_wgrp_cache_base_ != q8_wgrp_scratch_) {
            invalidate_q8_wgrp_cache();
        }
        size_t base_off = align16(q8_wgrp_cache_used_);
        if (q8_wgrp_cache_count_ >= kQ8WGrpCacheMaxEntries ||
            base_off > q8_wgrp_scratch_bytes_ ||
            entry_bytes > q8_wgrp_scratch_bytes_ - base_off) {
            // Reset bump-arena before overwriting offset 0 (layer boundary or arena full).
            invalidate_q8_wgrp_cache();
            base_off = 0;
        }
        for (int i = 0; i < n_seg; ++i) {
            c_off[i] = base_off + rel_c_off[i];
            sc_off[i] = base_off + rel_sc_off[i];
            int8_t* dst_c = reinterpret_cast<int8_t*>(wbase + c_off[i]);
            uint16_t* dst_sc = reinterpret_cast<uint16_t*>(wbase + sc_off[i]);
            if (!prefill_q8::repack_q8_planes_to_grp_sm80(ws[i], n_outs[i], n_in, 256, dst_c, dst_sc, stream)) {
                return false;
            }
        }
        Q8WGrpCacheEntry& ent = q8_wgrp_cache_[q8_wgrp_cache_count_++];
        ent.n_seg = n_seg;
        ent.n_in = n_in;
        for (int i = 0; i < n_seg; ++i) {
            ent.ws[i] = ws[i];
            ent.n_outs[i] = n_outs[i];
            ent.c_off[i] = c_off[i];
            ent.sc_off[i] = sc_off[i];
        }
        q8_wgrp_cache_used_ = base_off + entry_bytes;
        q8_wgrp_cache_base_ = q8_wgrp_scratch_;
        q8_wgrp_cache_stream_ = stream;
    }

    prefill_q8::Segment segs[prefill_q8::kMaxSegments];
    for (int i = 0; i < n_seg; ++i) {
        int8_t* dst_c = reinterpret_cast<int8_t*>(wbase + c_off[i]);
        uint16_t* dst_sc = reinterpret_cast<uint16_t*>(wbase + sc_off[i]);
        const int epi_ov = (seg_bf16 && seg_bf16[i]) ? static_cast<int>(prefill_q8::Epilogue::StoreBF16) : -1;
        segs[i] = {dst_c, n_outs[i], dst_sc, ys[i], n_outs[i], scales[i], (n_seg == 1 ? row_gate : nullptr), epi_ov};
    }
    const prefill_q8::Epilogue epi =
        (n_seg == 1 && single_out_bf16) ? prefill_q8::Epilogue::StoreBF16 : prefill_q8::Epilogue::Store;
    if (!prefill_q8::gemm_grp_segmented(segs, n_seg, n_in, q8_act_grp_, n, 256, epi, stream)) return false;
    if (x_or_null != nullptr) ++q8_act_epoch_;
    return true;
#else
    (void) ws; (void) scales; (void) n_outs; (void) ys; (void) n_seg; (void) n_in; (void) x_or_null; (void) n;
    (void) stream; (void) seg_bf16; (void) row_gate; (void) single_out_bf16;
    (void) q8_wgrp_cache_;
    return false;
#endif
}

bool DenseTc::ensure_q8_wscale(size_t bytes, void* stream) noexcept {
    return ensure_scratch_buf(q8_wscale_, q8_wscale_bytes_, bytes, kept_, stream);
}

bool DenseTc::can_alloc_q8_req(size_t w_bytes, size_t sc_bytes) const noexcept {
    if (w_bytes == 0 || sc_bytes == 0) return false;
    const bool grow_w = (w_bytes > q8_req_w_bytes_ || !q8_req_w_);
    const bool grow_sc = (sc_bytes > q8_req_sc_bytes_ || !q8_req_sc_);
    if (!grow_w && !grow_sc) return true;
    const size_t cur_reclaim = (grow_w ? q8_req_w_bytes_ : 0u) + (grow_sc ? q8_req_sc_bytes_ : 0u);
    const size_t new_alloc = (grow_w ? w_bytes : 0u) + (grow_sc ? sc_bytes : 0u);
    const size_t need_delta = (new_alloc > cur_reclaim) ? (new_alloc - cur_reclaim) : 0u;
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess ||
        effective_free_bytes(free_b, total_b) < need_delta + kVramHeadroomBytes) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
}

bool DenseTc::ensure_q8_req(size_t w_bytes, size_t sc_bytes, void* stream) noexcept {
    if (w_bytes == 0 || sc_bytes == 0) return false;
    const bool grow_w = (w_bytes > q8_req_w_bytes_ || !q8_req_w_);
    const bool grow_sc = (sc_bytes > q8_req_sc_bytes_ || !q8_req_sc_);
    if (!grow_w && !grow_sc) return true;
    if (!can_alloc_q8_req(w_bytes, sc_bytes)) return false;

    bool synced = false;
    if ((grow_w && q8_req_w_) || (grow_sc && q8_req_sc_)) {
        if (stream) cudaStreamSynchronize(cs(stream));
        synced = true;
    }
    if (grow_w && q8_req_w_) {
        cudaFree(q8_req_w_);
        q8_req_w_ = nullptr;
        q8_req_w_bytes_ = 0;
    }
    if (grow_sc && q8_req_sc_) {
        cudaFree(q8_req_sc_);
        q8_req_sc_ = nullptr;
        q8_req_sc_bytes_ = 0;
    }
    if (grow_w) {
        void* p = nullptr;
        if (cudaMalloc(&p, w_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            if (q8_req_sc_) {
                if (!synced && stream) cudaStreamSynchronize(cs(stream));
                cudaFree(q8_req_sc_);
                q8_req_sc_ = nullptr;
                q8_req_sc_bytes_ = 0;
            }
            return false;
        }
        q8_req_w_ = static_cast<int8_t*>(p);
        q8_req_w_bytes_ = w_bytes;
    }
    if (grow_sc) {
        void* p = nullptr;
        if (cudaMalloc(&p, sc_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            if (q8_req_w_) {
                if (!synced && stream) cudaStreamSynchronize(cs(stream));
                cudaFree(q8_req_w_);
                q8_req_w_ = nullptr;
                q8_req_w_bytes_ = 0;
            }
            return false;
        }
        q8_req_sc_ = static_cast<uint16_t*>(p);
        q8_req_sc_bytes_ = sc_bytes;
    }
    return true;
}

void DenseTc::note(int ggml_type, int n_in, int n_out, bool can_repack_q8_planes) noexcept {
    if (!keep_ || n_in <= 0 || n_out <= 0) return;
    if (ggml_type == kTypeQ8_0_Id || ggml_type == kTypeQ8Planes_Id) {
        if (!prefill_q8::q8_tc_enabled() || (n_in % 32) != 0) return;
        note_q8_in_ = std::max(note_q8_in_, n_in);
        if (can_repack_q8_planes || ggml_type == kTypeQ8Planes_Id) {
            note_q8_sc_ = std::max(note_q8_sc_, prefill_q8::scale_plane_bytes(n_out, n_in));
        }
        return;
    }
    // Keep note() identical to baseline for q8_requant types so reserve() allocates 0 extra permanent VRAM.
    if (is_q8_requant_type(ggml_type)) return;
    if (!supported(ggml_type, n_in, n_out, 1 << 20)) return;   // what the BF16 path takes of a large batch
    note_bf16_in_ = std::max(note_bf16_in_, n_in);
    if (ggml_type != kTypeBF16_Id)
        note_bf16_w_ = std::max(note_bf16_w_, (size_t) n_in * (size_t) n_out * sizeof(uint16_t));
}

void DenseTc::reserve(int max_rows) noexcept {
    if (!keep_ || max_rows <= 0 || kept_) return;
    bool ok = true;
    if (note_bf16_in_ > 0) ok &= ensure_x((size_t) max_rows * (size_t) note_bf16_in_ * sizeof(uint16_t), nullptr);
    if (note_bf16_w_ > 0) ok &= ensure_w(std::min(note_bf16_w_, w_cap_bytes_), nullptr);
    if (note_q8_in_ > 0) {
        ok &= ensure_q8_act(prefill_q8::act_bytes(max_rows, note_q8_in_), nullptr);
        if (note_q8_sc_ > 0) {
            // mul_q8_planes_multi()'s transposed scales: up to kMaxSegments planes, each 16-byte aligned
            ok &= ensure_q8_wscale((size_t) prefill_q8::kMaxSegments * ((note_q8_sc_ + 15u) & ~size_t(15u)), nullptr);
        }
    }
    if (!ok) {   // allocated in each read then, as without keep_scratch
        release();
        std::fprintf(stderr, "strata-poly: DenseTc: not enough VRAM to keep its prompt scratch, allocated per read\n");
        return;
    }
    kept_ = x_bf16_ || w_bf16_ || q8_act_ || q8_wscale_;
    kept_q8_act_bytes_ = kept_ ? q8_act_bytes_ : 0u;
    if (kept_)
        std::fprintf(stderr, "strata-poly: DenseTc: %.1f MiB of prompt scratch kept\n",
                     (double) (x_bytes_ + w_bytes_ + q8_act_bytes_ + q8_wscale_bytes_) / (1 << 20));
}

void DenseTc::release() noexcept {
    q8_act_grp_epoch_ = 0;
    q8_act_grp_gsize_ = 0;
    q8_act_grp_rows_ = 0;
    q8_act_grp_cols_ = 0;
    invalidate_q8_wgrp_cache();
    // Temporary WS-TMA grouped activation scratch is ALWAYS released after prefill (0 B permanent Decode VRAM),
    // even when reserve() kept the baseline activation/BF16 buffers (kept_ == true).
    if (q8_act_grp_) {
        cudaFree(q8_act_grp_);
        q8_act_grp_ = nullptr;
        q8_act_grp_bytes_ = 0;
    }
    if (q8_wgrp_scratch_) {
        cudaFree(q8_wgrp_scratch_);
        q8_wgrp_scratch_ = nullptr;
        q8_wgrp_scratch_bytes_ = 0;
    }
    // Per-layer transient WS-TMA weight scratch is ALWAYS freed after prefill (0 B permanent Decode VRAM),
    // even when reserve() kept the baseline activation/BF16 buffers (kept_ == true).
    clear_transient_layer_ws_tma(/*free_buf=*/true);
    // Requantized weight tiles are ALWAYS temporary prefill scratch (0 bytes permanent Decode VRAM),
    // even when reserve() kept the small activation/BF16 buffers (kept_ == true).
    if (q8_req_w_) {
        cudaFree(q8_req_w_);
        q8_req_w_ = nullptr;
        q8_req_w_bytes_ = 0;
    }
    if (q8_req_sc_) {
        cudaFree(q8_req_sc_);
        q8_req_sc_ = nullptr;
        q8_req_sc_bytes_ = 0;
    }
    if (kept_) {
        // If q8_act_ grew beyond the baseline reserved size (e.g. wider n_in from q8_requant, or
        // kept_q8_act_bytes_ == 0 when no native Q8_0 matrices were reserved), release the oversized
        // buffer and restore only the baseline reservation so net Decode VRAM overhead is strictly 0.
        if (q8_act_ && q8_act_bytes_ > kept_q8_act_bytes_) {
            cudaFree(q8_act_);
            q8_act_ = nullptr;
            q8_act_bytes_ = 0;
            if (kept_q8_act_bytes_ > 0) {
                void* p = nullptr;
                if (cudaMalloc(&p, kept_q8_act_bytes_) == cudaSuccess) {
                    q8_act_ = p;
                    q8_act_bytes_ = kept_q8_act_bytes_;
                } else {
                    (void) cudaGetLastError();
                }
            }
        }
        ++q8_act_epoch_;
        return;   // reserve()'s
    }
    ++q8_act_epoch_;
    if (x_bf16_) {
        cudaFree(x_bf16_);
        x_bf16_ = nullptr;
        x_bytes_ = 0;
    }
    if (w_bf16_) {
        cudaFree(w_bf16_);
        w_bf16_ = nullptr;
        w_bytes_ = 0;
    }
    if (q8_act_) {
        cudaFree(q8_act_);
        q8_act_ = nullptr;
        q8_act_bytes_ = 0;
    }
    if (q8_wscale_) {
        cudaFree(q8_wscale_);
        q8_wscale_ = nullptr;
        q8_wscale_bytes_ = 0;
    }
}

bool DenseTc::release_for_elastic() noexcept {
    const bool was_kept = kept_;
    kept_ = false;
    kept_q8_act_bytes_ = 0;
    release();
    return was_kept;
}

size_t DenseTc::dynamic_q8_req_cap(size_t full_codes_bytes) const noexcept {
    size_t dyn_cap = std::max(q8_req_w_bytes_, w_cap_bytes_);
    if (full_codes_bytes > dyn_cap) {
        size_t free_b = 0, total_b = 0;
        if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess) {
            const size_t avail = effective_free_bytes(free_b, total_b);
            if (avail > (size_t(512) << 20)) {
                dyn_cap = std::max(dyn_cap, std::min<size_t>(size_t(144) << 20, avail / 4u));
            }
        } else {
            (void) cudaGetLastError();
        }
    }
    return dyn_cap;
}

bool DenseTc::mul_q8_requant_prepared(int ggml_type, const void* w, float scale,
                                      int n_in, int n_out, float* y, int n, int gsize, void* stream) {
    if (!w || !y || !q8_act_ || n_in <= 0 || n_out <= 0 || n <= 0) return false;
    if (gsize != 32 && gsize != 128 && gsize != 256) return false;
    if ((n_in % gsize) != 0) return false;
    const size_t row_codes = static_cast<size_t>(n_in);
    const size_t full_codes_bytes = static_cast<size_t>(n_out) * row_codes;
    // Keep gsize == 32 tiling and VRAM allocation byte-identical to origin/main; allow dynamic cap growth on opt-in G128/G256.
    const size_t cap = (gsize > 32) ? dynamic_q8_req_cap(full_codes_bytes)
                                    : std::max(q8_req_w_bytes_, w_cap_bytes_);
    const size_t target_bytes = std::min(full_codes_bytes, cap);
    const int min_tile = std::min(n_out, 128);
    int tile_rows = static_cast<int>(target_bytes / row_codes);
    if (tile_rows >= n_out) {
        tile_rows = n_out;
    } else {
        tile_rows = (tile_rows / 128) * 128;
        tile_rows = std::max(min_tile, std::min(n_out, tile_rows));
    }

    for (;;) {
        const size_t need_w = static_cast<size_t>(tile_rows) * row_codes;
        const size_t need_sc = prefill_q8::scale_plane_bytes_grp(tile_rows, n_in, gsize);
        if (ensure_q8_req(need_w, need_sc, stream)) break;
        if (tile_rows <= min_tile) return false;
        int next_tile = (tile_rows / 2 / 128) * 128;
        if (next_tile < min_tile) next_tile = min_tile;
        if (next_tile >= tile_rows) next_tile = min_tile;
        tile_rows = next_tile;
    }

    for (int row0 = 0; row0 < n_out; row0 += tile_rows) {
        const int m = std::min(tile_rows, n_out - row0);
        dense_q8_requant::dequant_to_q8_planes_grp(ggml_type, w, row0, m, n_in, gsize,
                                                   q8_req_w_, q8_req_sc_, stream);
        if (gsize == 32) {
            if (!prefill_q8::gemm(q8_req_w_, q8_req_sc_, m, n_in, q8_act_, n, y + row0, n_out,
                                  prefill_q8::Epilogue::Store, stream, scale)) {
                return false;
            }
        } else {
            const prefill_q8::Segment seg{q8_req_w_, m, q8_req_sc_, y + row0, n_out, scale};
            if (!prefill_q8::gemm_grp_segmented(&seg, 1, n_in, q8_act_, n, gsize,
                                                prefill_q8::Epilogue::Store, stream)) {
                return false;
            }
        }
    }
    return true;
}

bool DenseTc::mul_prepared(void* blas, int ggml_type, const void* w, float scale,
                           int n_in, int n_out, float* y, int n, void* stream) {
    if (!blas || !w || !y || !x_bf16_) return false;
    if (ggml_type == kTypeBF16_Id) {
        return gemm_bf16_f32(blas, static_cast<const uint16_t*>(w), x_bf16_, y, n_out, n, n_in, n_out, scale, stream);
    }

    const size_t full_w_bytes = static_cast<size_t>(n_out) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    const size_t target_bytes = std::min(full_w_bytes, std::max(w_bytes_, w_cap_bytes_));
    int tile_rows = static_cast<int>(target_bytes / (static_cast<size_t>(n_in) * sizeof(uint16_t)));
    tile_rows = std::min(n_out, std::max(64, (tile_rows / 64) * 64));
    if (tile_rows <= 0) tile_rows = std::min(n_out, 64);
    size_t need_w = static_cast<size_t>(tile_rows) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_w(need_w, stream)) {
        if (tile_rows > 64) {
            tile_rows = std::min(n_out, 64);
            need_w = static_cast<size_t>(tile_rows) * static_cast<size_t>(n_in) * sizeof(uint16_t);
            if (!ensure_w(need_w, stream)) return false;
        } else {
            return false;
        }
    }

    for (int row0 = 0; row0 < n_out; row0 += tile_rows) {
        const int m = std::min(tile_rows, n_out - row0);
        strata::kernels::dequant_bf16(ggml_type, w, row0, m, n_in, w_bf16_, stream);
        if (!gemm_bf16_f32(blas, w_bf16_, x_bf16_, y + row0, m, n, n_in, n_out, scale, stream)) return false;
    }
    return true;
}

void DenseTc::register_pretransposed_scale(const void* w_planes, const uint16_t* sc_t) {
    if (!w_planes || !sc_t || (reinterpret_cast<uintptr_t>(sc_t) & 15u) != 0u) return;
    pretransposed_scales_[w_planes] = sc_t;
}

void DenseTc::clear_pretransposed_scales() noexcept {
    pretransposed_scales_.clear();
    invalidate_q8_wgrp_cache();
}

bool DenseTc::has_pretransposed_scale(const void* w_planes) const noexcept {
    return find_pretransposed_scale(w_planes) != nullptr;
}

const uint16_t* DenseTc::find_pretransposed_scale(const void* w_planes) const noexcept {
    if (pretransposed_scales_.empty() || !w_planes) return nullptr;
    const auto it = pretransposed_scales_.find(w_planes);
    return it != pretransposed_scales_.end() ? it->second : nullptr;
}

void DenseTc::build_prefill_grp_cache(const PrefillGrpSpec* specs, size_t count, void* stream) {
    if (!sm80_ || !enabled() || !prefill_q8::ws_tma_i8_enabled() || !specs || count == 0) return;
    const int g = prefill_q8::q8_prefill_grp();
    if (g != 1 && g != 128 && g != 256) return;

    struct Pending {
        PrefillGrpSpec spec;
        int eff_g = 0;
        size_t codes_off = 0;
        size_t scales_off = 0;
    };
    std::vector<Pending> todo;
    todo.reserve(count);
    std::unordered_set<const void*> seen;
    seen.reserve(count);
    size_t total_bytes = 0;
    const auto align16 = [](size_t v) noexcept { return (v + 15u) & ~size_t(15u); };

    for (size_t i = 0; i < count; ++i) {
        const PrefillGrpSpec& s = specs[i];
        if (!s.w_planes || s.n_out < 32 || s.n_in < 128 || (s.n_in % 128) != 0) continue;
        if ((reinterpret_cast<uintptr_t>(s.w_planes) & 15u) != 0u) continue;
        if (prefill_grp_map_.find(s.w_planes) != prefill_grp_map_.end()) continue;
        if (!seen.insert(s.w_planes).second) continue;
        const int eff_g = (g == 1) ? 1 : ((g == 256 && (s.n_in % 256) == 0) ? 256 : 128);
        const size_t c_bytes = static_cast<size_t>(s.n_out) * static_cast<size_t>(s.n_in);
        const size_t sc_bytes = prefill_q8::weight_scales_bytes_ws_grp(s.n_out, s.n_in, eff_g);
        if (c_bytes == 0 || sc_bytes == 0) continue;
        total_bytes = align16(total_bytes);
        const size_t c_off = total_bytes;
        total_bytes = align16(total_bytes + c_bytes);
        const size_t sc_off = total_bytes;
        total_bytes += sc_bytes;
        todo.push_back({s, eff_g, c_off, sc_off});
    }
    if (todo.empty() || total_bytes == 0) return;

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return;
    }
    const size_t avail = effective_free_bytes(free_b, total_b);
    constexpr size_t kReserveBytes = size_t(8) << 30;  // 8 GiB safety reserve
    if (avail < total_bytes || (avail - total_bytes) < kReserveBytes) return;

    void* slab = nullptr;
    if (cudaMalloc(&slab, total_bytes) != cudaSuccess || !slab) {
        (void) cudaGetLastError();
        return;
    }
    uint8_t* base = static_cast<uint8_t*>(slab);
    for (const Pending& p : todo) {
        int8_t* dst_codes = reinterpret_cast<int8_t*>(base + p.codes_off);
        void* dst_scales = static_cast<void*>(base + p.scales_off);
        prefill_q8::repack_q8_planes_to_grp(p.spec.w_planes, p.spec.n_out, p.spec.n_in, p.eff_g,
                                            dst_codes, dst_scales, stream);
    }
    if (cudaStreamSynchronize(cs(stream)) != cudaSuccess) {
        (void) cudaGetLastError();
        cudaFree(slab);
        return;
    }
    prefill_grp_slabs_.push_back(slab);
    prefill_grp_bytes_ += total_bytes;
    for (const Pending& p : todo) {
        prefill_grp_map_[p.spec.w_planes] = {
            reinterpret_cast<const int8_t*>(base + p.codes_off),
            static_cast<const void*>(base + p.scales_off),
            p.spec.n_out,
            p.spec.n_in,
            p.eff_g,
        };
    }
    std::fprintf(stderr,
                 "strata-poly: DenseTc: built %zu prefill-only INT8 (g=%d) weight replicas "
                 "(%.1f MiB VRAM, decode q8_planes untouched)\n",
                 todo.size(), g, static_cast<double>(total_bytes) / 1048576.0);
}

void DenseTc::clear_prefill_grp_weights() noexcept {
    prefill_grp_map_.clear();
    invalidate_q8_wgrp_cache();
    for (void* p : prefill_grp_slabs_) {
        if (p) (void) cudaFree(p);
    }
    prefill_grp_slabs_.clear();
    prefill_grp_bytes_ = 0;
}

bool DenseTc::has_prefill_grp(const void* w_planes) const noexcept {
    return w_planes != nullptr && prefill_grp_map_.find(w_planes) != prefill_grp_map_.end();
}

const std::unordered_map<const void*, DenseTc::PrefillGrpEntry>* DenseTc::active_ws_tma_grp_map() const noexcept {
    if (!prefill_grp_map_.empty() && prefill_q8::ws_tma_i8_enabled()) return &prefill_grp_map_;
    if (!transient_grp_map_.empty() && prefill_q8::ws_tma_i8_device_supported() &&
        prefill_q8::q8_tma_bk64_enabled() && prefill_q8::q8_prefill_grp_explicit_mode() != 32) {
        return &transient_grp_map_;
    }
    return nullptr;
}

bool DenseTc::prepare_transient_layer_ws_tma(const PrefillGrpSpec* specs, int count, int gsize,
                                             void* stream) noexcept {
    transient_grp_map_.clear();
    if (!sm80_ || !enabled() || !specs || count <= 0 || (gsize != 1 && gsize != 256) ||
        !prefill_q8::ws_tma_i8_device_supported() || !prefill_q8::q8_tc_enabled() ||
        !prefill_q8::q8_tma_bk64_enabled() || prefill_q8::q8_prefill_grp_explicit_mode() == 32 ||
        !prefill_grp_map_.empty()) {
        return false;
    }
    try {
        struct Pending {
            PrefillGrpSpec spec;
            int eff_g = 0;
            bool is_q8p = true;
            size_t codes_off = 0;
            size_t scales_off = 0;
        };
        constexpr size_t kCapBytes = size_t(48) << 20;  // 48 MiB hard ceiling (GDN ~34.1 MiB, QSA ~16.1-28 MiB)
        constexpr size_t kAlign = 256u;
        const auto align256 = [](size_t v) noexcept -> size_t {
            constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
            if (v > kMaxSz - (kAlign - 1u)) return 0u;
            return (v + (kAlign - 1u)) & ~size_t(kAlign - 1u);
        };

        std::vector<Pending> todo;
        todo.reserve(static_cast<size_t>(count));
        std::unordered_set<const void*> seen;
        seen.reserve(static_cast<size_t>(count));
        size_t total_bytes = 0;

        for (int i = 0; i < count; ++i) {
            const PrefillGrpSpec& s = specs[i];
            if (!s.w_planes) continue;
            const int eff_g = (s.gsize == 0) ? gsize : s.gsize;
            if (eff_g != 1 && eff_g != 256) continue;
            const bool is_q8p = (s.ggml_type < 0 || s.ggml_type == kTypeQ8Planes_Id);
            if (is_q8p) {
                if ((reinterpret_cast<uintptr_t>(s.w_planes) & 15u) != 0u) continue;
                if (s.n_in < 1024 || (s.n_in % 128) != 0) continue;
                if (eff_g == 256 && (s.n_in % 256) != 0) continue;
            } else {
                if (!is_q8_requant_type(s.ggml_type) || s.ggml_type == 19 || s.ggml_type == 29 || eff_g != 256) continue;
                if ((reinterpret_cast<uintptr_t>(s.w_planes) & 1u) != 0u) continue;
                if (s.n_in < 1024 || (s.n_in % 256) != 0) continue;
            }
            if (!(s.n_out >= 512 || (s.allow_narrow_seg && s.n_out >= 32))) continue;
            if (!seen.insert(s.w_planes).second) continue;

            const size_t raw_codes = static_cast<size_t>(s.n_out) * static_cast<size_t>(s.n_in);
            const size_t raw_sc = prefill_q8::weight_scales_bytes_ws_grp(s.n_out, s.n_in, eff_g);
            if (raw_codes == 0 || raw_sc == 0) continue;
            const size_t code_bytes = align256(raw_codes);
            const size_t sc_bytes = align256(raw_sc);
            if (code_bytes == 0 || sc_bytes == 0) return false;
            if (code_bytes > kCapBytes || sc_bytes > kCapBytes - code_bytes) return false;
            const size_t entry_bytes = code_bytes + sc_bytes;
            if (entry_bytes > kCapBytes - total_bytes) return false;

            const size_t c_off = total_bytes;
            const size_t sc_off = total_bytes + code_bytes;
            total_bytes += entry_bytes;
            todo.push_back({s, eff_g, is_q8p, c_off, sc_off});
        }
        if (todo.empty() || total_bytes == 0 || total_bytes > kCapBytes) return false;

        if (!q8_layer_ws_tma_buf_ || total_bytes > q8_layer_ws_tma_bytes_) {
            size_t free_b = 0, total_b = 0;
            if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            const size_t avail = effective_free_bytes(free_b, total_b);
            constexpr size_t kMaxSz = std::numeric_limits<size_t>::max();
            const size_t potential = (avail > kMaxSz - q8_layer_ws_tma_bytes_) ? kMaxSz
                                                                               : (avail + q8_layer_ws_tma_bytes_);
            constexpr size_t kTransientSafetyMargin = kVramHeadroomBytes + (size_t(32) << 20);
            if (potential < total_bytes || (potential - total_bytes) < kTransientSafetyMargin) {
                return false;
            }
            if (q8_layer_ws_tma_buf_) {
                if (stream) (void) cudaStreamSynchronize(cs(stream));
                (void) cudaFree(q8_layer_ws_tma_buf_);
                q8_layer_ws_tma_buf_ = nullptr;
                q8_layer_ws_tma_bytes_ = 0;
            }
            void* p = nullptr;
            if (cudaMalloc(&p, total_bytes) != cudaSuccess || !p) {
                (void) cudaGetLastError();
                return false;
            }
            q8_layer_ws_tma_buf_ = p;
            q8_layer_ws_tma_bytes_ = total_bytes;
        }

        uint8_t* const base = static_cast<uint8_t*>(q8_layer_ws_tma_buf_);
        transient_grp_map_.reserve(todo.size());
        for (const Pending& p : todo) {
            int8_t* dst_codes = reinterpret_cast<int8_t*>(base + p.codes_off);
            void* dst_scales = static_cast<void*>(base + p.scales_off);
            if (p.is_q8p) {
                prefill_q8::repack_q8_planes_to_grp(p.spec.w_planes, p.spec.n_out, p.spec.n_in, p.eff_g,
                                                    dst_codes, dst_scales, stream);
            } else {
                dense_q8_requant::dequant_to_q8_planes_grp(p.spec.ggml_type, p.spec.w_planes, 0, p.spec.n_out,
                                                           p.spec.n_in, 256, dst_codes,
                                                           static_cast<uint16_t*>(dst_scales), stream);
            }
            transient_grp_map_[p.spec.w_planes] = {
                dst_codes,
                dst_scales,
                p.spec.n_out,
                p.spec.n_in,
                p.eff_g,
            };
        }
        return !transient_grp_map_.empty();
    } catch (...) {
        transient_grp_map_.clear();
        (void) cudaGetLastError();
        return false;
    }
}

void DenseTc::clear_transient_layer_ws_tma(bool free_buf) noexcept {
    transient_grp_map_.clear();
    if (free_buf && q8_layer_ws_tma_buf_ != nullptr) {
        (void) cudaFree(q8_layer_ws_tma_buf_);
        q8_layer_ws_tma_buf_ = nullptr;
        q8_layer_ws_tma_bytes_ = 0;
    }
}

bool DenseTc::has_transient_ws_tma(const void* w_planes) const noexcept {
    return w_planes != nullptr && transient_grp_map_.find(w_planes) != transient_grp_map_.end();
}

bool DenseTc::try_mul_transient_ws_tma_multi(const void* const* ws, const float* scales, const int* n_outs,
                                             float* const* ys, int n_seg, int n_in, const float* x, int n,
                                             void* stream, const bool* seg_bf16, bool prepared_b32_act) {
    if (!sm80_ || !enabled() || !prefill_q8::q8_tc_enabled()) return false;
    if (transient_grp_map_.empty() || !prefill_q8::ws_tma_i8_device_supported() ||
        !prefill_q8::q8_tma_bk64_enabled() || prefill_q8::q8_prefill_grp_explicit_mode() == 32) {
        return false;
    }
    if (!ws || !scales || !n_outs || !ys || n_seg < 1 || n_seg > prefill_q8::kMaxSegments) return false;
    if (n < 256 || n_in < 128 || (n_in % 128) != 0) return false;
    if (prepared_b32_act) {
        if (!q8_act_ || (reinterpret_cast<uintptr_t>(q8_act_) & 15u) != 0u ||
            q8_act_bytes_ < prefill_q8::act_bytes(n, n_in)) {
            return false;
        }
    } else if (!x) {
        return false;
    }

    int g0 = 0;
    int total_tiles_128 = 0;
    prefill_q8::WsTmaSegment wsegs[prefill_q8::kMaxSegments];
    for (int i = 0; i < n_seg; ++i) {
        if (!ws[i] || !ys[i] || n_outs[i] < 32) return false;
        const auto it = transient_grp_map_.find(ws[i]);
        if (it == transient_grp_map_.end() || it->second.n_out != n_outs[i] || it->second.n_in != n_in) {
            return false;
        }
        const int gi = it->second.gsize;
        if (gi != 1 && gi != 256) return false;
        if (i == 0) {
            g0 = gi;
        } else if (gi != g0) {
            return false;
        }
        total_tiles_128 += (n_outs[i] + 127) / 128;
        const int epi_ov = (seg_bf16 && seg_bf16[i]) ? static_cast<int>(prefill_q8::Epilogue::StoreBF16) : -1;
        wsegs[i] = {it->second.codes, n_outs[i], it->second.scales, ys[i], n_outs[i], scales[i], nullptr, epi_ov};
    }
    if (g0 == 256 && (n_in % 256) != 0) return false;
    if (!prefill_q8::ws_tma_i8_grid_eligible(n, total_tiles_128)) return false;

    if (prepared_b32_act) {
        bool act_ready = (q8_act_grp_ != nullptr && q8_act_grp_epoch_ != 0 &&
                          q8_act_grp_epoch_ == q8_act_epoch_ &&
                          q8_act_grp_gsize_ == g0 && q8_act_grp_rows_ == n && q8_act_grp_cols_ == n_in);
        if (!act_ready) {
            const size_t need_grp = prefill_q8::act_bytes_ws_grp(n, n_in, g0);
            if (need_grp == 0 || !ensure_q8_act_grp(need_grp, stream)) return false;
            prefill_q8::repack_act_b32_to_grp(q8_act_, n, n_in, g0, q8_act_grp_, stream);
            q8_act_grp_epoch_ = q8_act_epoch_;
            q8_act_grp_gsize_ = g0;
            q8_act_grp_rows_ = n;
            q8_act_grp_cols_ = n_in;
        }
        return prefill_q8::ws_tma_i8_gemm_segmented(wsegs, n_seg, n_in, q8_act_grp_, n, g0,
                                                    prefill_q8::Epilogue::Store, stream);
    }

    const size_t need_grp = prefill_q8::act_bytes_ws_grp(n, n_in, g0);
    if (need_grp == 0 || !ensure_q8_act_grp(need_grp, stream)) return false;
    q8_act_grp_epoch_ = 0;
    q8_act_grp_gsize_ = 0;
    q8_act_grp_rows_ = 0;
    q8_act_grp_cols_ = 0;
    prefill_q8::quantize_f32_ws_grp(x, n, n_in, n_in, g0, q8_act_grp_, stream);
    if (prefill_q8::ws_tma_i8_gemm_segmented(wsegs, n_seg, n_in, q8_act_grp_, n, g0,
                                             prefill_q8::Epilogue::Store, stream)) {
        ++q8_act_epoch_;
        return true;
    }
    return false;
}

bool DenseTc::mul_q8_planes_multi(const void* const* ws, const float* scales, const int* n_outs, float* const* ys,
                                  int n_seg, int n_in, const float* x, int n, void* stream,
                                  const bool* seg_bf16) {
    if (!sm80_ || !enabled() || !prefill_q8::q8_tc_enabled()) return false;
    if (!ws || !scales || !n_outs || !ys || !x || n_seg < 1 || n_seg > prefill_q8::kMaxSegments) return false;
    if (n < 32 || n_in < 64 || (n_in % 32) != 0) return false;

    // Path A: SM90+/SM120 warp-specialized BK=128 TMA Dense INT8 (direct FP32 -> grouped/per-row act).
    const auto* active_grp_map = active_ws_tma_grp_map();
    if (n >= 256 && (n_in % 128) == 0 && active_grp_map != nullptr) {
        int g0 = 0;
        int total_tiles_128 = 0;
        bool all_hit = true;
        prefill_q8::WsTmaSegment wsegs[prefill_q8::kMaxSegments];
        for (int i = 0; i < n_seg; ++i) {
            if (!ws[i] || !ys[i] || n_outs[i] < 32) {
                all_hit = false;
                break;
            }
            const auto it = active_grp_map->find(ws[i]);
            if (it == active_grp_map->end() || it->second.n_out != n_outs[i] || it->second.n_in != n_in) {
                all_hit = false;
                break;
            }
            if (i == 0) g0 = it->second.gsize;
            else if (it->second.gsize != g0) {
                all_hit = false;
                break;
            }
            total_tiles_128 += (n_outs[i] + 127) / 128;
            const int epi_ov = (seg_bf16 && seg_bf16[i]) ? static_cast<int>(prefill_q8::Epilogue::StoreBF16) : -1;
            wsegs[i] = {it->second.codes, n_outs[i], it->second.scales, ys[i], n_outs[i], scales[i], nullptr, epi_ov};
        }
        if (all_hit && prefill_q8::ws_tma_i8_grid_eligible(n, total_tiles_128)) {
            const size_t need_grp = prefill_q8::act_bytes_ws_grp(n, n_in, g0);
            if (need_grp > 0 && ensure_q8_act_grp(need_grp, stream)) {
                q8_act_grp_epoch_ = 0;
                q8_act_grp_gsize_ = 0;
                q8_act_grp_rows_ = 0;
                q8_act_grp_cols_ = 0;
                prefill_q8::quantize_f32_ws_grp(x, n, n_in, n_in, g0, q8_act_grp_, stream);
                if (prefill_q8::ws_tma_i8_gemm_segmented(wsegs, n_seg, n_in, q8_act_grp_, n, g0,
                                                         prefill_q8::Epilogue::Store, stream)) {
                    ++q8_act_epoch_;
                    return true;
                }
            }
        }
    }

    // Path A2: Ada sm_89 zero-permanent-VRAM on-the-fly q8_planes -> G256 INT8 TC prefill (n >= 1024).
    if (try_mul_q8_planes_sm89_g256(ws, scales, n_outs, ys, n_seg, n_in, x, n, stream, seg_bf16, nullptr, false)) {
        return true;
    }

    const uint16_t* pre_sc[prefill_q8::kMaxSegments] = {};
    size_t off[prefill_q8::kMaxSegments] = {};
    size_t total_sc = 0;
    for (int i = 0; i < n_seg; ++i) {
        if (!ws[i] || !ys[i] || n_outs[i] < 32) return false;
        pre_sc[i] = find_pretransposed_scale(ws[i]);
        if (!pre_sc[i]) {
            total_sc = (total_sc + 15u) & ~size_t(15u);
            off[i] = total_sc;
            total_sc += prefill_q8::scale_plane_bytes(n_outs[i], n_in);
        }
    }
    const size_t need_act = prefill_q8::act_bytes(n, n_in);
    if (!ensure_q8_act(need_act, stream)) return false;
    if (total_sc > 0 && !ensure_q8_wscale(total_sc, stream)) return false;

    ++q8_act_epoch_;
    prefill_q8::quantize_f32(x, n, n_in, n_in, q8_act_, stream);
    prefill_q8::Segment segs[prefill_q8::kMaxSegments];
    uint8_t* sc_base = reinterpret_cast<uint8_t*>(q8_wscale_);
    for (int i = 0; i < n_seg; ++i) {
        const uint16_t* sc_t = pre_sc[i];
        if (!sc_t) {
            uint16_t* dst_sc = reinterpret_cast<uint16_t*>(sc_base + off[i]);
            prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(ws[i], n_outs[i], n_in),
                                         n_outs[i], n_in, dst_sc, stream);
            sc_t = dst_sc;
        }
        const int epi_ov = (seg_bf16 && seg_bf16[i]) ? static_cast<int>(prefill_q8::Epilogue::StoreBF16) : -1;
        segs[i] = {static_cast<const int8_t*>(ws[i]), n_outs[i], sc_t, ys[i], n_outs[i], scales[i], nullptr, epi_ov};
    }
    return prefill_q8::gemm_segmented(segs, n_seg, n_in, q8_act_, n, prefill_q8::Epilogue::Store, stream);
}

bool DenseTc::mul_q8_planes_multi_prepared(const void* const* ws, const float* scales, const int* n_outs,
                                           float* const* ys, int n_seg, int n_in, int n, void* stream,
                                           const bool* seg_bf16) {
    if (!sm80_ || !enabled() || !prefill_q8::q8_tc_enabled()) return false;
    if (!ws || !scales || !n_outs || !ys || !q8_act_ || n_seg < 1 || n_seg > prefill_q8::kMaxSegments) return false;
    if (n < 32 || n_in < 64 || (n_in % 32) != 0) return false;
    if (q8_act_bytes_ < prefill_q8::act_bytes(n, n_in)) return false;

    // Path B: SM90+/SM120 warp-specialized BK=128 TMA Dense INT8 (epoch-cached block-32 -> grouped/per-row repack).
    const auto* active_grp_map = active_ws_tma_grp_map();
    if (n >= 256 && (n_in % 128) == 0 && active_grp_map != nullptr) {
        int sum_n_out = 0;
        int total_tiles_128 = 0;
        int g0 = 0;
        bool all_hit = true;
        prefill_q8::WsTmaSegment wsegs[prefill_q8::kMaxSegments];
        for (int i = 0; i < n_seg; ++i) {
            if (!ws[i] || !ys[i] || n_outs[i] < 32 || (reinterpret_cast<uintptr_t>(ws[i]) & 15u) != 0u) {
                all_hit = false;
                break;
            }
            sum_n_out += n_outs[i];
            total_tiles_128 += (n_outs[i] + 127) / 128;
            const auto it = active_grp_map->find(ws[i]);
            if (it == active_grp_map->end() || it->second.n_out != n_outs[i] || it->second.n_in != n_in) {
                all_hit = false;
                break;
            }
            if (i == 0) g0 = it->second.gsize;
            else if (it->second.gsize != g0) {
                all_hit = false;
                break;
            }
            const int epi_ov = (seg_bf16 && seg_bf16[i]) ? static_cast<int>(prefill_q8::Epilogue::StoreBF16) : -1;
            wsegs[i] = {it->second.codes, n_outs[i], it->second.scales, ys[i], n_outs[i], scales[i], nullptr, epi_ov};
        }
        if (all_hit && sum_n_out >= 512 && prefill_q8::ws_tma_i8_grid_eligible(n, total_tiles_128)) {
            bool act_ready = (q8_act_grp_ != nullptr && q8_act_grp_epoch_ != 0 &&
                              q8_act_grp_epoch_ == q8_act_epoch_ &&
                              q8_act_grp_gsize_ == g0 && q8_act_grp_rows_ == n && q8_act_grp_cols_ == n_in);
            if (!act_ready) {
                const size_t need_grp = prefill_q8::act_bytes_ws_grp(n, n_in, g0);
                if (need_grp > 0 && ensure_q8_act_grp(need_grp, stream)) {
                    prefill_q8::repack_act_b32_to_grp(q8_act_, n, n_in, g0, q8_act_grp_, stream);
                    q8_act_grp_epoch_ = q8_act_epoch_;
                    q8_act_grp_gsize_ = g0;
                    q8_act_grp_rows_ = n;
                    q8_act_grp_cols_ = n_in;
                    act_ready = true;
                }
            }
            if (act_ready && prefill_q8::ws_tma_i8_gemm_segmented(wsegs, n_seg, n_in, q8_act_grp_, n, g0,
                                                                  prefill_q8::Epilogue::Store, stream)) {
                return true;
            }
        }
    }

    // Path B2: Ada sm_89 zero-permanent-VRAM on-the-fly q8_planes -> G256 (epoch-cached q8_act_grp_, n >= 1024).
    if (try_mul_q8_planes_sm89_g256(ws, scales, n_outs, ys, n_seg, n_in, nullptr, n, stream, seg_bf16, nullptr, false)) {
        return true;
    }

    const uint16_t* pre_sc[prefill_q8::kMaxSegments] = {};
    size_t off[prefill_q8::kMaxSegments] = {};
    size_t total_sc = 0;
    for (int i = 0; i < n_seg; ++i) {
        if (!ws[i] || !ys[i] || n_outs[i] < 32 || (reinterpret_cast<uintptr_t>(ws[i]) & 15u) != 0u) return false;
        pre_sc[i] = find_pretransposed_scale(ws[i]);
        if (!pre_sc[i]) {
            total_sc = (total_sc + 15u) & ~size_t(15u);
            off[i] = total_sc;
            total_sc += prefill_q8::scale_plane_bytes(n_outs[i], n_in);
        }
    }
    if (total_sc > 0 && !ensure_q8_wscale(total_sc, stream)) return false;

    prefill_q8::Segment segs[prefill_q8::kMaxSegments];
    uint8_t* sc_base = reinterpret_cast<uint8_t*>(q8_wscale_);
    for (int i = 0; i < n_seg; ++i) {
        const uint16_t* sc_t = pre_sc[i];
        if (!sc_t) {
            uint16_t* dst_sc = reinterpret_cast<uint16_t*>(sc_base + off[i]);
            prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(ws[i], n_outs[i], n_in),
                                         n_outs[i], n_in, dst_sc, stream);
            sc_t = dst_sc;
        }
        const int epi_ov = (seg_bf16 && seg_bf16[i]) ? static_cast<int>(prefill_q8::Epilogue::StoreBF16) : -1;
        segs[i] = {static_cast<const int8_t*>(ws[i]), n_outs[i], sc_t, ys[i], n_outs[i], scales[i], nullptr, epi_ov};
    }
    return prefill_q8::gemm_segmented(segs, n_seg, n_in, q8_act_, n, prefill_q8::Epilogue::Store, stream);
}

void* DenseTc::prepare_q8_act(int n, int n_in, int max_planes_n_out, void* stream) noexcept {
    if (!sm80_ || !enabled() || !prefill_q8::q8_tc_enabled()) return nullptr;
    if (n < 32 || n_in < 64 || (n_in % 32) != 0 || max_planes_n_out < 0) return nullptr;
    const size_t need_act = prefill_q8::act_bytes(n, n_in);
    if (need_act == 0 || !ensure_q8_act(need_act, stream)) return nullptr;
    if ((reinterpret_cast<uintptr_t>(q8_act_) & 15u) != 0u) return nullptr;
    if (max_planes_n_out > 0) {
        const size_t need_sc = (prefill_q8::scale_plane_bytes(max_planes_n_out, n_in) + 15u) & ~size_t(15u);
        if (need_sc == 0 || !ensure_q8_wscale(need_sc, stream)) return nullptr;
        if ((reinterpret_cast<uintptr_t>(q8_wscale_) & 15u) != 0u) return nullptr;
    }
    ++q8_act_epoch_;
    return q8_act_;
}

bool DenseTc::mul_q8_prepared(int ggml_type, const void* w, float scale, int n_in, int n_out,
                              float* y, int n, void* stream, const float* row_gate,
                              bool out_bf16) {
    if (!sm80_ || !enabled() || !prefill_q8::q8_tc_enabled()) return false;
    if (!w || !y || !q8_act_ || n < 32 || n_in < 64 || (n_in % 32) != 0) return false;
    if (q8_act_bytes_ < prefill_q8::act_bytes(n, n_in)) return false;
    const prefill_q8::Epilogue epi = out_bf16 ? prefill_q8::Epilogue::StoreBF16 : prefill_q8::Epilogue::Store;
    if (ggml_type == kTypeQ8Planes_Id) {
        if (n_out < 32 || (reinterpret_cast<uintptr_t>(w) & 15u) != 0u) return false;
        // Path B (single matrix): SM90+/SM120 WS-TMA Dense INT8 (keeps narrow n_out < 512 e.g. hc_down on block-32).
        const int tiles_128 = (n_out + 127) / 128;
        const auto* active_grp_map = active_ws_tma_grp_map();
        if (n >= 256 && (n_in % 128) == 0 && n_out >= 512 &&
            prefill_q8::ws_tma_i8_grid_eligible(n, tiles_128) &&
            active_grp_map != nullptr) {
            const auto it = active_grp_map->find(w);
            if (it != active_grp_map->end() && it->second.n_out == n_out && it->second.n_in == n_in) {
                const int g0 = it->second.gsize;
                bool act_ready = (q8_act_grp_ != nullptr && q8_act_grp_epoch_ != 0 &&
                                  q8_act_grp_epoch_ == q8_act_epoch_ &&
                                  q8_act_grp_gsize_ == g0 && q8_act_grp_rows_ == n && q8_act_grp_cols_ == n_in);
                if (!act_ready) {
                    const size_t need_grp = prefill_q8::act_bytes_ws_grp(n, n_in, g0);
                    if (need_grp > 0 && ensure_q8_act_grp(need_grp, stream)) {
                        prefill_q8::repack_act_b32_to_grp(q8_act_, n, n_in, g0, q8_act_grp_, stream);
                        q8_act_grp_epoch_ = q8_act_epoch_;
                        q8_act_grp_gsize_ = g0;
                        q8_act_grp_rows_ = n;
                        q8_act_grp_cols_ = n_in;
                        act_ready = true;
                    }
                }
                if (act_ready) {
                    const prefill_q8::WsTmaSegment seg{
                        it->second.codes, n_out, it->second.scales, y, n_out, scale, row_gate, -1};
                    if (prefill_q8::ws_tma_i8_gemm_segmented(&seg, 1, n_in, q8_act_grp_, n, g0, epi, stream)) {
                        return true;
                    }
                }
            }
        }
        // Path B2 (single wide matrix): Ada sm_89 zero-permanent-VRAM on-the-fly q8_planes -> G256 (n >= 1024).
        if (try_mul_q8_planes_sm89_g256(&w, &scale, &n_out, &y, 1, n_in, nullptr, n, stream, nullptr, row_gate,
                                        out_bf16)) {
            return true;
        }
        const uint16_t* sc_t = find_pretransposed_scale(w);
        if (!sc_t) {
            const size_t need_sc = (prefill_q8::scale_plane_bytes(n_out, n_in) + 15u) & ~size_t(15u);
            if (need_sc == 0 || !ensure_q8_wscale(need_sc, stream)) return false;
            if ((reinterpret_cast<uintptr_t>(q8_wscale_) & 15u) != 0u) return false;
            prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(w, n_out, n_in),
                                         n_out, n_in, q8_wscale_, stream);
            sc_t = q8_wscale_;
        }
        const prefill_q8::Segment seg{static_cast<const int8_t*>(w), n_out, sc_t, y, n_out, scale, row_gate, -1};
        return prefill_q8::gemm_segmented(&seg, 1, n_in, q8_act_, n, epi, stream);
    }
    if (ggml_type == kTypeQ8_0_Id) {
        if (n_out < 1) return false;
        return prefill_q8::gemm_q8_0(w, n_out, n_in, q8_act_, n, y, n_out,
                                     epi, stream, scale, row_gate);
    }
    return false;
}

void* DenseTc::prepare_q8_requant_act(int n, int n_in, int gsize, void* stream) noexcept {
    if (!sm80_ || !enabled() || !q8_requant_enabled() || !prefill_q8::q8_tc_enabled()) return nullptr;
    if (gsize != 32 && gsize != 128 && gsize != 256) return nullptr;
    if (gsize > 32 && (n < 128 || !prefill_q8::gemm_grp_supported(gsize))) return nullptr;
    if (n < q8_requant_min_rows() || n_in < 256 || (n_in % 256) != 0 || (n_in % gsize) != 0) return nullptr;
    const size_t need_act = prefill_q8::act_bytes_grp(n, n_in, gsize);
    if (need_act == 0 || !ensure_q8_act(need_act, stream)) return nullptr;
    if ((reinterpret_cast<uintptr_t>(q8_act_) & 15u) != 0u) return nullptr;
    const size_t min_w = static_cast<size_t>(128) * static_cast<size_t>(n_in);
    const size_t min_sc = prefill_q8::scale_plane_bytes_grp(128, n_in, gsize);
    if (!can_alloc_q8_req(min_w, min_sc)) return nullptr;
    ++q8_act_epoch_;
    return q8_act_;
}

bool DenseTc::mul_q8_requant_prepared_act(int ggml_type, const void* w, float scale, int n_in, int n_out,
                                          float* y, int n, int gsize, void* stream) {
    if (!sm80_ || !enabled() || !is_q8_requant_type(ggml_type)) return false;
    if (ggml_type == kTypeNVFP4_Id && nvfp4_prefill::takes(ggml_type, n_in, n_out, n)) return false;
    if (!w || !y || !q8_act_ || n < q8_requant_min_rows() || n_in < 256 || (n_in % 256) != 0 || n_out < 32) {
        return false;
    }
    if (gsize != 32 && gsize != 128 && gsize != 256) return false;
    if (gsize > 32 && (n < 128 || (n_in % gsize) != 0 || !prefill_q8::gemm_grp_supported(gsize))) return false;
    if (q8_act_bytes_ < prefill_q8::act_bytes_grp(n, n_in, gsize)) return false;
    if (gsize == 32 && has_transient_ws_tma(w)) {
        if (try_mul_transient_ws_tma_multi(&w, &scale, &n_out, &y, 1, n_in, nullptr, n, stream, nullptr,
                                           /*prepared_b32_act=*/true)) {
            return true;
        }
    }
    return mul_q8_requant_prepared(ggml_type, w, scale, n_in, n_out, y, n, gsize, stream);
}

bool DenseTc::mul_pair_q8_requant_prepared_act(int type1, const void* w1, float scale1, int n_out1,
                                               int type2, const void* w2, float scale2, int n_out2,
                                               int n_in, float* y1, float* y2, int n, int gsize, void* stream) {
    if (!sm80_ || !enabled() || !is_q8_requant_type(type1) || !is_q8_requant_type(type2)) return false;
    if ((type1 == kTypeNVFP4_Id && nvfp4_prefill::takes(type1, n_in, n_out1, n)) ||
        (type2 == kTypeNVFP4_Id && nvfp4_prefill::takes(type2, n_in, n_out2, n))) {
        return false;
    }
    if (!w1 || !w2 || !y1 || !y2 || !q8_act_) return false;
    if (n < q8_requant_min_rows() || n_in < 256 || (n_in % 256) != 0 || n_out1 < 32 || n_out2 < 32) return false;
    if (gsize != 32 && gsize != 128 && gsize != 256) return false;
    if (gsize > 32 && (n < 128 || (n_in % gsize) != 0 || !prefill_q8::gemm_grp_supported(gsize))) return false;
    if (q8_act_bytes_ < prefill_q8::act_bytes_grp(n, n_in, gsize)) return false;

    const size_t w1_bytes = static_cast<size_t>(n_out1) * static_cast<size_t>(n_in);
    const size_t w2_bytes = static_cast<size_t>(n_out2) * static_cast<size_t>(n_in);
    const size_t pair_cap = (gsize > 32) ? dynamic_q8_req_cap(w1_bytes + w2_bytes) : w_cap_bytes_;
    if (w1_bytes + w2_bytes <= pair_cap) {
        const size_t w2_off = (w1_bytes + 15u) & ~size_t(15u);
        const size_t total_w = w2_off + w2_bytes;
        const size_t sc1_bytes = prefill_q8::scale_plane_bytes_grp(n_out1, n_in, gsize);
        const size_t sc2_off = (sc1_bytes + 15u) & ~size_t(15u);
        const size_t total_sc = sc2_off + prefill_q8::scale_plane_bytes_grp(n_out2, n_in, gsize);
        if (ensure_q8_req(total_w, total_sc, stream)) {
            int8_t* w2_codes = q8_req_w_ + w2_off;
            uint16_t* w2_sc = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(q8_req_sc_) + sc2_off);
            dense_q8_requant::dequant_to_q8_planes_grp(type1, w1, 0, n_out1, n_in, gsize, q8_req_w_, q8_req_sc_, stream);
            dense_q8_requant::dequant_to_q8_planes_grp(type2, w2, 0, n_out2, n_in, gsize, w2_codes, w2_sc, stream);
            const prefill_q8::Segment segs[2] = {
                {q8_req_w_, n_out1, q8_req_sc_, y1, n_out1, scale1},
                {w2_codes, n_out2, w2_sc, y2, n_out2, scale2},
            };
            if (gsize == 32) {
                return prefill_q8::gemm_segmented(segs, 2, n_in, q8_act_, n, prefill_q8::Epilogue::Store, stream);
            }
            return prefill_q8::gemm_grp_segmented(segs, 2, n_in, q8_act_, n, gsize, prefill_q8::Epilogue::Store, stream);
        }
    }

    const int min_rows = std::max(std::min(n_out1, 128), std::min(n_out2, 128));
    if (!can_alloc_q8_req(static_cast<size_t>(min_rows) * static_cast<size_t>(n_in),
                          prefill_q8::scale_plane_bytes_grp(min_rows, n_in, gsize))) {
        return false;
    }
    if (!mul_q8_requant_prepared(type1, w1, scale1, n_in, n_out1, y1, n, gsize, stream)) return false;
    return mul_q8_requant_prepared(type2, w2, scale2, n_in, n_out2, y2, n, gsize, stream);
}

bool DenseTc::mul(void* blas, int ggml_type, const void* w, int n_in, int n_out,
                  const float* x, float* y, int n, void* stream) {
    if (!supported(ggml_type, n_in, n_out, n) || !w || !x || !y) return false;
    if (ggml_type == kTypeQ8Planes_Id && prefill_q8::q8_tc_enabled()) {
        const float sc = 1.0f;
        return mul_q8_planes_multi(&w, &sc, &n_out, &y, 1, n_in, x, n, stream);
    }
    if (is_q8_requant_type(ggml_type) && has_transient_ws_tma(w)) {
        const float sc = 1.0f;
        if (try_mul_transient_ws_tma_multi(&w, &sc, &n_out, &y, 1, n_in, x, n, stream)) return true;
    }
    if (is_q8_requant_type(ggml_type)) {
        const int gsize = effective_q8_requant_grp(ggml_type, n_in, n);
        const size_t need_act = prefill_q8::act_bytes_grp(n, n_in, gsize);
        if (!ensure_q8_act(need_act, stream)) return false;
        const int min_tile = std::min(n_out, 128);
        if (!can_alloc_q8_req(static_cast<size_t>(min_tile) * static_cast<size_t>(n_in),
                              prefill_q8::scale_plane_bytes_grp(min_tile, n_in, gsize))) {
            return false;
        }
        ++q8_act_epoch_;
        prefill_q8::quantize_f32_grp(x, n, n_in, n_in, gsize, q8_act_, stream);
        return mul_q8_requant_prepared(ggml_type, w, 1.0f, n_in, n_out, y, n, gsize, stream);
    }
    if (!blas) return false;
    if (ggml_type == kTypeQ8_0_Id && prefill_q8::q8_tc_enabled()) {
        const size_t need_act = prefill_q8::act_bytes(n, n_in);
        if (!ensure_q8_act(need_act, stream)) return false;
        ++q8_act_epoch_;
        prefill_q8::quantize_f32(x, n, n_in, n_in, q8_act_, stream);
        return prefill_q8::gemm_q8_0(w, n_out, n_in, q8_act_, n, y, n_out,
                                     prefill_q8::Epilogue::Store, stream, 1.0f);
    }
    const size_t need_x = static_cast<size_t>(n) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_x(need_x, stream)) return false;
    launch_f32_to_bf16(x, x_bf16_, static_cast<size_t>(n) * static_cast<size_t>(n_in), stream);
    return mul_prepared(blas, ggml_type, w, 1.0f, n_in, n_out, y, n, stream);
}

bool DenseTc::mul_bf16_with_shgate(void* blas, const void* w_router, int n_in, int n_out,
                                   const void* w_shgate_bf16, const float* x,
                                   float* y_router, float* y_shgate, int n, void* stream) {
    if (!supported(kTypeBF16_Id, n_in, n_out, n) || !blas || !w_router || !w_shgate_bf16 ||
        !x || !y_router || !y_shgate || n <= 0 || n_in <= 0 || (n_in & 3) != 0) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_shgate_bf16) & 7u) != 0u)) {
        return false;
    }
    const size_t need_x = static_cast<size_t>(n) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_x(need_x, stream) || ((reinterpret_cast<uintptr_t>(x_bf16_) & 7u) != 0u)) {
        return false;
    }
    f32_to_bf16_shgate_kernel<<<static_cast<unsigned>(n), 256, 0, cs(stream)>>>(
        reinterpret_cast<const float4*>(x),
        reinterpret_cast<uint2*>(x_bf16_),
        reinterpret_cast<const uint2*>(w_shgate_bf16),
        y_shgate, n, n_in >> 2);
    return mul_prepared(blas, kTypeBF16_Id, w_router, 1.0f, n_in, n_out, y_router, n, stream);
}

bool DenseTc::mul_bf16_with_shgate_bf16(void* blas, const void* w_router, int n_in, int n_out,
                                        const void* w_shgate_bf16, const uint16_t* x_bf16,
                                        float* y_router, float* y_shgate, int n, void* stream) {
    if (!supported(kTypeBF16_Id, n_in, n_out, n) || !blas || !w_router || !w_shgate_bf16 ||
        !x_bf16 || !y_router || !y_shgate || n <= 0 || n_in <= 0 || (n_in & 3) != 0) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(x_bf16) & 7u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(w_shgate_bf16) & 7u) != 0u)) {
        return false;
    }
    const bool use_u4 = ((n_in & 7) == 0) &&
                        ((reinterpret_cast<uintptr_t>(x_bf16) & 15u) == 0u) &&
                        ((reinterpret_cast<uintptr_t>(w_shgate_bf16) & 15u) == 0u);
    if (use_u4) {
        bf16_shgate_only_kernel<true><<<static_cast<unsigned>(n), 256, 0, cs(stream)>>>(
            x_bf16, w_shgate_bf16, y_shgate, n, n_in >> 3);
    } else {
        bf16_shgate_only_kernel<false><<<static_cast<unsigned>(n), 256, 0, cs(stream)>>>(
            x_bf16, w_shgate_bf16, y_shgate, n, n_in >> 2);
    }
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        return false;
    }
    return gemm_bf16_f32(blas, static_cast<const uint16_t*>(w_router), x_bf16, y_router,
                         n_out, n, n_in, n_out, 1.0f, stream);
}

bool DenseTc::mul_pair(void* blas,
                       int type1, const void* w1, float scale1, int n_out1,
                       int type2, const void* w2, float scale2, int n_out2,
                       int n_in, const float* x, float* y1, float* y2, int n, void* stream) {
    if (!supported(type1, n_in, n_out1, n) || !supported(type2, n_in, n_out2, n)) return false;
    if (!w1 || !w2 || !x || !y1 || !y2) return false;

    // Fused W8A8 q8_planes pair: quantize X once, transpose tiny scales, run both matrices in 1 launch.
    if (type1 == kTypeQ8Planes_Id && type2 == kTypeQ8Planes_Id && prefill_q8::q8_tc_enabled()) {
        const void* ws[2] = {w1, w2};
        const float scs[2] = {scale1, scale2};
        const int outs[2] = {n_out1, n_out2};
        float* ys[2] = {y1, y2};
        return mul_q8_planes_multi(ws, scs, outs, ys, 2, n_in, x, n, stream);
    }
    if (has_transient_ws_tma(w1) && has_transient_ws_tma(w2)) {
        const void* ws[2] = {w1, w2};
        const float scs[2] = {scale1, scale2};
        const int outs[2] = {n_out1, n_out2};
        float* ys[2] = {y1, y2};
        if (try_mul_transient_ws_tma_multi(ws, scs, outs, ys, 2, n_in, x, n, stream)) return true;
    }

    const bool req1 = is_q8_requant_type(type1);
    const bool req2 = is_q8_requant_type(type2);
    const bool q8_native1 = prefill_q8::q8_tc_enabled() && (type1 == kTypeQ8_0_Id || type1 == kTypeQ8Planes_Id);
    const bool q8_native2 = prefill_q8::q8_tc_enabled() && (type2 == kTypeQ8_0_Id || type2 == kTypeQ8Planes_Id);

    // Case A: Both matrices use on-the-fly q8_requant. Quantize X once; fuse into 1 segmented launch when both fit.
    if (req1 && req2) {
        const int gsize = std::min(effective_q8_requant_grp(type1, n_in, n),
                                   effective_q8_requant_grp(type2, n_in, n));
        const size_t need_act = prefill_q8::act_bytes_grp(n, n_in, gsize);
        if (!ensure_q8_act(need_act, stream)) return false;

        const size_t w1_bytes = static_cast<size_t>(n_out1) * static_cast<size_t>(n_in);
        const size_t w2_bytes = static_cast<size_t>(n_out2) * static_cast<size_t>(n_in);
        const size_t pair_cap = (gsize > 32) ? dynamic_q8_req_cap(w1_bytes + w2_bytes) : w_cap_bytes_;
        if (w1_bytes + w2_bytes <= pair_cap) {
            const size_t w2_off = (w1_bytes + 15u) & ~size_t(15u);
            const size_t total_w = w2_off + w2_bytes;
            const size_t sc1_bytes = prefill_q8::scale_plane_bytes_grp(n_out1, n_in, gsize);
            const size_t sc2_off = (sc1_bytes + 15u) & ~size_t(15u);
            const size_t total_sc = sc2_off + prefill_q8::scale_plane_bytes_grp(n_out2, n_in, gsize);
            if (ensure_q8_req(total_w, total_sc, stream)) {
                ++q8_act_epoch_;
                prefill_q8::quantize_f32_grp(x, n, n_in, n_in, gsize, q8_act_, stream);
                int8_t* w2_codes = q8_req_w_ + w2_off;
                uint16_t* w2_sc = reinterpret_cast<uint16_t*>(reinterpret_cast<uint8_t*>(q8_req_sc_) + sc2_off);
                dense_q8_requant::dequant_to_q8_planes_grp(type1, w1, 0, n_out1, n_in, gsize, q8_req_w_, q8_req_sc_, stream);
                dense_q8_requant::dequant_to_q8_planes_grp(type2, w2, 0, n_out2, n_in, gsize, w2_codes, w2_sc, stream);
                const prefill_q8::Segment segs[2] = {
                    {q8_req_w_, n_out1, q8_req_sc_, y1, n_out1, scale1},
                    {w2_codes, n_out2, w2_sc, y2, n_out2, scale2},
                };
                if (gsize == 32) {
                    return prefill_q8::gemm_segmented(segs, 2, n_in, q8_act_, n, prefill_q8::Epilogue::Store, stream);
                }
                return prefill_q8::gemm_grp_segmented(segs, 2, n_in, q8_act_, n, gsize, prefill_q8::Epilogue::Store, stream);
            }
        }

        const int min_rows = std::max(std::min(n_out1, 128), std::min(n_out2, 128));
        if (!can_alloc_q8_req(static_cast<size_t>(min_rows) * static_cast<size_t>(n_in),
                              prefill_q8::scale_plane_bytes_grp(min_rows, n_in, gsize))) {
            return false;
        }
        ++q8_act_epoch_;
        prefill_q8::quantize_f32_grp(x, n, n_in, n_in, gsize, q8_act_, stream);
        if (!mul_q8_requant_prepared(type1, w1, scale1, n_in, n_out1, y1, n, gsize, stream)) return false;
        return mul_q8_requant_prepared(type2, w2, scale2, n_in, n_out2, y2, n, gsize, stream);
    }

    // Case B: Mixed Q8-TC pair (one Q8_0/q8_planes + one q8_requant). Quantize X once and dispatch both with scales.
    if ((req1 && q8_native2) || (req2 && q8_native1)) {
        const size_t need_act = prefill_q8::act_bytes(n, n_in);
        if (!ensure_q8_act(need_act, stream)) return false;
        if (type1 == kTypeQ8Planes_Id && !find_pretransposed_scale(w1) &&
            !ensure_q8_wscale(prefill_q8::scale_plane_bytes(n_out1, n_in), stream))
            return false;
        if (type2 == kTypeQ8Planes_Id && !find_pretransposed_scale(w2) &&
            !ensure_q8_wscale(prefill_q8::scale_plane_bytes(n_out2, n_in), stream))
            return false;
        const bool req1_tr = req1 && has_transient_ws_tma(w1);
        const bool req2_tr = req2 && has_transient_ws_tma(w2);
        const int req_n_out = req1 ? n_out1 : n_out2;
        const int min_r = std::min(req_n_out, 128);
        if (!(req1_tr || req2_tr) &&
            !can_alloc_q8_req(static_cast<size_t>(min_r) * static_cast<size_t>(n_in),
                              prefill_q8::scale_plane_bytes(min_r, n_in))) {
            return false;
        }
        ++q8_act_epoch_;
        prefill_q8::quantize_f32(x, n, n_in, n_in, q8_act_, stream);
        auto run_q8_native = [&](int ty, const void* w, float sc, int n_out, float* y) -> bool {
            if (ty == kTypeQ8Planes_Id) {
                if (try_mul_q8_planes_sm89_g256(&w, &sc, &n_out, &y, 1, n_in, nullptr, n, stream, nullptr, nullptr,
                                                false)) {
                    return true;
                }
                const uint16_t* sc_t = find_pretransposed_scale(w);
                if (!sc_t) {
                    prefill_q8::transpose_scales(prefill_q8::q8_planes_scales(w, n_out, n_in),
                                                 n_out, n_in, q8_wscale_, stream);
                    sc_t = q8_wscale_;
                }
                return prefill_q8::gemm(static_cast<const int8_t*>(w), sc_t, n_out, n_in,
                                        q8_act_, n, y, n_out, prefill_q8::Epilogue::Store, stream, sc);
            }
            return prefill_q8::gemm_q8_0(w, n_out, n_in, q8_act_, n, y, n_out,
                                         prefill_q8::Epilogue::Store, stream, sc);
        };
        auto run_q8_req = [&](bool has_tr, int ty, const void* w, float sc, int n_out, float* y) -> bool {
            if (has_tr && try_mul_transient_ws_tma_multi(&w, &sc, &n_out, &y, 1, n_in, nullptr, n, stream, nullptr,
                                                         /*prepared_b32_act=*/true)) {
                return true;
            }
            if (has_tr && !can_alloc_q8_req(static_cast<size_t>(min_r) * static_cast<size_t>(n_in),
                                            prefill_q8::scale_plane_bytes(min_r, n_in))) {
                return false;
            }
            return mul_q8_requant_prepared(ty, w, sc, n_in, n_out, y, n, 32, stream);
        };
        if (req1) {
            if (!run_q8_req(req1_tr, type1, w1, scale1, n_out1, y1)) return false;
            return run_q8_native(type2, w2, scale2, n_out2, y2);
        }
        if (!run_q8_req(req2_tr, type2, w2, scale2, n_out2, y2)) return false;
        return run_q8_native(type1, w1, scale1, n_out1, y1);
    }

    if (!blas) return false;

    // Fused W8A8 Q8_0 pair: quantize X once, run both matrices in a single segmented INT8 TC GEMM launch.
    if (type1 == kTypeQ8_0_Id && type2 == kTypeQ8_0_Id && prefill_q8::q8_tc_enabled()) {
        const size_t need_act = prefill_q8::act_bytes(n, n_in);
        if (!ensure_q8_act(need_act, stream)) return false;
        ++q8_act_epoch_;
        prefill_q8::quantize_f32(x, n, n_in, n_in, q8_act_, stream);
        const prefill_q8::Q80Segment segs[2] = {
            {w1, n_out1, y1, n_out1, scale1},
            {w2, n_out2, y2, n_out2, scale2},
        };
        return prefill_q8::gemm_q8_0_segmented(segs, 2, n_in, q8_act_, n, prefill_q8::Epilogue::Store, stream);
    }

    // Case C: Mixed Q8-TC + non-Q8 pair: run each via its optimal path (fallback cleanly if scaled).
    if (type1 == kTypeQ8_0_Id || type2 == kTypeQ8_0_Id ||
        type1 == kTypeQ8Planes_Id || type2 == kTypeQ8Planes_Id || req1 || req2) {
        if (scale1 != 1.0f || scale2 != 1.0f) return false;
        if (req1) {
            const int min_r = std::min(n_out1, 128);
            if (!can_alloc_q8_req(static_cast<size_t>(min_r) * static_cast<size_t>(n_in),
                                  prefill_q8::scale_plane_bytes(min_r, n_in))) {
                return false;
            }
        }
        if (req2) {
            const int min_r = std::min(n_out2, 128);
            if (!can_alloc_q8_req(static_cast<size_t>(min_r) * static_cast<size_t>(n_in),
                                  prefill_q8::scale_plane_bytes(min_r, n_in))) {
                return false;
            }
        }
        if (!mul(blas, type1, w1, n_in, n_out1, x, y1, n, stream)) return false;
        return mul(blas, type2, w2, n_in, n_out2, x, y2, n, stream);
    }

    const size_t need_x = static_cast<size_t>(n) * static_cast<size_t>(n_in) * sizeof(uint16_t);
    if (!ensure_x(need_x, stream)) return false;
    launch_f32_to_bf16(x, x_bf16_, static_cast<size_t>(n) * static_cast<size_t>(n_in), stream);

    if (!mul_prepared(blas, type1, w1, scale1, n_in, n_out1, y1, n, stream)) return false;
    return mul_prepared(blas, type2, w2, scale2, n_in, n_out2, y2, n, stream);
}

bool DenseTc::mul_q8_0_pair(const void* w1, float scale1, int n_out1,
                            const void* w2, float scale2, int n_out2,
                            int n_in, const float* x, float* y1, float* y2, int n, void* stream) {
    if (!sm80_ || !enabled() || !prefill_q8::q8_tc_enabled()) return false;
    if (!w1 || !w2 || !x || !y1 || !y2) return false;
    if (n < 32 || n_in < 64 || (n_in % 32) != 0 || n_out1 <= 0 || n_out2 <= 0) return false;

    const size_t need_act = prefill_q8::act_bytes(n, n_in);
    if (!ensure_q8_act(need_act, stream)) return false;

    ++q8_act_epoch_;
    prefill_q8::quantize_f32(x, n, n_in, n_in, q8_act_, stream);
    const prefill_q8::Q80Segment segs[2] = {
        {w1, n_out1, y1, n_out1, scale1},
        {w2, n_out2, y2, n_out2, scale2},
    };
    return prefill_q8::gemm_q8_0_segmented(segs, 2, n_in, q8_act_, n, prefill_q8::Epilogue::Store, stream);
}

bool DenseTc::mul_f32_tf32(void* blas, const float* w, const float* x, float* y,
                           int n_in, int n_out, int n, void* stream) const noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    defined(CUDART_VERSION) && CUDART_VERSION >= 11000
    if (!sm80_ || !enabled() || !blas || !w || !x || !y ||
        !f32_small_tf32_eligible(n_in, n_out, n_out, n)) {
        return false;
    }
    const cublasHandle_t handle = static_cast<cublasHandle_t>(blas);
    cudaStream_t cur_stream = nullptr;
    if (cublasGetStream(handle, &cur_stream) != CUBLAS_STATUS_SUCCESS) {
        (void) cudaGetLastError();
        return false;
    }
    if (cur_stream != cs(stream)) {
        // Never call cublasSetStream() here: rebinding resets explicit cuBLAS workspaces
        // attached under STRATA_POLY_TRIM_STACK=1. Callers bind `blas` to `stream` ahead of time.
        return false;
    }
    const float one = 1.0f;
    const float zero = 0.0f;
    const cublasStatus_t st = cublasGemmEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        n_out, n, n_in,
        &one,
        w, CUDA_R_32F, n_in,
        x, CUDA_R_32F, n_in,
        &zero,
        y, CUDA_R_32F, n_out,
        CUBLAS_COMPUTE_32F_FAST_TF32, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (st != CUBLAS_STATUS_SUCCESS) {
        (void) cudaGetLastError();
        return false;
    }
    return true;
#else
    (void) blas; (void) w; (void) x; (void) y;
    (void) n_in; (void) n_out; (void) n; (void) stream;
    return false;
#endif
}

namespace qwen4_preload_detail {
void preload_dense_tc_cubins() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(f32_to_bf16_vec4_kernel));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(f32_to_bf16_shgate_kernel));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(bf16_shgate_only_kernel<true>));
#endif
}

bool preload_dense_tc_cublas(void* blas) noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__)
    if (blas == nullptr) return false;
    cublasHandle_t handle = static_cast<cublasHandle_t>(blas);
    cublasPointerMode_t pm = CUBLAS_POINTER_MODE_HOST;
    if (cublasGetPointerMode(handle, &pm) != CUBLAS_STATUS_SUCCESS || pm != CUBLAS_POINTER_MODE_HOST) {
        return false;
    }
    cudaStream_t st = nullptr;
    if (cublasGetStream(handle, &st) != CUBLAS_STATUS_SUCCESS) {
        return false;
    }
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        return false;
    }
    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess || free_b <= (size_t(128) << 20)) {
        return false;
    }
    constexpr int kM = 16, kN = 16, kK = 2048;
    constexpr size_t kABytes = static_cast<size_t>(kM) * kK * sizeof(uint16_t);
    constexpr size_t kBBytes = static_cast<size_t>(kN) * kK * sizeof(uint16_t);
    constexpr size_t kCBytes = static_cast<size_t>(kM) * kN * sizeof(float);
    constexpr size_t kTotalBytes = kABytes + kBBytes + kCBytes;
    bool warmed = false;
    void* scratch = nullptr;
    if (cudaMalloc(&scratch, kTotalBytes) == cudaSuccess && scratch != nullptr) {
        if (cudaMemsetAsync(scratch, 0, kTotalBytes, st) == cudaSuccess) {
            const void* a = scratch;
            const void* b = static_cast<const uint8_t*>(scratch) + kABytes;
            void* c = static_cast<uint8_t*>(scratch) + kABytes + kBBytes;
            const float alpha = 1.0f, beta = 0.0f;
            const cublasStatus_t s1 = cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, kM, kN, kK, &alpha, a, CUDA_R_16BF, kK, b, CUDA_R_16BF, kK, &beta,
                c, CUDA_R_32F, kM, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            const cublasStatus_t s2 = cublasGemmEx(
                handle, CUBLAS_OP_T, CUBLAS_OP_N, 1, kN, kK, &alpha, a, CUDA_R_16BF, kK, b, CUDA_R_16BF, kK, &beta,
                c, CUDA_R_32F, 1, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
            warmed = (s1 == CUBLAS_STATUS_SUCCESS && s2 == CUBLAS_STATUS_SUCCESS &&
                      cudaStreamSynchronize(st) == cudaSuccess);
        }
        (void) cudaFree(scratch);
    }
    return warmed;
#else
    (void) blas;
    return false;
#endif
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly
