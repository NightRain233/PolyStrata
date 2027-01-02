// tools/vision/own/vit_gpu.cu - see vit_gpu.h.  One source for CUDA and HIP (STRATA_VIT_HIP maps the few runtime / BLAS names).
#include "vit_gpu.h"
#include "vit_f16.h"

#include <algorithm>
#include <cfloat>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>

#if defined(STRATA_VIT_HIP)
#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>
#include <hipblas/hipblas.h>
#if defined(STRATA_VIT_HIPBLASLT)
// hipBLASLt for the matrix products (STRATA_VIT_LT / STRATA_VIT_LT_ATT, off by default): on gfx1151 the package's rocBLAS carries only its generic
// fallback kernels, and the products took 1.7 to 3.0 times mtmd-HIP's whole picture (RESULTS-OWN-3V.md 12.14, section 14)
#include <hipblaslt/hipblaslt.h>
#include <hipblaslt/hipblaslt-ext.hpp>
#include <map>
#include <tuple>
#endif
#define cudaError_t hipError_t
#define cudaSuccess hipSuccess
#define cudaGetErrorString hipGetErrorString
#define cudaGetDeviceCount hipGetDeviceCount
#define cudaSetDevice hipSetDevice
#define cudaMalloc hipMalloc
#define cudaFree hipFree
#define cudaHostAlloc hipHostMalloc
#define cudaFreeHost hipHostFree
#define cudaHostAllocDefault hipHostMallocDefault
#define cudaMemcpy hipMemcpy
#define cudaMemcpyHostToDevice hipMemcpyHostToDevice
#define cudaMemcpyDeviceToHost hipMemcpyDeviceToHost
#define cudaMemset hipMemset
#define cudaGetLastError hipGetLastError
#define cudaDeviceSynchronize hipDeviceSynchronize
#define cudaMemGetInfo hipMemGetInfo
#define cudaDataType_t hipDataType
#define cublasHandle_t hipblasHandle_t
#define cublasCreate hipblasCreate
#define cublasDestroy hipblasDestroy
#define cublasStatus_t hipblasStatus_t
#define CUBLAS_STATUS_SUCCESS HIPBLAS_STATUS_SUCCESS
#define CUBLAS_OP_T HIPBLAS_OP_T
#define CUBLAS_OP_N HIPBLAS_OP_N
#define CUDA_R_32F HIP_R_32F
#define CUDA_R_16F HIP_R_16F
#define CUDA_R_16BF HIP_R_16BF
#define VIT_COMPUTE_32F HIPBLAS_COMPUTE_32F
#define VIT_GEMM_DEFAULT HIPBLAS_GEMM_DEFAULT
#define cublasGemmEx hipblasGemmEx
#define cublasGemmStridedBatchedEx hipblasGemmStridedBatchedEx
#define VIT_SHFL_XOR(v, m) __shfl_xor((v), (m))
#else
#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <mma.h>
#if defined(_WIN32)
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#ifdef pascal
#undef pascal
#endif
#endif
#define VIT_COMPUTE_32F CUBLAS_COMPUTE_32F
#define VIT_GEMM_DEFAULT CUBLAS_GEMM_DEFAULT
#define VIT_SHFL_XOR(v, m) __shfl_xor_sync(0xffffffffu, (v), (m))
#endif

namespace strata_vit {

namespace {

// the 16-bit kind a GEMM's input takes (its weight's).  K_BH: a BF16 matrix held as F16 (every BF16 value of the weights' and activations' range is an F16 value;
// the activations are rounded to BF16 first, so the products see the BF16 values): STRATA_VIT_BF16_AS_F16=1 (gfx1151's default until 0.2.16).
// K_HF: a BF16 matrix held as F16 with the activations written as F16 directly (clamped to +-65,504), the default for BF16 matrices on every card: BF16's 7-bit
// mantissa on the inputs of the 27 blocks' products left 50 picture tokens of 12,308 under cosine 0.99 against the float32 reference on the CUDA reader,
// 10 bits (F16) none in a CPU emulation (RESULTS-OWN-B18.md BLOCKS 16-18).  A matrix with a weight beyond F16's range stays K_BF16.
enum Kind { K_F32 = 0, K_F16 = 1, K_BF16 = 2, K_BH = 3, K_HF = 4 };

struct DevW {            // a weight matrix [rows = out][cols = in] on the device
    void* p = nullptr;
    Kind kind = K_BF16;
    int rows = 0, cols = 0;
    bool is_q8 = false;  // #6470: stored as raw Q8_0 blocks (34 bytes per 32 weights), dequantized into d_q8_f16 before GEMM
};

struct DevLayer {
    float *ln1_w = nullptr, *ln1_b = nullptr, *ln2_w = nullptr, *ln2_b = nullptr, *qkv_b = nullptr, *o_b = nullptr, *up_b = nullptr, *down_b = nullptr;
    DevW qkv, o, up, down;
};

__device__ __forceinline__ uint16_t f_to_bf16(float f) {          // round to nearest even
    uint32_t u = __float_as_uint(f);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);   // NaN stays NaN
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}
__device__ __forceinline__ uint16_t f_to_f16bits(float f) { return __half_as_ushort(__float2half_rn(f)); }

__device__ __forceinline__ void store_kind(void* out, size_t i, float v, int kind) {
    if (kind == K_F32) ((float*) out)[i] = v;
    else if (kind == K_F16) ((uint16_t*) out)[i] = f_to_f16bits(v);
    else if (kind == K_BH) ((uint16_t*) out)[i] = f_to_f16bits(__uint_as_float((uint32_t) f_to_bf16(v) << 16));
    else if (kind == K_HF) ((uint16_t*) out)[i] = f_to_f16bits(f16_clamp(v));
    else ((uint16_t*) out)[i] = f_to_bf16(v);
}


// block-wide sum of one float per thread (blockDim.x a multiple of the warp size, at most 1024)
__device__ float block_sum(float v) {
    __shared__ float red[32];
    const int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize;
    for (int o = warpSize / 2; o > 0; o >>= 1) v += VIT_SHFL_XOR(v, o);
    __syncthreads();
    if (lane == 0) red[wid] = v;
    __syncthreads();
    const int nw = (blockDim.x + warpSize - 1) / warpSize;
    v = lane < nw ? red[lane] : 0.0f;
    for (int o = warpSize / 2; o > 0; o >>= 1) v += VIT_SHFL_XOR(v, o);
    return v;
}


// x[t] += patch bias + the position table resized (bilinear, align corners: ggml's maths, in float) to the token's grid position
__global__ void k_patch_post(float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ pos, int G, int pw, int ph, int nbx, int D) {
    const int t = blockIdx.x, b = t / 4, r = t % 4;
    const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
    float sfx = (float) pw / G, sfy = (float) ph / G;
    if (pw > 1 && G > 1) sfx = (float) (pw - 1) / (G - 1);
    if (ph > 1 && G > 1) sfy = (float) (ph - 1) / (G - 1);
    const float fy = (float) ty / sfy, fx = (float) tx / sfx;
    int y0 = (int) floorf(fy), x0 = (int) floorf(fx), y1 = y0 + 1, x1 = x0 + 1;
    y0 = max(0, min(y0, G - 1)); y1 = max(0, min(y1, G - 1));
    x0 = max(0, min(x0, G - 1)); x1 = max(0, min(x1, G - 1));
    const float dy = fmaxf(0.0f, fminf(fy - (float) y0, 1.0f)), dx = fmaxf(0.0f, fminf(fx - (float) x0, 1.0f));
    const float* a = pos + ((size_t) y0 * G + x0) * D;
    const float* bb = pos + ((size_t) y0 * G + x1) * D;
    const float* c = pos + ((size_t) y1 * G + x0) * D;
    const float* d = pos + ((size_t) y1 * G + x1) * D;
    float* xr = x + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        xr[i] += bias[i] + (a[i] * (1 - dx) * (1 - dy) + bb[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy);
}

// out = LayerNorm(x) * w + b, into `kind` (vectorized float4 single-pass register cache with compile-time unroll to avoid stack spill)
__global__ void k_layernorm(const float* __restrict__ x, const float* __restrict__ w, const float* __restrict__ b, float eps, int D, void* out, int kind) {
    const float* xr = x + (size_t) blockIdx.x * D;
    const size_t base = (size_t) blockIdx.x * D;
    constexpr int kMaxReg = 6;
    const int D4 = D >> 2;
    if ((D & 3) == 0 && D4 <= (int) blockDim.x * kMaxReg) {
        float4 reg[kMaxReg];
        const float4* xr4 = (const float4*) xr;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const int i = (int) threadIdx.x + k * (int) blockDim.x;
            if (i < D4) {
                const float4 v = xr4[i];
                reg[k] = v;
                s += v.x + v.y + v.z + v.w;
            }
        }
        const float mean = block_sum(s) / (float) D;
        float vv = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const int i = (int) threadIdx.x + k * (int) blockDim.x;
            if (i < D4) {
                const float d0 = reg[k].x - mean, d1 = reg[k].y - mean, d2 = reg[k].z - mean, d3 = reg[k].w - mean;
                vv += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        }
        const float scale = rsqrtf(block_sum(vv) / (float) D + eps);
        const float4* w4 = (const float4*) w;
        const float4* b4 = (const float4*) b;
#pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const int i = (int) threadIdx.x + k * (int) blockDim.x;
            if (i < D4) {
                const float4 v = reg[k], ww = w4[i], bb = b4[i];
                const size_t o = base + (size_t) i * 4;
                store_kind(out, o + 0, (v.x - mean) * scale * ww.x + bb.x, kind);
                store_kind(out, o + 1, (v.y - mean) * scale * ww.y + bb.y, kind);
                store_kind(out, o + 2, (v.z - mean) * scale * ww.z + bb.z, kind);
                store_kind(out, o + 3, (v.w - mean) * scale * ww.w + bb.w, kind);
            }
        }
        return;
    }
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i];
    const float mean = block_sum(s) / (float) D;
    float v = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float d = xr[i] - mean; v += d * d; }
    const float scale = rsqrtf(block_sum(v) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) store_kind(out, base + i, (xr[i] - mean) * scale * w[i] + b[i], kind);
}

// Fused x[r] += y[r] + rbias; out[r] = LayerNorm(x[r]) * w + b (into `kind`).
__global__ void k_res_layernorm(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ rbias,
                                const float* __restrict__ w, const float* __restrict__ b, float eps, int D, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * D;
    float* xr = x + base;
    const float* yr = y + base;
    constexpr int kMaxReg = 6;
    const int D4 = D >> 2;
    if ((D & 3) == 0 && D4 <= (int) blockDim.x * kMaxReg) {
        float4 reg[kMaxReg];
        float4* xr4 = (float4*) xr;
        const float4* yr4 = (const float4*) yr;
        const float4* rb4 = (const float4*) rbias;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const int i = (int) threadIdx.x + k * (int) blockDim.x;
            if (i < D4) {
                float4 v = xr4[i];
                const float4 yv = yr4[i], rb = rb4[i];
                v.x += yv.x + rb.x;
                v.y += yv.y + rb.y;
                v.z += yv.z + rb.z;
                v.w += yv.w + rb.w;
                xr4[i] = v;
                reg[k] = v;
                s += v.x + v.y + v.z + v.w;
            }
        }
        const float mean = block_sum(s) / (float) D;
        float vv = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const int i = (int) threadIdx.x + k * (int) blockDim.x;
            if (i < D4) {
                const float d0 = reg[k].x - mean, d1 = reg[k].y - mean, d2 = reg[k].z - mean, d3 = reg[k].w - mean;
                vv += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        }
        const float scale = rsqrtf(block_sum(vv) / (float) D + eps);
        const float4* w4 = (const float4*) w;
        const float4* b4 = (const float4*) b;
#pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const int i = (int) threadIdx.x + k * (int) blockDim.x;
            if (i < D4) {
                const float4 v = reg[k], ww = w4[i], bb = b4[i];
                const size_t o = base + (size_t) i * 4;
                store_kind(out, o + 0, (v.x - mean) * scale * ww.x + bb.x, kind);
                store_kind(out, o + 1, (v.y - mean) * scale * ww.y + bb.y, kind);
                store_kind(out, o + 2, (v.z - mean) * scale * ww.z + bb.z, kind);
                store_kind(out, o + 3, (v.w - mean) * scale * ww.w + bb.w, kind);
            }
        }
        return;
    }
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i] + (yr[i] + rbias[i]);
        xr[i] = v;
        s += v;
    }
    const float mean = block_sum(s) / (float) D;
    float vv = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float d = xr[i] - mean; vv += d * d; }
    const float scale = rsqrtf(block_sum(vv) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) store_kind(out, base + i, (xr[i] - mean) * scale * w[i] + b[i], kind);
}

// Fused x[r] += (y[r] + rbias) * ls; out[r] = LayerNorm(x[r]) * w + b (into `kind`).
__global__ void k_ls_res_layernorm(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ rbias,
                                   const float* __restrict__ ls, const float* __restrict__ w, const float* __restrict__ b,
                                   float eps, int D, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * D;
    float* xr = x + base;
    const float* yr = y + base;
    constexpr int kMaxReg = 6;
    const int D4 = D >> 2;
    if ((D & 3) == 0 && D4 <= (int) blockDim.x * kMaxReg) {
        float4 reg[kMaxReg];
        float4* xr4 = (float4*) xr;
        const float4* yr4 = (const float4*) yr;
        const float4* rb4 = (const float4*) rbias;
        const float4* ls4 = (const float4*) ls;
        float s = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const int i = (int) threadIdx.x + k * (int) blockDim.x;
            if (i < D4) {
                float4 v = xr4[i];
                const float4 yv = yr4[i], rb = rb4[i], lsv = ls4[i];
                v.x += (yv.x + rb.x) * lsv.x;
                v.y += (yv.y + rb.y) * lsv.y;
                v.z += (yv.z + rb.z) * lsv.z;
                v.w += (yv.w + rb.w) * lsv.w;
                xr4[i] = v;
                reg[k] = v;
                s += v.x + v.y + v.z + v.w;
            }
        }
        const float mean = block_sum(s) / (float) D;
        float vv = 0.0f;
#pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const int i = (int) threadIdx.x + k * (int) blockDim.x;
            if (i < D4) {
                const float d0 = reg[k].x - mean, d1 = reg[k].y - mean, d2 = reg[k].z - mean, d3 = reg[k].w - mean;
                vv += d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3;
            }
        }
        const float scale = rsqrtf(block_sum(vv) / (float) D + eps);
        const float4* w4 = (const float4*) w;
        const float4* b4 = (const float4*) b;
#pragma unroll
        for (int k = 0; k < kMaxReg; ++k) {
            const int i = (int) threadIdx.x + k * (int) blockDim.x;
            if (i < D4) {
                const float4 v = reg[k], ww = w4[i], bb = b4[i];
                const size_t o = base + (size_t) i * 4;
                store_kind(out, o + 0, (v.x - mean) * scale * ww.x + bb.x, kind);
                store_kind(out, o + 1, (v.y - mean) * scale * ww.y + bb.y, kind);
                store_kind(out, o + 2, (v.z - mean) * scale * ww.z + bb.z, kind);
                store_kind(out, o + 3, (v.w - mean) * scale * ww.w + bb.w, kind);
            }
        }
        return;
    }
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = xr[i] + (yr[i] + rbias[i]) * ls[i];
        xr[i] = v;
        s += v;
    }
    const float mean = block_sum(s) / (float) D;
    float vv = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { const float d = xr[i] - mean; vv += d * d; }
    const float scale = rsqrtf(block_sum(vv) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) store_kind(out, base + i, (xr[i] - mean) * scale * w[i] + b[i], kind);
}

// y [rows][3D] (the fused qkv product of the tokens row0 ..) + bias -> q, k (rotary applied), v, each [N][D] in F16 (as ggml's flash attention holds
// them).  Pair j of a head is (j, j + hd/2); j < hd/4 turns with the token's row, the others with its column.
__global__ void k_qkv_rope(const float* __restrict__ y, const float* __restrict__ bias, int row0, int nbx, int heads, int hd, float theta_scale, float qscale,
                           uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2, quarter = hd / 4;
    const int b = t / 4, r = t % 4;
    const int ty = 2 * (b / nbx) + r / 2, tx = 2 * (b % nbx) + r % 2;
    __shared__ float sc_cs[64], sc_sn[64];
    if (half <= 64) {
        for (int j = threadIdx.x; j < half; j += blockDim.x) {
            const float freq = powf(theta_scale, (float) (j % quarter));
            float sn, cs;
            sincosf((float) (j < quarter ? ty : tx) * freq, &sn, &cs);
            sc_cs[j] = cs;
            sc_sn[j] = sn;
        }
        __syncthreads();
    }
    const float* yr = y + (size_t) blockIdx.x * 3 * D;
    for (int i = threadIdx.x; i < 2 * heads * half; i += blockDim.x) {
        const int part = i / (heads * half), rem = i % (heads * half), h = rem / half, j = rem % half;
        const int base = part * D + h * hd;
        const float a = yr[base + j] + bias[base + j], c = yr[base + j + half] + bias[base + j + half];
        float sn, cs;
        if (half <= 64) {
            cs = sc_cs[j];
            sn = sc_sn[j];
        } else {
            const float freq = powf(theta_scale, (float) (j % quarter));
            sincosf((float) (j < quarter ? ty : tx) * freq, &sn, &cs);
        }
        uint16_t* dst = (part == 0 ? q : k) + (size_t) t * D + h * hd;
        const float sc = part == 0 ? qscale : 1.0f;        // the attention's 1/sqrt(head size) goes into q: the scores are then smaller, and an F16 score keeps more digits
        dst[j] = f_to_f16bits((a * cs - c * sn) * sc);
        dst[j + half] = f_to_f16bits((a * sn + c * cs) * sc);
    }
    for (int e = threadIdx.x; e < D; e += blockDim.x) v[(size_t) t * D + e] = f_to_f16bits(yr[2 * D + e] + bias[2 * D + e]);
}

// In place: a row of n F16 scores (the scale is already in q) becomes the row of probabilities, F16.  One block (256 threads) per row; the row is held in
// registers (at most 256 * kSoftmaxPer = 16,384 scores), read once and written once.
constexpr int kSoftmaxThreads = 256, kSoftmaxPer = 64;
// T threads and PER scores per thread (T * PER >= n): a short row (a small picture) gets a small block and a short loop, as the long loop with its
// predicated steps cost a 93-token picture 9 of its 26 ms
template <int T, int PER>
__global__ void __launch_bounds__(T) k_softmax_rows(uint16_t* __restrict__ S, int n, int ld) {
    uint16_t* s = S + (size_t) blockIdx.x * ld;
    __shared__ float red[32];
    const int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize, nw = (blockDim.x + warpSize - 1) / warpSize;
    float v[PER];
    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        v[k] = j < n ? __half2float(__ushort_as_half(s[j])) : -FLT_MAX;
        m = fmaxf(m, v[k]);
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = lane < nw ? red[lane] : -FLT_MAX;
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        v[k] = j < n ? expf(v[k] - m) : 0.0f;
        sum += v[k];
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    sum = lane < nw ? red[lane] : 0.0f;
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        if (j < n) s[j] = f_to_f16bits(v[k] * inv);
    }
}

// launches the short-row kernel with the smallest block and loop that hold n scores (n <= 256 * 64)
static void softmax_rows(uint16_t* S, int n, int ld, int rows) {
    if (n <= 128) k_softmax_rows<64, 2><<<rows, 64>>>(S, n, ld);
    else if (n <= 512) k_softmax_rows<64, 8><<<rows, 64>>>(S, n, ld);
    else if (n <= 1024) k_softmax_rows<128, 8><<<rows, 128>>>(S, n, ld);
    else if (n <= 4096) k_softmax_rows<256, 16><<<rows, 256>>>(S, n, ld);
    else k_softmax_rows<256, 64><<<rows, 256>>>(S, n, ld);
}

// k_softmax_rows for float32 scores (a row ld floats apart): the probabilities go out as F16 over the start of the row's own bytes (F16 row r at element
// 2 * ld * r), which the block has read whole before it writes.  For a tower whose scores have no 1/sqrt(head size) in them (Gemma 4): an F16 score
// keeps 11 bits of a value in the tens, too few for the exponent.
template <int T, int PER>
__global__ void __launch_bounds__(T) k_softmax_rows_f32(float* __restrict__ S, int n, int ld) {
    const float* s = S + (size_t) blockIdx.x * ld;
    uint16_t* p = (uint16_t*) (S + (size_t) blockIdx.x * ld);
    __shared__ float red[32];
    const int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize, nw = (blockDim.x + warpSize - 1) / warpSize;
    float v[PER];
    float m = -FLT_MAX;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        v[k] = j < n ? s[j] : -FLT_MAX;
        m = fmaxf(m, v[k]);
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = lane < nw ? red[lane] : -FLT_MAX;
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    __syncthreads();
    float sum = 0.0f;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        v[k] = j < n ? expf(v[k] - m) : 0.0f;
        sum += v[k];
    }
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    sum = lane < nw ? red[lane] : 0.0f;
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    const float inv = 1.0f / sum;
#pragma unroll
    for (int k = 0; k < PER; ++k) {
        const int j = threadIdx.x + k * T;
        if (j < n) p[j] = f_to_f16bits(v[k] * inv);
    }
}

static void softmax_rows_f32(float* S, int n, int ld, int rows) {
    if (n <= 128) k_softmax_rows_f32<64, 2><<<rows, 64>>>(S, n, ld);
    else if (n <= 512) k_softmax_rows_f32<64, 8><<<rows, 64>>>(S, n, ld);
    else if (n <= 1024) k_softmax_rows_f32<128, 8><<<rows, 128>>>(S, n, ld);
    else if (n <= 4096) k_softmax_rows_f32<256, 16><<<rows, 256>>>(S, n, ld);
    else k_softmax_rows_f32<256, 64><<<rows, 256>>>(S, n, ld);
}

#if !defined(STRATA_VIT_HIP)
// Fused attention on the tensor cores (WMMA, compute capability 7.0 and newer): a block is kFaBQ queries of one head, four warps of 16, and walks the
// keys BK at a time.  The scores stay in float32 accumulators and go through an online softmax (running max and sum per query row, in base 2 with
// log2(e) folded into the scores); the probabilities are F16 for the product with v, the context sums float32, as ggml's flash attention keeps them.  No
// score matrix is written, so a picture's attention costs no memory traffic of N^2.  q, k, v [N][D] F16 (a head is hd columns of a row, hd a multiple of
// 8, read 16 bytes at a time), out [N][D] float32.  In shared memory a head is zero-padded to HDP (a multiple of 16) and a row to HDP + 8 values, so the
// fragments' rows fall on other banks (the gfx11 kernel's layout).  The scale is in q already (or 1, Gemma 4).  BK 64 where the card's shared memory
// holds it, else 32 (Turing).
constexpr int kFaBQ = 64, kFaWarps = 4;
constexpr float kFaLog2e = 1.4426950408889634f;

template <int HDP, int BK>
constexpr size_t fa_wmma_smem() {
    return (size_t) (kFaBQ + 2 * BK) * (HDP + 8) * 2 + (size_t) kFaWarps * 16 * (HDP + BK + 3) * 4;
}

template <int HDP, int BK>
__global__ void __launch_bounds__(32 * kFaWarps) k_attn_fa_wmma(const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
                                                                 float* __restrict__ out, int N, int D, int hd) {
#if __CUDA_ARCH__ >= 700
    namespace wm = nvcuda::wmma;
    constexpr int HDS = HDP + 8;               // a row in shared memory
    constexpr int PIECES = HDS / 8;            // its 16-byte pieces
    extern __shared__ __align__(32) unsigned char fa_sm[];
    __half* Qs = (__half*) fa_sm;              // [kFaBQ][HDS]
    __half* Ks = Qs + kFaBQ * HDS;             // [BK][HDS]
    __half* Vs = Ks + BK * HDS;                // [BK][HDS]
    float* f = (float*) (Vs + BK * HDS);
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, h = blockIdx.y, q0 = blockIdx.x * kFaBQ, vec = hd / 8;
    float* O = f + warp * 16 * HDP;                                  // this warp's 16 context rows
    float* S = f + kFaWarps * 16 * HDP + warp * 16 * BK;             // its scores, then its probabilities (F16) over them
    float* m = f + kFaWarps * 16 * (HDP + BK) + warp * 48;           // running max (base 2), sum, rescale of its rows
    float* l = m + 16;
    float* al = m + 32;
    __half* P = (__half*) S;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    for (int i = threadIdx.x; i < kFaBQ * PIECES; i += blockDim.x) {
        const int r = i / PIECES, c = i % PIECES;
        *(uint4*) (Qs + r * HDS + c * 8) = c < vec && q0 + r < N ? *(const uint4*) (q + (size_t) (q0 + r) * D + (size_t) h * hd + c * 8) : zero4;
    }
    for (int i = threadIdx.x; i < BK * PIECES; i += blockDim.x) {   // the padding of the key and value rows: zero for the whole kernel
        const int r = i / PIECES, c = i % PIECES;
        if (c >= vec) {
            *(uint4*) (Ks + r * HDS + c * 8) = zero4;
            *(uint4*) (Vs + r * HDS + c * 8) = zero4;
        }
    }
    for (int i = lane; i < 16 * HDP; i += 32) O[i] = 0.0f;
    if (lane < 16) { m[lane] = -FLT_MAX; l[lane] = 0.0f; }
    __syncthreads();
    wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> qa[HDP / 16];
#pragma unroll
    for (int kk = 0; kk < HDP / 16; ++kk) wm::load_matrix_sync(qa[kk], Qs + warp * 16 * HDS + kk * 16, HDS);
    for (int k0 = 0; k0 < N; k0 += BK) {
        __syncthreads();      // every warp is done with the tile before
        for (int i = threadIdx.x; i < BK * vec; i += blockDim.x) {
            const int r = i / vec, c = i % vec;
            uint4 kx = zero4, vx = zero4;
            if (k0 + r < N) {
                const size_t at = (size_t) (k0 + r) * D + (size_t) h * hd + c * 8;
                kx = *(const uint4*) (k + at);
                vx = *(const uint4*) (v + at);
            }
            *(uint4*) (Ks + r * HDS + c * 8) = kx;
            *(uint4*) (Vs + r * HDS + c * 8) = vx;
        }
        __syncthreads();
#pragma unroll
        for (int j = 0; j < BK / 16; ++j) {   // S = Q K^T, 16 keys at a time
            wm::fragment<wm::accumulator, 16, 16, 16, float> c;
            wm::fill_fragment(c, 0.0f);
#pragma unroll
            for (int kk = 0; kk < HDP / 16; ++kk) {
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::col_major> kb;
                wm::load_matrix_sync(kb, Ks + j * 16 * HDS + kk * 16, HDS);
                wm::mma_sync(c, qa[kk], kb, c);
            }
            wm::store_matrix_sync(S + j * 16, c, BK, wm::mem_row_major);
        }
        __syncwarp();
        {   // the online softmax: lane -> row lane / 2, half of its BK scores
            constexpr int HALF = BK / 2;
            const int r = lane / 2, c0 = (lane % 2) * HALF;
            float sv[HALF];
            float mx = -FLT_MAX;
#pragma unroll
            for (int c = 0; c < HALF; ++c) {
                sv[c] = k0 + c0 + c < N ? S[r * BK + c0 + c] * kFaLog2e : -FLT_MAX;
                mx = fmaxf(mx, sv[c]);
            }
            mx = fmaxf(mx, VIT_SHFL_XOR(mx, 1));
            const float mo = m[r], mn = fmaxf(mo, mx), a = exp2f(mo - mn);
            float sum = 0.0f;
#pragma unroll
            for (int c = 0; c < HALF; ++c) {
                sv[c] = k0 + c0 + c < N ? exp2f(sv[c] - mn) : 0.0f;
                sum += sv[c];
            }
            sum += VIT_SHFL_XOR(sum, 1);
            __syncwarp();     // every lane has read its scores before the probabilities go over them
#pragma unroll
            for (int c = 0; c < HALF; ++c) P[r * BK + c0 + c] = __float2half(sv[c]);
            if (lane % 2 == 0) {
                m[r] = mn;
                l[r] = l[r] * a + sum;
                al[r] = a;
            }
        }
        __syncwarp();
        for (int i = lane; i < 16 * HDP; i += 32) O[i] *= al[i / HDP];
        __syncwarp();
#pragma unroll
        for (int j = 0; j < HDP / 16; ++j) {      // O += P V
            wm::fragment<wm::accumulator, 16, 16, 16, float> c;
            wm::load_matrix_sync(c, O + j * 16, HDP, wm::mem_row_major);
#pragma unroll
            for (int kk = 0; kk < BK / 16; ++kk) {
                wm::fragment<wm::matrix_a, 16, 16, 16, __half, wm::row_major> pa;
                wm::fragment<wm::matrix_b, 16, 16, 16, __half, wm::row_major> vb;
                wm::load_matrix_sync(pa, P + kk * 16, BK);
                wm::load_matrix_sync(vb, Vs + kk * 16 * HDS + j * 16, HDS);
                wm::mma_sync(c, pa, vb, c);
            }
            wm::store_matrix_sync(O + j * 16, c, HDP, wm::mem_row_major);
        }
        __syncwarp();
    }
    for (int i = lane; i < 16 * hd; i += 32) {
        const int r = i / hd, d = i % hd, t = q0 + warp * 16 + r;
        if (t < N) out[(size_t) t * D + (size_t) h * hd + d] = O[r * HDP + d] / l[r];
    }
#endif
}

// the key tile the card's shared memory holds for a head of HDP (64, else 32; 0: neither), set up for launches
template <int HDP>
int fa_wmma_pick(int optin) {
    const char* e = std::getenv("STRATA_VIT_FA_BK");   // 32: the smaller tile where the larger fits too (a diagnostic)
    if (!(e && std::atoi(e) == 32) && fa_wmma_smem<HDP, 64>() <= (size_t) optin &&
        cudaFuncSetAttribute(k_attn_fa_wmma<HDP, 64>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) fa_wmma_smem<HDP, 64>()) == cudaSuccess)
        return 64;
    if (fa_wmma_smem<HDP, 32>() <= (size_t) optin &&
        cudaFuncSetAttribute(k_attn_fa_wmma<HDP, 32>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) fa_wmma_smem<HDP, 32>()) == cudaSuccess)
        return 32;
    return 0;
}

template <int HDP>
void fa_wmma_launch(int bk, dim3 grid, const __half* q, const __half* k, const __half* v, float* out, int N, int D, int hd) {
    if (bk == 64) k_attn_fa_wmma<HDP, 64><<<grid, 32 * kFaWarps, fa_wmma_smem<HDP, 64>()>>>(q, k, v, out, N, D, hd);
    else k_attn_fa_wmma<HDP, 32><<<grid, 32 * kFaWarps, fa_wmma_smem<HDP, 32>()>>>(q, k, v, out, N, D, hd);
}

// The same attention for compute capability 8.0 and newer with mma.sync (m16n8k16, F16 in, float32 sums) and every running value in registers: a
// warp's scores, its 16 context rows and its softmax state never go through shared memory, and the scores' accumulators are the probabilities' A
// operand as they are (the C layout of two neighbouring 8-key tiles is the A layout of one 16-key step).  Same numbers as k_attn_fa_wmma: float32
// scores and sums, F16 probabilities.  Shared memory is a 64-key tile of k and one of v (the query tile goes through the k buffer first), rows of
// HDP + 8 values, under the 48 KiB every card gives without asking.
__device__ __forceinline__ void fa_ldsm_x4(uint32_t (&r)[4], const void* p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void fa_ldsm_x2(uint32_t (&r)[2], const void* p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void fa_ldsm_x4_t(uint32_t (&r)[4], const void* p) {
    const uint32_t a = (uint32_t) __cvta_generic_to_shared(p);
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n" : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3]) : "r"(a));
}
__device__ __forceinline__ void fa_mma(float (&c)[4], const uint32_t (&a)[4], uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ uint32_t fa_pack(float x, float y) {
    const __half2 h = __floats2half2_rn(x, y);
    return *(const uint32_t*) &h;
}

__device__ __forceinline__ void fa_cp_async16(void* smem_dst, const void* gmem_src, int cp_bytes) {
    const uint32_t addr = (uint32_t) __cvta_generic_to_shared(smem_dst);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" :: "r"(addr), "l"(gmem_src), "r"(cp_bytes));
}

constexpr int kFaMmaBK = 64;

template <int HDP>
constexpr size_t fa_mma_smem() {
    // Double-buffer Ks and Vs when HDP <= 80 (44 KiB <= 48 KiB default SMEM); single-buffer for HDP > 80.
    return (size_t) (HDP <= 80 ? 4 : 2) * kFaMmaBK * (HDP + 8) * 2;
}

template <int HDP>
__global__ void __launch_bounds__(32 * kFaWarps) k_attn_fa_mma(const __half* __restrict__ q, const __half* __restrict__ k, const __half* __restrict__ v,
                                                                float* __restrict__ out, int N, int D, int hd) {
#if __CUDA_ARCH__ >= 800
    constexpr int BK = kFaMmaBK, HDS = HDP + 8, PIECES = HDS / 8, KS = HDP / 16, NT = HDP / 8;
    constexpr bool kDbl = (HDP <= 80);
    static_assert(kFaBQ == BK, "the query tile goes through the key buffer");
    extern __shared__ __align__(16) unsigned char fa_sm[];
    __half* Ks0 = (__half*) fa_sm;              // [BK][HDS] (also used for Q staging)
    __half* Vs0 = Ks0 + BK * HDS;               // [BK][HDS]
    __half* Ks1 = kDbl ? (Vs0 + BK * HDS) : Ks0;
    __half* Vs1 = kDbl ? (Ks1 + BK * HDS) : Vs0;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t4 = lane % 4, h = blockIdx.y, q0 = blockIdx.x * kFaBQ, vec = hd / 8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    // the padding columns are zero here for q and stay zero for k and v: the tiles below only write the first vec pieces of a row
    for (int i = threadIdx.x; i < BK * PIECES; i += blockDim.x) {
        const int r = i / PIECES, c = i % PIECES;
        *(uint4*) (Ks0 + r * HDS + c * 8) = c < vec && q0 + r < N ? *(const uint4*) (q + (size_t) (q0 + r) * D + (size_t) h * hd + c * 8) : zero4;
        if (c >= vec) {
            *(uint4*) (Vs0 + r * HDS + c * 8) = zero4;
            if (kDbl) {
                *(uint4*) (Ks1 + r * HDS + c * 8) = zero4;
                *(uint4*) (Vs1 + r * HDS + c * 8) = zero4;
            }
        }
    }
    __syncthreads();
    uint32_t qf[KS][4];
#pragma unroll
    for (int kk = 0; kk < KS; ++kk)
        fa_ldsm_x4(qf[kk], Ks0 + (warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * HDS + kk * 16 + (lane >> 4) * 8);
    float o[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m1 = -FLT_MAX, m2 = -FLT_MAX, l1 = 0.0f, l2 = 0.0f;   // rows g and g + 8 of the warp: running max (base 2), sum

    auto issue_tile = [&](int k0, __half* Kdst, __half* Vdst) {
        for (int i = threadIdx.x; i < BK * vec; i += blockDim.x) {
            const int r = i / vec, c = i % vec;
            const bool valid = k0 + r < N;
            const size_t at = valid ? (size_t) (k0 + r) * D + (size_t) h * hd + c * 8 : 0;
            fa_cp_async16(Kdst + r * HDS + c * 8, k + at, valid ? 16 : 0);
            fa_cp_async16(Vdst + r * HDS + c * 8, v + at, valid ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    if (kDbl) {
        __syncthreads();      // wait for all warps to finish fa_ldsm_x4 on Ks0
        if (N > 0) {
            issue_tile(0, Ks0, Vs0);
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }
    }
    for (int k0 = 0, step = 0; k0 < N; k0 += BK, ++step) {
        __half* Kcur = (kDbl && (step & 1)) ? Ks1 : Ks0;
        __half* Vcur = (kDbl && (step & 1)) ? Vs1 : Vs0;
        if (kDbl) {
            if (k0 + BK < N) {
                __half* Knxt = (step & 1) ? Ks0 : Ks1;
                __half* Vnxt = (step & 1) ? Vs0 : Vs1;
                issue_tile(k0 + BK, Knxt, Vnxt);
            }
        } else {
            __syncthreads();
            issue_tile(k0, Kcur, Vcur);
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }
        float s[BK / 8][4];
#pragma unroll
        for (int kt = 0; kt < BK / 16; ++kt) {     // S = Q K^T, 16 keys a tile via fa_ldsm_x4
            s[2 * kt][0] = s[2 * kt][1] = s[2 * kt][2] = s[2 * kt][3] = 0.0f;
            s[2 * kt + 1][0] = s[2 * kt + 1][1] = s[2 * kt + 1][2] = s[2 * kt + 1][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < KS; ++kk) {
                uint32_t b[4];
                fa_ldsm_x4(b, Kcur + (kt * 16 + (lane & 7) + ((lane >> 4) & 1) * 8) * HDS + kk * 16 + ((lane >> 3) & 1) * 8);
                fa_mma(s[2 * kt], qf[kk], b[0], b[1]);
                fa_mma(s[2 * kt + 1], qf[kk], b[2], b[3]);
            }
        }
        float mx1 = -FLT_MAX, mx2 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
            const int c = k0 + nt * 8 + t4 * 2;
            s[nt][0] = c < N ? s[nt][0] * kFaLog2e : -FLT_MAX;
            s[nt][1] = c + 1 < N ? s[nt][1] * kFaLog2e : -FLT_MAX;
            s[nt][2] = c < N ? s[nt][2] * kFaLog2e : -FLT_MAX;
            s[nt][3] = c + 1 < N ? s[nt][3] * kFaLog2e : -FLT_MAX;
            mx1 = fmaxf(mx1, fmaxf(s[nt][0], s[nt][1]));
            mx2 = fmaxf(mx2, fmaxf(s[nt][2], s[nt][3]));
        }
        mx1 = fmaxf(mx1, VIT_SHFL_XOR(mx1, 1));
        mx1 = fmaxf(mx1, VIT_SHFL_XOR(mx1, 2));
        mx2 = fmaxf(mx2, VIT_SHFL_XOR(mx2, 1));
        mx2 = fmaxf(mx2, VIT_SHFL_XOR(mx2, 2));
        const float n1 = fmaxf(m1, mx1), n2 = fmaxf(m2, mx2), a1 = exp2f(m1 - n1), a2 = exp2f(m2 - n2);
        float sum1 = 0.0f, sum2 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - n1);
            s[nt][1] = exp2f(s[nt][1] - n1);
            s[nt][2] = exp2f(s[nt][2] - n2);
            s[nt][3] = exp2f(s[nt][3] - n2);
            sum1 += s[nt][0] + s[nt][1];
            sum2 += s[nt][2] + s[nt][3];
        }
        sum1 += VIT_SHFL_XOR(sum1, 1);
        sum1 += VIT_SHFL_XOR(sum1, 2);
        sum2 += VIT_SHFL_XOR(sum2, 1);
        sum2 += VIT_SHFL_XOR(sum2, 2);
        l1 = l1 * a1 + sum1;
        l2 = l2 * a2 + sum2;
        m1 = n1;
        m2 = n2;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            o[n][0] *= a1;
            o[n][1] *= a1;
            o[n][2] *= a2;
            o[n][3] *= a2;
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {     // O += P V, 16 keys a step
            const uint32_t pa[4] = {fa_pack(s[2 * kk][0], s[2 * kk][1]), fa_pack(s[2 * kk][2], s[2 * kk][3]), fa_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                    fa_pack(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                uint32_t b[4];
                fa_ldsm_x4_t(b, Vcur + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * HDS + np * 16 + (lane >> 4) * 8);
                fa_mma(o[2 * np], pa, b[0], b[1]);
                fa_mma(o[2 * np + 1], pa, b[2], b[3]);
            }
        }
        if (kDbl && k0 + BK < N) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }
    }
    const int r1 = q0 + warp * 16 + g, r2 = r1 + 8;
    const float i1 = 1.0f / l1, i2 = 1.0f / l2;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int c = n * 8 + t4 * 2;
        if (c < hd) {
            if (r1 < N) *(float2*) (out + (size_t) r1 * D + (size_t) h * hd + c) = make_float2(o[n][0] * i1, o[n][1] * i1);
            if (r2 < N) *(float2*) (out + (size_t) r2 * D + (size_t) h * hd + c) = make_float2(o[n][2] * i2, o[n][3] * i2);
        }
    }
#endif
}

template <int HDP>
void fa_mma_launch(dim3 grid, const __half* q, const __half* k, const __half* v, float* out, int N, int D, int hd) {
    k_attn_fa_mma<HDP><<<grid, 32 * kFaWarps, fa_mma_smem<HDP>()>>>(q, k, v, out, N, D, hd);
}

// 8-warp BQ=128 FlashAttention for sm_80+ (STRATA_VIT_CUDA_FAST=1): halves KV traffic vs BQ=64 and optionally writes F16 directly
// into the output-projection input buffer, keeping exact F32 mma.sync accumulation and online softmax identical to k_attn_fa_mma.
constexpr int kFaMmaBQ128 = 128, kFaMmaWarps128 = 8;

template <int HDP>
constexpr size_t fa_mma_bq128_smem() {
    return (size_t) 4 * kFaMmaBK * (HDP + 8) * 2;
}

template <int HDP, bool F16_OUT>
__global__ void __launch_bounds__(32 * kFaMmaWarps128) k_attn_fa_mma_bq128(const __half* __restrict__ q, const __half* __restrict__ k,
                                                                           const __half* __restrict__ v, void* __restrict__ out_v, int N, int D, int hd) {
#if __CUDA_ARCH__ >= 800
    if (N <= 0) return;
    constexpr int BQ = kFaMmaBQ128, BK = kFaMmaBK, HDS = HDP + 8, PIECES = HDS / 8, KS = HDP / 16, NT = HDP / 8;
    static_assert(BQ == 2 * BK, "BQ=128 Q staging spans Ks0 + Vs0 contiguously");
    static_assert(HDP <= 80, "double-buffered BQ=128 FlashAttention expects HDP <= 80");
    extern __shared__ __align__(16) unsigned char fa_sm[];
    __half* Ks0 = (__half*) fa_sm;              // [BK][HDS] (with Vs0, holds [BQ][HDS] during Q staging)
    __half* Vs0 = Ks0 + BK * HDS;               // [BK][HDS]
    __half* Ks1 = Vs0 + BK * HDS;               // [BK][HDS]
    __half* Vs1 = Ks1 + BK * HDS;               // [BK][HDS]
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, g = lane / 4, t4 = lane % 4;
    const int h = blockIdx.y, q0 = blockIdx.x * BQ, vec = hd / 8;
    const uint4 zero4 = make_uint4(0u, 0u, 0u, 0u);
    // Stage 128 rows of Q across Ks0 + Vs0 and zero all padding columns c >= vec in Ks0/Vs0 and Ks1/Vs1.
    for (int i = threadIdx.x; i < BQ * PIECES; i += blockDim.x) {
        const int r = i / PIECES, c = i % PIECES;
        *(uint4*) (Ks0 + r * HDS + c * 8) = c < vec && q0 + r < N ? *(const uint4*) (q + (size_t) (q0 + r) * D + (size_t) h * hd + c * 8) : zero4;
        if (c >= vec) {
            *(uint4*) (Ks1 + r * HDS + c * 8) = zero4;
        }
    }
    __syncthreads();
    uint32_t qf[KS][4];
#pragma unroll
    for (int kk = 0; kk < KS; ++kk)
        fa_ldsm_x4(qf[kk], Ks0 + (warp * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * HDS + kk * 16 + (lane >> 4) * 8);
    float o[NT][4];
#pragma unroll
    for (int n = 0; n < NT; ++n) o[n][0] = o[n][1] = o[n][2] = o[n][3] = 0.0f;
    float m1 = -FLT_MAX, m2 = -FLT_MAX, l1 = 0.0f, l2 = 0.0f;

    auto issue_tile = [&](int k0, __half* Kdst, __half* Vdst) {
        for (int i = threadIdx.x; i < BK * vec; i += blockDim.x) {
            const int r = i / vec, c = i % vec;
            const bool valid = k0 + r < N;
            const size_t at = valid ? (size_t) (k0 + r) * D + (size_t) h * hd + c * 8 : 0;
            fa_cp_async16(Kdst + r * HDS + c * 8, k + at, valid ? 16 : 0);
            fa_cp_async16(Vdst + r * HDS + c * 8, v + at, valid ? 16 : 0);
        }
        asm volatile("cp.async.commit_group;\n" ::);
    };

    __syncthreads();      // all 8 warps finished fa_ldsm_x4 on Ks0 + Vs0 before overwriting them with tile 0
    issue_tile(0, Ks0, Vs0);
    asm volatile("cp.async.wait_group 0;\n" ::);
    __syncthreads();

    for (int k0 = 0, step = 0; k0 < N; k0 += BK, ++step) {
        __half* Kcur = (step & 1) ? Ks1 : Ks0;
        __half* Vcur = (step & 1) ? Vs1 : Vs0;
        if (k0 + BK < N) {
            __half* Knxt = (step & 1) ? Ks0 : Ks1;
            __half* Vnxt = (step & 1) ? Vs0 : Vs1;
            issue_tile(k0 + BK, Knxt, Vnxt);
        }
        float s[BK / 8][4];
#pragma unroll
        for (int kt = 0; kt < BK / 16; ++kt) {
            s[2 * kt][0] = s[2 * kt][1] = s[2 * kt][2] = s[2 * kt][3] = 0.0f;
            s[2 * kt + 1][0] = s[2 * kt + 1][1] = s[2 * kt + 1][2] = s[2 * kt + 1][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < KS; ++kk) {
                uint32_t b[4];
                fa_ldsm_x4(b, Kcur + (kt * 16 + (lane & 7) + ((lane >> 4) & 1) * 8) * HDS + kk * 16 + ((lane >> 3) & 1) * 8);
                fa_mma(s[2 * kt], qf[kk], b[0], b[1]);
                fa_mma(s[2 * kt + 1], qf[kk], b[2], b[3]);
            }
        }
        float mx1 = -FLT_MAX, mx2 = -FLT_MAX;
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
            const int c = k0 + nt * 8 + t4 * 2;
            s[nt][0] = c < N ? s[nt][0] * kFaLog2e : -FLT_MAX;
            s[nt][1] = c + 1 < N ? s[nt][1] * kFaLog2e : -FLT_MAX;
            s[nt][2] = c < N ? s[nt][2] * kFaLog2e : -FLT_MAX;
            s[nt][3] = c + 1 < N ? s[nt][3] * kFaLog2e : -FLT_MAX;
            mx1 = fmaxf(mx1, fmaxf(s[nt][0], s[nt][1]));
            mx2 = fmaxf(mx2, fmaxf(s[nt][2], s[nt][3]));
        }
        mx1 = fmaxf(mx1, VIT_SHFL_XOR(mx1, 1));
        mx1 = fmaxf(mx1, VIT_SHFL_XOR(mx1, 2));
        mx2 = fmaxf(mx2, VIT_SHFL_XOR(mx2, 1));
        mx2 = fmaxf(mx2, VIT_SHFL_XOR(mx2, 2));
        const float n1 = fmaxf(m1, mx1), n2 = fmaxf(m2, mx2), a1 = exp2f(m1 - n1), a2 = exp2f(m2 - n2);
        float sum1 = 0.0f, sum2 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < BK / 8; ++nt) {
            s[nt][0] = exp2f(s[nt][0] - n1);
            s[nt][1] = exp2f(s[nt][1] - n1);
            s[nt][2] = exp2f(s[nt][2] - n2);
            s[nt][3] = exp2f(s[nt][3] - n2);
            sum1 += s[nt][0] + s[nt][1];
            sum2 += s[nt][2] + s[nt][3];
        }
        sum1 += VIT_SHFL_XOR(sum1, 1);
        sum1 += VIT_SHFL_XOR(sum1, 2);
        sum2 += VIT_SHFL_XOR(sum2, 1);
        sum2 += VIT_SHFL_XOR(sum2, 2);
        l1 = l1 * a1 + sum1;
        l2 = l2 * a2 + sum2;
        m1 = n1;
        m2 = n2;
#pragma unroll
        for (int n = 0; n < NT; ++n) {
            o[n][0] *= a1;
            o[n][1] *= a1;
            o[n][2] *= a2;
            o[n][3] *= a2;
        }
#pragma unroll
        for (int kk = 0; kk < BK / 16; ++kk) {
            const uint32_t pa[4] = {fa_pack(s[2 * kk][0], s[2 * kk][1]), fa_pack(s[2 * kk][2], s[2 * kk][3]), fa_pack(s[2 * kk + 1][0], s[2 * kk + 1][1]),
                                    fa_pack(s[2 * kk + 1][2], s[2 * kk + 1][3])};
#pragma unroll
            for (int np = 0; np < NT / 2; ++np) {
                uint32_t b[4];
                fa_ldsm_x4_t(b, Vcur + (kk * 16 + (lane & 7) + ((lane >> 3) & 1) * 8) * HDS + np * 16 + (lane >> 4) * 8);
                fa_mma(o[2 * np], pa, b[0], b[1]);
                fa_mma(o[2 * np + 1], pa, b[2], b[3]);
            }
        }
        if (k0 + BK < N) {
            asm volatile("cp.async.wait_group 0;\n" ::);
            __syncthreads();
        }
    }
    const int r1 = q0 + warp * 16 + g, r2 = r1 + 8;
    const float i1 = 1.0f / l1, i2 = 1.0f / l2;
#pragma unroll
    for (int n = 0; n < NT; ++n) {
        const int c = n * 8 + t4 * 2;
        if (c < hd) {
            if constexpr (F16_OUT) {
                __half* out = (__half*) out_v;
                if (r1 < N) *(__half2*) (out + (size_t) r1 * D + (size_t) h * hd + c) = __floats2half2_rn(f16_clamp(o[n][0] * i1), f16_clamp(o[n][1] * i1));
                if (r2 < N) *(__half2*) (out + (size_t) r2 * D + (size_t) h * hd + c) = __floats2half2_rn(f16_clamp(o[n][2] * i2), f16_clamp(o[n][3] * i2));
            } else {
                float* out = (float*) out_v;
                if (r1 < N) *(float2*) (out + (size_t) r1 * D + (size_t) h * hd + c) = make_float2(o[n][0] * i1, o[n][1] * i1);
                if (r2 < N) *(float2*) (out + (size_t) r2 * D + (size_t) h * hd + c) = make_float2(o[n][2] * i2, o[n][3] * i2);
            }
        }
    }
#else
    (void) q; (void) k; (void) v; (void) out_v; (void) N; (void) D; (void) hd;
#endif
}

// GPU bit-exact Pillow Q22 fixed-point bicubic horizontal pass + fused vertical/pad/normalise/2x2-merge patchify (STRATA_VIT_CUDA_FAST=1).
__device__ __forceinline__ uint8_t d_clip8(int v) { return v < 0 ? (uint8_t) 0 : v > 255 ? (uint8_t) 255 : (uint8_t) v; }

__global__ void k_resize_h(const uint8_t* __restrict__ src, int in_w, int in_h, int out_w, int kh,
                           const int* __restrict__ bh, const int32_t* __restrict__ wh, uint8_t* __restrict__ dst) {
    for (int yy = (int) blockIdx.y * (int) blockDim.y + (int) threadIdx.y; yy < in_h; yy += (int) gridDim.y * (int) blockDim.y) {
        for (int xx = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x; xx < out_w; xx += (int) gridDim.x * (int) blockDim.x) {
            const int xmin = bh[(size_t) xx * 2 + 0];
            const int xcnt = bh[(size_t) xx * 2 + 1];
            const int32_t* k = wh + (size_t) xx * kh;
            const uint8_t* p = src + ((size_t) yy * in_w + xmin) * 3;
            int32_t ss0 = 1 << 21, ss1 = 1 << 21, ss2 = 1 << 21;
            for (int x = 0; x < xcnt; ++x) {
                const int32_t w = k[x];
                ss0 += (int32_t) p[0] * w;
                ss1 += (int32_t) p[1] * w;
                ss2 += (int32_t) p[2] * w;
                p += 3;
            }
            uint8_t* o = dst + ((size_t) yy * out_w + xx) * 3;
            o[0] = d_clip8(ss0 >> 22);
            o[1] = d_clip8(ss1 >> 22);
            o[2] = d_clip8(ss2 >> 22);
        }
    }
}

__global__ void k_resize_v_pad_norm_patches(const uint8_t* __restrict__ img_in, int new_w, int new_h, int ox, int oy, int P, int nbx,
                                            int need_v, int kv, const int* __restrict__ bv, const int32_t* __restrict__ wv,
                                            float mean0, float mean1, float mean2, float stdv0, float stdv1, float stdv2,
                                            float* __restrict__ out) {
    const int t = (int) blockIdx.x;
    const int b = t >> 2, r = t & 3;
    const int py = 2 * (b / nbx) + (r >> 1);
    const int px = 2 * (b % nbx) + (r & 1);
    const int PP = P * P;
    const size_t stride = (size_t) new_w * 3;
    float* dst = out + (size_t) t * (size_t) (3 * PP);
    for (int idx = (int) threadIdx.x; idx < PP; idx += (int) blockDim.x) {
        const int ky = idx / P, kx = idx - ky * P;
        const int rx = px * P + kx - ox;
        const int ry = py * P + ky - oy;
        uint8_t rgb0 = 0, rgb1 = 0, rgb2 = 0;
        if (rx >= 0 && rx < new_w && ry >= 0 && ry < new_h) {
            if (need_v) {
                const int ymin = bv[(size_t) ry * 2 + 0];
                const int ycnt = bv[(size_t) ry * 2 + 1];
                const int32_t* k = wv + (size_t) ry * kv;
                const uint8_t* p = img_in + ((size_t) ymin * new_w + rx) * 3;
                int32_t s0 = 1 << 21, s1 = 1 << 21, s2 = 1 << 21;
                for (int y = 0; y < ycnt; ++y) {
                    const int32_t w = k[y];
                    s0 += (int32_t) p[0] * w;
                    s1 += (int32_t) p[1] * w;
                    s2 += (int32_t) p[2] * w;
                    p += stride;
                }
                rgb0 = d_clip8(s0 >> 22);
                rgb1 = d_clip8(s1 >> 22);
                rgb2 = d_clip8(s2 >> 22);
            } else {
                const uint8_t* p = img_in + ((size_t) ry * new_w + rx) * 3;
                rgb0 = p[0];
                rgb1 = p[1];
                rgb2 = p[2];
            }
        }
        dst[0 * PP + idx] = __fdiv_rn(__fsub_rn(__fdiv_rn((float) rgb0, 255.0f), mean0), stdv0);
        dst[1 * PP + idx] = __fdiv_rn(__fsub_rn(__fdiv_rn((float) rgb1, 255.0f), mean1), stdv1);
        dst[2 * PP + idx] = __fdiv_rn(__fsub_rn(__fdiv_rn((float) rgb2, 255.0f), mean2), stdv2);
    }
}

struct QwenPrepPlan {
    Size2 target{0, 0};
    int pw = 0, ph = 0, N = 0, nbx = 0;
    int new_w = 0, new_h = 0, ox = 0, oy = 0;
    bool need_h = false, need_v = false;
    int kh = 0, kv = 0;
    std::vector<int> bh, bv;
    std::vector<int32_t> wh, wv;
    size_t off_src = 0, off_bh = 0, off_wh = 0, off_bv = 0, off_wv = 0, upload_bytes = 0;
    size_t off_tmp = 0, tmp_bytes = 0, total_scratch_bytes = 0;
};

static size_t align16(size_t n) { return (n + 15) & ~(size_t) 15; }

static bool build_qwen_prep_plan(const ImageU8& src, const VitGeometry& g, int min_tokens, int max_tokens, QwenPrepPlan& p, std::string& err) {
    if (src.w <= 0 || src.h <= 0 || src.rgb.size() != (size_t) src.w * src.h * 3) {
        err = "the picture is empty";
        return false;
    }
    p.target = prepared_size(src.w, src.h, g, min_tokens, max_tokens);
    if (p.target.w <= 0 || p.target.h <= 0) {
        err = "the picture has no usable size";
        return false;
    }
    if (p.target.w % g.align() != 0 || p.target.h % g.align() != 0) {
        err = "the picture size is not a multiple of patch * merge";
        return false;
    }
    p.pw = p.target.w / g.patch;
    p.ph = p.target.h / g.patch;
    p.N = p.pw * p.ph;
    p.nbx = p.pw / 2;
    p.new_w = src.w;
    p.new_h = src.h;
    if (src.w != p.target.w || src.h != p.target.h) {
        const float scale_w = static_cast<float>(p.target.w) / src.w;
        const float scale_h = static_cast<float>(p.target.h) / src.h;
        const float scale = std::min(scale_w, scale_h);
        p.new_w = std::min(static_cast<int>(std::ceil(src.w * scale)), p.target.w);
        p.new_h = std::min(static_cast<int>(std::ceil(src.h * scale)), p.target.h);
    }
    p.ox = (p.target.w - p.new_w) / 2;
    p.oy = (p.target.h - p.new_h) / 2;
    p.need_h = p.new_w != src.w;
    p.need_v = p.new_h != src.h;
    if (p.need_h) p.kh = precompute_bicubic_weights(src.w, p.new_w, p.bh, p.wh);
    if (p.need_v) p.kv = precompute_bicubic_weights(src.h, p.new_h, p.bv, p.wv);
    const size_t src_bytes = src.rgb.size();
    const size_t bh_bytes = p.bh.size() * sizeof(int);
    const size_t wh_bytes = p.wh.size() * sizeof(int32_t);
    const size_t bv_bytes = p.bv.size() * sizeof(int);
    const size_t wv_bytes = p.wv.size() * sizeof(int32_t);
    p.off_src = 0;
    p.off_bh = align16(p.off_src + src_bytes);
    p.off_wh = align16(p.off_bh + bh_bytes);
    p.off_bv = align16(p.off_wh + wh_bytes);
    p.off_wv = align16(p.off_bv + bv_bytes);
    p.upload_bytes = align16(p.off_wv + wv_bytes);
    p.off_tmp = p.upload_bytes;
    p.tmp_bytes = p.need_h ? align16((size_t) p.new_w * src.h * 3) : 0;
    p.total_scratch_bytes = p.upload_bytes + p.tmp_bytes;
    return true;
}

static void pack_qwen_prep_upload(uint8_t* dst, const ImageU8& src, const QwenPrepPlan& p) {
    if (!src.rgb.empty()) std::memcpy(dst + p.off_src, src.rgb.data(), src.rgb.size());
    if (!p.bh.empty()) std::memcpy(dst + p.off_bh, p.bh.data(), p.bh.size() * sizeof(int));
    if (!p.wh.empty()) std::memcpy(dst + p.off_wh, p.wh.data(), p.wh.size() * sizeof(int32_t));
    if (!p.bv.empty()) std::memcpy(dst + p.off_bv, p.bv.data(), p.bv.size() * sizeof(int));
    if (!p.wv.empty()) std::memcpy(dst + p.off_wv, p.wv.data(), p.wv.size() * sizeof(int32_t));
}

static void launch_qwen_prep_kernels(const uint8_t* dev_scratch, uint8_t* dev_tmp, const ImageU8& src, const VitGeometry& g, const QwenPrepPlan& p,
                                     float* d_dst) {
    const uint8_t* d_src = dev_scratch + p.off_src;
    const int* d_bh = p.need_h ? (const int*) (dev_scratch + p.off_bh) : nullptr;
    const int32_t* d_wh = p.need_h ? (const int32_t*) (dev_scratch + p.off_wh) : nullptr;
    const int* d_bv = p.need_v ? (const int*) (dev_scratch + p.off_bv) : nullptr;
    const int32_t* d_wv = p.need_v ? (const int32_t*) (dev_scratch + p.off_wv) : nullptr;
    const uint8_t* d_v_in = d_src;
    if (p.need_h) {
        const dim3 blk(32, 8);
        const dim3 grd(std::min<unsigned>((unsigned) ((p.new_w + 31) / 32), 65535u),
                       std::min<unsigned>((unsigned) ((src.h + 7) / 8), 65535u));
        k_resize_h<<<grd, blk>>>(d_src, src.w, src.h, p.new_w, p.kh, d_bh, d_wh, dev_tmp);
        d_v_in = dev_tmp;
    }
    k_resize_v_pad_norm_patches<<<p.N, 256>>>(d_v_in, p.new_w, p.new_h, p.ox, p.oy, g.patch, p.nbx, p.need_v ? 1 : 0, p.kv, d_bv, d_wv,
                                              g.mean[0], g.mean[1], g.mean[2], g.stdv[0], g.stdv[1], g.stdv[2], d_dst);
}
#endif

// The same for a row too long to hold in registers (more than 16,384 patches: a picture of 4,096 image tokens or more): three passes over the row in memory.
__global__ void __launch_bounds__(kSoftmaxThreads) k_softmax_rows_long(uint16_t* __restrict__ S, int n, int ld) {
    uint16_t* s = S + (size_t) blockIdx.x * ld;
    __shared__ float red[32];
    const int lane = threadIdx.x % warpSize, wid = threadIdx.x / warpSize, nw = (blockDim.x + warpSize - 1) / warpSize;
    float m = -FLT_MAX;
    for (int j = threadIdx.x; j < n; j += blockDim.x) m = fmaxf(m, __half2float(__ushort_as_half(s[j])));
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    if (lane == 0) red[wid] = m;
    __syncthreads();
    m = lane < nw ? red[lane] : -FLT_MAX;
    for (int o = warpSize / 2; o > 0; o >>= 1) m = fmaxf(m, VIT_SHFL_XOR(m, o));
    __syncthreads();
    float sum = 0.0f;
    for (int j = threadIdx.x; j < n; j += blockDim.x) sum += expf(__half2float(__ushort_as_half(s[j])) - m);
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    if (lane == 0) red[wid] = sum;
    __syncthreads();
    sum = lane < nw ? red[lane] : 0.0f;
    for (int o = warpSize / 2; o > 0; o >>= 1) sum += VIT_SHFL_XOR(sum, o);
    const float inv = 1.0f / sum;
    for (int j = threadIdx.x; j < n; j += blockDim.x) s[j] = f_to_f16bits(expf(__half2float(__ushort_as_half(s[j])) - m) * inv);
}

// y[i] rounded to the 16-bit kind and back (STRATA_VIT_REF_ROUND: ggml's GPU matrix product hands back its result in the weight's 16-bit type)
__global__ void k_round(float* __restrict__ y, size_t n, int kind) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) {
        const float v = y[i];
        y[i] = kind == K_F16 ? __half2float(__float2half_rn(v)) : __uint_as_float((uint32_t) f_to_bf16(v) << 16);   // K_BF16, K_BH and K_HF: BF16
    }
}

// BF16 weights to F16 in place (K_HF): exact inside F16's range, F16's round to nearest even under 2^-14 (matrices with a weight beyond the range stay BF16)
__global__ void k_bf16_to_f16(uint16_t* __restrict__ p, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        p[i] = f_to_f16bits(__uint_as_float((uint32_t) p[i] << 16));
}

// n floats to the 16-bit kind (float4 vectorized fast path when aligned)
__global__ void k_cast(const float* __restrict__ in, size_t n, void* out, int kind) {
    if ((n & 3) == 0 && (((uintptr_t) in) & 15) == 0 &&
        ((kind == K_F32 && (((uintptr_t) out) & 15) == 0) || (kind != K_F32 && (((uintptr_t) out) & 7) == 0))) {
        const size_t n4 = n >> 2;
        const float4* in4 = (const float4*) in;
        for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n4; i += (size_t) gridDim.x * blockDim.x) {
            const float4 v = in4[i];
            if (kind == K_F16 || kind == K_HF) {
                uint2 u;
                const uint32_t h0 = (uint32_t) f_to_f16bits(v.x), h1 = (uint32_t) f_to_f16bits(v.y);
                const uint32_t h2 = (uint32_t) f_to_f16bits(v.z), h3 = (uint32_t) f_to_f16bits(v.w);
                u.x = h0 | (h1 << 16);
                u.y = h2 | (h3 << 16);
                ((uint2*) out)[i] = u;
            } else if (kind == K_F32) {
                ((float4*) out)[i] = v;
            } else {
                const size_t base = i << 2;
                store_kind(out, base + 0, v.x, kind);
                store_kind(out, base + 1, v.y, kind);
                store_kind(out, base + 2, v.z, kind);
                store_kind(out, base + 3, v.w, kind);
            }
        }
        return;
    }
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) store_kind(out, i, in[i], kind);
}

#if defined(STRATA_VIT_HIP)
// n 16-bit values (K_F16: F16, else BF16) to float32 (STRATA_VIT_HPA16: a product computed with float32 accumulation and a 16-bit result, widened back)
__global__ void k_widen16(const uint16_t* __restrict__ in, size_t n, float* __restrict__ out, int kind) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x)
        out[i] = kind == K_F16 ? __half2float(__ushort_as_half(in[i])) : __uint_as_float((uint32_t) in[i] << 16);
}

// The fused attention for gfx11 (RDNA3 / RDNA3.5: gfx1100-1103, gfx1150, gfx1151; STRATA_VIT_FA=1): S = Q K^T, the softmax and O = P V of a chunk of queries for
// every head in one launch, flash-attention style, with the gfx11 WMMA instruction (16x16x16, F16 in, float32 accumulate, wave32).  One block = 4 waves =
// 64 queries of one head; each wave owns 16 queries and walks the keys in tiles of kFaKeys.  Per tile: the scores of the wave's 16 queries (float32, never
// rounded to 16 bits), an online softmax in float32 (running row maximum and sum, expf), P rounded to F16 for the second product, O += P V in float32
// registers.  The head size is padded with zeros to NT * 16 (72 -> 80).  O / row sum goes to ctx in float32.  No atomics, a fixed key order: the result is
// the same on every run.  q is already scaled by 1 / sqrt(head size) (k_qkv_rope).  The WMMA fragment layouts (wave32): A: lane l holds row l % 16, 16
// consecutive K values; B: lane l holds column l % 16, 16 consecutive K values; C / D (float32): lane l holds column l % 16, rows 2 * e + l / 16, e = 0..7.
constexpr int kFaQ = 64, kFaKeys = 64;
#if defined(__GFX11__)
typedef _Float16 vit_half16 __attribute__((ext_vector_type(16)));
typedef float vit_float8 __attribute__((ext_vector_type(8)));
// 16 consecutive F16 values from a 16-byte aligned address, as two 128-bit loads
__device__ __forceinline__ vit_half16 fa_ld16(const _Float16* p) {
    const uint4 x0 = *(const uint4*) p, x1 = *(const uint4*) (p + 8);
    vit_half16 r;
    __builtin_memcpy(&r, &x0, 16);
    __builtin_memcpy((char*) &r + 16, &x1, 16);
    return r;
}
#endif
// Tuning round 1 (11-11): K and V reach LDS by 128-bit global loads (8 F16 values; the head size must be a multiple of 8), the fragments leave LDS by
// 128-bit loads (LDS rows padded by 8 values to stay 16-byte aligned and to shift the banks), 64-key tiles, exp2f with log2(e) folded into the scores,
// and the P exchange inside a wave (a wave barrier with LDS fences, not a block barrier).
template <int NT>
__global__ void __launch_bounds__(128) k_attn_fa_gfx11(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v,
                                                       float* __restrict__ ctx, int N, int q0, int qc, int D, int hd) {
#if defined(__GFX11__)
    constexpr int DP = NT * 16, SKP = DP + 8, KP = kFaKeys + 8, CH = DP / 8;
    constexpr float kLog2e = 1.4426950408889634f;
    __shared__ __attribute__((aligned(16))) _Float16 sK[kFaKeys][SKP];      // the key tile, row = key
    __shared__ __attribute__((aligned(16))) _Float16 sVt[DP][KP];           // the value tile transposed, row = head dimension
    __shared__ __attribute__((aligned(16))) _Float16 sP[4][16][KP];         // each wave's probabilities, row = query
    const int h = blockIdx.y, wave = threadIdx.x / 32, lane = threadIdx.x % 32, l16 = lane % 16, hi = lane / 16;
    const int qw = q0 + blockIdx.x * kFaQ + wave * 16;           // this wave's first query
    const size_t hoff = (size_t) h * hd;
    // the wave's Q as NT A fragments: row l16 = query qw + l16, columns 16 * s .. 16 * s + 15 of the head
    vit_half16 qa[NT];
    {
        const int qi = qw + l16;
        const bool ok = qi < q0 + qc;
        const _Float16* qr = (const _Float16*) q + (size_t) qi * D + hoff;
        for (int s = 0; s < NT; ++s)
            for (int e = 0; e < 16; ++e) {
                const int d = s * 16 + e;
                qa[s][e] = (ok && d < hd) ? qr[d] : (_Float16) 0.0f;
            }
    }
    vit_float8 o[NT];
    for (int t = 0; t < NT; ++t) o[t] = vit_float8{0, 0, 0, 0, 0, 0, 0, 0};
    float mrow[8], lrow[8];                          // rows 2 * e + hi of the wave's 16 queries; the maximum in log2 units
    for (int e = 0; e < 8; ++e) { mrow[e] = -INFINITY; lrow[e] = 0.0f; }
    for (int k0 = 0; k0 < N; k0 += kFaKeys) {
        __syncthreads();                             // the previous tile is used up
        for (int i = threadIdx.x; i < kFaKeys * CH; i += blockDim.x) {
            const int key = i / CH, d = (i % CH) * 8, kk = k0 + key;
            uint4 kx = make_uint4(0, 0, 0, 0), vx = make_uint4(0, 0, 0, 0);
            if (kk < N && d < hd) {
                const size_t g = (size_t) kk * D + hoff + d;
                kx = *(const uint4*) (k + g);
                vx = *(const uint4*) (v + g);
            }
            *(uint4*) &sK[key][d] = kx;
            _Float16 vv[8];
            __builtin_memcpy(vv, &vx, 16);
            for (int e = 0; e < 8; ++e) sVt[d + e][key] = vv[e];
        }
        __syncthreads();
        // the scores of the wave's 16 queries against the tile's keys, in 16-key quarters, times log2(e)
        vit_float8 sc[kFaKeys / 16];
        for (int j = 0; j < kFaKeys / 16; ++j) {
            vit_float8 acc = vit_float8{0, 0, 0, 0, 0, 0, 0, 0};
            for (int s = 0; s < NT; ++s) acc = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(qa[s], fa_ld16(&sK[j * 16 + l16][s * 16]), acc);
            const bool valid = k0 + j * 16 + l16 < N;
            for (int e = 0; e < 8; ++e) sc[j][e] = valid ? acc[e] * kLog2e : -INFINITY;
        }
        // online softmax per query row: this lane holds rows 2 * e + hi of one key column per quarter; the row's other keys are in the 16 lanes of its half
        for (int e = 0; e < 8; ++e) {
            float mx = sc[0][e];
            for (int j = 1; j < kFaKeys / 16; ++j) mx = fmaxf(mx, sc[j][e]);
            for (int off = 8; off > 0; off >>= 1) mx = fmaxf(mx, __shfl_xor(mx, off, 16));
            const float mnew = fmaxf(mrow[e], mx);
            const float corr = exp2f(mrow[e] - mnew);
            float sum = 0.0f;
            for (int j = 0; j < kFaKeys / 16; ++j) {
                const float pr = exp2f(sc[j][e] - mnew);
                sum += pr;
                sP[wave][2 * e + hi][j * 16 + l16] = (_Float16) pr;
            }
            for (int off = 8; off > 0; off >>= 1) sum += __shfl_xor(sum, off, 16);
            lrow[e] = lrow[e] * corr + sum;
            mrow[e] = mnew;
            for (int t = 0; t < NT; ++t) o[t][e] *= corr;
        }
        // sP is this wave's own: every lane's writes before any lane's reads, inside the wave
        __builtin_amdgcn_fence(__ATOMIC_RELEASE, "wavefront");
        __builtin_amdgcn_wave_barrier();
        __builtin_amdgcn_fence(__ATOMIC_ACQUIRE, "wavefront");
        // O += P V: A = P (row = query l16, 16 keys), B = V (16 keys, column = head dimension t * 16 + l16)
        for (int j = 0; j < kFaKeys / 16; ++j) {
            const vit_half16 pa = fa_ld16(&sP[wave][l16][j * 16]);
            for (int t = 0; t < NT; ++t) o[t] = __builtin_amdgcn_wmma_f32_16x16x16_f16_w32(pa, fa_ld16(&sVt[t * 16 + l16][j * 16]), o[t]);
        }
    }
    // O / row sum to the context rows: lane column = head dimension t * 16 + l16, rows 2 * e + hi
    for (int e = 0; e < 8; ++e) {
        const int qi = qw + 2 * e + hi;
        if (qi >= q0 + qc) continue;
        const float inv = 1.0f / lrow[e];
        float* out = ctx + (size_t) qi * D + hoff;
        for (int t = 0; t < NT; ++t) {
            const int d = t * 16 + l16;
            if (d < hd) out[d] = o[t][e] * inv;
        }
    }
#else
    (void) q; (void) k; (void) v; (void) ctx; (void) N; (void) q0; (void) qc; (void) D; (void) hd;
#endif
}
#endif

// x[r] += y[r] + bias
__global__ void k_add_bias_res(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, int D) {
    const size_t base = (size_t) blockIdx.x * D;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        float4* x4 = (float4*) (x + base);
        const float4* y4 = (const float4*) (y + base);
        const float4* b4 = (const float4*) bias;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 xv = x4[i];
            const float4 yv = y4[i], bv = b4[i];
            xv.x += yv.x + bv.x; xv.y += yv.y + bv.y; xv.z += yv.z + bv.z; xv.w += yv.w + bv.w;
            x4[i] = xv;
        }
        return;
    }
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[base + i] += y[base + i] + bias[i];
}

__device__ __forceinline__ float d_gelu_tanh(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456080286535587989211986876f * x * (1.0f + 0.044715f * x * x)));
}

// out = gelu_tanh(y + bias) into `kind`
__global__ void k_bias_gelu_cast(const float* __restrict__ y, const float* __restrict__ bias, int n, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * n;
    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        const float4* y4 = (const float4*) (y + base);
        const float4* b4 = (const float4*) bias;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 yv = y4[i], bv = b4[i];
            const float g0 = d_gelu_tanh(yv.x + bv.x), g1 = d_gelu_tanh(yv.y + bv.y);
            const float g2 = d_gelu_tanh(yv.z + bv.z), g3 = d_gelu_tanh(yv.w + bv.w);
            if (kind == K_F16 || kind == K_HF) {
                uint2 u;
                u.x = (uint32_t) f_to_f16bits(g0) | ((uint32_t) f_to_f16bits(g1) << 16);
                u.y = (uint32_t) f_to_f16bits(g2) | ((uint32_t) f_to_f16bits(g3) << 16);
                ((uint2*) out)[(base >> 2) + i] = u;
            } else {
                const size_t o = base + (size_t) i * 4;
                store_kind(out, o + 0, g0, kind); store_kind(out, o + 1, g1, kind);
                store_kind(out, o + 2, g2, kind); store_kind(out, o + 3, g3, kind);
            }
        }
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) store_kind(out, base + i, d_gelu_tanh(y[base + i] + bias[i]), kind);
}

// y[r] += bias
__global__ void k_add_bias(float* __restrict__ y, const float* __restrict__ bias, int n) {
    const size_t base = (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) y[base + i] += bias[i];
}

// ---- Gemma 4's tower (gemma4v; the CPU tower's encode_gemma4 has the maths step by step) ----

// the patch matrix [N][3 P P] of a planar picture (w wide), reading order or 2x2-merge order (merge2x2 != 0), pixels as mul * v + add
__global__ void k_patches(const float* __restrict__ chw, int w, int h, int P, int pw, int merge2x2, int nbx, float mul, float add, float* __restrict__ out) {
    const int t = blockIdx.x;
    int py, px;
    if (merge2x2) {
        const int b = t >> 2, r = t & 3;
        py = 2 * (b / nbx) + (r >> 1);
        px = 2 * (b % nbx) + (r & 1);
    } else {
        py = t / pw;
        px = t % pw;
    }
    const int PP = P * P, K0 = 3 * PP;
    const size_t plane = (size_t) w * h;
    for (int e = threadIdx.x; e < K0; e += blockDim.x) {
        const int c = e / PP, rem = e - c * PP, ky = rem / P, kx = rem % P;
        out[(size_t) t * K0 + e] = chw[c * plane + (size_t) (py * P + ky) * w + (size_t) px * P + kx] * mul + add;
    }
}

// x[t] += the x table's row of the token's column, then the y table's row of its row (T positions a table); tokens in reading order
__global__ void k_gemma_pos(float* __restrict__ x, const float* __restrict__ pos, int T, int pw, int D) {
    const int t = blockIdx.x;
    const float* tx = pos + (size_t) (t % pw) * D;
    const float* ty = pos + ((size_t) T + (size_t) (t / pw)) * D;
    float* xr = x + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) xr[i] = (xr[i] + tx[i]) + ty[i];
}

// out = x / sqrt(mean(x^2) + eps) * w (w may be null), into `kind`
__global__ void k_rms_cast(const float* __restrict__ x, const float* __restrict__ w, float eps, int D, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * D;
    const float* xr = x + base;
    if ((D & 3) == 0 && D <= 6144) {
        const int D4 = D >> 2;
        float4 reg[6];
        const float4* x4 = (const float4*) xr;
        float s = 0.0f;
        int idx = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 v = x4[i];
            reg[idx++] = v;
            s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float scale = rsqrtf(block_sum(s) / (float) D + eps);
        const float4* w4 = (const float4*) w;
        idx = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 v = reg[idx++];
            const float4 ww = w4 ? w4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const size_t o = base + (size_t) i * 4;
            store_kind(out, o + 0, v.x * scale * ww.x, kind);
            store_kind(out, o + 1, v.y * scale * ww.y, kind);
            store_kind(out, o + 2, v.z * scale * ww.z, kind);
            store_kind(out, o + 3, v.w * scale * ww.w, kind);
        }
        return;
    }
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += xr[i] * xr[i];
    const float scale = rsqrtf(block_sum(s) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) store_kind(out, base + i, w ? xr[i] * scale * w[i] : xr[i] * scale, kind);
}

// the joined q, k, v product of the tokens row0 .. (a row [q | k | v], 3D) -> per head: RMS norm (q and k weighted, v not), the rotary on q and k (the
// first half of a head by the token's column, the second by its row; NeoX pairs i, i + hd / 4), into F16 [N][D].  A warp a head (blockDim = 32 * heads).
__global__ void k_gemma_qkv(const float* __restrict__ y, const float* __restrict__ qn, const float* __restrict__ kn, int row0, int pw, int heads, int hd,
                            float theta_scale, float eps, uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int h = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (h >= heads) return;
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2, pairs = half / 2;
    const float* yq = y + (size_t) blockIdx.x * 3 * D;
    const float* yk = yq + D;
    const float* yv = yq + 2 * D;
    const size_t in = (size_t) h * hd, out = (size_t) t * D + (size_t) h * hd;
    float sq = 0.0f, sk = 0.0f, sv = 0.0f;
    for (int i = lane; i < hd; i += 32) { sq += yq[in + i] * yq[in + i]; sk += yk[in + i] * yk[in + i]; sv += yv[in + i] * yv[in + i]; }
    for (int o = 16; o > 0; o >>= 1) { sq += VIT_SHFL_XOR(sq, o); sk += VIT_SHFL_XOR(sk, o); sv += VIT_SHFL_XOR(sv, o); }
    const float rq = rsqrtf(sq / (float) hd + eps), rk = rsqrtf(sk / (float) hd + eps), rv = rsqrtf(sv / (float) hd + eps);
    for (int i = lane; i < hd; i += 32) v[out + i] = f_to_f16bits(yv[in + i] * rv);
    for (int p = lane; p < 2 * pairs; p += 32) {
        const int part = p / pairs, i = p % pairs, a = part * half + i, b = a + pairs;
        float sn, cs;
        sincosf((float) (part ? t / pw : t % pw) * powf(theta_scale, (float) i), &sn, &cs);
        const float q0 = yq[in + a] * rq * qn[a], q1 = yq[in + b] * rq * qn[b];
        const float k0 = yk[in + a] * rk * kn[a], k1 = yk[in + b] * rk * kn[b];
        q[out + a] = f_to_f16bits(q0 * cs - q1 * sn);
        q[out + b] = f_to_f16bits(q0 * sn + q1 * cs);
        k[out + a] = f_to_f16bits(k0 * cs - k1 * sn);
        k[out + b] = f_to_f16bits(k0 * sn + k1 * cs);
    }
}

// x[r] += RMS norm of y[r] * w
__global__ void k_rms_add(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ w, float eps, int D) {
    const size_t base = (size_t) blockIdx.x * D;
    if ((D & 3) == 0 && D <= 6144) {
        const int D4 = D >> 2;
        float4 reg[6];
        float4* x4 = (float4*) (x + base);
        const float4* y4 = (const float4*) (y + base);
        float s = 0.0f;
        int idx = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 v = y4[i];
            reg[idx++] = v;
            s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float scale = rsqrtf(block_sum(s) / (float) D + eps);
        const float4* w4 = (const float4*) w;
        idx = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 v = reg[idx++], ww = w4[i];
            float4 xv = x4[i];
            xv.x += v.x * scale * ww.x;
            xv.y += v.y * scale * ww.y;
            xv.z += v.z * scale * ww.z;
            xv.w += v.w * scale * ww.w;
            x4[i] = xv;
        }
        return;
    }
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += y[base + i] * y[base + i];
    const float scale = rsqrtf(block_sum(s) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[base + i] += y[base + i] * scale * w[i];
}

// Fused x[r] += RMS(y[r]) * post_w; out[r] = RMS(x[r]) * ln_w (into `kind`).
__global__ void k_rms_add_norm(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ post_w,
                               const float* __restrict__ ln_w, float eps, int D, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * D;
    if ((D & 3) == 0 && D <= 6144) {
        const int D4 = D >> 2;
        float4 reg[6];
        float4* x4 = (float4*) (x + base);
        const float4* y4 = (const float4*) (y + base);
        float s = 0.0f;
        int idx = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 v = y4[i];
            reg[idx++] = v;
            s += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
        }
        const float scale_y = rsqrtf(block_sum(s) / (float) D + eps);
        const float4* pw4 = (const float4*) post_w;
        float sx = 0.0f;
        idx = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 yv = reg[idx], pw = pw4[i];
            float4 xv = x4[i];
            xv.x += yv.x * scale_y * pw.x;
            xv.y += yv.y * scale_y * pw.y;
            xv.z += yv.z * scale_y * pw.z;
            xv.w += yv.w * scale_y * pw.w;
            x4[i] = xv;
            reg[idx++] = xv;
            sx += xv.x * xv.x + xv.y * xv.y + xv.z * xv.z + xv.w * xv.w;
        }
        const float scale_x = rsqrtf(block_sum(sx) / (float) D + eps);
        const float4* lw4 = (const float4*) ln_w;
        idx = 0;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            const float4 xv = reg[idx++];
            const float4 lw = lw4 ? lw4[i] : make_float4(1.0f, 1.0f, 1.0f, 1.0f);
            const size_t o = base + (size_t) i * 4;
            store_kind(out, o + 0, xv.x * scale_x * lw.x, kind);
            store_kind(out, o + 1, xv.y * scale_x * lw.y, kind);
            store_kind(out, o + 2, xv.z * scale_x * lw.z, kind);
            store_kind(out, o + 3, xv.w * scale_x * lw.w, kind);
        }
        return;
    }
    float s = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) s += y[base + i] * y[base + i];
    const float scale_y = rsqrtf(block_sum(s) / (float) D + eps);
    float sx = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const float v = x[base + i] + y[base + i] * scale_y * post_w[i];
        x[base + i] = v;
        sx += v * v;
    }
    const float scale_x = rsqrtf(block_sum(sx) / (float) D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) store_kind(out, base + i, ln_w ? x[base + i] * scale_x * ln_w[i] : x[base + i] * scale_x, kind);
}

// out = quick_gelu(gate) * up into `kind` (ggml's geglu_quick: x * sigmoid(1.702 x)), from the joined product's row [gate | up] (2n)
__global__ void k_geglu_quick_cast(const float* __restrict__ gu, int n, void* out, int kind) {
    const float* gate = gu + (size_t) blockIdx.x * 2 * n;
    const float* up = gate + n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float a = gate[i];
        store_kind(out, (size_t) blockIdx.x * n + i, a * (1.0f / (1.0f + expf(-1.702f * a))) * up[i], kind);
    }
}

// pooled token t0 + blockIdx.x of a grid ox wide: the mean of its pool x pool square of x (pw tokens a row) times sq, (- std_bias) * std_scale when
// given, RMS norm, into `kind`.  The token's values wait in dynamic shared memory (D floats).
__global__ void k_gemma_pool(const float* __restrict__ x, int pw, int pool, int ox, int t0, int D, float sq, const float* __restrict__ sb,
                             const float* __restrict__ ss, float eps, void* out, int kind) {
    extern __shared__ float pv[];
    const int t = t0 + blockIdx.x, by = (t / ox) * pool, bx = (t % ox) * pool;
    const float area = (float) (pool * pool);
    float s2 = 0.0f;
    for (int d = threadIdx.x; d < D; d += blockDim.x) {
        float s = 0.0f;
        for (int ky = 0; ky < pool; ++ky)
            for (int kx = 0; kx < pool; ++kx) s += x[((size_t) (by + ky) * pw + (size_t) (bx + kx)) * D + d];
        float p = s / area * sq;
        if (sb) p = (p - sb[d]) * ss[d];
        pv[d] = p;
        s2 += p * p;
    }
    const float scale = rsqrtf(block_sum(s2) / (float) D + eps);
    for (int d = threadIdx.x; d < D; d += blockDim.x) store_kind(out, (size_t) blockIdx.x * D + d, pv[d] * scale, kind);
}

// ---- MiniCPM-V 4.7's tower (minicpmv4_7; the CPU tower's encode_minicpmv has the maths step by step) ----

// x[t] = (x[t] + patch bias) + the position table's row of the patch's bucket: floor(T i / ph) * T + floor(T j / pw); patches in reading order
__global__ void k_mini_pos(float* __restrict__ x, const float* __restrict__ bias, const float* __restrict__ pos, int T, int pw, int ph, int D) {
    const int t = blockIdx.x, bi = (int) floor((double) T * (t / pw) / ph), bj = (int) floor((double) T * (t % pw) / pw);
    const float* pr = pos + ((size_t) bi * T + (size_t) bj) * D;
    float* xr = x + (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) xr[i] = (xr[i] + bias[i]) + pr[i];
}

// the joined q, k, v product of the tokens row0 .. (a row [q | k | v], 3D) plus its joined bias -> F16 [N][D] each, q times qscale
__global__ void k_mini_qkv(const float* __restrict__ y, const float* __restrict__ bias, int row0, int D, float qscale, uint16_t* __restrict__ q,
                           uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const float* yr = y + (size_t) blockIdx.x * 3 * D;
    const size_t out = (size_t) (row0 + blockIdx.x) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        q[out + i] = f_to_f16bits((yr[i] + bias[i]) * qscale);
        k[out + i] = f_to_f16bits(yr[D + i] + bias[D + i]);
        v[out + i] = f_to_f16bits(yr[2 * D + i] + bias[2 * D + i]);
    }
}

__device__ __forceinline__ float h16(const uint16_t* p, size_t i) { return __half2float(__ushort_as_half(p[i])); }

// the window merger's attention: softmax(q k^T) v inside each 2x2 window of a pw-wide patch grid (q scaled), F16 [N][D] in, float32 ctx [N][D] out.
// A block a window, a warp a head (blockDim = 32 * heads).
__global__ void k_window_attn(const uint16_t* __restrict__ q, const uint16_t* __restrict__ k, const uint16_t* __restrict__ v, int pw, int heads, int hd,
                              float* __restrict__ ctx) {
    const int h = threadIdx.x / 32, lane = threadIdx.x % 32;
    if (h >= heads) return;
    const int hw = pw / 2, wi = blockIdx.x / hw, wj = blockIdx.x % hw, D = heads * hd;
    const size_t at[4] = {(size_t) (2 * wi) * pw + 2 * wj, (size_t) (2 * wi) * pw + 2 * wj + 1, (size_t) (2 * wi + 1) * pw + 2 * wj,
                          (size_t) (2 * wi + 1) * pw + 2 * wj + 1};
    const size_t col = (size_t) h * hd;
    for (int a = 0; a < 4; ++a) {
        float s[4];
        for (int b = 0; b < 4; ++b) {
            float acc = 0.0f;
            for (int d = lane; d < hd; d += 32) acc += h16(q, at[a] * D + col + d) * h16(k, at[b] * D + col + d);
            for (int o = 16; o > 0; o >>= 1) acc += VIT_SHFL_XOR(acc, o);
            s[b] = acc;
        }
        const float mx = fmaxf(fmaxf(s[0], s[1]), fmaxf(s[2], s[3]));
        float sum = 0.0f;
        for (int b = 0; b < 4; ++b) { s[b] = expf(s[b] - mx); sum += s[b]; }
        for (int d = lane; d < hd; d += 32) {
            float acc = 0.0f;
            for (int b = 0; b < 4; ++b) acc += s[b] * h16(v, at[b] * D + col + d);
            ctx[at[a] * D + col + d] = acc / sum;
        }
    }
}

// the four rows of each 2x2 window of a gw-wide grid side by side (top left, top right, bottom left, bottom right): out [M][4D], window t in reading order
__global__ void k_gather4(const float* __restrict__ x, int gw, int D, float* __restrict__ out) {
    const int qw = gw / 2, t = blockIdx.x, i = t / qw, j = t % qw;
    const size_t at[4] = {(size_t) (2 * i) * gw + 2 * j, (size_t) (2 * i) * gw + 2 * j + 1, (size_t) (2 * i + 1) * gw + 2 * j, (size_t) (2 * i + 1) * gw + 2 * j + 1};
    for (int e = threadIdx.x; e < 4 * D; e += blockDim.x) out[(size_t) t * 4 * D + e] = x[at[e / D] * D + e % D];
}

// the downsample's output: x[r] = (y[r] + bias) + the mean of the four rows of cat[r] (((p0 + p1) + p2) + p3, then a quarter, as the graph adds them)
__global__ void k_ds_out(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, const float* __restrict__ cat, int D) {
    const size_t r = blockIdx.x;
    const float* c = cat + r * 4 * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[r * D + i] = (y[r * D + i] + bias[i]) + (((c[i] + c[D + i]) + c[2 * D + i]) + c[3 * D + i]) * 0.25f;
}

__device__ __forceinline__ float d_gelu_erf(float x) {
    return 0.5f * x * (1.0f + erff(x * 0.70710678118654752f));
}

// out = gelu_erf(y + bias) into `kind` (ggml's FFN_GELU_ERF: 0.5 x (1 + erf(x / sqrt 2)))
__global__ void k_bias_gelu_erf_cast(const float* __restrict__ y, const float* __restrict__ bias, int n, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * n;
    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        const float4* y4 = (const float4*) (y + base);
        const float4* b4 = (const float4*) bias;
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 yv = y4[i], bv = b4[i];
            const float g0 = d_gelu_erf(yv.x + bv.x), g1 = d_gelu_erf(yv.y + bv.y);
            const float g2 = d_gelu_erf(yv.z + bv.z), g3 = d_gelu_erf(yv.w + bv.w);
            if (kind == K_F16 || kind == K_HF) {
                uint2 u;
                u.x = (uint32_t) f_to_f16bits(g0) | ((uint32_t) f_to_f16bits(g1) << 16);
                u.y = (uint32_t) f_to_f16bits(g2) | ((uint32_t) f_to_f16bits(g3) << 16);
                ((uint2*) out)[(base >> 2) + i] = u;
            } else {
                const size_t o = base + (size_t) i * 4;
                store_kind(out, o + 0, g0, kind); store_kind(out, o + 1, g1, kind);
                store_kind(out, o + 2, g2, kind); store_kind(out, o + 3, g3, kind);
            }
        }
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) store_kind(out, base + i, d_gelu_erf(y[base + i] + bias[i]), kind);
}

// ---- Inkling 2 Mini's tower (inkling2v; the CPU tower's encode_inkling has the maths step by step) ----

// x[0] = the CLS row; x[1 + t] += the position table (G x G) resized to pw x ph as ggml_interpolate's bilinear does it (half-pixel centres), patches in
// reading order
__global__ void k_ink_pos(float* __restrict__ x, const float* __restrict__ cls, const float* __restrict__ pos, int G, int pw, int ph, int D) {
    if (blockIdx.x == 0) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) x[i] = cls[i];
        return;
    }
    const int t = blockIdx.x - 1, i0 = t % pw, i1 = t / pw;
    float* xr = x + (size_t) (1 + t) * D;
    if (pw == G && ph == G) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) xr[i] += pos[(size_t) t * D + i];
        return;
    }
    const float sf0 = (float) pw / G, sf1 = (float) ph / G;
    const float y = ((float) i1 + 0.5f) / sf1 - 0.5f, xx = ((float) i0 + 0.5f) / sf0 - 0.5f;
    int y0 = (int) floorf(y), x0 = (int) floorf(xx), y1 = y0 + 1, x1 = x0 + 1;
    y0 = max(0, min(y0, G - 1)); y1 = max(0, min(y1, G - 1));
    x0 = max(0, min(x0, G - 1)); x1 = max(0, min(x1, G - 1));
    const float dy = fmaxf(0.0f, fminf(y - (float) y0, 1.0f)), dx = fmaxf(0.0f, fminf(xx - (float) x0, 1.0f));
    const float* a = pos + ((size_t) y0 * G + x0) * D;
    const float* b = pos + ((size_t) y0 * G + x1) * D;
    const float* c = pos + ((size_t) y1 * G + x0) * D;
    const float* d = pos + ((size_t) y1 * G + x1) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        xr[i] += a[i] * (1 - dx) * (1 - dy) + b[i] * dx * (1 - dy) + c[i] * (1 - dx) * dy + d[i] * dx * dy;
}

// the joined q, k, v product of the rows row0 .. plus its joined bias -> F16 [N][D] each: the rotary on q and k (adjacent pairs; the first half of a
// head by the column + 1, the second by the row + 1, both 0 for the CLS row 0; the angle p * theta_scale^i grown by multiplication as ggml's), q times qscale
__global__ void k_ink_qkv(const float* __restrict__ y, const float* __restrict__ bias, int row0, int pw, int heads, int hd, float theta_scale, float qscale,
                          uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2, pairs = half / 2;
    const int px = t == 0 ? 0 : (t - 1) % pw + 1, py = t == 0 ? 0 : (t - 1) / pw + 1;
    __shared__ float sc_c0[64], sc_s0[64], sc_c1[64], sc_s1[64];
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const float f = powf(theta_scale, (float) p);
        sincosf((float) px * f, &sc_s0[p], &sc_c0[p]);
        sincosf((float) py * f, &sc_s1[p], &sc_c1[p]);
    }
    __syncthreads();
    const float* yr = y + (size_t) blockIdx.x * 3 * D;
    const size_t out = (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const int j = i % hd, part = j / half, jj = j % half, pair = jj >> 1, e0 = i - (jj & 1);
        const float c = part ? sc_c1[pair] : sc_c0[pair];
        const float s = part ? sc_s1[pair] : sc_s0[pair];
        const float q0 = yr[e0] + bias[e0], q1 = yr[e0 + 1] + bias[e0 + 1];
        const float k0 = yr[D + e0] + bias[D + e0], k1 = yr[D + e0 + 1] + bias[D + e0 + 1];
        const float qv = (jj & 1) ? q0 * s + q1 * c : q0 * c - q1 * s;
        const float kv = (jj & 1) ? k0 * s + k1 * c : k0 * c - k1 * s;
        q[out + i] = f_to_f16bits(qv * qscale);
        k[out + i] = f_to_f16bits(kv);
        v[out + i] = f_to_f16bits(yr[2 * D + i] + bias[2 * D + i]);
    }
}

// x[r] += (y[r] + bias) * ls: a layer scale on the output before the residual
__global__ void k_ls_res(float* __restrict__ x, const float* __restrict__ y, const float* __restrict__ bias, const float* __restrict__ ls, int D) {
    const size_t base = (size_t) blockIdx.x * D;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        float4* x4 = (float4*) (x + base);
        const float4* y4 = (const float4*) (y + base);
        const float4* b4 = (const float4*) bias;
        const float4* l4 = (const float4*) ls;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) {
            float4 xv = x4[i];
            const float4 yv = y4[i], bv = b4[i], lv = l4[i];
            xv.x += (yv.x + bv.x) * lv.x;
            xv.y += (yv.y + bv.y) * lv.y;
            xv.z += (yv.z + bv.z) * lv.z;
            xv.w += (yv.w + bv.w) * lv.w;
            x4[i] = xv;
        }
        return;
    }
    for (int i = threadIdx.x; i < D; i += blockDim.x) x[base + i] += (y[base + i] + bias[i]) * ls[i];
}

// #6470: Q8_0 block (34 bytes: IEEE fp16 scale d + 32 int8_t qs) -> 32 F16 values.
__global__ void k_dequant_q8_0_f16(const uint8_t* __restrict__ src, uint16_t* __restrict__ dst, size_t n_blocks) {
    const size_t total = n_blocks * 32;
    for (size_t idx = (size_t) blockIdx.x * blockDim.x + threadIdx.x; idx < total; idx += (size_t) gridDim.x * blockDim.x) {
        const size_t b = idx >> 5;
        const int j = (int) (idx & 31);
        const uint8_t* p = src + b * 34;
        const uint16_t h = (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8));
        const float d = __half2float(__ushort_as_half(h));
        const int8_t q = (int8_t) p[2 + j];
        dst[idx] = f_to_f16bits(d * (float) q);
    }
}


// ---- Pixtral's tower (pixtral; the CPU tower's encode_pixtral has the maths step by step) ----

// the joined q, k, v product of the rows row0 .. -> F16 [N][D] each: Pixtral's 2D rotary on q and k (adjacent pairs; the first half of a
// head turns with the patch row at the even frequencies theta^(-4j/HD), the second with its column at the odd frequencies
// theta^(-(4j+2)/HD)), q times qscale.  No biases.
__global__ void k_pix_qkv(const float* __restrict__ y, int row0, int pw, int heads, int hd, float theta, float qscale,
                          uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2, quarter = hd / 4;
    __shared__ float sc_r[64], ss_r[64], sc_c[64], ss_c[64];
    for (int j = threadIdx.x; j < quarter; j += blockDim.x) {
        const float fr = powf(theta, -4.0f * (float) j / (float) hd);
        const float fc = powf(theta, -(4.0f * (float) j + 2.0f) / (float) hd);
        sincosf((float) (t / pw) * fr, &ss_r[j], &sc_r[j]);
        sincosf((float) (t % pw) * fc, &ss_c[j], &sc_c[j]);
    }
    __syncthreads();
    const float* yr = y + (size_t) blockIdx.x * 3 * D;
    const size_t out = (size_t) t * D;
    for (int p = threadIdx.x; p < heads * half; p += blockDim.x) {
        const int h = p / half, pair = p % half, second = pair >= quarter, j = second ? pair - quarter : pair;
        const int e0 = h * hd + (second ? half : 0) + 2 * j;
        const float c = second ? sc_c[j] : sc_r[j], s = second ? ss_c[j] : ss_r[j];
        const float q0 = yr[e0], q1 = yr[e0 + 1], k0 = yr[D + e0], k1 = yr[D + e0 + 1];
        q[out + e0] = f_to_f16bits((q0 * c - q1 * s) * qscale);
        q[out + e0 + 1] = f_to_f16bits((q0 * s + q1 * c) * qscale);
        k[out + e0] = f_to_f16bits(k0 * c - k1 * s);
        k[out + e0 + 1] = f_to_f16bits(k0 * s + k1 * c);
    }
    for (int i = threadIdx.x; i < D; i += blockDim.x) v[out + i] = f_to_f16bits(yr[2 * D + i]);
}

// x += y (both [rows][D] float32)
__global__ void k_pix_add(float* __restrict__ x, const float* __restrict__ y, size_t n) {
    for (size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t) gridDim.x * blockDim.x) x[i] += y[i];
}

// out = silu(gate) * up into `kind`, from the joined product's row [gate | up] (2n) of each token
__global__ void k_pix_silu_gate_cast(const float* __restrict__ gu, int n, void* out, int kind) {
    const float* gate = gu + (size_t) blockIdx.x * 2 * n;
    const float* up = gate + n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) {
        const float a = gate[i];
        store_kind(out, (size_t) blockIdx.x * n + i, a / (1.0f + expf(-a)) * up[i], kind);
    }
}

// out = gelu_tanh(y) into `kind` (the pixtral projector's tanh GELU, no bias)
__global__ void k_pix_gelu_cast(const float* __restrict__ y, int n, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * n;
    for (int i = threadIdx.x; i < n; i += blockDim.x) store_kind(out, base + i, d_gelu_tanh(y[base + i]), kind);
}

// each KxK merged patch block of the patch grid gathered channel-major (ggml's im2col: channel after channel, ky outer, kx inner) into `out`
// [rn][K*K*D] for chunk rows [r0, r0 + rn), cast to `kind`.  x is the patch grid [pw*ph][D] in reading order; merged row m is (by, bx) = (m / ox, m % ox).
__global__ void k_pix_gather_cast(const float* __restrict__ x, int pw, int K, int D, int r0, void* out, int kind) {
    const int ox = pw / K, m = r0 + (int) blockIdx.x, by = m / ox, bx = m % ox;
    const int K2 = K * K, Kin = K2 * D;
    const size_t dstbase = (size_t) blockIdx.x * (size_t) Kin;
    for (int e = (int) threadIdx.x; e < Kin; e += (int) blockDim.x) {
        const int d = e / K2, r = e % K2, ky = r / K, kx = r % K;
        const int t = (by * K + ky) * pw + (bx * K + kx);
        store_kind(out, dstbase + (size_t) e, x[(size_t) t * (size_t) D + (size_t) d], kind);
    }
}

// ---- Meta Muse Glimmer 1.5 / 1.0 tower (muse-glimmer / muse-glimmer-1.5) ----

// x[t] += the square position table (G x G) resized bilinearly (half-pixel centres) to (pos_w, pos_h),
// where pos_w = swap_pos_wh ? ph : pw, pos_h = swap_pos_wh ? pw : ph.  Patches in raster order.
__global__ void k_muse_pos(float* __restrict__ x, const float* __restrict__ pos, int G, int pw, int ph, int swap_pos_wh, int D) {
    const int t = blockIdx.x;
    const int pos_w = swap_pos_wh ? ph : pw;
    const int pos_h = swap_pos_wh ? pw : ph;
    float* xr = x + (size_t) t * D;
    if (pos_w == G && pos_h == G) {
        for (int i = threadIdx.x; i < D; i += blockDim.x) xr[i] += pos[(size_t) t * D + i];
        return;
    }
    const int i0 = t % pos_w, i1 = t / pos_w;
    const float sf0 = (float) pos_w / G, sf1 = (float) pos_h / G;
    const float y = ((float) i1 + 0.5f) / sf1 - 0.5f, xx = ((float) i0 + 0.5f) / sf0 - 0.5f;
    int y0 = (int) floorf(y), x0 = (int) floorf(xx), y1 = y0 + 1, x1 = x0 + 1;
    y0 = max(0, min(y0, G - 1)); y1 = max(0, min(y1, G - 1));
    x0 = max(0, min(x0, G - 1)); x1 = max(0, min(x1, G - 1));
    const float dy = fmaxf(0.0f, fminf(y - (float) y0, 1.0f)), dx = fmaxf(0.0f, fminf(xx - (float) x0, 1.0f));
    const float* a = pos + ((size_t) y0 * G + x0) * D;
    const float* b = pos + ((size_t) y0 * G + x1) * D;
    const float* c = pos + ((size_t) y1 * G + x0) * D;
    const float* d = pos + ((size_t) y1 * G + x1) * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x)
        xr[i] += a[i] * (1.0f - dx) * (1.0f - dy) + b[i] * dx * (1.0f - dy) + c[i] * (1.0f - dx) * dy + d[i] * dx * dy;
}

// dst[row] = src[perm[row]], for sp_perm / inv_perm row permutation of [N][D] float32.
__global__ void k_muse_gather_rows(const float* __restrict__ src, const int32_t* __restrict__ perm, int D, float* __restrict__ dst) {
    const int row = blockIdx.x, srow = perm[row];
    const float* sr = src + (size_t) srow * D;
    float* dr = dst + (size_t) row * D;
    if ((D & 3) == 0) {
        const int D4 = D >> 2;
        const float4* s4 = (const float4*) sr;
        float4* d4 = (float4*) dr;
        for (int i = threadIdx.x; i < D4; i += blockDim.x) d4[i] = s4[i];
        return;
    }
    for (int i = threadIdx.x; i < D; i += blockDim.x) dr[i] = sr[i];
}

// Joined q, k, v product + bias -> F16 [N][D] each with 2D NORM RoPE using per-token 1-indexed (pos_w[t], pos_h[t]), q scaled by qscale.
__global__ void k_muse_qkv(const float* __restrict__ y, const float* __restrict__ bias,
                           const int32_t* __restrict__ pos_w, const int32_t* __restrict__ pos_h,
                           int row0, int heads, int hd, float theta_scale, float qscale,
                           uint16_t* __restrict__ q, uint16_t* __restrict__ k, uint16_t* __restrict__ v) {
    const int t = row0 + blockIdx.x, D = heads * hd, half = hd / 2, pairs = half / 2;
    const int px = pos_w[t], py = pos_h[t];
    __shared__ float sc_c0[64], sc_s0[64], sc_c1[64], sc_s1[64];
    for (int p = threadIdx.x; p < pairs; p += blockDim.x) {
        const float f = powf(theta_scale, (float) p);
        sincosf((float) px * f, &sc_s0[p], &sc_c0[p]);
        sincosf((float) py * f, &sc_s1[p], &sc_c1[p]);
    }
    __syncthreads();
    const float* yr = y + (size_t) blockIdx.x * 3 * D;
    const size_t out = (size_t) t * D;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        const int j = i % hd, part = j / half, jj = j % half, pair = jj >> 1, e0 = i - (jj & 1);
        const float c = part ? sc_c1[pair] : sc_c0[pair];
        const float s = part ? sc_s1[pair] : sc_s0[pair];
        const float q0 = yr[e0] + bias[e0], q1 = yr[e0 + 1] + bias[e0 + 1];
        const float k0 = yr[D + e0] + bias[D + e0], k1 = yr[D + e0 + 1] + bias[D + e0 + 1];
        const float qv = (jj & 1) ? q0 * s + q1 * c : q0 * c - q1 * s;
        const float kv = (jj & 1) ? k0 * s + k1 * c : k0 * c - k1 * s;
        q[out + i] = f_to_f16bits(qv * qscale);
        k[out + i] = f_to_f16bits(kv);
        v[out + i] = f_to_f16bits(yr[2 * D + i] + bias[2 * D + i]);
    }
}

// Channel-outer, spatial-inner K x K pixel shuffle for chunk rows [r0, r0 + rn), cast directly into `kind`:
// out[(m - r0) * (D * K^2) + c * K^2 + (ry * K + rx)] = x[((oy_i * K + ry) * pw + (ox_i * K + rx)) * D + c].
__global__ void k_muse_pixel_shuffle(const float* __restrict__ x, int pw, int K, int D, int r0, void* out, int kind) {
    const int ox = pw / K, m = r0 + (int) blockIdx.x, oy_i = m / ox, ox_i = m % ox;
    const int K2 = K * K, Kin = D * K2;
    const size_t dstbase = (size_t) blockIdx.x * (size_t) Kin;
    for (int e = (int) threadIdx.x; e < Kin; e += (int) blockDim.x) {
        const int c = e / K2, s = e % K2, ry = s / K, rx = s % K;
        const int p = (oy_i * K + ry) * pw + (ox_i * K + rx);
        store_kind(out, dstbase + (size_t) e, x[(size_t) p * (size_t) D + (size_t) c], kind);
    }
}

// out = gelu_erf(y) into `kind` (bias-less erf GELU for Muse Glimmer's mm.0 and mm.1)
__global__ void k_gelu_erf_cast(const float* __restrict__ y, int n, void* out, int kind) {
    const size_t base = (size_t) blockIdx.x * n;
    if ((n & 3) == 0) {
        const int n4 = n >> 2;
        const float4* y4 = (const float4*) (y + base);
        for (int i = threadIdx.x; i < n4; i += blockDim.x) {
            const float4 yv = y4[i];
            const float g0 = d_gelu_erf(yv.x), g1 = d_gelu_erf(yv.y);
            const float g2 = d_gelu_erf(yv.z), g3 = d_gelu_erf(yv.w);
            if (kind == K_F16 || kind == K_HF) {
                const float c0 = kind == K_HF ? f16_clamp(g0) : g0;
                const float c1 = kind == K_HF ? f16_clamp(g1) : g1;
                const float c2 = kind == K_HF ? f16_clamp(g2) : g2;
                const float c3 = kind == K_HF ? f16_clamp(g3) : g3;
                uint2 u;
                u.x = (uint32_t) f_to_f16bits(c0) | ((uint32_t) f_to_f16bits(c1) << 16);
                u.y = (uint32_t) f_to_f16bits(c2) | ((uint32_t) f_to_f16bits(c3) << 16);
                ((uint2*) out)[(base >> 2) + i] = u;
            } else {
                const size_t o = base + (size_t) i * 4;
                store_kind(out, o + 0, g0, kind); store_kind(out, o + 1, g1, kind);
                store_kind(out, o + 2, g2, kind); store_kind(out, o + 3, g3, kind);
            }
        }
        return;
    }
    for (int i = threadIdx.x; i < n; i += blockDim.x) store_kind(out, base + i, d_gelu_erf(y[base + i]), kind);
}

// ---- host side ----
uint16_t host_f32_to_bf16(float f) {
    uint32_t u;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7fffffffu) > 0x7f800000u) return (uint16_t) ((u >> 16) | 0x40);
    u += 0x7fffu + ((u >> 16) & 1u);
    return (uint16_t) (u >> 16);
}

uint16_t host_f32_to_f16(float f) {
    const __half h = __float2half_rn(f);
    uint16_t u;
    std::memcpy(&u, &h, 2);
    return u;
}

}  // namespace

struct VitGpuImpl {
    VitGeometry g;
    int device = 0;
    cublasHandle_t blas = nullptr;
    std::vector<void*> allocs;      // every device allocation (weights and work buffers), freed in the destructor
    size_t bytes = 0, work_bytes = 0;
    std::vector<void*> work;        // the work buffers (a prefix of allocs is weights, the rest are these)
    size_t n_weight_allocs = 0;

    float *patch_w = nullptr, *patch_b = nullptr, *pos = nullptr, *post_w = nullptr, *post_b = nullptr, *mm0_b = nullptr, *mm2_b = nullptr;
    DevW mm0, mm1, mm2;
    std::vector<DevLayer> layers;
    struct DevGemma {     // gemma4v: RMS norm weights, the per-head q / k norms, no biases; q, k, v one matrix and gate, up one (one product each)
        float *ln1 = nullptr, *ln2 = nullptr, *attn_post = nullptr, *ffn_post = nullptr, *q_norm = nullptr, *k_norm = nullptr;
        DevW qkv, o, gu, down;
    };
    std::vector<DevGemma> glayers;
    float *std_bias = nullptr, *std_scale = nullptr;
    DevW proj;                       // gemma4v: mm.input_projection
    bool gemma() const { return g.projector == "gemma4v"; }
    struct DevPix {       // pixtral: RMS norm weights, no biases, joined q/k/v and gate/up products, SiLU-gated FFN
        float *ln1 = nullptr, *ln2 = nullptr;
        DevW qkv, o, gu, down;
    };
    std::vector<DevPix> players;
    float *pix_pre_w = nullptr, *pix_in_norm = nullptr;
    DevW pix_pm, pix_mm1, pix_mm2;
    std::vector<float> pix_img_break;   // host copy of v.token_embd.img_break (empty when the file has none)
    bool pixtral() const { return g.projector == "pixtral"; }
    // minicpmv4_7: the layers are `layers` (q, k, v joined into qkv, their biases into qkv_b); wm the window merger's attention (ln1, qkv, o)
    DevLayer wm;
    float *ds_ln_w = nullptr, *ds_ln_b = nullptr, *ds_up_b = nullptr, *ds_down_b = nullptr, *mmn_w = nullptr, *mmn_b = nullptr, *mm_up_b = nullptr,
          *mm_down_b = nullptr;
    DevW ds_up, ds_down, mm_up, mm_down;
#if !defined(STRATA_VIT_HIP)
    // Opt-in CUDA vision fast path (STRATA_VIT_CUDA_FAST=1): 8-warp BQ=128 FA with direct F16 output,
    // skip dead d_S when fused attention is active, and GPU bit-exact bicubic resize + pad + normalise + patchify.
    bool cuda_fast = false;
    bool h_pin_busy = false;
    // the fused attention: fa_wmma_hdp -1 not asked yet, else the padded head size set up (0: not here; STRATA_VIT_FA_WMMA=0: never); fa_mma
    // k_attn_fa_mma (8.0 and newer; STRATA_VIT_FA_MMA=0: k_attn_fa_wmma there too), else fa_wmma_bk the key tile of k_attn_fa_wmma
    int fa_wmma_hdp = -1, fa_wmma_bk = 0;
    bool fa_mma = false;
    void probe_fa_wmma(int HD) {
        const int hdp = (HD + 15) / 16 * 16;
        if (fa_wmma_hdp >= 0) return;
        fa_wmma_hdp = 0;
        const char* e = std::getenv("STRATA_VIT_FA_WMMA");
        const char* em = std::getenv("STRATA_VIT_FA_MMA");
        int major = 0, optin = 0;
        if (!(e && std::atoi(e) == 0) && HD % 8 == 0 && hdp >= 64 && hdp <= 128 &&
            cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
            cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, device) == cudaSuccess && major >= 7) {
            fa_mma = major >= 8 && !(em && std::atoi(em) == 0);
            if (fa_mma) fa_wmma_bk = kFaMmaBK;
            else switch (hdp) {
                case 64: fa_wmma_bk = fa_wmma_pick<64>(optin); break;
                case 80: fa_wmma_bk = fa_wmma_pick<80>(optin); break;
                case 96: fa_wmma_bk = fa_wmma_pick<96>(optin); break;
                case 112: fa_wmma_bk = fa_wmma_pick<112>(optin); break;
                default: fa_wmma_bk = fa_wmma_pick<128>(optin); break;
            }
            if (fa_wmma_bk > 0) fa_wmma_hdp = hdp;
        }
        (void) cudaGetLastError();
    }
    // the fused attention of every head over [offset, offset + len) into d_ctx; false: not here (the caller takes the batched products)
    bool attend_fa_wmma_range(int offset, int len, int D, int H, int HD) {
        const int hdp = (HD + 15) / 16 * 16;
        probe_fa_wmma(HD);
        if (fa_wmma_hdp != hdp) return false;
        const dim3 grid((unsigned) ((len + kFaBQ - 1) / kFaBQ), (unsigned) H);
        const __half* q = (const __half*) (d_q16 + (size_t) offset * D);
        const __half* k = (const __half*) (d_k16 + (size_t) offset * D);
        const __half* v = (const __half*) (d_v16 + (size_t) offset * D);
        float* out = d_ctx + (size_t) offset * D;
        if (fa_mma) switch (hdp) {
            case 64: fa_mma_launch<64>(grid, q, k, v, out, len, D, HD); break;
            case 80: fa_mma_launch<80>(grid, q, k, v, out, len, D, HD); break;
            case 96: fa_mma_launch<96>(grid, q, k, v, out, len, D, HD); break;
            case 112: fa_mma_launch<112>(grid, q, k, v, out, len, D, HD); break;
            default: fa_mma_launch<128>(grid, q, k, v, out, len, D, HD); break;
        }
        else switch (hdp) {
            case 64: fa_wmma_launch<64>(fa_wmma_bk, grid, q, k, v, out, len, D, HD); break;
            case 80: fa_wmma_launch<80>(fa_wmma_bk, grid, q, k, v, out, len, D, HD); break;
            case 96: fa_wmma_launch<96>(fa_wmma_bk, grid, q, k, v, out, len, D, HD); break;
            case 112: fa_wmma_launch<112>(fa_wmma_bk, grid, q, k, v, out, len, D, HD); break;
            default: fa_wmma_launch<128>(fa_wmma_bk, grid, q, k, v, out, len, D, HD); break;
        }
        return true;
    }
    bool attend_fa_wmma(int N, int D, int H, int HD) { return attend_fa_wmma_range(0, N, D, H, HD); }
    bool attend_fa_wmma_ex_range(int offset, int len, int D, int H, int HD, void* f16_out_or_null) {
        const int hdp = (HD + 15) / 16 * 16;
        probe_fa_wmma(HD);
        if (fa_wmma_hdp != hdp) return false;
        if (len <= 0) return true;
        if (cuda_fast && fa_mma && (hdp == 64 || hdp == 80)) {
            const dim3 grid((unsigned) ((len + kFaMmaBQ128 - 1) / kFaMmaBQ128), (unsigned) H);
            const __half* q = (const __half*) (d_q16 + (size_t) offset * D);
            const __half* k = (const __half*) (d_k16 + (size_t) offset * D);
            const __half* v = (const __half*) (d_v16 + (size_t) offset * D);
            if (f16_out_or_null) {
                void* out16 = static_cast<uint16_t*>(f16_out_or_null) + (size_t) offset * D;
                if (hdp == 64) k_attn_fa_mma_bq128<64, true><<<grid, 32 * kFaMmaWarps128, fa_mma_bq128_smem<64>()>>>(q, k, v, out16, len, D, HD);
                else k_attn_fa_mma_bq128<80, true><<<grid, 32 * kFaMmaWarps128, fa_mma_bq128_smem<80>()>>>(q, k, v, out16, len, D, HD);
            } else {
                float* out = d_ctx + (size_t) offset * D;
                if (hdp == 64) k_attn_fa_mma_bq128<64, false><<<grid, 32 * kFaMmaWarps128, fa_mma_bq128_smem<64>()>>>(q, k, v, out, len, D, HD);
                else k_attn_fa_mma_bq128<80, false><<<grid, 32 * kFaMmaWarps128, fa_mma_bq128_smem<80>()>>>(q, k, v, out, len, D, HD);
            }
            return true;
        }
        if (f16_out_or_null != nullptr) return false;
        return attend_fa_wmma_range(offset, len, D, H, HD);
    }
    bool attend_fa_wmma_ex(int N, int D, int H, int HD, void* f16_out_or_null) {
        return attend_fa_wmma_ex_range(0, N, D, H, HD, f16_out_or_null);
    }
#endif
    bool attend_range(int offset, int len, std::string& err);
    bool attend(int N, std::string& err) { return attend_range(0, N, err); }
    bool encode_qwen_from_patches(int N, int pw, int ph, int nbx, std::vector<float>& rows, int& nx, int& ny, double pmark_in, double pt0_ms, std::string& err);
    bool load_gemma4(const Gguf& gg, std::string& err);
    bool encode_gemma4(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err);
    bool load_minicpmv(const Gguf& gg, std::string& err);
    bool encode_minicpmv(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err);
    // inkling2v: the layers are `layers` (q, k, v joined into qkv, their biases into qkv_b) with their layer scales in ls1 / ls2; cls the CLS row (its
    // embedding plus its position), pre_w / pre_b the first norm, mm0 / mm2 mm.1 / mm.2 with mm0_b / mm2_b their biases (zeros where the file has none)
    std::vector<float*> ls1, ls2;
    float *cls = nullptr, *pre_w = nullptr, *pre_b = nullptr;
    bool load_inkling(const Gguf& gg, std::string& err);
    bool encode_inkling(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err);
    bool load_pixtral(const Gguf& gg, std::string& err);
    bool encode_pixtral(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err);
    bool load_muse_glimmer(const Gguf& gg, std::string& err);
    bool encode_muse_glimmer(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err);
    int32_t *d_perm = nullptr, *d_inv_perm = nullptr, *d_pos_w = nullptr, *d_pos_h = nullptr;   // muse-glimmer window perm & RoPE coords
    bool q8_expand = false;           // STRATA_VIT_Q8_EXPAND=1: opt out of compact Q8_0 weight storage (#6470)
    uint16_t* d_q8_f16 = nullptr;     // shared F16 dequant scratch for compact Q8_0 weight matrices (#6470)
    size_t q8_scratch_elems = 0;

    int cap_patches = 0;
    // Work buffers, sized for cap_patches patches N (D = width).  The GPU memory is what a reader costs next to the engine, so the matrix products run in
    // chunks of kRows tokens: only the residual stream, the attention context and the 16-bit q, k, v and GEMM input are N rows long.
    float *d_x = nullptr, *d_ctx = nullptr, *d_y = nullptr, *d_out = nullptr;   // d_x: residual [N][D]; d_ctx: attention context [N][D] (also the patch matrix, and d_out the
                                                                                 // projector's output at the end); d_y: one chunk's product [kRows][max(3D, ffn, merger)]
    uint16_t *d_a = nullptr, *d_f16 = nullptr;                    // a chunk's GEMM input in its 16-bit kind [kRows][D]; the activated FFN / merger hidden of a chunk [kRows][max(ffn, merger)]
    uint16_t *d_q16 = nullptr, *d_k16 = nullptr, *d_v16 = nullptr;   // q (scaled by 1/sqrt(head size)), k, v [N][D], F16
    uint16_t* d_S = nullptr;       // the scores of a chunk of queries for every head, F16; the softmax turns them into the probabilities in place
    size_t sp_elems = 0;
    // rows per chunk of the matrix products (STRATA_VIT_ROWS overrides: a diagnostic).  4,096: with 512 a 1,377-patch Gemma 4 picture spent 100 ms in its
    // products on an RTX PRO 6000, with 8,192 51 ms (mtmd's whole encode: 45 ms); 4,096 rows are about 100 MB (Qwen) to 190 MB (Gemma 4) of work buffers
    int kRows = 4096;
    size_t kScoreElems = (size_t) 8 << 20;     // scores per attention chunk, 8M: 16 MB of F16 (STRATA_VIT_SCORES, in M elements, overrides)
    size_t kScoreElemsLarge = (size_t) 512 << 20;   // the chunk above 16,384 patches: 512M scores, 1 GB of F16 (see size_buffers)
    bool scores_env = false;                   // STRATA_VIT_SCORES was given: one size for every picture
    // Above 16,384 patches a score row is padded to a multiple of 64 elements and the queries of an attention chunk are a multiple of 64: with the
    // picture's own row length (limit_7000x5000.png, 65,232 patches: 514 queries per chunk, rows not 128-byte aligned) the A4000 took 108.1 s against
    // 80.3 s aligned, while 65,536 patches took 80.9 s (RESULTS-OWN-3V.md 16.2).  Up to 16,384 patches: 8 and no rounding, as before.
    // STRATA_VIT_NPAD / STRATA_VIT_QALIGN (diagnostics) set both for every picture.
    int n_pad = 0, q_align = 0;      // 0: the rule above
    int pad_for(size_t n) const { return n_pad ? n_pad : n > 16384 ? 64 : 8; }
    int align_for(size_t n) const { return q_align ? q_align : n > 16384 ? 64 : 1; }
    size_t padded(size_t n) const { const size_t p = (size_t) pad_for(n); return (n + p - 1) / p * p; }
    // BF16 matrices as F16 with F16 inputs (K_HF) on every CUDA and HIP card, Pascal and gfx1151 (Strix Halo, since 0.2.16) included.  Pascal needs one of the F16 kinds: cuBLAS has no fast BF16 kernel there (a P100 spent 645 ms of a 1,024-token picture in
    // magma_sgemmEx for BF16 against 497 ms with F16 inputs; the 12-token picture 44 ms against 15; RESULTS-OWN-3V.md 16.1).  P100, 16 pictures against the
    // float32 reference: K_HF no token under cosine 0.99 (smallest 0.9970), K_BH 44 under 0.99 (smallest 0.866), the same encode time (13.23 against 13.24 s),
    // loaded in 0.6 against 1.5 s (K_BH converts on the host).  STRATA_VIT_BF16_AS_F16 (a diagnostic) overrides: 0 = BF16 as stored (K_BF16), 1 = K_BH,
    // 2 = K_HF (vit_gpu_bf16_mode in vit_f16.h).
    int bf16_mode = BF16_TO_F16;
    struct F16Note { std::string name; Kind kind; Bf16F16Count c; long long n; };
    std::vector<F16Note> f16_notes;   // per BF16 matrix in K_HF mode: the kind it got and its counts (printed under STRATA_TRACE)

#if defined(STRATA_VIT_HIPBLASLT)
    // hipBLASLt (HIP builds that found it).  STRATA_VIT_LT=1: the 16-bit weight products; STRATA_VIT_LT_ATT=1: the two batched attention products;
    // STRATA_VIT_LT_SOL=<id>: that solution for the weight products instead of hipBLASLt's first heuristic answer; STRATA_VIT_LT_VERBOSE=1: the solution
    // of every new shape and a summary on stderr.  The solution of a shape is chosen once per process, by id or as the heuristic's first answer that fits
    // the workspace, never by timing, so two processes take the same kernels.  A shape hipBLASLt cannot run goes to hipBLAS as before.
    struct LtPlan {
        bool ok = false;
        int sol = -1;
        hipblasLtMatmulAlgo_t algo{};
        hipblasLtMatmulDesc_t op = nullptr;
        hipblasLtMatrixLayout_t a = nullptr, b = nullptr, c = nullptr;
    };
    using LtKey = std::tuple<int, int, int, int, int, int, int, int, int, int, int, int, long long, long long, long long>;
    hipblasLtHandle_t lt = nullptr;
    void* lt_ws = nullptr;
    size_t lt_ws_bytes = (size_t) 32 << 20;
    bool lt_weights = false, lt_att = false, lt_verbose = false;
    int lt_sol = -1;
    std::map<LtKey, LtPlan> lt_plans;
    unsigned long long lt_launches = 0, lt_fallbacks = 0;

    static hipblasLtMatrixLayout_t lt_layout(hipDataType t, int rows, int cols, int ld, int batch, long long stride) {
        hipblasLtMatrixLayout_t l = nullptr;
        if (hipblasLtMatrixLayoutCreate(&l, t, rows, cols, ld) != HIPBLAS_STATUS_SUCCESS) return nullptr;
        if (batch > 1) {
            const int32_t bc = batch;
            const int64_t st = stride;
            if (hipblasLtMatrixLayoutSetAttribute(l, HIPBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)) != HIPBLAS_STATUS_SUCCESS ||
                hipblasLtMatrixLayoutSetAttribute(l, HIPBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &st, sizeof(st)) != HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatrixLayoutDestroy(l);
                return nullptr;
            }
        }
        return l;
    }
    static void lt_free(LtPlan& p) {
        if (p.op) hipblasLtMatmulDescDestroy(p.op);
        if (p.a) hipblasLtMatrixLayoutDestroy(p.a);
        if (p.b) hipblasLtMatrixLayoutDestroy(p.b);
        if (p.c) hipblasLtMatrixLayoutDestroy(p.c);
        p = LtPlan{};
    }
    // the descriptors and the solution of one call shape (made once, kept for the reader's life)
    LtPlan& lt_plan(bool ta, bool tb, int m, int n, int k, hipDataType at, int lda, long long sa, hipDataType bt, int ldb, long long sb, hipDataType ct, int ldc,
                    long long sc, int batch, int sol) {
        const LtKey key{(int) ta, (int) tb, m, n, k, (int) at, (int) bt, (int) ct, lda, ldb, ldc, batch, sa, sb, sc};
        auto it = lt_plans.find(key);
        if (it != lt_plans.end()) return it->second;
        LtPlan& p = lt_plans[key];
        const hipblasOperation_t oa = ta ? HIPBLAS_OP_T : HIPBLAS_OP_N, ob = tb ? HIPBLAS_OP_T : HIPBLAS_OP_N;
        if (hipblasLtMatmulDescCreate(&p.op, HIPBLAS_COMPUTE_32F, HIP_R_32F) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSA, &oa, sizeof(oa)) != HIPBLAS_STATUS_SUCCESS ||
            hipblasLtMatmulDescSetAttribute(p.op, HIPBLASLT_MATMUL_DESC_TRANSB, &ob, sizeof(ob)) != HIPBLAS_STATUS_SUCCESS ||
            !(p.a = lt_layout(at, ta ? k : m, ta ? m : k, lda, batch, sa)) || !(p.b = lt_layout(bt, tb ? n : k, tb ? k : n, ldb, batch, sb)) ||
            !(p.c = lt_layout(ct, m, n, ldc, batch, sc))) {
            lt_free(p);
            return p;
        }
        const float alpha = 1.0f, beta = 0.0f;
        size_t need = 0;
        if (sol >= 0) {      // a given solution id
            std::vector<int> ids{sol};
            std::vector<hipblasLtMatmulHeuristicResult_t> r;
            if (hipblaslt_ext::getAlgosFromIndex(lt, ids, r) == HIPBLAS_STATUS_SUCCESS && !r.empty() && r.front().state == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulAlgo_t algo = r.front().algo;
                if (hipblaslt_ext::matmulIsAlgoSupported(lt, p.op, &alpha, p.a, p.b, &beta, p.c, p.c, algo, need) == HIPBLAS_STATUS_SUCCESS &&
                    need <= lt_ws_bytes) {
                    p.algo = algo;
                    p.ok = true;
                }
            }
        } else {             // hipBLASLt's first heuristic answer that fits the workspace
            hipblasLtMatmulPreference_t pref = nullptr;
            const uint64_t ws = lt_ws_bytes;
            if (hipblasLtMatmulPreferenceCreate(&pref) == HIPBLAS_STATUS_SUCCESS &&
                hipblasLtMatmulPreferenceSetAttribute(pref, HIPBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws, sizeof(ws)) == HIPBLAS_STATUS_SUCCESS) {
                hipblasLtMatmulHeuristicResult_t r[8];
                int got = 0;
                if (hipblasLtMatmulAlgoGetHeuristic(lt, p.op, p.a, p.b, p.c, p.c, pref, 8, r, &got) == HIPBLAS_STATUS_SUCCESS)
                    for (int i = 0; i < got && !p.ok; ++i)
                        if (r[i].state == HIPBLAS_STATUS_SUCCESS && r[i].workspaceSize <= lt_ws_bytes) {
                            p.algo = r[i].algo;
                            need = r[i].workspaceSize;
                            p.ok = true;
                        }
            }
            if (pref) hipblasLtMatmulPreferenceDestroy(pref);
        }
        if (p.ok) p.sol = hipblaslt_ext::getIndexFromAlgo(p.algo);
        if (lt_verbose)
            std::fprintf(stderr, "vit-lt: %s%s m=%d n=%d k=%d types=%d/%d/%d batch=%d -> %s %d (workspace %zu)\n", ta ? "T" : "N", tb ? "T" : "N", m, n, k, (int) at,
                         (int) bt, (int) ct, batch, p.ok ? "solution" : "hipBLAS, no solution", p.sol, need);
        if (!p.ok) { lt_free(p); p.ok = false; }
        return p;
    }
    // the product through hipBLASLt; false: not run (the caller uses hipBLAS)
    bool lt_mm(bool ta, bool tb, int m, int n, int k, const void* A, cudaDataType_t at, int lda, long long sa, const void* B, cudaDataType_t bt, int ldb,
               long long sb, void* C, cudaDataType_t ct, int ldc, long long sc, int batch, int sol) {
        LtPlan& p = lt_plan(ta, tb, m, n, k, at, lda, sa, bt, ldb, sb, ct, ldc, sc, batch, sol);
        if (!p.ok) { ++lt_fallbacks; return false; }
        const float alpha = 1.0f, beta = 0.0f;
        if (hipblasLtMatmul(lt, p.op, &alpha, A, p.a, B, p.b, &beta, C, p.c, C, p.c, &p.algo, lt_ws, lt_ws_bytes, nullptr) != HIPBLAS_STATUS_SUCCESS) {
            std::fprintf(stderr, "vit-lt: the hipBLASLt product failed (m=%d n=%d k=%d batch=%d); hipBLAS from now on for this shape\n", m, n, k, batch);
            lt_free(p);
            p.ok = false;
            ++lt_fallbacks;
            return false;
        }
        ++lt_launches;
        return true;
    }
    void lt_setup() {
        auto on = [](const char* name) { const char* e = std::getenv(name); return e && std::atoi(e) != 0; };
        lt_weights = on("STRATA_VIT_LT");
        lt_att = on("STRATA_VIT_LT_ATT");
        lt_verbose = on("STRATA_VIT_LT_VERBOSE");
        if (const char* e = std::getenv("STRATA_VIT_LT_SOL")) lt_sol = std::atoi(e);
        if (!lt_weights && !lt_att) return;
        if (hipblasLtCreate(&lt) != HIPBLAS_STATUS_SUCCESS || cudaMalloc(&lt_ws, lt_ws_bytes) != cudaSuccess) {
            (void) cudaGetLastError();
            std::fprintf(stderr, "vit-lt: hipBLASLt is not usable here; hipBLAS for every product\n");
            if (lt) { hipblasLtDestroy(lt); lt = nullptr; }
            lt_ws = nullptr;
            lt_weights = lt_att = false;
            return;
        }
        std::fprintf(stderr, "vit-lt: hipBLASLt for %s%s%s (solution %s)\n", lt_weights ? "the weight products" : "", lt_weights && lt_att ? " and " : "",
                     lt_att ? "the attention products" : "", lt_sol >= 0 ? std::to_string(lt_sol).c_str() : "heuristic");
    }
    void lt_close() {
        for (auto& kv : lt_plans) lt_free(kv.second);
        lt_plans.clear();
        if (lt_ws) (void) cudaFree(lt_ws);
        if (lt) hipblasLtDestroy(lt);
        if (lt_verbose && (lt_launches || lt_fallbacks))
            std::fprintf(stderr, "vit-lt: %llu hipBLASLt products, %llu by hipBLAS\n", lt_launches, lt_fallbacks);
        lt = nullptr;
        lt_ws = nullptr;
    }
#endif

#if defined(STRATA_VIT_HIP)
    // STRATA_VIT_HPA16=1 (on by default on gfx1151 only, see VitGpu::load): the 16-bit weight products ask rocBLAS for a 16-bit RESULT with float32 accumulation (BF16 -> BF16 and F16 -> F16,
    // compute 32F: rocBLAS's BB_HPA / HH_HPA kernels), then widen it to float32.  On gfx110x and gfx1151 the Windows ROCm package's rocBLAS has tuned kernels
    // for those types and only its generic fallback kernels for BF16 / F16 -> F32 (BS_HPA / HS_HPA), which our products asked for (lane COVER 11-11,
    // phaseA-tests\par\RESULTS-COVER.md); mtmd's reader asks for the 16-bit result there.  STRATA_VIT_HPA16_ATT=1: the same for the attention's P*V product
    // (F16 -> F16, float32 accumulation; the score product S is F16 -> F16 already).  The result is the float32 sum rounded once to 16 bits.
    bool hpa16 = false, hpa16_att = false;
    // [DRAFT, status: research] STRATA_VIT_FA (on by default on gfx1151 only, see VitGpu::load; =1 asks for it on another gfx11 card, =0 turns it off): the fused attention
    // k_attn_fa_gfx11 on gfx11 cards (wave32).  A launch takes at most fa_units query x key x head
    // triples (STRATA_VIT_FA_UNITS overrides): 2^29, measured on the 780M with the first version at about 1.4 TFLOP/s as about 110 ms, so far
    // from the Windows GPU timeout of 2 s on any gfx11 card, also at the 16,384-token limit (65,232 patches: about 130 launches a layer).  With STRATA_VIT_PROF the longest launch of an encode is printed.
    bool fa = false;
    long long fa_units = 1LL << 29;
    double fa_longest_ms = 0.0;
    uint16_t *d_y16 = nullptr, *d_pv16 = nullptr;     // the 16-bit results (sized with the work buffers when the switch is on)
    size_t y16_elems = 0, pv16_elems = 0;
#endif

    // C = alpha * op(A) * op(B), batched, column-major as the BLAS wants it
    bool bgemm(bool ta, bool tb, int m, int n, int k, const void* A, cudaDataType_t at, int lda, long long sa, const void* B, cudaDataType_t bt, int ldb,
               long long sb, void* C, cudaDataType_t ct, int ldc, long long sc, int batch, std::string& err) {
#if defined(STRATA_VIT_HIPBLASLT)
        if (lt_att && lt_mm(ta, tb, m, n, k, A, at, lda, sa, B, bt, ldb, sb, C, ct, ldc, sc, batch, -1)) return true;
#endif
#if defined(STRATA_VIT_HIP)
        // a float32 result whose batches tile its rows (P*V: the heads side by side in a row of the context): 16-bit result, then widened
        if (hpa16_att && ct == CUDA_R_32F && at == CUDA_R_16F && bt == CUDA_R_16F && (long long) batch * sc == ldc && m <= ldc &&
            (size_t) n * ldc <= pv16_elems) {
            const float alpha = 1.0f, beta = 0.0f;
            const cublasStatus_t s = cublasGemmStridedBatchedEx(blas, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &alpha, A, at, lda,
                                                                sa, B, bt, ldb, sb, &beta, d_pv16, CUDA_R_16F, ldc, sc, batch, VIT_COMPUTE_32F, VIT_GEMM_DEFAULT);
            if (s != CUBLAS_STATUS_SUCCESS) { err = "the batched BLAS product failed (status " + std::to_string((int) s) + ")"; return false; }
            const size_t cnt = (size_t) n * ldc;
            k_widen16<<<blocks_for(cnt), 256>>>(d_pv16, cnt, (float*) C, (int) K_F16);
            return true;
        }
#endif
        const float alpha = 1.0f, beta = 0.0f;
        const cublasStatus_t s = cublasGemmStridedBatchedEx(blas, ta ? CUBLAS_OP_T : CUBLAS_OP_N, tb ? CUBLAS_OP_T : CUBLAS_OP_N, m, n, k, &alpha, A, at, lda, sa,
                                                            B, bt, ldb, sb, &beta, C, ct, ldc, sc, batch, VIT_COMPUTE_32F, VIT_GEMM_DEFAULT);
        if (s != CUBLAS_STATUS_SUCCESS) { err = "the batched BLAS product failed (status " + std::to_string((int) s) + ")"; return false; }
        return true;
    }

    ~VitGpuImpl() {
        (void) cudaSetDevice(device);
#if defined(STRATA_VIT_HIPBLASLT)
        lt_close();
#endif
        if (h_pin) {
#if !defined(STRATA_VIT_HIP)
            if (h_pin_busy) (void) cudaStreamSynchronize(0);
#endif
            (void) cudaFreeHost(h_pin);
            h_pin = nullptr;
            h_pin_bytes = 0;
        }
        for (void* p : allocs) (void) cudaFree(p);
        if (blas) cublasDestroy(blas);
    }
    void* h_pin = nullptr;
    size_t h_pin_bytes = 0;
    uint8_t* ensure_pin_bytes(size_t nbytes) {
#if !defined(STRATA_VIT_HIP)
        if (h_pin_busy) {
            (void) cudaStreamSynchronize(0);
            h_pin_busy = false;
        }
#endif
        if (nbytes == 0 || nbytes <= h_pin_bytes) return (uint8_t*) h_pin;
        if (h_pin) { (void) cudaFreeHost(h_pin); h_pin = nullptr; h_pin_bytes = 0; }
        void* p = nullptr;
        if (cudaHostAlloc(&p, nbytes, cudaHostAllocDefault) == cudaSuccess) {
            h_pin = p;
            h_pin_bytes = nbytes;
        } else {
            (void) cudaGetLastError();
        }
        return (uint8_t*) h_pin;
    }
    float* ensure_pin(size_t elems) {
        return (float*) ensure_pin_bytes(elems * sizeof(float));
    }
    template <class T> bool alloc(T*& p, size_t n, std::string& err, bool weight) {
        void* q = nullptr;
        const cudaError_t e = cudaMalloc(&q, n * sizeof(T));
        if (e != cudaSuccess) { err = std::string("GPU memory: ") + cudaGetErrorString(e); (void) cudaGetLastError(); return false; }
        p = (T*) q;
        allocs.push_back(q);
        bytes += n * sizeof(T);
        if (!weight) work_bytes += n * sizeof(T);
        return true;
    }
#if !defined(STRATA_VIT_HIP)
    struct BulkOp {
        enum OpKind : uint8_t {
            OP_RAW_TENSOR = 0,
            OP_RAW_MULTI = 1,
            OP_F32_TENSORS = 2,
            OP_HOST_BYTES = 3,
            OP_CONVERT_SINGLE_F16 = 4,
            OP_CONVERT_SINGLE_BF16 = 5,
            OP_CONVERT_MULTI = 6,
            OP_CONVERT_MULTI_F16 = 7,
        };
        OpKind op = OP_RAW_TENSOR;
        float** target_f32 = nullptr;
        void** target_void = nullptr;
        Kind* target_kind = nullptr;
        size_t offset = 0;
        size_t nbytes = 0;
        const GgufTensorInfo* t0 = nullptr;
        std::vector<const GgufTensorInfo*> ts;
        std::vector<uint8_t> host_bytes;
        bool bf16_auto_f16 = false;
        size_t f16_note_idx = ~size_t(0);
    };
    bool bulk_recording = false;
    size_t bulk_total_bytes = 0;
    std::vector<BulkOp> bulk_ops;

    static size_t bulk_align256(size_t n) { return (n + 255) & ~size_t(255); }
    void bulk_push(BulkOp&& op) {
        op.offset = bulk_total_bytes;
        bulk_total_bytes += bulk_align256(op.nbytes);
        bulk_ops.push_back(std::move(op));
    }
    static void scan_bf16_chunk(const uint8_t* bytes, size_t nbytes, bool want_trace, Bf16F16Count& acc) {
        if (nbytes < 2) return;
        const uint16_t* u16 = reinterpret_cast<const uint16_t*>(bytes);
        const long long cnt = static_cast<long long>(nbytes / 2);
        if (want_trace) {
            bf16_count_merge(acc, bf16_count_f16(u16, cnt));
        } else {
            acc.overflow += bf16_count_beyond_f16(u16, cnt);
        }
    }
    bool finalize_bf16_auto(const BulkOp& op, const Bf16F16Count& acc, uint8_t* dev_ptr, cudaStream_t stream,
                            std::string& err) {
        if (!op.bf16_auto_f16) return true;
        const Kind k = bf16_matrix_fits_f16(acc.overflow) ? K_HF : K_BF16;
        if (op.target_kind) *op.target_kind = k;
        if (op.f16_note_idx < f16_notes.size()) {
            f16_notes[op.f16_note_idx].kind = k;
            f16_notes[op.f16_note_idx].c = acc;
        }
        if (k == K_HF && op.nbytes >= 2) {
            const size_t n = op.nbytes / 2;
            k_bf16_to_f16<<<blocks_for(n), 256, 0, stream>>>(reinterpret_cast<uint16_t*>(dev_ptr), n);
            if (cudaGetLastError() != cudaSuccess) {
                err = "the BF16 to F16 conversion failed on the GPU";
                return false;
            }
        }
        return true;
    }
    static bool fill_bulk_op(const Gguf& gg, const BulkOp& op, uint8_t* dst, std::string& err) {
        if (op.nbytes == 0) return true;
        if (op.op == BulkOp::OP_RAW_TENSOR) {
            if (const uint8_t* ptr = gg.tensor_ptr(*op.t0)) {
                std::memcpy(dst, ptr, op.nbytes);
                return true;
            }
            return gg.read_raw(*op.t0, dst, err);
        }
        if (op.op == BulkOp::OP_RAW_MULTI) {
            size_t at = 0;
            for (const GgufTensorInfo* t : op.ts) {
                const size_t nb = (size_t) t->nbytes;
                if (const uint8_t* ptr = gg.tensor_ptr(*t)) {
                    std::memcpy(dst + at, ptr, nb);
                } else if (!gg.read_raw(*t, dst + at, err)) {
                    return false;
                }
                at += nb;
            }
            return true;
        }
        if (op.op == BulkOp::OP_F32_TENSORS) {
            size_t at = 0;
            float* fdst = reinterpret_cast<float*>(dst);
            for (const GgufTensorInfo* t : op.ts) {
                if (!gg.read_f32(*t, fdst + at, err)) return false;
                at += (size_t) t->nelem();
            }
            return true;
        }
        if (op.op == BulkOp::OP_CONVERT_SINGLE_F16 || op.op == BulkOp::OP_CONVERT_SINGLE_BF16) {
            const size_t n = (size_t) op.t0->nelem();
            std::vector<float> f(n);
            if (!gg.read_f32(*op.t0, f.data(), err)) return false;
            const bool bf = (op.op == BulkOp::OP_CONVERT_SINGLE_BF16);
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = bf ? host_f32_to_bf16(f[i]) : host_f32_to_f16(f[i]);
                std::memcpy(dst + i * 2, &u, 2);
            }
            return true;
        }
        if (op.op == BulkOp::OP_CONVERT_MULTI) {
            const size_t n = op.nbytes / 2;
            std::vector<float> f(n);
            size_t at = 0;
            for (const GgufTensorInfo* t : op.ts) {
                if (!gg.read_f32(*t, f.data() + at, err)) return false;
                at += (size_t) t->nelem();
            }
            float most = 0.0f;
            for (float x : f) most = std::max(most, std::fabs(x));
            const Kind k = most <= 65504.0f ? K_F16 : K_BF16;
            if (op.target_kind) *op.target_kind = k;
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = k == K_F16 ? host_f32_to_f16(f[i]) : host_f32_to_bf16(f[i]);
                std::memcpy(dst + i * 2, &u, 2);
            }
            return true;
        }
        if (op.op == BulkOp::OP_CONVERT_MULTI_F16) {
            const size_t n = op.nbytes / 2;
            std::vector<float> f(n);
            size_t at = 0;
            for (const GgufTensorInfo* t : op.ts) {
                if (!gg.read_f32(*t, f.data() + at, err)) return false;
                at += (size_t) t->nelem();
            }
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = host_f32_to_f16(f[i]);
                std::memcpy(dst + i * 2, &u, 2);
            }
            return true;
        }
        std::memcpy(dst, op.host_bytes.data(), op.nbytes);
        return true;
    }
    bool flush_bulk_weights(const Gguf& gg, std::string& err) {
        bulk_recording = false;
        if (bulk_ops.empty()) return true;
        uint8_t* slab = nullptr;
        std::string slab_err;
        const bool has_slab = bulk_total_bytes > 0 && alloc(slab, bulk_total_bytes, slab_err, true);
        if (!has_slab) {
            std::vector<uint8_t> tmp;
            for (const BulkOp& op : bulk_ops) {
                uint8_t* dev = nullptr;
                if (!alloc(dev, op.nbytes, err, true)) { bulk_ops.clear(); return false; }
                if (op.target_f32) *op.target_f32 = reinterpret_cast<float*>(dev);
                if (op.target_void) *op.target_void = static_cast<void*>(dev);
                tmp.resize(op.nbytes);
                if (!fill_bulk_op(gg, op, tmp.data(), err)) { bulk_ops.clear(); return false; }
                Bf16F16Count acc{};
                if (op.bf16_auto_f16) scan_bf16_chunk(tmp.data(), op.nbytes, trace, acc);
                if (op.nbytes > 0 && cudaMemcpy(dev, tmp.data(), op.nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "GPU copy failed";
                    bulk_ops.clear();
                    return false;
                }
                if (!finalize_bf16_auto(op, acc, dev, nullptr, err)) {
                    bulk_ops.clear();
                    return false;
                }
            }
            bulk_ops.clear();
            bulk_ops.shrink_to_fit();
            return true;
        }
        for (const BulkOp& op : bulk_ops) {
            uint8_t* p = slab + op.offset;
            if (op.target_f32) *op.target_f32 = reinterpret_cast<float*>(p);
            if (op.target_void) *op.target_void = static_cast<void*>(p);
        }
        struct BulkStageGuard {
            cudaStream_t stream = nullptr;
            bool owns_stream = false;
            cudaEvent_t ev[2] = {nullptr, nullptr};
            uint8_t* pin[2] = {nullptr, nullptr};
            bool armed[2] = {false, false};
            size_t cap = 0;

            void init(size_t want_bytes) {
                if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess) {
                    owns_stream = true;
                } else {
                    (void) cudaGetLastError();
                    stream = nullptr;
                    owns_stream = false;
                }
                const size_t tries[2] = {want_bytes, std::min<size_t>(want_bytes, size_t(4) << 20)};
                for (size_t sz : tries) {
                    if (sz == 0) continue;
                    void* p0 = nullptr;
                    void* p1 = nullptr;
                    if (cudaMallocHost(&p0, sz) == cudaSuccess && cudaMallocHost(&p1, sz) == cudaSuccess) {
                        if (cudaEventCreateWithFlags(&ev[0], cudaEventDisableTiming) == cudaSuccess &&
                            cudaEventCreateWithFlags(&ev[1], cudaEventDisableTiming) == cudaSuccess) {
                            pin[0] = static_cast<uint8_t*>(p0);
                            pin[1] = static_cast<uint8_t*>(p1);
                            cap = sz;
                            return;
                        }
                        (void) cudaGetLastError();
                        for (int s = 0; s < 2; ++s) {
                            if (ev[s]) { (void) cudaEventDestroy(ev[s]); ev[s] = nullptr; }
                        }
                    } else {
                        (void) cudaGetLastError();
                    }
                    if (p0) (void) cudaFreeHost(p0);
                    if (p1) (void) cudaFreeHost(p1);
                }
            }
            ~BulkStageGuard() {
                if (stream) (void) cudaStreamSynchronize(stream);
                else (void) cudaStreamSynchronize(0);
                for (int s = 0; s < 2; ++s) {
                    if (ev[s]) (void) cudaEventDestroy(ev[s]);
                    if (pin[s]) (void) cudaFreeHost(pin[s]);
                }
                if (owns_stream && stream) (void) cudaStreamDestroy(stream);
            }
        } stg;
        constexpr size_t kBulkStageBytes = size_t(16) << 20;
        stg.init(std::min(kBulkStageBytes, std::max<size_t>(bulk_total_bytes, size_t(1) << 20)));
        if (stg.cap == 0) {
            std::vector<uint8_t> tmp;
            for (const BulkOp& op : bulk_ops) {
                tmp.resize(op.nbytes);
                if (!fill_bulk_op(gg, op, tmp.data(), err)) { bulk_ops.clear(); return false; }
                Bf16F16Count acc{};
                if (op.bf16_auto_f16) scan_bf16_chunk(tmp.data(), op.nbytes, trace, acc);
                if (op.nbytes > 0 && cudaMemcpy(slab + op.offset, tmp.data(), op.nbytes, cudaMemcpyHostToDevice) != cudaSuccess) {
                    err = "GPU copy failed";
                    bulk_ops.clear();
                    return false;
                }
                if (!finalize_bf16_auto(op, acc, slab + op.offset, nullptr, err)) {
                    bulk_ops.clear();
                    return false;
                }
            }
            bulk_ops.clear();
            bulk_ops.shrink_to_fit();
            return true;
        }
        int slot = 0;
        std::vector<Bf16F16Count> batch_acc;
        const auto wait_slot = [&](int s) -> bool {
            if (!stg.armed[s]) return true;
            stg.armed[s] = false;
            if (cudaEventSynchronize(stg.ev[s]) != cudaSuccess) {
                err = "GPU copy wait failed";
                return false;
            }
            return true;
        };
        const auto submit_slot = [&](int s, size_t slab_off, size_t len) -> bool {
            if (cudaMemcpyAsync(slab + slab_off, stg.pin[s], len, cudaMemcpyHostToDevice, stg.stream) != cudaSuccess) {
                err = "GPU copy failed";
                return false;
            }
            if (cudaEventRecord(stg.ev[s], stg.stream) != cudaSuccess) {
                err = "GPU copy event failed";
                return false;
            }
            stg.armed[s] = true;
            return true;
        };
        size_t idx = 0;
        while (idx < bulk_ops.size()) {
            const BulkOp& first = bulk_ops[idx];
            if (first.nbytes > stg.cap) {
                std::vector<uint8_t> oversize_tmp;
                const uint8_t* direct_src = nullptr;
                const bool stream_raw_slice =
                    (first.op == BulkOp::OP_RAW_TENSOR && gg.tensor_ptr(*first.t0) == nullptr);
                if (first.op == BulkOp::OP_RAW_TENSOR) {
                    direct_src = gg.tensor_ptr(*first.t0);
                } else if (first.op == BulkOp::OP_HOST_BYTES) {
                    direct_src = first.host_bytes.data();
                }
                if (!direct_src && !stream_raw_slice) {
                    oversize_tmp.resize(first.nbytes);
                    if (!fill_bulk_op(gg, first, oversize_tmp.data(), err)) { bulk_ops.clear(); return false; }
                    direct_src = oversize_tmp.data();
                }
                Bf16F16Count acc{};
                for (size_t off = 0; off < first.nbytes; off += stg.cap) {
                    const size_t chunk = std::min(stg.cap, first.nbytes - off);
                    if (!wait_slot(slot)) { bulk_ops.clear(); return false; }
                    if (stream_raw_slice) {
                        if (!gg.read_raw_slice(*first.t0, off, stg.pin[slot], chunk, err)) {
                            bulk_ops.clear();
                            return false;
                        }
                    } else {
                        std::memcpy(stg.pin[slot], direct_src + off, chunk);
                    }
                    if (first.bf16_auto_f16) scan_bf16_chunk(stg.pin[slot], chunk, trace, acc);
                    if (!submit_slot(slot, first.offset + off, chunk)) { bulk_ops.clear(); return false; }
                    slot ^= 1;
                }
                if (!finalize_bf16_auto(first, acc, slab + first.offset, stg.stream, err)) {
                    bulk_ops.clear();
                    return false;
                }
                ++idx;
                continue;
            }
            const size_t batch_start = first.offset;
            size_t batch_end = first.offset + first.nbytes;
            size_t j = idx + 1;
            while (j < bulk_ops.size()) {
                const size_t next_end = bulk_ops[j].offset + bulk_ops[j].nbytes;
                if (next_end - batch_start > stg.cap) break;
                batch_end = next_end;
                ++j;
            }
            const size_t batch_len = batch_end - batch_start;
            batch_acc.assign(j - idx, Bf16F16Count{});
            if (!wait_slot(slot)) { bulk_ops.clear(); return false; }
            for (size_t k = idx; k < j; ++k) {
                const BulkOp& op = bulk_ops[k];
                if (op.nbytes == 0) continue;
                uint8_t* dst = stg.pin[slot] + (op.offset - batch_start);
                if (!fill_bulk_op(gg, op, dst, err)) { bulk_ops.clear(); return false; }
                if (op.bf16_auto_f16) scan_bf16_chunk(dst, op.nbytes, trace, batch_acc[k - idx]);
            }
            if (batch_len > 0 && !submit_slot(slot, batch_start, batch_len)) {
                bulk_ops.clear();
                return false;
            }
            for (size_t k = idx; k < j; ++k) {
                const BulkOp& op = bulk_ops[k];
                if (!finalize_bf16_auto(op, batch_acc[k - idx], slab + op.offset, stg.stream, err)) {
                    bulk_ops.clear();
                    return false;
                }
            }
            slot ^= 1;
            idx = j;
        }
        if (cudaStreamSynchronize(stg.stream) != cudaSuccess) {
            err = "GPU weight upload sync failed";
            bulk_ops.clear();
            return false;
        }
        bulk_ops.clear();
        bulk_ops.shrink_to_fit();
        return true;
    }
#endif
    bool upload_f32(float*& dst, const Gguf& gg, const std::string& name, std::string& err) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t) { err = "the mmproj file lacks the tensor " + name; return false; }
#if !defined(STRATA_VIT_HIP)
        if (bulk_recording) {
            if (t->nbytes == 0) return gg.read_raw(*t, nullptr, err);
            BulkOp op{};
            op.target_f32 = &dst;
            op.nbytes = (size_t) t->nelem() * 4;
            if (t->type == GT_F32 && t->nbytes == op.nbytes) {
                op.op = BulkOp::OP_RAW_TENSOR;
                op.t0 = t;
            } else {
                op.op = BulkOp::OP_F32_TENSORS;
                op.ts.push_back(t);
            }
            bulk_push(std::move(op));
            return true;
        }
#endif
        std::vector<float> h((size_t) t->nelem());
        if (!gg.read_f32(*t, h.data(), err)) return false;
        if (!alloc(dst, h.size(), err, true)) return false;
        return cudaMemcpy(dst, h.data(), h.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess || (err = "GPU copy failed", false);
    }
    // vectors one after the other in one device array (MiniCPM-V's q, k, v biases, beside their joined matrix)
    bool upload_f32(float*& dst, const Gguf& gg, const std::vector<std::string>& names, std::string& err) {
#if !defined(STRATA_VIT_HIP)
        if (bulk_recording) {
            BulkOp op{};
            op.op = BulkOp::OP_F32_TENSORS;
            op.target_f32 = &dst;
            size_t total_elems = 0;
            for (const std::string& nm : names) {
                const GgufTensorInfo* t = gg.tensor(nm);
                if (!t) { err = "the mmproj file lacks the tensor " + nm; return false; }
                if (t->nbytes == 0) return gg.read_raw(*t, nullptr, err);
                op.ts.push_back(t);
                total_elems += (size_t) t->nelem();
            }
            op.nbytes = total_elems * 4;
            bulk_push(std::move(op));
            return true;
        }
#endif
        std::vector<float> h;
        for (const std::string& nm : names) {
            const GgufTensorInfo* t = gg.tensor(nm);
            if (!t) { err = "the mmproj file lacks the tensor " + nm; return false; }
            const size_t at = h.size();
            h.resize(at + (size_t) t->nelem());
            if (!gg.read_f32(*t, h.data() + at, err)) return false;
        }
        if (!alloc(dst, h.size(), err, true)) return false;
        return cudaMemcpy(dst, h.data(), h.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess || (err = "GPU copy failed", false);
    }
    // matrices of one width, their rows one after the other in one device matrix (Gemma 4's q, k, v and its gate, up: one product each).
    // Their types may differ (#154: a Q4_0 mmproj made by hand had v in another type than q): the product is in one 16-bit kind either way.
    bool upload_matrix(DevW& w, const Gguf& gg, const std::vector<std::string>& names, std::string& err) {
        std::vector<const GgufTensorInfo*> ts;
        bool all_f16 = true;
        bool all_q8_0 = true;
        bool all_bf16 = true;
        for (const std::string& nm : names) {
            const GgufTensorInfo* t = gg.tensor(nm);
            if (!t || t->ne.size() != 2) { err = "the mmproj file lacks the matrix " + nm; return false; }
            if (!ts.empty() && t->ne[0] != ts[0]->ne[0]) { err = "the matrices " + names[0] + " and " + nm + " differ in width"; return false; }
            all_f16 = all_f16 && t->type == GT_F16;
            all_q8_0 = all_q8_0 && t->type == GT_Q8_0 && (t->nelem() % 32 == 0) &&
                       t->nbytes == (uint64_t) (t->nelem() / 32) * 34ULL;
            all_bf16 = all_bf16 && t->type == GT_BF16 && t->nbytes == (uint64_t) t->nelem() * 2ULL;
            ts.push_back(t);
        }
        if (ts.size() == 1) return upload_matrix(w, gg, names[0], err);
        w.cols = (int) ts[0]->ne[0];
        w.rows = 0;
        w.is_q8 = false;
        size_t n = 0;
        for (const GgufTensorInfo* t : ts) { w.rows += (int) t->ne[1]; n += (size_t) t->nelem(); }
        all_q8_0 = all_q8_0 && !q8_expand && (w.cols % 32 == 0);
        if (all_q8_0) {
            w.kind = K_F16;
            w.is_q8 = true;
            if (n > q8_scratch_elems) q8_scratch_elems = n;
            size_t total_q8_bytes = 0;
            for (const GgufTensorInfo* t : ts) total_q8_bytes += (size_t) t->nbytes;
#if !defined(STRATA_VIT_HIP)
            if (bulk_recording) {
                BulkOp op{};
                op.op = BulkOp::OP_RAW_MULTI;
                op.target_void = &w.p;
                op.nbytes = total_q8_bytes;
                op.ts = std::move(ts);
                bulk_push(std::move(op));
                return true;
            }
#endif
            std::vector<uint8_t> raw(total_q8_bytes);
            size_t at = 0;
            for (const GgufTensorInfo* t : ts) {
                if (!gg.read_raw(*t, raw.data() + at, err)) return false;
                at += (size_t) t->nbytes;
            }
            uint8_t* dev_u8 = nullptr;
            if (!alloc(dev_u8, total_q8_bytes, err, true)) return false;
            w.p = dev_u8;
            if (cudaMemcpy(w.p, raw.data(), total_q8_bytes, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
            return true;
        }
        if (all_bf16) {
            if (bf16_mode == BF16_TO_F16) {
                std::string note_name = names[0];
                for (size_t i = 1; i < names.size(); ++i) note_name += "+" + names[i];
#if !defined(STRATA_VIT_HIP)
                if (bulk_recording) {
                    const size_t note_idx = f16_notes.size();
                    w.kind = K_BF16;
                    f16_notes.push_back({std::move(note_name), K_BF16, Bf16F16Count{}, (long long) n});
                    BulkOp op{};
                    op.op = BulkOp::OP_RAW_MULTI;
                    op.target_void = &w.p;
                    op.target_kind = &w.kind;
                    op.nbytes = n * 2;
                    op.ts = std::move(ts);
                    op.bf16_auto_f16 = true;
                    op.f16_note_idx = note_idx;
                    bulk_push(std::move(op));
                    return true;
                }
#endif
                std::vector<unsigned char> raw(n * 2);
                size_t at = 0;
                for (const GgufTensorInfo* t : ts) {
                    if (!gg.read_raw(*t, raw.data() + at, err)) return false;
                    at += (size_t) t->nelem() * 2;
                }
                const uint16_t* scan_ptr = reinterpret_cast<const uint16_t*>(raw.data());
                Bf16F16Count c;
                if (trace) c = bf16_count_f16(scan_ptr, (long long) n);
                else c.overflow = bf16_count_beyond_f16(scan_ptr, (long long) n);
                w.kind = bf16_matrix_fits_f16(c.overflow) ? K_HF : K_BF16;
                f16_notes.push_back({std::move(note_name), w.kind, c, (long long) n});
                uint16_t* dev = nullptr;
                if (!alloc(dev, n, err, true)) return false;
                w.p = dev;
                if (cudaMemcpy(w.p, raw.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
                if (w.kind == K_HF) {
                    k_bf16_to_f16<<<blocks_for(n), 256>>>(dev, n);
                    if (cudaGetLastError() != cudaSuccess) { err = "the BF16 to F16 conversion failed on the GPU"; return false; }
                }
                return true;
            }
            if (bf16_mode == BF16_ROUNDED) {
                w.kind = K_BH;
#if !defined(STRATA_VIT_HIP)
                if (bulk_recording) {
                    BulkOp op{};
                    op.op = BulkOp::OP_CONVERT_MULTI_F16;
                    op.target_void = &w.p;
                    op.nbytes = n * 2;
                    op.ts = std::move(ts);
                    bulk_push(std::move(op));
                    return true;
                }
#endif
                std::vector<float> f(n);
                size_t at = 0;
                for (const GgufTensorInfo* t : ts) {
                    if (!gg.read_f32(*t, f.data() + at, err)) return false;
                    at += (size_t) t->nelem();
                }
                std::vector<unsigned char> raw(n * 2);
                for (size_t i = 0; i < n; ++i) {
                    const uint16_t u = host_f32_to_f16(f[i]);
                    std::memcpy(&raw[i * 2], &u, 2);
                }
                uint16_t* dev = nullptr;
                if (!alloc(dev, n, err, true)) return false;
                w.p = dev;
                if (cudaMemcpy(w.p, raw.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
                return true;
            }
            w.kind = K_BF16;
#if !defined(STRATA_VIT_HIP)
            if (bulk_recording) {
                BulkOp op{};
                op.op = BulkOp::OP_RAW_MULTI;
                op.target_void = &w.p;
                op.nbytes = n * 2;
                op.ts = std::move(ts);
                op.bf16_auto_f16 = false;
                bulk_push(std::move(op));
                return true;
            }
#endif
            std::vector<unsigned char> raw(n * 2);
            size_t at = 0;
            for (const GgufTensorInfo* t : ts) {
                if (!gg.read_raw(*t, raw.data() + at, err)) return false;
                at += (size_t) t->nelem() * 2;
            }
            uint16_t* dev = nullptr;
            if (!alloc(dev, n, err, true)) return false;
            w.p = dev;
            if (cudaMemcpy(w.p, raw.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
            return true;
        }
#if !defined(STRATA_VIT_HIP)
        if (bulk_recording) {
            BulkOp op{};
            op.target_void = &w.p;
            op.nbytes = n * 2;
            op.ts = std::move(ts);
            if (all_f16) {
                w.kind = K_F16;
                op.op = BulkOp::OP_RAW_MULTI;
            } else {
                w.kind = K_BF16;  // resolved in fill_bulk_op() when streaming one matrix group at a time
                op.op = BulkOp::OP_CONVERT_MULTI;
                op.target_kind = &w.kind;
            }
            bulk_push(std::move(op));
            return true;
        }
#endif
        std::vector<unsigned char> raw(n * 2);
        size_t at = 0;
        if (all_f16) {                    // as stored
            for (const GgufTensorInfo* t : ts) {
                if (!gg.read_raw(*t, raw.data() + at, err)) return false;
                at += (size_t) t->nelem() * 2;
            }
            w.kind = K_F16;
        } else {                          // any other type or a mix through float32: F16 when every weight is in its range, else BF16
            std::vector<float> f(n);
            for (const GgufTensorInfo* t : ts) {
                if (!gg.read_f32(*t, f.data() + at, err)) return false;
                at += (size_t) t->nelem();
            }
            float most = 0.0f;
            for (float x : f) most = std::max(most, std::fabs(x));
            w.kind = most <= 65504.0f ? K_F16 : K_BF16;
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = w.kind == K_F16 ? host_f32_to_f16(f[i]) : host_f32_to_bf16(f[i]);
                std::memcpy(&raw[i * 2], &u, 2);
            }
        }
        uint16_t* dev = nullptr;
        if (!alloc(dev, n, err, true)) return false;
        w.p = dev;
        if (cudaMemcpy(w.p, raw.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
        return true;
    }
    bool upload_matrix(DevW& w, const Gguf& gg, const std::string& name, std::string& err) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t || t->ne.size() != 2) { err = "the mmproj file lacks the matrix " + name; return false; }
        w.cols = (int) t->ne[0];
        w.rows = (int) t->ne[1];
        w.is_q8 = false;
        const size_t n = (size_t) t->nelem();
        std::vector<unsigned char> raw;
        if (t->type == GT_BF16 && bf16_mode == BF16_TO_F16) {    // BF16 -> F16 (K_HF) unless a weight is beyond F16's range
#if !defined(STRATA_VIT_HIP)
            if (bulk_recording) {
                // Zero-RAM recording: defer reading and BF16 range scanning into flush_bulk_weights()
                // so chunks are scanned directly in the L3-hot pinned staging ring with 0 B host accumulation.
                const size_t note_idx = f16_notes.size();
                w.kind = K_BF16;
                f16_notes.push_back({name, K_BF16, Bf16F16Count{}, (long long) n});
                BulkOp op{};
                op.op = BulkOp::OP_RAW_TENSOR;
                op.target_void = &w.p;
                op.target_kind = &w.kind;
                op.nbytes = n * 2;
                op.t0 = t;
                op.bf16_auto_f16 = true;
                op.f16_note_idx = note_idx;
                bulk_push(std::move(op));
                return true;
            }
#endif
            const uint8_t* mptr = gg.tensor_ptr(*t);
            const uint16_t* scan_ptr = nullptr;
            const bool direct_mapped = mptr != nullptr && (reinterpret_cast<uintptr_t>(mptr) & 1u) == 0u;
            if (direct_mapped) {
                scan_ptr = reinterpret_cast<const uint16_t*>(mptr);
            } else {
                raw.resize(n * 2);
                if (!gg.read_raw(*t, raw.data(), err)) return false;
                scan_ptr = reinterpret_cast<const uint16_t*>(raw.data());
            }
            // the full count (weights not exact in F16, their largest error) only for the trace; the rule needs the overflow count alone
            Bf16F16Count c;
            if (trace) c = bf16_count_f16(scan_ptr, (long long) n);
            else c.overflow = bf16_count_beyond_f16(scan_ptr, (long long) n);
            w.kind = bf16_matrix_fits_f16(c.overflow) ? K_HF : K_BF16;
            f16_notes.push_back({name, w.kind, c, (long long) n});
            // uploaded as stored and turned into F16 on the GPU (k_bf16_to_f16): a host loop over the 444 M weights of the Qwen3.8 reader took 0.8 s
            if (direct_mapped) {
                raw.resize(n * 2);
                std::memcpy(raw.data(), mptr, n * 2);
            }
        } else if (t->type == GT_BF16 && bf16_mode == BF16_ROUNDED) {   // BF16 -> F16 (K_BH)
            w.kind = K_BH;
#if !defined(STRATA_VIT_HIP)
            if (bulk_recording) {
                BulkOp op{};
                op.op = BulkOp::OP_CONVERT_SINGLE_F16;
                op.target_void = &w.p;
                op.nbytes = n * 2;
                op.t0 = t;
                bulk_push(std::move(op));
                return true;
            }
#endif
            std::vector<float> f(n);
            if (!gg.read_f32(*t, f.data(), err)) return false;
            raw.resize(n * 2);
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = host_f32_to_f16(f[i]);
                std::memcpy(&raw[i * 2], &u, 2);
            }
        } else if (t->type == GT_F16 || t->type == GT_BF16) {   // as stored
            w.kind = t->type == GT_F16 ? K_F16 : K_BF16;
#if !defined(STRATA_VIT_HIP)
            if (bulk_recording) {
                BulkOp op{};
                op.op = BulkOp::OP_RAW_TENSOR;
                op.target_void = &w.p;
                op.nbytes = n * 2;
                op.t0 = t;
                bulk_push(std::move(op));
                return true;
            }
#endif
            raw.resize(n * 2);
            if (!gg.read_raw(*t, raw.data(), err)) return false;
        } else if (t->type == GT_Q8_0 && !q8_expand && (n % 32 == 0) && t->nbytes == (n / 32) * 34) {
            // #6470: keep Q8_0 matrices compact in VRAM (~1.06 B/elem instead of 2 B/elem F16) and dequantize into d_q8_f16 before GEMM.
            w.kind = K_F16;
            w.is_q8 = true;
            if (n > q8_scratch_elems) q8_scratch_elems = n;
#if !defined(STRATA_VIT_HIP)
            if (bulk_recording) {
                BulkOp op{};
                op.op = BulkOp::OP_RAW_TENSOR;
                op.target_void = &w.p;
                op.nbytes = (size_t) t->nbytes;
                op.t0 = t;
                bulk_push(std::move(op));
                return true;
            }
#endif
            raw.resize((size_t) t->nbytes);
            if (!gg.read_raw(*t, raw.data(), err)) return false;
            uint8_t* dev = nullptr;
            if (!alloc(dev, raw.size(), err, true)) return false;
            w.p = dev;
            if (cudaMemcpy(w.p, raw.data(), raw.size(), cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
            return true;
        } else {                                                 // F32 -> BF16, Q8_0 (when expanded) -> F16
            const bool bf = t->type == GT_F32;
            w.kind = bf ? K_BF16 : K_F16;
#if !defined(STRATA_VIT_HIP)
            if (bulk_recording) {
                BulkOp op{};
                op.op = bf ? BulkOp::OP_CONVERT_SINGLE_BF16 : BulkOp::OP_CONVERT_SINGLE_F16;
                op.target_void = &w.p;
                op.nbytes = n * 2;
                op.t0 = t;
                bulk_push(std::move(op));
                return true;
            }
#endif
            std::vector<float> f(n);
            if (!gg.read_f32(*t, f.data(), err)) return false;
            raw.resize(n * 2);
            for (size_t i = 0; i < n; ++i) {
                const uint16_t u = bf ? host_f32_to_bf16(f[i]) : host_f32_to_f16(f[i]);
                std::memcpy(&raw[i * 2], &u, 2);
            }
        }
        uint16_t* dev = nullptr;
        if (!alloc(dev, n, err, true)) return false;
        w.p = dev;
        if (cudaMemcpy(w.p, raw.data(), n * 2, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
        if (w.kind == K_HF) {
            k_bf16_to_f16<<<blocks_for(n), 256>>>(dev, n);
            if (cudaGetLastError() != cudaSuccess) { err = "the BF16 to F16 conversion failed on the GPU"; return false; }
        }
        return true;
    }
    bool trace = false;               // STRATA_TRACE: the per-matrix F16 counts
    static cudaDataType_t dtype(Kind k) { return k == K_F32 ? CUDA_R_32F : (k == K_F16 || k == K_BH || k == K_HF) ? CUDA_R_16F : CUDA_R_16BF; }

    // y[M][N] (float32) = A[M][K] (kind of w) * w^T
    bool gemm(const DevW& w, const void* A, int M, void* y, cudaDataType_t kind_a, std::string& err) {
        const float alpha = 1.0f, beta = 0.0f;
        const void* wp = w.p;
        if (w.is_q8) {
            const size_t n = (size_t) w.rows * (size_t) w.cols;
            k_dequant_q8_0_f16<<<blocks_for(n), 256>>>((const uint8_t*) w.p, d_q8_f16, n / 32);
            const cudaError_t e = cudaGetLastError();
            if (e != cudaSuccess) { err = std::string("the Q8_0 weight dequantization failed: ") + cudaGetErrorString(e); return false; }
            wp = d_q8_f16;
        }
        bool done = false;
#if defined(STRATA_VIT_HIPBLASLT)
        if (lt_weights && kind_a != CUDA_R_32F)
            done = lt_mm(true, false, w.rows, M, w.cols, wp, kind_a, w.cols, 0, A, kind_a, w.cols, 0, y, CUDA_R_32F, w.rows, 0, 1, lt_sol);
#endif
#if defined(STRATA_VIT_HIP)
        if (!done && hpa16 && kind_a != CUDA_R_32F && (size_t) M * w.rows <= y16_elems) {
            const cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, M, w.cols, &alpha, wp, kind_a, w.cols, A, kind_a, w.cols, &beta, d_y16,
                                                  kind_a, w.rows, VIT_COMPUTE_32F, VIT_GEMM_DEFAULT);
            if (s != CUBLAS_STATUS_SUCCESS) { err = "the BLAS matrix product failed (status " + std::to_string((int) s) + ")"; return false; }
            const size_t cnt = (size_t) M * w.rows;
            k_widen16<<<blocks_for(cnt), 256>>>(d_y16, cnt, (float*) y, kind_a == CUDA_R_16F ? (int) K_F16 : (int) K_BF16);
            done = true;
        }
#endif
        if (!done) {
            const cublasStatus_t s = cublasGemmEx(blas, CUBLAS_OP_T, CUBLAS_OP_N, w.rows, M, w.cols, &alpha, wp, kind_a, w.cols, A, kind_a, w.cols, &beta, y,
                                                  CUDA_R_32F, w.rows, VIT_COMPUTE_32F, VIT_GEMM_DEFAULT);
            if (s != CUBLAS_STATUS_SUCCESS) { err = "the BLAS matrix product failed (status " + std::to_string((int) s) + ")"; return false; }
        }
        if (round_out && w.kind != K_F32) {   // the result as ggml's GPU path keeps it: 16 bits (its inputs are 16 bits here already)
            const size_t n = (size_t) M * w.rows;
            k_round<<<blocks_for(n), 256>>>((float*) y, n, (int) w.kind);
        }
        return true;
    }
    bool round_out = false;           // STRATA_VIT_REF_ROUND=1 (a diagnostic, off by default): round every matrix product's result to its weight's 16-bit type
    static int blocks_for(size_t n, int per = 256) { return (int) std::min<size_t>((n + per - 1) / per, 65535); }

    size_t y_elems = 0;               // floats d_y holds
    bool size_buffers(int patches, std::string& err) {
        if (patches <= cap_patches) return true;
        (void) cudaSetDevice(device);
        // free the old work buffers and take new ones sized for this many patches
        for (size_t i = allocs.size(); i > n_weight_allocs; --i) { (void) cudaFree(allocs[i - 1]); }
        bytes -= work_bytes;
        work_bytes = 0;
        allocs.resize(n_weight_allocs);
        const size_t N = (size_t) patches, D = (size_t) g.width, F = (size_t) std::max({g.ffn, g.merger_hidden, g.mm1_hidden});
        const size_t K0 = (size_t) 3 * g.patch * g.patch;
        const size_t K2 = (size_t) std::max(1, g.merge * g.merge);
        const size_t M_max = (N + K2 - 1) / K2;
        d_x = d_y = d_ctx = d_out = nullptr;
        d_a = d_f16 = d_q16 = d_k16 = d_v16 = nullptr;
        d_S = nullptr;
        d_perm = d_inv_perm = d_pos_w = d_pos_h = nullptr;
        // attention by batched GEMMs: scores S (float32) and probabilities P (F16) of a chunk of queries for every head, at most kScoreElems each
        // (a very large picture gets at least 64 queries per chunk, so its many chunks stay few)
        // a score row is padded to a multiple of 8 elements (the product's leading dimension): with an odd row length the BLAS cannot use its tensor-core
        // kernels (a 93-token picture spent half its time there)
        const size_t Np = padded(N);
        // above 16,384 patches (pictures of more than 4,096 tokens) the chunk is 512M scores (1 GB): with the 16 MB chunk such a picture runs 64 queries per
        // product and the attention is launch-bound (l620, 16,384 tokens: 33.4 s, 1.17 of mtmd-GPU; with 512M 24.8 s, 0.87, at 3,398 MiB against mtmd-GPU's
        // 3,858; RESULTS-OWN-3V.md 12.11).  STRATA_VIT_SCORES sets both sizes.
        const size_t budget = (N > 16384 && !scores_env) ? kScoreElemsLarge : kScoreElems;
        sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(budget, (size_t) g.heads * Np * 64));
        const size_t R = std::min<size_t>(N, (size_t) kRows);
        // d_ctx holds, one after the other: the patch matrix, the attention context, and at the end the projector's output rows (d_out)
        const size_t ctx_elems = std::max({N * D, N * K0, M_max * (size_t) g.out_dim});
        const size_t a_elems = std::max(R * D, (size_t) g.merger_in);
        // (Gemma 4 and Pixtral: gate and up in one product, 2 ffn a row)
        y_elems = R * std::max<size_t>(3 * D, (gemma() || pixtral()) ? 2 * F : F);
        y_elems = std::max(y_elems, N * K0);   // the picture goes up into d_y whole (3 P P floats a patch) for GPU k_patches
        bool ok = alloc(d_x, N * D, err, false) && alloc(d_ctx, ctx_elems, err, false) && alloc(d_y, y_elems, err, false) &&
                  alloc(d_a, a_elems, err, false) && alloc(d_f16, R * F, err, false) &&
                  alloc(d_q16, N * D, err, false) && alloc(d_k16, N * D, err, false) && alloc(d_v16, N * D, err, false);
        if (ok && g.muse_glimmer()) {
            ok = alloc(d_perm, N, err, false) && alloc(d_inv_perm, N, err, false) &&
                 alloc(d_pos_w, N, err, false) && alloc(d_pos_h, N, err, false);
        }
#if defined(STRATA_VIT_HIP)
        d_y16 = d_pv16 = nullptr;
        y16_elems = pv16_elems = 0;
        if (ok && hpa16) { y16_elems = R * std::max<size_t>(3 * D, F); ok = alloc(d_y16, y16_elems, err, false); }
        if (ok && hpa16_att) { pv16_elems = N * D; ok = alloc(d_pv16, pv16_elems, err, false); }
#endif
        bool skip_score_buf = false;
#if !defined(STRATA_VIT_HIP)
        if (!gemma() && !g.minicpmv()) {
            probe_fa_wmma(g.head_dim);
            skip_score_buf = (fa_wmma_hdp > 0 && fa_wmma_hdp == (g.head_dim + 15) / 16 * 16);
        }
#endif
        if (ok) {
            if (skip_score_buf) {
                d_S = nullptr;
                sp_elems = 0;
            } else if (!alloc(d_S, sp_elems, err, false)) {
                // no room for the large chunk (a small card, or the engine beside the reader): the 16 MB chunk instead, slower, never an error
                ok = false;
                if (budget != kScoreElems) {
                    err.clear();
                    sp_elems = std::min<size_t>((size_t) g.heads * N * Np, std::max<size_t>(kScoreElems, (size_t) g.heads * Np * 64));
                    ok = alloc(d_S, sp_elems, err, false);
                }
            }
        }
        d_out = d_ctx;
        if (!ok) { cap_patches = 0; return false; }
        cap_patches = patches;
#if !defined(STRATA_VIT_HIP)
        if (cuda_fast) {
            const size_t pin_need = (size_t) (patches / 4 + 1) * (size_t) g.out_dim * sizeof(float);
            (void) ensure_pin_bytes(pin_need);
        }
#endif
        return true;
    }

    // Lazy safety allocation of d_S before any non-fused batched-GEMM attention loop (in case d_S was skipped under STRATA_VIT_CUDA_FAST=1).
    bool ensure_score_buf(int N, std::string& err) {
        if (d_S != nullptr && sp_elems > 0) return true;
        const size_t n = (size_t) std::max(N, cap_patches);
        const size_t Np = padded(n);
        const size_t budget = (n > 16384 && !scores_env) ? kScoreElemsLarge : kScoreElems;
        sp_elems = std::min<size_t>((size_t) g.heads * n * Np, std::max<size_t>(budget, (size_t) g.heads * Np * 64));
        if (!alloc(d_S, sp_elems, err, false)) {
            if (budget != kScoreElems) {
                err.clear();
                sp_elems = std::min<size_t>((size_t) g.heads * n * Np, std::max<size_t>(kScoreElems, (size_t) g.heads * Np * 64));
                if (alloc(d_S, sp_elems, err, false)) return true;
            }
            sp_elems = 0;
            return false;
        }
        return true;
    }
};

// cudaSetDevice, which makes the context.  On an integrated GPU in a Linux CUDA build a "out of memory" is tried again (vit_gpu.h, vit_gpu_retry_context); anywhere
// else this is the one call it was.  Returns the error of the last call; the runtime's own error state is cleared after each failure.
static cudaError_t set_device_retrying(int device) {
    int retries = 0;
    const auto t0 = std::chrono::steady_clock::now();
    for (;;) {
        const cudaError_t e = cudaSetDevice(device);
        if (e == cudaSuccess) {
            if (retries > 0 && std::getenv("STRATA_VIT_PROF"))
                std::fprintf(stderr, "vit-prof: GPU context made after %d retries, %.2f s\n", retries, std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
            return e;
        }
        (void) cudaGetLastError();
#if defined(__linux__) && !defined(STRATA_VIT_HIP)   // SPARK-CTX-RETRY
        int integrated = 0;
        if (cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, device) != cudaSuccess) { integrated = 0; (void) cudaGetLastError(); }
        if (vit_gpu_retry_context(true, integrated != 0, e == cudaErrorMemoryAllocation, retries)) {
            ++retries;
            std::this_thread::sleep_for(std::chrono::milliseconds(kVitCtxWaitMs));
            continue;
        }
#endif
        return e;
    }
}

#if !defined(STRATA_VIT_HIP)
static std::string vit_ascii_trim_lower(const char* raw) {
    if (!raw) return {};
    const char* b = raw;
    while (*b == ' ' || *b == '\t' || *b == '\r' || *b == '\n') ++b;
    const char* e = b + std::strlen(b);
    while (e > b && (e[-1] == ' ' || e[-1] == '\t' || e[-1] == '\r' || e[-1] == '\n')) --e;
    std::string out;
    out.reserve(static_cast<size_t>(e - b));
    for (const char* p = b; p < e; ++p) {
        unsigned char c = static_cast<unsigned char>(*p);
        if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
        out.push_back(static_cast<char>(c));
    }
    return out;
}

bool vit_gpu_cuda_fast_enabled(bool is_windows, bool is_wddm, bool is_single_discrete_gpu,
                               int major, int minor, uint64_t total_vram_bytes,
                               uint64_t host_ram_bytes, const char* fast_env,
                               const char* autotune_env,
                               const char* low_ram_env) {
    const std::string fast = vit_ascii_trim_lower(fast_env);
    if (!fast.empty()) {
        if (fast == "1" || fast == "true" || fast == "on" || fast == "yes") return true;
        if (fast == "0" || fast == "false" || fast == "off" || fast == "no") return false;
        return std::atoi(fast.c_str()) != 0;
    }
    const std::string auto_s = vit_ascii_trim_lower(autotune_env);
    if (auto_s == "0" || auto_s == "false" || auto_s == "off" || auto_s == "no") return false;
    if (!(is_windows && is_wddm && is_single_discrete_gpu && major == 12 && minor == 0 &&
          total_vram_bytes >= (uint64_t(7) << 30) &&
          total_vram_bytes <= (uint64_t(10) << 30))) {
        return false;
    }
    if (host_ram_bytes >= (uint64_t(28) << 30)) return true;
    if (host_ram_bytes >= (uint64_t(12) << 30)) {
        const std::string low_s = vit_ascii_trim_lower(low_ram_env);
        return low_s == "1" || low_s == "true" || low_s == "on" || low_s == "yes";
    }
    return false;
}
#endif

VitGpu::VitGpu() : impl_(new VitGpuImpl()) {}
VitGpu::~VitGpu() = default;
size_t VitGpu::device_bytes() const { return impl_->bytes; }

bool VitGpu::available(std::string& why) {
    int n = 0;
    const cudaError_t e = cudaGetDeviceCount(&n);
    if (e != cudaSuccess || n <= 0) { why = e != cudaSuccess ? std::string("no GPU runtime: ") + cudaGetErrorString(e) : "no GPU found"; (void) cudaGetLastError(); return false; }
    return true;
}

std::string VitGpu::arch_name() {
#if defined(STRATA_VIT_HIP)
    hipDeviceProp_t p;
    if (hipGetDeviceProperties(&p, 0) != hipSuccess) { (void) hipGetLastError(); return ""; }
    return p.gcnArchName;
#else
    cudaDeviceProp p;
    if (cudaGetDeviceProperties(&p, 0) != cudaSuccess) { (void) cudaGetLastError(); return ""; }
    return "sm_" + std::to_string(p.major) + std::to_string(p.minor);
#endif
}

bool VitGpu::load(const Gguf& gg, const VitGeometry& g, int device, int max_patches, std::string& err) {
    VitGpuImpl& m = *impl_;
    load_prof_ = {};
    const char* vp_env = std::getenv("STRATA_VIT_PROF");
    const bool load_prof = vp_env && *vp_env && std::strcmp(vp_env, "0") != 0;
    using pclock = std::chrono::steady_clock;
    auto prof_ms = [](pclock::time_point a, pclock::time_point b) {
        return std::chrono::duration<double, std::milli>(b - a).count();
    };
    std::string why;
    if (!vit_geometry_supported(g, why) ||
        !(g.projector == "gemma4v" || g.minicpmv() || g.inkling() || g.pixtral() || g.muse_glimmer() || vit_geometry_qwen(g, why))) {
        err = "this tower is not supported: " + why;
        return false;
    }
    const auto t_init0 = load_prof ? pclock::now() : pclock::time_point{};
    m.g = g;
    m.device = device;
#if defined(STRATA_VIT_HIP)
    bool fa_default = false;      // the fused attention is the default on gfx1151 (below); STRATA_VIT_FA overrides it either way
#endif
#if !defined(STRATA_VIT_HIP)
    bool is_pascal = false;
    cudaDeviceProp dev_prop{};
    const bool got_prop = (cudaGetDeviceProperties(&dev_prop, device) == cudaSuccess);
    if (got_prop && dev_prop.major == 6) is_pascal = true;   // Pascal (compute capability 6.x): larger score chunk below
    (void) cudaGetLastError();
#else
    {   // gfx1151 (Strix Halo): every product with a 16-bit result and float32 accumulation, BF16 matrices held as F16, so all of them run rocBLAS's tuned
        // HH_HPA kernels (F16 results, 10-bit mantissa).  Strix, 18 pictures at 1,024 tokens: Qwen3.8 0.54-0.83 of mtmd-HIP's time (median 0.66), Qwen3.6
        // 0.57-0.91 (median 0.67), rule 1 and 2 pass on both, byte-identical in and across processes; the BF16 results of BB_HPA missed rule 1 on 3 of the
        // Qwen3.8 pictures and rule 2 on 3 (RESULTS-OWN-3V.md PART F2/F3).  STRATA_VIT_HPA16, STRATA_VIT_HPA16_ATT and STRATA_VIT_BF16_AS_F16 = 0 turn each off.
        // The fused attention k_attn_fa_gfx11 is on by default there too (Strix, RESULTS-OWN-3V.md PART F8): attention 0.50 of the default's time on the 1,024-token
        // picture, the whole picture 0.84-0.90, rule 1 and 2 on 18 of 18 pictures on both models, byte-identical in and across processes, longest launch 6 ms
        // (17 ms at 65,536 patches, which read 0.999693 against mtmd-CPU).  STRATA_VIT_FA=0 turns it off.  gfx1151 only: gfx1103 and the other gfx11 cards keep it off
        // until they have their own gate.
        hipDeviceProp_t p;
        // BF16 matrices: K_HF (F16 inputs) as on every other card since 0.2.16; K_BH (the BF16-rounded inputs, gfx1151's default until then) left Qwen3.8's
        // code4217.png at 0.998547 against the float32 reference on Strix.  STRATA_VIT_BF16_AS_F16=1 gives K_BH back.
        if (hipGetDeviceProperties(&p, device) == hipSuccess && vit_gpu_is_gfx1151(p.gcnArchName)) {
            m.hpa16 = m.hpa16_att = true;
            fa_default = p.warpSize == 32 && g.head_dim <= 96 && g.head_dim % 8 == 0;
        }
        (void) hipGetLastError();
    }
#endif
    m.bf16_mode = vit_gpu_bf16_mode(std::getenv("STRATA_VIT_BF16_AS_F16"), m.bf16_mode);
    if (const char* e = std::getenv("STRATA_VIT_Q8_EXPAND")) m.q8_expand = std::atoi(e) != 0;
#if !defined(STRATA_VIT_HIP)
    {
        uint64_t host_ram_bytes = 0;
#if defined(_WIN32)
        constexpr bool is_win = true;
        MEMORYSTATUSEX ms{};
        ms.dwLength = sizeof(ms);
        if (GlobalMemoryStatusEx(&ms)) host_ram_bytes = static_cast<uint64_t>(ms.ullTotalPhys);
#else
        constexpr bool is_win = false;
#endif
        int dev_count = 0;
        const bool got_count = (cudaGetDeviceCount(&dev_count) == cudaSuccess);
        (void) cudaGetLastError();
        int tcc_attr = 0;
        const bool got_tcc = (cudaDeviceGetAttribute(&tcc_attr, cudaDevAttrTccDriver, device) == cudaSuccess);
        (void) cudaGetLastError();
        const bool is_wddm = got_tcc ? (tcc_attr == 0) : (got_prop && dev_prop.tccDriver == 0);
        const bool is_single_discrete = got_count && dev_count == 1 && got_prop && dev_prop.integrated == 0;
        m.cuda_fast = vit_gpu_cuda_fast_enabled(
            is_win,
            is_wddm,
            is_single_discrete,
            got_prop ? dev_prop.major : 0,
            got_prop ? dev_prop.minor : 0,
            got_prop ? static_cast<uint64_t>(dev_prop.totalGlobalMem) : 0ULL,
            host_ram_bytes,
            std::getenv("STRATA_VIT_CUDA_FAST"),
            std::getenv("STRATA_CUDA_AUTOTUNE"),
            std::getenv("STRATA_CUDA_WIN8G_LOW_RAM"));
    }
#endif
    m.trace = std::getenv("STRATA_TRACE") != nullptr;
    {
        const cudaError_t se = set_device_retrying(device);
        if (se != cudaSuccess) { err = std::string("cannot use GPU ") + std::to_string(device) + ": " + cudaGetErrorString(se); return false; }
    }
    const auto t_blas0 = load_prof ? pclock::now() : pclock::time_point{};
    if (load_prof) load_prof_.cuda_init_ms = prof_ms(t_init0, t_blas0);
    if (cublasCreate(&m.blas) != CUBLAS_STATUS_SUCCESS) { err = "cannot create the BLAS handle"; return false; }
#if defined(STRATA_VIT_HIPBLASLT)
    m.lt_setup();
#endif
    const auto t_w0 = load_prof ? pclock::now() : pclock::time_point{};
    if (load_prof) load_prof_.cublas_create_ms = prof_ms(t_blas0, t_w0);
#if defined(STRATA_VIT_HIP)
    if (const char* e = std::getenv("STRATA_VIT_HPA16")) m.hpa16 = std::atoi(e) != 0;
    if (const char* e = std::getenv("STRATA_VIT_HPA16_ATT")) m.hpa16_att = std::atoi(e) != 0;
    if (m.hpa16 || m.hpa16_att)
        std::fprintf(stderr, "vit-hpa16: 16-bit results with float32 accumulation for %s%s%s\n", m.hpa16 ? "the weight products" : "",
                     m.hpa16 && m.hpa16_att ? " and " : "", m.hpa16_att ? "the attention's P*V product" : "");
    bool want_fa = fa_default;
    if (const char* e = std::getenv("STRATA_VIT_FA")) want_fa = std::atoi(e) != 0;
    if (want_fa) {
        hipDeviceProp_t p;
        if (hipGetDeviceProperties(&p, device) == hipSuccess && std::string(p.gcnArchName).rfind("gfx11", 0) == 0 && p.warpSize == 32 && g.head_dim <= 96 && g.head_dim % 8 == 0)
            m.fa = true;
        (void) hipGetLastError();
        std::fprintf(stderr, "vit-fa: fused attention %s\n", m.fa ? "on (gfx11 WMMA)" : "asked for but not available on this card (gfx11, wave32, head size <= 96 and a multiple of 8 only)");
    }
    if (const char* e = std::getenv("STRATA_VIT_FA_UNITS")) { const long long u = std::atoll(e); if (u >= (1LL << 20)) m.fa_units = u; }
#else
    {
        bool want_bulk = true;
        if (const char* eb = std::getenv("STRATA_VIT_BULK_LOAD"); eb && *eb) {
            std::string sb(eb);
            for (char& ch : sb) if (ch >= 'A' && ch <= 'Z') ch = (char) (ch - 'A' + 'a');
            want_bulk = !(sb == "0" || sb == "off" || sb == "false" || sb == "no");
        }
        m.bulk_recording = want_bulk;
        m.bulk_total_bytes = 0;
        m.bulk_ops.clear();
    }
#endif
    if (m.gemma()) {
        if (!m.load_gemma4(gg, err)) return false;
    } else if (g.minicpmv()) {
        if (!m.load_minicpmv(gg, err)) return false;
    } else if (g.inkling()) {
        if (!m.load_inkling(gg, err)) return false;
    } else if (g.pixtral()) {
        if (!m.load_pixtral(gg, err)) return false;
    } else if (g.muse_glimmer()) {
        if (!m.load_muse_glimmer(gg, err)) return false;
    } else {
        // the patch embedding: the two temporal taps summed, kept in float32 (a small matrix)
        {
            const GgufTensorInfo* t0 = gg.tensor("v.patch_embd.weight");
            if (!t0) { err = "the mmproj file lacks v.patch_embd.weight"; return false; }
            std::vector<float> w0((size_t) t0->nelem()), w1;
            if (!gg.read_f32(*t0, w0.data(), err)) return false;
            if (g.patch_taps == 2) {
                const GgufTensorInfo* t1 = gg.tensor("v.patch_embd.weight.1");
                w1.resize(w0.size());
                if (!t1 || !gg.read_f32(*t1, w1.data(), err)) { if (err.empty()) err = "the mmproj file lacks v.patch_embd.weight.1"; return false; }
                for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
            }
#if !defined(STRATA_VIT_HIP)
            if (m.bulk_recording) {
                VitGpuImpl::BulkOp op{};
                op.op = VitGpuImpl::BulkOp::OP_HOST_BYTES;
                op.target_f32 = &m.patch_w;
                op.nbytes = w0.size() * 4;
                op.host_bytes.resize(op.nbytes);
                if (op.nbytes > 0) std::memcpy(op.host_bytes.data(), w0.data(), op.nbytes);
                m.bulk_push(std::move(op));
            } else
#endif
            {
                if (!m.alloc(m.patch_w, w0.size(), err, true)) return false;
                if (cudaMemcpy(m.patch_w, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
            }
        }
        if (!m.upload_f32(m.patch_b, gg, "v.patch_embd.bias", err) || !m.upload_f32(m.pos, gg, "v.position_embd.weight", err) ||
            !m.upload_f32(m.post_w, gg, "v.post_ln.weight", err) || !m.upload_f32(m.post_b, gg, "v.post_ln.bias", err) ||
            !m.upload_matrix(m.mm0, gg, "mm.0.weight", err) || !m.upload_f32(m.mm0_b, gg, "mm.0.bias", err) ||
            !m.upload_matrix(m.mm2, gg, "mm.2.weight", err) || !m.upload_f32(m.mm2_b, gg, "mm.2.bias", err))
            return false;
        m.layers.assign((size_t) g.layers, DevLayer{});
        for (int il = 0; il < g.layers; ++il) {
            DevLayer& L = m.layers[(size_t) il];
            const std::string p = "v.blk." + std::to_string(il) + ".";
            if (!m.upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !m.upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
                !m.upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !m.upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
                !m.upload_matrix(L.qkv, gg, p + "attn_qkv.weight", err) || !m.upload_f32(L.qkv_b, gg, p + "attn_qkv.bias", err) ||
                !m.upload_matrix(L.o, gg, p + "attn_out.weight", err) || !m.upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
                !m.upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !m.upload_f32(L.up_b, gg, p + "ffn_up.bias", err) ||
                !m.upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !m.upload_f32(L.down_b, gg, p + "ffn_down.bias", err))
                return false;
        }
    }
#if !defined(STRATA_VIT_HIP)
    if (m.bulk_recording && !m.flush_bulk_weights(gg, err)) return false;
#endif
    if (m.q8_scratch_elems > 0 && !m.alloc(m.d_q8_f16, m.q8_scratch_elems, err, true)) return false;
    m.n_weight_allocs = m.allocs.size();
    if (m.trace && !m.f16_notes.empty()) {
        for (const VitGpuImpl::F16Note& f : m.f16_notes)
            std::fprintf(stderr, "vit-f16 trace: %s %s, %lld of %lld weights not exact in F16 (%lld beyond its range), largest error %.3g\n", f.name.c_str(),
                         f.kind == K_HF ? "F16" : "BF16", f.c.not_exact, f.n, f.c.overflow, f.c.max_abs_error);
    }
#if !defined(STRATA_VIT_HIP)
    // Pascal with 16-bit matrices (F16, or BF16 held as F16): a 32M-score attention chunk (64 MB): the P*V product's tile is only partly used with a head
    // size of 72, and more queries per product made a 1,024-token picture 1,242 -> 1,064 ms on a P100 (BF16 file: at 1,362 MiB against mtmd-GPU's 1,364;
    // RESULTS-OWN-3V.md 16.1).  F16 file (Qwen3.6) on a P100: 1,243 -> 1,064 ms, 270 -> 263 ms at 350 tokens, rule 1 unchanged (min / mean 0.999865 / 0.999969 on 18 pictures)
    // (RESULTS-OWN-3V.md PART G), 48 MB more than the 16 MB chunk.
    if (is_pascal && !m.layers.empty() && (m.layers[0].qkv.kind == K_BH || m.layers[0].qkv.kind == K_HF || m.layers[0].qkv.kind == K_F16)) m.kScoreElems = (size_t) 32 << 20;
#endif
    if (const char* e = std::getenv("STRATA_VIT_REF_ROUND")) m.round_out = std::atoi(e) != 0;
    if (const char* e = std::getenv("STRATA_VIT_ROWS")) { const int v = std::atoi(e); if (v >= 16) m.kRows = v; }
    if (const char* e = std::getenv("STRATA_VIT_SCORES")) { const int v = std::atoi(e); if (v >= 1) { m.kScoreElems = (size_t) v << 20; m.scores_env = true; } }
    // STRATA_VIT_SCORES_LARGE (M elements, a diagnostic): the chunk above 16,384 patches; a size the GPU cannot hold tests the fallback to the default chunk
    if (const char* e = std::getenv("STRATA_VIT_SCORES_LARGE")) { const long v = std::atol(e); if (v >= 1) m.kScoreElemsLarge = (size_t) v << 20; }
    if (const char* e = std::getenv("STRATA_VIT_NPAD")) { const int v = std::atoi(e); if (v >= 8 && v % 8 == 0) m.n_pad = v; }
    if (const char* e = std::getenv("STRATA_VIT_QALIGN")) { const int v = std::atoi(e); if (v >= 1) m.q_align = v; }
#if !defined(STRATA_VIT_HIP)
    if (!m.gemma() && !g.minicpmv()) m.probe_fa_wmma(g.head_dim);
#endif
    const auto t_buf0 = load_prof ? pclock::now() : pclock::time_point{};
    if (load_prof) load_prof_.weights_upload_ms = prof_ms(t_w0, t_buf0);
    const bool ok_buf = m.size_buffers(std::max(max_patches, 16), err);
    if (load_prof) load_prof_.size_buffers_ms = prof_ms(t_buf0, pclock::now());
    return ok_buf;
}

bool VitGpu::encode(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    VitGpuImpl& m = *impl_;
    const VitGeometry& g = m.g;
    if (m.gemma()) return m.encode_gemma4(img, rows, nx, ny, err);
    if (g.minicpmv()) return m.encode_minicpmv(img, rows, nx, ny, err);
    if (g.inkling()) return m.encode_inkling(img, rows, nx, ny, err);
    if (g.pixtral()) return m.encode_pixtral(img, rows, nx, ny, err);
    if (g.muse_glimmer()) return m.encode_muse_glimmer(img, rows, nx, ny, err);
    if (m.layers.empty()) { err = "the tower is not loaded"; return false; }
    if (img.w <= 0 || img.h <= 0 || img.w % g.align() != 0 || img.h % g.align() != 0) { err = "the picture size is not a multiple of patch * merge"; return false; }
    if (g.head_dim > 96 || g.head_dim % 4 != 0) { err = "this head size is not handled by the GPU attention kernel"; return false; }
    const int P = g.patch;
    const int pw = img.w / P, ph = img.h / P, N = pw * ph, nbx = pw / 2;
    if (cudaSetDevice(m.device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
    if (!m.size_buffers(N, err)) return false;
    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pmark = prof ? pclock() : 0.0;
    double pt0 = 0.0;
    {   // upload planar img.chw (via pinned staging when available) -> GPU k_patches into d_ctx (free until the first attention)
        const size_t n_chw = img.chw.size();
        const float* src_chw = img.chw.data();
        if (float* pin = m.ensure_pin(n_chw)) {
            std::memcpy(pin, src_chw, n_chw * sizeof(float));
            src_chw = pin;
        }
        if (cudaMemcpy(m.d_y, src_chw, n_chw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
        k_patches<<<N, 256>>>(m.d_y, img.w, img.h, P, pw, 1, nbx, 1.0f, 0.0f, m.d_ctx);
    }
    if (prof) {
        (void) cudaDeviceSynchronize();
        const double now = pclock();
        pt0 = now - pmark;
        pmark = now;
    }
    return m.encode_qwen_from_patches(N, pw, ph, nbx, rows, nx, ny, pmark, pt0, err);
}

bool VitGpuImpl::encode_qwen_from_patches(int N, int pw, int ph, int nbx, std::vector<float>& rows, int& nx, int& ny, double pmark_in, double pt0_ms,
                                          std::string& err) {
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn;
    const int K0 = 3 * P * P;
    nx = pw / 2;
    ny = ph / 2;
    auto sync_err = [&](const char* what) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
        return true;
    };
    // STRATA_VIT_PROF=1 (a diagnostic, stderr only, off by default): the time of each stage, the GPU synchronised after every stage
    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    double pt[11] = {pt0_ms, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0};
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pmark = pmark_in;
    auto stage = [&](int i) {
        if (!prof) return;
        (void) cudaDeviceSynchronize();
        const double now = pclock();
        pt[i] += now - pmark;
        pmark = now;
    };
    // patch embedding (float32 GEMM), then bias + position
    DevW pw_w;
    pw_w.p = patch_w; pw_w.kind = K_F32; pw_w.rows = D; pw_w.cols = K0;
    if (!gemm(pw_w, d_ctx, N, d_x, CUDA_R_32F, err)) return false;
    k_patch_post<<<N, 256>>>(d_x, patch_b, pos, g.pos_grid, pw, ph, nbx, D);
    if (!sync_err("patch embedding")) return false;
    stage(1);

    const float theta_scale = powf(g.rope_theta, -2.0f / (float) (HD / 2));
    const float kq_scale = 1.0f / sqrtf((float) HD);
    const int R = kRows;
    const bool fuse_single = !prof && N <= R;
    uint16_t* const a16 = d_a;
    for (size_t il = 0; il < layers.size(); ++il) {
        const DevLayer& L = layers[il];
        for (int r0 = 0; r0 < N; r0 += R) {      // the fused projection in chunks of rows (norm, product); q and k get their rotary, all three go to F16
            const int rn = std::min(R, N - r0);
            if (!(fuse_single && il > 0))
                k_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln1_w, L.ln1_b, g.eps, D, a16, (int) L.qkv.kind);
            if (!gemm(L.qkv, a16, rn, d_y, dtype(L.qkv.kind), err)) return false;
            k_qkv_rope<<<rn, 256>>>(d_y, L.qkv_b, r0, nbx, H, HD, theta_scale, kq_scale, d_q16, d_k16, d_v16);
        }
        stage(2);
        // per chunk of queries: S = K Q^T (one batched product over the heads), softmax, O = V P (a head's matrix is a column slice of the [N][D] arrays:
        // leading dimension D, batch stride HD)
        bool fused = false;      // the fused attention on the tensor cores where the card has it (CUDA): no score matrix
        bool attn_in_a16 = false;
#if !defined(STRATA_VIT_HIP)
        if (cuda_fast && N <= R && (L.o.kind == K_F16 || L.o.kind == K_HF) && attend_fa_wmma_ex(N, D, H, HD, a16)) {
            fused = true;
            attn_in_a16 = true;
        } else {
            fused = attend_fa_wmma_ex(N, D, H, HD, nullptr);
        }
#endif
#if defined(STRATA_VIT_HIP)
        if (fa) {      // the fused attention, in launches of at most fa_units query x key x head triples (multiples of 64 queries)
            long long qf = std::max<long long>(kFaQ, fa_units / ((long long) N * H));
            qf = std::min<long long>((qf / kFaQ) * kFaQ, ((long long) N + kFaQ - 1) / kFaQ * kFaQ);
            const int NT = (HD + 15) / 16;
            for (int q0 = 0; q0 < N; q0 += (int) qf) {
                const int qc = (int) std::min<long long>(qf, N - q0);
                const dim3 grid((unsigned) ((qc + kFaQ - 1) / kFaQ), (unsigned) H);
                const double t0 = prof ? pclock() : 0.0;
                switch (NT) {
                    case 1: k_attn_fa_gfx11<1><<<grid, 128>>>(d_q16, d_k16, d_v16, d_ctx, N, q0, qc, D, HD); break;
                    case 2: k_attn_fa_gfx11<2><<<grid, 128>>>(d_q16, d_k16, d_v16, d_ctx, N, q0, qc, D, HD); break;
                    case 3: k_attn_fa_gfx11<3><<<grid, 128>>>(d_q16, d_k16, d_v16, d_ctx, N, q0, qc, D, HD); break;
                    case 4: k_attn_fa_gfx11<4><<<grid, 128>>>(d_q16, d_k16, d_v16, d_ctx, N, q0, qc, D, HD); break;
                    case 5: k_attn_fa_gfx11<5><<<grid, 128>>>(d_q16, d_k16, d_v16, d_ctx, N, q0, qc, D, HD); break;
                    default: k_attn_fa_gfx11<6><<<grid, 128>>>(d_q16, d_k16, d_v16, d_ctx, N, q0, qc, D, HD); break;
                }
                if (prof) {
                    (void) cudaDeviceSynchronize();
                    fa_longest_ms = std::max(fa_longest_ms, pclock() - t0);
                }
            }
            if (!sync_err("the fused attention")) return false;
            fused = true;
        }
#endif
        if (!fused) {
            if (!ensure_score_buf(N, err)) return false;
            const int Np = (int) padded((size_t) N);      // the score rows' leading dimension (see size_buffers)
            int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) N, sp_elems / ((size_t) H * Np)));
            const int qa = align_for((size_t) N);
            if (qa > 1 && QC < N && QC >= qa) QC -= QC % qa;
            for (int q0 = 0; q0 < N; q0 += QC) {
                const int qc = std::min(QC, N - q0);
                if (!bgemm(true, false, N, qc, HD, d_k16, CUDA_R_16F, D, HD, d_q16 + (size_t) q0 * D, CUDA_R_16F, D, HD, d_S, CUDA_R_16F, Np,
                           (long long) qc * Np, H, err))
                    return false;
                stage(8);
                if (N <= kSoftmaxThreads * kSoftmaxPer) softmax_rows(d_S, N, Np, H * qc);
                else k_softmax_rows_long<<<H * qc, kSoftmaxThreads>>>(d_S, N, Np);
                stage(9);
                if (!bgemm(false, false, HD, qc, N, d_v16, CUDA_R_16F, D, HD, d_S, CUDA_R_16F, Np, (long long) qc * Np, d_ctx + (size_t) q0 * D,
                           CUDA_R_32F, D, HD, H, err))
                    return false;
            }
        }
        stage(3);
        for (int r0 = 0; r0 < N; r0 += R) {      // the output projection in chunks: the context rows to the 16-bit input, the product, added to the residual
            const int rn = std::min(R, N - r0);
            if (!attn_in_a16)
                k_cast<<<blocks_for((size_t) rn * D), 256>>>(d_ctx + (size_t) r0 * D, (size_t) rn * D, a16, (int) L.o.kind);
            if (!gemm(L.o, a16, rn, d_y, dtype(L.o.kind), err)) return false;
            if (fuse_single)
                k_res_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.o_b, L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind);
            else
                k_add_bias_res<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.o_b, D);
        }
        stage(4);
        for (int r0 = 0; r0 < N; r0 += R) {      // the feed-forward block in chunks: norm, up, GELU, down, added to the residual
            const int rn = std::min(R, N - r0);
            if (!fuse_single)
                k_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind);
            if (!gemm(L.up, a16, rn, d_y, dtype(L.up.kind), err)) return false;
            k_bias_gelu_cast<<<rn, 256>>>(d_y, L.up_b, F, d_f16, (int) L.down.kind);
            if (!gemm(L.down, d_f16, rn, d_y, dtype(L.down.kind), err)) return false;
            if (fuse_single && il + 1 < layers.size()) {
                const DevLayer& Ln = layers[il + 1];
                k_res_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.down_b, Ln.ln1_w, Ln.ln1_b, g.eps, D, a16, (int) Ln.qkv.kind);
            } else {
                k_add_bias_res<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.down_b, D);
            }
        }
        stage(5);
    }
    if (!sync_err("the layers")) return false;
    // post norm (into the merger's input kind), then the merger on 4-patch rows, in chunks
    const int M = N / 4, RM = std::max(1, R / 4);      // a chunk of RM merged rows is 4 * RM tokens: R rows of the 16-bit input
    for (int r0 = 0; r0 < M; r0 += RM) {
        const int rn = std::min(RM, M - r0);
        k_layernorm<<<rn * 4, 256>>>(d_x + (size_t) r0 * 4 * D, post_w, post_b, g.eps, D, a16, (int) mm0.kind);
        if (!gemm(mm0, a16, rn, d_y, dtype(mm0.kind), err)) return false;
        k_bias_gelu_cast<<<rn, 256>>>(d_y, mm0_b, g.merger_hidden, d_f16, (int) mm2.kind);
        if (!gemm(mm2, d_f16, rn, d_out + (size_t) r0 * g.out_dim, dtype(mm2.kind), err)) return false;
        k_add_bias<<<rn, 256>>>(d_out + (size_t) r0 * g.out_dim, mm2_b, g.out_dim);
    }
    if (!sync_err("the projector")) return false;
    stage(6);
    rows.resize((size_t) M * g.out_dim);
    if (float* pin = ensure_pin(rows.size())) {
        if (cudaMemcpy(pin, d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        std::memcpy(rows.data(), pin, rows.size() * 4);
    } else {
        if (cudaMemcpy(rows.data(), d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    stage(7);
    if (prof)
        std::fprintf(stderr, "vit-prof N=%d: patch-matrix %.2f, patch-embed %.2f, ln+qkv %.2f, attention %.2f (S product %.2f, softmax %.2f), o-proj %.2f, ffn %.2f, merger %.2f, copy-out %.2f ms\n", N, pt[0], pt[1], pt[2],
                     pt[3] + pt[8] + pt[9], pt[8], pt[9], pt[4], pt[5], pt[6], pt[7]);
#if defined(STRATA_VIT_HIP)
    if (prof && fa) {
        std::fprintf(stderr, "vit-prof fa: longest fused-attention launch %.2f ms (STRATA_VIT_FA_UNITS %lld)\n", fa_longest_ms, fa_units);
        fa_longest_ms = 0.0;
    }
#endif
    return true;
}

#if defined(STRATA_VIT_CUDA)
bool VitGpu::supports_fast_u8() const {
    return impl_->cuda_fast && impl_->g.projector == "qwen3vl_merger" && impl_->g.merge == 2 && !impl_->layers.empty();
}

bool VitGpu::encode_u8(const ImageU8& src, int min_tokens, int max_tokens, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    VitGpuImpl& m = *impl_;
    const VitGeometry& g = m.g;
    if (m.layers.empty() || g.projector != "qwen3vl_merger") { err = "the tower is not loaded"; return false; }
    if (g.head_dim > 96 || g.head_dim % 4 != 0) { err = "this head size is not handled by the GPU attention kernel"; return false; }
    QwenPrepPlan plan;
    if (!build_qwen_prep_plan(src, g, min_tokens, max_tokens, plan, err)) return false;
    if (cudaSetDevice(m.device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
    if (!m.size_buffers(plan.N, err)) return false;
    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pmark = prof ? pclock() : 0.0;
    double pt0 = 0.0;
    struct DevGuard {
        void* p = nullptr;
        ~DevGuard() { if (p) (void) cudaFree(p); }
    } temp_guard;
    uint8_t* dev_scratch = nullptr;
    if (plan.total_scratch_bytes <= m.y_elems * sizeof(float)) {
        dev_scratch = (uint8_t*) m.d_y;
    } else {
        const cudaError_t ae = cudaMalloc(&temp_guard.p, plan.total_scratch_bytes);
        if (ae != cudaSuccess) {
            err = std::string("GPU memory: ") + cudaGetErrorString(ae);
            (void) cudaGetLastError();
            return false;
        }
        dev_scratch = (uint8_t*) temp_guard.p;
    }
    if (uint8_t* pin = m.ensure_pin_bytes(plan.upload_bytes)) {
        pack_qwen_prep_upload(pin, src, plan);
        if (cudaMemcpyAsync(dev_scratch, pin, plan.upload_bytes, cudaMemcpyHostToDevice, 0) != cudaSuccess) {
            err = "GPU copy failed";
            return false;
        }
        m.h_pin_busy = true;
    } else {
        std::vector<uint8_t> host_buf(plan.upload_bytes);
        pack_qwen_prep_upload(host_buf.data(), src, plan);
        if (cudaMemcpy(dev_scratch, host_buf.data(), plan.upload_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "GPU copy failed";
            return false;
        }
    }
    launch_qwen_prep_kernels(dev_scratch, plan.need_h ? (dev_scratch + plan.off_tmp) : nullptr, src, g, plan, m.d_ctx);
    {
        const cudaError_t le = cudaGetLastError();
        if (le != cudaSuccess) {
            err = std::string("GPU image prep: ") + cudaGetErrorString(le);
            return false;
        }
    }
    if (temp_guard.p) {
        const cudaError_t se = cudaStreamSynchronize(0);
        if (se != cudaSuccess) {
            err = std::string("GPU image prep: ") + cudaGetErrorString(se);
            return false;
        }
        m.h_pin_busy = false;
        (void) cudaFree(temp_guard.p);
        temp_guard.p = nullptr;
    }
    if (prof) {
        (void) cudaDeviceSynchronize();
        m.h_pin_busy = false;
        const double now = pclock();
        pt0 = now - pmark;
        pmark = now;
    }
    return m.encode_qwen_from_patches(plan.N, plan.pw, plan.ph, plan.nbx, rows, nx, ny, pmark, pt0, err);
}
#endif

// softmax(q k^T) v of every head over [offset, offset + len) tokens from d_q16 / d_k16 / d_v16 into d_ctx, the scale (if any) already in q.
// The fused attention where the card has it (no score matrix at all); else float32 scores (k_softmax_rows_f32), the probabilities F16 in place,
// as long as a row fits the registers, and past 16,384 patches F16 scores as the Qwen tower has them.
bool VitGpuImpl::attend_range(int offset, int len, std::string& err) {
    const int D = g.width, H = g.heads, HD = g.head_dim;
    bool fused = false;
#if !defined(STRATA_VIT_HIP)
    fused = attend_fa_wmma_ex_range(offset, len, D, H, HD, nullptr);
#endif
    if (fused) return true;
    if (!ensure_score_buf(len, err)) return false;
    const uint16_t* q_base = d_q16 + (size_t) offset * D;
    const uint16_t* k_base = d_k16 + (size_t) offset * D;
    const uint16_t* v_base = d_v16 + (size_t) offset * D;
    float* ctx_base = d_ctx + (size_t) offset * D;
    const int Np = (int) padded((size_t) len);
    const bool f32 = len <= kSoftmaxThreads * kSoftmaxPer && sp_elems >= 2 * (size_t) H * (size_t) Np;
    int QC = (int) std::max<size_t>(1, std::min<size_t>((size_t) len, sp_elems / ((f32 ? 2 : 1) * (size_t) H * Np)));
    const int qa = align_for((size_t) len);
    if (qa > 1 && QC < len && QC >= qa) QC -= QC % qa;
    for (int q0 = 0; q0 < len; q0 += QC) {
        const int qc = std::min(QC, len - q0);
        if (f32) {
            if (!bgemm(true, false, len, qc, HD, k_base, CUDA_R_16F, D, HD, q_base + (size_t) q0 * D, CUDA_R_16F, D, HD, d_S, CUDA_R_32F, Np, (long long) qc * Np, H, err))
                return false;
            softmax_rows_f32((float*) d_S, len, Np, H * qc);
            if (!bgemm(false, false, HD, qc, len, v_base, CUDA_R_16F, D, HD, d_S, CUDA_R_16F, 2 * Np, 2LL * qc * Np, ctx_base + (size_t) q0 * D, CUDA_R_32F, D, HD, H,
                       err))
                return false;
            continue;
        }
        if (!bgemm(true, false, len, qc, HD, k_base, CUDA_R_16F, D, HD, q_base + (size_t) q0 * D, CUDA_R_16F, D, HD, d_S, CUDA_R_16F, Np, (long long) qc * Np, H, err))
            return false;
        if (len <= kSoftmaxThreads * kSoftmaxPer) softmax_rows(d_S, len, Np, H * qc);
        else k_softmax_rows_long<<<H * qc, kSoftmaxThreads>>>(d_S, len, Np);
        if (!bgemm(false, false, HD, qc, len, v_base, CUDA_R_16F, D, HD, d_S, CUDA_R_16F, Np, (long long) qc * Np, ctx_base + (size_t) q0 * D, CUDA_R_32F, D, HD, H, err))
            return false;
    }
    return true;
}

bool VitGpuImpl::load_gemma4(const Gguf& gg, std::string& err) {
    if (!upload_f32(patch_w, gg, "v.patch_embd.weight", err) || !upload_f32(pos, gg, "v.position_embd.weight", err) ||
        !upload_matrix(proj, gg, "mm.input_projection.weight", err))
        return false;
    if (g.std_norm && (!upload_f32(std_bias, gg, "v.std_bias", err) || !upload_f32(std_scale, gg, "v.std_scale", err))) return false;
    glayers.assign((size_t) g.layers, DevGemma{});
    for (int il = 0; il < g.layers; ++il) {
        DevGemma& L = glayers[(size_t) il];
        const std::string p = "v.blk." + std::to_string(il) + ".";
        if (!upload_f32(L.ln1, gg, p + "ln1.weight", err) || !upload_f32(L.ln2, gg, p + "ln2.weight", err) ||
            !upload_f32(L.attn_post, gg, p + "attn_post_norm.weight", err) || !upload_f32(L.ffn_post, gg, p + "ffn_post_norm.weight", err) ||
            !upload_f32(L.q_norm, gg, p + "attn_q_norm.weight", err) || !upload_f32(L.k_norm, gg, p + "attn_k_norm.weight", err) ||
            !upload_matrix(L.qkv, gg, std::vector<std::string>{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, err) ||
            !upload_matrix(L.o, gg, p + "attn_out.weight", err) ||
            !upload_matrix(L.gu, gg, std::vector<std::string>{p + "ffn_gate.weight", p + "ffn_up.weight"}, err) ||
            !upload_matrix(L.down, gg, p + "ffn_down.weight", err))
            return false;
    }
    return true;
}

// Gemma 4's tower on the GPU: VitCpu's encode_gemma4 with the products by the BLAS (16-bit inputs, float32 sums) and the attention by attend() (no scale)
bool VitGpuImpl::encode_gemma4(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    if (glayers.empty()) { err = "the tower is not loaded"; return false; }
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, K = g.pool, T = g.pos_grid;
    if (img.w <= 0 || img.h <= 0 || img.w % (P * K) != 0 || img.h % (P * K) != 0) { err = "the picture size is not a multiple of patch * pool"; return false; }
    if (H > 32 || HD % 4 != 0) { err = "this tower's heads are not handled by the GPU kernels"; return false; }
    const int pw = img.w / P, ph = img.h / P, N = pw * ph;
    if (pw > T || ph > T) { err = "the picture has more patches a side than the position tables"; return false; }
    if (cudaSetDevice(device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
    if (!size_buffers(N, err)) return false;
    auto sync_err = [&](const char* what) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
        return true;
    };
    // STRATA_VIT_PROF=1 (a diagnostic, stderr only): the time of each stage, the GPU synchronised after every stage
    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    double pt[6] = {0, 0, 0, 0, 0, 0};
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pmark = prof ? pclock() : 0.0;
    auto stage = [&](int i) {
        if (!prof) return;
        (void) cudaDeviceSynchronize();
        const double now = pclock();
        pt[i] += now - pmark;
        pmark = now;
    };
    const int K0 = 3 * P * P;
    {   // the picture goes up as it is (into d_y via pinned staging), the patch matrix [N][K0] is made on the GPU into d_ctx
        if ((size_t) 3 * img.w * img.h > y_elems) {
            err = "the picture is larger than the work buffers";
            return false;
        }
        const size_t n_chw = img.chw.size();
        const float* src_chw = img.chw.data();
        if (float* pin = ensure_pin(n_chw)) {
            std::memcpy(pin, src_chw, n_chw * sizeof(float));
            src_chw = pin;
        }
        if (cudaMemcpy(d_y, src_chw, n_chw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
        k_patches<<<N, 256>>>(d_y, img.w, img.h, P, pw, 0, 0, 2.0f, -1.0f, d_ctx);
    }
    DevW pw_w;
    pw_w.p = patch_w; pw_w.kind = K_F32; pw_w.rows = D; pw_w.cols = K0;
    if (!gemm(pw_w, d_ctx, N, d_x, CUDA_R_32F, err)) return false;
    k_gemma_pos<<<N, 256>>>(d_x, pos, T, pw, D);
    if (!sync_err("patch embedding")) return false;
    stage(0);

    const float theta_scale = powf(g.rope_theta, -2.0f / (float) (HD / 2));
    const int R = kRows;
    const bool fuse_single = N <= R;
    uint16_t* const a16 = d_a;
    for (size_t il = 0; il < glayers.size(); ++il) {
        const DevGemma& L = glayers[il];
        for (int r0 = 0; r0 < N; r0 += R) {      // norm, the joined q, k, v product, the per-head norms and the rotary, into F16
            const int rn = std::min(R, N - r0);
            if (!(fuse_single && il > 0))
                k_rms_cast<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln1, g.eps, D, a16, (int) L.qkv.kind);
            if (!gemm(L.qkv, a16, rn, d_y, dtype(L.qkv.kind), err)) return false;
            k_gemma_qkv<<<rn, 32 * H>>>(d_y, L.q_norm, L.k_norm, r0, pw, H, HD, theta_scale, g.eps, d_q16, d_k16, d_v16);
        }
        stage(1);
        if (!attend(N, err)) return false;
        stage(2);
        for (int r0 = 0; r0 < N; r0 += R) {      // x += norm(o(ctx)); x += norm(down(quick_gelu(gate) * up))
            const int rn = std::min(R, N - r0);
            k_cast<<<blocks_for((size_t) rn * D), 256>>>(d_ctx + (size_t) r0 * D, (size_t) rn * D, a16, (int) L.o.kind);
            if (!gemm(L.o, a16, rn, d_y, dtype(L.o.kind), err)) return false;
            if (fuse_single) {
                k_rms_add_norm<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.attn_post, L.ln2, g.eps, D, a16, (int) L.gu.kind);
            } else {
                k_rms_add<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.attn_post, g.eps, D);
                k_rms_cast<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln2, g.eps, D, a16, (int) L.gu.kind);
            }
            if (!gemm(L.gu, a16, rn, d_y, dtype(L.gu.kind), err)) return false;
            k_geglu_quick_cast<<<rn, 256>>>(d_y, F, d_f16, (int) L.down.kind);
            if (!gemm(L.down, d_f16, rn, d_y, dtype(L.down.kind), err)) return false;
            if (fuse_single && il + 1 < glayers.size()) {
                const DevGemma& Ln = glayers[il + 1];
                k_rms_add_norm<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.ffn_post, Ln.ln1, g.eps, D, a16, (int) Ln.qkv.kind);
            } else {
                k_rms_add<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.ffn_post, g.eps, D);
            }
        }
        stage(3);
    }
    if (!sync_err("the layers")) return false;
    const int ox = pw / K, oy = ph / K, M = ox * oy;
    const float sq = sqrtf((float) D);
    for (int r0 = 0; r0 < M; r0 += R) {      // pool, standardise, norm (into the projection's input kind), project
        const int rn = std::min(R, M - r0);
        k_gemma_pool<<<rn, 256, (size_t) D * sizeof(float)>>>(d_x, pw, K, ox, r0, D, sq, g.std_norm ? std_bias : nullptr, g.std_norm ? std_scale : nullptr,
                                                               g.eps, a16, (int) proj.kind);
        if (!gemm(proj, a16, rn, d_out + (size_t) r0 * g.out_dim, dtype(proj.kind), err)) return false;
    }
    if (!sync_err("the projection")) return false;
    stage(4);
    rows.resize((size_t) M * g.out_dim);
    if (float* pin = ensure_pin(rows.size())) {
        if (cudaMemcpy(pin, d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        std::memcpy(rows.data(), pin, rows.size() * 4);
    } else {
        if (cudaMemcpy(rows.data(), d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    stage(5);
    if (prof)
        std::fprintf(stderr, "vit-prof gemma4 N=%d: patches %.2f, norm+qkv %.2f, attention %.2f, o-proj+ffn %.2f, pool+projection %.2f, copy-out %.2f ms\n", N,
                     pt[0], pt[1], pt[2], pt[3], pt[4], pt[5]);
    nx = M;
    ny = 1;
    return true;
}

bool VitGpuImpl::load_minicpmv(const Gguf& gg, std::string& err) {
    auto attn = [&](const std::string& p, DevLayer& L) {
        return upload_f32(L.ln1_w, gg, p + "ln1.weight", err) && upload_f32(L.ln1_b, gg, p + "ln1.bias", err) &&
               upload_matrix(L.qkv, gg, std::vector<std::string>{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, err) &&
               upload_f32(L.qkv_b, gg, std::vector<std::string>{p + "attn_q.bias", p + "attn_k.bias", p + "attn_v.bias"}, err) &&
               upload_matrix(L.o, gg, p + "attn_out.weight", err) && upload_f32(L.o_b, gg, p + "attn_out.bias", err);
    };
    if (!upload_f32(patch_w, gg, "v.patch_embd.weight", err) || !upload_f32(patch_b, gg, "v.patch_embd.bias", err) ||
        !upload_f32(pos, gg, "v.position_embd.weight", err) || !upload_f32(post_w, gg, "v.post_ln.weight", err) || !upload_f32(post_b, gg, "v.post_ln.bias", err) ||
        !attn("v.vit_merger.", wm) || !upload_f32(ds_ln_w, gg, "v.vit_merger.ds_ln.weight", err) || !upload_f32(ds_ln_b, gg, "v.vit_merger.ds_ln.bias", err) ||
        !upload_matrix(ds_up, gg, "v.vit_merger.ds_ffn_up.weight", err) || !upload_f32(ds_up_b, gg, "v.vit_merger.ds_ffn_up.bias", err) ||
        !upload_matrix(ds_down, gg, "v.vit_merger.ds_ffn_down.weight", err) || !upload_f32(ds_down_b, gg, "v.vit_merger.ds_ffn_down.bias", err) ||
        !upload_f32(mmn_w, gg, "mm.input_norm.weight", err) || !upload_f32(mmn_b, gg, "mm.input_norm.bias", err) ||
        !upload_matrix(mm_up, gg, "mm.up.weight", err) || !upload_f32(mm_up_b, gg, "mm.up.bias", err) ||
        !upload_matrix(mm_down, gg, "mm.down.weight", err) || !upload_f32(mm_down_b, gg, "mm.down.bias", err))
        return false;
    const char* fc1 = g.swapped_ffn_names ? "ffn_down" : "ffn_up";
    const char* fc2 = g.swapped_ffn_names ? "ffn_up" : "ffn_down";
    layers.assign((size_t) g.layers, DevLayer{});
    for (int il = 0; il < g.layers; ++il) {
        DevLayer& L = layers[(size_t) il];
        const std::string p = "v.blk." + std::to_string(il) + ".";
        if (!attn(p, L) || !upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
            !upload_matrix(L.up, gg, p + fc1 + ".weight", err) || !upload_f32(L.up_b, gg, p + fc1 + ".bias", err) ||
            !upload_matrix(L.down, gg, p + fc2 + ".weight", err) || !upload_f32(L.down_b, gg, p + fc2 + ".bias", err))
            return false;
    }
    return true;
}

// MiniCPM-V 4.7's tower on one tile on the GPU: VitCpu's encode_minicpmv with the products by the BLAS (16-bit inputs, float32 sums), the attention by
// attend() (the scale in q), the window merger's 4-token attention by k_window_attn.  d_ctx holds in turn the patch matrix, the attention context, the
// downsample's and the final merger's gathered rows (4 D floats a row: N / 4 and N / 16 rows), and the output rows (d_out, over the gathered rows the
// last chunk no longer reads); d_y the post norm's float32 rows before the final gather.
bool VitGpuImpl::encode_minicpmv(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    if (layers.empty()) { err = "the tower is not loaded"; return false; }
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, T = g.pos_grid, D4 = 4 * D;
    if (img.w <= 0 || img.h <= 0 || img.w % (P * 4) != 0 || img.h % (P * 4) != 0) { err = "the tile size is not a multiple of patch * 4"; return false; }
    if (H > 32 || HD % 8 != 0) { err = "this tower's heads are not handled by the GPU kernels"; return false; }
    const int pw = img.w / P, ph = img.h / P, N = pw * ph, hw = pw / 2, hh = ph / 2, N2 = hw * hh, M = (hw / 2) * (hh / 2);
    if (cudaSetDevice(device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
    if (!size_buffers(N, err)) return false;
    const int R = std::min(N, kRows);
    // the wide products (the downsample's up to ds_ffn, the merger's up) and their 4 D-wide norms run in chunks that fit d_y, d_f16 and d_a
    const size_t f16_elems = (size_t) R * std::max(g.ffn, g.merger_hidden);
    const int RC = (int) std::max<size_t>(1, std::min({(size_t) R / 4, y_elems / (size_t) std::max(g.ds_ffn, g.merger_hidden), f16_elems / (size_t) g.ds_ffn}));
    if ((size_t) N2 * D > y_elems || (size_t) 3 * img.w * img.h > y_elems) { err = "the tile is larger than the work buffers"; return false; }
    auto sync_err = [&](const char* what) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
        return true;
    };
    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    double pt[6] = {0, 0, 0, 0, 0, 0};
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pmark = prof ? pclock() : 0.0;
    auto stage = [&](int i) {
        if (!prof) return;
        (void) cudaDeviceSynchronize();
        const double now = pclock();
        pt[i] += now - pmark;
        pmark = now;
    };
    const int K0 = 3 * P * P;
    {
        const size_t n_chw = img.chw.size();
        const float* src_chw = img.chw.data();
        if (float* pin = ensure_pin(n_chw)) {
            std::memcpy(pin, src_chw, n_chw * sizeof(float));
            src_chw = pin;
        }
        if (cudaMemcpy(d_y, src_chw, n_chw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
    }
    k_patches<<<N, 256>>>(d_y, img.w, img.h, P, pw, 0, 0, 1.0f, 0.0f, d_ctx);
    DevW pw_w;
    pw_w.p = patch_w; pw_w.kind = K_F32; pw_w.rows = D; pw_w.cols = K0;
    if (!gemm(pw_w, d_ctx, N, d_x, CUDA_R_32F, err)) return false;
    k_mini_pos<<<N, 256>>>(d_x, patch_b, pos, T, pw, ph, D);
    if (!sync_err("patch embedding")) return false;
    stage(0);

    uint16_t* const a16 = d_a;
    const float qscale = 1.0f / sqrtf((float) HD);
    auto project = [&](const DevLayer& L, int n) {
        for (int r0 = 0; r0 < n; r0 += R) {
            const int rn = std::min(R, n - r0);
            k_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln1_w, L.ln1_b, g.eps, D, a16, (int) L.qkv.kind);
            if (!gemm(L.qkv, a16, rn, d_y, dtype(L.qkv.kind), err)) return false;
            k_mini_qkv<<<rn, 256>>>(d_y, L.qkv_b, r0, D, qscale, d_q16, d_k16, d_v16);
        }
        return true;
    };
    auto out_proj = [&](const DevLayer& L, int n) {      // x += o(ctx)
        for (int r0 = 0; r0 < n; r0 += R) {
            const int rn = std::min(R, n - r0);
            k_cast<<<blocks_for((size_t) rn * D), 256>>>(d_ctx + (size_t) r0 * D, (size_t) rn * D, a16, (int) L.o.kind);
            if (!gemm(L.o, a16, rn, d_y, dtype(L.o.kind), err)) return false;
            k_add_bias_res<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.o_b, D);
        }
        return true;
    };
    auto layer = [&](const DevLayer& L, int n) {
        if (!project(L, n)) return false;
        stage(1);
        if (!attend(n, err)) return false;
        stage(2);
        if (!out_proj(L, n)) return false;
        for (int r0 = 0; r0 < n; r0 += R) {      // x += down(gelu(up(LN2 x)))
            const int rn = std::min(R, n - r0);
            k_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind);
            if (!gemm(L.up, a16, rn, d_y, dtype(L.up.kind), err)) return false;
            k_bias_gelu_cast<<<rn, 256>>>(d_y, L.up_b, F, d_f16, (int) L.down.kind);
            if (!gemm(L.down, d_f16, rn, d_y, dtype(L.down.kind), err)) return false;
            k_add_bias_res<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.down_b, D);
        }
        stage(3);
        return true;
    };

    for (int il = 0; il <= g.insert_layer; ++il)
        if (!layer(layers[(size_t) il], N)) return false;
    // the window merger: attention inside each 2x2 window, its residual; then the downsample MLP of the gathered windows plus their mean, into the first N2 rows of x
    if (!project(wm, N)) return false;
    k_window_attn<<<N2, 32 * H>>>(d_q16, d_k16, d_v16, pw, H, HD, d_ctx);
    if (!out_proj(wm, N)) return false;
    k_gather4<<<N2, 256>>>(d_x, pw, D, d_ctx);
    for (int r0 = 0; r0 < N2; r0 += RC) {
        const int rn = std::min(RC, N2 - r0);
        k_layernorm<<<rn, 256>>>(d_ctx + (size_t) r0 * D4, ds_ln_w, ds_ln_b, g.eps, D4, a16, (int) ds_up.kind);
        if (!gemm(ds_up, a16, rn, d_y, dtype(ds_up.kind), err)) return false;
        k_bias_gelu_cast<<<rn, 256>>>(d_y, ds_up_b, g.ds_ffn, d_f16, (int) ds_down.kind);
        if (!gemm(ds_down, d_f16, rn, d_y, dtype(ds_down.kind), err)) return false;
        k_ds_out<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, ds_down_b, d_ctx + (size_t) r0 * D4, D);
    }
    if (!sync_err("the window merger")) return false;
    stage(4);
    for (int il = g.insert_layer + 1; il < g.layers; ++il)
        if (!layer(layers[(size_t) il], N2)) return false;
    // the post norm (float32, into d_y), the final 2x2 gather and its MLP (erf GELU) into the output rows
    k_layernorm<<<N2, 256>>>(d_x, post_w, post_b, g.eps, D, d_y, (int) K_F32);
    k_gather4<<<M, 256>>>(d_y, hw, D, d_ctx);
    for (int r0 = 0; r0 < M; r0 += RC) {
        const int rn = std::min(RC, M - r0);
        k_layernorm<<<rn, 256>>>(d_ctx + (size_t) r0 * D4, mmn_w, mmn_b, g.eps, D4, a16, (int) mm_up.kind);
        if (!gemm(mm_up, a16, rn, d_y, dtype(mm_up.kind), err)) return false;
        k_bias_gelu_erf_cast<<<rn, 256>>>(d_y, mm_up_b, g.merger_hidden, d_f16, (int) mm_down.kind);
        if (!gemm(mm_down, d_f16, rn, d_out + (size_t) r0 * g.out_dim, dtype(mm_down.kind), err)) return false;
        k_add_bias<<<rn, 256>>>(d_out + (size_t) r0 * g.out_dim, mm_down_b, g.out_dim);
    }
    if (!sync_err("the merger")) return false;
    rows.resize((size_t) M * g.out_dim);
    if (float* pin = ensure_pin(rows.size())) {
        if (cudaMemcpy(pin, d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        std::memcpy(rows.data(), pin, rows.size() * 4);
    } else {
        if (cudaMemcpy(rows.data(), d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    stage(5);
    if (prof)
        std::fprintf(stderr, "vit-prof minicpmv N=%d: patches %.2f, norm+qkv %.2f, attention %.2f, o-proj+ffn %.2f, window merger %.2f, merger+copy-out %.2f ms\n", N,
                     pt[0], pt[1], pt[2], pt[3], pt[4], pt[5]);
    nx = hw / 2;
    ny = hh / 2;
    return true;
}

bool VitGpuImpl::load_inkling(const Gguf& gg, std::string& err) {
    auto put = [&](float*& dst, const std::vector<float>& h) {
#if !defined(STRATA_VIT_HIP)
        if (bulk_recording) {
            BulkOp op{};
            op.op = BulkOp::OP_HOST_BYTES;
            op.target_f32 = &dst;
            op.nbytes = h.size() * 4;
            op.host_bytes.resize(op.nbytes);
            if (op.nbytes > 0) std::memcpy(op.host_bytes.data(), h.data(), op.nbytes);
            bulk_push(std::move(op));
            return true;
        }
#endif
        if (!alloc(dst, h.size(), err, true)) return false;
        return cudaMemcpy(dst, h.data(), h.size() * 4, cudaMemcpyHostToDevice) == cudaSuccess || (err = "GPU copy failed", false);
    };
    auto host = [&](const char* name, std::vector<float>& h) {
        const GgufTensorInfo* t = gg.tensor(name);
        if (!t) { err = std::string("the mmproj file lacks the tensor ") + name; return false; }
        h.resize((size_t) t->nelem());
        return gg.read_f32(*t, h.data(), err);
    };
    std::vector<float> c, cp;
    if (!host("v.class_embd", c) || !host("v.class_position_embd.weight", cp)) return false;
    for (size_t i = 0; i < c.size(); ++i) c[i] += cp[i];   // ggml_add(class_embedding, class_position_embedding)
    if (!put(cls, c) || !upload_f32(patch_w, gg, "v.patch_embd.weight", err) || !upload_f32(pos, gg, "v.position_embd.weight", err) ||
        !upload_f32(pre_w, gg, "v.pre_ln.weight", err) || !upload_f32(pre_b, gg, "v.pre_ln.bias", err) ||
        !upload_matrix(mm0, gg, "mm.1.weight", err) || !upload_matrix(mm2, gg, "mm.2.weight", err))
        return false;
    if (g.post_ln && (!upload_f32(post_w, gg, "v.post_ln.weight", err) || !upload_f32(post_b, gg, "v.post_ln.bias", err))) return false;
    if (g.mm_bias) {
        if (!upload_f32(mm0_b, gg, "mm.1.bias", err) || !upload_f32(mm2_b, gg, "mm.2.bias", err)) return false;
    } else if (!put(mm0_b, std::vector<float>((size_t) g.merger_hidden, 0.0f)) || !put(mm2_b, std::vector<float>((size_t) g.out_dim, 0.0f))) {
        return false;
    }
    layers.assign((size_t) g.layers, DevLayer{});
    ls1.assign((size_t) g.layers, nullptr);
    ls2.assign((size_t) g.layers, nullptr);
    for (int il = 0; il < g.layers; ++il) {
        DevLayer& L = layers[(size_t) il];
        const std::string p = "v.blk." + std::to_string(il) + ".";
        if (!upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
            !upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
            !upload_matrix(L.qkv, gg, std::vector<std::string>{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, err) ||
            !upload_f32(L.qkv_b, gg, std::vector<std::string>{p + "attn_q.bias", p + "attn_k.bias", p + "attn_v.bias"}, err) ||
            !upload_matrix(L.o, gg, p + "attn_out.weight", err) || !upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
            !upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !upload_f32(L.up_b, gg, p + "ffn_up.bias", err) ||
            !upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !upload_f32(L.down_b, gg, p + "ffn_down.bias", err) ||
            !upload_f32(ls1[(size_t) il], gg, p + "ls1.weight", err) || !upload_f32(ls2[(size_t) il], gg, p + "ls2.weight", err))
            return false;
    }
    return true;
}

// Inkling 2 Mini's tower on the GPU: VitCpu's encode_inkling with the products by the BLAS (16-bit inputs, float32 sums) and the attention by attend()
// (q scaled by 1 / sqrt(head)).  Row 0 of every buffer is the CLS row, rows 1.. the patches in reading order.
bool VitGpuImpl::encode_inkling(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    if (layers.empty()) { err = "the tower is not loaded"; return false; }
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, G = g.pos_grid, K = g.merge;
    if (img.w <= 0 || img.h <= 0 || img.w % (P * K) != 0 || img.h % (P * K) != 0) { err = "the picture size is not a multiple of patch * merge"; return false; }
    if (H > 32 || HD % 4 != 0 || HD > kVitGpuMaxHeadDim || K != 2) { err = "this tower's heads or merge are not handled by the GPU kernels"; return false; }
    const int pw = img.w / P, ph = img.h / P, N = pw * ph, N1 = N + 1;
    if (cudaSetDevice(device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
    if (!size_buffers(N1, err)) return false;
    const int R = std::min(N1, kRows);
    if ((size_t) 3 * img.w * img.h > y_elems) { err = "the picture is larger than the work buffers"; return false; }
    auto sync_err = [&](const char* what) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
        return true;
    };
    const int K0 = 3 * P * P;
    {
        const size_t n_chw = img.chw.size();
        const float* src_chw = img.chw.data();
        if (float* pin = ensure_pin(n_chw)) {
            std::memcpy(pin, src_chw, n_chw * sizeof(float));
            src_chw = pin;
        }
        if (cudaMemcpy(d_y, src_chw, n_chw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
    }
    k_patches<<<N, 256>>>(d_y, img.w, img.h, P, pw, 0, 0, 1.0f, 0.0f, d_ctx);
    DevW pw_w;
    pw_w.p = patch_w; pw_w.kind = K_F32; pw_w.rows = D; pw_w.cols = K0;
    if (!gemm(pw_w, d_ctx, N, d_x + D, CUDA_R_32F, err)) return false;
    k_ink_pos<<<N1, 256>>>(d_x, cls, pos, G, pw, ph, D);
    k_layernorm<<<N1, 256>>>(d_x, pre_w, pre_b, g.eps, D, d_x, (int) K_F32);   // in place: a row's sums are taken before it is written
    if (!sync_err("patch embedding")) return false;

    const float theta_scale = powf(g.rope_theta, -2.0f / (float) (HD / 2));
    const float qscale = 1.0f / sqrtf((float) HD);
    const bool fuse_single = N1 <= R;
    uint16_t* const a16 = d_a;
    for (int il = 0; il < g.layers; ++il) {
        const DevLayer& L = layers[(size_t) il];
        for (int r0 = 0; r0 < N1; r0 += R) {      // norm, the joined q, k, v product, the biases and the rotary, into F16
            const int rn = std::min(R, N1 - r0);
            if (!(fuse_single && il > 0))
                k_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln1_w, L.ln1_b, g.eps, D, a16, (int) L.qkv.kind);
            if (!gemm(L.qkv, a16, rn, d_y, dtype(L.qkv.kind), err)) return false;
            k_ink_qkv<<<rn, 256>>>(d_y, L.qkv_b, r0, pw, H, HD, theta_scale, qscale, d_q16, d_k16, d_v16);
        }
        if (!attend(N1, err)) return false;
        for (int r0 = 0; r0 < N1; r0 += R) {      // x += ls1 * o(ctx); x += ls2 * down(gelu_erf(up(LN2 x)))
            const int rn = std::min(R, N1 - r0);
            k_cast<<<blocks_for((size_t) rn * D), 256>>>(d_ctx + (size_t) r0 * D, (size_t) rn * D, a16, (int) L.o.kind);
            if (!gemm(L.o, a16, rn, d_y, dtype(L.o.kind), err)) return false;
            if (fuse_single) {
                k_ls_res_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.o_b, ls1[(size_t) il], L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind);
            } else {
                k_ls_res<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.o_b, ls1[(size_t) il], D);
                k_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind);
            }
            if (!gemm(L.up, a16, rn, d_y, dtype(L.up.kind), err)) return false;
            k_bias_gelu_erf_cast<<<rn, 256>>>(d_y, L.up_b, F, d_f16, (int) L.down.kind);
            if (!gemm(L.down, d_f16, rn, d_y, dtype(L.down.kind), err)) return false;
            if (fuse_single && il + 1 < g.layers) {
                const DevLayer& Ln = layers[(size_t) il + 1];
                k_ls_res_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.down_b, ls2[(size_t) il], Ln.ln1_w, Ln.ln1_b, g.eps, D, a16, (int) Ln.qkv.kind);
            } else {
                k_ls_res<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.down_b, ls2[(size_t) il], D);
            }
        }
    }
    if (g.post_ln) k_layernorm<<<N1, 256>>>(d_x, post_w, post_b, g.eps, D, d_x, (int) K_F32);
    if (!sync_err("the layers")) return false;
    // the merge (each 2x2 square of patches one row of four: left top, right top, left bottom, right bottom), mm.1, the erf GELU, mm.2
    const int ox = pw / 2, oy = ph / 2, M = ox * oy, D4 = 4 * D, RC = std::max(1, R / 4);
    k_gather4<<<M, 256>>>(d_x + D, pw, D, d_ctx);
    for (int r0 = 0; r0 < M; r0 += RC) {
        const int rn = std::min(RC, M - r0);
        k_cast<<<blocks_for((size_t) rn * D4), 256>>>(d_ctx + (size_t) r0 * D4, (size_t) rn * D4, a16, (int) mm0.kind);
        if (!gemm(mm0, a16, rn, d_y, dtype(mm0.kind), err)) return false;
        k_bias_gelu_erf_cast<<<rn, 256>>>(d_y, mm0_b, g.merger_hidden, d_f16, (int) mm2.kind);
        if (!gemm(mm2, d_f16, rn, d_out + (size_t) r0 * g.out_dim, dtype(mm2.kind), err)) return false;
        k_add_bias<<<rn, 256>>>(d_out + (size_t) r0 * g.out_dim, mm2_b, g.out_dim);
    }
    if (!sync_err("the merger")) return false;
    rows.resize((size_t) M * g.out_dim);
    if (float* pin = ensure_pin(rows.size())) {
        if (cudaMemcpy(pin, d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        std::memcpy(rows.data(), pin, rows.size() * 4);
    } else {
        if (cudaMemcpy(rows.data(), d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    nx = ox;
    ny = oy;
    return true;
}


bool VitGpuImpl::load_pixtral(const Gguf& gg, std::string& err) {
    if (!upload_f32(patch_w, gg, "v.patch_embd.weight", err) || !upload_f32(pix_pre_w, gg, "v.pre_ln.weight", err) ||
        !upload_f32(pix_in_norm, gg, "mm.input_norm.weight", err) || !upload_matrix(pix_pm, gg, "mm.patch_merger.weight", err) ||
        !upload_matrix(pix_mm1, gg, "mm.1.weight", err) || !upload_matrix(pix_mm2, gg, "mm.2.weight", err))
        return false;
    if (g.img_break) {
        const GgufTensorInfo* t = gg.tensor("v.token_embd.img_break");
        if (!t) { err = "the mmproj file lacks v.token_embd.img_break"; return false; }
        pix_img_break.resize((size_t) t->nelem());
        if (!gg.read_f32(*t, pix_img_break.data(), err)) return false;
    }
    players.assign((size_t) g.layers, DevPix{});
    for (int il = 0; il < g.layers; ++il) {
        DevPix& L = players[(size_t) il];
        const std::string p = "v.blk." + std::to_string(il) + ".";
        if (!upload_f32(L.ln1, gg, p + "ln1.weight", err) || !upload_f32(L.ln2, gg, p + "ln2.weight", err) ||
            !upload_matrix(L.qkv, gg, std::vector<std::string>{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, err) ||
            !upload_matrix(L.o, gg, p + "attn_out.weight", err) ||
            !upload_matrix(L.gu, gg, std::vector<std::string>{p + "ffn_gate.weight", p + "ffn_up.weight"}, err) ||
            !upload_matrix(L.down, gg, p + "ffn_down.weight", err))
            return false;
    }
    return true;
}

// Pixtral's tower on the GPU: VitCpu's encode_pixtral with the products by the BLAS (16-bit inputs, float32 sums) and the attention by attend().
// Patches stay in reading order; the 2x2 merger gathers channel-major (ggml's im2col) and the [IMG_BREAK] row goes after every merged row but
// the last when the file has one.
bool VitGpuImpl::encode_pixtral(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    if (players.empty()) { err = "the tower is not loaded"; return false; }
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, K = g.merge;
    if (HD > 128 || HD % 4 != 0) { err = "this head size is not handled by the GPU attention kernel"; return false; }
    if (img.w <= 0 || img.h <= 0 || img.w % (P * K) != 0 || img.h % (P * K) != 0) {
        err = "the picture size is not a multiple of patch * merge";
        return false;
    }
    const int pw = img.w / P, ph = img.h / P, N = pw * ph;
    if (cudaSetDevice(device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
    if (!size_buffers(N, err)) return false;
    auto sync_err = [&](const char* what) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
        return true;
    };
    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    double pt[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pmark = prof ? pclock() : 0.0;
    auto stage = [&](int i) {
        if (!prof) return;
        (void) cudaDeviceSynchronize();
        const double now = pclock();
        pt[i] += now - pmark;
        pmark = now;
    };
    const int K0 = 3 * P * P;
    const size_t n_chw = img.chw.size();
    if (3 * (size_t) img.w * (size_t) img.h > y_elems) { err = "the picture is larger than the work buffers"; return false; }
    {
        const float* src_chw = img.chw.data();
        if (float* pin = ensure_pin(n_chw)) {
            std::memcpy(pin, src_chw, n_chw * sizeof(float));
            src_chw = pin;
        }
        if (cudaMemcpy(d_y, src_chw, n_chw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
        k_patches<<<N, 256>>>(d_y, img.w, img.h, P, pw, 0, 0, 1.0f, 0.0f, d_ctx);
    }
    DevW pw_w;
    pw_w.p = patch_w;
    pw_w.kind = K_F32;
    pw_w.rows = D;
    pw_w.cols = K0;
    if (!gemm(pw_w, d_ctx, N, d_x, CUDA_R_32F, err)) return false;
    k_rms_cast<<<N, 256>>>(d_x, pix_pre_w, g.eps, D, d_x, (int) K_F32);
    if (!sync_err("patch embedding")) return false;
    stage(0);

    const float qscale = 1.0f / sqrtf((float) HD);
    const int R = kRows;
    uint16_t* const a16 = d_a;
    for (int il = 0; il < (int) players.size(); ++il) {
        const DevPix& L = players[(size_t) il];
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rn = std::min(R, N - r0);
            k_rms_cast<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln1, g.eps, D, a16, (int) L.qkv.kind);
            if (!gemm(L.qkv, a16, rn, d_y, dtype(L.qkv.kind), err)) return false;
            k_pix_qkv<<<rn, 256>>>(d_y, r0, pw, H, HD, g.rope_theta, qscale, d_q16, d_k16, d_v16);
        }
        stage(2);
        if (!attend(N, err)) return false;
        stage(3);
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rn = std::min(R, N - r0);
            k_cast<<<blocks_for((size_t) rn * D), 256>>>(d_ctx + (size_t) r0 * D, (size_t) rn * D, a16, (int) L.o.kind);
            if (!gemm(L.o, a16, rn, d_y, dtype(L.o.kind), err)) return false;
            k_pix_add<<<blocks_for((size_t) rn * D), 256>>>(d_x + (size_t) r0 * D, d_y, (size_t) rn * D);
            k_rms_cast<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln2, g.eps, D, a16, (int) L.gu.kind);
            if (!gemm(L.gu, a16, rn, d_y, dtype(L.gu.kind), err)) return false;
            k_pix_silu_gate_cast<<<rn, 256>>>(d_y, F, d_f16, (int) L.down.kind);
            if (!gemm(L.down, d_f16, rn, d_y, dtype(L.down.kind), err)) return false;
            k_pix_add<<<blocks_for((size_t) rn * D), 256>>>(d_x + (size_t) r0 * D, d_y, (size_t) rn * D);
        }
        stage(4);
    }
    if (!sync_err("the layers")) return false;
    k_rms_cast<<<N, 256>>>(d_x, pix_in_norm, g.eps, D, d_x, (int) K_F32);

    const int ox = pw / K, oy = ph / K, M = ox * oy, O = g.out_dim;
    const int RM = std::max(1, R / (K * K));
    for (int r0 = 0; r0 < M; r0 += RM) {
        const int rn = std::min(RM, M - r0);
        k_pix_gather_cast<<<rn, 256>>>(d_x, pw, K, D, r0, a16, (int) pix_pm.kind);
        if (!gemm(pix_pm, a16, rn, d_y, dtype(pix_pm.kind), err)) return false;
        k_cast<<<blocks_for((size_t) rn * (size_t) g.patch_merger_out), 256>>>(d_y, (size_t) rn * (size_t) g.patch_merger_out,
                                                                                d_f16, (int) pix_mm1.kind);
        if (!gemm(pix_mm1, d_f16, rn, d_y, dtype(pix_mm1.kind), err)) return false;
        k_pix_gelu_cast<<<rn, 256>>>(d_y, g.merger_hidden, d_f16, (int) pix_mm2.kind);
        if (!gemm(pix_mm2, d_f16, rn, d_out + (size_t) r0 * O, dtype(pix_mm2.kind), err)) return false;
    }
    if (!sync_err("the merger")) return false;
    stage(5);

    std::vector<float> merged((size_t) M * (size_t) O);
    if (float* pin = ensure_pin(merged.size())) {
        if (cudaMemcpy(pin, d_out, merged.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        std::memcpy(merged.data(), pin, merged.size() * 4);
    } else {
        if (cudaMemcpy(merged.data(), d_out, merged.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    const int total = M + (g.img_break ? std::max(0, oy - 1) : 0);
    rows.assign((size_t) total * (size_t) O, 0.0f);
    if (g.img_break && (size_t) O != pix_img_break.size()) {
        err = "the [IMG_BREAK] embedding has an unexpected size";
        return false;
    }
    int dst_row = 0;
    for (int gy = 0; gy < oy; ++gy) {
        for (int gx = 0; gx < ox; ++gx)
            std::memcpy(&rows[(size_t) dst_row++ * (size_t) O], &merged[(size_t) (gy * ox + gx) * (size_t) O], sizeof(float) * (size_t) O);
        if (g.img_break && gy + 1 < oy) {
            std::memcpy(&rows[(size_t) dst_row++ * (size_t) O], pix_img_break.data(), sizeof(float) * (size_t) O);
        }
    }
    nx = total;
    ny = 1;
    stage(6);
    if (prof)
        std::fprintf(stderr, "vit-prof pixtral N=%d: patches %.2f, norm+qkv %.2f, attention %.2f, o-proj+ffn %.2f, merger %.2f, copy-out %.2f ms\n", N,
                     pt[0], pt[2], pt[3], pt[4], pt[5], pt[6]);
    return true;
}

bool VitGpuImpl::load_muse_glimmer(const Gguf& gg, std::string& err) {
    {   // patch embedding: 1 or 2 temporal taps summed for still images, float32, no bias
        const GgufTensorInfo* t0 = gg.tensor("v.patch_embd.weight");
        if (!t0) { err = "the mmproj file lacks v.patch_embd.weight"; return false; }
        std::vector<float> w0((size_t) t0->nelem()), w1;
        if (!gg.read_f32(*t0, w0.data(), err)) return false;
        if (g.patch_taps == 2) {
            const GgufTensorInfo* t1 = gg.tensor("v.patch_embd.weight.1");
            w1.resize(w0.size());
            if (!t1 || !gg.read_f32(*t1, w1.data(), err)) {
                if (err.empty()) err = "the mmproj file lacks v.patch_embd.weight.1";
                return false;
            }
            for (size_t i = 0; i < w0.size(); ++i) w0[i] += w1[i];
        }
#if !defined(STRATA_VIT_HIP)
        if (bulk_recording) {
            BulkOp op{};
            op.op = BulkOp::OP_HOST_BYTES;
            op.target_f32 = &patch_w;
            op.nbytes = w0.size() * 4;
            op.host_bytes.resize(op.nbytes);
            if (op.nbytes > 0) std::memcpy(op.host_bytes.data(), w0.data(), op.nbytes);
            bulk_push(std::move(op));
        } else
#endif
        {
            if (!alloc(patch_w, w0.size(), err, true)) return false;
            if (cudaMemcpy(patch_w, w0.data(), w0.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
        }
    }
    if (!upload_f32(pos, gg, "v.position_embd.weight", err) ||
        !upload_f32(pre_w, gg, "v.pre_ln.weight", err) || !upload_f32(pre_b, gg, "v.pre_ln.bias", err) ||
        !upload_f32(post_w, gg, "v.post_ln.weight", err) || !upload_f32(post_b, gg, "v.post_ln.bias", err) ||
        !upload_matrix(mm0, gg, "mm.0.weight", err) || !upload_matrix(mm1, gg, "mm.1.weight", err) ||
        !upload_matrix(mm2, gg, "mm.2.weight", err))
        return false;
    layers.assign((size_t) g.layers, DevLayer{});
    for (int il = 0; il < g.layers; ++il) {
        DevLayer& L = layers[(size_t) il];
        const std::string p = "v.blk." + std::to_string(il) + ".";
        if (!upload_f32(L.ln1_w, gg, p + "ln1.weight", err) || !upload_f32(L.ln1_b, gg, p + "ln1.bias", err) ||
            !upload_f32(L.ln2_w, gg, p + "ln2.weight", err) || !upload_f32(L.ln2_b, gg, p + "ln2.bias", err) ||
            !upload_matrix(L.qkv, gg, std::vector<std::string>{p + "attn_q.weight", p + "attn_k.weight", p + "attn_v.weight"}, err) ||
            !upload_f32(L.qkv_b, gg, std::vector<std::string>{p + "attn_q.bias", p + "attn_k.bias", p + "attn_v.bias"}, err) ||
            !upload_matrix(L.o, gg, p + "attn_out.weight", err) || !upload_f32(L.o_b, gg, p + "attn_out.bias", err) ||
            !upload_matrix(L.up, gg, p + "ffn_up.weight", err) || !upload_f32(L.up_b, gg, p + "ffn_up.bias", err) ||
            !upload_matrix(L.down, gg, p + "ffn_down.weight", err) || !upload_f32(L.down_b, gg, p + "ffn_down.bias", err))
            return false;
    }
    return true;
}

// Meta Muse Glimmer 1.5 / 1.0 tower on CUDA / HIP: VitCpu::encode_muse_glimmer with cuBLAS / hipBLAS products,
// sparse window attention via attend_range on contiguous sp_slens slices, channel-outer pixel shuffle, and 3-layer MLP.
bool VitGpuImpl::encode_muse_glimmer(const PreparedImage& img, std::vector<float>& rows, int& nx, int& ny, std::string& err) {
    if (layers.empty()) { err = "the tower is not loaded"; return false; }
    const int P = g.patch, D = g.width, H = g.heads, HD = g.head_dim, F = g.ffn, G = g.pos_grid, K = g.merge;
    if (img.w <= 0 || img.h <= 0 || img.w % (P * K) != 0 || img.h % (P * K) != 0) {
        err = "the picture size is not a multiple of patch * merge";
        return false;
    }
    if (HD > 128 || HD % 4 != 0) { err = "this tower's heads are not handled by the GPU kernels"; return false; }
    const int pw = img.w / P, ph = img.h / P, N = pw * ph;
    if (cudaSetDevice(device) != cudaSuccess) { err = "cannot use the GPU"; return false; }
    if (!size_buffers(N, err)) return false;
    const int R = std::min(N, kRows);
    if ((size_t) 3 * img.w * img.h > y_elems) { err = "the picture is larger than the work buffers"; return false; }
    auto sync_err = [&](const char* what) {
        const cudaError_t e = cudaGetLastError();
        if (e != cudaSuccess) { err = std::string(what) + ": " + cudaGetErrorString(e); return false; }
        return true;
    };
    static const bool prof = std::getenv("STRATA_VIT_PROF") != nullptr;
    double pt[6] = {0, 0, 0, 0, 0, 0};
    auto pclock = [] { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); };
    double pmark = prof ? pclock() : 0.0;
    auto stage = [&](int i) {
        if (!prof) return;
        (void) cudaDeviceSynchronize();
        const double now = pclock();
        pt[i] += now - pmark;
        pmark = now;
    };

    const MuseWindowPlan plan = muse_glimmer_window_plan(pw, ph, G);
    if (cudaMemcpy(d_pos_w, plan.pos_w.data(), (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_pos_h, plan.pos_h.data(), (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "GPU copy failed";
        return false;
    }
    if (!plan.identity) {
        if (cudaMemcpy(d_perm, plan.sp_perm.data(), (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess ||
            cudaMemcpy(d_inv_perm, plan.inv_perm.data(), (size_t) N * sizeof(int32_t), cudaMemcpyHostToDevice) != cudaSuccess) {
            err = "GPU copy failed";
            return false;
        }
    }

    const int K0 = 3 * P * P;
    {
        const size_t n_chw = img.chw.size();
        const float* src_chw = img.chw.data();
        if (float* pin = ensure_pin(n_chw)) {
            std::memcpy(pin, src_chw, n_chw * sizeof(float));
            src_chw = pin;
        }
        if (cudaMemcpy(d_y, src_chw, n_chw * sizeof(float), cudaMemcpyHostToDevice) != cudaSuccess) { err = "GPU copy failed"; return false; }
    }
    k_patches<<<N, 256>>>(d_y, img.w, img.h, P, pw, 0, 0, 1.0f, 0.0f, d_ctx);
    DevW pw_w;
    pw_w.p = patch_w; pw_w.kind = K_F32; pw_w.rows = D; pw_w.cols = K0;
    if (!gemm(pw_w, d_ctx, N, d_x, CUDA_R_32F, err)) return false;
    k_muse_pos<<<N, 256>>>(d_x, pos, G, pw, ph, g.muse_swap_pos_wh ? 1 : 0, D);
    if (plan.identity) {
        k_layernorm<<<N, 256>>>(d_x, pre_w, pre_b, g.eps, D, d_x, (int) K_F32);
    } else {
        k_layernorm<<<N, 256>>>(d_x, pre_w, pre_b, g.eps, D, d_ctx, (int) K_F32);
        k_muse_gather_rows<<<N, 256>>>(d_ctx, d_perm, D, d_x);
    }
    if (!sync_err("patch embedding")) return false;
    stage(0);

    const float theta_scale = powf(g.rope_theta, -2.0f / (float) (HD / 2));
    const float qscale = 1.0f / sqrtf((float) HD);
    const bool fuse_single = !prof && N <= R;
    uint16_t* const a16 = d_a;
    for (int il = 0; il < g.layers; ++il) {
        const DevLayer& L = layers[(size_t) il];
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rn = std::min(R, N - r0);
            if (!(fuse_single && il > 0))
                k_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln1_w, L.ln1_b, g.eps, D, a16, (int) L.qkv.kind);
            if (!gemm(L.qkv, a16, rn, d_y, dtype(L.qkv.kind), err)) return false;
            k_muse_qkv<<<rn, 256>>>(d_y, L.qkv_b, d_pos_w, d_pos_h, r0, H, HD, theta_scale, qscale, d_q16, d_k16, d_v16);
        }
        stage(1);
        const bool is_global = muse_glimmer_is_global_layer(il, g.layers, g.sparse_factor) || plan.identity;
        if (is_global) {
            if (!attend_range(0, N, err)) return false;
        } else {
            int off = 0;
            for (int s : plan.sp_slens) {
                if (!attend_range(off, s, err)) return false;
                off += s;
            }
        }
        stage(2);
        for (int r0 = 0; r0 < N; r0 += R) {
            const int rn = std::min(R, N - r0);
            k_cast<<<blocks_for((size_t) rn * D), 256>>>(d_ctx + (size_t) r0 * D, (size_t) rn * D, a16, (int) L.o.kind);
            if (!gemm(L.o, a16, rn, d_y, dtype(L.o.kind), err)) return false;
            if (fuse_single) {
                k_res_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.o_b, L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind);
            } else {
                k_add_bias_res<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.o_b, D);
                k_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, L.ln2_w, L.ln2_b, g.eps, D, a16, (int) L.up.kind);
            }
            if (!gemm(L.up, a16, rn, d_y, dtype(L.up.kind), err)) return false;
            k_bias_gelu_erf_cast<<<rn, 256>>>(d_y, L.up_b, F, d_f16, (int) L.down.kind);
            if (!gemm(L.down, d_f16, rn, d_y, dtype(L.down.kind), err)) return false;
            if (fuse_single && il + 1 < g.layers) {
                const DevLayer& Ln = layers[(size_t) il + 1];
                k_res_layernorm<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.down_b, Ln.ln1_w, Ln.ln1_b, g.eps, D, a16, (int) Ln.qkv.kind);
            } else {
                k_add_bias_res<<<rn, 256>>>(d_x + (size_t) r0 * D, d_y, L.down_b, D);
            }
        }
        stage(3);
    }
    if (plan.identity) {
        k_layernorm<<<N, 256>>>(d_x, post_w, post_b, g.eps, D, d_x, (int) K_F32);
    } else {
        k_layernorm<<<N, 256>>>(d_x, post_w, post_b, g.eps, D, d_ctx, (int) K_F32);
        k_muse_gather_rows<<<N, 256>>>(d_ctx, d_inv_perm, D, d_x);
    }
    if (!sync_err("the layers")) return false;

    // Channel-outer pixel shuffle + 3-layer bias-less erf-GELU MLP (mm.0 -> mm.1 -> mm.2), writing into d_out (== d_ctx)
    const int ox = pw / K, oy = ph / K, M = ox * oy, RM = std::max(1, R / (K * K));
    for (int r0 = 0; r0 < M; r0 += RM) {
        const int rn = std::min(RM, M - r0);
        k_muse_pixel_shuffle<<<rn, 256>>>(d_x, pw, K, D, r0, a16, (int) mm0.kind);
        if (!gemm(mm0, a16, rn, d_y, dtype(mm0.kind), err)) return false;
        k_gelu_erf_cast<<<rn, 256>>>(d_y, g.merger_hidden, d_f16, (int) mm1.kind);
        if (!gemm(mm1, d_f16, rn, d_y, dtype(mm1.kind), err)) return false;
        k_gelu_erf_cast<<<rn, 256>>>(d_y, g.mm1_hidden, d_f16, (int) mm2.kind);
        if (!gemm(mm2, d_f16, rn, d_out + (size_t) r0 * g.out_dim, dtype(mm2.kind), err)) return false;
    }
    if (!sync_err("the projector")) return false;
    stage(4);

    rows.resize((size_t) M * g.out_dim);
    if (float* pin = ensure_pin(rows.size())) {
        if (cudaMemcpy(pin, d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
        std::memcpy(rows.data(), pin, rows.size() * 4);
    } else {
        if (cudaMemcpy(rows.data(), d_out, rows.size() * 4, cudaMemcpyDeviceToHost) != cudaSuccess) { err = std::string("GPU copy failed: ") + cudaGetErrorString(cudaGetLastError()); return false; }
    }
    stage(5);
    if (prof)
        std::fprintf(stderr, "vit-prof muse-glimmer N=%d: patches %.2f, ln+qkv %.2f, attention %.2f, o-proj+ffn %.2f, merger %.2f, copy-out %.2f ms\n",
                     N, pt[0], pt[1], pt[2], pt[3], pt[4], pt[5]);
    nx = ox;
    ny = oy;
    return true;
}

#if defined(STRATA_VIT_CUDA)
bool vit_cuda_test_prep_patches(const ImageU8& src, const VitGeometry& g, int min_tokens, int max_tokens, std::vector<float>& patches_out, int& pw, int& ph,
                                std::string& err) {
    QwenPrepPlan plan;
    if (!build_qwen_prep_plan(src, g, min_tokens, max_tokens, plan, err)) return false;
    pw = plan.pw;
    ph = plan.ph;
    if (cudaSetDevice(0) != cudaSuccess) { err = "cannot use GPU 0"; return false; }
    const size_t out_elems = (size_t) plan.N * 3 * (size_t) g.patch * (size_t) g.patch;
    uint8_t* d_scratch = nullptr;
    float* d_out = nullptr;
    auto cleanup = [&]() {
        if (d_scratch) (void) cudaFree(d_scratch);
        if (d_out) (void) cudaFree(d_out);
    };
    if (cudaMalloc(&d_scratch, plan.total_scratch_bytes) != cudaSuccess || cudaMalloc(&d_out, out_elems * sizeof(float)) != cudaSuccess) {
        err = std::string("GPU memory: ") + cudaGetErrorString(cudaGetLastError());
        cleanup();
        return false;
    }
    std::vector<uint8_t> host_buf(plan.upload_bytes);
    pack_qwen_prep_upload(host_buf.data(), src, plan);
    if (cudaMemcpy(d_scratch, host_buf.data(), plan.upload_bytes, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "GPU copy failed";
        cleanup();
        return false;
    }
    launch_qwen_prep_kernels(d_scratch, plan.need_h ? (d_scratch + plan.off_tmp) : nullptr, src, g, plan, d_out);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("GPU prep kernel failed: ") + cudaGetErrorString(cudaGetLastError());
        cleanup();
        return false;
    }
    patches_out.resize(out_elems);
    if (cudaMemcpy(patches_out.data(), d_out, out_elems * sizeof(float), cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "GPU D2H copy failed";
        cleanup();
        return false;
    }
    cleanup();
    return true;
}

bool vit_cuda_test_fa_bq128(int N, int H, int HD, const uint16_t* q_f16, const uint16_t* k_f16, const uint16_t* v_f16, std::vector<float>& out_ref_bq64,
                            std::vector<float>& out_bq128_f32, std::vector<uint16_t>& out_bq128_f16, bool& skipped_sm80, std::string& err) {
    skipped_sm80 = false;
    if (N <= 0 || H <= 0 || HD <= 0 || HD % 8 != 0) { err = "bad FA test shape"; return false; }
    const int hdp = (HD + 15) / 16 * 16;
    if (hdp != 64 && hdp != 80) { err = "unsupported HDP for BQ128 test"; return false; }
    if (cudaSetDevice(0) != cudaSuccess) { err = "cannot use GPU 0"; return false; }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0) != cudaSuccess || major < 8) {
        (void) cudaGetLastError();
        skipped_sm80 = true;
        return true;
    }
    const int D = H * HD;
    const size_t elems = (size_t) N * (size_t) D;
    __half *d_q = nullptr, *d_k = nullptr, *d_v = nullptr, *d_o16 = nullptr;
    float *d_ref = nullptr, *d_o32 = nullptr;
    auto cleanup = [&]() {
        if (d_q) (void) cudaFree(d_q);
        if (d_k) (void) cudaFree(d_k);
        if (d_v) (void) cudaFree(d_v);
        if (d_ref) (void) cudaFree(d_ref);
        if (d_o32) (void) cudaFree(d_o32);
        if (d_o16) (void) cudaFree(d_o16);
    };
    if (cudaMalloc(&d_q, elems * 2) != cudaSuccess || cudaMalloc(&d_k, elems * 2) != cudaSuccess || cudaMalloc(&d_v, elems * 2) != cudaSuccess ||
        cudaMalloc(&d_ref, elems * 4) != cudaSuccess || cudaMalloc(&d_o32, elems * 4) != cudaSuccess || cudaMalloc(&d_o16, elems * 2) != cudaSuccess) {
        err = std::string("GPU memory: ") + cudaGetErrorString(cudaGetLastError());
        cleanup();
        return false;
    }
    if (cudaMemcpy(d_q, q_f16, elems * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_k, k_f16, elems * 2, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_v, v_f16, elems * 2, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "GPU H2D copy failed";
        cleanup();
        return false;
    }
    const dim3 g64((unsigned) ((N + kFaBQ - 1) / kFaBQ), (unsigned) H);
    const dim3 g128((unsigned) ((N + kFaMmaBQ128 - 1) / kFaMmaBQ128), (unsigned) H);
    if (hdp == 64) {
        fa_mma_launch<64>(g64, d_q, d_k, d_v, d_ref, N, D, HD);
        k_attn_fa_mma_bq128<64, false><<<g128, 32 * kFaMmaWarps128, fa_mma_bq128_smem<64>()>>>(d_q, d_k, d_v, d_o32, N, D, HD);
        k_attn_fa_mma_bq128<64, true><<<g128, 32 * kFaMmaWarps128, fa_mma_bq128_smem<64>()>>>(d_q, d_k, d_v, d_o16, N, D, HD);
    } else {
        fa_mma_launch<80>(g64, d_q, d_k, d_v, d_ref, N, D, HD);
        k_attn_fa_mma_bq128<80, false><<<g128, 32 * kFaMmaWarps128, fa_mma_bq128_smem<80>()>>>(d_q, d_k, d_v, d_o32, N, D, HD);
        k_attn_fa_mma_bq128<80, true><<<g128, 32 * kFaMmaWarps128, fa_mma_bq128_smem<80>()>>>(d_q, d_k, d_v, d_o16, N, D, HD);
    }
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("FA kernel failed: ") + cudaGetErrorString(cudaGetLastError());
        cleanup();
        return false;
    }
    out_ref_bq64.resize(elems);
    out_bq128_f32.resize(elems);
    out_bq128_f16.resize(elems);
    if (cudaMemcpy(out_ref_bq64.data(), d_ref, elems * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_bq128_f32.data(), d_o32, elems * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(out_bq128_f16.data(), d_o16, elems * 2, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "GPU D2H copy failed";
        cleanup();
        return false;
    }
    cleanup();
    return true;
}

bool vit_cuda_test_layernorm(int rows, int D, float eps, const float* x_in, const float* y_in, const float* rbias_in, const float* w_in, const float* b_in,
                             std::vector<float>& ln_out, std::vector<float>& res_x_out, std::vector<float>& res_ln_out, std::string& err) {
    if (rows <= 0 || D <= 0) { err = "bad layernorm test shape"; return false; }
    if (cudaSetDevice(0) != cudaSuccess) { err = "cannot use GPU 0"; return false; }
    const size_t n = (size_t) rows * (size_t) D;
    float *d_x = nullptr, *d_y = nullptr, *d_rb = nullptr, *d_w = nullptr, *d_b = nullptr, *d_ln = nullptr, *d_rln = nullptr;
    auto cleanup = [&]() {
        if (d_x) (void) cudaFree(d_x);
        if (d_y) (void) cudaFree(d_y);
        if (d_rb) (void) cudaFree(d_rb);
        if (d_w) (void) cudaFree(d_w);
        if (d_b) (void) cudaFree(d_b);
        if (d_ln) (void) cudaFree(d_ln);
        if (d_rln) (void) cudaFree(d_rln);
    };
    if (cudaMalloc(&d_x, n * 4) != cudaSuccess || cudaMalloc(&d_y, n * 4) != cudaSuccess || cudaMalloc(&d_rb, (size_t) D * 4) != cudaSuccess ||
        cudaMalloc(&d_w, (size_t) D * 4) != cudaSuccess || cudaMalloc(&d_b, (size_t) D * 4) != cudaSuccess ||
        cudaMalloc(&d_ln, n * 4) != cudaSuccess || cudaMalloc(&d_rln, n * 4) != cudaSuccess) {
        err = std::string("GPU memory: ") + cudaGetErrorString(cudaGetLastError());
        cleanup();
        return false;
    }
    if (cudaMemcpy(d_x, x_in, n * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_y, y_in, n * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_rb, rbias_in, (size_t) D * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_w, w_in, (size_t) D * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_b, b_in, (size_t) D * 4, cudaMemcpyHostToDevice) != cudaSuccess) {
        err = "GPU H2D copy failed";
        cleanup();
        return false;
    }
    k_layernorm<<<rows, 256>>>(d_x, d_w, d_b, eps, D, d_ln, (int) K_F32);
    k_res_layernorm<<<rows, 256>>>(d_x, d_y, d_rb, d_w, d_b, eps, D, d_rln, (int) K_F32);
    if (cudaDeviceSynchronize() != cudaSuccess) {
        err = std::string("LayerNorm kernel failed: ") + cudaGetErrorString(cudaGetLastError());
        cleanup();
        return false;
    }
    ln_out.resize(n);
    res_x_out.resize(n);
    res_ln_out.resize(n);
    if (cudaMemcpy(ln_out.data(), d_ln, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(res_x_out.data(), d_x, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess ||
        cudaMemcpy(res_ln_out.data(), d_rln, n * 4, cudaMemcpyDeviceToHost) != cudaSuccess) {
        err = "GPU D2H copy failed";
        cleanup();
        return false;
    }
    cleanup();
    return true;
}
#endif

}  // namespace strata_vit
