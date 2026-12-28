// src/poly/prefill_q8_fuse_cuda.cuh - Shared CUDA bit-exact prefill_q8 activation plane helpers
// and fused SwiGLU+clamp -> q8_planes quantization kernels (STRATA_POLY_CUDA_PREFILL_FUSE_Q8P=1).
//
// Layout matches prefill_q8::act_scales / prefill_q8::act_scale_ld without adding a link
// dependency on prefill_q8_gemm.cu so standalone CUDA kernel targets link cleanly.
#pragma once

#include <cstddef>
#include <cstdint>

#if defined(__CUDACC__) && !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include <cuda_runtime.h>

namespace strata::poly::q8p_fuse {

inline __host__ __device__ int64_t act_scale_ld(int64_t rows) noexcept {
    return (rows + 127) & ~int64_t(127);
}

inline __host__ __device__ size_t act_scale_off(int64_t rows, int64_t cols) noexcept {
    return (static_cast<size_t>(rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
}

inline __host__ __device__ float* act_scales(void* act, int64_t rows, int64_t cols) noexcept {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(act) + act_scale_off(rows, cols));
}

/// Exact match to prefill_q8_gemm.cu's quant_clamp() (0-ULP bit-identical).
__device__ __forceinline__ int8_t q8p_quant_clamp(float v, float id) {
    if (isnan(v)) return 0;
    const float qf = fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rn(qf));
}

/// Exact match to kernels.cu's swiglu_clamp_kernel() element formula (0-ULP bit-identical).
__device__ __forceinline__ float q4_swiglu_clamp_elem_f32(float raw_g, float raw_u, float limit) {
    const float g = fminf(raw_g, limit);
    const float u = fminf(fmaxf(raw_u, -limit), limit);
    return g / (1.0f + expf(-g)) * u;
}

#ifdef STRATA_POLY_DEFINE_SWIGLU_Q8P_KERNELS
/// Fused SwiGLU+clamp -> prefill_q8 activation planes (vectorized float4 path, 4 Q8 blocks / warp).
/// Grid covers `sc_ld * (cols / 32)` blocks so padded tail scale rows `[rows, sc_ld)` are zeroed in 1 launch.
__global__ void __launch_bounds__(256)
q4_swiglu_clamp_q8_planes_vec4_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                      int64_t rows, int64_t cols, int64_t sc_ld, float limit,
                                      int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b0 = ((static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5) * 4;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane >> 3;
    const int idx = (lane & 7) * 4;
    const int64_t b = b0 + sub;
    if (b >= sc_ld * nb) return;
    const int64_t r = b / nb;
    const int64_t k = b - r * nb;
    if (r >= rows) {
        if ((lane & 7) == 0) scales[k * sc_ld + r] = 0.0f;
        return;
    }
    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>((k << 5) + idx);
    const float4 gv = *reinterpret_cast<const float4*>(gate + off);
    const float4 uv = *reinterpret_cast<const float4*>(up + off);
    const float y0 = q4_swiglu_clamp_elem_f32(gv.x, uv.x, limit);
    const float y1 = q4_swiglu_clamp_elem_f32(gv.y, uv.y, limit);
    const float y2 = q4_swiglu_clamp_elem_f32(gv.z, uv.z, limit);
    const float y3 = q4_swiglu_clamp_elem_f32(gv.w, uv.w, limit);
    const unsigned mask = 0xffu << (sub * 8);
    float amax = fmaxf(fmaxf(fabsf(y0), fabsf(y1)), fmaxf(fabsf(y2), fabsf(y3)));
#pragma unroll
    for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o));
    const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    const char4 q{q8p_quant_clamp(y0, id), q8p_quant_clamp(y1, id),
                  q8p_quant_clamp(y2, id), q8p_quant_clamp(y3, id)};
    *reinterpret_cast<char4*>(codes + off) = q;
    if ((lane & 7) == 0) scales[k * sc_ld + r] = d;
}

/// Scalar fallback for unaligned gate/up/codes pointers (1 warp per 32-element Q8 block).
__global__ void __launch_bounds__(256)
q4_swiglu_clamp_q8_planes_scalar_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                        int64_t rows, int64_t cols, int64_t sc_ld, float limit,
                                        int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int64_t nb = cols >> 5;
    const int64_t b = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (b >= sc_ld * nb) return;
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = b / nb;
    const int64_t k = b - r * nb;
    if (r >= rows) {
        if (lane == 0) scales[k * sc_ld + r] = 0.0f;
        return;
    }
    const size_t off = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>((k << 5) + lane);
    const float y = q4_swiglu_clamp_elem_f32(gate[off], up[off], limit);
    float amax = fabsf(y);
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
    codes[off] = q8p_quant_clamp(y, id);
    if (lane == 0) scales[k * sc_ld + r] = d;
}
#endif  // STRATA_POLY_DEFINE_SWIGLU_Q8P_KERNELS

}  // namespace strata::poly::q8p_fuse

#endif  // __CUDACC__ && non-HIP/Metal/SYCL
