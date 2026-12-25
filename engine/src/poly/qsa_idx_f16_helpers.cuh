// src/poly/qsa_idx_f16_helpers.cuh - Shared CUDA/HIP device helpers for native FP16 QSA idx_pool storage & loads.
#pragma once

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && (defined(__CUDACC__) || defined(__HIPCC__))

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdint>
#include <cstring>

namespace strata::poly::detail {

// Clamped FP32 -> IEEE FP16 (round-to-nearest-even) matching host f32_to_idx_f16() in qwen4.cpp.
__device__ __forceinline__ uint16_t q4_f32_to_idx_f16(float x) {
    if (isnan(x)) return 0x7E00u;
    constexpr float kF16Max = 65504.0f;
    const float clamped = x < -kF16Max ? -kF16Max : (x > kF16Max ? kF16Max : x);
    return __half_as_ushort(__float2half_rn(clamped));
}

// Vectorized 4 x FP16 (64-bit) load -> float4 via 2 x __half22float2 (memcpy avoids __half2 strict-aliasing UB).
// Caller guarantees `p` is 8-byte aligned.
__device__ __forceinline__ float4 q4_load_f16_4(const uint16_t* p) {
    const uint2 raw = *reinterpret_cast<const uint2*>(p);
    __half2 h0, h1;
    memcpy(&h0, &raw.x, sizeof(h0));
    memcpy(&h1, &raw.y, sizeof(h1));
    const float2 f0 = __half22float2(h0);
    const float2 f1 = __half22float2(h1);
    return make_float4(f0.x, f0.y, f1.x, f1.y);
}

}  // namespace strata::poly::detail

#endif  // !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && (defined(__CUDACC__) || defined(__HIPCC__))
