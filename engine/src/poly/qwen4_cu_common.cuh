// src/poly/qwen4_cu_common.cuh - thin shared pure device/host helpers for qwen4.cu
// and its extracted CUDA/HIP kernel translation units (qwen4_head2.cu, qwen4_kv_nvfp4.cu).
//
// ODR policy: no mutable static globals or thread_local caches live in this header.
// Inline definitions are restricted to pure constexpr constants, host stream/error
// helpers, and __device__ __forceinline__ primitives; stateful or shared-kernel
// bridges are declared here and defined once in qwen4.cu.
#pragma once

#include "qwen4_kv_nvfp4.hpp"

#include <cuda_runtime.h>

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly::qwen4_cu_detail {

inline constexpr int WARP = 32;
inline constexpr int kQsaChunk = 64;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

inline void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

__device__ __forceinline__ int q4_xor_lane_i(int v, int offset) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    if (offset == 1) return __builtin_amdgcn_mov_dpp(v, 0xB1, 0xF, 0xF, false);
    if (offset == 2) return __builtin_amdgcn_mov_dpp(v, 0x4E, 0xF, 0xF, false);
    if (offset == 4) return __builtin_amdgcn_update_dpp(v, v, 0x164, 0xF, 0xF, false);
    if (offset == 8) return __builtin_amdgcn_update_dpp(v, v, 0x168, 0xF, 0xF, false);
    if (offset == 16) return __builtin_amdgcn_permlanex16(v, v, 0x76543210u, 0xFEDCBA98u, false, false);
    return __shfl_xor_sync(0xffffffffu, v, offset, WARP);
#else
    return __shfl_xor_sync(0xffffffffu, v, offset, WARP);
#endif
}

__device__ __forceinline__ float q4_xor_lane_f(float v, int offset) {
    return __int_as_float(q4_xor_lane_i(__float_as_int(v), offset));
}

__device__ __forceinline__ float warp_sum(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    v += q4_xor_lane_f(v, 1);
    v += q4_xor_lane_f(v, 2);
    v += q4_xor_lane_f(v, 4);
    v += q4_xor_lane_f(v, 8);
    v += q4_xor_lane_f(v, 16);
    return v;
#else
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o, WARP);
    return v;
#endif
}

__device__ __forceinline__ float warp_max(float v) {
#if defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || defined(__gfx1103__) || \
    defined(__gfx1150__) || defined(__gfx1151__)
    v = fmaxf(v, q4_xor_lane_f(v, 1));
    v = fmaxf(v, q4_xor_lane_f(v, 2));
    v = fmaxf(v, q4_xor_lane_f(v, 4));
    v = fmaxf(v, q4_xor_lane_f(v, 8));
    v = fmaxf(v, q4_xor_lane_f(v, 16));
    return v;
#else
#pragma unroll
    for (int o = WARP / 2; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o, WARP));
    return v;
#endif
}

struct QsaNv4PfxArg {
    const uint8_t* k = nullptr;
    const uint8_t* v = nullptr;
    int32_t pfx_len = 0;
};

template <bool TWO_SEG = false>
__device__ __forceinline__ void load_k8_nvfp4(const uint8_t* __restrict__ k_nvfp4, QsaNv4PfxArg pfx,
                                              size_t row, int kvh, int n_kv, int dim, int d0, float* out8) {
    const size_t packed_bytes = (size_t) (dim >> 1);
    const size_t head_bytes = packed_bytes + (size_t) (dim >> 4);
    const bool in_pfx = TWO_SEG && pfx.pfx_len > 0 && (int64_t) row < (int64_t) pfx.pfx_len;
    const size_t lr = in_pfx ? row : (TWO_SEG ? (row - (size_t) pfx.pfx_len) : row);
    const uint8_t* base = (in_pfx ? pfx.k : k_nvfp4) + (lr * (size_t) n_kv + (size_t) kvh) * head_bytes;
    const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + packed_bytes + (d0 >> 4)));
    uint32_t w;
    if ((dim & 63) == 0) {
        w = __ldg(reinterpret_cast<const uint32_t*>(base + (d0 >> 1)));
    } else {
        const uint8_t* p = base + (d0 >> 1);
        w = (uint32_t) __ldg(p) | ((uint32_t) __ldg(p + 1) << 8) |
            ((uint32_t) __ldg(p + 2) << 16) | ((uint32_t) __ldg(p + 3) << 24);
    }
#pragma unroll
    for (int k = 0; k < 8; ++k) out8[k] = kv_nvfp4_e2m1_to_f32((w >> (4 * k)) & 0xFu) * sf;
}

template <bool TWO_SEG = false>
__device__ __forceinline__ float load_v1_nvfp4(const uint8_t* __restrict__ v_nvfp4, QsaNv4PfxArg pfx,
                                               size_t row, int kvh, int n_kv, int dim, int d) {
    const size_t packed_bytes = (size_t) (dim >> 1);
    const size_t head_bytes = packed_bytes + (size_t) (dim >> 4);
    const bool in_pfx = TWO_SEG && pfx.pfx_len > 0 && (int64_t) row < (int64_t) pfx.pfx_len;
    const size_t lr = in_pfx ? row : (TWO_SEG ? (row - (size_t) pfx.pfx_len) : row);
    const uint8_t* base = (in_pfx ? pfx.v : v_nvfp4) + (lr * (size_t) n_kv + (size_t) kvh) * head_bytes;
    const float sf = kv_nvfp4_ue4m3_to_f32(__ldg(base + packed_bytes + (d >> 4)));
    const uint8_t byte = __ldg(base + (d >> 1));
    const uint8_t nib = (d & 1) ? (byte >> 4) : (byte & 0xFu);
    return kv_nvfp4_e2m1_to_f32(nib) * sf;
}

// Defined once in qwen4.cu:
bool qsa_g8_enabled() noexcept;
void launch_qsa_merge_ungated(const float* part_acc, const float* part_m, const float* part_l,
                              float* out, int n_chunks, int dim, int n_head, int rows, void* stream);

}  // namespace strata::poly::qwen4_cu_detail
