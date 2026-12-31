// src/poly/i8_quantize_slice.cu - pack-slice int8 activation quantization for Mmq::quantize_slice().
// Produces the exact byte layout and IEEE rounding of strata::kernels::gemm_iq_i8_quantize so pack slices
// quantized directly into a pre-sized total_rows buffer are 0-byte bit-identical to bulk quantization.
#include "i8_quantize_slice.hpp"

#include <cuda_runtime.h>

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kI8SliceThreads = 256;

// One block a row, a warp a block of 32 values at a time (0-byte bit-exact to i8m_quantize_kernel).
template <bool kInputBf16>
__global__ void __launch_bounds__(kI8SliceThreads) i8_quantize_slice_kernel(
    const void* __restrict__ x_raw, const int32_t* __restrict__ ids, long long ld, int K, long long rows,
    uint32_t* __restrict__ q, float* __restrict__ d, float* __restrict__ ds) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const long long row_off = (ids ? (long long) ids[row] : row) * ld;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, nb = K / 32;
    for (int b = warp; b < nb; b += kI8SliceThreads / 32) {
        const int col = b * 32 + lane;
        float v;
        if constexpr (kInputBf16) {
            const uint16_t* src = static_cast<const uint16_t*>(x_raw) + row_off;
            v = __uint_as_float(static_cast<uint32_t>(src[col]) << 16);
        } else {
            const float* src = static_cast<const float*>(x_raw) + row_off;
            v = src[col];
        }
        float amax = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d_inv = 127.0f / amax;
        const int code = amax == 0.0f ? 0 : (int) roundf(v * d_inv);
        int sum = code;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        uint32_t w = (uint32_t) (code & 255) << (8 * (lane & 3));
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        if ((lane & 3) == 0) q[(row * K + b * 32) / 4 + (lane >> 2)] = w;
        if (lane == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            d[row * nb + b] = scale;
            ds[row * nb + b] = scale * (float) sum;
        }
    }
}

// Four values a thread (16-byte aligned float4 / 8-byte aligned uint2 rows, 0-byte bit-exact to i8m_quantize4_kernel).
template <bool kInputBf16>
__global__ void __launch_bounds__(kI8SliceThreads) i8_quantize4_slice_kernel(
    const void* __restrict__ x_raw, const int32_t* __restrict__ ids, long long ld, int K, long long rows,
    uint32_t* __restrict__ q, float* __restrict__ d, float* __restrict__ ds) {
    const long long row = (long long) blockIdx.y * gridDim.x + blockIdx.x;
    if (row >= rows) return;
    const long long row_off = (ids ? (long long) ids[row] : row) * ld;
    const int n4 = K / 4, nb = K / 32;
    for (int i0 = 0; i0 < n4; i0 += kI8SliceThreads) {
        const int i = i0 + threadIdx.x;
        const bool in = i < n4;
        float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        if (in) {
            if constexpr (kInputBf16) {
                const uint2* src = reinterpret_cast<const uint2*>(static_cast<const uint16_t*>(x_raw) + row_off);
                const uint2 u = src[i];
                v = make_float4(__uint_as_float((u.x & 0xFFFFu) << 16), __uint_as_float(u.x & 0xFFFF0000u),
                                __uint_as_float((u.y & 0xFFFFu) << 16), __uint_as_float(u.y & 0xFFFF0000u));
            } else {
                const float4* src = reinterpret_cast<const float4*>(static_cast<const float*>(x_raw) + row_off);
                v = src[i];
            }
        }
        float amax = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float d_inv = 127.0f / amax;
        const int c0 = amax == 0.0f ? 0 : (int) roundf(v.x * d_inv),
                  c1 = amax == 0.0f ? 0 : (int) roundf(v.y * d_inv),
                  c2 = amax == 0.0f ? 0 : (int) roundf(v.z * d_inv),
                  c3 = amax == 0.0f ? 0 : (int) roundf(v.w * d_inv);
        int sum = c0 + c1 + c2 + c3;
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        if (!in) continue;
        q[(row * K) / 4 + i] = (uint32_t) (c0 & 255) | ((uint32_t) (c1 & 255) << 8) |
                               ((uint32_t) (c2 & 255) << 16) | ((uint32_t) (c3 & 255) << 24);
        if ((threadIdx.x & 7) == 0) {
            const float scale = amax == 0.0f ? 0.0f : 1.0f / d_inv;
            d[row * nb + i / 8] = scale;
            ds[row * nb + i / 8] = scale * (float) sum;
        }
    }
}

template <bool kInputBf16>
void i8_quantize_slice_impl(const void* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t pack_rows,
                            int64_t row_offset, int64_t total_rows, void* stream) {
    if (pack_rows == 0) return;
    const char* const name = kInputBf16 ? "i8_quantize_slice_bf16" : "i8_quantize_slice";
    if (pack_rows < 0 || row_offset < 0 || total_rows <= 0 || row_offset > total_rows ||
        pack_rows > total_rows - row_offset) {
        throw std::runtime_error(std::string(name) + ": row range out of bounds");
    }
    if (cols <= 0 || (cols % 32) != 0 || cols > INT_MAX || ld < cols) {
        throw std::runtime_error(std::string(name) + ": invalid matrix shape");
    }
    if (!x || !xq || ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u)) {
        throw std::runtime_error(std::string(name) + ": null or unaligned buffer pointer");
    }
    const int K = static_cast<int>(cols);
    const size_t k_sz = static_cast<size_t>(K);
    const size_t nb = static_cast<size_t>(K / 32);
    const size_t total_sz = static_cast<size_t>(total_rows);
    const size_t row_total_bytes = k_sz + 2u * nb * sizeof(float);
    if (total_sz > std::numeric_limits<size_t>::max() / row_total_bytes) {
        throw std::runtime_error(std::string(name) + ": buffer size overflow");
    }
    if (pack_rows > static_cast<int64_t>(32768) * 65535) {
        throw std::runtime_error(std::string(name) + ": pack_rows exceeds CUDA grid limit");
    }
    const size_t off_sz = static_cast<size_t>(row_offset);
    uint32_t* const q_slice = reinterpret_cast<uint32_t*>(static_cast<char*>(xq) + off_sz * k_sz);
    float* const d_base = reinterpret_cast<float*>(static_cast<char*>(xq) + total_sz * k_sz);
    float* const d_slice = d_base + off_sz * nb;
    float* const ds_slice = d_base + total_sz * nb + off_sz * nb;
    const unsigned gx = static_cast<unsigned>(pack_rows < 32768 ? pack_rows : 32768);
    const dim3 grid(gx, static_cast<unsigned>((pack_rows + gx - 1) / gx));
    constexpr size_t kVecAlign = kInputBf16 ? 8u : 16u;
    if (((reinterpret_cast<uintptr_t>(x) % kVecAlign) == 0u) && ((ld % 4) == 0)) {
        i8_quantize4_slice_kernel<kInputBf16><<<grid, kI8SliceThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            x, ids, static_cast<long long>(ld), K, static_cast<long long>(pack_rows), q_slice, d_slice, ds_slice);
    } else {
        i8_quantize_slice_kernel<kInputBf16><<<grid, kI8SliceThreads, 0, static_cast<cudaStream_t>(stream)>>>(
            x, ids, static_cast<long long>(ld), K, static_cast<long long>(pack_rows), q_slice, d_slice, ds_slice);
    }
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string(name) + ": " + cudaGetErrorString(e));
    }
}

}  // namespace

void i8_quantize_slice(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t pack_rows,
                       int64_t row_offset, int64_t total_rows, void* stream) {
    i8_quantize_slice_impl<false>(x, ids, xq, cols, ld, pack_rows, row_offset, total_rows, stream);
}

void i8_quantize_slice_bf16(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                            int64_t pack_rows, int64_t row_offset, int64_t total_rows, void* stream) {
    i8_quantize_slice_impl<true>(x, ids, xq, cols, ld, pack_rows, row_offset, total_rows, stream);
}

}  // namespace strata::poly
