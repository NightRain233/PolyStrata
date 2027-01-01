// src/poly/mmq_nvfp4_x2.cu - see nvfp4_x2.hpp.  Built for the arch-specific 12xa targets (cmake/strata_poly.cmake):
// the block-scaled FP4 MMA and the E2M1 conversion exist only there.  For any other target, and
// with a CUDA older than 12.8, the kernels are empty and nvfp4_x2_built() says so, so Mmq never takes them.
//
// Two-term FP4 activations and parts of the approach are informed by Basalt's src/prefill/moe_fp4.cu
// (github.com/jesdga95/basalt), which is under the MIT license:
// MIT License
// Copyright (c) 2026 Jesús Gulfo
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.
#include "cuda_tier_query.hpp"
#include "nvfp4_down_scatter_policy.hpp"
#include "nvfp4_x2.hpp"
#include "nvfp4_x2_quant.hpp"

#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cstdlib>
#include <stdexcept>
#include <string>

#if defined(STRATA_X2_HAS_FP4) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define STRATA_X2_FP4 1
#endif

namespace strata::poly {
namespace {

using namespace x2;

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) throw std::runtime_error(std::string("nvfp4 x2: ") + what + ": " + cudaGetErrorString(e));
}

#ifdef STRATA_X2_HAS_FP4
__global__ void probe_kernel(int* has) {
#ifdef STRATA_X2_FP4
    *has = 1;
#else
    *has = 0;
#endif
}
#endif

// One warp a row: the row's scale from its largest |value|, then each 16 values' two terms, a lane's sub-blocks
// lane, lane + 32, ...  Writes `rows` quantized rows starting at destination row `row_offset` inside a
// `total_rows`-row buffer whose float scales live at `total_rows * row_bytes(cols)`.
__global__ void quantize_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, uint8_t* __restrict__ xq,
                                int cols, int64_t ld, int64_t rows, int64_t row_offset, int64_t total_rows) {
#ifdef STRATA_X2_FP4
    const int lane = threadIdx.x % 32;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= rows) return;
    const float* xr = x + (int64_t) (ids ? ids[r] : r) * ld;
    float m = 0.0f;   // max_abs(), as the host takes it: a NaN anywhere in the row is the row's
    for (int i = lane; i < cols / 4; i += 32) {
        const float4 v = ((const float4*) xr)[i];
        m = max_abs(max_abs(max_abs(max_abs(m, v.x), v.y), v.z), v.w);
    }
    for (int o = 16; o > 0; o /= 2) m = max_abs(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float g = row_scale(m);
    const int64_t dst_r = row_offset + r;
    uint8_t* row = xq + (size_t) dst_r * row_bytes(cols);
    for (int s = lane; s < cols / 16; s += 32) {
        float v[16];
        for (int q = 0; q < 4; ++q) {
            const float4 t = ((const float4*) (xr + 16 * s))[q];
            v[4 * q] = t.x;
            v[4 * q + 1] = t.y;
            v[4 * q + 2] = t.z;
            v[4 * q + 3] = t.w;
        }
        uint8_t* pair = row + (size_t) (s / 4) * kPairBytes;
        const int sub = s % 4;
        for (int term = 0; term < 2; ++term) {
            uint8_t d = 0;
            uint32_t q[2] = {0, 0};
            if (g > 0.0f) term16(v, g, d, (uint8_t*) q);
            uint8_t* blk = pair + term * kBlockBytes;
            blk[sub] = d;
            ((uint32_t*) (blk + 4 + 8 * sub))[0] = q[0];   // a block's codes are 4-byte aligned
            ((uint32_t*) (blk + 4 + 8 * sub))[1] = q[1];
        }
    }
    if (lane == 0) ((float*) (xq + (size_t) total_rows * row_bytes(cols)))[dst_r] = g;
#endif
}

__global__ void quantize_bf16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ ids,
                                     uint8_t* __restrict__ xq, int cols, int64_t ld, int64_t rows,
                                     int64_t row_offset, int64_t total_rows) {
#ifdef STRATA_X2_FP4
    const int lane = threadIdx.x % 32;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= rows) return;
    const uint16_t* xr = x + (int64_t) (ids ? ids[r] : r) * ld;
    float m = 0.0f;
    for (int i = lane; i < cols / 8; i += 32) {
        const uint4 u = reinterpret_cast<const uint4*>(xr)[i];
        const float f0 = __uint_as_float((u.x & 0xFFFFu) << 16);
        const float f1 = __uint_as_float(u.x & 0xFFFF0000u);
        const float f2 = __uint_as_float((u.y & 0xFFFFu) << 16);
        const float f3 = __uint_as_float(u.y & 0xFFFF0000u);
        const float f4 = __uint_as_float((u.z & 0xFFFFu) << 16);
        const float f5 = __uint_as_float(u.z & 0xFFFF0000u);
        const float f6 = __uint_as_float((u.w & 0xFFFFu) << 16);
        const float f7 = __uint_as_float(u.w & 0xFFFF0000u);
        m = max_abs(max_abs(max_abs(max_abs(m, f0), f1), f2), f3);
        m = max_abs(max_abs(max_abs(max_abs(m, f4), f5), f6), f7);
    }
    for (int o = 16; o > 0; o /= 2) m = max_abs(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float g = row_scale(m);
    const int64_t dst_r = row_offset + r;
    uint8_t* row = xq + (size_t) dst_r * row_bytes(cols);
    for (int s = lane; s < cols / 16; s += 32) {
        float v[16];
        const uint4* sp = reinterpret_cast<const uint4*>(xr + 16 * s);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint4 u = sp[q];
            v[8 * q + 0] = __uint_as_float((u.x & 0xFFFFu) << 16);
            v[8 * q + 1] = __uint_as_float(u.x & 0xFFFF0000u);
            v[8 * q + 2] = __uint_as_float((u.y & 0xFFFFu) << 16);
            v[8 * q + 3] = __uint_as_float(u.y & 0xFFFF0000u);
            v[8 * q + 4] = __uint_as_float((u.z & 0xFFFFu) << 16);
            v[8 * q + 5] = __uint_as_float(u.z & 0xFFFF0000u);
            v[8 * q + 6] = __uint_as_float((u.w & 0xFFFFu) << 16);
            v[8 * q + 7] = __uint_as_float(u.w & 0xFFFF0000u);
        }
        uint8_t* pair = row + (size_t) (s / 4) * kPairBytes;
        const int sub = s % 4;
        for (int term = 0; term < 2; ++term) {
            uint8_t d = 0;
            uint32_t q[2] = {0, 0};
            if (g > 0.0f) term16(v, g, d, (uint8_t*) q);
            uint8_t* blk = pair + term * kBlockBytes;
            blk[sub] = d;
            ((uint32_t*) (blk + 4 + 8 * sub))[0] = q[0];
            ((uint32_t*) (blk + 4 + 8 * sub))[1] = q[1];
        }
    }
    if (lane == 0) ((float*) (xq + (size_t) total_rows * row_bytes(cols)))[dst_r] = g;
#endif
}

#ifdef STRATA_X2_FP4
__device__ __forceinline__ float swiglu_elem(float raw_g, float raw_u, float g_sc, float u_sc, float limit) {
    const float g = fminf(raw_g * g_sc, limit);
    const float u = fminf(fmaxf(raw_u * u_sc, -limit), limit);
    return g / (1.0f + expf(-g)) * u;
}
#endif

// Fused SwiGLU + clamp -> two-term NVFP4 activation quantization (STRATA_POLY_NVFP4_SWIGLU_FUSE=1).
// One warp a row: matches swiglu_clamp_rows_kernel() + quantize_kernel() bit-for-bit.
// MAX_SUB == 1 (n_ff <= 512) and MAX_SUB == 2 (512 < n_ff <= 1024) hold each lane's 16-element sub-blocks in
// registers (single read of gu_); MAX_SUB == 0 (n_ff > 1024) runs two clean passes over gu_ with zero spilling.
template <int MAX_SUB>
__global__ void swiglu_quantize_kernel(const float* __restrict__ gu, uint8_t* __restrict__ xq, int n_ff,
                                       int64_t rows, float limit, float g_scale, float u_scale,
                                       const int32_t* __restrict__ ex_ids, const float* __restrict__ g_scales,
                                       const float* __restrict__ u_scales) {
#ifdef STRATA_X2_FP4
    const int lane = threadIdx.x % 32;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32;
    if (r >= rows) return;

    float g_sc = g_scale;
    float u_sc = u_scale;
    if (ex_ids && (g_scales || u_scales)) {
        const int32_t e = ex_ids[r];
        if (g_scales) g_sc = g_scales[e];
        if (u_scales) u_sc = u_scales[e];
    }

    const float* gate = gu + (size_t) r * (size_t) n_ff * 2;
    const float* up_row = gate + n_ff;
    const int n_sub = n_ff / 16;
    float m = 0.0f;

    if constexpr (MAX_SUB > 0) {
        constexpr int kSubs = MAX_SUB > 0 ? MAX_SUB : 1;
        float vals[kSubs][16];
#pragma unroll
        for (int k = 0; k < kSubs; ++k) {
            const int s = lane + 32 * k;
            if (s < n_sub) {
                const float* gp = gate + 16 * s;
                const float* up = up_row + 16 * s;
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 gv = ((const float4*) gp)[q];
                    const float4 uv = ((const float4*) up)[q];
                    const float h0 = swiglu_elem(gv.x, uv.x, g_sc, u_sc, limit);
                    const float h1 = swiglu_elem(gv.y, uv.y, g_sc, u_sc, limit);
                    const float h2 = swiglu_elem(gv.z, uv.z, g_sc, u_sc, limit);
                    const float h3 = swiglu_elem(gv.w, uv.w, g_sc, u_sc, limit);
                    vals[k][4 * q + 0] = h0;
                    vals[k][4 * q + 1] = h1;
                    vals[k][4 * q + 2] = h2;
                    vals[k][4 * q + 3] = h3;
                    m = max_abs(max_abs(max_abs(max_abs(m, h0), h1), h2), h3);
                }
            }
        }
#pragma unroll
        for (int o = 16; o > 0; o /= 2) m = max_abs(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float g = row_scale(m);
        uint8_t* row = xq + (size_t) r * row_bytes(n_ff);
#pragma unroll
        for (int k = 0; k < kSubs; ++k) {
            const int s = lane + 32 * k;
            if (s < n_sub) {
                uint8_t* pair = row + (size_t) (s / 4) * kPairBytes;
                const int sub = s % 4;
#pragma unroll
                for (int term = 0; term < 2; ++term) {
                    uint8_t d = 0;
                    uint32_t q[2] = {0, 0};
                    if (g > 0.0f) term16(vals[k], g, d, (uint8_t*) q);
                    uint8_t* blk = pair + term * kBlockBytes;
                    blk[sub] = d;
                    ((uint32_t*) (blk + 4 + 8 * sub))[0] = q[0];   // a block's codes are 4-byte aligned
                    ((uint32_t*) (blk + 4 + 8 * sub))[1] = q[1];
                }
            }
        }
        if (lane == 0) ((float*) (xq + (size_t) rows * row_bytes(n_ff)))[r] = g;
    } else {
        for (int i = lane; i < n_ff / 4; i += 32) {
            const float4 gv = ((const float4*) gate)[i];
            const float4 uv = ((const float4*) up_row)[i];
            const float h0 = swiglu_elem(gv.x, uv.x, g_sc, u_sc, limit);
            const float h1 = swiglu_elem(gv.y, uv.y, g_sc, u_sc, limit);
            const float h2 = swiglu_elem(gv.z, uv.z, g_sc, u_sc, limit);
            const float h3 = swiglu_elem(gv.w, uv.w, g_sc, u_sc, limit);
            m = max_abs(max_abs(max_abs(max_abs(m, h0), h1), h2), h3);
        }
#pragma unroll
        for (int o = 16; o > 0; o /= 2) m = max_abs(m, __shfl_xor_sync(0xffffffffu, m, o));
        const float g = row_scale(m);
        uint8_t* row = xq + (size_t) r * row_bytes(n_ff);
        for (int s = lane; s < n_sub; s += 32) {
            float v[16];
            const float* gp = gate + 16 * s;
            const float* up = up_row + 16 * s;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 gv = ((const float4*) gp)[q];
                const float4 uv = ((const float4*) up)[q];
                v[4 * q + 0] = swiglu_elem(gv.x, uv.x, g_sc, u_sc, limit);
                v[4 * q + 1] = swiglu_elem(gv.y, uv.y, g_sc, u_sc, limit);
                v[4 * q + 2] = swiglu_elem(gv.z, uv.z, g_sc, u_sc, limit);
                v[4 * q + 3] = swiglu_elem(gv.w, uv.w, g_sc, u_sc, limit);
            }
            uint8_t* pair = row + (size_t) (s / 4) * kPairBytes;
            const int sub = s % 4;
#pragma unroll
            for (int term = 0; term < 2; ++term) {
                uint8_t d = 0;
                uint32_t q[2] = {0, 0};
                if (g > 0.0f) term16(v, g, d, (uint8_t*) q);
                uint8_t* blk = pair + term * kBlockBytes;
                blk[sub] = d;
                ((uint32_t*) (blk + 4 + 8 * sub))[0] = q[0];   // a block's codes are 4-byte aligned
                ((uint32_t*) (blk + 4 + 8 * sub))[1] = q[1];
            }
        }
        if (lane == 0) ((float*) (xq + (size_t) rows * row_bytes(n_ff)))[r] = g;
    }
#endif
}

#ifdef STRATA_X2_FP4
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t) __cvta_generic_to_shared(p); }
__device__ __forceinline__ void copy8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void copy16(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(smem_u32(dst)), "l"(src));
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void wait_groups() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *(const uint32_t*) p; }

// d += A B: A 16 weight rows x 64 values, B 64 values x 8 tokens, both E2M1 with a UE4M3 scale per 16 values
// (the scale registers' first byte and lane: selectors 0)
__device__ __forceinline__ void mma(float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
// PTX ISA 8.1+ (sm_90+): red.relaxed.gpu.global.add.v4.f32 (.noftz is illegal on .f32 in PTX).
__device__ __forceinline__ void red_relaxed_gpu_add_v4_f32(float4* dst, float4 v) {
    const unsigned long long addr = (unsigned long long) (uintptr_t) dst;
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::
                     "l"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}
#endif
#endif

struct MulArgs {
    const uint8_t* w;      // matrix e at w + (at ? at[e] : e * stride)
    const int64_t* at;     // optional device byte offsets (64-bit, >4 GiB caches safe)
    size_t stride;
    size_t w_row;          // bytes of a weight row
    int w_rows;
    int steps;             // kK-value steps along a row
    const uint8_t* xq;
    size_t x_row;          // bytes of an activation row (both terms)
    const float* gs;       // the rows' scales
    const int32_t* bounds;
    const int32_t* ids;
    const int32_t* from;   // row i reads row from[i] of xq, or row i without it
    const uint32_t* tiles;     // flattened (e << 16) | ty tile plan (mul_flat_kernel only)
    const int32_t* num_tiles;  // device count of valid entries in tiles (mul_flat_kernel only)
    int total_rows;
    float* dst;
    int64_t ld;
    bool vec;              // dst rows take float4 stores
};

struct ScatterArgs {
    const uint8_t* w;      // matrix e at w + (at ? at[e] : e * stride)
    const int64_t* at;     // optional device byte offsets (64-bit, >4 GiB caches safe)
    size_t stride;
    size_t w_row;          // bytes of a weight row
    int w_rows;
    int steps;             // kK-value steps along a row
    const uint8_t* xq;
    size_t x_row;          // bytes of an activation row (both terms)
    const float* gs;       // the rows' scales
    const int32_t* bounds;
    const int32_t* row_tok;
    const float* row_w;
    const int32_t* from;   // row i reads row from[i] of xq, or row i without it
    const uint32_t* tiles;     // flattened (e << 16) | ty tile plan (mul_scatter_flat_kernel only)
    const int32_t* num_tiles;  // device count of valid entries in tiles (mul_scatter_flat_kernel only)
    int grid_tiles = 0;        // launched tile count for 1D column-strip mapping
    int n_blocks = 0;          // ceil(w_rows / kM) for 1D column-strip mapping
    int total_rows;
    float* dst;
    int64_t ld;
};

struct SwigluFlatArgs {
    const uint8_t* w;          // matrix e at w + at[e], layout [2 * n_ff, w_cols] (gate then up)
    const int64_t* at;         // device 64-bit byte offsets indexed by expert ID e
    size_t w_row;              // bytes of a weight row
    int n_ff;                  // gate/up half-height (positive multiple of 64)
    int steps;                 // kK-value steps along a row
    const uint8_t* xq;
    size_t x_row;              // bytes of an activation row (both terms)
    const float* gs;           // the rows' scales
    const int32_t* bounds;
    const int32_t* from;       // row i reads row from[i] of xq, or row i without it
    const uint32_t* tiles;     // flattened (e << 16) | ty tile plan
    const int32_t* num_tiles;  // device count of valid entries in tiles
    float* dst;                // FP32 SwiGLU output [rr, ld]
    int64_t ld;
    float limit;
    float g_scale;
    float u_scale;
    const float* g_scales;     // optional per-expert gate scales indexed by e
    const float* u_scales;     // optional per-expert up scales indexed by e
    bool vec;                  // dst rows take float2 stores (8-byte aligned, ld even)
};

#ifdef STRATA_X2_FP4
// Shared cp.async + Blackwell m16n8k64 FP4 MMA mainloop and SMEM output transpose into (float*) sm.
// FAST=true (opt-in STRATA_POLY_NVFP4_FAST=1): hoists token row pointers out of the K-step loop and pairs 4 lanes
// per token (two 32-byte L2 sector-aligned 64B cp.async transactions per token + 1 warp-packed 16B remainder chunk),
// delivering the exact same bytes to the exact same shared-memory addresses (0-ULP bit-exact vs FAST=false).
// STAGES=2 (opt-in STRATA_POLY_NVFP4_DOWN_SCATTER=1): uses 38,912 B shared memory for 2 CTAs/SM occupancy on sm_120
// while keeping the MMA accumulation order 0-ULP bit-exact with STAGES=3.
// PAIRED_GU=true: maps SMEM rows 0..63 to gate rows [r0..r0+63] and SMEM rows 64..127 to paired up rows
// [n_ff+r0..n_ff+r0+63] for fused Gate+Up+SwiGLU epilogue (zero overhead when PAIRED_GU == false).
template <bool FAST, int STAGES, bool PAIRED_GU = false>
__device__ __forceinline__ void nvfp4_x2_gemm_tile_to_smem(
    uint8_t* sm, const uint8_t* w, size_t w_row, int w_rows, int steps, const uint8_t* xq, size_t x_row,
    const int32_t* from, int r0, int t0, int b1, int n_ff = 0) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;

    const int tok4 = tid >> 2;
    const int sub4 = tid & 3;
    const uint8_t* x_base4 = nullptr;
    const uint8_t* x_base1 = nullptr;
    if constexpr (FAST) {
        int xr4 = min(t0 + tok4, b1 - 1);
        if (from) xr4 = from[xr4];
        x_base4 = xq + (size_t) xr4 * x_row;
        if (tid < kN) {
            int xr1 = min(t0 + tid, b1 - 1);
            if (from) xr1 = from[xr1];
            x_base1 = xq + (size_t) xr1 * x_row;
        }
    }

    const auto load = [&](int stage, int step) {
        for (int i = tid; i < kWPieces; i += kThreads) {
            int row, byte;
            w_piece(i, row, byte);
            int wr;
            if constexpr (PAIRED_GU) {
                wr = (row < 64) ? (r0 + row) : (n_ff + r0 + (row - 64));
            } else {
                wr = min(r0 + row, w_rows - 1);
            }
            copy8(sm + w_smem(stage, row, 0) + byte,
                  w + (size_t) wr * w_row + (size_t) step * (kBlocksPerStep * kBlockBytes) + byte);
        }
        if constexpr (FAST) {
            const size_t step_off = (size_t) step * kTStride;
            const uint8_t* src4 = x_base4 + step_off;
            const int shift4 = (int) (((uintptr_t) src4 >> 4) & 1u);
            uint8_t* dst4 = sm + t_smem(stage, tok4, 0, 0);
            const int c0 = shift4 + sub4;
            const int c1 = shift4 + 4 + sub4;
            copy16(dst4 + 16 * c0, src4 + 16 * c0);
            copy16(dst4 + 16 * c1, src4 + 16 * c1);
            if (tid < kN) {
                const uint8_t* src1 = x_base1 + step_off;
                const int c_rem = (((uintptr_t) src1 >> 4) & 1u) ? 0 : 8;
                copy16(sm + t_smem(stage, tid, 0, 0) + 16 * c_rem, src1 + 16 * c_rem);
            }
        } else {
            for (int i = tid; i < kTPieces; i += kThreads) {
                int tok, byte;
                t_piece(i, tok, byte);
                int xr = min(t0 + tok, b1 - 1);
                if (from) xr = from[xr];
                copy16(sm + t_smem(stage, tok, 0, 0) + byte, xq + (size_t) xr * x_row + (size_t) step * kTStride + byte);
            }
        }
    };

    float acc[2][4][4] = {};
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < steps) load(s, s);
        commit();
    }
    const int wr0 = warp_rows(warp), wt0 = warp_toks(warp);
    for (int step = 0; step < steps; ++step) {
        wait_groups<STAGES - 2>();
        __syncthreads();   // the stage is in, and every warp is done with the one the next copy overwrites
        if (step + STAGES - 1 < steps) load((step + STAGES - 1) % STAGES, step + STAGES - 1);
        commit();
        const int st = step % STAGES;
#pragma unroll
        for (int blk = 0; blk < kBlocksPerStep; ++blk) {
            uint32_t A[2][4], sa[2];
#pragma unroll
            for (int mt = 0; mt < 2; ++mt) {
                const uint8_t* p = sm + w_smem(st, wr0 + 16 * mt, blk);
#pragma unroll
                for (int i = 0; i < 4; ++i) A[mt][i] = ld32(p + a_row(lane, i) * kWStride + 4 * a_word(lane, i));
                sa[mt] = ld32(p + a_scale_row(lane) * kWStride);
            }
#pragma unroll
            for (int term = 0; term < 2; ++term)
#pragma unroll
                for (int nt = 0; nt < 4; ++nt) {
                    const uint8_t* p = sm + t_smem(st, wt0 + 8 * nt + lane / 4, blk, term);
                    const uint32_t B0 = ld32(p + 4 * b_word(lane, 0)), B1 = ld32(p + 4 * b_word(lane, 1)), sb = ld32(p);
#pragma unroll
                    for (int mt = 0; mt < 2; ++mt) mma(acc[mt][nt], A[mt], B0, B1, sa[mt], sb);
                }
        }
    }
    wait_groups<0>();
    __syncthreads();

    // the tile through shared memory, tokens by weight rows, so that a token's row leaves in whole stores
    float* out = (float*) sm;
#pragma unroll
    for (int mt = 0; mt < 2; ++mt)
#pragma unroll
        for (int nt = 0; nt < 4; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i)
                out[(wt0 + 8 * nt + c_col(lane, i)) * kOutStride + wr0 + 16 * mt + c_row(lane, i)] = acc[mt][nt][i];
    __syncthreads();
}

__device__ __forceinline__ void nvfp4_x2_epilogue_store(const MulArgs& a, const float* out, int r0, int t0, int b1) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int cols = min(kM, a.w_rows - r0);
    for (int tok = warp; tok < kN && t0 + tok < b1; tok += kThreads / 32) {
        const int r = t0 + tok;
        const float g = a.gs[a.from ? a.from[r] : r];
        float* d = a.dst + (int64_t) (a.ids ? a.ids[r] : r) * a.ld + r0;
        const float* o = out + tok * kOutStride;
        if (a.vec && cols == kM) {
            const float4 v = ((const float4*) o)[lane];
            ((float4*) d)[lane] = make_float4(v.x * g, v.y * g, v.z * g, v.w * g);
        } else {
            for (int c = lane; c < cols; c += 32) d[c] = o[c] * g;
        }
    }
}

__device__ __forceinline__ void nvfp4_x2_epilogue_scatter(const ScatterArgs& a, const float* out, int r0, int t0,
                                                          int b1) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int cols = min(kM, a.w_rows - r0);
    for (int tok = warp; tok < kN && t0 + tok < b1; tok += kThreads / 32) {
        const int r = t0 + tok;
        const float gw = a.gs[a.from ? a.from[r] : r] * a.row_w[r];
        const int dst_tok = a.row_tok[r];
        float* d = a.dst + (int64_t) dst_tok * a.ld + r0;
        const float* o = out + tok * kOutStride;
        for (int c = lane; c < cols; c += 32) atomicAdd(d + c, o[c] * gw);
    }
}

__device__ __forceinline__ void nvfp4_x2_epilogue_scatter_v4(const ScatterArgs& a, const float* out, int r0, int t0,
                                                             int b1) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int cols = min(kM, a.w_rows - r0);
    for (int tok = warp; tok < kN && t0 + tok < b1; tok += kThreads / 32) {
        const int r = t0 + tok;
        const float gw = a.gs[a.from ? a.from[r] : r] * a.row_w[r];
        const int dst_tok = a.row_tok[r];
        float* d = a.dst + (int64_t) dst_tok * a.ld + r0;
        const float* o = out + tok * kOutStride;
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
        if (cols == kM && ((uintptr_t) d & 15u) == 0u) {
            const float4 v = ((const float4*) o)[lane];
            red_relaxed_gpu_add_v4_f32((float4*) d + lane, make_float4(v.x * gw, v.y * gw, v.z * gw, v.w * gw));
        } else
#endif
        {
            for (int c = lane; c < cols; c += 32) atomicAdd(d + c, o[c] * gw);
        }
    }
}

__device__ __forceinline__ void nvfp4_x2_epilogue_swiglu(const SwigluFlatArgs& a, const float* out, int e, int r0,
                                                         int t0, int b1) {
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const float g_sc = a.g_scales ? a.g_scales[e] : a.g_scale;
    const float u_sc = a.u_scales ? a.u_scales[e] : a.u_scale;
    for (int tok = warp; tok < kN && t0 + tok < b1; tok += kThreads / 32) {
        const int r = t0 + tok;
        const float g = a.gs[a.from ? a.from[r] : r];
        const float* o = out + tok * kOutStride;
        const float2 gv = ((const float2*) o)[lane];
        const float2 uv = ((const float2*) (o + 64))[lane];
        const float h0 = swiglu_elem(gv.x * g, uv.x * g, g_sc, u_sc, a.limit);
        const float h1 = swiglu_elem(gv.y * g, uv.y * g, g_sc, u_sc, a.limit);
        float* d = a.dst + (int64_t) r * a.ld + r0;
        if (a.vec) {
            ((float2*) d)[lane] = make_float2(h0, h1);
        } else {
            d[2 * lane] = h0;
            d[2 * lane + 1] = h1;
        }
    }
}
#endif

// One block: weight rows [kM x, + kM) of matrix z times its rows [kN y, + kN).  A row past the matrix's last (the
// tile's tail, or the matrix's last weight rows) reads that last one again and is not stored.
template <bool FAST, int STAGES>
__global__ __launch_bounds__(kThreads, STAGES == 2 ? 2 : 1) void mul_kernel(const MulArgs a) {
#ifdef STRATA_X2_FP4
    extern __shared__ __align__(16) uint8_t sm[];
    const int e = blockIdx.z;
    const int b0 = a.bounds ? a.bounds[e] : 0, b1 = a.bounds ? a.bounds[e + 1] : a.total_rows;
    const int t0 = b0 + (int) blockIdx.y * kN;
    if (t0 >= b1) return;
    const int r0 = (int) blockIdx.x * kM;
    const uint8_t* w = a.at ? (a.w + a.at[e]) : (a.w + (size_t) e * a.stride);
    nvfp4_x2_gemm_tile_to_smem<FAST, STAGES>(sm, w, a.w_row, a.w_rows, a.steps, a.xq, a.x_row, a.from, r0, t0, b1);
    nvfp4_x2_epilogue_store(a, (const float*) sm, r0, t0, b1);
#endif
}

// Single-launch flattened-tile variant of mul_kernel: reads (expert, tile_y) from a.tiles[blockIdx.y]
// guarded by *a.num_tiles (zero host synchronization or size-class multi-launch).
template <bool FAST, int STAGES>
__global__ __launch_bounds__(kThreads, STAGES == 2 ? 2 : 1) void mul_flat_kernel(const MulArgs a) {
#ifdef STRATA_X2_FP4
    extern __shared__ __align__(16) uint8_t sm[];
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = (int) (td >> 16);
    const int ty = (int) (td & 0xFFFFu);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + ty * kN;
    if (t0 >= b1) return;
    const int r0 = (int) blockIdx.x * kM;
    const uint8_t* w = a.w + a.at[e];
    nvfp4_x2_gemm_tile_to_smem<FAST, STAGES>(sm, w, a.w_row, a.w_rows, a.steps, a.xq, a.x_row, a.from, r0, t0, b1);
    nvfp4_x2_epilogue_store(a, (const float*) sm, r0, t0, b1);
#endif
}

// Single-launch flattened-tile paired Gate+Up product with fused FP32 SwiGLU + clamp epilogue (n_ff % 64 == 0).
// Halves intermediate DRAM traffic (128 MiB gu_ -> 64 MiB hx_) while staying 0-ULP bit-exact vs mul_flat + swiglu.
template <bool FAST, int STAGES>
__global__ __launch_bounds__(kThreads, STAGES == 2 ? 2 : 1) void mul_flat_swiglu_kernel(const SwigluFlatArgs a) {
#ifdef STRATA_X2_FP4
    extern __shared__ __align__(16) uint8_t sm[];
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = (int) (td >> 16);
    const int ty = (int) (td & 0xFFFFu);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + ty * kN;
    if (t0 >= b1) return;
    const int r0 = (int) blockIdx.x * 64;
    const uint8_t* w = a.w + a.at[e];
    nvfp4_x2_gemm_tile_to_smem<FAST, STAGES, /*PAIRED_GU=*/true>(
        sm, w, a.w_row, 2 * a.n_ff, a.steps, a.xq, a.x_row, a.from, r0, t0, b1, a.n_ff);
    nvfp4_x2_epilogue_swiglu(a, (const float*) sm, e, r0, t0, b1);
#endif
}

// Identical cp.async + Blackwell m16n8k64 FP4 MMA mainloop and SMEM output transpose as mul_kernel,
// followed by a coalesced weighted atomicAdd epilogue into row row_tok[r] of dst.
template <bool FAST, int STAGES>
__global__ __launch_bounds__(kThreads, STAGES == 2 ? 2 : 1) void mul_scatter_kernel(const ScatterArgs a) {
#ifdef STRATA_X2_FP4
    extern __shared__ __align__(16) uint8_t sm[];
    const int e = blockIdx.z;
    const int b0 = a.bounds ? a.bounds[e] : 0, b1 = a.bounds ? a.bounds[e + 1] : a.total_rows;
    const int t0 = b0 + (int) blockIdx.y * kN;
    if (t0 >= b1) return;
    const int r0 = (int) blockIdx.x * kM;
    const uint8_t* w = a.at ? (a.w + a.at[e]) : (a.w + (size_t) e * a.stride);
    nvfp4_x2_gemm_tile_to_smem<FAST, STAGES>(sm, w, a.w_row, a.w_rows, a.steps, a.xq, a.x_row, a.from, r0, t0, b1);
    nvfp4_x2_epilogue_scatter(a, (const float*) sm, r0, t0, b1);
#endif
}

// Single-launch flattened-tile variant of mul_scatter_kernel: reads (expert, tile_y) from a.tiles[blockIdx.y]
// guarded by *a.num_tiles and fuses weighted atomicAdd scatter into dst.
template <bool FAST, int STAGES>
__global__ __launch_bounds__(kThreads, STAGES == 2 ? 2 : 1) void mul_scatter_flat_kernel(const ScatterArgs a) {
#ifdef STRATA_X2_FP4
    extern __shared__ __align__(16) uint8_t sm[];
    const int tile_idx = (int) blockIdx.y;
    if (tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = (int) (td >> 16);
    const int ty = (int) (td & 0xFFFFu);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + ty * kN;
    if (t0 >= b1) return;
    const int r0 = (int) blockIdx.x * kM;
    const uint8_t* w = a.w + a.at[e];
    nvfp4_x2_gemm_tile_to_smem<FAST, STAGES>(sm, w, a.w_row, a.w_rows, a.steps, a.xq, a.x_row, a.from, r0, t0, b1);
    nvfp4_x2_epilogue_scatter(a, (const float*) sm, r0, t0, b1);
#endif
}

// Opt-in L2 column-strip swizzled (kStripW = 4 N-blocks) flattened-tile scatter kernel with vectorized
// red.relaxed.gpu.global.add.v4.f32 global atomic reduction (STRATA_POLY_NVFP4_SCATTER_STRIP=1).
template <bool FAST, int STAGES>
__global__ __launch_bounds__(kThreads, STAGES == 2 ? 2 : 1) void mul_scatter_flat_strip_kernel(const ScatterArgs a) {
#ifdef STRATA_X2_FP4
    constexpr int kStripW = 4;
    extern __shared__ __align__(16) uint8_t sm[];
    const int lin = (int) blockIdx.x;
    const int strip_ctas = kStripW * a.grid_tiles;
    const int strip = lin / strip_ctas;
    const int rem = lin - strip * strip_ctas;
    const int tile_idx = rem / kStripW;
    const int nb = strip * kStripW + (rem - tile_idx * kStripW);
    if (nb >= a.n_blocks || tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = (int) (td >> 16);
    const int ty = (int) (td & 0xFFFFu);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + ty * kN;
    if (t0 >= b1) return;
    const int r0 = nb * kM;
    const uint8_t* w = a.w + a.at[e];
    nvfp4_x2_gemm_tile_to_smem<FAST, STAGES>(sm, w, a.w_row, a.w_rows, a.steps, a.xq, a.x_row, a.from, r0, t0, b1);
    nvfp4_x2_epilogue_scatter_v4(a, (const float*) sm, r0, t0, b1);
#endif
}

// GPU MoE routing histogram + exclusive prefix sum + flattened (e << 16) | ty tile plan (n_expert <= 512).
// Uses only standard CUDA intrinsics (works across all SM architectures and CUDA 12.4+; zero local/stack spill).
__global__ __launch_bounds__(256, 1) void group_count_plan_kernel(
    const int32_t* __restrict__ d_ids, int n_expert, int rr, int32_t* __restrict__ d_bounds,
    int32_t* __restrict__ d_offsets, uint32_t* __restrict__ d_tiles, int32_t* __restrict__ d_num_tiles, int max_tiles) {
    __shared__ int32_t hist[512];
    __shared__ int32_t tile_pref[513];
    __shared__ int32_t w_tot[8];
    __shared__ int32_t tw_tot[8];
    __shared__ int32_t w_off[8];
    __shared__ int32_t tw_off[8];
    __shared__ int32_t total_rows_smem;

    const int tid = (int) threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    for (int e = tid; e < n_expert; e += 256) hist[e] = 0;
    __syncthreads();

    for (int i = tid; i < rr; i += 256) {
        const int32_t e = d_ids[i];
        if (e >= 0 && e < n_expert) atomicAdd(&hist[e], 1);
    }
    __syncthreads();

    const int e0 = 2 * tid;
    const int e1 = e0 + 1;
    const int c0 = (e0 < n_expert) ? hist[e0] : 0;
    const int c1 = (e1 < n_expert) ? hist[e1] : 0;
    const int sum = c0 + c1;
    const int nt0 = (int) (((uint32_t) c0 + (uint32_t) (kN - 1)) / (uint32_t) kN);
    const int nt1 = (int) (((uint32_t) c1 + (uint32_t) (kN - 1)) / (uint32_t) kN);
    const int tsum = nt0 + nt1;

    int w = sum;
    int tw = tsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, w, off);
        const int tv = __shfl_up_sync(0xffffffffu, tw, off);
        if (lane >= off) {
            w += v;
            tw += tv;
        }
    }
    if (lane == 31) {
        w_tot[warp] = w;
        tw_tot[warp] = tw;
    }
    __syncthreads();

    if (warp == 0) {
        int ws = (lane < 8) ? w_tot[lane] : 0;
        int tws = (lane < 8) ? tw_tot[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, ws, off);
            const int tv = __shfl_up_sync(0xffffffffu, tws, off);
            if (lane >= off) {
                ws += v;
                tws += tv;
            }
        }
        if (lane < 8) {
            w_off[lane] = ws - w_tot[lane];
            tw_off[lane] = tws - tw_tot[lane];
        }
        if (lane == 7) {
            total_rows_smem = ws;
            tile_pref[n_expert] = tws;
        }
    }
    __syncthreads();

    const int base = w_off[warp] + (w - sum);
    if (e0 < n_expert) {
        d_bounds[e0] = base;
        d_offsets[e0] = base;
    }
    if (e1 < n_expert) {
        d_bounds[e1] = base + c0;
        d_offsets[e1] = base + c0;
    }
    const int tbase = tw_off[warp] + (tw - tsum);
    if (e0 < n_expert) tile_pref[e0] = tbase;
    if (e1 < n_expert) tile_pref[e1] = tbase + nt0;
    if (tid == 0) {
        d_bounds[n_expert] = total_rows_smem;
        const int total_tiles = tile_pref[n_expert];
        d_num_tiles[0] = total_tiles < max_tiles ? total_tiles : max_tiles;
    }
    __syncthreads();

    for (int e = tid; e < n_expert; e += 256) {
        const int t0 = tile_pref[e];
        const int nt = tile_pref[e + 1] - t0;
        for (int ty = 0; ty < nt; ++ty) {
            const int idx = t0 + ty;
            if (idx < max_tiles && ty <= 0xFFFF) {
                d_tiles[idx] = (static_cast<uint32_t>(e) << 16) | static_cast<uint32_t>(ty);
            }
        }
    }
}

__global__ __launch_bounds__(256, 4) void group_scatter_kernel(
    const int32_t* __restrict__ d_ids, const float* __restrict__ d_wts, const float* __restrict__ d_s_down,
    int n_expert, int n_used, int rr, int32_t* __restrict__ d_offsets, int32_t* __restrict__ d_tok,
    float* __restrict__ d_row_w, int32_t* __restrict__ d_ex) {
    const int i = (int) blockIdx.x * 256 + (int) threadIdx.x;
    if (i >= rr) return;
    const int32_t e = d_ids[i];
    if (e < 0 || e >= n_expert) return;
    const int32_t row = atomicAdd(&d_offsets[e], 1);
    d_tok[row] = i / n_used;
    float wi = d_wts[i];
    if (d_s_down) wi *= d_s_down[e];
    d_row_w[row] = wi;
    if (d_ex) d_ex[row] = e;
}

std::atomic<int> g_fast_override{-1};
std::atomic<int> g_stages2_override{-1};
std::atomic<int> g_scatter_strip_override{-1};

void launch_mul(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                int64_t ld_dst, void* stream, const int32_t* from) {
    if (n <= 0 || max_rows <= 0 || w_rows <= 0) return;
    const size_t w_row = (size_t) (w_cols / kBlock) * kBlockBytes;
    if (w_cols % kK != 0 || (uintptr_t) w % 8 != 0 || (!at && n > 1 && stride % 8 != 0))
        throw std::runtime_error("nvfp4 x2: a matrix of " + std::to_string(w_cols) + " columns not 8-byte aligned");
    MulArgs a;
    a.w = (const uint8_t*) w;
    a.at = at;
    a.stride = stride;
    a.w_row = w_row;
    a.w_rows = (int) w_rows;
    a.steps = (int) (w_cols / kK);
    a.xq = (const uint8_t*) xq;
    a.x_row = row_bytes(w_cols);
    a.gs = row_scales(xq, total_rows, w_cols);
    a.bounds = bounds;
    a.ids = ids;
    a.from = from;
    a.tiles = nullptr;
    a.num_tiles = nullptr;
    a.total_rows = (int) total_rows;
    a.dst = dst;
    a.ld = ld_dst;
    a.vec = (uintptr_t) dst % 16 == 0 && ld_dst % 4 == 0;
    const dim3 grid((unsigned) ((w_rows + kM - 1) / kM), (unsigned) ((max_rows + kN - 1) / kN), (unsigned) n);
    const bool fast = nvfp4_x2_fast_enabled();
    if (nvfp4_x2_stages2_enabled()) {
        if (fast)
            mul_kernel<true, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
        else
            mul_kernel<false, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
    } else {
        if (fast)
            mul_kernel<true, kStages><<<grid, kThreads, kSmemBytes, (cudaStream_t) stream>>>(a);
        else
            mul_kernel<false, kStages><<<grid, kThreads, kSmemBytes, (cudaStream_t) stream>>>(a);
    }
    ck(cudaGetLastError(), at ? "product at offsets" : "product");
}

void launch_mul_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                     const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                     const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                     const int32_t* from) {
    if (max_tiles <= 0 || w_rows <= 0 || total_rows <= 0) return;
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst || w_cols <= 0 || w_cols % kK != 0 ||
        (uintptr_t) w % 8 != 0 || max_tiles > 65535 || ld_dst < w_rows)
        throw std::runtime_error("nvfp4 x2 flat: invalid arguments or matrix of " + std::to_string(w_cols) +
                                 " columns not 8-byte aligned");
    const size_t w_row = (size_t) (w_cols / kBlock) * kBlockBytes;
    MulArgs a;
    a.w = (const uint8_t*) w;
    a.at = at;
    a.stride = 0;
    a.w_row = w_row;
    a.w_rows = (int) w_rows;
    a.steps = (int) (w_cols / kK);
    a.xq = (const uint8_t*) xq;
    a.x_row = row_bytes(w_cols);
    a.gs = row_scales(xq, total_rows, w_cols);
    a.bounds = bounds;
    a.ids = ids;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.total_rows = (int) total_rows;
    a.dst = dst;
    a.ld = ld_dst;
    a.vec = (uintptr_t) dst % 16 == 0 && ld_dst % 4 == 0;
    const dim3 grid((unsigned) ((w_rows + kM - 1) / kM), (unsigned) max_tiles, 1);
    const bool fast = nvfp4_x2_fast_enabled();
    if (nvfp4_x2_stages2_enabled()) {
        if (fast)
            mul_flat_kernel<true, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
        else
            mul_flat_kernel<false, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
    } else {
        if (fast)
            mul_flat_kernel<true, kStages><<<grid, kThreads, kSmemBytes, (cudaStream_t) stream>>>(a);
        else
            mul_flat_kernel<false, kStages><<<grid, kThreads, kSmemBytes, (cudaStream_t) stream>>>(a);
    }
    ck(cudaGetLastError(), "flat product at offsets");
}

void launch_mul_flat_swiglu(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                            const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                            int64_t total_rows, float* dst, int64_t ld_dst, float limit, float g_scale, float u_scale,
                            const float* g_scales, const float* u_scales, void* stream, const int32_t* from) {
    if (max_tiles <= 0 || n_ff <= 0 || total_rows <= 0) return;
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst || n_ff % 64 != 0 || w_cols <= 0 ||
        w_cols % kK != 0 || (uintptr_t) w % 8 != 0 || max_tiles > 65535 || ld_dst < n_ff)
        throw std::runtime_error("nvfp4 x2 flat swiglu: invalid arguments or matrix alignment");
    const size_t w_row = (size_t) (w_cols / kBlock) * kBlockBytes;
    SwigluFlatArgs a;
    a.w = (const uint8_t*) w;
    a.at = at;
    a.w_row = w_row;
    a.n_ff = (int) n_ff;
    a.steps = (int) (w_cols / kK);
    a.xq = (const uint8_t*) xq;
    a.x_row = row_bytes(w_cols);
    a.gs = row_scales(xq, total_rows, w_cols);
    a.bounds = bounds;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst = dst;
    a.ld = ld_dst;
    a.limit = limit;
    a.g_scale = g_scale;
    a.u_scale = u_scale;
    a.g_scales = g_scales;
    a.u_scales = u_scales;
    a.vec = (uintptr_t) dst % 8 == 0 && ld_dst % 2 == 0;
    const dim3 grid((unsigned) (n_ff / 64), (unsigned) max_tiles, 1);
    const bool fast = nvfp4_x2_fast_enabled();
    if (nvfp4_x2_stages2_enabled()) {
        if (fast)
            mul_flat_swiglu_kernel<true, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
        else
            mul_flat_swiglu_kernel<false, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
    } else {
        if (fast)
            mul_flat_swiglu_kernel<true, kStages><<<grid, kThreads, kSmemBytes, (cudaStream_t) stream>>>(a);
        else
            mul_flat_swiglu_kernel<false, kStages><<<grid, kThreads, kSmemBytes, (cudaStream_t) stream>>>(a);
    }
    ck(cudaGetLastError(), "flat swiglu product at offsets");
}

void launch_mul_scatter(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, size_t stride, int n,
                        const void* xq, const int32_t* bounds, const int32_t* row_tok, const float* row_w,
                        int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream,
                        const int32_t* from) {
    if (n <= 0 || max_rows <= 0 || w_rows <= 0) return;
    if (!w || !xq || !row_tok || !row_w || !dst || w_cols <= 0 || w_cols % kK != 0 || (uintptr_t) w % 8 != 0 ||
        (!at && n > 1 && stride % 8 != 0))
        throw std::runtime_error("nvfp4 x2 scatter: invalid arguments or matrix of " + std::to_string(w_cols) +
                                 " columns not 8-byte aligned");
    const size_t w_row = (size_t) (w_cols / kBlock) * kBlockBytes;
    ScatterArgs a;
    a.w = (const uint8_t*) w;
    a.at = at;
    a.stride = stride;
    a.w_row = w_row;
    a.w_rows = (int) w_rows;
    a.steps = (int) (w_cols / kK);
    a.xq = (const uint8_t*) xq;
    a.x_row = row_bytes(w_cols);
    a.gs = row_scales(xq, total_rows, w_cols);
    a.bounds = bounds;
    a.row_tok = row_tok;
    a.row_w = row_w;
    a.from = from;
    a.tiles = nullptr;
    a.num_tiles = nullptr;
    a.total_rows = (int) total_rows;
    a.dst = dst;
    a.ld = ld_dst;
    const dim3 grid((unsigned) ((w_rows + kM - 1) / kM), (unsigned) ((max_rows + kN - 1) / kN), (unsigned) n);
    if (nvfp4_x2_fast_enabled())
        mul_scatter_kernel<true, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
    else
        mul_scatter_kernel<false, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
    ck(cudaGetLastError(), at ? "scatter product at offsets" : "scatter product");
}

void launch_mul_scatter_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                             const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                             const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                             void* stream, const int32_t* from) {
    if (max_tiles <= 0 || w_rows <= 0 || total_rows <= 0) return;
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !row_tok || !row_w || !dst || w_cols <= 0 ||
        w_cols % kK != 0 || (uintptr_t) w % 8 != 0 || max_tiles > 65535 || ld_dst < w_rows)
        throw std::runtime_error("nvfp4 x2 scatter flat: invalid arguments or matrix of " + std::to_string(w_cols) +
                                 " columns not 8-byte aligned");
    const size_t w_row = (size_t) (w_cols / kBlock) * kBlockBytes;
    ScatterArgs a;
    a.w = (const uint8_t*) w;
    a.at = at;
    a.stride = 0;
    a.w_row = w_row;
    a.w_rows = (int) w_rows;
    a.steps = (int) (w_cols / kK);
    a.xq = (const uint8_t*) xq;
    a.x_row = row_bytes(w_cols);
    a.gs = row_scales(xq, total_rows, w_cols);
    a.bounds = bounds;
    a.row_tok = row_tok;
    a.row_w = row_w;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    const int n_blocks = (int) ((w_rows + kM - 1) / kM);
    a.grid_tiles = max_tiles;
    a.n_blocks = n_blocks;
    a.total_rows = (int) total_rows;
    a.dst = dst;
    a.ld = ld_dst;
    constexpr int kStripW = 4;
    const int64_t strips = (static_cast<int64_t>(n_blocks) + kStripW - 1) / kStripW;
    const int64_t grid_x = strips * static_cast<int64_t>(kStripW) * static_cast<int64_t>(max_tiles);
    if (nvfp4_x2_scatter_strip_enabled() && n_blocks > 0 && grid_x > 0 && grid_x <= 0x7fffffffLL) {
        if (nvfp4_x2_fast_enabled())
            mul_scatter_flat_strip_kernel<true, kStages2>
                <<<(unsigned) grid_x, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
        else
            mul_scatter_flat_strip_kernel<false, kStages2>
                <<<(unsigned) grid_x, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
    } else {
        const dim3 grid((unsigned) n_blocks, (unsigned) max_tiles, 1);
        if (nvfp4_x2_fast_enabled())
            mul_scatter_flat_kernel<true, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
        else
            mul_scatter_flat_kernel<false, kStages2><<<grid, kThreads, kSmemBytes2, (cudaStream_t) stream>>>(a);
    }
    ck(cudaGetLastError(), "flat scatter product at offsets");
}

}  // namespace

bool nvfp4_x2_fast_enabled() {
    const int ov = g_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = []() noexcept {
        const char* v = std::getenv("STRATA_POLY_NVFP4_FAST");
        if (!v || !*v) return -1;
        return v[0] == '0' ? 0 : 1;
    }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return STRATA_CUDA_TIER_BOOL_DEFAULT("nvfp4_fast", true);
#else
    return true;
#endif
}

void nvfp4_x2_set_fast_override(int mode) { g_fast_override.store(mode, std::memory_order_relaxed); }

bool nvfp4_x2_stages2_enabled() {
    const int ov = g_stages2_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nvfp4_down_scatter_enabled();
}

void nvfp4_x2_set_stages2_override(int mode) { g_stages2_override.store(mode, std::memory_order_relaxed); }

bool nvfp4_x2_scatter_strip_enabled() {
    const int ov = g_scatter_strip_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return nvfp4_scatter_strip_enabled();
}

void nvfp4_x2_set_scatter_strip_override(int mode) {
    g_scatter_strip_override.store(mode, std::memory_order_relaxed);
}

// Asked once a device, and only for a matrix mmq_own.cu's x2_rows() lets through (an NVFP4 matrix, and the variable
// asks for the products).  Without the 12xa image the probe itself fails or reports 0; that error is cleared, and an
// error another call left pending is not: then nothing is cleared.
bool nvfp4_x2_built() {
#ifndef STRATA_X2_HAS_FP4
    return false;
#else
    static std::atomic<int> known[64];   // per device: 0 not yet asked, 1 no, 2 yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (known[dev].load() == 0) {
        const bool pending = cudaPeekAtLastError() != cudaSuccess;
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        bool has = false;
        cudaFuncAttributes fa;
        if (major == 12 &&
            cudaFuncGetAttributes(&fa, (const void*) mul_kernel<false, kStages>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_kernel<true, kStages>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_kernel<false, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_kernel<true, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_kernel<false, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_kernel<true, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_kernel<false, kStages>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_kernel<true, kStages>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_kernel<false, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_kernel<true, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_swiglu_kernel<false, kStages>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_swiglu_kernel<true, kStages>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_swiglu_kernel<false, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_swiglu_kernel<true, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_flat_kernel<false, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_flat_kernel<true, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_flat_strip_kernel<false, kStages2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_flat_strip_kernel<true, kStages2>) == cudaSuccess) {
            int* d = nullptr;
            int h = 0;
            if (cudaMalloc(&d, sizeof(int)) == cudaSuccess) {
                probe_kernel<<<1, 1>>>(d);
                has = cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && h == 1;
                cudaFree(d);
            }
            has = has &&
                  cudaFuncSetAttribute((const void*) mul_kernel<false, kStages>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_kernel<true, kStages>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_kernel<false, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_kernel<true, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_kernel<false, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_kernel<true, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_kernel<false, kStages>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_kernel<true, kStages>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_kernel<false, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_kernel<true, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_swiglu_kernel<false, kStages>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_swiglu_kernel<true, kStages>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_swiglu_kernel<false, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_swiglu_kernel<true, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_flat_kernel<false, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_flat_kernel<true, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_flat_strip_kernel<false, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_flat_strip_kernel<true, kStages2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes2) == cudaSuccess;
        }
        if (!pending) cudaGetLastError();
        known[dev].store(has ? 2 : 1);
    }
    return known[dev].load() == 2;
#endif
}

void nvfp4_x2_quantize(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t rows,
                       void* stream) {
    if (rows <= 0) return;
    if (cols % kK != 0) throw std::runtime_error("nvfp4 x2: rows of " + std::to_string(cols) + " values");
    constexpr int kRowsPerBlock = 8;
    quantize_kernel<<<(unsigned) ((rows + kRowsPerBlock - 1) / kRowsPerBlock), 32 * kRowsPerBlock, 0,
                      (cudaStream_t) stream>>>(x, ids, (uint8_t*) xq, (int) cols, ld, rows, 0, rows);
    ck(cudaGetLastError(), "quantize");
}

void nvfp4_x2_quantize_bf16(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t rows,
                            void* stream) {
    if (rows <= 0) return;
    if (cols <= 0 || cols % kK != 0 || (ld & 7) != 0 || ((uintptr_t) x & 15u) != 0u) {
        throw std::runtime_error("nvfp4 x2 bf16: invalid shape or alignment");
    }
    constexpr int kRowsPerBlock = 8;
    quantize_bf16_kernel<<<(unsigned) ((rows + kRowsPerBlock - 1) / kRowsPerBlock), 32 * kRowsPerBlock, 0,
                           (cudaStream_t) stream>>>(x, ids, (uint8_t*) xq, (int) cols, ld, rows, 0, rows);
    ck(cudaGetLastError(), "quantize_bf16");
}

void nvfp4_x2_swiglu_quantize(const float* gu, uint8_t* xq, int n_ff, int64_t rows, float limit, float g_scale,
                              float u_scale, const int32_t* ex_ids, const float* g_scales, const float* u_scales,
                              void* stream) {
    if (rows <= 0) return;
    if (n_ff <= 0 || n_ff % kBlock != 0)
        throw std::runtime_error("nvfp4 x2 swiglu: rows of " + std::to_string(n_ff) + " values");
    if (!gu || !xq || (uintptr_t) gu % 16 != 0 || (uintptr_t) xq % 4 != 0)
        throw std::runtime_error("nvfp4 x2 swiglu: unaligned or null buffer");
    if ((g_scales || u_scales) && !ex_ids)
        throw std::invalid_argument("nvfp4 x2 swiglu: per-expert scales require ex_ids");
    constexpr int kRowsPerBlock = 8;
    const unsigned blocks = (unsigned) ((rows + kRowsPerBlock - 1) / kRowsPerBlock);
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_ff <= 512) {
        swiglu_quantize_kernel<1><<<blocks, 32 * kRowsPerBlock, 0, s>>>(
            gu, xq, n_ff, rows, limit, g_scale, u_scale, ex_ids, g_scales, u_scales);
    } else if (n_ff <= 1024) {
        swiglu_quantize_kernel<2><<<blocks, 32 * kRowsPerBlock, 0, s>>>(
            gu, xq, n_ff, rows, limit, g_scale, u_scale, ex_ids, g_scales, u_scales);
    } else {
        swiglu_quantize_kernel<0><<<blocks, 32 * kRowsPerBlock, 0, s>>>(
            gu, xq, n_ff, rows, limit, g_scale, u_scale, ex_ids, g_scales, u_scales);
    }
    ck(cudaGetLastError(), "swiglu quantize");
}

void nvfp4_x2_quantize_slice(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t pack_rows,
                             int64_t row_offset, int64_t total_rows, void* stream) {
    if (pack_rows <= 0) return;
    if (cols <= 0 || cols % kK != 0)
        throw std::runtime_error("nvfp4 x2: rows of " + std::to_string(cols) + " values");
    if (row_offset < 0 || total_rows <= 0 || row_offset > total_rows || pack_rows > total_rows - row_offset)
        throw std::runtime_error("nvfp4 x2: quantize_slice row range out of bounds");
    constexpr int kRowsPerBlock = 8;
    quantize_kernel<<<(unsigned) ((pack_rows + kRowsPerBlock - 1) / kRowsPerBlock), 32 * kRowsPerBlock, 0,
                      (cudaStream_t) stream>>>(x, ids, (uint8_t*) xq, (int) cols, ld, pack_rows, row_offset,
                                               total_rows);
    ck(cudaGetLastError(), "quantize_slice");
}

void nvfp4_x2_mul(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                  const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                  int64_t ld_dst, void* stream, const int32_t* from) {
    launch_mul(w, nullptr, w_rows, w_cols, stride, n, xq, bounds, ids, total_rows, max_rows, dst, ld_dst, stream, from);
}

void nvfp4_x2_mul_at(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                     const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
                     int64_t ld_dst, void* stream, const int32_t* from) {
    launch_mul(w, at, w_rows, w_cols, 0, n, xq, bounds, ids, total_rows, max_rows, dst, ld_dst, stream, from);
}

void nvfp4_x2_mul_scatter(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                          const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                          int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from) {
    launch_mul_scatter(w, nullptr, w_rows, w_cols, stride, n, xq, bounds, row_tok, row_w, total_rows, max_rows, dst,
                       ld_dst, stream, from);
}

void nvfp4_x2_mul_at_scatter(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                             const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                             int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from) {
    if (n > 0 && max_rows > 0 && w_rows > 0 && !at)
        throw std::runtime_error("nvfp4 x2 scatter: null offsets");
    launch_mul_scatter(w, at, w_rows, w_cols, 0, n, xq, bounds, row_tok, row_w, total_rows, max_rows, dst, ld_dst,
                       stream, from);
}

void nvfp4_x2_group_route(const int32_t* d_ids, const float* d_wts, const float* d_s_down,
                          int n_expert, int n_used, int n_tok,
                          int32_t* d_bounds, int32_t* d_offsets, int32_t* d_tok,
                          float* d_row_w, int32_t* d_ex, uint32_t* d_tiles,
                          int32_t* d_num_tiles, int max_tiles, void* stream) {
    if (n_expert < 1 || n_expert > 512)
        throw std::invalid_argument("nvfp4 x2 group_route: n_expert must be in [1, 512]");
    if (n_used <= 0 || n_tok < 0 || max_tiles < 0 || max_tiles > 65535)
        throw std::invalid_argument("nvfp4 x2 group_route: invalid n_used, n_tok, or max_tiles");
    const int64_t rr64 = (int64_t) n_tok * (int64_t) n_used;
    if (rr64 > (int64_t) INT_MAX - 255)
        throw std::invalid_argument("nvfp4 x2 group_route: row count out of range");
    const cudaStream_t s = (cudaStream_t) stream;
    if (n_tok == 0) {
        if (d_bounds) ck(cudaMemsetAsync(d_bounds, 0, (size_t) (n_expert + 1) * sizeof(int32_t), s), "group zero bounds");
        if (d_num_tiles) ck(cudaMemsetAsync(d_num_tiles, 0, sizeof(int32_t), s), "group zero ntiles");
        return;
    }
    if (rr64 <= 0)
        throw std::invalid_argument("nvfp4 x2 group_route: row count out of range");
    if (!d_ids || !d_wts || !d_bounds || !d_offsets || !d_tok || !d_row_w || !d_tiles || !d_num_tiles || max_tiles <= 0)
        throw std::invalid_argument("nvfp4 x2 group_route: null buffer or non-positive max_tiles");
    const int rr = (int) rr64;
    group_count_plan_kernel<<<1, 256, 0, s>>>(d_ids, n_expert, rr, d_bounds, d_offsets, d_tiles, d_num_tiles, max_tiles);
    ck(cudaGetLastError(), "group count plan");
    const unsigned blocks = (unsigned) (((uint64_t) rr + 255u) / 256u);
    group_scatter_kernel<<<blocks, 256, 0, s>>>(d_ids, d_wts, d_s_down, n_expert, n_used, rr, d_offsets, d_tok, d_row_w,
                                                d_ex);
    ck(cudaGetLastError(), "group scatter");
}

void nvfp4_x2_mul_at_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                          const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                          const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                          const int32_t* from) {
    launch_mul_flat(w, at, w_rows, w_cols, xq, bounds, tiles, num_tiles, max_tiles, ids, total_rows, dst, ld_dst,
                    stream, from);
}

void nvfp4_x2_mul_at_flat_swiglu(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                                 const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                                 int64_t total_rows, float* dst, int64_t ld_dst, float limit, float g_scale,
                                 float u_scale, const float* g_scales, const float* u_scales, void* stream,
                                 const int32_t* from) {
    launch_mul_flat_swiglu(w, at, n_ff, w_cols, xq, bounds, tiles, num_tiles, max_tiles, total_rows, dst, ld_dst,
                           limit, g_scale, u_scale, g_scales, u_scales, stream, from);
}

void nvfp4_x2_mul_at_scatter_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                                  const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                                  const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst,
                                  int64_t ld_dst, void* stream, const int32_t* from) {
    launch_mul_scatter_flat(w, at, w_rows, w_cols, xq, bounds, tiles, num_tiles, max_tiles, row_tok, row_w, total_rows,
                            dst, ld_dst, stream, from);
}

}  // namespace strata::poly
