// src/poly/mmq_nvfp4_x2_sm120.cu - Blackwell sm_120a 128x128 planar-activation two-term NVFP4
// MoE prefill kernels.
//
// Activation layout (0 extra bytes vs nvfp4_x2.hpp):
//   Per row r (0..rows-1) and K=128 step s (0..cols/128-1), 144 bytes (16-byte aligned):
//     [0..63]    64B: term0 E2M1 codes (32B blk0 + 32B blk1)
//     [64..127]  64B: term1 E2M1 codes (32B blk0 + 32B blk1)
//     [128..135]  8B: term0 UE4M3 scales (4B blk0 + 4B blk1)
//     [136..143]  8B: term1 UE4M3 scales (4B blk0 + 4B blk1)
//   Followed by float gs[rows] at rows * row_bytes(cols).
//
// Mainloop: A = 128 tokens (planar XOR-swizzled SMEM, ldmatrix.x4 zero bank conflicts),
// B = 128 weight rows (16B cp.async.cg when safely aligned, shared in registers across both terms!).
// Down-projection scatter uses row_tile-major kStripW=1 grid dim3(max_tiles, n_blocks, 1) so each
// 128-column strip of the output stays L2-resident across all experts even at 16K tokens.
#include "cuda_hw_topo.hpp"
#include "mmq_nvfp4_x2_sm120.hpp"
#include "nvfp4_x2.hpp"
#include "nvfp4_x2_quant.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <climits>
#include <cstdint>
#include <stdexcept>
#include <string>

#if defined(STRATA_X2_HAS_FP4) && (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
#define STRATA_X2_SM120_FP4 1
#endif

namespace strata::poly {
namespace {

using namespace x2;

constexpr int kM128 = 128;          // tokens per CTA (A matrix: 2 warps x 64 tokens -> MT=4 m16 tiles)
constexpr int kN128 = 128;          // weight rows per CTA (B matrix: 4 warps x 32 rows -> NT=4 n8 tiles)
constexpr int kK128 = 128;          // K values per stage (2 blocks of 64)
constexpr int kStages128 = 3;       // 3-stage cp.async pipeline (GU / long-K)
constexpr int kStages128_2 = 2;     // 2-stage cp.async pipeline (short-K DN: steps <= 4)
constexpr int kThreads128 = 256;    // 8 warps: 2 on M (tokens) x 4 on N (weight rows)
constexpr int kStepBytes = 144;     // 64B term0 codes + 64B term1 codes + 16B scales (16B aligned)
constexpr int kWStride128 = 80;     // 72B weight step padded to 80B (16B aligned, 0-conflict bank stride)
constexpr int kATermCodes = kM128 * 64;   // 8,192 B per term per stage
constexpr int kAScalesBytes = kM128 * 16; // 2,048 B (both terms, 16B per token)
constexpr int kAStageBytes = 2 * kATermCodes + kAScalesBytes;  // 18,432 B
constexpr int kWStageBytes = kN128 * kWStride128;              // 10,240 B
constexpr int kStageBytes128 = kAStageBytes + kWStageBytes;    // 28,672 B
constexpr int kOutStride128 = kN128 + 4;                       // 132 floats (528 B, 16B aligned)
constexpr int kOutSmemBytes128 = kM128 * kOutStride128 * (int) sizeof(float);  // 67,584 B
constexpr int kSmemBytes128 = kStages128 * kStageBytes128;     // 86,016 B (<= 99 KiB opt-in on sm_120)
constexpr int kSmemBytes128_2 =
    (kStages128_2 * kStageBytes128 > kOutSmemBytes128) ? (kStages128_2 * kStageBytes128) : kOutSmemBytes128;  // 67,584 B
static_assert(kOutSmemBytes128 <= kSmemBytes128, "128x128 output transpose must fit inside 3-stage SMEM");
static_assert(kOutSmemBytes128 <= kSmemBytes128_2, "128x128 output transpose must fit inside 2-stage SMEM");
static_assert(kStageBytes128 % 16 == 0 && kAStageBytes % 16 == 0, "SMEM stages must stay 16-byte aligned");

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess)
        throw std::runtime_error(std::string("nvfp4 x2 sm120: ") + what + ": " + cudaGetErrorString(e));
}

#ifdef STRATA_X2_HAS_FP4
__global__ void sm120_probe_kernel(int* has) {
#ifdef STRATA_X2_SM120_FP4
    *has = 1;
#else
    *has = 0;
#endif
}
#endif

// ---- Planar two-term activation quantizers (0-ULP bit-exact E2M1/UE4M3 vs mmq_nvfp4_x2.cu) ----

template <bool ALIGNED>
__global__ void quantize_planar_f32_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids,
                                           uint8_t* __restrict__ xq, int cols, int64_t ld, int64_t rows) {
#ifdef STRATA_X2_SM120_FP4
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
    if (r >= rows) return;
    const float* xr = x + (int64_t) (ids ? ids[r] : r) * ld;
    float m = 0.0f;
    if constexpr (ALIGNED) {
        for (int i = lane; i < cols / 4; i += 32) {
            const float4 v = reinterpret_cast<const float4*>(xr)[i];
            m = max_abs(max_abs(max_abs(max_abs(m, v.x), v.y), v.z), v.w);
        }
    } else {
        for (int i = lane; i < cols; i += 32) m = max_abs(m, xr[i]);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max_abs(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float g = row_scale(m);
    uint8_t* row = xq + (size_t) r * row_bytes(cols);
    for (int s = lane; s < cols / 16; s += 32) {
        float v[16];
        if constexpr (ALIGNED) {
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                const float4 t = reinterpret_cast<const float4*>(xr + 16 * s)[q];
                v[4 * q + 0] = t.x;
                v[4 * q + 1] = t.y;
                v[4 * q + 2] = t.z;
                v[4 * q + 3] = t.w;
            }
        } else {
#pragma unroll
            for (int q = 0; q < 16; ++q) v[q] = xr[16 * s + q];
        }
        const int step = s >> 3;
        const int blk = (s >> 2) & 1;
        const int sub = s & 3;
        uint8_t* sp = row + (size_t) step * kStepBytes;
#pragma unroll
        for (int term = 0; term < 2; ++term) {
            uint8_t d = 0;
            uint32_t q[2] = {0, 0};
            if (g > 0.0f) term16(v, g, d, reinterpret_cast<uint8_t*>(q));
            uint32_t* cd = reinterpret_cast<uint32_t*>(sp + term * 64 + blk * 32 + sub * 8);
            cd[0] = q[0];
            cd[1] = q[1];
            sp[128 + term * 8 + blk * 4 + sub] = d;
        }
    }
    if (lane == 0) reinterpret_cast<float*>(xq + (size_t) rows * row_bytes(cols))[r] = g;
#else
    (void) x; (void) ids; (void) xq; (void) cols; (void) ld; (void) rows;
#endif
}

__global__ void quantize_planar_bf16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ ids,
                                            uint8_t* __restrict__ xq, int cols, int64_t ld, int64_t rows) {
#ifdef STRATA_X2_SM120_FP4
    const int lane = threadIdx.x & 31;
    const int64_t r = (int64_t) blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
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
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) m = max_abs(m, __shfl_xor_sync(0xffffffffu, m, o));
    const float g = row_scale(m);
    uint8_t* row = xq + (size_t) r * row_bytes(cols);
    for (int s = lane; s < cols / 16; s += 32) {
        float v[16];
        const uint4* sp_in = reinterpret_cast<const uint4*>(xr + 16 * s);
#pragma unroll
        for (int q = 0; q < 2; ++q) {
            const uint4 u = sp_in[q];
            v[8 * q + 0] = __uint_as_float((u.x & 0xFFFFu) << 16);
            v[8 * q + 1] = __uint_as_float(u.x & 0xFFFF0000u);
            v[8 * q + 2] = __uint_as_float((u.y & 0xFFFFu) << 16);
            v[8 * q + 3] = __uint_as_float(u.y & 0xFFFF0000u);
            v[8 * q + 4] = __uint_as_float((u.z & 0xFFFFu) << 16);
            v[8 * q + 5] = __uint_as_float(u.z & 0xFFFF0000u);
            v[8 * q + 6] = __uint_as_float((u.w & 0xFFFFu) << 16);
            v[8 * q + 7] = __uint_as_float(u.w & 0xFFFF0000u);
        }
        const int step = s >> 3;
        const int blk = (s >> 2) & 1;
        const int sub = s & 3;
        uint8_t* sp = row + (size_t) step * kStepBytes;
#pragma unroll
        for (int term = 0; term < 2; ++term) {
            uint8_t d = 0;
            uint32_t q[2] = {0, 0};
            if (g > 0.0f) term16(v, g, d, reinterpret_cast<uint8_t*>(q));
            uint32_t* cd = reinterpret_cast<uint32_t*>(sp + term * 64 + blk * 32 + sub * 8);
            cd[0] = q[0];
            cd[1] = q[1];
            sp[128 + term * 8 + blk * 4 + sub] = d;
        }
    }
    if (lane == 0) reinterpret_cast<float*>(xq + (size_t) rows * row_bytes(cols))[r] = g;
#else
    (void) x; (void) ids; (void) xq; (void) cols; (void) ld; (void) rows;
#endif
}

// ---- 128-token GPU MoE routing grouper ----

__global__ __launch_bounds__(256, 1) void group_count_plan_128_kernel(
    const int32_t* __restrict__ d_ids, int n_expert, int rr, int32_t* __restrict__ d_bounds,
    int32_t* __restrict__ d_offsets, uint32_t* __restrict__ d_tiles, int32_t* __restrict__ d_num_tiles,
    int max_tiles) {
    __shared__ int32_t hist[512];
    __shared__ int32_t tile_pref[513];
    __shared__ int32_t w_tot[8];
    __shared__ int32_t tw_tot[8];
    __shared__ int32_t w_off[8];
    __shared__ int32_t tw_off[8];
    __shared__ int32_t total_rows_smem;

    const int tid = static_cast<int>(threadIdx.x);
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
    const int nt0 = static_cast<int>((static_cast<uint32_t>(c0) + static_cast<uint32_t>(kM128 - 1)) /
                                     static_cast<uint32_t>(kM128));
    const int nt1 = static_cast<int>((static_cast<uint32_t>(c1) + static_cast<uint32_t>(kM128 - 1)) /
                                     static_cast<uint32_t>(kM128));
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

__global__ __launch_bounds__(256, 4) void group_scatter_128_kernel(
    const int32_t* __restrict__ d_ids, const float* __restrict__ d_wts, const float* __restrict__ d_s_down,
    int n_expert, int n_used, int rr, int32_t* __restrict__ d_offsets, int32_t* __restrict__ d_tok,
    float* __restrict__ d_row_w, int32_t* __restrict__ d_ex) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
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

// ---- Blackwell sm_120a 128x128 FP4 GEMM primitives ----

#ifdef STRATA_X2_SM120_FP4
__device__ __forceinline__ uint32_t su(const void* p) { return static_cast<uint32_t>(__cvta_generic_to_shared(p)); }
__device__ __forceinline__ void copy8(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8;\n" ::"r"(su(dst)), "l"(src));
}
__device__ __forceinline__ void copy16_ca(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(su(dst)), "l"(src));
}
__device__ __forceinline__ void copy16_cg(void* dst, const void* src) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(su(dst)), "l"(src));
}
__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N> __device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(N)); }
__device__ __forceinline__ uint32_t ld32(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3, const void* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(su(p)));
}
__device__ __forceinline__ void mma_fp4(float* d, const uint32_t* a, uint32_t b0, uint32_t b1,
                                        uint32_t sa, uint32_t sb) {
    asm volatile("mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
                 "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};"
                 : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sa), "r"(sb));
}
__device__ __forceinline__ void red_relaxed_v4_f32(float4* dst, float4 v) {
    const unsigned long long addr = static_cast<unsigned long long>(reinterpret_cast<uintptr_t>(dst));
    asm volatile("red.relaxed.gpu.global.add.v4.f32 [%0], {%1, %2, %3, %4};\n" ::
                     "l"(addr), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w)
                 : "memory");
}
__device__ __forceinline__ float swiglu_elem(float raw_g, float raw_u, float g_sc, float u_sc, float limit) {
    const float g = fminf(raw_g * g_sc, limit);
    const float u = fminf(fmaxf(raw_u * u_sc, -limit), limit);
    return g / (1.0f + expf(-g)) * u;
}
__device__ __forceinline__ float swiglu_elem_sfu(float raw_g, float raw_u, float g_sc, float u_sc, float limit) {
    const float g = fminf(raw_g * g_sc, limit);
    const float u = fminf(fmaxf(raw_u * u_sc, -limit), limit);
    return __fdividef(g, 1.0f + __expf(-g)) * u;
}
// 64B row = 4 x 16B chunks: XOR with ((row >> 1) & 3) guarantees 0-way bank conflicts for ldmatrix.m8n8.x4!
__device__ __forceinline__ int sw_a(int row, int col16) {
    return (row << 6) + ((col16 ^ ((row >> 1) & 3)) << 4);
}

template <bool USE_CP16_W, int STAGES = kStages128, bool PAIRED_GU = false>
__device__ __forceinline__ void gemm_128x128_tile_to_smem(
    uint8_t* sm, const uint8_t* w, size_t w_row, int w_rows, int steps,
    const uint8_t* xq, size_t x_row, const int32_t* from,
    int r0, int t0, int b1, int n_ff = 0) {
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    // Hoist token row pointers once per CTA (zero indirect gather or integer div in K-loop).
    const int tok4 = tid >> 2;  // 0..63
    const int c16 = tid & 3;    // 0..3
    int xr_lo = min(t0 + tok4, b1 - 1);
    int xr_hi = min(t0 + tok4 + 64, b1 - 1);
    if (from) {
        xr_lo = from[xr_lo];
        xr_hi = from[xr_hi];
    }
    const uint8_t* const x_base_lo = xq + static_cast<size_t>(xr_lo) * x_row;
    const uint8_t* const x_base_hi = xq + static_cast<size_t>(xr_hi) * x_row;
    const uint8_t* x_base_sc = nullptr;
    if (tid < kM128) {
        int xr_sc = min(t0 + tid, b1 - 1);
        if (from) xr_sc = from[xr_sc];
        x_base_sc = xq + static_cast<size_t>(xr_sc) * x_row + 128;
    }

    const auto load = [&](int st, int step) {
        uint8_t* sa_t0 = sm + st * kStageBytes128;
        uint8_t* sa_t1 = sa_t0 + kATermCodes;
        uint8_t* sa_sc = sa_t1 + kATermCodes;
        uint8_t* sw = sa_sc + kAScalesBytes;

        // 1. Load planar A: 128 tokens x 144B via 100% 16B cp.async.ca (XOR-swizzled codes + contiguous scales).
        const size_t x_off = static_cast<size_t>(step) * kStepBytes;
        const uint8_t* src_lo = x_base_lo + x_off;
        const uint8_t* src_hi = x_base_hi + x_off;
        copy16_ca(sa_t0 + sw_a(tok4, c16), src_lo + c16 * 16);
        copy16_ca(sa_t1 + sw_a(tok4, c16), src_lo + 64 + c16 * 16);
        copy16_ca(sa_t0 + sw_a(tok4 + 64, c16), src_hi + c16 * 16);
        copy16_ca(sa_t1 + sw_a(tok4 + 64, c16), src_hi + 64 + c16 * 16);
        if (tid < kM128) {
            copy16_ca(sa_sc + tid * 16, x_base_sc + x_off);
        }

        // 2. Load B weights: 128 rows x 72B.
        if constexpr (USE_CP16_W) {
            const size_t raw_off = static_cast<size_t>(step) * 72u;
            const size_t al_off = raw_off - static_cast<size_t>((step & 1) * 8);
            for (int i = tid; i < kN128 * 5; i += kThreads128) {
                const int row = i / 5;
                const int wc = i - row * 5;
                int wr;
                if constexpr (PAIRED_GU) {
                    wr = (row < 64) ? (r0 + row) : (n_ff + r0 + (row - 64));
                } else {
                    wr = min(r0 + row, w_rows - 1);
                }
                copy16_cg(sw + row * kWStride128 + wc * 16,
                          w + static_cast<size_t>(wr) * w_row + al_off + wc * 16);
            }
        } else {
            const size_t w_off = static_cast<size_t>(step) * 72u;
            for (int i = tid; i < kN128 * 9; i += kThreads128) {
                const int row = i / 9;
                const int byte = (i - row * 9) * 8;
                int wr;
                if constexpr (PAIRED_GU) {
                    wr = (row < 64) ? (r0 + row) : (n_ff + r0 + (row - 64));
                } else {
                    wr = min(r0 + row, w_rows - 1);
                }
                copy8(sw + row * kWStride128 + byte,
                      w + static_cast<size_t>(wr) * w_row + w_off + byte);
            }
        }
    };

    float acc[4][4][4] = {};
    for (int s = 0; s < STAGES - 1; ++s) {
        if (s < steps) load(s, s);
        cp_commit();
    }

    const int w_tok = warp >> 2;     // 0..1 (64 tokens each -> MT=4)
    const int warp_row = warp & 3;   // 0..3 (32 weight rows each -> NT=4)
    const int am = lane >> 3;
    const int a_r = (lane & 7) + ((am & 1) << 3);
    const int a_c16 = am >> 1;
    const int g_lane = lane >> 2;
    const int l_mod4 = lane & 3;

    for (int step = 0; step < steps; ++step) {
        cp_wait<STAGES - 2>();
        __syncthreads();
        if (step + STAGES - 1 < steps) load((step + STAGES - 1) % STAGES, step + STAGES - 1);
        cp_commit();
        const int st = step % STAGES;
        const uint8_t* sa_t0 = sm + st * kStageBytes128;
        const uint8_t* sa_t1 = sa_t0 + kATermCodes;
        const uint8_t* sa_sc = sa_t1 + kATermCodes;
        const int shift8 = USE_CP16_W ? ((step & 1) * 8) : 0;
        const uint8_t* sw = sa_sc + kAScalesBytes + shift8;

#pragma unroll
        for (int blk = 0; blk < 2; ++blk) {
            // Load B (weights) ONCE into registers and reuse across BOTH activation terms!
            uint32_t B0[4], B1[4], sb[4];
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const uint8_t* pw = sw + (warp_row * 32 + nt * 8 + g_lane) * kWStride128 + blk * 36;
                sb[nt] = ld32(pw);
                B0[nt] = ld32(pw + 4 + l_mod4 * 4);
                B1[nt] = ld32(pw + 20 + l_mod4 * 4);
            }
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                const uint8_t* at = (tm == 0) ? sa_t0 : sa_t1;
                const int sc_off = tm * 8 + blk * 4;
#pragma unroll
                for (int mt = 0; mt < 4; ++mt) {
                    uint32_t A[4];
                    ldsm4(A[0], A[1], A[2], A[3], at + sw_a(w_tok * 64 + mt * 16 + a_r, blk * 2 + a_c16));
                    const int sc_row = w_tok * 64 + mt * 16 + (l_mod4 & 1) * 8 + g_lane;
                    const uint32_t sa = ld32(sa_sc + sc_row * 16 + sc_off);
#pragma unroll
                    for (int nt = 0; nt < 4; ++nt) {
                        mma_fp4(acc[mt][nt], A, B0[nt], B1[nt], sa, sb[nt]);
                    }
                }
            }
        }
    }
    cp_wait<0>();
    __syncthreads();

    // Transpose accumulators through SMEM into [tok][col] for coalesced row stores / v4 scatters.
    float* out = reinterpret_cast<float*>(sm);
#pragma unroll
    for (int mt = 0; mt < 4; ++mt) {
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int r0_t = w_tok * 64 + mt * 16 + g_lane;
            const int c0_w = warp_row * 32 + nt * 8 + l_mod4 * 2;
            out[(r0_t + 0) * kOutStride128 + c0_w + 0] = acc[mt][nt][0];
            out[(r0_t + 0) * kOutStride128 + c0_w + 1] = acc[mt][nt][1];
            out[(r0_t + 8) * kOutStride128 + c0_w + 0] = acc[mt][nt][2];
            out[(r0_t + 8) * kOutStride128 + c0_w + 1] = acc[mt][nt][3];
        }
    }
    __syncthreads();
}
#endif

struct Flat128Args {
    const uint8_t* w;
    const int64_t* at;
    size_t w_row;
    int w_rows;
    int steps;
    const uint8_t* xq;
    size_t x_row;
    const float* gs;
    const int32_t* bounds;
    const int32_t* ids;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    float* dst;
    int64_t ld;
    bool vec;
};

struct Swiglu128Args {
    const uint8_t* w;
    const int64_t* at;
    size_t w_row;
    int n_ff;
    int steps;
    const uint8_t* xq;
    size_t x_row;
    const float* gs;
    const int32_t* bounds;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    float* dst;
    int64_t ld;
    float limit;
    float g_scale;
    float u_scale;
    const float* g_scales;
    const float* u_scales;
    bool vec;
};

struct Swiglu128Bf16Args {
    const uint8_t* w;
    const int64_t* at;
    size_t w_row;
    int n_ff;
    int steps;
    const uint8_t* xq;
    size_t x_row;
    const float* gs;
    const int32_t* bounds;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    uint16_t* dst;
    int64_t ld;
    float limit;
    float g_scale;
    float u_scale;
    const float* g_scales;
    const float* u_scales;
};

struct Scatter128Args {
    const uint8_t* w;
    const int64_t* at;
    size_t w_row;
    int w_rows;
    int steps;
    const uint8_t* xq;
    size_t x_row;
    const float* gs;
    const int32_t* bounds;
    const int32_t* row_tok;
    const float* row_w;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    float* dst;
    int64_t ld;
};

template <bool USE_CP16_W>
__global__ __launch_bounds__(kThreads128, 1) void mul_flat_128_kernel(const Flat128Args a) {
#ifdef STRATA_X2_SM120_FP4
    extern __shared__ __align__(16) uint8_t sm[];
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = static_cast<int>(td >> 16);
    const int ty = static_cast<int>(td & 0xFFFFu);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + ty * kM128;
    if (t0 >= b1) return;
    const int r0 = static_cast<int>(blockIdx.x) * kN128;
    const uint8_t* w = a.w + a.at[e];
    gemm_128x128_tile_to_smem<USE_CP16_W, kStages128, false>(sm, w, a.w_row, a.w_rows, a.steps, a.xq, a.x_row, a.from,
                                                             r0, t0, b1);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int cols = min(kN128, a.w_rows - r0);
    const float* out = reinterpret_cast<const float*>(sm);
    for (int tok = warp; tok < kM128 && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float g = a.gs[a.from ? a.from[r] : r];
        float* d = a.dst + static_cast<int64_t>(a.ids ? a.ids[r] : r) * a.ld + r0;
        const float* o = out + tok * kOutStride128;
        if (a.vec && cols == kN128) {
            const float4 v = reinterpret_cast<const float4*>(o)[lane];
            reinterpret_cast<float4*>(d)[lane] = make_float4(v.x * g, v.y * g, v.z * g, v.w * g);
        } else {
            for (int c = lane; c < cols; c += 32) d[c] = o[c] * g;
        }
    }
#else
    (void) a;
#endif
}

template <bool USE_CP16_W>
__global__ __launch_bounds__(kThreads128, 1) void mul_flat_swiglu_128_kernel(const Swiglu128Args a) {
#ifdef STRATA_X2_SM120_FP4
    extern __shared__ __align__(16) uint8_t sm[];
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = static_cast<int>(td >> 16);
    const int ty = static_cast<int>(td & 0xFFFFu);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + ty * kM128;
    if (t0 >= b1) return;
    const int r0 = static_cast<int>(blockIdx.x) * 64;
    const uint8_t* w = a.w + a.at[e];
    gemm_128x128_tile_to_smem<USE_CP16_W, kStages128, true>(sm, w, a.w_row, 2 * a.n_ff, a.steps, a.xq, a.x_row, a.from,
                                                            r0, t0, b1, a.n_ff);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const float g_sc = a.g_scales ? a.g_scales[e] : a.g_scale;
    const float u_sc = a.u_scales ? a.u_scales[e] : a.u_scale;
    const float* out = reinterpret_cast<const float*>(sm);
    for (int tok = warp; tok < kM128 && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float g = a.gs[a.from ? a.from[r] : r];
        const float* o = out + tok * kOutStride128;
        const float2 gv = reinterpret_cast<const float2*>(o)[lane];
        const float2 uv = reinterpret_cast<const float2*>(o + 64)[lane];
        const float h0 = swiglu_elem(gv.x * g, uv.x * g, g_sc, u_sc, a.limit);
        const float h1 = swiglu_elem(gv.y * g, uv.y * g, g_sc, u_sc, a.limit);
        float* d = a.dst + static_cast<int64_t>(r) * a.ld + r0;
        if (a.vec) {
            reinterpret_cast<float2*>(d)[lane] = make_float2(h0, h1);
        } else {
            d[2 * lane] = h0;
            d[2 * lane + 1] = h1;
        }
    }
#else
    (void) a;
#endif
}

template <bool USE_CP16_W>
__global__ __launch_bounds__(kThreads128, 1) void mul_flat_swiglu_128_bf16_kernel(const Swiglu128Bf16Args a) {
#ifdef STRATA_X2_SM120_FP4
    extern __shared__ __align__(16) uint8_t sm[];
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = static_cast<int>(td >> 16);
    const int ty = static_cast<int>(td & 0xFFFFu);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + ty * kM128;
    if (t0 >= b1) return;
    const int r0 = static_cast<int>(blockIdx.x) * 64;
    const uint8_t* w = a.w + a.at[e];
    gemm_128x128_tile_to_smem<USE_CP16_W, kStages128, true>(sm, w, a.w_row, 2 * a.n_ff, a.steps, a.xq, a.x_row, a.from,
                                                            r0, t0, b1, a.n_ff);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const float g_sc = a.g_scales ? a.g_scales[e] : a.g_scale;
    const float u_sc = a.u_scales ? a.u_scales[e] : a.u_scale;
    const float* out = reinterpret_cast<const float*>(sm);
    for (int tok = warp; tok < kM128 && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float g = a.gs[a.from ? a.from[r] : r];
        const float* o = out + tok * kOutStride128;
        const float2 gv = reinterpret_cast<const float2*>(o)[lane];
        const float2 uv = reinterpret_cast<const float2*>(o + 64)[lane];
        const float h0 = swiglu_elem_sfu(gv.x * g, uv.x * g, g_sc, u_sc, a.limit);
        const float h1 = swiglu_elem_sfu(gv.y * g, uv.y * g, g_sc, u_sc, a.limit);
        uint16_t* d = a.dst + static_cast<int64_t>(r) * a.ld + r0;
        reinterpret_cast<__nv_bfloat162*>(d)[lane] = __floats2bfloat162_rn(h0, h1);
    }
#else
    (void) a;
#endif
}

// L2-resident row_tile-major kStripW=1 grid: blockIdx.x = tile_idx, blockIdx.y = nb (128-col output strip).
template <bool USE_CP16_W, int STAGES>
__global__ __launch_bounds__(kThreads128, 1) void mul_scatter_flat_128_kernel(const Scatter128Args a) {
#ifdef STRATA_X2_SM120_FP4
    extern __shared__ __align__(16) uint8_t sm[];
    const int tile_idx = static_cast<int>(blockIdx.x);
    if (tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = static_cast<int>(td >> 16);
    const int ty = static_cast<int>(td & 0xFFFFu);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + ty * kM128;
    if (t0 >= b1) return;
    const int nb = static_cast<int>(blockIdx.y);
    const int r0 = nb * kN128;
    const uint8_t* w = a.w + a.at[e];
    gemm_128x128_tile_to_smem<USE_CP16_W, STAGES, false>(sm, w, a.w_row, a.w_rows, a.steps, a.xq, a.x_row, a.from, r0,
                                                         t0, b1);

    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int cols = min(kN128, a.w_rows - r0);
    const float* out = reinterpret_cast<const float*>(sm);
    for (int tok = warp; tok < kM128 && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float gw = a.gs[a.from ? a.from[r] : r] * a.row_w[r];
        float* d = a.dst + static_cast<int64_t>(a.row_tok[r]) * a.ld + r0;
        const float* o = out + tok * kOutStride128;
        if (cols == kN128 && (reinterpret_cast<uintptr_t>(d) & 15u) == 0u) {
            const float4 v = reinterpret_cast<const float4*>(o)[lane];
            red_relaxed_v4_f32(reinterpret_cast<float4*>(d) + lane,
                               make_float4(v.x * gw, v.y * gw, v.z * gw, v.w * gw));
        } else {
            for (int c = lane; c < cols; c += 32) atomicAdd(d + c, o[c] * gw);
        }
    }
#else
    (void) a;
#endif
}

std::atomic<int> g_sm120_override{-1};

}  // namespace

bool nvfp4_x2_sm120_built() {
#ifndef STRATA_X2_HAS_FP4
    return false;
#else
    static std::atomic<int> known[64];
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    if (known[dev].load() == 0) {
        const bool pending = cudaPeekAtLastError() != cudaSuccess;
        int major = 0;
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev);
        bool has = false;
        cudaFuncAttributes fa;
        if (major == 12 &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_128_kernel<false>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_128_kernel<true>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_swiglu_128_kernel<false>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_swiglu_128_kernel<true>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_swiglu_128_bf16_kernel<false>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_flat_swiglu_128_bf16_kernel<true>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_flat_128_kernel<false, kStages128>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_flat_128_kernel<true, kStages128>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_flat_128_kernel<false, kStages128_2>) == cudaSuccess &&
            cudaFuncGetAttributes(&fa, (const void*) mul_scatter_flat_128_kernel<true, kStages128_2>) == cudaSuccess) {
            int* d = nullptr;
            int h = 0;
            if (cudaMalloc(&d, sizeof(int)) == cudaSuccess) {
                sm120_probe_kernel<<<1, 1>>>(d);
                has = cudaMemcpy(&h, d, sizeof(int), cudaMemcpyDeviceToHost) == cudaSuccess && h == 1;
                cudaFree(d);
            }
            has = has &&
                  cudaFuncSetAttribute((const void*) mul_flat_128_kernel<false>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_128_kernel<true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_swiglu_128_kernel<false>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_swiglu_128_kernel<true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_swiglu_128_bf16_kernel<false>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_flat_swiglu_128_bf16_kernel<true>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_flat_128_kernel<false, kStages128>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_flat_128_kernel<true, kStages128>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_flat_128_kernel<false, kStages128_2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128_2) == cudaSuccess &&
                  cudaFuncSetAttribute((const void*) mul_scatter_flat_128_kernel<true, kStages128_2>,
                                       cudaFuncAttributeMaxDynamicSharedMemorySize, kSmemBytes128_2) == cudaSuccess;
        }
        if (!pending) cudaGetLastError();
        known[dev].store(has ? 2 : 1);
    }
    return known[dev].load() == 2;
#endif
}

bool nvfp4_x2_sm120_enabled() {
    const int ov = g_sm120_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0 && nvfp4_x2_sm120_built();
    return nvfp4_x2_sm120_built() && nvfp4_x2_built() && nvfp4_x2_fast_enabled() &&
           nvfp4_x2_scatter_strip_enabled() && cuda_detail::active_cuda_tier_defaults().nvfp4_x2_sm120;
}

void nvfp4_x2_sm120_set_override(int mode) { g_sm120_override.store(mode, std::memory_order_relaxed); }

void nvfp4_x2_sm120_quantize_f32(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                                 int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (!x || !xq || cols <= 0 || cols % kK128 != 0 || ld < cols || (reinterpret_cast<uintptr_t>(xq) & 15u) != 0u)
        throw std::runtime_error("nvfp4 x2 sm120 quantize_f32: invalid shape or alignment");
    constexpr int kRowsPerBlock = 8;
    const unsigned blocks = static_cast<unsigned>((rows + kRowsPerBlock - 1) / kRowsPerBlock);
    const bool aligned = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((ld & 3) == 0);
    if (aligned) {
        quantize_planar_f32_kernel<true><<<blocks, 32 * kRowsPerBlock, 0, static_cast<cudaStream_t>(stream)>>>(
            x, ids, static_cast<uint8_t*>(xq), static_cast<int>(cols), ld, rows);
    } else {
        quantize_planar_f32_kernel<false><<<blocks, 32 * kRowsPerBlock, 0, static_cast<cudaStream_t>(stream)>>>(
            x, ids, static_cast<uint8_t*>(xq), static_cast<int>(cols), ld, rows);
    }
    ck(cudaGetLastError(), "quantize_planar_f32");
}

void nvfp4_x2_sm120_quantize_bf16(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld,
                                  int64_t rows, void* stream) {
    if (rows <= 0) return;
    if (!x || !xq || cols <= 0 || cols % kK128 != 0 || ld < cols || (ld & 7) != 0 ||
        (reinterpret_cast<uintptr_t>(x) & 15u) != 0u || (reinterpret_cast<uintptr_t>(xq) & 15u) != 0u)
        throw std::runtime_error("nvfp4 x2 sm120 quantize_bf16: invalid shape or alignment");
    constexpr int kRowsPerBlock = 8;
    const unsigned blocks = static_cast<unsigned>((rows + kRowsPerBlock - 1) / kRowsPerBlock);
    quantize_planar_bf16_kernel<<<blocks, 32 * kRowsPerBlock, 0, static_cast<cudaStream_t>(stream)>>>(
        x, ids, static_cast<uint8_t*>(xq), static_cast<int>(cols), ld, rows);
    ck(cudaGetLastError(), "quantize_planar_bf16");
}

void nvfp4_x2_sm120_group_route(const int32_t* d_ids, const float* d_wts, const float* d_s_down,
                                int n_expert, int n_used, int n_tok,
                                int32_t* d_bounds, int32_t* d_offsets, int32_t* d_tok,
                                float* d_row_w, int32_t* d_ex, uint32_t* d_tiles,
                                int32_t* d_num_tiles, int max_tiles, void* stream) {
    if (n_expert < 1 || n_expert > 512)
        throw std::invalid_argument("nvfp4 x2 sm120 group_route: n_expert must be in [1, 512]");
    if (n_used <= 0 || n_tok < 0 || max_tiles < 0 || max_tiles > 65535)
        throw std::invalid_argument("nvfp4 x2 sm120 group_route: invalid n_used, n_tok, or max_tiles");
    const int64_t rr64 = static_cast<int64_t>(n_tok) * static_cast<int64_t>(n_used);
    if (rr64 > static_cast<int64_t>(INT_MAX) - 255)
        throw std::invalid_argument("nvfp4 x2 sm120 group_route: row count out of range");
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (n_tok == 0) {
        if (d_bounds) ck(cudaMemsetAsync(d_bounds, 0, static_cast<size_t>(n_expert + 1) * sizeof(int32_t), s), "zero bounds");
        if (d_num_tiles) ck(cudaMemsetAsync(d_num_tiles, 0, sizeof(int32_t), s), "zero ntiles");
        return;
    }
    if (!d_ids || !d_wts || !d_bounds || !d_offsets || !d_tok || !d_row_w || !d_tiles || !d_num_tiles || max_tiles <= 0)
        throw std::invalid_argument("nvfp4 x2 sm120 group_route: null buffer or non-positive max_tiles");
    const int rr = static_cast<int>(rr64);
    group_count_plan_128_kernel<<<1, 256, 0, s>>>(d_ids, n_expert, rr, d_bounds, d_offsets, d_tiles, d_num_tiles,
                                                  max_tiles);
    ck(cudaGetLastError(), "group_count_plan_128");
    const unsigned blocks = static_cast<unsigned>((static_cast<uint64_t>(rr) + 255u) / 256u);
    group_scatter_128_kernel<<<blocks, 256, 0, s>>>(d_ids, d_wts, d_s_down, n_expert, n_used, rr, d_offsets, d_tok,
                                                    d_row_w, d_ex);
    ck(cudaGetLastError(), "group_scatter_128");
}

void nvfp4_x2_sm120_mul_at_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                                const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                                const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                                const int32_t* from, bool at_aligned16) {
    if (max_tiles <= 0 || w_rows <= 0 || total_rows <= 0) return;
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst || w_cols <= 0 || w_cols % kK128 != 0 ||
        (reinterpret_cast<uintptr_t>(w) & 7u) != 0u || (reinterpret_cast<uintptr_t>(xq) & 15u) != 0u ||
        max_tiles > 65535 || ld_dst < w_rows)
        throw std::runtime_error("nvfp4 x2 sm120 flat: invalid arguments or alignment");
    const size_t w_row = static_cast<size_t>(w_cols / kBlock) * kBlockBytes;
    const int steps = static_cast<int>(w_cols / kK128);
    const bool use_cp16_w = at_aligned16 && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                            ((w_row & 15u) == 0u) && ((steps & 1) == 0);
    Flat128Args a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.w_row = w_row;
    a.w_rows = static_cast<int>(w_rows);
    a.steps = steps;
    a.xq = static_cast<const uint8_t*>(xq);
    a.x_row = row_bytes(w_cols);
    a.gs = row_scales(xq, total_rows, w_cols);
    a.bounds = bounds;
    a.ids = ids;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst = dst;
    a.ld = ld_dst;
    a.vec = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) && ((ld_dst & 3) == 0);
    const dim3 grid(static_cast<unsigned>((w_rows + kN128 - 1) / kN128), static_cast<unsigned>(max_tiles), 1);
    if (use_cp16_w) {
        mul_flat_128_kernel<true><<<grid, kThreads128, kSmemBytes128, static_cast<cudaStream_t>(stream)>>>(a);
    } else {
        mul_flat_128_kernel<false><<<grid, kThreads128, kSmemBytes128, static_cast<cudaStream_t>(stream)>>>(a);
    }
    ck(cudaGetLastError(), "mul_flat_128");
}

void nvfp4_x2_sm120_mul_at_flat_swiglu(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                                       const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles,
                                       int max_tiles, int64_t total_rows, float* dst, int64_t ld_dst, float limit,
                                       float g_scale, float u_scale, const float* g_scales, const float* u_scales,
                                       void* stream, const int32_t* from, bool at_aligned16) {
    if (max_tiles <= 0 || n_ff <= 0 || total_rows <= 0) return;
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst || n_ff % 64 != 0 || w_cols <= 0 ||
        w_cols % kK128 != 0 || (reinterpret_cast<uintptr_t>(w) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(xq) & 15u) != 0u || max_tiles > 65535 || ld_dst < n_ff)
        throw std::runtime_error("nvfp4 x2 sm120 flat swiglu: invalid arguments or alignment");
    const size_t w_row = static_cast<size_t>(w_cols / kBlock) * kBlockBytes;
    const int steps = static_cast<int>(w_cols / kK128);
    const bool use_cp16_w = at_aligned16 && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                            ((w_row & 15u) == 0u) && ((steps & 1) == 0);
    Swiglu128Args a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.w_row = w_row;
    a.n_ff = static_cast<int>(n_ff);
    a.steps = steps;
    a.xq = static_cast<const uint8_t*>(xq);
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
    a.vec = ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) && ((ld_dst & 1) == 0);
    const dim3 grid(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(max_tiles), 1);
    if (use_cp16_w) {
        mul_flat_swiglu_128_kernel<true><<<grid, kThreads128, kSmemBytes128, static_cast<cudaStream_t>(stream)>>>(a);
    } else {
        mul_flat_swiglu_128_kernel<false><<<grid, kThreads128, kSmemBytes128, static_cast<cudaStream_t>(stream)>>>(a);
    }
    ck(cudaGetLastError(), "mul_flat_swiglu_128");
}

void nvfp4_x2_sm120_mul_at_flat_swiglu_bf16(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols,
                                            const void* xq, const int32_t* bounds, const uint32_t* tiles,
                                            const int32_t* num_tiles, int max_tiles, int64_t total_rows,
                                            uint16_t* dst_bf16, int64_t ld_dst, float limit, float g_scale,
                                            float u_scale, const float* g_scales, const float* u_scales, void* stream,
                                            const int32_t* from, bool at_aligned16) {
    if (max_tiles <= 0 || n_ff <= 0 || total_rows <= 0) return;
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst_bf16 || n_ff % 64 != 0 || w_cols <= 0 ||
        w_cols % kK128 != 0 || (reinterpret_cast<uintptr_t>(w) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(xq) & 15u) != 0u || (reinterpret_cast<uintptr_t>(dst_bf16) & 15u) != 0u ||
        (ld_dst & 7) != 0 || max_tiles > 65535 || ld_dst < n_ff)
        throw std::runtime_error("nvfp4 x2 sm120 flat swiglu bf16: invalid arguments or alignment");
    const size_t w_row = static_cast<size_t>(w_cols / kBlock) * kBlockBytes;
    const int steps = static_cast<int>(w_cols / kK128);
    const bool use_cp16_w = at_aligned16 && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                            ((w_row & 15u) == 0u) && ((steps & 1) == 0);
    Swiglu128Bf16Args a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.w_row = w_row;
    a.n_ff = static_cast<int>(n_ff);
    a.steps = steps;
    a.xq = static_cast<const uint8_t*>(xq);
    a.x_row = row_bytes(w_cols);
    a.gs = row_scales(xq, total_rows, w_cols);
    a.bounds = bounds;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst = dst_bf16;
    a.ld = ld_dst;
    a.limit = limit;
    a.g_scale = g_scale;
    a.u_scale = u_scale;
    a.g_scales = g_scales;
    a.u_scales = u_scales;
    const dim3 grid(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(max_tiles), 1);
    if (use_cp16_w) {
        mul_flat_swiglu_128_bf16_kernel<true><<<grid, kThreads128, kSmemBytes128, static_cast<cudaStream_t>(stream)>>>(a);
    } else {
        mul_flat_swiglu_128_bf16_kernel<false><<<grid, kThreads128, kSmemBytes128, static_cast<cudaStream_t>(stream)>>>(a);
    }
    ck(cudaGetLastError(), "mul_flat_swiglu_128_bf16");
}

void nvfp4_x2_sm120_mul_at_scatter_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols,
                                        const void* xq, const int32_t* bounds, const uint32_t* tiles,
                                        const int32_t* num_tiles, int max_tiles, const int32_t* row_tok,
                                        const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                                        void* stream, const int32_t* from, bool at_aligned16) {
    if (max_tiles <= 0 || w_rows <= 0 || total_rows <= 0) return;
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !row_tok || !row_w || !dst || w_cols <= 0 ||
        w_cols % kK128 != 0 || (reinterpret_cast<uintptr_t>(w) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(xq) & 15u) != 0u || max_tiles > 65535 || ld_dst < w_rows)
        throw std::runtime_error("nvfp4 x2 sm120 scatter flat: invalid arguments or alignment");
    const size_t w_row = static_cast<size_t>(w_cols / kBlock) * kBlockBytes;
    const int steps = static_cast<int>(w_cols / kK128);
    const bool use_cp16_w = at_aligned16 && ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
                            ((w_row & 15u) == 0u) && ((steps & 1) == 0);
    const int n_blocks = static_cast<int>((w_rows + kN128 - 1) / kN128);
    if (n_blocks <= 0 || n_blocks > 65535)
        throw std::runtime_error("nvfp4 x2 sm120 scatter flat: w_rows out of gridDim.y range");
    Scatter128Args a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.w_row = w_row;
    a.w_rows = static_cast<int>(w_rows);
    a.steps = steps;
    a.xq = static_cast<const uint8_t*>(xq);
    a.x_row = row_bytes(w_cols);
    a.gs = row_scales(xq, total_rows, w_cols);
    a.bounds = bounds;
    a.row_tok = row_tok;
    a.row_w = row_w;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst = dst;
    a.ld = ld_dst;
    // Row_tile-major kStripW=1 grid: blockIdx.x = tile_idx, blockIdx.y = nb (8 MiB L2 working set per strip at 16K).
    // Short-K Down projections (steps <= 4, e.g. K=512) use STAGES=2 (67,584 B SMEM) to cut prologue/pipeline overhead.
    const dim3 grid(static_cast<unsigned>(max_tiles), static_cast<unsigned>(n_blocks), 1);
    const cudaStream_t s = static_cast<cudaStream_t>(stream);
    if (steps <= 4) {
        if (use_cp16_w) {
            mul_scatter_flat_128_kernel<true, kStages128_2><<<grid, kThreads128, kSmemBytes128_2, s>>>(a);
        } else {
            mul_scatter_flat_128_kernel<false, kStages128_2><<<grid, kThreads128, kSmemBytes128_2, s>>>(a);
        }
    } else {
        if (use_cp16_w) {
            mul_scatter_flat_128_kernel<true, kStages128><<<grid, kThreads128, kSmemBytes128, s>>>(a);
        } else {
            mul_scatter_flat_128_kernel<false, kStages128><<<grid, kThreads128, kSmemBytes128, s>>>(a);
        }
    }
    ck(cudaGetLastError(), "mul_scatter_flat_128");
}

}  // namespace strata::poly
