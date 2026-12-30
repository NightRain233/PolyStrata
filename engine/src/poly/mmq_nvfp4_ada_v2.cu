// src/poly/mmq_nvfp4_ada_v2.cu - Dedicated Ada Lovelace (sm_89) V4_128x64_16B_W1 (2-CTA/SM)
// native open-source block_nvfp4 (type 40) flattened-tile MoE prefill kernels.
//
// Builds ONLY on CUDA (registered under strata_poly_nvfp4_ada in strata_poly.cmake).
// Uses 16-byte cp.async.cg.shared.global for 4-block (K=256 = 144 B = 9 * 16 B) weight rows
// and 2-stage K=64 activation rows in 36,864 B static SMEM (<= 48 KiB -> 2 CTAs/SM without opt-in),
// flushing FP16 mma.sync.aligned.m16n8k16 accumulators to FP32 once per K=256 group.

#include "mmq_nvfp4_ada_v2.hpp"
#include "mmq_nvfp4_ada.hpp"
#include "nvfp4_ada_dev.cuh"

#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>

namespace strata::poly::nvfp4_ada_v2 {

namespace {

using namespace strata::poly::nvfp4_ada;
using namespace strata::poly::nvfp4_ada_dev;

constexpr int kCtaN = 128;
constexpr int kCtaM = 64;
constexpr int kWarpsN = 4;
constexpr int kWarpsM = 2;
constexpr int kThreads = kWarpsN * kWarpsM * 32;  // 256
constexpr int kWRow4Bytes = 144;                  // 4 * 36 B = 9 * 16 B (16B-aligned per row!)
constexpr int kXRowBytes = 144;                   // 64 * 2 B = 128 B + 16 B bank-conflict pad
constexpr int kWSmemBytes = kCtaN * kWRow4Bytes;  // 18,432 B (W_STAGES = 1)
constexpr int kXSmemBytes = 2 * kCtaM * kXRowBytes;  // 18,432 B (X_STAGES = 2)
constexpr int kSmemBytes = kWSmemBytes + kXSmemBytes;  // 36,864 B (<= 48 KiB -> 2 CTAs/SM)
constexpr int kOutStride = kCtaN + 4;             // 64 * 132 * 4 = 33,792 B <= 36,864 B

static_assert(kCtaM * kOutStride * static_cast<int>(sizeof(float)) <= kSmemBytes,
              "output transpose tile must fit inside main SMEM");

inline cudaStream_t to_stream(void* s) noexcept { return reinterpret_cast<cudaStream_t>(s); }

inline bool launch_ok() noexcept { return cudaGetLastError() == cudaSuccess; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// Core 2-CTA/SM 16B cp.async.cg tile compute into `smem_raw` as [CTA_M, CTA_N + 4] FP32.
// Caller MUST verify: k_cols >= 256, k_cols % 256 == 0, w_base % 16 == 0, x_f16 % 16 == 0.
template <bool PAIRED_GU>
__device__ __forceinline__ void ada_v2_tile_to_smem(uint8_t* __restrict__ smem_raw,
                                                    const uint8_t* __restrict__ w_base, int w_rows, int k_cols,
                                                    const __half* __restrict__ x_f16, const int32_t* __restrict__ from,
                                                    int r0, int t0, int b1, int n_ff_pair = 0) {
    constexpr int WM_N = kCtaN / kWarpsN;  // 32
    constexpr int WN_M = kCtaM / kWarpsM;  // 32
    constexpr int W_TILES = WM_N / 16;     // 2
    constexpr int M_TILES = WN_M / 8;      // 4

    uint8_t* const smem_w = smem_raw;
    uint8_t* const smem_x = smem_raw + kWSmemBytes;

    __shared__ int32_t s_xr[kCtaM];
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;
    const int warp_n = warp % kWarpsN, warp_m = warp / kWarpsN;
    const int g = lane >> 2, t = lane & 3;

    if (tid < kCtaM) {
        const int r = t0 + tid;
        s_xr[tid] = (r < b1) ? (from ? from[r] : r) : -1;
    }
    __syncthreads();

    const int n_steps = k_cols >> 6;         // multiple of 4
    const size_t w_row_bytes = static_cast<size_t>(n_steps) * kBlockBytes;  // multiple of 144 B (16 B)

    auto issue_w4 = [&](int g4) {
        // 128 rows * 9 uint4/row = 1,152 16B transfers across 256 threads (~4.5/thread).
        constexpr int kVecsPerRow = kWRow4Bytes / 16;  // 9
        constexpr int kTotalVecs = kCtaN * kVecsPerRow;  // 1,152
        const size_t k_byte_off = static_cast<size_t>(g4) * kBlockBytes;
#pragma unroll
        for (int idx = tid; idx < kTotalVecs; idx += kThreads) {
            const int row_l = idx / kVecsPerRow;
            const int j = idx - row_l * kVecsPerRow;
            uint8_t* dst_w = smem_w + row_l * kWRow4Bytes + j * 16;
            const int r = PAIRED_GU ? ((row_l < 64) ? (r0 + row_l) : (n_ff_pair + r0 + (row_l - 64))) : (r0 + row_l);
            if (PAIRED_GU || r < w_rows) {
                const uint8_t* src_w = w_base + static_cast<size_t>(r) * w_row_bytes + k_byte_off + j * 16;
                cp_async_cg_16(smem_u32(dst_w), src_w);
            } else {
                *reinterpret_cast<uint4*>(dst_w) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    auto issue_x1 = [&](int x_st, int step) {
        // 64 rows * 8 uint4/row = 512 16B transfers across 256 threads (2/thread).
        constexpr int kVecsPerRow = 8;
        constexpr int kTotalVecs = kCtaM * kVecsPerRow;  // 512
        uint8_t* base_x = smem_x + x_st * (kCtaM * kXRowBytes);
        const size_t k_h_off = static_cast<size_t>(step) * 64u;
#pragma unroll
        for (int idx = tid; idx < kTotalVecs; idx += kThreads) {
            const int m = idx >> 3;
            const int j = idx & 7;
            uint8_t* dst_x = base_x + m * kXRowBytes + j * 16;
            const int xr = s_xr[m];
            if (xr >= 0) {
                const __half* src_x = x_f16 + static_cast<size_t>(xr) * static_cast<size_t>(k_cols) + k_h_off + j * 8;
                cp_async_cg_16(smem_u32(dst_x), src_x);
            } else {
                *reinterpret_cast<uint4*>(dst_x) = make_uint4(0u, 0u, 0u, 0u);
            }
        }
    };

    float facc[W_TILES][M_TILES][4];
    uint32_t hacc[W_TILES][M_TILES][2];
#pragma unroll
    for (int wm = 0; wm < W_TILES; ++wm) {
#pragma unroll
        for (int wn = 0; wn < M_TILES; ++wn) {
            facc[wm][wn][0] = facc[wm][wn][1] = facc[wm][wn][2] = facc[wm][wn][3] = 0.0f;
            hacc[wm][wn][0] = hacc[wm][wn][1] = 0u;
        }
    }

    // Prime X stage 0 (step = 0); committed with the first W4 group below.
    issue_x1(0, 0);

    for (int g4 = 0; g4 < n_steps; g4 += 4) {
        issue_w4(g4);
        cp_async_commit();
        cp_async_wait<0>();
        __syncthreads();

#pragma unroll
        for (int sb4 = 0; sb4 < 4; ++sb4) {
            const int step = g4 + sb4;
            const int cur_x = sb4 & 1;
            const int nxt_x = cur_x ^ 1;

            // Overlap next X stage (step + 1) with current 4-subblock MMA compute.
            if (sb4 < 3) {
                issue_x1(nxt_x, step + 1);
                cp_async_commit();
                cp_async_wait<1>();
            } else if (step + 1 < n_steps) {
                issue_x1(0, step + 1);
                cp_async_commit();
            }

            const uint8_t* s_x = smem_x + cur_x * (kCtaM * kXRowBytes);

            const half2 kPreScaleH2 = __float2half2_rn(kWeightPreScale);
            half2 da01[W_TILES], da23[W_TILES], db01[W_TILES], db23[W_TILES];
#pragma unroll
            for (int wm = 0; wm < W_TILES; ++wm) {
                const int r_a = warp_n * WM_N + wm * 16 + g, r_b = r_a + 8;
                const uint32_t w_da =
                    *reinterpret_cast<const uint32_t*>(smem_w + r_a * kWRow4Bytes + sb4 * kBlockBytes);
                const uint32_t w_db =
                    *reinterpret_cast<const uint32_t*>(smem_w + r_b * kWRow4Bytes + sb4 * kBlockBytes);
                da01[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(w_da), static_cast<uint8_t>(w_da >> 8),
                                                   kPreScaleH2);
                da23[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(w_da >> 16), static_cast<uint8_t>(w_da >> 24),
                                                   kPreScaleH2);
                db01[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(w_db), static_cast<uint8_t>(w_db >> 8),
                                                   kPreScaleH2);
                db23[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(w_db >> 16), static_cast<uint8_t>(w_db >> 24),
                                                   kPreScaleH2);
            }

#pragma unroll
            for (int sb = 0; sb < 4; ++sb) {
                uint32_t a_frag[W_TILES][4];
#pragma unroll
                for (int wm = 0; wm < W_TILES; ++wm) {
                    const int r_a = warp_n * WM_N + wm * 16 + g, r_b = r_a + 8;
                    const uint16_t b2_a = *reinterpret_cast<const uint16_t*>(
                        smem_w + r_a * kWRow4Bytes + sb4 * kBlockBytes + 4 + 8 * sb + 2 * t);
                    const uint16_t b2_b = *reinterpret_cast<const uint16_t*>(
                        smem_w + r_b * kWRow4Bytes + sb4 * kBlockBytes + 4 + 8 * sb + 2 * t);
                    half2 hlo_a, hhi_a, hlo_b, hhi_b;
                    e2m1_b2_to_h2x2(b2_a, hlo_a, hhi_a);
                    e2m1_b2_to_h2x2(b2_b, hlo_b, hhi_b);
                    const half2 sa = (sb == 0) ? __low2half2(da01[wm]) : (sb == 1) ? __high2half2(da01[wm])
                                   : (sb == 2) ? __low2half2(da23[wm]) : __high2half2(da23[wm]);
                    const half2 sb_s = (sb == 0) ? __low2half2(db01[wm]) : (sb == 1) ? __high2half2(db01[wm])
                                     : (sb == 2) ? __low2half2(db23[wm]) : __high2half2(db23[wm]);
                    a_frag[wm][0] = h2_as_u32(__hmul2(hlo_a, sa));
                    a_frag[wm][1] = h2_as_u32(__hmul2(hlo_b, sb_s));
                    a_frag[wm][2] = h2_as_u32(__hmul2(hhi_a, sa));
                    a_frag[wm][3] = h2_as_u32(__hmul2(hhi_b, sb_s));
                }
#pragma unroll
                for (int wn = 0; wn < M_TILES; ++wn) {
                    const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                        s_x + (warp_m * WN_M + wn * 8 + g) * kXRowBytes + sb * 32);
                    const uint32_t b0 = xp[t], b1_v = xp[4 + t];
#pragma unroll
                    for (int wm = 0; wm < W_TILES; ++wm) {
                        mma_f16_f16_16x8x16(hacc[wm][wn], a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3],
                                            b0, b1_v);
                    }
                }
            }

            if (sb4 < 3) {
                cp_async_wait<0>();
                __syncthreads();
            }
        }

        // K_flush = 256: worst-case 256 * (448 * 6 / 16) * 1.0 = 43,008 < 65,504 -> provably zero FP16 overflow.
#pragma unroll
        for (int wm = 0; wm < W_TILES; ++wm) {
#pragma unroll
            for (int wn = 0; wn < M_TILES; ++wn) {
                const float2 f0 = __half22float2(u32_as_h2(hacc[wm][wn][0]));
                const float2 f1 = __half22float2(u32_as_h2(hacc[wm][wn][1]));
                facc[wm][wn][0] += f0.x;
                facc[wm][wn][1] += f0.y;
                facc[wm][wn][2] += f1.x;
                facc[wm][wn][3] += f1.y;
                hacc[wm][wn][0] = hacc[wm][wn][1] = 0u;
            }
        }
        __syncthreads();
    }

    float* out = reinterpret_cast<float*>(smem_raw);
    const int wr0 = warp_n * WM_N, wt0 = warp_m * WN_M;
#pragma unroll
    for (int wm = 0; wm < W_TILES; ++wm) {
#pragma unroll
        for (int wn = 0; wn < M_TILES; ++wn) {
            const int m0 = wt0 + wn * 8 + 2 * t, n0 = wr0 + wm * 16 + g;
            out[(m0 + 0) * kOutStride + (n0 + 0)] = facc[wm][wn][0];
            out[(m0 + 1) * kOutStride + (n0 + 0)] = facc[wm][wn][1];
            out[(m0 + 0) * kOutStride + (n0 + 8)] = facc[wm][wn][2];
            out[(m0 + 1) * kOutStride + (n0 + 8)] = facc[wm][wn][3];
        }
    }
    __syncthreads();
}

#endif  // __CUDA_ARCH__ >= 800

struct AdaV2MoEArgs {
    const uint8_t* w;
    const int64_t* at;
    size_t stride = 0;
    int w_rows;
    int k_cols;
    const __half* x_f16;
    const float* back;
    const int32_t* bounds;
    const int32_t* ids;
    const float* row_w;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    float* dst;
    int64_t ld_dst;
    bool vec4;
};

struct AdaV2SwigluArgs {
    const uint8_t* w;
    const int64_t* at;
    int n_ff;
    int k_cols;
    const __half* x_f16;
    const float* back;
    const int32_t* bounds;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    float* dst;
    int64_t ld_dst;
    float limit;
    float g_scale;
    float u_scale;
    const float* g_scales;
    const float* u_scales;
    bool vec2;
};

template <bool FLAT, bool SCATTER>
__global__ void __launch_bounds__(kThreads, 2)
ada_v2_moe_kernel(const AdaV2MoEArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t smem[kSmemBytes];
    int e, b0, b1, t0;
    if constexpr (FLAT) {
        const int tile_idx = static_cast<int>(blockIdx.y);
        if (tile_idx >= *a.num_tiles) return;
        const uint32_t td = a.tiles[tile_idx];
        e = static_cast<int>(td >> 16);
        b0 = a.bounds[e];
        b1 = a.bounds[e + 1];
        t0 = b0 + static_cast<int>(td & 0xFFFFu) * kCtaM;
    } else {
        e = static_cast<int>(blockIdx.z);
        b0 = a.bounds[e];
        b1 = a.bounds[e + 1];
        t0 = b0 + static_cast<int>(blockIdx.y) * kCtaM;
    }
    if (t0 >= b1) return;
    const int r0 = static_cast<int>(blockIdx.x) * kCtaN;
    if (r0 >= a.w_rows) return;

    const uint8_t* const w_e = a.at ? (a.w + a.at[e]) : (a.w + static_cast<size_t>(e) * a.stride);
    ada_v2_tile_to_smem<false>(smem, w_e, a.w_rows, a.k_cols, a.x_f16, a.from, r0, t0, b1);

    const float* out = reinterpret_cast<const float*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int cols = min(kCtaN, a.w_rows - r0);
    for (int tok = warp; tok < kCtaM && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float b_sc = a.back[a.from ? a.from[r] : r];
        const float* o = out + tok * kOutStride;
        if constexpr (SCATTER) {
            const float sc = b_sc * (kWeightInvPreScale * a.row_w[r]);
            float* d = a.dst + static_cast<int64_t>(a.ids[r]) * a.ld_dst + r0;
            for (int c = lane; c < cols; c += 32) atomicAdd(d + c, o[c] * sc);
        } else {
            const float sc = b_sc * kWeightInvPreScale;
            float* d = a.dst + static_cast<int64_t>(a.ids ? a.ids[r] : r) * a.ld_dst + r0;
            if (a.vec4 && cols == kCtaN) {
                const float4 v = reinterpret_cast<const float4*>(o)[lane];
                reinterpret_cast<float4*>(d)[lane] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
            } else {
                for (int c = lane; c < cols; c += 32) d[c] = o[c] * sc;
            }
        }
    }
#else
    (void) a;
#endif
}

__global__ void __launch_bounds__(kThreads, 2)
ada_v2_mul_flat_swiglu_kernel(const AdaV2SwigluArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t smem[kSmemBytes];
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = static_cast<int>(td >> 16);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + static_cast<int>(td & 0xFFFFu) * kCtaM;
    if (t0 >= b1) return;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    ada_v2_tile_to_smem<true>(smem, a.w + a.at[e], 2 * a.n_ff, a.k_cols, a.x_f16, a.from, r0, t0, b1, a.n_ff);

    const float* out = reinterpret_cast<const float*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const float g_sc = a.g_scales ? a.g_scales[e] : a.g_scale;
    const float u_sc = a.u_scales ? a.u_scales[e] : a.u_scale;
    for (int tok = warp; tok < kCtaM && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float sc = a.back[a.from ? a.from[r] : r] * kWeightInvPreScale;
        const float* o = out + tok * kOutStride;
        const float2 gv = reinterpret_cast<const float2*>(o)[lane];
        const float2 uv = reinterpret_cast<const float2*>(o + 64)[lane];
        const float h0 = swiglu_elem_ada(gv.x * sc, uv.x * sc, g_sc, u_sc, a.limit);
        const float h1 = swiglu_elem_ada(gv.y * sc, uv.y * sc, g_sc, u_sc, a.limit);
        float* d = a.dst + static_cast<int64_t>(r) * a.ld_dst + r0;
        if (a.vec2) {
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

template <bool SCATTER>
bool launch_v2_moe(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                   const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                   const int32_t* ids, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                   void* stream, const int32_t* from) {
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst ||
        !nvfp4_ada_v2_eligible(w_cols, reinterpret_cast<uintptr_t>(w), reinterpret_cast<uintptr_t>(xq), true) ||
        w_cols > INT_MAX || w_rows > INT_MAX || (w_rows > 0 && ld_dst < w_rows) || max_tiles < 0 ||
        max_tiles > 65535) {
        return false;
    }
    if constexpr (SCATTER) {
        if (!ids || !row_w) return false;
    }
    if (max_tiles == 0 || total_rows <= 0 || w_rows <= 0) return true;
    AdaV2MoEArgs a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.w_rows = static_cast<int>(w_rows);
    a.k_cols = static_cast<int>(w_cols);
    a.x_f16 = static_cast<const __half*>(xq);
    a.back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(xq) + halves_bytes(total_rows, w_cols));
    a.bounds = bounds;
    a.ids = ids;
    a.row_w = row_w;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst = dst;
    a.ld_dst = ld_dst;
    a.vec4 = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) && ((ld_dst & 3) == 0);
    const dim3 grid(static_cast<unsigned>((w_rows + kCtaN - 1) / kCtaN), static_cast<unsigned>(max_tiles), 1);
    ada_v2_moe_kernel<true, SCATTER><<<grid, kThreads, 0, to_stream(stream)>>>(a);
    return launch_ok();
}

template <bool SCATTER>
bool launch_v2_moe_grouped(const void* w, const int64_t* at, size_t stride, int64_t w_rows, int64_t w_cols, int n,
                           const void* xq, const int32_t* bounds, const int32_t* ids, const float* row_w,
                           int64_t total_rows, int64_t most, float* dst, int64_t ld_dst, void* stream,
                           const int32_t* from, bool at_aligned16) {
    static_assert(kCtaM == 64 && kCtaN == 128, "CTA tile dimensions must match nvfp4_ada_v2_grouped_eligible limits");
    if (!nvfp4_ada_v2_grouped_eligible(w, at, stride, w_rows, w_cols, n, xq, bounds, ids, row_w, most, dst, ld_dst,
                                       at_aligned16, SCATTER)) {
        return false;
    }
    if (n == 0 || most == 0 || total_rows <= 0 || w_rows == 0) return true;
    if (most > static_cast<int64_t>(65535) * kCtaM || w_rows > static_cast<int64_t>(65535) * kCtaN) return false;
    const int64_t m_tiles = (most + kCtaM - 1) / kCtaM;
    const int64_t n_tiles = (w_rows + kCtaN - 1) / kCtaN;
    if (m_tiles > 65535 || n_tiles > 65535) return false;
    AdaV2MoEArgs a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.stride = stride;
    a.w_rows = static_cast<int>(w_rows);
    a.k_cols = static_cast<int>(w_cols);
    a.x_f16 = static_cast<const __half*>(xq);
    a.back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(xq) + halves_bytes(total_rows, w_cols));
    a.bounds = bounds;
    a.ids = ids;
    a.row_w = row_w;
    a.from = from;
    a.dst = dst;
    a.ld_dst = ld_dst;
    a.vec4 = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) && ((ld_dst & 3) == 0);
    const dim3 grid(static_cast<unsigned>(n_tiles), static_cast<unsigned>(m_tiles), static_cast<unsigned>(n));
    ada_v2_moe_kernel<false, SCATTER><<<grid, kThreads, 0, to_stream(stream)>>>(a);
    return launch_ok();
}

}  // namespace

bool mul_v2(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq, const int32_t* bounds,
            const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream,
            const int32_t* from) {
    return launch_v2_moe_grouped<false>(w, nullptr, stride, w_rows, w_cols, n, xq, bounds, ids, nullptr, total_rows,
                                        max_rows, dst, ld_dst, stream, from, false);
}

bool mul_at_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
               const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
               int64_t ld_dst, void* stream, const int32_t* from) {
    if (!at) return false;
    return launch_v2_moe_grouped<false>(w, at, 0, w_rows, w_cols, n, xq, bounds, ids, nullptr, total_rows, max_rows,
                                        dst, ld_dst, stream, from, true);
}

bool mul_scatter_v2(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                    const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                    int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from) {
    return launch_v2_moe_grouped<true>(w, nullptr, stride, w_rows, w_cols, n, xq, bounds, row_tok, row_w, total_rows,
                                       max_rows, dst, ld_dst, stream, from, false);
}

bool mul_at_scatter_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                       const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                       int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from) {
    if (!at) return false;
    return launch_v2_moe_grouped<true>(w, at, 0, w_rows, w_cols, n, xq, bounds, row_tok, row_w, total_rows, max_rows,
                                       dst, ld_dst, stream, from, true);
}

bool mul_at_flat_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                    const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                    const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                    const int32_t* from) {
    return launch_v2_moe<false>(w, at, w_rows, w_cols, xq, bounds, tiles, num_tiles, max_tiles, ids, nullptr,
                                total_rows, dst, ld_dst, stream, from);
}

bool mul_at_flat_swiglu_v2(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                           const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                           int64_t total_rows, float* dst, int64_t ld_dst, float limit, float g_scale, float u_scale,
                           const float* g_scales, const float* u_scales, void* stream, const int32_t* from) {
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst || n_ff <= 0 || (n_ff % 64) != 0 ||
        !nvfp4_ada_v2_eligible(w_cols, reinterpret_cast<uintptr_t>(w), reinterpret_cast<uintptr_t>(xq), true) ||
        w_cols > INT_MAX || n_ff > INT_MAX / 2 || ld_dst < n_ff || max_tiles < 0 || max_tiles > 65535) {
        return false;
    }
    if (max_tiles == 0 || total_rows <= 0) return true;
    AdaV2SwigluArgs a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.n_ff = static_cast<int>(n_ff);
    a.k_cols = static_cast<int>(w_cols);
    a.x_f16 = static_cast<const __half*>(xq);
    a.back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(xq) + halves_bytes(total_rows, w_cols));
    a.bounds = bounds;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst = dst;
    a.ld_dst = ld_dst;
    a.limit = limit;
    a.g_scale = g_scale;
    a.u_scale = u_scale;
    a.g_scales = g_scales;
    a.u_scales = u_scales;
    a.vec2 = ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) && ((ld_dst & 1) == 0);
    const dim3 grid(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(max_tiles), 1);
    ada_v2_mul_flat_swiglu_kernel<<<grid, kThreads, 0, to_stream(stream)>>>(a);
    return launch_ok();
}

bool mul_at_scatter_flat_v2(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                            const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                            const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                            void* stream, const int32_t* from) {
    return launch_v2_moe<true>(w, at, w_rows, w_cols, xq, bounds, tiles, num_tiles, max_tiles, row_tok, row_w,
                               total_rows, dst, ld_dst, stream, from);
}

}  // namespace strata::poly::nvfp4_ada_v2
