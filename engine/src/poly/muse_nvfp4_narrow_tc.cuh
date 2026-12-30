// src/poly/muse_nvfp4_narrow_tc.cuh - Native Blackwell sm_120a narrow-M (M <= 16)
// NVFP4 Tensor Core GEMM (mma.block_scale.m16n8k64) for Muse-Glimmer & DFlash-2.
//
// Operates directly on the persistent cuBLASLt-native weight arena (adjacent-nibble E2M1 +
// 128x4-swizzled UE4M3 scales) with zero weight repack, zero extra VRAM, 0 B stack/local
// spills, direct M_real strided output (eliminating d_y_pad + copy_rows_2d for M < 16),
// and 100% CUDA Graph capture/replay safety via device pointer d_alpha.
#pragma once

#include <cuda_runtime.h>

#include <cstddef>
#include <cstdint>

namespace strata::poly::muse_nvfp4_narrow_tc {
namespace detail {

__device__ __forceinline__ size_t swizzle_sf_off(int row, int kb, int k_sc_pad16) noexcept {
    const size_t tile_r = static_cast<size_t>(row >> 7);
    const size_t tile_k = static_cast<size_t>(kb >> 2);
    const size_t r_mod32 = static_cast<size_t>(row & 31);
    const size_t r_blk32 = static_cast<size_t>((row >> 5) & 3);
    const size_t k_in4 = static_cast<size_t>(kb & 3);
    const size_t k_tiles = static_cast<size_t>(k_sc_pad16 >> 2);
    return ((tile_r * k_tiles + tile_k) << 9) + (r_mod32 << 4) + (r_blk32 << 2) + k_in4;
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float& d0, float& d1, float& d2, float& d3,
    uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
    uint32_t b0, uint32_t b1,
    uint32_t sfa, uint32_t sfb) noexcept {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

__device__ __forceinline__ uint4 ld_cs_u4(const void* p) noexcept {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

__device__ __forceinline__ uint4 ld_nc_u4(const void* p) noexcept {
    uint4 r;
    asm volatile("ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(p));
    return r;
}

// In-register 4x4 matrix transpose across 4-thread quad (tig in 0..3):
// Input: lane r holds row r = (v.x, v.y, v.z, v.w) = 16 contiguous bytes of E2M1.
// Output: lane c gets column c = (M[0][c], M[1][c], M[2][c], M[3][c]) for 2 consecutive k64 MMA steps.
__device__ __forceinline__ void quad_transpose_4x4(uint4 v, int tig,
                                                   uint32_t& o0, uint32_t& o1,
                                                   uint32_t& o2, uint32_t& o3) noexcept {
    const bool odd = (tig & 1) != 0;
    const uint32_t r1_a = __shfl_xor_sync(0xffffffffu, odd ? v.x : v.y, 1);
    const uint32_t r1_b = __shfl_xor_sync(0xffffffffu, odd ? v.z : v.w, 1);
    const uint32_t t0 = odd ? r1_a : v.x;
    const uint32_t t1 = odd ? v.y : r1_a;
    const uint32_t t2 = odd ? r1_b : v.z;
    const uint32_t t3 = odd ? v.w : r1_b;
    const bool hi2 = (tig & 2) != 0;
    const uint32_t r2_a = __shfl_xor_sync(0xffffffffu, hi2 ? t0 : t2, 2);
    const uint32_t r2_b = __shfl_xor_sync(0xffffffffu, hi2 ? t1 : t3, 2);
    o0 = hi2 ? r2_a : t0;
    o1 = hi2 ? r2_b : t1;
    o2 = hi2 ? t2 : r2_a;
    o3 = hi2 ? t3 : r2_b;
}

#endif  // __CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FEAT_SM121_ALL

template <int M_TILES8, int BN_WARPS, int K_WARPS>
__global__ void __launch_bounds__(BN_WARPS * K_WARPS * 32)
nvfp4_narrow_tc_m_kernel(const uint8_t* __restrict__ w_fp4,
                         const uint8_t* __restrict__ w_sf,
                         const uint8_t* __restrict__ x_fp4,
                         const uint8_t* __restrict__ x_sf,
                         float* __restrict__ y,
                         const float* __restrict__ d_alpha,
                         int M_real,
                         int N,
                         int K,
                         int k_sc_pad16,
                         int y_ldc) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    static_assert(M_TILES8 == 1 || M_TILES8 == 2,
                  "nvfp4_narrow_tc_m_kernel supports M <= 16 (M_TILES8 in {1, 2})");
    constexpr int BN = BN_WARPS * 16;
    constexpr int M_CAP = M_TILES8 * 8;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int gid = lane >> 2;
    const int tig = lane & 3;
    const int nw = warp % BN_WARPS;
    const int kw = warp / BN_WARPS;
    if (static_cast<int>(blockIdx.x) * BN >= N) return;

    const int n_base = static_cast<int>(blockIdx.x) * BN + nw * 16;
    const int k_blocks128 = K >> 7;
    const size_t w_stride = static_cast<size_t>(K >> 1);

    float acc[M_TILES8][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES8; ++mt) {
        acc[mt][0] = 0.0f;
        acc[mt][1] = 0.0f;
        acc[mt][2] = 0.0f;
        acc[mt][3] = 0.0f;
    }

    int kb = kw;
    if (n_base < N && kb < k_blocks128) {
        constexpr size_t kStepFp4 = static_cast<size_t>(K_WARPS) << 6;
        constexpr size_t kStepSf = static_cast<size_t>(K_WARPS) << 10;
        const size_t k_byte0 = static_cast<size_t>(kb) << 6;
        const size_t tk0 = static_cast<size_t>(kb) << 10;
        const uint8_t* w0_p =
            w_fp4 + static_cast<size_t>(n_base + gid) * w_stride + static_cast<size_t>(tig) * 16u + k_byte0;
        const uint8_t* w1_p =
            w_fp4 + static_cast<size_t>(n_base + gid + 8) * w_stride + static_cast<size_t>(tig) * 16u + k_byte0;
        const uint8_t* w_sf_p =
            w_sf + swizzle_sf_off((tig & 1) ? (n_base + gid + 8) : (n_base + gid), 0, k_sc_pad16) + tk0;

        const uint8_t* x_p = x_fp4 + static_cast<size_t>(gid) * w_stride + static_cast<size_t>(tig) * 16u + k_byte0;
        const size_t x_row_step8 = w_stride << 3;
        // M_real <= 16 < 32 => tile_r == 0 and r_blk32 == 0 in 128x4 swizzle:
        // row (gid + 8*mt) has constant byte offset (gid << 4) + (mt * 128).
        const uint8_t* x_sf_p = x_sf + (static_cast<size_t>(gid) << 4) + tk0;

        uint4 w0_cur = ld_cs_u4(w0_p);
        uint4 w1_cur = ld_cs_u4(w1_p);
        uint32_t sfa0_cur = *reinterpret_cast<const uint32_t*>(w_sf_p);
        uint32_t sfa1_cur = *reinterpret_cast<const uint32_t*>(w_sf_p + 512u);

        for (; kb < k_blocks128; kb += K_WARPS) {
            const int kb_next = kb + K_WARPS;
            uint4 w0_nxt{};
            uint4 w1_nxt{};
            uint32_t sfa0_nxt = 0u;
            uint32_t sfa1_nxt = 0u;
            if (kb_next < k_blocks128) {
                w0_nxt = ld_cs_u4(w0_p + kStepFp4);
                w1_nxt = ld_cs_u4(w1_p + kStepFp4);
                sfa0_nxt = *reinterpret_cast<const uint32_t*>(w_sf_p + kStepSf);
                sfa1_nxt = *reinterpret_cast<const uint32_t*>(w_sf_p + kStepSf + 512u);
            }

            // Issue all X and X-scale loads up front so L1/L2 latency overlaps with W quad-transpose.
            uint4 x_u4[M_TILES8];
            uint32_t sfb0[M_TILES8];
            uint32_t sfb1[M_TILES8];
#pragma unroll
            for (int mt = 0; mt < M_TILES8; ++mt) {
                const size_t sf_d = static_cast<size_t>(mt) * 128u;
                x_u4[mt] = ld_nc_u4(x_p + static_cast<size_t>(mt) * x_row_step8);
                sfb0[mt] = *reinterpret_cast<const uint32_t*>(x_sf_p + sf_d);
                sfb1[mt] = *reinterpret_cast<const uint32_t*>(x_sf_p + sf_d + 512u);
            }

            uint32_t a0_0, a2_0, a0_1, a2_1;
            uint32_t a1_0, a3_0, a1_1, a3_1;
            quad_transpose_4x4(w0_cur, tig, a0_0, a2_0, a0_1, a2_1);
            quad_transpose_4x4(w1_cur, tig, a1_0, a3_0, a1_1, a3_1);

#pragma unroll
            for (int mt = 0; mt < M_TILES8; ++mt) {
                uint32_t b0_0, b1_0, b0_1, b1_1;
                quad_transpose_4x4(x_u4[mt], tig, b0_0, b1_0, b0_1, b1_1);
                mma_nvfp4_m16n8k64(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                   a0_0, a1_0, a2_0, a3_0, b0_0, b1_0, sfa0_cur, sfb0[mt]);
                mma_nvfp4_m16n8k64(acc[mt][0], acc[mt][1], acc[mt][2], acc[mt][3],
                                   a0_1, a1_1, a2_1, a3_1, b0_1, b1_1, sfa1_cur, sfb1[mt]);
            }

            w0_cur = w0_nxt;
            w1_cur = w1_nxt;
            sfa0_cur = sfa0_nxt;
            sfa1_cur = sfa1_nxt;
            w0_p += kStepFp4;
            w1_p += kStepFp4;
            w_sf_p += kStepSf;
            x_p += kStepFp4;
            x_sf_p += kStepSf;
        }
    }

    __shared__ float sm_red[K_WARPS][BN][M_CAP];
#pragma unroll
    for (int mt = 0; mt < M_TILES8; ++mt) {
        sm_red[kw][nw * 16 + gid][mt * 8 + 2 * tig + 0] = acc[mt][0];
        sm_red[kw][nw * 16 + gid][mt * 8 + 2 * tig + 1] = acc[mt][1];
        sm_red[kw][nw * 16 + gid + 8][mt * 8 + 2 * tig + 0] = acc[mt][2];
        sm_red[kw][nw * 16 + gid + 8][mt * 8 + 2 * tig + 1] = acc[mt][3];
    }
    __syncthreads();

    const float alpha = *d_alpha;
    constexpr int NT = BN_WARPS * K_WARPS * 32;
    for (int idx = tid; idx < BN * M_CAP; idx += NT) {
        const int r = idx / M_CAP;
        const int m = idx - r * M_CAP;
        const int row_out = static_cast<int>(blockIdx.x) * BN + r;
        if (m < M_real && row_out < N) {
            float sum = 0.0f;
#pragma unroll
            for (int k = 0; k < K_WARPS; ++k) sum += sm_red[k][r][m];
            y[static_cast<size_t>(m) * static_cast<size_t>(y_ldc) + static_cast<size_t>(row_out)] = sum * alpha;
        }
    }
#else
    (void) w_fp4;
    (void) w_sf;
    (void) x_fp4;
    (void) x_sf;
    (void) y;
    (void) d_alpha;
    (void) M_real;
    (void) N;
    (void) K;
    (void) k_sc_pad16;
    (void) y_ldc;
#endif
}

}  // namespace detail

/// Verifies at runtime (without allocation or synchronization) that all 4 narrow-M TC
/// kernel instantiations have valid sm_120a/sm_121a device images (non-empty SMEM body).
inline bool kernels_available() noexcept {
    const bool had_err = (cudaPeekAtLastError() != cudaSuccess);
    cudaFuncAttributes fa{};
    const bool ok =
        cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(detail::nvfp4_narrow_tc_m_kernel<1, 1, 8>)) ==
            cudaSuccess &&
        fa.sharedSizeBytes > 0 &&
        cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(detail::nvfp4_narrow_tc_m_kernel<1, 1, 16>)) ==
            cudaSuccess &&
        fa.sharedSizeBytes > 0 &&
        cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(detail::nvfp4_narrow_tc_m_kernel<2, 1, 8>)) ==
            cudaSuccess &&
        fa.sharedSizeBytes > 0 &&
        cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(detail::nvfp4_narrow_tc_m_kernel<2, 2, 8>)) ==
            cudaSuccess &&
        fa.sharedSizeBytes > 0;
    if (!ok && !had_err) (void) cudaGetLastError();
    return ok;
}

/// Launches the native sm_120a NVFP4 narrow-M TC GEMM if geometry and alignment match.
/// Returns false without launching if caller should fall back to cuBLASLt.
inline bool try_launch(const uint8_t* w_fp4,
                       const uint8_t* w_sf,
                       const uint8_t* x_fp4,
                       const uint8_t* x_sf,
                       float* y,
                       const float* d_alpha,
                       int M_real,
                       int N,
                       int K,
                       int k_sc_pad16,
                       int y_ldc,
                       cudaStream_t st) noexcept {
    if (!w_fp4 || !w_sf || !x_fp4 || !x_sf || !y || !d_alpha) return false;
    if (M_real < 1 || M_real > 16) return false;
    if (N <= 0 || (N & 15) != 0) return false;
    if (K < 128 || (K & 127) != 0) return false;
    if (k_sc_pad16 < (K >> 4) || (k_sc_pad16 & 3) != 0) return false;
    if (y_ldc < N) return false;
    if (((reinterpret_cast<uintptr_t>(w_fp4) | reinterpret_cast<uintptr_t>(x_fp4)) & 15u) != 0u) return false;
    if (((reinterpret_cast<uintptr_t>(w_sf) | reinterpret_cast<uintptr_t>(x_sf)) & 3u) != 0u) return false;

    if (M_real <= 8) {
        constexpr int kBn = 16;
        const unsigned grid = static_cast<unsigned>((N + kBn - 1) / kBn);
        if (N >= 32768) {
            detail::nvfp4_narrow_tc_m_kernel<1, 1, 16><<<grid, 1 * 16 * 32, 0, st>>>(
                w_fp4, w_sf, x_fp4, x_sf, y, d_alpha, M_real, N, K, k_sc_pad16, y_ldc);
        } else {
            detail::nvfp4_narrow_tc_m_kernel<1, 1, 8><<<grid, 1 * 8 * 32, 0, st>>>(
                w_fp4, w_sf, x_fp4, x_sf, y, d_alpha, M_real, N, K, k_sc_pad16, y_ldc);
        }
    } else {
        if (N >= 65536) {
            constexpr int kBn = 32;
            const unsigned grid = static_cast<unsigned>((N + kBn - 1) / kBn);
            detail::nvfp4_narrow_tc_m_kernel<2, 2, 8><<<grid, 2 * 8 * 32, 0, st>>>(
                w_fp4, w_sf, x_fp4, x_sf, y, d_alpha, M_real, N, K, k_sc_pad16, y_ldc);
        } else {
            constexpr int kBn = 16;
            const unsigned grid = static_cast<unsigned>((N + kBn - 1) / kBn);
            detail::nvfp4_narrow_tc_m_kernel<2, 1, 8><<<grid, 1 * 8 * 32, 0, st>>>(
                w_fp4, w_sf, x_fp4, x_sf, y, d_alpha, M_real, N, K, k_sc_pad16, y_ldc);
        }
    }
    return true;
}

}  // namespace strata::poly::muse_nvfp4_narrow_tc
