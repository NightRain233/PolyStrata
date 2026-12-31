// src/poly/dflash2_poly_batch_tc.cu - CUDA sm_80+ cp.async pipelined multi-warp INT8 TC batched GEMMs
// for DFlash2 prefill context projections (Q4_0 & Q8_0), isolated from dflash2_poly.cu for .text hygiene.
#include "dflash2_poly_batch_tc.cuh"
#include "dflash2_poly.hpp"

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && \
    !defined(STRATA_GPU_SYCL) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
#include "cuda_hw_topo.hpp"
#include "poly_pdl.hpp"
#include "strata/kernels/pdl.hpp"
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#define STRATA_DF2_BATCH_TC_CUDA 1
#else
#define STRATA_DF2_BATCH_TC_CUDA 0
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::poly {

#if STRATA_DF2_BATCH_TC_CUDA
namespace {

std::atomic<int> g_df2_ctx_batch_tc_override{-1};

inline bool df2_ctx_batch_tc_enabled_impl() noexcept {
    const int ov = g_df2_ctx_batch_tc_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return cuda_detail::active_cuda_tier_defaults().df2_ctx_batch_tc;
}

__device__ __forceinline__ df2_batch_tc_detail::Df2BatchTcSeg df2_batch_pick(
    const df2_batch_tc_detail::Df2BatchTcSegs& segs, int row_g) {
    df2_batch_tc_detail::Df2BatchTcSeg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Fast branchless u4x4 -> s8x4 (zero IMAD, zero cross-byte carry for nibbles 0..15).
__device__ __forceinline__ uint32_t df2_btc_u4x4_to_s8x4(uint32_t packed, int shift) {
    const uint32_t q = (packed >> shift) & 0x0F0F0F0Fu;
    return (q + 0x78787878u) ^ 0x80808080u;
}

// Zero-C operand form using RZ register (eliminates 4 zero-init MOVs per MMA).
__device__ __forceinline__ void df2_btc_mma_s8_m16n8k32_z(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                          uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void df2_btc_cp_async_cg16(void* dst, const void* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src) : "memory");
}

template <int BYTES>
__device__ __forceinline__ void df2_btc_cp_async_ca(void* dst, const void* src, int cp_bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], %2, %3;\n"
                 :: "r"(addr), "l"(src), "n"(BYTES), "r"(cp_bytes) : "memory");
}

__device__ __forceinline__ void df2_btc_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void df2_btc_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

// sm_80+ cp.async double-buffered multi-warp INT8 Tensor Core batched GEMM for DFlash2 context projections.
// - Zero K-split (each warp owns full K for its WM x WN output tile -> zero cross-warp epilogue reduction).
// - Zero local arrays (STACK:0 LOCAL:0 on sm_89).
// - Bank-conflict-free +16B padded SMEM + coalesced warp-local SMEM transpose epilogue.
// - Precondition enforced by host dispatcher: every segment n_out is a multiple of BM, so each CTA
//   resides strictly inside one Df2BatchTcSeg with block_row0 + BM <= segs.total_rows.
template <bool Q4, int BM, int BN, int WM_WARPS, int WN_WARPS, int BK, int STAGES, int MIN_BLOCKS>
__global__ void __launch_bounds__(WM_WARPS * WN_WARPS * 32, MIN_BLOCKS)
gemm_batch_tc_v2_kernel(df2_batch_tc_detail::Df2BatchTcSegs segs, const int8_t* xq_, const float* xd_, int n_in,
                        int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int8_t* STRATA_PDL_RESTRICT xq = xq_;
    const float* STRATA_PDL_RESTRICT xd = xd_;

    static_assert(BM == 32 || BM == 64, "BM must be 32 or 64");
    static_assert(BN == 64, "BN must be 64");
    static_assert(WM_WARPS == 2 && WN_WARPS == 2, "warp grid must be 2x2 (128 threads)");
    static_assert(BK == 128 && STAGES == 2, "BK=128, STAGES=2");

    constexpr int NWARPS = WM_WARPS * WN_WARPS;
    constexpr int NTHREADS = NWARPS * 32;
    constexpr int WM = BM / WM_WARPS;        // 16 (ArmF) or 32 (ArmA)
    constexpr int WN = BN / WN_WARPS;        // 32
    constexpr int M_TILES = WM / 16;         // 1 or 2
    constexpr int N_TILES = WN / 8;          // 4
    constexpr int KB = BK / 32;              // 4 Q-blocks per stage
    constexpr int SUB_MASK = (512 / BK) - 1; // 3
    constexpr int SUB_SHIFT = 2;             // log2(512 / 128)
    constexpr int WQ_ROW_B = Q4 ? (BK / 2) : BK;
    constexpr int WQ_VEC = WQ_ROW_B / 16;    // 4 (Q4) or 8 (Q8)
    constexpr int WQ_STRIDE_V = WQ_VEC + 1;  // +16B pad -> 0 bank conflicts
    constexpr int XQ_VEC = BK / 16;          // 8
    constexpr int XQ_STRIDE_V = XQ_VEC + 1;  // +16B pad -> 0 bank conflicts
    constexpr int WD_BYTES = KB * 2;         // 8 bytes per row (4 __half)
    constexpr int XD_BYTES = KB * 4;         // 16 bytes per col (4 float)
    constexpr int IN_FLIGHT = STAGES - 1;    // 1

    __shared__ alignas(16) union {
        struct {
            uint4 wq[STAGES][BM][WQ_STRIDE_V];
            uint4 xq[STAGES][BN][XQ_STRIDE_V];
            alignas(16) __half wd[STAGES][BM][KB];
            alignas(16) float xd[STAGES][BN][KB];
        } stg;
        // Warp-local epilogue transpose: [NWARPS][8 cols][WM + 4 pad] -> 0 bank conflicts on write & read
        float out[NWARPS][8][WM + 4];
    } smem;
    static_assert(sizeof(smem) <= 49152u, "static SMEM must fit within default 48 KiB limit");

    const int block_row0 = static_cast<int>(blockIdx.x) * BM;
    const int c_base = static_cast<int>(blockIdx.y) * BN;
    const int nc = min(BN, ncols - c_base);
    if (block_row0 >= segs.total_rows || nc <= 0) {
        poly_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wm_id = warp >> 1;
    const int wn_id = warp & 1;
    const int warp_m0 = wm_id * WM;
    const int warp_n0 = wn_id * WN;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int widx = tig >> 1;
    const int sh = (tig & 1) << 2;

    // Host dispatcher enforces every segment n_out % BM == 0, so the entire CTA belongs to one segment.
    const df2_batch_tc_detail::Df2BatchTcSeg sg = df2_batch_pick(segs, block_row0);
    const int seg_row0 = block_row0 - sg.row0;

    const int nb = n_in >> 5;
    const int n_in_i4 = n_in >> 4;
    const int n_stages_k = n_in / BK;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);
    const uint8_t* seg_q = static_cast<const uint8_t*>(sg.q);
    const __half* seg_d = static_cast<const __half*>(sg.d);

    constexpr int TOT_WQ = BM * WQ_VEC;
    constexpr int WQ_ITERS = (TOT_WQ + NTHREADS - 1) / NTHREADS;
    const uint8_t* wq_base[WQ_ITERS];
#pragma unroll
    for (int it = 0; it < WQ_ITERS; ++it) {
        const int idx = tid + it * NTHREADS;
        if (idx < TOT_WQ) {
            const int r = idx / WQ_VEC;
            const int v = idx - r * WQ_VEC;
            const int row_in_seg = seg_row0 + r;
            const int row8 = row_in_seg & ~7;
            const int r8 = row_in_seg & 7;
            wq_base[it] = seg_q + static_cast<size_t>(row8) * (Q4 ? (n_in >> 1) : n_in) +
                          static_cast<size_t>(r8) * (Q4 ? 256u : 512u) + static_cast<size_t>(v) * 16u;
        } else {
            wq_base[it] = nullptr;
        }
    }

    const __half* wd_base = nullptr;
    if (tid < BM) {
        const int row_in_seg = seg_row0 + tid;
        const int row8 = row_in_seg & ~7;
        const int r8 = row_in_seg & 7;
        wd_base = seg_d + static_cast<size_t>(row8) * nb + static_cast<size_t>(r8) * 16u;
    }

    constexpr int TOT_XQ = BN * XQ_VEC;
    constexpr int XQ_ITERS = (TOT_XQ + NTHREADS - 1) / NTHREADS;
    const int4* xq_col_base = xq4 + static_cast<size_t>(c_base) * n_in_i4;
    const float* xd_col_base = xd + static_cast<size_t>(c_base) * nb;

    auto issue_stage = [&](int ks, int slot) {
        const int st = ks >> SUB_SHIFT;
        const int sub = ks & SUB_MASK;
        const size_t wq_off = static_cast<size_t>(st) * (Q4 ? 2048u : 4096u) + static_cast<size_t>(sub) * WQ_ROW_B;
#pragma unroll
        for (int it = 0; it < WQ_ITERS; ++it) {
            const int idx = tid + it * NTHREADS;
            if (idx < TOT_WQ) {
                const int r = idx / WQ_VEC;
                const int v = idx - r * WQ_VEC;
                df2_btc_cp_async_cg16(&smem.stg.wq[slot][r][v], wq_base[it] + wq_off);
            }
        }
        if (tid < BM) {
            const size_t wd_off = static_cast<size_t>(st) * 128u + static_cast<size_t>(sub) * KB;
            df2_btc_cp_async_ca<WD_BYTES>(&smem.stg.wd[slot][tid][0], wd_base + wd_off, WD_BYTES);
        }
        const size_t xq_off_i4 = static_cast<size_t>(ks) * XQ_VEC;
#pragma unroll
        for (int it = 0; it < XQ_ITERS; ++it) {
            const int idx = tid + it * NTHREADS;
            if (idx < TOT_XQ) {
                const int c = idx / XQ_VEC;
                const int v = idx - c * XQ_VEC;
                const bool valid = (c < nc);
                const int c_safe = valid ? c : 0;
                df2_btc_cp_async_ca<16>(&smem.stg.xq[slot][c][v],
                                        xq_col_base + static_cast<size_t>(c_safe) * n_in_i4 + xq_off_i4 + v,
                                        valid ? 16 : 0);
            }
        }
        if (tid < BN) {
            const bool valid = (tid < nc);
            const int c_safe = valid ? tid : 0;
            df2_btc_cp_async_ca<XD_BYTES>(&smem.stg.xd[slot][tid][0],
                                          xd_col_base + static_cast<size_t>(c_safe) * nb + static_cast<size_t>(ks) * KB,
                                          valid ? XD_BYTES : 0);
        }
    };

    // Wait for prior producer's xq/xd writes before issuing prologue async copies.
    poly_pdl_wait();

#pragma unroll
    for (int p = 0; p < IN_FLIGHT; ++p) {
        if (p < n_stages_k) issue_stage(p, p);
        df2_btc_cp_async_commit();
    }

    float acc[M_TILES][N_TILES][4];
#pragma unroll
    for (int mt = 0; mt < M_TILES; ++mt)
#pragma unroll
        for (int nt = 0; nt < N_TILES; ++nt)
            acc[mt][nt][0] = acc[mt][nt][1] = acc[mt][nt][2] = acc[mt][nt][3] = 0.0f;

    int cur_slot = 0;
    int pref_slot = IN_FLIGHT;
#pragma unroll 1
    for (int ks = 0; ks < n_stages_k; ++ks) {
        df2_btc_cp_async_wait<IN_FLIGHT - 1>();
        __syncthreads();

        if (ks + IN_FLIGHT < n_stages_k) {
            issue_stage(ks + IN_FLIGHT, pref_slot);
        }
        df2_btc_cp_async_commit();

#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            uint32_t a0[M_TILES], a1[M_TILES], a2[M_TILES], a3[M_TILES];
            float dw0[M_TILES], dw1[M_TILES];
#pragma unroll
            for (int mt = 0; mt < M_TILES; ++mt) {
                const int r_s0 = warp_m0 + mt * 16 + g;
                const int r_s1 = r_s0 + 8;
                if constexpr (Q4) {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&smem.stg.wq[cur_slot][r_s0][kb]);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&smem.stg.wq[cur_slot][r_s1][kb]);
                    a0[mt] = df2_btc_u4x4_to_s8x4(p0[widx], sh);
                    a2[mt] = df2_btc_u4x4_to_s8x4(p0[widx + 2], sh);
                    a1[mt] = df2_btc_u4x4_to_s8x4(p1[widx], sh);
                    a3[mt] = df2_btc_u4x4_to_s8x4(p1[widx + 2], sh);
                } else {
                    const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&smem.stg.wq[cur_slot][r_s0][kb * 2]);
                    const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&smem.stg.wq[cur_slot][r_s1][kb * 2]);
                    a0[mt] = p0[tig];
                    a2[mt] = p0[4 + tig];
                    a1[mt] = p1[tig];
                    a3[mt] = p1[4 + tig];
                }
                dw0[mt] = __half2float(smem.stg.wd[cur_slot][r_s0][kb]);
                dw1[mt] = __half2float(smem.stg.wd[cur_slot][r_s1][kb]);
            }

#pragma unroll
            for (int nt = 0; nt < N_TILES; ++nt) {
                const int c0 = warp_n0 + nt * 8;
                const uint32_t* px = reinterpret_cast<const uint32_t*>(&smem.stg.xq[cur_slot][c0 + g][kb * 2]);
                const uint32_t b0 = px[tig];
                const uint32_t b1 = px[4 + tig];
                const float dx0 = smem.stg.xd[cur_slot][c0 + t0][kb];
                const float dx1 = smem.stg.xd[cur_slot][c0 + t1][kb];
#pragma unroll
                for (int mt = 0; mt < M_TILES; ++mt) {
                    int32_t d[4];
                    df2_btc_mma_s8_m16n8k32_z(d, a0[mt], a1[mt], a2[mt], a3[mt], b0, b1);
                    acc[mt][nt][0] = fmaf(dw0[mt] * dx0, static_cast<float>(d[0]), acc[mt][nt][0]);
                    acc[mt][nt][1] = fmaf(dw0[mt] * dx1, static_cast<float>(d[1]), acc[mt][nt][1]);
                    acc[mt][nt][2] = fmaf(dw1[mt] * dx0, static_cast<float>(d[2]), acc[mt][nt][2]);
                    acc[mt][nt][3] = fmaf(dw1[mt] * dx1, static_cast<float>(d[3]), acc[mt][nt][3]);
                }
            }
        }

        cur_slot = (cur_slot + 1 == STAGES) ? 0 : (cur_slot + 1);
        pref_slot = (pref_slot + 1 == STAGES) ? 0 : (pref_slot + 1);
    }

    df2_btc_cp_async_wait<0>();
    __syncthreads();

    // Coalesced warp-local SMEM transpose & 128B global store (zero __syncthreads in epilogue).
    poly_pdl_trigger();
    const bool lane_writes = (lane < WM);
    const int lane_row = seg_row0 + warp_m0 + lane;

#pragma unroll
    for (int nt = 0; nt < N_TILES; ++nt) {
        const int c0 = warp_n0 + nt * 8;
        if (c0 >= nc) break;
#pragma unroll
        for (int mt = 0; mt < M_TILES; ++mt) {
            smem.out[warp][t0][mt * 16 + g] = acc[mt][nt][0];
            smem.out[warp][t1][mt * 16 + g] = acc[mt][nt][1];
            smem.out[warp][t0][mt * 16 + 8 + g] = acc[mt][nt][2];
            smem.out[warp][t1][mt * 16 + 8 + g] = acc[mt][nt][3];
        }
        __syncwarp();
        const int c_lim = min(8, nc - c0);
        if (lane_writes) {
            for (int c = 0; c < c_lim; ++c) {
                sg.y[static_cast<size_t>(c_base + c0 + c) * sg.n_out + lane_row] = smem.out[warp][c][lane];
            }
        }
        __syncwarp();
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) segs; (void) xq_; (void) xd_; (void) n_in; (void) ncols;
#endif
}

}  // namespace

bool df2_ctx_batch_tc_enabled() noexcept {
    return df2_ctx_batch_tc_enabled_impl();
}

void set_df2_ctx_batch_tc_for_test(int mode) noexcept {
    g_df2_ctx_batch_tc_override.store(mode, std::memory_order_relaxed);
}
#endif  // STRATA_DF2_BATCH_TC_CUDA

namespace df2_batch_tc_detail {

void preload_df2_gemm_batch_tc() noexcept {
#if STRATA_DF2_BATCH_TC_CUDA
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    static std::atomic<uint64_t> preloaded_dev_mask{0};
    const uint64_t bit = uint64_t(1) << static_cast<unsigned>(dev);
    if ((preloaded_dev_mask.fetch_or(bit, std::memory_order_acq_rel) & bit) != 0u) return;
    cudaFuncAttributes attr{};
    (void) cudaFuncGetAttributes(&attr, gemm_batch_tc_v2_kernel<true, 32, 64, 2, 2, 128, 2, 3>);
    (void) cudaFuncGetAttributes(&attr, gemm_batch_tc_v2_kernel<false, 32, 64, 2, 2, 128, 2, 3>);
    (void) cudaFuncGetAttributes(&attr, gemm_batch_tc_v2_kernel<true, 64, 64, 2, 2, 128, 2, 3>);
    (void) cudaFuncGetAttributes(&attr, gemm_batch_tc_v2_kernel<false, 64, 64, 2, 2, 128, 2, 2>);
    (void) cudaGetLastError();
#endif
}

bool launch_df2_gemm_batch_tc(bool is_q4, bool sm80, const Df2BatchTcSegs& segs, const int8_t* xq,
                              const float* xd, int n_in, int ncols, void* stream,
                              const char*& kernel_tag_out) {
#if STRATA_DF2_BATCH_TC_CUDA
    if (!df2_ctx_batch_tc_enabled_impl() || !sm80 || ncols <= 8 || n_in <= 0 || (n_in & 511) != 0) {
        return false;
    }
    if (segs.n < 1 || segs.n > 3 || segs.total_rows <= 0) return false;
    if (!xq || !xd || ((reinterpret_cast<uintptr_t>(xq) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(xd) & 15u) != 0u)) {
        return false;
    }
    bool all_mod64 = true;
    bool all_mod32 = true;
    int sum_rows = 0;
    for (int i = 0; i < segs.n; ++i) {
        const auto& s = segs.s[i];
        if (!s.q || !s.d || !s.y || s.n_out <= 0 || s.row0 != sum_rows) return false;
        if (((reinterpret_cast<uintptr_t>(s.q) & 15u) != 0u) ||
            ((reinterpret_cast<uintptr_t>(s.d) & 7u) != 0u)) {
            return false;
        }
        if ((s.n_out & 63) != 0) all_mod64 = false;
        if ((s.n_out & 31) != 0) all_mod32 = false;
        sum_rows += s.n_out;
    }
    if (sum_rows != segs.total_rows || !all_mod32) return false;

    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid_y = static_cast<unsigned>((ncols + 63) / 64);
    const bool use_m64 = (ncols > 128) && all_mod64;
    if (use_m64) {
        const dim3 grid(static_cast<unsigned>(segs.total_rows / 64), grid_y);
        if (is_q4) {
            poly_launch_pdl(gemm_batch_tc_v2_kernel<true, 64, 64, 2, 2, 128, 2, 3>, grid, dim3(128), 0, st,
                            segs, xq, xd, n_in, ncols);
            kernel_tag_out = "gemm4_batch_tc_64x64";
        } else {
            poly_launch_pdl(gemm_batch_tc_v2_kernel<false, 64, 64, 2, 2, 128, 2, 2>, grid, dim3(128), 0, st,
                            segs, xq, xd, n_in, ncols);
            kernel_tag_out = "gemm8_batch_tc_64x64";
        }
    } else {
        const dim3 grid(static_cast<unsigned>(segs.total_rows / 32), grid_y);
        if (is_q4) {
            poly_launch_pdl(gemm_batch_tc_v2_kernel<true, 32, 64, 2, 2, 128, 2, 3>, grid, dim3(128), 0, st,
                            segs, xq, xd, n_in, ncols);
            kernel_tag_out = "gemm4_batch_tc_32x64";
        } else {
            poly_launch_pdl(gemm_batch_tc_v2_kernel<false, 32, 64, 2, 2, 128, 2, 3>, grid, dim3(128), 0, st,
                            segs, xq, xd, n_in, ncols);
            kernel_tag_out = "gemm8_batch_tc_32x64";
        }
    }
    return true;
#else
    (void) is_q4; (void) sm80; (void) segs; (void) xq; (void) xd;
    (void) n_in; (void) ncols; (void) stream; (void) kernel_tag_out;
    return false;
#endif
}

}  // namespace df2_batch_tc_detail
}  // namespace strata::poly
