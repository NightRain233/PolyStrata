// src/poly/dflash2_poly_nvfp4.cu - CUDA B<=16 pipelined INT8 TC GEMM and native ModelOpt NVFP4
// linear / LM head runtime for DFlash2Drafter (isolated from dflash2_poly.cu for .text hygiene).
#include "dflash2_poly_nvfp4.cuh"
#include "dflash2_poly.hpp"

#ifndef STRATA_DF2_NV4_CUDA
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
#define STRATA_DF2_NV4_CUDA 1
#else
#define STRATA_DF2_NV4_CUDA 0
#endif
#endif

#if STRATA_DF2_NV4_CUDA
#include "cuda_tier_query.hpp"
#include "muse_nvfp4_dense.hpp"
#include "poly_pdl.hpp"
#include "strata/kernels/pdl.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace strata::poly {

#if STRATA_DF2_NV4_CUDA
namespace {

std::atomic<int> g_df2_b16_fast_override{-1};

inline bool df2_b16_fast_enabled_impl() noexcept {
    const int ov = g_df2_b16_fast_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return STRATA_CUDA_TIER_BOOL("df2_b16_fast");
}

__device__ __forceinline__ df2_nvfp4_detail::Df2B16Seg df2_b16_pick(
    const df2_nvfp4_detail::Df2B16Segs& segs, int row_g) {
    df2_nvfp4_detail::Df2B16Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
// Fast branchless u4x4 -> s8x4 (zero IMAD, zero cross-byte carry for nibbles 0..15).
__device__ __forceinline__ uint32_t df2_fast_u4x4_to_s8x4(uint32_t packed, int shift) {
    const uint32_t q = (packed >> shift) & 0x0F0F0F0Fu;
    return (q + 0x78787878u) ^ 0x80808080u;
}

// Zero-C operand form using RZ register (eliminates 4 zero-init MOVs per MMA).
__device__ __forceinline__ void df2_mma_s8_m16n8k32_z(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                      uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %10, %10, %10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void df2_cp_async_cg16(void* dst, const void* src) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(addr), "l"(src) : "memory");
}

__device__ __forceinline__ void df2_cp_async_ca16(void* dst, const void* src, int cp_bytes) {
    const uint32_t addr = static_cast<uint32_t>(__cvta_generic_to_shared(dst));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(addr), "l"(src), "r"(cp_bytes) : "memory");
}

__device__ __forceinline__ void df2_cp_async_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void df2_cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

// sm_80+ specialized B<=16 pipelined INT8 Tensor Core GEMM (2/3-stage cp.async pipeline, BK=256 = 8 blocks/stage).
template <bool Q4, int BM_ROWS, int STAGES, int MIN_BLOCKS>
__global__ void __launch_bounds__((BM_ROWS / 16) * 128, MIN_BLOCKS)
gemm_b16_tc_v1_kernel(df2_nvfp4_detail::Df2B16Segs segs, const int8_t* xq_, const float* xd_, int n_in, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int8_t* STRATA_PDL_RESTRICT xq = xq_;
    const float* STRATA_PDL_RESTRICT xd = xd_;
    static_assert(BM_ROWS == 16 || BM_ROWS == 32, "BM_ROWS must be 16 or 32");
    static_assert(STAGES == 2 || STAGES == 3, "STAGES must be 2 or 3");
    constexpr int kWarpGroups = BM_ROWS / 16;
    constexpr int kNThreads = kWarpGroups * 128;
    constexpr int kStages = STAGES;
    constexpr int kInFlight = kStages - 1;

    __shared__ alignas(16) union {
        struct {
            uint4 wq4[Q4 ? kStages : 1][Q4 ? BM_ROWS : 1][Q4 ? 9 : 1];
            uint4 wq8[Q4 ? 1 : kStages][Q4 ? 1 : BM_ROWS][Q4 ? 1 : 17];
            uint4 wd[kStages][BM_ROWS];
            uint4 xq[kStages][16][17];
            uint4 xd[kStages][16][3];
        } stg;
        float out[kWarpGroups][4][16][17];
    } smem;

    const int block_row0 = static_cast<int>(blockIdx.x) * BM_ROWS;
    if (block_row0 >= segs.total_rows || ncols <= 0) {
        poly_pdl_trigger();
        return;
    }

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int wg = warp >> 2;
    const int kw = warp & 3;
    const int tid_wg = tid & 127;
    const int g = lane >> 2;
    const int tig = lane & 3;
    const int t0 = 2 * tig;
    const int t1 = t0 + 1;
    const int widx = tig >> 1;
    const int sh = (tig & 1) << 2;

    const int row_g_raw = block_row0 + wg * 16;
    const bool row_valid = (row_g_raw < segs.total_rows);
    const int row_g = row_valid ? row_g_raw : (segs.total_rows - 16);
    const df2_nvfp4_detail::Df2B16Seg sg = df2_b16_pick(segs, row_g);
    const int row0 = row_g - sg.row0;

    const int nb = n_in >> 5;
    const int n_stages_k = n_in >> 8;
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    const uint8_t* base_q0 =
        static_cast<const uint8_t*>(sg.q) + static_cast<size_t>(row0) * (Q4 ? (n_in >> 1) : n_in);
    const uint8_t* base_q1 = base_q0 + static_cast<size_t>(8) * (Q4 ? (n_in >> 1) : n_in);
    const __half* base_d0 = static_cast<const __half*>(sg.d) + static_cast<size_t>(row0) * nb;
    const __half* base_d1 = base_d0 + static_cast<size_t>(8) * nb;

    const int q4_r16 = tid_wg >> 3;
    const int q4_b8 = tid_wg & 7;
    const uint8_t* wq4_src_base =
        ((q4_r16 < 8) ? base_q0 : base_q1) + static_cast<size_t>(q4_r16 & 7) * 256 + static_cast<size_t>(q4_b8) * 16;

    const int q8_r8 = tid_wg >> 4;
    const int q8_k16 = tid_wg & 15;
    const uint8_t* wq8_src0_base = base_q0 + static_cast<size_t>(q8_r8) * 512 + static_cast<size_t>(q8_k16) * 16;
    const uint8_t* wq8_src1_base = base_q1 + static_cast<size_t>(q8_r8) * 512 + static_cast<size_t>(q8_k16) * 16;

    const __half* wd_src_base =
        ((tid_wg < 8) ? base_d0 : base_d1) + static_cast<size_t>(tid_wg & 7) * 16;

    auto issue_stage = [&](int ks, int slot) {
        const int st = ks >> 1;
        const int half_st = ks & 1;

        if constexpr (Q4) {
            df2_cp_async_cg16(&smem.stg.wq4[slot][wg * 16 + q4_r16][q4_b8],
                              wq4_src_base + static_cast<size_t>(st) * 2048 + static_cast<size_t>(half_st) * 128);
        } else {
            const size_t off = static_cast<size_t>(st) * 4096 + static_cast<size_t>(half_st) * 256;
            df2_cp_async_cg16(&smem.stg.wq8[slot][wg * 16 + q8_r8][q8_k16], wq8_src0_base + off);
            df2_cp_async_cg16(&smem.stg.wq8[slot][wg * 16 + 8 + q8_r8][q8_k16], wq8_src1_base + off);
        }

        if (tid_wg < 16) {
            df2_cp_async_cg16(&smem.stg.wd[slot][wg * 16 + tid_wg],
                              wd_src_base + static_cast<size_t>(st) * 128 + static_cast<size_t>(half_st) * 8);
        }

#pragma unroll
        for (int i = tid; i < 256; i += kNThreads) {
            const int c = i >> 4;
            const int k16 = i & 15;
            const int c_safe = (c < ncols) ? c : 0;
            const int cp_b = (c < ncols) ? 16 : 0;
            df2_cp_async_ca16(&smem.stg.xq[slot][c][k16],
                              xq4 + static_cast<size_t>(c_safe) * n_in_i4 + static_cast<size_t>(ks) * 16 + k16, cp_b);
        }

        if (tid < 32) {
            const int c = tid >> 1;
            const int h2 = tid & 1;
            const int c_safe = (c < ncols) ? c : 0;
            const int cp_b = (c < ncols) ? 16 : 0;
            df2_cp_async_ca16(&smem.stg.xd[slot][c][h2],
                              xd + static_cast<size_t>(c_safe) * nb + static_cast<size_t>(ks) * 8 + h2 * 4, cp_b);
        }
    };

    // Wait for prior kernel's xq/xd writes before issuing prologue async copies;
    // trigger secondary kernel only in the epilogue once our outputs are ready.
    poly_pdl_wait();

#pragma unroll
    for (int p = 0; p < kInFlight; ++p) {
        if (p < n_stages_k) issue_stage(p, p);
        df2_cp_async_commit();
    }

    float acc[2][4] = {{0.0f, 0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 0.0f}};

    int cur_slot = 0;
    int pref_slot = kInFlight;
#pragma unroll 1
    for (int ks = 0; ks < n_stages_k; ++ks) {
        df2_cp_async_wait<kInFlight - 1>();
        __syncthreads();

        if (ks + kInFlight < n_stages_k) {
            issue_stage(ks + kInFlight, pref_slot);
        }
        df2_cp_async_commit();

        const int row_smem0 = wg * 16 + g;
        const int row_smem1 = row_smem0 + 8;

#pragma unroll
        for (int s = 0; s < 2; ++s) {
            const int b8 = kw + s * 4;
            uint32_t a0, a1, a2, a3;
            if constexpr (Q4) {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&smem.stg.wq4[cur_slot][row_smem0][b8]);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&smem.stg.wq4[cur_slot][row_smem1][b8]);
                a0 = df2_fast_u4x4_to_s8x4(p0[widx], sh);
                a2 = df2_fast_u4x4_to_s8x4(p0[widx + 2], sh);
                a1 = df2_fast_u4x4_to_s8x4(p1[widx], sh);
                a3 = df2_fast_u4x4_to_s8x4(p1[widx + 2], sh);
            } else {
                const uint32_t* p0 = reinterpret_cast<const uint32_t*>(&smem.stg.wq8[cur_slot][row_smem0][b8 * 2]);
                const uint32_t* p1 = reinterpret_cast<const uint32_t*>(&smem.stg.wq8[cur_slot][row_smem1][b8 * 2]);
                a0 = p0[tig];
                a2 = p0[4 + tig];
                a1 = p1[tig];
                a3 = p1[4 + tig];
            }
            const float dw0 = __half2float(reinterpret_cast<const __half*>(&smem.stg.wd[cur_slot][row_smem0])[b8]);
            const float dw1 = __half2float(reinterpret_cast<const __half*>(&smem.stg.wd[cur_slot][row_smem1])[b8]);

            {
                const uint32_t* px = reinterpret_cast<const uint32_t*>(&smem.stg.xq[cur_slot][g][b8 * 2]);
                const uint32_t b0 = px[tig];
                const uint32_t b1 = px[4 + tig];
                int32_t d[4];
                df2_mma_s8_m16n8k32_z(d, a0, a1, a2, a3, b0, b1);
                const float dx0 = reinterpret_cast<const float*>(&smem.stg.xd[cur_slot][t0][0])[b8];
                const float dx1 = reinterpret_cast<const float*>(&smem.stg.xd[cur_slot][t1][0])[b8];
                acc[0][0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0][0]);
                acc[0][1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[0][1]);
                acc[0][2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[0][2]);
                acc[0][3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[0][3]);
            }
            if (ncols > 8) {
                const uint32_t* px = reinterpret_cast<const uint32_t*>(&smem.stg.xq[cur_slot][8 + g][b8 * 2]);
                const uint32_t b0 = px[tig];
                const uint32_t b1 = px[4 + tig];
                int32_t d[4];
                df2_mma_s8_m16n8k32_z(d, a0, a1, a2, a3, b0, b1);
                const float dx0 = reinterpret_cast<const float*>(&smem.stg.xd[cur_slot][8 + t0][0])[b8];
                const float dx1 = reinterpret_cast<const float*>(&smem.stg.xd[cur_slot][8 + t1][0])[b8];
                acc[1][0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[1][0]);
                acc[1][1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1][1]);
                acc[1][2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[1][2]);
                acc[1][3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[1][3]);
            }
        }

        cur_slot = (cur_slot + 1 == kStages) ? 0 : (cur_slot + 1);
        pref_slot = (pref_slot + 1 == kStages) ? 0 : (pref_slot + 1);
    }

    df2_cp_async_wait<0>();
    __syncthreads();

    smem.out[wg][kw][g][t0] = acc[0][0];
    smem.out[wg][kw][g][t1] = acc[0][1];
    smem.out[wg][kw][8 + g][t0] = acc[0][2];
    smem.out[wg][kw][8 + g][t1] = acc[0][3];
    if (ncols > 8) {
        smem.out[wg][kw][g][8 + t0] = acc[1][0];
        smem.out[wg][kw][g][8 + t1] = acc[1][1];
        smem.out[wg][kw][8 + g][8 + t0] = acc[1][2];
        smem.out[wg][kw][8 + g][8 + t1] = acc[1][3];
    }
    __syncthreads();

    poly_pdl_trigger();
    if (row_valid) {
        const int r = tid_wg & 15;
        const int c0 = tid_wg >> 4;
        if (c0 < ncols) {
            sg.y[static_cast<size_t>(c0) * sg.n_out + row0 + r] =
                (smem.out[wg][0][r][c0] + smem.out[wg][1][r][c0]) +
                (smem.out[wg][2][r][c0] + smem.out[wg][3][r][c0]);
        }
        const int c1 = c0 + 8;
        if (c1 < ncols) {
            sg.y[static_cast<size_t>(c1) * sg.n_out + row0 + r] =
                (smem.out[wg][0][r][c1] + smem.out[wg][1][r][c1]) +
                (smem.out[wg][2][r][c1] + smem.out[wg][3][r][c1]);
        }
    }
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) segs; (void) xq_; (void) xd_; (void) n_in; (void) ncols;
#endif
}

}  // namespace

bool df2_b16_fast_enabled() noexcept {
    return df2_b16_fast_enabled_impl();
}

void set_df2_b16_fast_for_test(int mode) noexcept {
    g_df2_b16_fast_override.store(mode, std::memory_order_relaxed);
}
#else  // !STRATA_DF2_NV4_CUDA
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && \
    !defined(__HIP_PLATFORM_AMD__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
bool df2_b16_fast_enabled() noexcept { return false; }
void set_df2_b16_fast_for_test(int) noexcept {}
#endif
#endif  // STRATA_DF2_NV4_CUDA

namespace df2_nvfp4_detail {

bool launch_df2_gemm_b16_tc(bool is_q4, bool sm80, const Df2B16Segs& segs, const int8_t* xq,
                            const float* xd, int n_in, int ncols, void* stream,
                            const char*& kernel_tag_out) {
#if STRATA_DF2_NV4_CUDA
    if (!df2_b16_fast_enabled_impl() || !sm80 || ncols < 1 || ncols > 16 || n_in <= 0 || (n_in & 511) != 0) {
        return false;
    }
    if (((reinterpret_cast<uintptr_t>(xq) & 15u) != 0u) || ((reinterpret_cast<uintptr_t>(xd) & 15u) != 0u)) {
        return false;
    }
    if (segs.total_rows < 16 || (segs.total_rows & 15) != 0) return false;
    for (int i = 0; i < segs.n; ++i) {
        if ((segs.s[i].n_out & 15) != 0) return false;
    }
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    if (is_q4) {
        if (n_in >= 16384) {
            const dim3 grid(static_cast<unsigned>((segs.total_rows + 31) / 32));
            poly_launch_pdl(gemm_b16_tc_v1_kernel<true, 32, 2, 2>, grid, dim3(256), 0, st,
                            segs, xq, xd, n_in, ncols);
        } else {
            const dim3 grid(static_cast<unsigned>((segs.total_rows + 15) / 16));
            poly_launch_pdl(gemm_b16_tc_v1_kernel<true, 16, 3, 3>, grid, dim3(128), 0, st,
                            segs, xq, xd, n_in, ncols);
        }
        kernel_tag_out = "gemm4_b16_tc_v1";
    } else {
        if (n_in >= 20000 && ncols <= 8) {
            const dim3 grid(static_cast<unsigned>((segs.total_rows + 31) / 32));
            poly_launch_pdl(gemm_b16_tc_v1_kernel<false, 32, 3, 2>, grid, dim3(256), 0, st,
                            segs, xq, xd, n_in, ncols);
        } else {
            const dim3 grid(static_cast<unsigned>((segs.total_rows + 15) / 16));
            poly_launch_pdl(gemm_b16_tc_v1_kernel<false, 16, 3, 3>, grid, dim3(128), 0, st,
                            segs, xq, xd, n_in, ncols);
        }
        kernel_tag_out = "gemm8_b16_tc_v1";
    }
    return true;
#else
    (void) is_q4; (void) sm80; (void) segs; (void) xq; (void) xd; (void) n_in; (void) ncols;
    (void) stream; (void) kernel_tag_out;
    return false;
#endif
}

struct Df2Nvfp4State {
#if STRATA_DF2_NV4_CUDA
    struct LayerNv4 {
        muse_nvfp4_dense::Nvfp4Matrix qkv;
        muse_nvfp4_dense::Nvfp4Matrix kv;
        muse_nvfp4_dense::Nvfp4Matrix q;
        muse_nvfp4_dense::Nvfp4Matrix k;
        muse_nvfp4_dense::Nvfp4Matrix v;
        muse_nvfp4_dense::Nvfp4Matrix o;
        muse_nvfp4_dense::Nvfp4Matrix gate_up;
        muse_nvfp4_dense::Nvfp4Matrix gate;
        muse_nvfp4_dense::Nvfp4Matrix up;
        muse_nvfp4_dense::Nvfp4Matrix down;
    };

    std::unique_ptr<muse_nvfp4_dense::Nvfp4LinearCtx> ctx;
    muse_nvfp4_dense::Nvfp4Matrix fc;
    muse_nvfp4_dense::Nvfp4Matrix head;
    std::vector<LayerNv4> layers;
    bool head_bound = false;
    bool solo_prewarmed = false;
    bool solo_head_bound = false;
    int solo_head_n_out = 0;
    int solo_head_n_in = 0;
    bool all_gate_up_fused = false;
#else
    int dummy = 0;
#endif
};

bool nv4_device_supported(int device) noexcept {
#if STRATA_DF2_NV4_CUDA
    return muse_nvfp4_dense::device_supported(device);
#else
    (void) device;
    return false;
#endif
}

bool nv4_head_f32_enabled() noexcept {
#if STRATA_DF2_NV4_CUDA
    return muse_nvfp4_dense::head_f32_enabled();
#else
    return false;
#endif
}

Df2Nvfp4State* nv4_create() {
    return new Df2Nvfp4State();
}

void nv4_destroy(Df2Nvfp4State* s) noexcept {
    if (!s) return;
#if STRATA_DF2_NV4_CUDA
    if (s->ctx) {
        s->ctx->reset();
        s->ctx.reset();
    }
#endif
    delete s;
}

void nv4_clear_head(Df2Nvfp4State* s) noexcept {
    if (!s) return;
#if STRATA_DF2_NV4_CUDA
    s->head = {};
    s->head_bound = false;
    s->solo_prewarmed = false;
#endif
}

bool nv4_has_ctx(const Df2Nvfp4State* s) noexcept {
#if STRATA_DF2_NV4_CUDA
    return s != nullptr && s->ctx != nullptr;
#else
    (void) s;
    return false;
#endif
}

bool nv4_sm120_plan_active(const Df2Nvfp4State* s) noexcept {
#if STRATA_DF2_NV4_CUDA
    return s != nullptr && s->ctx != nullptr && s->ctx->sm120_plan_active();
#else
    (void) s;
    return false;
#endif
}

bool nv4_sm121_pad16_active(const Df2Nvfp4State* s) noexcept {
#if STRATA_DF2_NV4_CUDA
    return s != nullptr && s->ctx != nullptr && s->ctx->sm121_pad16_active();
#else
    (void) s;
    return false;
#endif
}

bool nv4_has_head(const Df2Nvfp4State* s) noexcept {
#if STRATA_DF2_NV4_CUDA
    return s != nullptr && s->head_bound && s->ctx != nullptr;
#else
    (void) s;
    return false;
#endif
}

bool nv4_all_gate_up_fused(const Df2Nvfp4State* s) noexcept {
#if STRATA_DF2_NV4_CUDA
    return s != nullptr && s->all_gate_up_fused;
#else
    (void) s;
    return false;
#endif
}

bool nv4_layer_has_gate_up(const Df2Nvfp4State* s, int l) noexcept {
#if STRATA_DF2_NV4_CUDA
    return s != nullptr && l >= 0 && l < static_cast<int>(s->layers.size()) &&
           s->layers[static_cast<size_t>(l)].gate_up.valid();
#else
    (void) s; (void) l;
    return false;
#endif
}

bool nv4_load_safetensors(Df2Nvfp4State* s, int device, int num_layers, int N, int I, int HQ, int KV, int TAP_N,
                          const Nv4LookupFn& lookup, const Nv4ReadFn& read_fn,
                          size_t& arena_bytes_out, std::string& err) {
#if STRATA_DF2_NV4_CUDA
    arena_bytes_out = 0;
    if (!s) {
        err = "dflash2_poly: null NVFP4 state";
        return false;
    }
    auto read_nv4_scale2 = [&](const std::string& prefix, float& out_s2) -> bool {
        const std::string name = prefix + ".weight_scale_2";
        std::string dtype;
        int64_t elems = 0;
        if (!lookup(name, dtype, elems) || elems != 1 || (dtype != "F32" && dtype != "BF16")) {
            err = "dflash2_poly: invalid or missing NVFP4 scalar '" + name + "'";
            return false;
        }
        std::vector<uint8_t> sb;
        if (!read_fn(name, sb, err)) return false;
        if (dtype == "F32") {
            if (sb.size() != 4) {
                err = "dflash2_poly: bad F32 scale2 size for " + prefix;
                return false;
            }
            std::memcpy(&out_s2, sb.data(), 4);
        } else {
            if (sb.size() != 2) {
                err = "dflash2_poly: bad BF16 scale2 size for " + prefix;
                return false;
            }
            uint16_t u16 = 0;
            std::memcpy(&u16, sb.data(), 2);
            const uint32_t u32 = static_cast<uint32_t>(u16) << 16;
            std::memcpy(&out_s2, &u32, 4);
        }
        if (!std::isfinite(out_s2) || !(out_s2 > 0.0f)) {
            err = "dflash2_poly: non-positive weight_scale_2 for " + prefix;
            return false;
        }
        return true;
    };
    auto check_nv4_entry = [&](const std::string& prefix, int rows, int cols) -> bool {
        std::string dw, ds;
        int64_t ew = 0, es = 0;
        if (!lookup(prefix + ".weight", dw, ew) || !lookup(prefix + ".weight_scale", ds, es)) {
            err = "dflash2_poly: missing NVFP4 weight/scale for '" + prefix + "'";
            return false;
        }
        if (dw != "U8" || ew != static_cast<int64_t>(rows) * (cols / 2)) {
            err = "dflash2_poly: invalid NVFP4 weight dtype/shape for '" + prefix + "'";
            return false;
        }
        if (ds != "F8_E4M3" || es != static_cast<int64_t>(rows) * (cols / 16)) {
            err = "dflash2_poly: invalid NVFP4 weight_scale dtype/shape for '" + prefix + "'";
            return false;
        }
        return true;
    };
    auto read_nv4_part = [&](const std::string& prefix, std::vector<uint8_t>& w_out,
                             std::vector<uint8_t>& s_out) -> bool {
        if (!read_fn(prefix + ".weight", w_out, err) || !read_fn(prefix + ".weight_scale", s_out, err)) return false;
        for (uint8_t b : s_out) {
            if ((b & 0x80u) != 0u || b == 0x7Fu) {
                err = "dflash2_poly: invalid NVFP4 scale byte (sign/NaN) in '" + prefix + ".weight_scale'";
                return false;
            }
        }
        return true;
    };

    float s2_fc = 1.0f;
    if (!check_nv4_entry("fc", N, TAP_N) || !read_nv4_scale2("fc", s2_fc)) return false;

    struct LayerScales {
        float q = 1.0f, k = 1.0f, v = 1.0f, o = 1.0f, gate = 1.0f, up = 1.0f, down = 1.0f;
        bool fuse_qkv = false;
        bool fuse_gu = false;
    };
    std::vector<LayerScales> lsc(static_cast<size_t>(num_layers));
    bool all_gu_fused = true;
    for (int l = 0; l < num_layers; ++l) {
        const std::string p = "layers." + std::to_string(l) + ".";
        LayerScales& ls = lsc[static_cast<size_t>(l)];
        if (!check_nv4_entry(p + "self_attn.q_proj", HQ, N) ||
            !check_nv4_entry(p + "self_attn.k_proj", KV, N) ||
            !check_nv4_entry(p + "self_attn.v_proj", KV, N) ||
            !check_nv4_entry(p + "self_attn.o_proj", N, HQ) ||
            !check_nv4_entry(p + "mlp.gate_proj", I, N) ||
            !check_nv4_entry(p + "mlp.up_proj", I, N) ||
            !check_nv4_entry(p + "mlp.down_proj", N, I) ||
            !read_nv4_scale2(p + "self_attn.q_proj", ls.q) ||
            !read_nv4_scale2(p + "self_attn.k_proj", ls.k) ||
            !read_nv4_scale2(p + "self_attn.v_proj", ls.v) ||
            !read_nv4_scale2(p + "self_attn.o_proj", ls.o) ||
            !read_nv4_scale2(p + "mlp.gate_proj", ls.gate) ||
            !read_nv4_scale2(p + "mlp.up_proj", ls.up) ||
            !read_nv4_scale2(p + "mlp.down_proj", ls.down)) {
            return false;
        }
        ls.fuse_qkv = (ls.q == ls.k && ls.q == ls.v && (HQ & 127) == 0);
        ls.fuse_gu = (ls.gate == ls.up);
        if (!ls.fuse_gu) all_gu_fused = false;
    }
    s->all_gate_up_fused = all_gu_fused;
    s->layers.assign(static_cast<size_t>(num_layers), Df2Nvfp4State::LayerNv4{});

    try {
        s->ctx = std::make_unique<muse_nvfp4_dense::Nvfp4LinearCtx>();
        for (int pass = 0; pass < 2; ++pass) {
            s->ctx->begin_pass(pass, device);
            auto upload_1 = [&](const std::string& prefix, int rows, int cols, float s2,
                                muse_nvfp4_dense::Nvfp4Matrix& out) -> bool {
                const void* fp4_p[1] = {nullptr};
                const void* sf_p[1] = {nullptr};
                const int r_arr[1] = {rows};
                std::vector<uint8_t> wb, sb;
                if (pass == 1) {
                    if (!read_nv4_part(prefix, wb, sb)) return false;
                    fp4_p[0] = wb.data();
                    sf_p[0] = sb.data();
                }
                out = s->ctx->reserve_or_upload_modelopt(pass, fp4_p, sf_p, r_arr, 1, cols, s2, nullptr);
                return true;
            };
            if (!upload_1("fc", N, TAP_N, s2_fc, s->fc)) return false;
            for (int l = 0; l < num_layers; ++l) {
                const std::string p = "layers." + std::to_string(l) + ".";
                auto& L = s->layers[static_cast<size_t>(l)];
                const LayerScales& ls = lsc[static_cast<size_t>(l)];
                if (ls.fuse_qkv) {
                    const void* fp4_p[3] = {nullptr, nullptr, nullptr};
                    const void* sf_p[3] = {nullptr, nullptr, nullptr};
                    const int r_arr[3] = {HQ, KV, KV};
                    std::vector<uint8_t> w0, s0, w1, s1, w2, s2;
                    if (pass == 1) {
                        if (!read_nv4_part(p + "self_attn.q_proj", w0, s0) ||
                            !read_nv4_part(p + "self_attn.k_proj", w1, s1) ||
                            !read_nv4_part(p + "self_attn.v_proj", w2, s2)) {
                            return false;
                        }
                        fp4_p[0] = w0.data(); sf_p[0] = s0.data();
                        fp4_p[1] = w1.data(); sf_p[1] = s1.data();
                        fp4_p[2] = w2.data(); sf_p[2] = s2.data();
                    }
                    L.qkv = s->ctx->reserve_or_upload_modelopt(pass, fp4_p, sf_p, r_arr, 3, N, ls.q, nullptr);
                    if (pass == 1) {
                        L.kv = muse_nvfp4_dense::slice_rows(L.qkv, HQ, 2 * KV);
                    }
                } else {
                    if (!upload_1(p + "self_attn.q_proj", HQ, N, ls.q, L.q) ||
                        !upload_1(p + "self_attn.k_proj", KV, N, ls.k, L.k) ||
                        !upload_1(p + "self_attn.v_proj", KV, N, ls.v, L.v)) {
                        return false;
                    }
                }
                if (!upload_1(p + "self_attn.o_proj", N, HQ, ls.o, L.o)) return false;
                if (ls.fuse_gu) {
                    const void* fp4_p[2] = {nullptr, nullptr};
                    const void* sf_p[2] = {nullptr, nullptr};
                    const int r_arr[2] = {I, I};
                    std::vector<uint8_t> w0, s0, w1, s1;
                    if (pass == 1) {
                        if (!read_nv4_part(p + "mlp.gate_proj", w0, s0) ||
                            !read_nv4_part(p + "mlp.up_proj", w1, s1)) {
                            return false;
                        }
                        fp4_p[0] = w0.data(); sf_p[0] = s0.data();
                        fp4_p[1] = w1.data(); sf_p[1] = s1.data();
                    }
                    L.gate_up = s->ctx->reserve_or_upload_modelopt(pass, fp4_p, sf_p, r_arr, 2, N, ls.gate, nullptr);
                } else {
                    if (!upload_1(p + "mlp.gate_proj", I, N, ls.gate, L.gate) ||
                        !upload_1(p + "mlp.up_proj", I, N, ls.up, L.up)) {
                        return false;
                    }
                }
                if (!upload_1(p + "mlp.down_proj", N, I, ls.down, L.down)) return false;
            }
        }
        s->ctx->end_upload(nullptr);
        arena_bytes_out = s->ctx->arena_bytes();
        return true;
    } catch (const std::exception& ex) {
        err = std::string("dflash2_poly: NVFP4 weight upload failed: ") + ex.what();
        return false;
    }
#else
    (void) s; (void) device; (void) num_layers; (void) N; (void) I; (void) HQ; (void) KV; (void) TAP_N;
    (void) lookup; (void) read_fn; (void) arena_bytes_out;
    err = "dflash2_poly: native NVFP4 drafter requires CUDA SM120+ with CUDA >= 12.8";
    return false;
#endif
}

bool nv4_bind_head(Df2Nvfp4State* s, int device, int hidden_size, int top_blocks, int top_chunk_max,
                   const muse_nvfp4_dense::Nvfp4Matrix& head, void* stream,
                   const void*& head_w_out, int64_t& n_dvocab_out, float& head_scale_out, std::string& err) {
#if STRATA_DF2_NV4_CUDA
    if (!s) {
        err = "dflash2_poly: null NVFP4 state";
        return false;
    }
    if (!head.valid() || head.n_in != hidden_size || head.n_out <= 0) {
        err = "dflash2_poly: invalid NVFP4 LM head geometry";
        return false;
    }
    if (!muse_nvfp4_dense::device_supported(device)) {
        err = "dflash2_poly: bind_nvfp4_head requires CUDA SM120+ with CUDA >= 12.8";
        return false;
    }
    if ((head.n_out + top_blocks - 1) / top_blocks > top_chunk_max) {
        err = "dflash2_poly: head_rows exceeds top-k capacity";
        return false;
    }
    if (!s->ctx) {
        try {
            auto ctx = std::make_unique<muse_nvfp4_dense::Nvfp4LinearCtx>();
            ctx->begin_pass(0, device);
            ctx->begin_pass(1, device);
            ctx->end_upload(stream);
            s->ctx = std::move(ctx);
        } catch (const std::exception& e) {
            err = std::string("dflash2_poly: bind_nvfp4_head ctx init: ") + e.what();
            return false;
        }
    }
    s->head = head;
    s->head_bound = true;
    s->solo_prewarmed = false;
    head_w_out = head.d_fp4;
    n_dvocab_out = head.n_out;
    head_scale_out = head.w_scale;
    return true;
#else
    (void) s; (void) device; (void) hidden_size; (void) top_blocks; (void) top_chunk_max;
    (void) head; (void) stream; (void) head_w_out; (void) n_dvocab_out; (void) head_scale_out;
    err = "dflash2_poly: bind_nvfp4_head requires CUDA SM120+ with CUDA >= 12.8";
    return false;
#endif
}

bool nv4_prewarm_solo(Df2Nvfp4State* s, bool wq_nv4, int N, int I, int HQ, int TAP_N, int DYN_R, int R, int B,
                      void* stream, bool& scratch_resized_out, std::string& err) {
    scratch_resized_out = false;
#if STRATA_DF2_NV4_CUDA
    if (!s || !s->ctx) return true;
    const int cur_ho = s->head_bound ? s->head.n_out : 0;
    const int cur_hi = s->head_bound ? s->head.n_in : 0;
    if (s->solo_prewarmed && s->solo_head_bound == s->head_bound &&
        s->solo_head_n_out == cur_ho && s->solo_head_n_in == cur_hi) {
        return true;
    }
    try {
        std::vector<int> nk;
        int max_k = N;
        int max_n_pad = (N + 127) & ~127;
        auto add_nk = [&](int no, int ni) {
            if (no <= 0 || ni <= 0) return;
            for (size_t i = 0; i + 1 < nk.size(); i += 2) {
                if (nk[i] == no && nk[i + 1] == ni) return;
            }
            nk.push_back(no);
            nk.push_back(ni);
        };
        auto add_mat = [&](const muse_nvfp4_dense::Nvfp4Matrix& m) {
            if (!m.valid()) return;
            add_nk(m.n_out, m.n_in);
            max_n_pad = std::max(max_n_pad, m.n_out_pad128);
            max_k = std::max(max_k, m.n_in);
        };
        if (wq_nv4) {
            max_k = std::max({TAP_N, I, HQ, N});
            add_mat(s->fc);
            for (const auto& L : s->layers) {
                add_mat(L.qkv);
                add_mat(L.kv);
                add_mat(L.q);
                add_mat(L.k);
                add_mat(L.v);
                add_mat(L.o);
                add_mat(L.gate_up);
                add_mat(L.gate);
                add_mat(L.up);
                add_mat(L.down);
            }
        }
        if (s->head_bound && s->head.valid()) {
            add_mat(s->head);
        }
        const int mb[] = {15, 16, 32, 48, 64, 96, 128, 256, 512};
        constexpr int n_mb = static_cast<int>(sizeof(mb) / sizeof(mb[0]));
        const int max_m = wq_nv4 ? 1024 : 256;
        const size_t prev_sb = s->ctx->scratch_bytes();
        s->ctx->prewarm(max_m, max_k, max_n_pad, nk.data(), static_cast<int>(nk.size() / 2), mb, n_mb, stream,
                        /*with_bf16=*/wq_nv4, /*n_slots=*/2, /*allow_bench=*/true);
        if (wq_nv4) {
            const int dyn_ms[] = {B, 16, 32, 48, 64, 96, 128};
            for (int m : dyn_ms) {
                if (m >= 8) s->ctx->ensure_bf16_plan(m, DYN_R, N, stream, /*allow_bench=*/true);
            }
            for (int m = 8; m <= B - 1; ++m) {
                s->ctx->ensure_bf16_plan(m, R, N, stream, /*allow_bench=*/true);
            }
            const int sel_ms[] = {16, 24, 28, 30, 32, 48, 56, 60, 64, 96, 120, 128};
            for (int m : sel_ms) {
                if (m >= 8) s->ctx->ensure_bf16_plan(m, R, N, stream, /*allow_bench=*/true);
            }
        }
        scratch_resized_out = (prev_sb != 0 && s->ctx->scratch_bytes() != prev_sb);
        s->solo_prewarmed = true;
        s->solo_head_bound = s->head_bound;
        s->solo_head_n_out = cur_ho;
        s->solo_head_n_in = cur_hi;
        return true;
    } catch (const std::exception& e) {
        err = std::string("dflash2_poly: prewarm_nv4_for_solo: ") + e.what();
        return false;
    }
#else
    (void) s; (void) wq_nv4; (void) N; (void) I; (void) HQ; (void) TAP_N; (void) DYN_R; (void) R; (void) B;
    (void) stream; (void) err;
    return true;
#endif
}

bool nv4_prewarm_batch(Df2Nvfp4State* s, bool wq_nv4, int N, int I, int HQ, int TAP_N, int DYN_R, int R,
                       int B_all, int M_head, int total_ctx, void* stream,
                       bool& scratch_resized_out, std::string& err) {
    scratch_resized_out = false;
#if STRATA_DF2_NV4_CUDA
    if (!s || !s->ctx) return true;
    try {
        std::vector<int> nk;
        int max_k = N;
        int max_n_pad = (N + 127) & ~127;
        auto add_nk = [&](int no, int ni) {
            if (no <= 0 || ni <= 0) return;
            for (size_t i = 0; i + 1 < nk.size(); i += 2) {
                if (nk[i] == no && nk[i + 1] == ni) return;
            }
            nk.push_back(no);
            nk.push_back(ni);
        };
        auto add_mat = [&](const muse_nvfp4_dense::Nvfp4Matrix& m) {
            if (!m.valid()) return;
            add_nk(m.n_out, m.n_in);
            max_n_pad = std::max(max_n_pad, m.n_out_pad128);
            max_k = std::max(max_k, m.n_in);
        };
        if (wq_nv4) {
            max_k = std::max({TAP_N, I, HQ, N});
            add_mat(s->fc);
            for (const auto& L : s->layers) {
                add_mat(L.qkv);
                add_mat(L.kv);
                add_mat(L.q);
                add_mat(L.k);
                add_mat(L.v);
                add_mat(L.o);
                add_mat(L.gate_up);
                add_mat(L.gate);
                add_mat(L.up);
                add_mat(L.down);
            }
        }
        if (s->head_bound && s->head.valid()) {
            add_mat(s->head);
        }
        std::vector<int> mb;
        auto add_mb = [&](int m) {
            if (m <= 0) return;
            if (std::find(mb.begin(), mb.end(), m) == mb.end()) mb.push_back(m);
        };
        add_mb(B_all);
        add_mb(std::min(M_head, 256));
        if (M_head > 256 && (M_head % 256) != 0) add_mb(M_head % 256);
        if (total_ctx > 0) add_mb(total_ctx);
        const int max_m = std::max({B_all, std::min(M_head, 256), total_ctx, 1024});
        const size_t prev_sb = s->ctx->scratch_bytes();
        s->ctx->prewarm(max_m, max_k, max_n_pad, nk.data(), static_cast<int>(nk.size() / 2),
                        mb.data(), static_cast<int>(mb.size()), stream, /*with_bf16=*/wq_nv4, /*n_slots=*/2,
                        /*allow_bench=*/false);
        if (wq_nv4) {
            if (B_all >= 8) s->ctx->ensure_bf16_plan(B_all, DYN_R, N, stream, /*allow_bench=*/false);
            if (M_head >= 8) s->ctx->ensure_bf16_plan(M_head, R, N, stream, /*allow_bench=*/false);
        }
        scratch_resized_out = (prev_sb != 0 && s->ctx->scratch_bytes() != prev_sb);
        return true;
    } catch (const std::exception& e) {
        err = std::string("dflash2_poly: prewarm_nv4_for_batch: ") + e.what();
        return false;
    }
#else
    (void) s; (void) wq_nv4; (void) N; (void) I; (void) HQ; (void) TAP_N; (void) DYN_R; (void) R;
    (void) B_all; (void) M_head; (void) total_ctx; (void) stream; (void) err;
    return true;
#endif
}

bool nv4_bf16_matmul_f32(Df2Nvfp4State* s, const void* w_bf16, const float* x, float* y,
                         int m, int n_out, int n_in, void* stream, int nv_slot) {
#if STRATA_DF2_NV4_CUDA
    if (!s || !s->ctx) return false;
    return s->ctx->bf16_matmul_f32(w_bf16, x, y, m, n_out, n_in, stream, nv_slot);
#else
    (void) s; (void) w_bf16; (void) x; (void) y; (void) m; (void) n_out; (void) n_in; (void) stream; (void) nv_slot;
    return false;
#endif
}

void nv4_matmul_fc(Df2Nvfp4State* s, const float* x, float* y, int m, void* stream, int nv_slot) {
#if STRATA_DF2_NV4_CUDA
    s->ctx->matmul(s->fc, x, y, m, stream, nv_slot);
#else
    (void) s; (void) x; (void) y; (void) m; (void) stream; (void) nv_slot;
#endif
}

void nv4_matmul_kv(Df2Nvfp4State* s, int l, const float* h_in, float* kv_tmp, float* kc, float* vc,
                   int m, int KV, void* stream, int nv_slot) {
#if STRATA_DF2_NV4_CUDA
    const auto& L = s->layers[static_cast<size_t>(l)];
    if (L.kv.valid() && kv_tmp != nullptr) {
        s->ctx->matmul(L.kv, h_in, kv_tmp, m, stream, nv_slot);
        muse_nvfp4_dense::split_2way(kv_tmp, kc, vc, m, KV, KV, stream);
    } else {
        s->ctx->matmul(L.k, h_in, kc, m, stream, nv_slot);
        s->ctx->matmul(L.v, h_in, vc, m, stream, nv_slot);
    }
#else
    (void) s; (void) l; (void) h_in; (void) kv_tmp; (void) kc; (void) vc; (void) m; (void) KV;
    (void) stream; (void) nv_slot;
#endif
}

void nv4_matmul_qkv(Df2Nvfp4State* s, int l, const float* xc, float* qkv_tmp, float* q, float* k, float* v,
                    int m, int HQ, int KV, void* stream, int nv_slot) {
#if STRATA_DF2_NV4_CUDA
    const auto& L = s->layers[static_cast<size_t>(l)];
    if (L.qkv.valid()) {
        s->ctx->matmul(L.qkv, xc, qkv_tmp, m, stream, nv_slot);
        muse_nvfp4_dense::split_qkv(qkv_tmp, q, k, v, m, HQ, KV, stream);
    } else {
        s->ctx->matmul(L.q, xc, q, m, stream, nv_slot);
        s->ctx->matmul(L.k, xc, k, m, stream, nv_slot);
        s->ctx->matmul(L.v, xc, v, m, stream, nv_slot);
    }
#else
    (void) s; (void) l; (void) xc; (void) qkv_tmp; (void) q; (void) k; (void) v; (void) m; (void) HQ; (void) KV;
    (void) stream; (void) nv_slot;
#endif
}

void nv4_matmul_o(Df2Nvfp4State* s, int l, const float* ao, float* o, int m, void* stream, int nv_slot) {
#if STRATA_DF2_NV4_CUDA
    s->ctx->matmul(s->layers[static_cast<size_t>(l)].o, ao, o, m, stream, nv_slot);
#else
    (void) s; (void) l; (void) ao; (void) o; (void) m; (void) stream; (void) nv_slot;
#endif
}

void nv4_matmul_gate_up_down(Df2Nvfp4State* s, int l, const float* xc, float* gate_buf, float* swi_buf,
                             float* mlp_out, int m, int I, void* stream, int nv_slot) {
#if STRATA_DF2_NV4_CUDA
    const auto& L = s->layers[static_cast<size_t>(l)];
    s->ctx->matmul(L.gate_up, xc, gate_buf, m, stream, nv_slot);
    s->ctx->swiglu_down(L.down, gate_buf, mlp_out, swi_buf, m, I, stream, nv_slot);
#else
    (void) s; (void) l; (void) xc; (void) gate_buf; (void) swi_buf; (void) mlp_out; (void) m; (void) I;
    (void) stream; (void) nv_slot;
#endif
}

void nv4_matmul_gate_up_sep(Df2Nvfp4State* s, int l, const float* xc, float* gate_buf, float* up_buf,
                            int m, void* stream, int nv_slot) {
#if STRATA_DF2_NV4_CUDA
    const auto& L = s->layers[static_cast<size_t>(l)];
    s->ctx->matmul(L.gate, xc, gate_buf, m, stream, nv_slot);
    s->ctx->matmul(L.up, xc, up_buf, m, stream, nv_slot);
#else
    (void) s; (void) l; (void) xc; (void) gate_buf; (void) up_buf; (void) m; (void) stream; (void) nv_slot;
#endif
}

void nv4_matmul_down(Df2Nvfp4State* s, int l, const float* swi_buf, float* mlp_out,
                     int m, void* stream, int nv_slot) {
#if STRATA_DF2_NV4_CUDA
    s->ctx->matmul(s->layers[static_cast<size_t>(l)].down, swi_buf, mlp_out, m, stream, nv_slot);
#else
    (void) s; (void) l; (void) swi_buf; (void) mlp_out; (void) m; (void) stream; (void) nv_slot;
#endif
}

void nv4_matmul_head(Df2Nvfp4State* s, const float* x, float* logits, int m, void* stream,
                     int nv_slot, bool head_f32) {
#if STRATA_DF2_NV4_CUDA
    s->ctx->matmul(s->head, x, logits, m, stream, nv_slot, head_f32);
#else
    (void) s; (void) x; (void) logits; (void) m; (void) stream; (void) nv_slot; (void) head_f32;
#endif
}

}  // namespace df2_nvfp4_detail

}  // namespace strata::poly
