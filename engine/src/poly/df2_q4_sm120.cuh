// src/poly/df2_q4_sm120.cuh - sm120-96g-linux DFlash2 Q4_0 split-K INT8 Tensor Core GEMM (tc_v8_sk_part).
//
// Replaces gemm_tc_kernel<true> / gemm4_rows_kernel on verified sm120-96g-linux (DF2 arena VRAM-resident on
// single device, autotune ON, gemm_tc ON, explicit STRATA_DF2_GEMM unset, main stream `st == cs`) for Q4_0
// matrices with ncols in [2..8], total_rows in [256..4095], (total_rows & 15) == 0, (n_in & 511) == 0, and
// pre-allocated deterministic partial buffer (+0 new env vars; STRATA_CUDA_AUTOTUNE=0 rolls back atomically).
// `mlp_gu` (total_rows >= 4096) stays on original gemm_tc_kernel<true> (1,446 GB/s > tc_v8_sk).
// Unmeasured tiers (sm_89, sm_121, Windows WDDM, HIP, SYCL, Metal), ncols == 1, ncols > 8, unaligned pointers,
// and non-main streams remain byte-identical.
//
// Root cause fixed (cold-L2 278 MB rotating 5-layer pool on RTX PRO 6000 Blackwell sm_120a):
//   DF2 Q4_0 weights are already packed into contiguous 8-row x 16-block (2,048 B = 64 x 32 B) tiles, yet:
//     1. gemm_tc_kernel<true> launches only 128/160 CTAs (< 188 SMs) for o_proj/mlp_down/qkv, with 4x redundant
//        LDG.E.128 reads across tig=0..3 and zero load-ahead across K tiles.
//     2. Back-to-back 31-launch Q4_0 sweeps evict activations/partials from L2 without L2::evict_first.
//   Measured A-B-A (BASE 261.60 us/round -> TC_V8_SK_4_PART 173.28 us/round, -88.32 us, +51.0%, 801.6 GB/s;
//   split-K accounts for -77.0 us and L2::evict_first for -9.5..-11.4 us; max_abs=7.63e-5 vs BASE).
//
// Recipe (deterministic partial buffer + sk_reduce_kernel, zero atomicAdd, zero cudaMemsetAsync):
//   - NT = 128 (4 warps), 16 rows x split_k CTAs (sk=4 for n_in>=6144 or total_rows<=512; sk=2 for qkv/o_proj).
//   - Blackwell 256-bit inline load (ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 -> LDG.E.NA.EFL2.256,
//     guarded on __CUDA_ARCH__ >= 1200 && __CUDACC_VER_MAJOR__ >= 13; NO createpolicy.fractional -> ODD_UR=0,
//     72 regs, STACK:0 LOCAL:0, 11,264 B smem). CUDA 12.x / pre-SM120 uses a 2x uint4 __ldg fallback.
//   - Per-CTA weight staging uses two 16B STS.128 stores (never 32B st.shared.v8), so alignas(16) SMEM suffices.
//   - PDL ordering: tc_v8_sk_part_kernel early-issues immutable weight loads before poly_pdl_wait() (right before
//     reading predecessor activations xq/xd) and omits poly_pdl_trigger() so sk_reduce_kernel's poly_pdl_wait()
//     strictly waits for all CTAs' `part` writes to complete.
//
// Exact 32B v8.b32 boundary safety proof:
//   For every segment sg in [0, segs.n), we check:
//     (sg.n_out & 15) == 0, ((uintptr_t(sg.q)) & 31u) == 0u, ((uintptr_t(sg.d)) & 3u) == 0u, (n_in & 511) == 0.
//   Hence every 16-row CTA lies strictly inside one segment `sg` with `row0 = row_g - sg.row0` a multiple of 16
//   (and of 8). Row stride in bytes is `n_in / 2` (multiple of 256), tile stride is 2048, intra-tile row stride
//   is 256, and per-lane offset is `l8 * 32` (`l8 in 0..7`), so every 32B read is 32B-aligned and lies strictly
//   inside `[sg.q, sg.q + sg.n_out * (n_in / 2))`. Scale stride `nb = n_in / 32` is a multiple of 16 `__half`, so
//   every `__half2` read is 4B-aligned and in-bounds.
#pragma once

#include "cuda_tier_query.hpp"

#if defined(STRATA_POLY_DF2_Q4_SM120_IMPL) && defined(__CUDACC__) && !defined(__HIPCC__) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
#include "poly_pdl.hpp"
#include <cuda_fp16.h>
#endif

#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::poly::df2_q4_sm120 {

inline constexpr int kMaxSplitK = 4;
inline constexpr int kMaxNcols = 8;

struct Df2Q4Seg {
    const void* q = nullptr;
    const void* d = nullptr;  // __half* (void* keeps pure host compilation free of CUDA headers)
    float* y = nullptr;
    int n_out = 0;
    int row0 = 0;
};

struct Df2Q4Segs {
    Df2Q4Seg s[3];
    int n = 0;
    int total_rows = 0;
};

inline std::atomic<uint64_t>& launch_counter_ref() noexcept {
    static std::atomic<uint64_t> c{0};
    return c;
}

inline uint64_t launch_count_for_test() noexcept {
    return launch_counter_ref().load(std::memory_order_relaxed);
}

inline void reset_launch_count_for_test() noexcept {
    launch_counter_ref().store(0, std::memory_order_relaxed);
}

/// Pure hardware tier predicate (DF2's own weight arena is 100% resident VRAM on the single drafter device).
template <typename Topo>
inline constexpr bool eligible_hw_pure(const Topo& topo) noexcept {
    return !topo.is_windows && !topo.is_wddm &&
           topo.sm_major == 12 && topo.sm_minor == 0 &&
           topo.total_vram_bytes >= (uint64_t(80) << 30);
}

/// Pure split-K selector: returns 0 when shape should stay on baseline gemm_tc_kernel<true> / gemm4_rows_kernel.
inline constexpr int choose_split_k(int total_rows, int n_in, int ncols) noexcept {
    if (ncols < 2 || ncols > kMaxNcols) return 0;
    if (total_rows < 256 || total_rows >= 4096) return 0;  // mlp_gu (>=4096) stays on baseline (1,446 GB/s)
    if ((total_rows & 15) != 0 || (n_in & 511) != 0 || n_in < 512) return 0;
    const int steps = n_in >> 9;  // n_in / 512
    if (n_in >= 6144 && (steps % 4) == 0) return 4;        // mlp_down (12->4), fc (20->4)
    if (total_rows <= 512 && (steps % 4) == 0) return 4;   // conv_proj / sel_proj (4->4)
    if ((steps % 2) == 0) return 2;                        // attn_qkv (2560x2048 -> 320 CTAs), o_proj (256 CTAs)
    return 0;
}

/// Pure segment alignment & bounds predicate.
inline bool eligible_segs(const Df2Q4Segs& segs, int n_in) noexcept {
    if (segs.n < 1 || segs.n > 3 || segs.total_rows <= 0 || (segs.total_rows & 15) != 0) return false;
    if ((n_in & 511) != 0 || n_in < 512) return false;
    int sum = 0;
    for (int i = 0; i < segs.n; ++i) {
        const Df2Q4Seg& sg = segs.s[i];
        if (sg.q == nullptr || sg.d == nullptr || sg.y == nullptr) return false;
        if (sg.n_out <= 0 || (sg.n_out & 15) != 0 || sg.row0 != sum) return false;
        if ((reinterpret_cast<uintptr_t>(sg.q) & 31u) != 0u) return false;
        if ((reinterpret_cast<uintptr_t>(sg.d) & 3u) != 0u) return false;
        sum += sg.n_out;
    }
    return sum == segs.total_rows;
}

#if defined(STRATA_POLY_DF2_Q4_SM120_IMPL) && defined(__CUDACC__) && !defined(__HIPCC__) && \
    !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)

struct u32x8 {
    uint32_t v[8];
};

__device__ __forceinline__ u32x8 ld_u8_evict(const void* p) {
    u32x8 o;
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 1200) && defined(__CUDACC_VER_MAJOR__) && (__CUDACC_VER_MAJOR__ >= 13)
    asm("ld.global.nc.L1::no_allocate.L2::evict_first.v8.b32 {%0,%1,%2,%3,%4,%5,%6,%7}, [%8];"
        : "=r"(o.v[0]), "=r"(o.v[1]), "=r"(o.v[2]), "=r"(o.v[3]),
          "=r"(o.v[4]), "=r"(o.v[5]), "=r"(o.v[6]), "=r"(o.v[7])
        : "l"(p));
#else
    const uint4* q = reinterpret_cast<const uint4*>(p);
    const uint4 a = __ldg(q);
    const uint4 b = __ldg(q + 1);
    o.v[0] = a.x; o.v[1] = a.y; o.v[2] = a.z; o.v[3] = a.w;
    o.v[4] = b.x; o.v[5] = b.y; o.v[6] = b.z; o.v[7] = b.w;
#endif
    return o;
}

__device__ __forceinline__ void mma_s8_m16n8k32(int32_t (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2,
                                                uint32_t a3, uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
        : "+r"(d[0]), "+r"(d[1]), "+r"(d[2]), "+r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}

__device__ __forceinline__ uint32_t u4x4_to_s8x4(uint32_t q) {
    return (q & 0x07070707u) | ((~q & 0x08080808u) * 0x1Fu);
}

__device__ __forceinline__ Df2Q4Seg df2_q4_pick(const Df2Q4Segs& segs, int row_g) {
    Df2Q4Seg sg = segs.s[0];
    if (segs.n > 1 && row_g >= segs.s[1].row0) sg = segs.s[1];
    if (segs.n > 2 && row_g >= segs.s[2].row0) sg = segs.s[2];
    return sg;
}

__global__ void __launch_bounds__(128)
tc_v8_sk_part_kernel(Df2Q4Segs segs, const int8_t* __restrict__ xq, const float* __restrict__ xd,
                     float* __restrict__ part, int n_in, int ncols, int split_k) {
#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ >= 800)
    __shared__ alignas(16) int8_t s_xq[8][512];
    __shared__ float s_xd[8][16];
    __shared__ alignas(16) uint8_t s_w[16 * 256];  // 4 KiB
    __shared__ alignas(16) __half s_d[16 * 16];    // 512 B
    __shared__ float s_out[4][16][8];

    const int tid = threadIdx.x;
    const int warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tig = lane & 3;
    const int t0 = 2 * tig, t1 = t0 + 1;
    const int row_g = static_cast<int>(blockIdx.x) * 16;
    if (row_g >= segs.total_rows) return;
    const Df2Q4Seg sg = df2_q4_pick(segs, row_g);
    const int row0 = row_g - sg.row0;
    const int nb = n_in >> 5, steps = nb >> 4;
    const int sk_id = static_cast<int>(blockIdx.y);
    const int st_per = steps / split_k;
    const int st0 = sk_id * st_per;
    const int st1 = st0 + st_per;

    const int r_in_w = lane >> 3, l8 = lane & 7;
    const int r_ld = warp * 4 + r_in_w;
    const uint8_t* q_src = static_cast<const uint8_t*>(sg.q) + (size_t) row0 * (n_in >> 1) +
                           (size_t) (r_ld >> 3) * 8u * (n_in >> 1) + (size_t) (r_ld & 7) * 256u +
                           (size_t) l8 * 32u;
    const __half* d_src = static_cast<const __half*>(sg.d) + (size_t) row0 * nb +
                          (size_t) (r_ld >> 3) * 8u * nb + (size_t) (r_ld & 7) * 16u + (size_t) l8 * 2u;
    uint4* s_w_dst = reinterpret_cast<uint4*>(s_w + r_ld * 256 + l8 * 32);

    // Early-issue st0 immutable weight load before pdl_wait() to hide cold GDDR7 latency.
    u32x8 w_cur = ld_u8_evict(q_src + (size_t) st0 * 2048u);
    __half2 d_cur = __ldg(reinterpret_cast<const __half2*>(d_src + (size_t) st0 * 128u));

    // Wait for predecessor kernel outputs (xq/xd). Do NOT call poly_pdl_trigger() here so
    // sk_reduce_kernel's poly_pdl_wait() strictly waits for all CTAs' `part` writes to finish.
    poly_pdl_wait();

    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const int n_in_i4 = n_in >> 4;
    const int4* xq4 = reinterpret_cast<const int4*>(xq);

    for (int st = st0; st < st1; ++st) {
        // Two 16B STS.128 stores (never 32B st.shared.v8).
        s_w_dst[0] = make_uint4(w_cur.v[0], w_cur.v[1], w_cur.v[2], w_cur.v[3]);
        s_w_dst[1] = make_uint4(w_cur.v[4], w_cur.v[5], w_cur.v[6], w_cur.v[7]);
        *reinterpret_cast<__half2*>(s_d + r_ld * 16 + l8 * 2) = d_cur;
        const int tot_i4 = ncols * 32;
        for (int i = tid; i < tot_i4; i += 128) {
            const int c = i >> 5, k4 = i & 31;
            *reinterpret_cast<int4*>(&s_xq[c][k4 * 16]) = xq4[(size_t) c * n_in_i4 + st * 32 + k4];
        }
        if (tid < ncols * 16) {
            const int c = tid >> 4, bi = tid & 15;
            s_xd[c][bi] = xd[(size_t) c * nb + st * 16 + bi];
        }
        if (st + 1 < st1) {
            w_cur = ld_u8_evict(q_src + (size_t) (st + 1) * 2048u);
            d_cur = __ldg(reinterpret_cast<const __half2*>(d_src + (size_t) (st + 1) * 128u));
        }
        __syncthreads();
#pragma unroll
        for (int s = 0; s < 4; ++s) {
            const int bi = warp + s * 4;
            const uint4 r0 = *reinterpret_cast<const uint4*>(s_w + g * 256 + bi * 16);
            const uint4 r1 = *reinterpret_cast<const uint4*>(s_w + (8 + g) * 256 + bi * 16);
            const uint32_t w0_lo = (tig < 2) ? r0.x : r0.y;
            const uint32_t w0_hi = (tig < 2) ? r0.z : r0.w;
            const uint32_t w1_lo = (tig < 2) ? r1.x : r1.y;
            const uint32_t w1_hi = (tig < 2) ? r1.z : r1.w;
            const int sh = (tig & 1) ? 4 : 0;
            const uint32_t a0 = u4x4_to_s8x4((w0_lo >> sh) & 0x0F0F0F0Fu);
            const uint32_t a2 = u4x4_to_s8x4((w0_hi >> sh) & 0x0F0F0F0Fu);
            const uint32_t a1 = u4x4_to_s8x4((w1_lo >> sh) & 0x0F0F0F0Fu);
            const uint32_t a3 = u4x4_to_s8x4((w1_hi >> sh) & 0x0F0F0F0Fu);
            const float dw0 = __half2float(s_d[g * 16 + bi]);
            const float dw1 = __half2float(s_d[(8 + g) * 16 + bi]);
            const uint32_t b0 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + tig * 4]) : 0u;
            const uint32_t b1 = (g < ncols) ? *reinterpret_cast<const uint32_t*>(&s_xq[g][bi * 32 + 16 + tig * 4]) : 0u;
            int32_t d[4] = {0, 0, 0, 0};
            mma_s8_m16n8k32(d, a0, a1, a2, a3, b0, b1);
            if (t0 < ncols) {
                const float dx0 = s_xd[t0][bi];
                acc[0] = fmaf(dw0 * dx0, static_cast<float>(d[0]), acc[0]);
                acc[2] = fmaf(dw1 * dx0, static_cast<float>(d[2]), acc[2]);
            }
            if (t1 < ncols) {
                const float dx1 = s_xd[t1][bi];
                acc[1] = fmaf(dw0 * dx1, static_cast<float>(d[1]), acc[1]);
                acc[3] = fmaf(dw1 * dx1, static_cast<float>(d[3]), acc[3]);
            }
        }
        __syncthreads();
    }

    s_out[warp][g][t0] = acc[0];
    s_out[warp][g][t1] = acc[1];
    s_out[warp][8 + g][t0] = acc[2];
    s_out[warp][8 + g][t1] = acc[3];
    __syncthreads();

    const int r = tid >> 3, c = tid & 7;
    if (c < ncols) {
        const float sum = (s_out[0][r][c] + s_out[1][r][c]) + (s_out[2][r][c] + s_out[3][r][c]);
        part[((size_t) sk_id * ncols + c) * segs.total_rows + row_g + r] = sum;
    }
#else
    (void) segs; (void) xq; (void) xd; (void) part; (void) n_in; (void) ncols; (void) split_k;
#endif
}

__global__ void __launch_bounds__(256)
tc_v8_sk_reduce_kernel(Df2Q4Segs segs, const float* __restrict__ part, int ncols, int split_k) {
    poly_pdl_wait();
    const int n_elems = ncols * segs.total_rows;
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n_elems) return;
    float s = 0.0f;
#pragma unroll 4
    for (int k = 0; k < split_k; ++k) s += part[(size_t) k * n_elems + i];
    const int c = i / segs.total_rows;
    const int row = i - c * segs.total_rows;
    const Df2Q4Seg sg = df2_q4_pick(segs, row);
    sg.y[(size_t) c * sg.n_out + (row - sg.row0)] = s;
}

/// Cached SM80+ PTX/cubin check for tc_v8_sk_part_kernel (prevents launching empty <SM80 stub if a pure sm_75
/// PTX binary is JIT-run on sm_120). Capture-safe and preserves pre-existing sticky CUDA errors.
inline bool tc_v8_sk_kernel_sm80_ready(cudaStream_t st, bool check_capture) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> state[64];  // 0 = unprobed, 1 = ready, -1 = unsupported
    const int cur = state[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    if (check_capture && st != nullptr) {
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            (void) cudaGetLastError();
            return false;
        }
    }
    cudaFuncAttributes fa{};
    const cudaError_t e = cudaFuncGetAttributes(&fa, tc_v8_sk_part_kernel);
    if (e != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const int next = (fa.ptxVersion >= 80 && fa.binaryVersion >= 80) ? 1 : -1;
    state[dev].store(next, std::memory_order_release);
    return next > 0;
}

inline bool eligible_hw(int dev) noexcept {
    if (dev < 0) return false;
    cuda_detail::cuda_tier_query_register_anchor();
    if (!cuda_detail::cuda_tier_is_sm120_96g_linux_hw(dev)) return false;
    int prev = dev;
    bool restore = false;
    if (cudaGetDevice(&prev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (prev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        restore = true;
    }
    const bool ready = tc_v8_sk_kernel_sm80_ready(nullptr, /*check_capture=*/false);
    if (restore && cudaSetDevice(prev) != cudaSuccess) {
        (void) cudaGetLastError();
    }
    return ready;
}

inline bool maybe_launch(bool hw_ok, bool autotune_on, bool gemm_tc_on, bool sm80, bool is_q4, bool on_main_stream,
                         const Df2Q4Segs& segs, const int8_t* xq, const float* xd,
                         float* part, size_t part_elems, int n_in, int ncols, cudaStream_t st) {
    if (!hw_ok || !autotune_on || !gemm_tc_on || !sm80 || !is_q4 || !on_main_stream) return false;
    if (xq == nullptr || xd == nullptr || (reinterpret_cast<uintptr_t>(xq) & 15u) != 0u) return false;
    const int sk = choose_split_k(segs.total_rows, n_in, ncols);
    if (sk <= 1) return false;
    if (!eligible_segs(segs, n_in)) return false;
    const size_t n_elems = static_cast<size_t>(ncols) * static_cast<size_t>(segs.total_rows);
    if (part == nullptr || part_elems < static_cast<size_t>(sk) * n_elems) return false;
    if (!tc_v8_sk_kernel_sm80_ready(st, /*check_capture=*/true)) return false;
    launch_counter_ref().fetch_add(1, std::memory_order_relaxed);
    const dim3 grid(static_cast<unsigned>(segs.total_rows / 16), static_cast<unsigned>(sk));
    poly_launch_pdl(tc_v8_sk_part_kernel, grid, dim3(128), 0, st, segs, xq, xd, part, n_in, ncols, sk);
    const dim3 rgrid(static_cast<unsigned>((n_elems + 255u) / 256u));
    poly_launch_pdl(tc_v8_sk_reduce_kernel, rgrid, dim3(256), 0, st, segs, part, ncols, sk);
    return true;
}

#endif  // STRATA_POLY_DF2_Q4_SM120_IMPL && CUDA

#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
/// Test bridge implemented in dflash2_poly.cu (avoids duplicating __global__ kernels across TUs).
bool maybe_launch_for_test(bool hw_ok, bool autotune_on, bool gemm_tc_on, bool sm80, bool is_q4, bool on_main_stream,
                           const Df2Q4Segs& segs, const int8_t* xq, const float* xd,
                           float* part, size_t part_elems, int n_in, int ncols, void* stream);
#endif

}  // namespace strata::poly::df2_q4_sm120
