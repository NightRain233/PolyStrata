// src/poly/q80_lm_head_tc.cu - Opt-in CUDA SM75+ raw Q8_0 x Q8_1 unmasked INT8 Tensor Core GEMM (m16n8k32 on SM80+, 4x m8n8k16 on SM75)
// (zero extra VRAM, 1x-read column-major grid for L2 weight sharing across column tiles, static SMEM <= 18 KiB).
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "q80_lm_head_tc.hpp"
#include "cuda_tier_query.hpp"
#include "poly_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

struct __align__(2) Q80Block {
    __half d;
    int8_t qs[32];
};
static_assert(sizeof(Q80Block) == 34, "Q80Block must be 34 bytes");

struct __align__(4) Q81Block {
    __half2 ds;  // .x = d, .y = s
    int8_t qs[32];
};
static_assert(sizeof(Q81Block) == 36 && offsetof(Q81Block, qs) == 4, "Q81Block must be 36 bytes");

std::atomic<int> g_override{-1};
std::atomic<int> g_kb8_smem_state[64];

constexpr int kW8Bytes = 8 * static_cast<int>(sizeof(Q80Block));   // 272 B = 17 * 16 B (68 words -> 0 BC)
constexpr int kW8Chunks = kW8Bytes / 16;                           // 17
constexpr int kX8Bytes = 8 * static_cast<int>(sizeof(Q81Block));   // 288 B = 18 * 16 B
constexpr int kX8Stride = 304;                                     // 19 * 16 B (76 words -> 0 BC)
constexpr int kX8Chunks = kX8Bytes / 16;                           // 18
constexpr size_t kKb8SmemBytes = static_cast<size_t>(2 * 64 * kW8Bytes + 2 * 64 * kX8Stride);  // 73,728 B

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
__device__ __forceinline__ uint32_t load_u32_b2(const int8_t* p, int idx) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(p) + 2 * idx;
    return static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 16);
}

#if __CUDA_ARCH__ >= 800
// Aligned 32-bit SMEM reader for Q80Block inside 16B-aligned 272B row slices:
//   - Even block index (0,2,4,6): blk_base is 4B-aligned, qs at +2 -> 2 aligned LDS.32 + 1-cycle PRMT.
//   - Odd  block index (1,3,5,7): blk_base is 2 mod 4, qs at +2 (4B-aligned) -> 1 single aligned LDS.32.
template <int BLOC>
__device__ __forceinline__ uint32_t load_q80_qs_smem(const uint8_t* blk_base, int idx) {
    if constexpr ((BLOC & 1) == 0) {
        const uint32_t* p32 = reinterpret_cast<const uint32_t*>(blk_base);
        return __byte_perm(p32[idx], p32[idx + 1], 0x5432);
    } else {
        return reinterpret_cast<const uint32_t*>(blk_base + 2)[idx];
    }
}

__device__ __forceinline__ unsigned smem_u32_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void cp16_ca(void* dst, const void* src) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                 :: "r"(smem_u32_addr(dst)), "l"(src) : "memory");
}

__device__ __forceinline__ void cp16_ca_zfill(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                 :: "r"(smem_u32_addr(dst)), "l"(src), "r"(valid ? 16 : 0) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}
#endif

__device__ __forceinline__ void mma_s8_m16n8k32(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
#if __CUDA_ARCH__ >= 800
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
#else
    // Turing sm_75: 4x native m8n8k16.row.col.s32.s8.s8.s32 -> bit-exact s32 parity with m16n8k32.
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n"
                 : "=r"(d[0]), "=r"(d[1]) : "r"(a0), "r"(b0), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[0]), "+r"(d[1]) : "r"(a2), "r"(b1));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%4,%4};\n"
                 : "=r"(d[2]), "=r"(d[3]) : "r"(a1), "r"(b0), "r"(0));
    asm volatile("mma.sync.aligned.m8n8k16.row.col.s32.s8.s8.s32 {%0,%1}, {%2}, {%3}, {%0,%1};\n"
                 : "+r"(d[2]), "+r"(d[3]) : "r"(a3), "r"(b1));
#endif
}
#endif

// Unmasked INT8 TC kernel directly over raw Q8_0 weights and Q8_1 activations:
//   - Grid: dim3(grid_cols, grid_rows) so all column tiles of the same output-row tile execute
//     concurrently and share Q8_0 weight rows 1x in L2.
//   - Staging: KB = 4 consecutive 32-element Q8 blocks (128 K-elements) per CTA barrier.
//   - Static SMEM <= 18 KiB across all 4 specializations (zero dynamic SMEM opt-in, graph-capture safe).
template <int WM, int WN, int NT, int KB>
__global__ void __launch_bounds__(32 * WM * WN, 2)
q80_wide_tc_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                   float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 750
    constexpr int BM = 16 * WM;
    constexpr int BN = 8 * WN * NT;
    constexpr int kThreads = 32 * WM * WN;
    static_assert(KB == 4, "KB must be 4 (128 K-elements per stage)");

    __shared__ uint32_t s_w_q[KB][BM][8];
    __shared__ float s_w_d[KB][BM];
    __shared__ uint32_t s_x_q[KB][BN][8];
    __shared__ float s_x_d[KB][BN];
    static_assert(sizeof(s_w_q) + sizeof(s_w_d) + sizeof(s_x_q) + sizeof(s_x_d) <= 18u * 1024u,
                  "q80_wide_tc_kernel static SMEM must stay <= 18 KiB");

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int wm = wp / WN;
    const int wn = wp % WN;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int row0 = static_cast<int>(blockIdx.y) * BM;
    const int col0 = static_cast<int>(blockIdx.x) * BN;
    const int w_row0 = row0 + wm * 16;
    const int w_col0 = col0 + wn * (8 * NT);
    const int nb = n_in >> 5;

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (int k0 = 0; k0 < nb; k0 += KB) {
        for (int idx = tid; idx < BM * KB * 8; idx += kThreads) {
            const int r = idx / (KB * 8);
            const int rem = idx - r * (KB * 8);
            const int kb = rem >> 3;
            const int widx = rem & 7;
            const int gr = min(row0 + r, n_out - 1);
            const Q80Block& blk = w[static_cast<size_t>(gr) * static_cast<size_t>(nb) + static_cast<size_t>(k0 + kb)];
            s_w_q[kb][r][widx] = load_u32_b2(blk.qs, widx);
            if (widx == 0) s_w_d[kb][r] = __half2float(blk.d);
        }
        for (int idx = tid; idx < BN * KB * 8; idx += kThreads) {
            const int c = idx / (KB * 8);
            const int rem = idx - c * (KB * 8);
            const int kb = rem >> 3;
            const int widx = rem & 7;
            const int gc = col0 + c;
            if (gc < ncols) {
                const Q81Block& blk =
                    x[static_cast<size_t>(gc) * static_cast<size_t>(nb) + static_cast<size_t>(k0 + kb)];
                s_x_q[kb][c][widx] = reinterpret_cast<const uint32_t*>(blk.qs)[widx];
                if (widx == 0) s_x_d[kb][c] = __low2float(blk.ds);
            } else {
                s_x_q[kb][c][widx] = 0u;
                if (widx == 0) s_x_d[kb][c] = 0.0f;
            }
        }
        __syncthreads();

        const int ra = wm * 16 + g;
        const int rb = ra + 8;
#pragma unroll
        for (int kb = 0; kb < KB; ++kb) {
            const uint32_t a0 = s_w_q[kb][ra][t];
            const uint32_t a2 = s_w_q[kb][ra][4 + t];
            const uint32_t a1 = s_w_q[kb][rb][t];
            const uint32_t a3 = s_w_q[kb][rb][4 + t];
            const float da = s_w_d[kb][ra];
            const float db = s_w_d[kb][rb];
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int cb = wn * (8 * NT) + 8 * nt;
                const uint32_t b0 = s_x_q[kb][cb + g][t];
                const uint32_t b1 = s_x_q[kb][cb + g][4 + t];
                int si[4];
                mma_s8_m16n8k32(si, a0, a1, a2, a3, b0, b1);
                const float dx0 = s_x_d[kb][cb + 2 * t];
                const float dx1 = s_x_d[kb][cb + 2 * t + 1];
                acc[nt][0] = fmaf(da * dx0, static_cast<float>(si[0]), acc[nt][0]);
                acc[nt][1] = fmaf(da * dx1, static_cast<float>(si[1]), acc[nt][1]);
                acc[nt][2] = fmaf(db * dx0, static_cast<float>(si[2]), acc[nt][2]);
                acc[nt][3] = fmaf(db * dx1, static_cast<float>(si[3]), acc[nt][3]);
            }
        }
        __syncthreads();
    }

    const int gr0 = w_row0 + g;
    const int gr1 = gr0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int c0 = w_col0 + 8 * nt + 2 * t;
        const int c1 = c0 + 1;
        if (gr0 < n_out) {
            if (c0 < ncols) y[static_cast<size_t>(c0) * static_cast<size_t>(n_out) + static_cast<size_t>(gr0)] = acc[nt][0];
            if (c1 < ncols) y[static_cast<size_t>(c1) * static_cast<size_t>(n_out) + static_cast<size_t>(gr0)] = acc[nt][1];
        }
        if (gr1 < n_out) {
            if (c0 < ncols) y[static_cast<size_t>(c0) * static_cast<size_t>(n_out) + static_cast<size_t>(gr1)] = acc[nt][2];
            if (c1 < ncols) y[static_cast<size_t>(c1) * static_cast<size_t>(n_out) + static_cast<size_t>(gr1)] = acc[nt][3];
        }
    }
#else
    (void) w;
    (void) x;
    (void) y;
    (void) n_in;
    (void) n_out;
    (void) ncols;
#endif
}

// 2-stage 16B cp.async.ca KB=8 (256 K-elements/stage, 73,728 B dynamic SMEM) raw Q8_0 x Q8_1 64x64 INT8 TC GEMM:
//   - Requires (n_in % 256) == 0 and 16B-aligned w and x so every 8-block Q8_0 (272 B) and Q8_1 (288 B) slice
//     transfers in coalesced 16B async chunks with zero SMEM bank conflicts.
//   - Uses native static_cast<float> (0-ULP, faster than software bit-hack on SM120, valid for full int32 range).
template <int WM, int WN, int NT>
__global__ void __launch_bounds__(32 * WM * WN, 1)
q80_wide_tc_kb8_kernel(const Q80Block* __restrict__ w, const Q81Block* __restrict__ x,
                       float* __restrict__ y, int n_in, int n_out, int ncols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 16 * WM;
    constexpr int BN = 8 * WN * NT;
    constexpr int kThreads = 32 * WM * WN;
    extern __shared__ __align__(128) uint8_t smem[];
    uint8_t* s_w = smem;
    uint8_t* s_x = smem + 2 * BM * kW8Bytes;

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int wm = wp / WN;
    const int wn = wp % WN;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int row0 = static_cast<int>(blockIdx.y) * BM;
    const int col0 = static_cast<int>(blockIdx.x) * BN;
    const int w_row0 = row0 + wm * 16;
    const int w_col0 = col0 + wn * (8 * NT);
    const int nb = n_in >> 5;
    const int nb8 = nb >> 3;
    const size_t w_row_bytes = static_cast<size_t>(nb) * sizeof(Q80Block);
    const size_t x_row_bytes = static_cast<size_t>(nb) * sizeof(Q81Block);
    const uint8_t* w_u8 = reinterpret_cast<const uint8_t*>(w);
    const uint8_t* x_u8 = reinterpret_cast<const uint8_t*>(x);

    auto issue = [&](int s, int st) {
        uint8_t* wd = s_w + st * (BM * kW8Bytes);
        uint8_t* xd = s_x + st * (BN * kX8Stride);
        const size_t w_koff = static_cast<size_t>(s) * kW8Bytes;
        const size_t x_koff = static_cast<size_t>(s) * kX8Bytes;
#pragma unroll
        for (int i = tid; i < BM * kW8Chunks; i += kThreads) {
            const int r = i / kW8Chunks;
            const int ch = i - r * kW8Chunks;
            const int gr = min(row0 + r, n_out - 1);
            cp16_ca(wd + r * kW8Bytes + ch * 16,
                    w_u8 + static_cast<size_t>(gr) * w_row_bytes + w_koff + ch * 16);
        }
#pragma unroll
        for (int i = tid; i < BN * kX8Chunks; i += kThreads) {
            const int c = i / kX8Chunks;
            const int ch = i - c * kX8Chunks;
            const int gc = col0 + c;
            const bool ok = (gc < ncols);
            cp16_ca_zfill(xd + c * kX8Stride + ch * 16,
                          x_u8 + static_cast<size_t>(ok ? gc : 0) * x_row_bytes + x_koff + ch * 16, ok);
        }
        cp_commit();
    };

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    if (nb8 > 0) issue(0, 0);

    for (int s = 0; s < nb8; ++s) {
        const int cur = s & 1;
        if (s + 1 < nb8) {
            issue(s + 1, cur ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const uint8_t* wd = s_w + cur * (BM * kW8Bytes);
        const uint8_t* xd = s_x + cur * (BN * kX8Stride);
        const uint8_t* pa_row = wd + (wm * 16 + g) * kW8Bytes;
        const uint8_t* pb_row = wd + (wm * 16 + g + 8) * kW8Bytes;

        auto do_kb = [&](auto kb_tag) {
            constexpr int KB_I = decltype(kb_tag)::value;
            const uint8_t* pa = pa_row + KB_I * static_cast<int>(sizeof(Q80Block));
            const uint8_t* pb = pb_row + KB_I * static_cast<int>(sizeof(Q80Block));
            const uint32_t a0 = load_q80_qs_smem<KB_I>(pa, t);
            const uint32_t a2 = load_q80_qs_smem<KB_I>(pa, 4 + t);
            const uint32_t a1 = load_q80_qs_smem<KB_I>(pb, t);
            const uint32_t a3 = load_q80_qs_smem<KB_I>(pb, 4 + t);
            const float da = __half2float(*reinterpret_cast<const __half*>(pa));
            const float db = __half2float(*reinterpret_cast<const __half*>(pb));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int cb = wn * (8 * NT) + 8 * nt;
                const Q81Block* xg = reinterpret_cast<const Q81Block*>(xd + (cb + g) * kX8Stride) + KB_I;
                const uint32_t b0 = reinterpret_cast<const uint32_t*>(xg->qs)[t];
                const uint32_t b1 = reinterpret_cast<const uint32_t*>(xg->qs)[4 + t];
                int si[4];
                mma_s8_m16n8k32(si, a0, a1, a2, a3, b0, b1);
                const float dx0 = __low2float(
                    (reinterpret_cast<const Q81Block*>(xd + (cb + 2 * t) * kX8Stride) + KB_I)->ds);
                const float dx1 = __low2float(
                    (reinterpret_cast<const Q81Block*>(xd + (cb + 2 * t + 1) * kX8Stride) + KB_I)->ds);
                acc[nt][0] = fmaf(da * dx0, static_cast<float>(si[0]), acc[nt][0]);
                acc[nt][1] = fmaf(da * dx1, static_cast<float>(si[1]), acc[nt][1]);
                acc[nt][2] = fmaf(db * dx0, static_cast<float>(si[2]), acc[nt][2]);
                acc[nt][3] = fmaf(db * dx1, static_cast<float>(si[3]), acc[nt][3]);
            }
        };

        do_kb(std::integral_constant<int, 0>{});
        do_kb(std::integral_constant<int, 1>{});
        do_kb(std::integral_constant<int, 2>{});
        do_kb(std::integral_constant<int, 3>{});
        do_kb(std::integral_constant<int, 4>{});
        do_kb(std::integral_constant<int, 5>{});
        do_kb(std::integral_constant<int, 6>{});
        do_kb(std::integral_constant<int, 7>{});
        if (s + 1 < nb8) __syncthreads();
    }

    const int gr0 = w_row0 + g;
    const int gr1 = gr0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int c0 = w_col0 + 8 * nt + 2 * t;
        const int c1 = c0 + 1;
        if (gr0 < n_out) {
            if (c0 < ncols) y[static_cast<size_t>(c0) * static_cast<size_t>(n_out) + static_cast<size_t>(gr0)] = acc[nt][0];
            if (c1 < ncols) y[static_cast<size_t>(c1) * static_cast<size_t>(n_out) + static_cast<size_t>(gr0)] = acc[nt][1];
        }
        if (gr1 < n_out) {
            if (c0 < ncols) y[static_cast<size_t>(c0) * static_cast<size_t>(n_out) + static_cast<size_t>(gr1)] = acc[nt][2];
            if (c1 < ncols) y[static_cast<size_t>(c1) * static_cast<size_t>(n_out) + static_cast<size_t>(gr1)] = acc[nt][3];
        }
    }
#else
    (void) w;
    (void) x;
    (void) y;
    (void) n_in;
    (void) n_out;
    (void) ncols;
#endif
}

// 1-pass 64x64 indexed raw Q8_0 x Q8_1 INT8 TC GEMM for curated draft heads (cols > 8, +0 B VRAM):
//   - Static SMEM = 35,328 B <= 48 KiB (zero dynamic opt-in, active/SM=2, graph-capture safe).
//   - Stages 2x64x272B W via 16B cp.async.ca; reads small X via L1/L2 __ldg(); zero K-split reduction.
template <int WM, int WN, int NT>
__global__ void __launch_bounds__(32 * WM * WN, 2)
q80_indexed_wide_tc_kernel(const Q80Block* __restrict__ w, const int32_t* __restrict__ ids,
                           const Q81Block* __restrict__ x, float* __restrict__ y,
                           int n_in, int count, int cols) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int BM = 16 * WM;
    constexpr int BN = 8 * WN * NT;
    constexpr int kThreads = 32 * WM * WN;
    __shared__ __align__(128) uint8_t s_w[2][BM][kW8Bytes];
    __shared__ const uint8_t* s_row[BM];
    static_assert(sizeof(s_w) + sizeof(s_row) <= 44u * 1024u,
                  "q80_indexed_wide_tc_kernel static SMEM must fit default 48 KiB without opt-in");

    const int tid = static_cast<int>(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int wm = wp / WN;
    const int wn = wp % WN;
    const int g = lane >> 2;
    const int t = lane & 3;

    const int row0 = static_cast<int>(blockIdx.y) * BM;
    const int col0 = static_cast<int>(blockIdx.x) * BN;
    const int w_row0 = row0 + wm * 16;
    const int w_col0 = col0 + wn * (8 * NT);
    const int nb = n_in >> 5;
    const int nb8 = nb >> 3;
    const size_t w_row_bytes = static_cast<size_t>(nb) * sizeof(Q80Block);
    const uint8_t* w_u8 = reinterpret_cast<const uint8_t*>(w);

    if (tid < BM) {
        const int gr = min(row0 + tid, count - 1);
        const int src_row = max(0, ids[gr]);
        s_row[tid] = w_u8 + static_cast<size_t>(src_row) * w_row_bytes;
    }
    __syncthreads();

    auto issue = [&](int s, int st) {
        const size_t w_koff = static_cast<size_t>(s) * kW8Bytes;
#pragma unroll
        for (int i = tid; i < BM * kW8Chunks; i += kThreads) {
            const int r = i / kW8Chunks;
            const int ch = i - r * kW8Chunks;
            cp16_ca(&s_w[st][r][ch * 16], s_row[r] + w_koff + ch * 16);
        }
        cp_commit();
    };

    float acc[NT][4];
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    if (nb8 > 0) issue(0, 0);

    for (int s = 0; s < nb8; ++s) {
        const int cur = s & 1;
        if (s + 1 < nb8) {
            issue(s + 1, cur ^ 1);
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const uint8_t* pa_row = s_w[cur][wm * 16 + g];
        const uint8_t* pb_row = s_w[cur][wm * 16 + g + 8];

        auto do_kb = [&](auto kb_tag) {
            constexpr int KB_I = decltype(kb_tag)::value;
            const int kbx = s * 8 + KB_I;
            const uint8_t* pa = pa_row + KB_I * static_cast<int>(sizeof(Q80Block));
            const uint8_t* pb = pb_row + KB_I * static_cast<int>(sizeof(Q80Block));
            const uint32_t a0 = load_q80_qs_smem<KB_I>(pa, t);
            const uint32_t a2 = load_q80_qs_smem<KB_I>(pa, 4 + t);
            const uint32_t a1 = load_q80_qs_smem<KB_I>(pb, t);
            const uint32_t a3 = load_q80_qs_smem<KB_I>(pb, 4 + t);
            const float da = __half2float(*reinterpret_cast<const __half*>(pa));
            const float db = __half2float(*reinterpret_cast<const __half*>(pb));
#pragma unroll
            for (int nt = 0; nt < NT; ++nt) {
                const int gc_base = w_col0 + 8 * nt;
                const int gc_g = gc_base + g;
                uint32_t b0 = 0u, b1 = 0u;
                if (gc_g < cols) {
                    const uint32_t* xq =
                        reinterpret_cast<const uint32_t*>(x[static_cast<size_t>(gc_g) * static_cast<size_t>(nb) + kbx].qs);
                    b0 = __ldg(xq + t);
                    b1 = __ldg(xq + 4 + t);
                }
                int si[4];
                mma_s8_m16n8k32(si, a0, a1, a2, a3, b0, b1);
                const int c0 = gc_base + 2 * t;
                const int c1 = c0 + 1;
                const float dx0 =
                    (c0 < cols) ? __low2float(__ldg(&x[static_cast<size_t>(c0) * static_cast<size_t>(nb) + kbx].ds)) : 0.0f;
                const float dx1 =
                    (c1 < cols) ? __low2float(__ldg(&x[static_cast<size_t>(c1) * static_cast<size_t>(nb) + kbx].ds)) : 0.0f;
                acc[nt][0] = fmaf(da * dx0, static_cast<float>(si[0]), acc[nt][0]);
                acc[nt][1] = fmaf(da * dx1, static_cast<float>(si[1]), acc[nt][1]);
                acc[nt][2] = fmaf(db * dx0, static_cast<float>(si[2]), acc[nt][2]);
                acc[nt][3] = fmaf(db * dx1, static_cast<float>(si[3]), acc[nt][3]);
            }
        };

        do_kb(std::integral_constant<int, 0>{});
        do_kb(std::integral_constant<int, 1>{});
        do_kb(std::integral_constant<int, 2>{});
        do_kb(std::integral_constant<int, 3>{});
        do_kb(std::integral_constant<int, 4>{});
        do_kb(std::integral_constant<int, 5>{});
        do_kb(std::integral_constant<int, 6>{});
        do_kb(std::integral_constant<int, 7>{});
        if (s + 1 < nb8) __syncthreads();
    }

    const int gr0 = w_row0 + g;
    const int gr1 = gr0 + 8;
#pragma unroll
    for (int nt = 0; nt < NT; ++nt) {
        const int c0 = w_col0 + 8 * nt + 2 * t;
        const int c1 = c0 + 1;
        if (gr0 < count) {
            if (c0 < cols) y[static_cast<size_t>(c0) * static_cast<size_t>(count) + static_cast<size_t>(gr0)] = acc[nt][0];
            if (c1 < cols) y[static_cast<size_t>(c1) * static_cast<size_t>(count) + static_cast<size_t>(gr0)] = acc[nt][1];
        }
        if (gr1 < count) {
            if (c0 < cols) y[static_cast<size_t>(c0) * static_cast<size_t>(count) + static_cast<size_t>(gr1)] = acc[nt][2];
            if (c1 < cols) y[static_cast<size_t>(c1) * static_cast<size_t>(count) + static_cast<size_t>(gr1)] = acc[nt][3];
        }
    }
#else
    (void) w;
    (void) ids;
    (void) x;
    (void) y;
    (void) n_in;
    (void) count;
    (void) cols;
#endif
}

bool ensure_kb8_smem_ready(cudaStream_t st) noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    const int cur = g_kb8_smem_state[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;

    // Never call cudaFuncSetAttribute during active CUDA Graph capture; fall back cleanly without poisoning cache.
    if (st != nullptr) {
        cudaStreamCaptureStatus cap_status = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap_status) == cudaSuccess && cap_status != cudaStreamCaptureStatusNone) {
            return false;
        }
        (void) cudaGetLastError();
    }

    int max_optin = 0;
    if (cudaDeviceGetAttribute(&max_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        static_cast<size_t>(max_optin) < kKb8SmemBytes) {
        (void) cudaGetLastError();
        g_kb8_smem_state[dev].store(-1, std::memory_order_release);
        return false;
    }

    cudaFuncAttributes fa{};
    const cudaError_t attr_err = cudaFuncGetAttributes(&fa, q80_wide_tc_kb8_kernel<4, 2, 4>);
    if (attr_err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        return false;
    }
    if (attr_err != cudaSuccess || fa.ptxVersion < 80 || fa.binaryVersion < 80) {
        (void) cudaGetLastError();
        g_kb8_smem_state[dev].store(-1, std::memory_order_release);
        return false;
    }

    const cudaError_t set_err = cudaFuncSetAttribute(
        q80_wide_tc_kb8_kernel<4, 2, 4>, cudaFuncAttributeMaxDynamicSharedMemorySize,
        static_cast<int>(kKb8SmemBytes));
    if (set_err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        return false;
    }
    if (set_err != cudaSuccess) {
        (void) cudaGetLastError();
        g_kb8_smem_state[dev].store(-1, std::memory_order_release);
        return false;
    }
    (void) cudaFuncSetAttribute(q80_wide_tc_kb8_kernel<4, 2, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaGetLastError();
    g_kb8_smem_state[dev].store(1, std::memory_order_release);
    return true;
}

bool device_is_sm80_q80_wide_tc() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> sm_cache[64];
    if (dev < 64) {
        const int cached = sm_cache[dev].load(std::memory_order_acquire);
        if (cached != 0) return cached == 2;
    }

    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (major * 10 + minor < 75) {
        if (dev < 64) sm_cache[dev].store(1, std::memory_order_release);
        return false;
    }

    const void* const fns[4] = {
        reinterpret_cast<const void*>(q80_wide_tc_kernel<4, 1, 2, 4>),
        reinterpret_cast<const void*>(q80_wide_tc_kernel<4, 2, 2, 4>),
        reinterpret_cast<const void*>(q80_wide_tc_kernel<4, 2, 3, 4>),
        reinterpret_cast<const void*>(q80_wide_tc_kernel<4, 2, 4, 4>),
    };
    for (int i = 0; i < 4; ++i) {
        cudaFuncAttributes fa{};
        const cudaError_t err = cudaFuncGetAttributes(&fa, fns[i]);
        if (err == cudaErrorStreamCaptureUnsupported) {
            (void) cudaGetLastError();
            return false;  // do not poison cache during active stream capture
        }
        if (err != cudaSuccess || fa.ptxVersion < 75 || fa.binaryVersion < 75) {
            (void) cudaGetLastError();
            if (dev < 64) sm_cache[dev].store(1, std::memory_order_release);
            return false;
        }
    }
    if (dev < 64) sm_cache[dev].store(2, std::memory_order_release);
    return true;
}

bool device_is_sm80_q80_indexed_wide_tc() noexcept {
    int dev = -1;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> sm80_cache[64];
    if (dev < 64) {
        const int cached = sm80_cache[dev].load(std::memory_order_acquire);
        if (cached != 0) return cached == 2;
    }

    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (major < 8) {
        if (dev < 64) sm80_cache[dev].store(1, std::memory_order_release);
        return false;
    }

    cudaFuncAttributes fa{};
    const cudaError_t err = cudaFuncGetAttributes(&fa, q80_indexed_wide_tc_kernel<4, 2, 4>);
    if (err == cudaErrorStreamCaptureUnsupported) {
        (void) cudaGetLastError();
        return false;
    }
    if (err != cudaSuccess || fa.ptxVersion < 80 || fa.binaryVersion < 80) {
        (void) cudaGetLastError();
        if (dev < 64) sm80_cache[dev].store(1, std::memory_order_release);
        return false;
    }
    if (dev < 64) sm80_cache[dev].store(2, std::memory_order_release);
    return true;
}

}  // namespace

bool cuda_q80_wide_tc_enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov < 0) {
        if (!cuda_detail::cuda_autotune_enabled()) return false;
        static const int env = []() noexcept {
            const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_Q80_WIDE_TC");
            if (!v) return -1;
            return parse_cuda_q80_wide_tc_env(v) ? 1 : 0;
        }();
        const bool want = (env >= 0) ? (env != 0) : STRATA_CUDA_TIER_BOOL("cuda_q80_wide_tc");
        if (!want) return false;
    }
    return device_is_sm80_q80_wide_tc();
}

void cuda_q80_wide_tc_override(int mode) noexcept {
    g_override.store(mode, std::memory_order_relaxed);
}

void cuda_q80_wide_tc_warm() noexcept {
    if (cuda_q80_wide_tc_enabled()) {
        (void) device_is_sm80_q80_wide_tc();
        (void) device_is_sm80_q80_indexed_wide_tc();
        (void) ensure_kb8_smem_ready(nullptr);
    }
}

bool try_cuda_q80_wide_tc(const void* w, const void* x_q8_1, float* y,
                          int n_in, int n_out, int ncols, void* stream) {
    if (!cuda_q80_wide_tc_fit(w, x_q8_1, y, n_in, n_out, ncols)) return false;
    if (!device_is_sm80_q80_wide_tc()) return false;

    const auto* wb = static_cast<const Q80Block*>(w);
    const auto* xb = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid_rows = static_cast<unsigned>((n_out + 63) / 64);

    if (ncols > 32 && (n_in % 256) == 0 &&
        ((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) &&
        ((reinterpret_cast<uintptr_t>(x_q8_1) & 15u) == 0u) &&
        ensure_kb8_smem_ready(st)) {
        const unsigned grid_cols = static_cast<unsigned>((ncols + 63) / 64);
        q80_wide_tc_kb8_kernel<4, 2, 4><<<dim3(grid_cols, grid_rows), 256, kKb8SmemBytes, st>>>(
            wb, xb, y, n_in, n_out, ncols);
    } else if (ncols <= 16) {
        q80_wide_tc_kernel<4, 1, 2, 4><<<dim3(1u, grid_rows), 128, 0, st>>>(wb, xb, y, n_in, n_out, ncols);
    } else if (ncols <= 32) {
        q80_wide_tc_kernel<4, 2, 2, 4><<<dim3(1u, grid_rows), 256, 0, st>>>(wb, xb, y, n_in, n_out, ncols);
    } else if (ncols <= 48) {
        q80_wide_tc_kernel<4, 2, 3, 4><<<dim3(1u, grid_rows), 256, 0, st>>>(wb, xb, y, n_in, n_out, ncols);
    } else {
        const unsigned grid_cols = static_cast<unsigned>((ncols + 63) / 64);
        q80_wide_tc_kernel<4, 2, 4, 4><<<dim3(grid_cols, grid_rows), 256, 0, st>>>(wb, xb, y, n_in, n_out, ncols);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("q80_wide_tc launch failed: ") + cudaGetErrorString(err));
    }
    return true;
}

bool try_cuda_q80_indexed_wide_tc(const void* w, const int32_t* ids, const void* x_q8_1,
                                  float* y, int n_in, int count, int cols, void* stream) {
    if (!cuda_q80_wide_tc_enabled()) return false;
    if (!device_is_sm80_q80_indexed_wide_tc()) return false;
    if (!cuda_q80_indexed_wide_tc_fit(w, ids, x_q8_1, y, n_in, count, cols)) return false;

    const auto* wb = static_cast<const Q80Block*>(w);
    const auto* xb = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid_cols = static_cast<unsigned>((cols + 63) / 64);
    const unsigned grid_rows = static_cast<unsigned>((count + 63) / 64);
    q80_indexed_wide_tc_kernel<4, 2, 4><<<dim3(grid_cols, grid_rows), 256, 0, st>>>(
        wb, ids, xb, y, n_in, count, cols);
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("q80_indexed_wide_tc launch failed: ") + cudaGetErrorString(err));
    }
    return true;
}

}  // namespace strata::poly

#endif  // !STRATA_USE_HIP && !STRATA_HIP_GFX906 && !__HIP_PLATFORM_AMD__ && !__HIPCC__ && !STRATA_GPU_METAL && !STRATA_GPU_SYCL
