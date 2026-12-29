// src/poly/q80_lm_head_tc.cu - Opt-in CUDA SM80+ raw Q8_0 x Q8_1 unmasked INT8 Tensor Core GEMM
// (zero extra VRAM, 1x-read column-major grid for L2 weight sharing across column tiles, static SMEM <= 18 KiB).
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && \
    !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "q80_lm_head_tc.hpp"
#include "cuda_hw_topo.hpp"
#include "poly_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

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

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t load_u32_b2(const int8_t* p, int idx) {
    const uint16_t* s = reinterpret_cast<const uint16_t*>(p) + 2 * idx;
    return static_cast<uint32_t>(s[0]) | (static_cast<uint32_t>(s[1]) << 16);
}

__device__ __forceinline__ void mma_s8_m16n8k32(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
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
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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

    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (major < 8) {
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
        if (err != cudaSuccess || fa.ptxVersion < 80 || fa.binaryVersion < 80) {
            (void) cudaGetLastError();
            if (dev < 64) sm_cache[dev].store(1, std::memory_order_release);
            return false;
        }
    }
    if (dev < 64) sm_cache[dev].store(2, std::memory_order_release);
    return true;
}

}  // namespace

bool cuda_q80_wide_tc_enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov < 0) {
        if (!cuda_detail::cuda_autotune_enabled()) return false;
        static const bool env = []() noexcept {
            return parse_cuda_q80_wide_tc_env(strata::poly::env::env_str("STRATA_POLY_CUDA_Q80_WIDE_TC"));
        }();
        if (!env) return false;
    }
    return device_is_sm80_q80_wide_tc();
}

void cuda_q80_wide_tc_override(int mode) noexcept {
    g_override.store(mode, std::memory_order_relaxed);
}

void cuda_q80_wide_tc_warm() noexcept {
    if (cuda_q80_wide_tc_enabled()) (void) device_is_sm80_q80_wide_tc();
}

bool try_cuda_q80_wide_tc(const void* w, const void* x_q8_1, float* y,
                          int n_in, int n_out, int ncols, void* stream) {
    if (!cuda_q80_wide_tc_fit(w, x_q8_1, y, n_in, n_out, ncols)) return false;
    if (!device_is_sm80_q80_wide_tc()) return false;

    const auto* wb = static_cast<const Q80Block*>(w);
    const auto* xb = static_cast<const Q81Block*>(x_q8_1);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);
    const unsigned grid_rows = static_cast<unsigned>((n_out + 63) / 64);

    if (ncols <= 16) {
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

}  // namespace strata::poly

#endif  // !STRATA_USE_HIP && !STRATA_HIP_GFX906 && !__HIP_PLATFORM_AMD__ && !__HIPCC__ && !STRATA_GPU_METAL && !STRATA_GPU_SYCL
