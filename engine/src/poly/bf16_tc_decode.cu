// src/poly/bf16_tc_decode.cu - Opt-in SM80+ BF16 Tensor Core warp-split-K decode kernel for wide BF16
// dense projections (single and paired matrices, rows = 8..64, zero extra VRAM/scratch, CUDA Graph safe).
#if !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "bf16_tc_decode.hpp"
#include "cuda_hw_topo.hpp"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr int kBM = 16;
constexpr int kBK = 64;
constexpr int kBKPad = kBK + 8;         // 72 uint16_t = 144 B (16-byte aligned; 36 u32 words -> 0-way bank conflicts)
constexpr int kBKPadU32 = kBKPad / 2;   // 36 uint32_t words per row

std::atomic<int> g_override{-1};

// Single + paired BF16 Tensor Core decode kernel:
//   - Each CTA covers 16 output rows of either W1 (blockIdx.x < b1) or W2 (blockIdx.x >= b1),
//     reading weights once for all rows <= BN_TILE (up to 64).
//   - NW_K warps split K in strides of NW_K * 64 with independent per-warp shared staging tiles
//     (zero CTA barriers inside the K-loop), then reduce partial FP32 sums in shared memory
//     unioned over the staging tiles (static SMEM <= 27 KiB across all 4 specializations).
template <int BN_TILE, int NW_K>
__global__ void __launch_bounds__(32 * NW_K)
bf16_tc_decode_m16_sk_kernel(const uint16_t* __restrict__ w1,
                             const uint16_t* __restrict__ w2,
                             const float* __restrict__ x,
                             float* __restrict__ y1,
                             float* __restrict__ y2,
                             int n_in, int n_out1, int n_out2, int b1, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(BN_TILE == 8 || BN_TILE == 16 || BN_TILE == 32 || BN_TILE == 64, "BN_TILE");
    static_assert(NW_K == 2 || NW_K == 4, "NW_K");
    constexpr int kThreads = 32 * NW_K;
    constexpr int kNTiles = BN_TILE / 8;

    struct SmemStage {
        uint16_t sw[NW_K][kBM][kBKPad];
        uint16_t sx[NW_K][BN_TILE][kBKPad];
    };
    union SmemBuf {
        SmemStage stage;
        float red[NW_K][BN_TILE][kBM];
    };
    static_assert(sizeof(SmemBuf) <= 44u * 1024u, "static SMEM must fit default 48 KiB without opt-in");
    __shared__ alignas(16) SmemBuf smem;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int q = lane & 3;

    const bool second = static_cast<int>(blockIdx.x) >= b1;
    const int o0 = (second ? static_cast<int>(blockIdx.x) - b1 : static_cast<int>(blockIdx.x)) << 4;
    const int n_out = second ? n_out2 : n_out1;
    const uint16_t* __restrict__ w_base = second ? w2 : w1;
    float* __restrict__ y_base = second ? y2 : y1;

    uint16_t (*sw)[kBKPad] = smem.stage.sw[warp];
    uint16_t (*sx)[kBKPad] = smem.stage.sx[warp];
    const uint32_t* sw32 = reinterpret_cast<const uint32_t*>(&sw[0][0]);
    const uint32_t* sx32 = reinterpret_cast<const uint32_t*>(&sx[0][0]);

    float acc[kNTiles][4];
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        acc[nt][0] = 0.0f;
        acc[nt][1] = 0.0f;
        acc[nt][2] = 0.0f;
        acc[nt][3] = 0.0f;
    }

    for (int k0 = warp * kBK; k0 < n_in; k0 += NW_K * kBK) {
        // Cooperative warp load of W tile [16, 64] BF16 (128 x uint4 = 4 per lane, coalesced 128 B/row).
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = (i << 5) + lane;
            const int r = idx >> 3;
            const int c8 = idx & 7;
            uint4 v = make_uint4(0u, 0u, 0u, 0u);
            if (o0 + r < n_out) {
                v = *reinterpret_cast<const uint4*>(
                    w_base + static_cast<size_t>(o0 + r) * static_cast<size_t>(n_in) + k0 + (c8 << 3));
            }
            *reinterpret_cast<uint4*>(&sw[r][c8 << 3]) = v;
        }

        // Cooperative warp load of X tile [BN_TILE, 64] FP32 -> BF16 RNE (16 lanes/row, coalesced float4).
        constexpr int kXIters = BN_TILE / 2;
#pragma unroll 4
        for (int i = 0; i < kXIters; ++i) {
            const int idx = (i << 5) + lane;
            const int c = idx >> 4;
            const int c4 = idx & 15;
            uint2 v = make_uint2(0u, 0u);
            if (c < rows) {
                const float4 f = *reinterpret_cast<const float4*>(
                    x + static_cast<size_t>(c) * static_cast<size_t>(n_in) + k0 + (c4 << 2));
                const __nv_bfloat162 bf0 = __floats2bfloat162_rn(f.x, f.y);
                const __nv_bfloat162 bf1 = __floats2bfloat162_rn(f.z, f.w);
                v.x = *reinterpret_cast<const uint32_t*>(&bf0);
                v.y = *reinterpret_cast<const uint32_t*>(&bf1);
            }
            *reinterpret_cast<uint2*>(&sx[c][c4 << 2]) = v;
        }

        __syncwarp();

        // Four m16n8k16 BF16 Tensor Core steps covering kBK = 64.
#pragma unroll
        for (int kk = 0; kk < 4; ++kk) {
            const int k32 = kk * 8 + q;
            const uint32_t a0 = sw32[g * kBKPadU32 + k32];
            const uint32_t a1 = sw32[(g + 8) * kBKPadU32 + k32];
            const uint32_t a2 = sw32[g * kBKPadU32 + k32 + 4];
            const uint32_t a3 = sw32[(g + 8) * kBKPadU32 + k32 + 4];

#pragma unroll
            for (int nt = 0; nt < kNTiles; ++nt) {
                const int row_x = nt * 8 + g;
                const uint32_t b0 = sx32[row_x * kBKPadU32 + k32];
                const uint32_t b1 = sx32[row_x * kBKPadU32 + k32 + 4];
                asm volatile(
                    "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
                    "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                    : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                    : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
            }
        }

        __syncwarp();
    }

    __syncthreads();

    // Scatter per-warp partial sums into smem.red[warp][c][r].
#pragma unroll
    for (int nt = 0; nt < kNTiles; ++nt) {
        const int n_col = nt * 8 + q * 2;
        smem.red[warp][n_col][g] = acc[nt][0];
        smem.red[warp][n_col + 1][g] = acc[nt][1];
        smem.red[warp][n_col][g + 8] = acc[nt][2];
        smem.red[warp][n_col + 1][g + 8] = acc[nt][3];
    }

    __syncthreads();

    // Coalesced reduction across NW_K warps and FP32 output store to y_base[c * n_out + o0 + r].
    constexpr int kTotalOut = kBM * BN_TILE;
    for (int idx = tid; idx < kTotalOut; idx += kThreads) {
        const int c = idx >> 4;
        const int r = idx & 15;
        if (o0 + r < n_out && c < rows) {
            float sum = smem.red[0][c][r];
#pragma unroll
            for (int w = 1; w < NW_K; ++w) {
                sum += smem.red[w][c][r];
            }
            y_base[static_cast<size_t>(c) * static_cast<size_t>(n_out) + static_cast<size_t>(o0 + r)] = sum;
        }
    }
#else
    (void) w1;
    (void) w2;
    (void) x;
    (void) y1;
    (void) y2;
    (void) n_in;
    (void) n_out1;
    (void) n_out2;
    (void) b1;
    (void) rows;
#endif
}

bool device_is_sm80() noexcept {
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
        reinterpret_cast<const void*>(bf16_tc_decode_m16_sk_kernel<8, 4>),
        reinterpret_cast<const void*>(bf16_tc_decode_m16_sk_kernel<16, 4>),
        reinterpret_cast<const void*>(bf16_tc_decode_m16_sk_kernel<32, 4>),
        reinterpret_cast<const void*>(bf16_tc_decode_m16_sk_kernel<64, 2>),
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

bool cuda_bf16_tc_decode_enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov == 0) return false;
    if (ov < 0) {
        static const int env = []() noexcept {
            const char* v = std::getenv("STRATA_POLY_CUDA_BF16_TC_DECODE");
            if (!v || !*v) return -1;
            return (v[0] == '1' && parse_cuda_bf16_tc_decode_env(v)) ? 1 : 0;
        }();
        const bool want =
            (env >= 0)
                ? (env != 0)
#if !defined(STRATA_HIP_GFX906)
                : cuda_detail::active_cuda_tier_defaults().cuda_bf16_tc_decode;
#else
                : false;
#endif
        if (!want) return false;
    }
    return device_is_sm80();
}

void cuda_bf16_tc_decode_override(int mode) noexcept {
    g_override.store(mode, std::memory_order_relaxed);
}

void cuda_bf16_tc_decode_warm() noexcept {
    if (cuda_bf16_tc_decode_enabled()) (void) device_is_sm80();
}

bool try_cuda_bf16_tc_decode(const uint16_t* w1, const uint16_t* w2, const float* x,
                             float* y1, float* y2, int n_in, int n_out1, int n_out2,
                             int rows, void* stream) {
    if (!cuda_bf16_tc_decode_fit(w1, w2, x, n_in, n_out1, n_out2, rows)) return false;
    if ((n_out1 > 0 && y1 == nullptr) || (n_out2 > 0 && y2 == nullptr)) return false;
    if (!device_is_sm80()) return false;

    const int b1 = (n_out1 + 15) >> 4;
    const int b2 = (n_out2 + 15) >> 4;
    const unsigned grid_x = static_cast<unsigned>(b1 + b2);
    const cudaStream_t st = static_cast<cudaStream_t>(stream);

    if (rows <= 8) {
        bf16_tc_decode_m16_sk_kernel<8, 4><<<grid_x, 128, 0, st>>>(
            w1, w2, x, y1, y2, n_in, n_out1, n_out2, b1, rows);
    } else if (rows <= 16) {
        bf16_tc_decode_m16_sk_kernel<16, 4><<<grid_x, 128, 0, st>>>(
            w1, w2, x, y1, y2, n_in, n_out1, n_out2, b1, rows);
    } else if (rows <= 32) {
        bf16_tc_decode_m16_sk_kernel<32, 4><<<grid_x, 128, 0, st>>>(
            w1, w2, x, y1, y2, n_in, n_out1, n_out2, b1, rows);
    } else {
        bf16_tc_decode_m16_sk_kernel<64, 2><<<grid_x, 64, 0, st>>>(
            w1, w2, x, y1, y2, n_in, n_out1, n_out2, b1, rows);
    }
    const cudaError_t err = cudaGetLastError();
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string("bf16_tc_decode launch failed: ") + cudaGetErrorString(err));
    }
    return true;
}

}  // namespace strata::poly

#endif  // !STRATA_USE_HIP && !__HIP_PLATFORM_AMD__ && !__HIPCC__ && !STRATA_GPU_METAL && !STRATA_GPU_SYCL
