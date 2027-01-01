// src/poly/moe_iq2_tc.cu - Opt-in CUDA SM80+ IQ2_XS/IQ2_S/IQ3_XXS fused MoE prefill Tensor Core kernels.
//
// Strictly SM80+ portable PTX (cp.async, ldmatrix.m8n8.{x2,x4}, mma.sync.m16n8k32, mma.sync.m16n8k16),
// static SMEM <= 48 KiB (2 CTA/SM, zero opt-in SMEM), zero host sync, zero hot-path cudaMalloc (CUDA Graph safe):
//   - gu_iq2xs_tc_64_k<N_SB_FIXED>        (128T, TILE_CN=64,  27,040 B SMEM, m16n8k16, exact 0-ULP expf SwiGLU+Q8_1)
//   - gu_iq2s_tc_64_k<N_SB_FIXED>         (128T, TILE_CN=64,  31,008 B SMEM, m16n8k16, exact 0-ULP expf SwiGLU+Q8_1)
//   - dn_iq2s_scatter_64_k<N_SB_FIXED>    (128T, TILE_CN=64,  30,752 B SMEM, m16n8k16, avg rows/expert <= 64)
//   - dn_iq2s_scatter_128_k<N_SB_FIXED>   (256T, TILE_CN=128, 47,136 B SMEM, m16n8k16, avg rows/expert > 64)
//   - dn_iq3xxs_scatter_64_k<N_SB_FIXED>  (128T, TILE_CN=64,  25,760 B SMEM, m16n8k32, avg rows/expert <= 64)
//   - dn_iq3xxs_scatter_128_k<N_SB_FIXED> (256T, TILE_CN=128, 39,328 B SMEM, m16n8k32, avg rows/expert > 64)
#include "moe_iq2_tc.hpp"
#include "cuda_tier_query.hpp"
#include "poly_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#define GGML_COMMON_IMPL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::poly::moe_iq2_tc {
namespace {

constexpr int kTypeIq2Xs = 17;
constexpr int kTypeIq3Xxs = 18;
constexpr int kTypeIq2S = 22;

constexpr int kIq2xsSbBytes = 74;
constexpr int kIq2sSbBytes = 82;
constexpr int kIq3xxsSbBytes = 98;

constexpr int kMaxDevs = 64;
constexpr int kMaxGridY = 65535;

constexpr int kSbVals = 256;
constexpr int kSubVals = 32;
constexpr int kXSubs = 4;
constexpr int kXLd = kXSubs * 8 + 4;           // 36 uint32_t (144 B/row, bank-conflict free for ldmatrix)

// 64-row tile (4M x 1N, 128T) layout constants
constexpr int kTileCn64 = 64;
constexpr int kXdStr64 = kTileCn64 / 2 + 1;    // 33 float2 pairs/sub-block
constexpr int kEpStr64 = 33;                   // GU epilogue: float[2][64][33] = 16,896 B
constexpr int kDnEpStr64 = 65;                 // DN scatter epilogue: float[64][65] = 16,640 B

// Raw superblock staging strides (16B-aligned, covering max even s_off=14 + sb_bytes)
constexpr int kIq2xsChunks = 6;                // 6 * 16 = 96 B >= 14 + 74 = 88 B
constexpr int kIq2xsRawStride = 96;
constexpr int kIq2sChunks = 6;                 // 6 * 16 = 96 B == 14 + 82 = 96 B
constexpr int kIq2sRawStride = 96;
constexpr int kIq3xxsChunks = 7;               // 7 * 16 = 112 B == 14 + 98 = 112 B
constexpr int kIq3xxsRawStride = 112;

// 128-row tile (2M x 4N, 256T, TILES_A=2) layout constants
constexpr int kTileCn128 = 128;
constexpr int kWLd = kXSubs * 8 + 4;           // 36 uint32_t (144 B/row -> 9,216 B)
constexpr int kWsmStr = 6;                     // 6 float2/row (48 B, 16B-aligned -> 3,072 B)
constexpr int kWsStr = 5;                      // 5 float/row (odd stride -> 0 bank conflicts, 1,280 B)
constexpr int kXdStr128 = kTileCn128 / 2 + 1;  // 65 float2 pairs/sub-block (2,080 B)
constexpr int kDnEpStr128 = 65;                // DN scatter epilogue: float[128][65] = 33,280 B

union GuIq2xsSmem64 {
    struct Main {
        alignas(16) uint8_t  s_raw[2][64][kIq2xsRawStride];  // 12,288 B
        alignas(16) uint32_t s_grid[1024];                   //  4,096 B (512 x uint64_t iq2xs_grid)
        alignas(16) uint8_t  s_signs[128];                   //    128 B (ksigns_iq2xs)
        alignas(16) uint32_t s_x[kTileCn64 * kXLd];          //  9,216 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr64];        //  1,056 B
        alignas(4)  int      s_tok[kTileCn64];               //    256 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[2][kTileCn64][kEpStr64];   // 16,896 B
    } e;
};

union GuIq2sSmem64 {
    struct Main {
        alignas(16) uint8_t  s_raw[2][64][kIq2sRawStride];   // 12,288 B
        alignas(16) uint32_t s_grid[2048];                   //  8,192 B (1024 x uint64_t iq2s_grid)
        alignas(16) uint32_t s_x[kTileCn64 * kXLd];          //  9,216 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr64];        //  1,056 B
        alignas(4)  int      s_tok[kTileCn64];               //    256 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[2][kTileCn64][kEpStr64];   // 16,896 B
    } e;
};

union DnIq2sSmem64 {
    struct Main {
        alignas(16) uint8_t  s_raw[2][64][kIq2sRawStride];   // 12,288 B
        alignas(16) uint32_t s_grid[2048];                   //  8,192 B
        alignas(16) uint32_t s_x[kTileCn64 * kXLd];          //  9,216 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr64];        //  1,056 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[kTileCn64][kDnEpStr64];    // 16,640 B
    } e;
};

union DnIq2sSmem128 {
    struct Main {
        alignas(16) uint32_t s_w[64 * kWLd];                 //  9,216 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];         // 18,432 B
        alignas(16) float2   s_wsm[64 * kWsmStr];            //  3,072 B
        alignas(16) uint8_t  s_raw[64][kIq2sRawStride];      //  6,144 B
        alignas(16) uint32_t s_grid[2048];                   //  8,192 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr128];       //  2,080 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[kTileCn128][kDnEpStr128];  // 33,280 B
    } e;
};

union DnIq3xxsSmem64 {
    struct Main {
        alignas(16) uint8_t  s_raw[2][64][kIq3xxsRawStride]; // 14,336 B
        alignas(16) uint32_t s_grid[256];                    //  1,024 B (iq3xxs_grid)
        alignas(16) uint8_t  s_signs[128];                   //    128 B (ksigns_iq2xs)
        alignas(16) uint32_t s_x[kTileCn64 * kXLd];          //  9,216 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr64];        //  1,056 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[kTileCn64][kDnEpStr64];    // 16,640 B
    } e;
};

union DnIq3xxsSmem128 {
    struct Main {
        alignas(16) uint32_t s_w[64 * kWLd];                 //  9,216 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];         // 18,432 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr128];       //  2,080 B
        alignas(16) float    s_ws[64 * kWsStr];              //  1,280 B
        alignas(16) uint8_t  s_raw[64][kIq3xxsRawStride];    //  7,168 B
        alignas(16) uint32_t s_grid[256];                    //  1,024 B
        alignas(16) uint8_t  s_signs[128];                   //    128 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[kTileCn128][kDnEpStr128];  // 33,280 B
    } e;
};

static_assert(sizeof(block_iq2_xs) == kIq2xsSbBytes, "block_iq2_xs must be 74 bytes");
static_assert(sizeof(block_iq2_s) == kIq2sSbBytes, "block_iq2_s must be 82 bytes");
static_assert(sizeof(block_iq3_xxs) == kIq3xxsSbBytes, "block_iq3_xxs must be 98 bytes");

static_assert(sizeof(GuIq2xsSmem64) == 27040u && sizeof(GuIq2xsSmem64) <= 49152u,
              "gu_iq2xs_64 SMEM must be 27,040 B <= 48 KiB");
static_assert(sizeof(GuIq2sSmem64) == 31008u && sizeof(GuIq2sSmem64) <= 49152u,
              "gu_iq2s_64 SMEM must be 31,008 B <= 48 KiB");
static_assert(sizeof(DnIq2sSmem64) == 30752u && sizeof(DnIq2sSmem64) <= 49152u,
              "dn_iq2s_64 SMEM must be 30,752 B <= 48 KiB");
static_assert(sizeof(DnIq2sSmem128) == 47136u && sizeof(DnIq2sSmem128) <= 49152u,
              "dn_iq2s_128 SMEM must be 47,136 B <= 48 KiB");
static_assert(sizeof(DnIq3xxsSmem64) == 25760u && sizeof(DnIq3xxsSmem64) <= 49152u,
              "dn_iq3xxs_64 SMEM must be 25,760 B <= 48 KiB");
static_assert(sizeof(DnIq3xxsSmem128) == 39328u && sizeof(DnIq3xxsSmem128) <= 49152u,
              "dn_iq3xxs_128 SMEM must be 39,328 B <= 48 KiB");

std::atomic<int> g_override{-1};
std::atomic<int> g_dev_supported[kMaxDevs]{};  // 0 = unknown, 1 = unsupported, 2 = supported

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

bool parse_env_on(const char* v) noexcept {
    if (!v || !*v) return false;
    if (std::strcmp(v, "1") == 0) return true;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "true") || eq_ci(v, "on");
}

bool tier_or_env_enabled() noexcept {
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_MOE_IQ3S_TC")) {
        const bool on = parse_env_on(v);
        if (on) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-poly] moe_iq2_tc: enabled (opt-in via STRATA_POLY_CUDA_MOE_IQ3S_TC)\n");
            }
        }
        return on;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return STRATA_CUDA_TIER_BOOL("cuda_moe_iq2_tc");
#else
    return false;
#endif
}

bool report_cuda_err(const char* where) noexcept {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[strata-poly] moe_iq2_tc: %s failed: %s\n", where, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// ---- GPU plan kernel (1 block x 256 threads, zero host sync, TILE_CN = 64 or 128) ----
template <int TILE_CN>
__global__ void __launch_bounds__(256) plan_groups_k(
    const int32_t* __restrict__ bounds,
    int n_cached,
    int rc,
    GroupDesc* __restrict__ out_groups,
    int max_groups) {
    static_assert(TILE_CN == 64 || TILE_CN == 128, "TILE_CN must be 64 or 128");
    constexpr int kShift = (TILE_CN == 128) ? 7 : 6;
    __shared__ int s_wsum[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int base = 0;
    for (int e0 = 0; e0 < n_cached; e0 += 256) {
        const int g = e0 + tid;
        int start = 0;
        int cnt = 0;
        int n_grp = 0;
        if (g < n_cached) {
            int s = bounds[g];
            int en = bounds[g + 1];
            if (s < 0) s = 0;
            if (en > rc) en = rc;
            if (en > s) {
                start = s;
                cnt = en - s;
                n_grp = (cnt + (TILE_CN - 1)) >> kShift;
            }
        }

        int inc = n_grp;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += up;
        }
        if (lane == 31) s_wsum[warp] = inc;
        __syncthreads();

        if (warp == 0) {
            int wv = (lane < 8) ? s_wsum[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += up;
            }
            if (lane < 8) s_wsum[lane] = wv;
        }
        __syncthreads();

        const int warp_off = (warp > 0) ? s_wsum[warp - 1] : 0;
        const int local_pos = base + warp_off + (inc - n_grp);
        for (int k = 0; k < n_grp; ++k) {
            const int pos = local_pos + k;
            if (pos < max_groups) {
                const int off = k * TILE_CN;
                const int c = (cnt - off > TILE_CN) ? TILE_CN : (cnt - off);
                out_groups[pos] = GroupDesc{g, start + off, c};
            }
        }
        base += s_wsum[7];
        __syncthreads();
    }

    for (int pos = base + tid; pos < max_groups; pos += 256) {
        out_groups[pos] = GroupDesc{0, 0, 0};
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// ---- SM80+ PTX primitives ----
__device__ __forceinline__ uint32_t iq_swar_neg(uint32_t g, uint32_t nib) {
    // All iq2xs_grid / iq2s_grid / iq3xxs_grid byte entries are strictly in [4, 62] (nonzero, <= 127),
    // so (g ^ m) + b negates selected bytes via two's complement with zero inter-byte carry.
    const uint32_t b = ((nib & 0x0Fu) * 0x00204081u) & 0x01010101u;
    const uint32_t m = (b << 8) - b;
    return (g ^ m) + b;
}

__device__ __forceinline__ void mma_s8_k32_zero(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_s8_k16_zero(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const uint32_t* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const uint32_t* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
}

template <bool USE_CA>
__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int src_size) {
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(src_size)
                     : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(src_size)
                     : "memory");
    }
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

// All IQ2_XS (74 B), IQ2_S (82 B), and IQ3_XXS (98 B) superblocks are 2-byte aligned (even s_off), never 4-byte.
__device__ __forceinline__ uint16_t ld_u16_smem(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t ld_u32_align2_smem(const uint8_t* p) {
    return static_cast<uint32_t>(ld_u16_smem(p)) | (static_cast<uint32_t>(ld_u16_smem(p + 2)) << 16);
}

__device__ __forceinline__ float load_f16_smem(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16_smem(p)));
}

// ---- Generic clamped cp.async superblock stagers (100% OOB-safe at matrix end) ----
template <int SB_BYTES, bool USE_CA>
__device__ __forceinline__ void cp_sb_chunk(
    uint8_t* dst_row,
    const uint8_t* mat_base,
    const uint8_t* mat_end,
    int row_local,
    int row_bytes,
    int kbx,
    int c) {
    const uint8_t* const src = mat_base + static_cast<size_t>(row_local) * static_cast<size_t>(row_bytes) +
                               static_cast<size_t>(kbx) * SB_BYTES;
    const uint8_t* const src_aligned =
        reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
    const uint8_t* const cp = src_aligned + static_cast<size_t>(c) * 16u;
    const bool active = (cp < src + SB_BYTES) && (cp < mat_end);
    int sz = 0;
    if (active) {
        const ptrdiff_t rem = mat_end - cp;
        sz = rem < 16 ? static_cast<int>(rem) : 16;
    }
    cp_async16_z<USE_CA>(dst_row + c * 16, active ? cp : mat_base, sz);
}

template <int SB_BYTES, int RAW_STRIDE, int CHUNKS, bool USE_CA>
__device__ __forceinline__ void stage_gu_unaligned_sb_64(
    uint8_t (*dst)[RAW_STRIDE],
    const uint8_t* gate_base,
    const uint8_t* gate_end,
    const uint8_t* up_base,
    const uint8_t* up_end,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kHalfChunks = 32 * CHUNKS;
    constexpr int kIters = (kHalfChunks + 127) / 128;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 128 + tid;
        if (i < kHalfChunks) {
            const int r = i / CHUNKS;
            const int c = i - r * CHUNKS;
            cp_sb_chunk<SB_BYTES, USE_CA>(dst[r], gate_base, gate_end, r0 + r, row_bytes, kbx, c);
            cp_sb_chunk<SB_BYTES, USE_CA>(dst[32 + r], up_base, up_end, r0 + r, row_bytes, kbx, c);
        }
    }
}

template <int SB_BYTES, int RAW_STRIDE, int CHUNKS, bool USE_CA>
__device__ __forceinline__ void stage_dn_unaligned_sb_64(
    uint8_t (*dst)[RAW_STRIDE],
    const uint8_t* dn_base,
    const uint8_t* dn_end,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kTotChunks = 64 * CHUNKS;
    constexpr int kIters = (kTotChunks + 127) / 128;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 128 + tid;
        if (i < kTotChunks) {
            const int r = i / CHUNKS;
            const int c = i - r * CHUNKS;
            cp_sb_chunk<SB_BYTES, USE_CA>(dst[r], dn_base, dn_end, r0 + r, row_bytes, kbx, c);
        }
    }
}

template <int SB_BYTES, int RAW_STRIDE, int CHUNKS, bool USE_CA>
__device__ __forceinline__ void stage_dn_unaligned_sb_256(
    uint8_t (*dst)[RAW_STRIDE],
    const uint8_t* dn_base,
    const uint8_t* dn_end,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kTotChunks = 64 * CHUNKS;
    constexpr int kIters = (kTotChunks + 255) / 256;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 256 + tid;
        if (i < kTotChunks) {
            const int r = i / CHUNKS;
            const int c = i - r * CHUNKS;
            cp_sb_chunk<SB_BYTES, USE_CA>(dst[r], dn_base, dn_end, r0 + r, row_bytes, kbx, c);
        }
    }
}

// ---- Activation + scale stagers ----
__device__ __forceinline__ void stage_x_and_xd_64(
    uint32_t* __restrict__ s_x,
    float2* __restrict__ s_xd,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    const int* __restrict__ s_tok,  // non-null for GU; null for DN (contiguous from c0)
    int c0, int cn, int k_stride, int xd_cols, int kbx, int xh, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;
    const int x_col_base = kbx * kSbVals + xh * (kXSubs * kSubVals) + c * 16;

    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 16;
        const int row_idx = s_tok ? s_tok[r] : (c0 + (r < cn ? r : (cn - 1)));
        xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row_idx) * k_stride + x_col_base));
    }

    const int kb_l = tid >> 5;
    const int p = tid & 31;
    const int t0 = 2 * p;
    const int t1 = t0 + 1;
    const int row0 = s_tok ? s_tok[t0] : (c0 + (t0 < cn ? t0 : (cn - 1)));
    const int row1 = s_tok ? s_tok[t1] : (c0 + (t1 < cn ? t1 : (cn - 1)));
    const int blk = kbx * 8 + xh * kXSubs + kb_l;
    const float d0 = __ldg(XD + static_cast<size_t>(row0) * xd_cols + blk);
    const float d1 = __ldg(XD + static_cast<size_t>(row1) * xd_cols + blk);

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 16;
        *reinterpret_cast<uint4*>(s_x + r * kXLd + c * 4) = xv[it];
    }
    s_xd[kb_l * kXdStr64 + p] = make_float2(d0, d1);
}

__device__ __forceinline__ void stage_x_and_xd_128(
    uint32_t* __restrict__ s_x,
    float2* __restrict__ s_xd,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    int c0, int cn, int k_stride, int xd_cols, int kbx, int xh, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;
    const int x_col_base = kbx * kSbVals + xh * (kXSubs * kSubVals) + c * 16;

    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 32 < cn) {
            const int r = r_base + it * 32;
            const int row_idx = c0 + (r < cn ? r : (cn - 1));
            xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row_idx) * k_stride + x_col_base));
        }
    }

    const int kb_l = tid >> 6;
    const int p = tid & 63;
    float2 dv = make_float2(0.0f, 0.0f);
    if (2 * p < cn) {
        const int t0 = 2 * p;
        const int t1 = t0 + 1;
        const int row0 = c0 + t0;
        const int row1 = c0 + (t1 < cn ? t1 : (cn - 1));
        const int blk = kbx * 8 + xh * kXSubs + kb_l;
        dv = make_float2(__ldg(XD + static_cast<size_t>(row0) * xd_cols + blk),
                         __ldg(XD + static_cast<size_t>(row1) * xd_cols + blk));
    }

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 32 < cn) {
            const int r = r_base + it * 32;
            *reinterpret_cast<uint4*>(s_x + r * kXLd + c * 4) = xv[it];
        }
    }
    s_xd[kb_l * kXdStr128 + p] = dv;
}

// ---- IQ2_XS (type 17, 74 B) decoders ----
struct Iq2xsRowPairHdr {
    float d0_eighth, d1_eighth;
    uint32_t sc0_lo, sc0_hi;
    uint32_t sc1_lo, sc1_hi;
};

__device__ __forceinline__ Iq2xsRowPairHdr load_iq2xs_hdr_pair(const uint8_t* p0, const uint8_t* p1) {
    Iq2xsRowPairHdr h;
    h.d0_eighth = load_f16_smem(p0) * 0.125f;
    h.d1_eighth = load_f16_smem(p1) * 0.125f;
    h.sc0_lo = ld_u32_align2_smem(p0 + 66);
    h.sc0_hi = ld_u32_align2_smem(p0 + 70);
    h.sc1_lo = ld_u32_align2_smem(p1 + 66);
    h.sc1_hi = ld_u32_align2_smem(p1 + 70);
    return h;
}

__device__ __forceinline__ void decode_iq2xs_a_pair(
    const uint32_t* __restrict__ s_grid,
    const uint8_t* __restrict__ s_signs,
    const uint8_t* __restrict__ p0,
    const uint8_t* __restrict__ p1,
    const Iq2xsRowPairHdr& h,
    int ib, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& ws0_lo, float& ws0_hi, float& ws1_lo, float& ws1_hi) {
    const int sc_sh = 8 * (ib & 3);
    const uint32_t sc0 = ((ib < 4 ? h.sc0_lo : h.sc0_hi) >> sc_sh) & 0xFFu;
    const uint32_t sc1 = ((ib < 4 ? h.sc1_lo : h.sc1_hi) >> sc_sh) & 0xFFu;
    ws0_lo = h.d0_eighth * static_cast<float>(2 * static_cast<int>(sc0 & 0xFu) + 1);
    ws0_hi = h.d0_eighth * static_cast<float>(2 * static_cast<int>(sc0 >> 4) + 1);
    ws1_lo = h.d1_eighth * static_cast<float>(2 * static_cast<int>(sc1 & 0xFu) + 1);
    ws1_hi = h.d1_eighth * static_cast<float>(2 * static_cast<int>(sc1 >> 4) + 1);

    const int qoff = 2 + 8 * ib + 2 * (t >> 1);
    const uint32_t half = static_cast<uint32_t>(t & 1);
    const uint32_t half_sh = half << 2;
    const uint32_t q0_lo = ld_u16_smem(p0 + qoff);
    const uint32_t q0_hi = ld_u16_smem(p0 + qoff + 4);
    const uint32_t q1_lo = ld_u16_smem(p1 + qoff);
    const uint32_t q1_hi = ld_u16_smem(p1 + qoff + 4);

    a0 = iq_swar_neg(s_grid[((q0_lo & 511u) << 1) | half], (s_signs[q0_lo >> 9] >> half_sh) & 0xFu);
    a1 = iq_swar_neg(s_grid[((q1_lo & 511u) << 1) | half], (s_signs[q1_lo >> 9] >> half_sh) & 0xFu);
    a2 = iq_swar_neg(s_grid[((q0_hi & 511u) << 1) | half], (s_signs[q0_hi >> 9] >> half_sh) & 0xFu);
    a3 = iq_swar_neg(s_grid[((q1_hi & 511u) << 1) | half], (s_signs[q1_hi >> 9] >> half_sh) & 0xFu);
}

// ---- IQ2_S (type 22, 82 B) decoders ----
struct Iq2sRowPairHdr {
    float d0_eighth, d1_eighth;
    uint32_t qh0_lo, qh0_hi;
    uint32_t qh1_lo, qh1_hi;
    uint32_t sc0_lo, sc0_hi;
    uint32_t sc1_lo, sc1_hi;
};

__device__ __forceinline__ Iq2sRowPairHdr load_iq2s_hdr_pair(const uint8_t* p0, const uint8_t* p1) {
    Iq2sRowPairHdr h;
    h.d0_eighth = load_f16_smem(p0) * 0.125f;
    h.d1_eighth = load_f16_smem(p1) * 0.125f;
    h.qh0_lo = ld_u32_align2_smem(p0 + 66);
    h.qh0_hi = ld_u32_align2_smem(p0 + 70);
    h.qh1_lo = ld_u32_align2_smem(p1 + 66);
    h.qh1_hi = ld_u32_align2_smem(p1 + 70);
    h.sc0_lo = ld_u32_align2_smem(p0 + 74);
    h.sc0_hi = ld_u32_align2_smem(p0 + 78);
    h.sc1_lo = ld_u32_align2_smem(p1 + 74);
    h.sc1_hi = ld_u32_align2_smem(p1 + 78);
    return h;
}

__device__ __forceinline__ void decode_iq2s_a_pair(
    const uint32_t* __restrict__ s_grid,
    const uint8_t* __restrict__ p0,
    const uint8_t* __restrict__ p1,
    const Iq2sRowPairHdr& h,
    int ib, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& ws0_lo, float& ws0_hi, float& ws1_lo, float& ws1_hi) {
    const int b_sh = 8 * (ib & 3);
    const uint32_t sc0 = ((ib < 4 ? h.sc0_lo : h.sc0_hi) >> b_sh) & 0xFFu;
    const uint32_t sc1 = ((ib < 4 ? h.sc1_lo : h.sc1_hi) >> b_sh) & 0xFFu;
    ws0_lo = h.d0_eighth * static_cast<float>(2 * static_cast<int>(sc0 & 0xFu) + 1);
    ws0_hi = h.d0_eighth * static_cast<float>(2 * static_cast<int>(sc0 >> 4) + 1);
    ws1_lo = h.d1_eighth * static_cast<float>(2 * static_cast<int>(sc1 & 0xFu) + 1);
    ws1_hi = h.d1_eighth * static_cast<float>(2 * static_cast<int>(sc1 >> 4) + 1);

    const uint32_t qh0 = ((ib < 4 ? h.qh0_lo : h.qh0_hi) >> b_sh) & 0xFFu;
    const uint32_t qh1 = ((ib < 4 ? h.qh1_lo : h.qh1_hi) >> b_sh) & 0xFFu;

    const int l_lo = t >> 1;
    const uint32_t half = static_cast<uint32_t>(t & 1);
    const int q_bsh = 8 * l_lo;
    const int qh_sh_lo = 2 * l_lo;
    const int qh_sh_hi = 4 + qh_sh_lo;

    const int qoff = 2 + 4 * ib;
    const uint32_t q0_lo = (static_cast<uint32_t>(ld_u16_smem(p0 + qoff)) >> q_bsh) & 0xFFu;
    const uint32_t q0_hi = (static_cast<uint32_t>(ld_u16_smem(p0 + qoff + 2)) >> q_bsh) & 0xFFu;
    const uint32_t q1_lo = (static_cast<uint32_t>(ld_u16_smem(p1 + qoff)) >> q_bsh) & 0xFFu;
    const uint32_t q1_hi = (static_cast<uint32_t>(ld_u16_smem(p1 + qoff + 2)) >> q_bsh) & 0xFFu;

    const uint32_t i0_lo = q0_lo | (((qh0 >> qh_sh_lo) & 3u) << 8);
    const uint32_t i0_hi = q0_hi | (((qh0 >> qh_sh_hi) & 3u) << 8);
    const uint32_t i1_lo = q1_lo | (((qh1 >> qh_sh_lo) & 3u) << 8);
    const uint32_t i1_hi = q1_hi | (((qh1 >> qh_sh_hi) & 3u) << 8);

    const int sg_off = 34 + 4 * ib;
    const int sg_sh = 4 * t;
    const uint32_t n0_lo = (static_cast<uint32_t>(ld_u16_smem(p0 + sg_off)) >> sg_sh) & 0xFu;
    const uint32_t n0_hi = (static_cast<uint32_t>(ld_u16_smem(p0 + sg_off + 2)) >> sg_sh) & 0xFu;
    const uint32_t n1_lo = (static_cast<uint32_t>(ld_u16_smem(p1 + sg_off)) >> sg_sh) & 0xFu;
    const uint32_t n1_hi = (static_cast<uint32_t>(ld_u16_smem(p1 + sg_off + 2)) >> sg_sh) & 0xFu;

    a0 = iq_swar_neg(s_grid[(i0_lo << 1) | half], n0_lo);
    a1 = iq_swar_neg(s_grid[(i1_lo << 1) | half], n1_lo);
    a2 = iq_swar_neg(s_grid[(i0_hi << 1) | half], n0_hi);
    a3 = iq_swar_neg(s_grid[(i1_hi << 1) | half], n1_hi);
}

__device__ __forceinline__ void decode_iq2s_half_sb(
    const uint8_t (*s_raw)[kIq2sRawStride],
    const uint32_t* __restrict__ s_grid,
    uint32_t* __restrict__ s_w,
    float2* __restrict__ s_wsm,
    int r0,
    int rb_mod16,
    int k_off,
    int xh,
    int tid) {
    const int row = tid >> 2;
    const int sb = tid & 3;
    const int ib = xh * 4 + sb;
    const int s_off = ((r0 + row) * rb_mod16 + k_off) & 15;
    const uint8_t* const p = s_raw[row] + s_off;

    const float d_eighth = load_f16_smem(p) * 0.125f;
    const uint32_t qs32 = ld_u32_align2_smem(p + 2 + 4 * ib);
    const uint32_t sg32 = ld_u32_align2_smem(p + 34 + 4 * ib);
    const uint32_t qh = static_cast<uint32_t>(p[66 + ib]);
    const uint32_t sc = static_cast<uint32_t>(p[74 + ib]);
    const float ws_lo = d_eighth * static_cast<float>(2 * static_cast<int>(sc & 0xFu) + 1);
    const float ws_hi = d_eighth * static_cast<float>(2 * static_cast<int>(sc >> 4) + 1);

    uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);
    const uint32_t i0 = (qs32 & 0xFFu) | ((qh & 3u) << 8);
    const uint32_t i1 = ((qs32 >> 8) & 0xFFu) | (((qh >> 2) & 3u) << 8);
    dst[0] = make_uint4(
        iq_swar_neg(s_grid[i0 << 1], sg32 & 0xFu),
        iq_swar_neg(s_grid[(i0 << 1) | 1u], (sg32 >> 4) & 0xFu),
        iq_swar_neg(s_grid[i1 << 1], (sg32 >> 8) & 0xFu),
        iq_swar_neg(s_grid[(i1 << 1) | 1u], (sg32 >> 12) & 0xFu));

    const uint32_t i2 = ((qs32 >> 16) & 0xFFu) | (((qh >> 4) & 3u) << 8);
    const uint32_t i3 = (qs32 >> 24) | (((qh >> 6) & 3u) << 8);
    dst[1] = make_uint4(
        iq_swar_neg(s_grid[i2 << 1], (sg32 >> 16) & 0xFu),
        iq_swar_neg(s_grid[(i2 << 1) | 1u], (sg32 >> 20) & 0xFu),
        iq_swar_neg(s_grid[i3 << 1], (sg32 >> 24) & 0xFu),
        iq_swar_neg(s_grid[(i3 << 1) | 1u], sg32 >> 28));

    s_wsm[row * kWsmStr + sb] = make_float2(ws_lo, ws_hi);
}

// ---- IQ3_XXS (type 18, 98 B) decoders ----
__device__ __forceinline__ void decode_iq3xxs_a_pair(
    const uint32_t* __restrict__ s_grid,
    const uint8_t* __restrict__ s_signs,
    const uint8_t* __restrict__ p0,
    const uint8_t* __restrict__ p1,
    float d0_quarter, float d1_quarter,
    int ib, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& ws0, float& ws1) {
    const uint32_t aux0 = ld_u32_align2_smem(p0 + 66 + 4 * ib);
    const uint32_t aux1 = ld_u32_align2_smem(p1 + 66 + 4 * ib);
    ws0 = d0_quarter * static_cast<float>(2 * static_cast<int>(aux0 >> 28) + 1);
    ws1 = d1_quarter * static_cast<float>(2 * static_cast<int>(aux1 >> 28) + 1);

    const int qoff = 2 + 8 * ib + (t & ~1);
    const int bsh = 8 * (t & 1);
    const uint32_t q0_lo = (static_cast<uint32_t>(ld_u16_smem(p0 + qoff)) >> bsh) & 0xFFu;
    const uint32_t q0_hi = (static_cast<uint32_t>(ld_u16_smem(p0 + qoff + 4)) >> bsh) & 0xFFu;
    const uint32_t q1_lo = (static_cast<uint32_t>(ld_u16_smem(p1 + qoff)) >> bsh) & 0xFFu;
    const uint32_t q1_hi = (static_cast<uint32_t>(ld_u16_smem(p1 + qoff + 4)) >> bsh) & 0xFFu;

    const int sh_lo = 7 * (t >> 1);
    const int sh_hi = 14 + sh_lo;
    const int half_sh = 4 * (t & 1);
    const uint32_t n0_lo = (s_signs[(aux0 >> sh_lo) & 127u] >> half_sh) & 0xFu;
    const uint32_t n0_hi = (s_signs[(aux0 >> sh_hi) & 127u] >> half_sh) & 0xFu;
    const uint32_t n1_lo = (s_signs[(aux1 >> sh_lo) & 127u] >> half_sh) & 0xFu;
    const uint32_t n1_hi = (s_signs[(aux1 >> sh_hi) & 127u] >> half_sh) & 0xFu;

    a0 = iq_swar_neg(s_grid[q0_lo], n0_lo);
    a1 = iq_swar_neg(s_grid[q1_lo], n1_lo);
    a2 = iq_swar_neg(s_grid[q0_hi], n0_hi);
    a3 = iq_swar_neg(s_grid[q1_hi], n1_hi);
}

__device__ __forceinline__ void decode_iq3xxs_half_sb(
    const uint8_t (*s_raw)[kIq3xxsRawStride],
    const uint32_t* __restrict__ s_grid,
    const uint8_t* __restrict__ s_signs,
    uint32_t* __restrict__ s_w,
    float* __restrict__ s_ws,
    int r0,
    int rb_mod16,
    int k_off,
    int xh,
    int tid) {
    const int row = tid >> 2;
    const int sb = tid & 3;
    const int ib = xh * 4 + sb;
    const int s_off = ((r0 + row) * rb_mod16 + k_off) & 15;
    const uint8_t* const p = s_raw[row] + s_off;

    const float d_quarter = load_f16_smem(p) * 0.25f;
    const uint32_t aux = ld_u32_align2_smem(p + 66 + 4 * ib);
    const float ws = d_quarter * static_cast<float>(2 * static_cast<int>(aux >> 28) + 1);
    const uint32_t q01 = ld_u32_align2_smem(p + 2 + 8 * ib);
    const uint32_t q23 = ld_u32_align2_smem(p + 6 + 8 * ib);

    uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);
    const uint32_t s0 = s_signs[aux & 127u];
    const uint32_t s1 = s_signs[(aux >> 7) & 127u];
    dst[0] = make_uint4(
        iq_swar_neg(s_grid[q01 & 0xFFu], s0 & 0xFu),
        iq_swar_neg(s_grid[(q01 >> 8) & 0xFFu], s0 >> 4),
        iq_swar_neg(s_grid[(q01 >> 16) & 0xFFu], s1 & 0xFu),
        iq_swar_neg(s_grid[q01 >> 24], s1 >> 4));

    const uint32_t s2 = s_signs[(aux >> 14) & 127u];
    const uint32_t s3 = s_signs[(aux >> 21) & 127u];
    dst[1] = make_uint4(
        iq_swar_neg(s_grid[q23 & 0xFFu], s2 & 0xFu),
        iq_swar_neg(s_grid[(q23 >> 8) & 0xFFu], s2 >> 4),
        iq_swar_neg(s_grid[(q23 >> 16) & 0xFFu], s3 & 0xFu),
        iq_swar_neg(s_grid[q23 >> 24], s3 >> 4));

    s_ws[row * kWsStr + sb] = ws;
}

// ---- 128-row tile MMA compute helpers (TILES_A=2, ldmatrix.x2 for B -> 0 spills) ----
__device__ __forceinline__ void mma_k16_half_sb(
    const uint32_t* __restrict__ s_w,
    const uint32_t* __restrict__ s_x,
    const float2* __restrict__ s_wsm,
    const float2* __restrict__ s_xd,
    int row_a0, int row_a1, int cb_warp, int cn, int lane, int g, int tg,
    float (&acc0)[4][4], float (&acc1)[4][4]) {
    if (cb_warp >= cn) return;
    const uint32_t* const a0_ptr = s_w + (row_a0 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const a1_ptr = s_w + (row_a1 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const b_ptr = s_x + (cb_warp + (lane & 7)) * kXLd + ((lane >> 3) & 1) * 4;

#pragma unroll 1
    for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
        uint32_t A0[4], A1[4];
        ldmatrix_x4(A0, a0_ptr + kb_l * 8);
        ldmatrix_x4(A1, a1_ptr + kb_l * 8);

        const float2 w0_t = s_wsm[(row_a0 + g) * kWsmStr + kb_l];
        const float2 w0_b = s_wsm[(row_a0 + g + 8) * kWsmStr + kb_l];
        const float2 w1_t = s_wsm[(row_a1 + g) * kWsmStr + kb_l];
        const float2 w1_b = s_wsm[(row_a1 + g + 8) * kWsmStr + kb_l];
        const uint32_t* const b_kb = b_ptr + kb_l * 8;
        const float2* const xd_kb = s_xd + kb_l * kXdStr128;

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cb = cb_warp + nt * 8;
            if (cb >= cn) break;
            uint32_t B[2];
            ldmatrix_x2(B, b_kb + nt * 8 * kXLd);
            const float2 x0 = xd_kb[(cb >> 1) + tg];

            int c0[4], c1[4];
            mma_s8_k16_zero(c0, A0[0], A0[1], B[0]);
            mma_s8_k16_zero(c1, A1[0], A1[1], B[0]);
            acc0[nt][0] = fmaf(static_cast<float>(c0[0]), w0_t.x * x0.x, acc0[nt][0]);
            acc0[nt][1] = fmaf(static_cast<float>(c0[1]), w0_t.x * x0.y, acc0[nt][1]);
            acc0[nt][2] = fmaf(static_cast<float>(c0[2]), w0_b.x * x0.x, acc0[nt][2]);
            acc0[nt][3] = fmaf(static_cast<float>(c0[3]), w0_b.x * x0.y, acc0[nt][3]);
            acc1[nt][0] = fmaf(static_cast<float>(c1[0]), w1_t.x * x0.x, acc1[nt][0]);
            acc1[nt][1] = fmaf(static_cast<float>(c1[1]), w1_t.x * x0.y, acc1[nt][1]);
            acc1[nt][2] = fmaf(static_cast<float>(c1[2]), w1_b.x * x0.x, acc1[nt][2]);
            acc1[nt][3] = fmaf(static_cast<float>(c1[3]), w1_b.x * x0.y, acc1[nt][3]);

            mma_s8_k16_zero(c0, A0[2], A0[3], B[1]);
            mma_s8_k16_zero(c1, A1[2], A1[3], B[1]);
            acc0[nt][0] = fmaf(static_cast<float>(c0[0]), w0_t.y * x0.x, acc0[nt][0]);
            acc0[nt][1] = fmaf(static_cast<float>(c0[1]), w0_t.y * x0.y, acc0[nt][1]);
            acc0[nt][2] = fmaf(static_cast<float>(c0[2]), w0_b.y * x0.x, acc0[nt][2]);
            acc0[nt][3] = fmaf(static_cast<float>(c0[3]), w0_b.y * x0.y, acc0[nt][3]);
            acc1[nt][0] = fmaf(static_cast<float>(c1[0]), w1_t.y * x0.x, acc1[nt][0]);
            acc1[nt][1] = fmaf(static_cast<float>(c1[1]), w1_t.y * x0.y, acc1[nt][1]);
            acc1[nt][2] = fmaf(static_cast<float>(c1[2]), w1_b.y * x0.x, acc1[nt][2]);
            acc1[nt][3] = fmaf(static_cast<float>(c1[3]), w1_b.y * x0.y, acc1[nt][3]);
        }
    }
}

__device__ __forceinline__ void mma_k32_half_sb(
    const uint32_t* __restrict__ s_w,
    const uint32_t* __restrict__ s_x,
    const float* __restrict__ s_ws,
    const float2* __restrict__ s_xd,
    int row_a0, int row_a1, int cb_warp, int cn, int lane, int g, int tg,
    float (&acc0)[4][4], float (&acc1)[4][4]) {
    if (cb_warp >= cn) return;
    const uint32_t* const a0_ptr = s_w + (row_a0 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const a1_ptr = s_w + (row_a1 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const b_ptr = s_x + (cb_warp + (lane & 7)) * kXLd + ((lane >> 3) & 1) * 4;

#pragma unroll 1
    for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
        uint32_t A0[4], A1[4];
        ldmatrix_x4(A0, a0_ptr + kb_l * 8);
        ldmatrix_x4(A1, a1_ptr + kb_l * 8);

        const float w0_t = s_ws[(row_a0 + g) * kWsStr + kb_l];
        const float w0_b = s_ws[(row_a0 + g + 8) * kWsStr + kb_l];
        const float w1_t = s_ws[(row_a1 + g) * kWsStr + kb_l];
        const float w1_b = s_ws[(row_a1 + g + 8) * kWsStr + kb_l];
        const uint32_t* const b_kb = b_ptr + kb_l * 8;
        const float2* const xd_kb = s_xd + kb_l * kXdStr128;

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cb = cb_warp + nt * 8;
            if (cb >= cn) break;
            uint32_t B[2];
            ldmatrix_x2(B, b_kb + nt * 8 * kXLd);
            const float2 x0 = xd_kb[(cb >> 1) + tg];

            int c0[4], c1[4];
            mma_s8_k32_zero(c0, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
            mma_s8_k32_zero(c1, A1[0], A1[1], A1[2], A1[3], B[0], B[1]);
            acc0[nt][0] = fmaf(static_cast<float>(c0[0]), w0_t * x0.x, acc0[nt][0]);
            acc0[nt][1] = fmaf(static_cast<float>(c0[1]), w0_t * x0.y, acc0[nt][1]);
            acc0[nt][2] = fmaf(static_cast<float>(c0[2]), w0_b * x0.x, acc0[nt][2]);
            acc0[nt][3] = fmaf(static_cast<float>(c0[3]), w0_b * x0.y, acc0[nt][3]);
            acc1[nt][0] = fmaf(static_cast<float>(c1[0]), w1_t * x0.x, acc1[nt][0]);
            acc1[nt][1] = fmaf(static_cast<float>(c1[1]), w1_t * x0.y, acc1[nt][1]);
            acc1[nt][2] = fmaf(static_cast<float>(c1[2]), w1_b * x0.x, acc1[nt][2]);
            acc1[nt][3] = fmaf(static_cast<float>(c1[3]), w1_b * x0.y, acc1[nt][3]);
        }
    }
}

// ---- Shared Epilogues (exact 0-ULP expf SwiGLU+Q8_1 and weighted atomicAdd scatter) ----
__device__ __forceinline__ void gu_epilogue_swiglu_q8_64(
    float (*s_ep)[kTileCn64][kEpStr64],
    const float (&acc)[kTileCn64 / 8][4],
    int is_up, int row_local, int warp, int lane, int t,
    int c0, int cn, int r0, int n_ff, int h_xd_cols, float limit,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds) {
    const int f0 = row_local;
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int tl = nt * 8 + 2 * t + l;
            if (tl < cn) {
                s_ep[is_up][tl][f0] = acc[nt][l];
                s_ep[is_up][tl][f0 + 8] = acc[nt][2 + l];
            }
        }
    }
    __syncthreads();

    const int q_blk = static_cast<int>(blockIdx.x);
    for (int tl = warp; tl < cn; tl += 4) {
        const float g = fminf(s_ep[0][tl][lane], limit);
        const float u = fminf(fmaxf(s_ep[1][tl][lane], -limit), limit);
        const float v = (g / (1.0f + expf(-g))) * u;
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float d_inv = 127.0f / am;
        const int code = (am == 0.0f) ? 0 : static_cast<int>(roundf(v * d_inv));
        int sum = code;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        uint32_t w = static_cast<uint32_t>(code & 255) << (8 * (lane & 3));
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        const size_t entry = static_cast<size_t>(c0 + tl);
        if ((lane & 3) == 0) {
            reinterpret_cast<uint32_t*>(hq)[(entry * static_cast<size_t>(n_ff) + r0 + lane) / 4] = w;
        }
        if (lane == 0) {
            const float scale = (am == 0.0f) ? 0.0f : (1.0f / d_inv);
            const size_t idx = entry * static_cast<size_t>(h_xd_cols) + q_blk;
            hd[idx] = scale;
            hds[idx] = scale * static_cast<float>(sum);
        }
    }
}

__device__ __forceinline__ void dn_epilogue_scatter_64(
    float (*s_ep)[kDnEpStr64],
    const float (&acc)[kTileCn64 / 8][4],
    int mr0, int mr1, int warp, int lane, int t,
    int c0, int cn, int r0, int n_embd, int acc_rows,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    float* __restrict__ out) {
    __syncthreads();  // protects mainloop SMEM before union reuse
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
        const int cb = nt * 8;
        if (cb < cn) {
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int tl = cb + 2 * t + l;
                if (tl < cn) {
                    s_ep[tl][mr0] = acc[nt][l];
                    s_ep[tl][mr1] = acc[nt][2 + l];
                }
            }
        }
    }
    __syncthreads();
    for (int tl = warp; tl < cn; tl += 4) {
        const int dst_tok = __ldg(tok_ids + c0 + tl);
        if (dst_tok < 0 || dst_tok >= acc_rows) continue;
        const float w = __ldg(row_w + c0 + tl);
        float* const y_row = out + static_cast<size_t>(dst_tok) * static_cast<size_t>(n_embd) + r0;
        atomicAdd(y_row + lane, s_ep[tl][lane] * w);
        atomicAdd(y_row + lane + 32, s_ep[tl][lane + 32] * w);
    }
}

__device__ __forceinline__ void dn_epilogue_scatter_128(
    float (*s_ep)[kDnEpStr128],
    const float (&acc0)[4][4],
    const float (&acc1)[4][4],
    int mw, int cb_warp, int warp, int lane, int g, int tg,
    int c0, int cn, int r0, int n_embd, int acc_rows,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    float* __restrict__ out) {
    __syncthreads();  // protects mainloop SMEM before union reuse
    if (cb_warp < cn) {
        const int mr0 = mw * 32 + g;
        const int mr1 = mr0 + 8;
        const int mr2 = mr0 + 16;
        const int mr3 = mr0 + 24;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cb = cb_warp + nt * 8;
            if (cb >= cn) break;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int tl = cb + 2 * tg + l;
                if (tl < cn) {
                    s_ep[tl][mr0] = acc0[nt][l];
                    s_ep[tl][mr1] = acc0[nt][2 + l];
                    s_ep[tl][mr2] = acc1[nt][l];
                    s_ep[tl][mr3] = acc1[nt][2 + l];
                }
            }
        }
    }
    __syncthreads();

    for (int tl = warp; tl < cn; tl += 8) {
        const int dst_tok = __ldg(tok_ids + c0 + tl);
        if (dst_tok < 0 || dst_tok >= acc_rows) continue;
        const float w = __ldg(row_w + c0 + tl);
        float* const y_row = out + static_cast<size_t>(dst_tok) * static_cast<size_t>(n_embd) + r0;
        atomicAdd(y_row + lane, s_ep[tl][lane] * w);
        atomicAdd(y_row + lane + 32, s_ep[tl][lane + 32] * w);
    }
}

#endif  // __CUDA_ARCH__ >= 800

// ============================================================================================================
// Kernel 1: gu_iq2xs_tc_64_k<N_SB_FIXED> (128T, TILE_CN=64, 27,040 B SMEM, 2 CTA/SM, m16n8k16, 0-ULP expf)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(128, 2) gu_iq2xs_tc_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    uint8_t* __restrict__ hq,
    float* __restrict__ hd,
    float* __restrict__ hds,
    int n_embd,
    int n_ff,
    float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ GuIq2xsSmem64 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = warp >> 1;
    const int mw = warp & 1;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_embd >> 8);
    const int row_bytes = n_sb * kIq2xsSbBytes;
    const int xd_cols = n_embd >> 5;
    const int h_xd_cols = n_ff >> 5;
    const size_t up_off = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const gate_end = gate_base + up_off;
    const uint8_t* const up_base = gate_end;
    const uint8_t* const up_end = up_base + up_off;

    stage_gu_unaligned_sb_64<kIq2xsSbBytes, kIq2xsRawStride, kIq2xsChunks, false>(
        smem.m.s_raw[0], gate_base, gate_end, up_base, up_end, r0, row_bytes, 0, tid);
    cp_commit();
    for (int i = tid; i < 512; i += 128) {
        const uint64_t g64 = iq2xs_grid[i];
        smem.m.s_grid[2 * i] = static_cast<uint32_t>(g64);
        smem.m.s_grid[2 * i + 1] = static_cast<uint32_t>(g64 >> 32);
    }
    smem.m.s_signs[tid] = ksigns_iq2xs[tid];
    if (tid < kTileCn64) smem.m.s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    // ldmatrix.m8n8.x2 lane address: lanes 0..7 -> rows 0..7 k=0..15; lanes 8..15 -> rows 0..7 k=16..31.
    const int ld_b_lane_off = (lane & 7) * kXLd + ((lane >> 3) & 1) * 4;
    const int row_local = mw * 16 + r_g;
    const int row_base = is_up * 32 + row_local;
    const int rb_mod16 = (N_SB_FIXED == 8) ? 0 : (row_bytes & 15);

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if (kbx + 1 < n_sb) {
            stage_gu_unaligned_sb_64<kIq2xsSbBytes, kIq2xsRawStride, kIq2xsChunks, false>(
                smem.m.s_raw[(kbx + 1) & 1], gate_base, gate_end, up_base, up_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        // 74 % 16 == 10; gate_base and up_base are 16B-aligned, so s_off is always even (0, 2, ..., 14).
        const int k_off = (kbx & 7) * 10;
        const int s_off0 = ((N_SB_FIXED == 8) ? k_off : ((r0 + row_local) * rb_mod16 + k_off)) & 15;
        const int s_off1 = ((N_SB_FIXED == 8) ? k_off : ((r0 + row_local + 8) * rb_mod16 + k_off)) & 15;
        uint8_t (*cur)[kIq2xsRawStride] = smem.m.s_raw[kbx & 1];
        const uint8_t* const p0 = cur[row_base] + s_off0;
        const uint8_t* const p1 = cur[row_base + 8] + s_off1;
        const Iq2xsRowPairHdr hdr = load_iq2xs_hdr_pair(p0, p1);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_64(smem.m.s_x, smem.m.s_xd, X, XD, smem.m.s_tok, c0, cn, n_embd, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll 1
            for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
                const int ib = xh * kXSubs + kb_l;
                uint32_t A[4];
                float w0_l, w0_h, w1_l, w1_h;
                decode_iq2xs_a_pair(smem.m.s_grid, smem.m.s_signs, p0, p1, hdr, ib, t,
                                    A[0], A[1], A[2], A[3], w0_l, w0_h, w1_l, w1_h);
                const uint32_t* const b_kb = smem.m.s_x + kb_l * 8 + ld_b_lane_off;
                const float2* const xd_kb = smem.m.s_xd + kb_l * kXdStr64;
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[2];
                        ldmatrix_x2(B, b_kb + cb * kXLd);
                        const float2 x0 = xd_kb[(cb >> 1) + t];
                        int ci[4];
                        mma_s8_k16_zero(ci, A[0], A[1], B[0]);
                        acc[nt][0] = fmaf(static_cast<float>(ci[0]), w0_l * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(ci[1]), w0_l * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(ci[2]), w1_l * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(ci[3]), w1_l * x0.y, acc[nt][3]);
                        mma_s8_k16_zero(ci, A[2], A[3], B[1]);
                        acc[nt][0] = fmaf(static_cast<float>(ci[0]), w0_h * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(ci[1]), w0_h * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(ci[2]), w1_h * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(ci[3]), w1_h * x0.y, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        __syncthreads();  // protects mainloop SMEM before next kbx or union epilogue reuse
    }

    gu_epilogue_swiglu_q8_64(smem.e.s_ep, acc, is_up, row_local, warp, lane, t,
                             c0, cn, r0, n_ff, h_xd_cols, limit, hq, hd, hds);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 2: gu_iq2s_tc_64_k<N_SB_FIXED> (128T, TILE_CN=64, 31,008 B SMEM, 2 CTA/SM, m16n8k16, 0-ULP expf)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(128, 2) gu_iq2s_tc_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    uint8_t* __restrict__ hq,
    float* __restrict__ hd,
    float* __restrict__ hds,
    int n_embd,
    int n_ff,
    float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ GuIq2sSmem64 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = warp >> 1;
    const int mw = warp & 1;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_embd >> 8);
    const int row_bytes = n_sb * kIq2sSbBytes;
    const int xd_cols = n_embd >> 5;
    const int h_xd_cols = n_ff >> 5;
    const size_t up_off = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const gate_end = gate_base + up_off;
    const uint8_t* const up_base = gate_end;
    const uint8_t* const up_end = up_base + up_off;

    stage_gu_unaligned_sb_64<kIq2sSbBytes, kIq2sRawStride, kIq2sChunks, false>(
        smem.m.s_raw[0], gate_base, gate_end, up_base, up_end, r0, row_bytes, 0, tid);
    cp_commit();
    for (int i = tid; i < 1024; i += 128) {
        const uint64_t g64 = iq2s_grid[i];
        smem.m.s_grid[2 * i] = static_cast<uint32_t>(g64);
        smem.m.s_grid[2 * i + 1] = static_cast<uint32_t>(g64 >> 32);
    }
    if (tid < kTileCn64) smem.m.s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + ((lane >> 3) & 1) * 4;
    const int row_local = mw * 16 + r_g;
    const int row_base = is_up * 32 + row_local;
    const int rb_mod16 = (N_SB_FIXED == 8) ? 0 : (row_bytes & 15);

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if (kbx + 1 < n_sb) {
            stage_gu_unaligned_sb_64<kIq2sSbBytes, kIq2sRawStride, kIq2sChunks, false>(
                smem.m.s_raw[(kbx + 1) & 1], gate_base, gate_end, up_base, up_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        // 82 % 16 == 2; gate_base and up_base are 16B-aligned, so s_off is always even (0, 2, ..., 14).
        const int k_off = (kbx & 7) * 2;
        const int s_off0 = ((N_SB_FIXED == 8) ? k_off : ((r0 + row_local) * rb_mod16 + k_off)) & 15;
        const int s_off1 = ((N_SB_FIXED == 8) ? k_off : ((r0 + row_local + 8) * rb_mod16 + k_off)) & 15;
        uint8_t (*cur)[kIq2sRawStride] = smem.m.s_raw[kbx & 1];
        const uint8_t* const p0 = cur[row_base] + s_off0;
        const uint8_t* const p1 = cur[row_base + 8] + s_off1;
        const Iq2sRowPairHdr hdr = load_iq2s_hdr_pair(p0, p1);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_64(smem.m.s_x, smem.m.s_xd, X, XD, smem.m.s_tok, c0, cn, n_embd, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll 1
            for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
                const int ib = xh * kXSubs + kb_l;
                uint32_t A[4];
                float w0_l, w0_h, w1_l, w1_h;
                decode_iq2s_a_pair(smem.m.s_grid, p0, p1, hdr, ib, t,
                                   A[0], A[1], A[2], A[3], w0_l, w0_h, w1_l, w1_h);
                const uint32_t* const b_kb = smem.m.s_x + kb_l * 8 + ld_b_lane_off;
                const float2* const xd_kb = smem.m.s_xd + kb_l * kXdStr64;
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[2];
                        ldmatrix_x2(B, b_kb + cb * kXLd);
                        const float2 x0 = xd_kb[(cb >> 1) + t];
                        int ci[4];
                        mma_s8_k16_zero(ci, A[0], A[1], B[0]);
                        acc[nt][0] = fmaf(static_cast<float>(ci[0]), w0_l * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(ci[1]), w0_l * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(ci[2]), w1_l * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(ci[3]), w1_l * x0.y, acc[nt][3]);
                        mma_s8_k16_zero(ci, A[2], A[3], B[1]);
                        acc[nt][0] = fmaf(static_cast<float>(ci[0]), w0_h * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(ci[1]), w0_h * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(ci[2]), w1_h * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(ci[3]), w1_h * x0.y, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        __syncthreads();
    }

    gu_epilogue_swiglu_q8_64(smem.e.s_ep, acc, is_up, row_local, warp, lane, t,
                             c0, cn, r0, n_ff, h_xd_cols, limit, hq, hd, hds);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 3: dn_iq2s_scatter_64_k<N_SB_FIXED> (128T, TILE_CN=64, 30,752 B SMEM, 2 CTA/SM, m16n8k16)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(128, 2) dn_iq2s_scatter_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DnIq2sSmem64 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kIq2sSbBytes;
    const int xd_cols = n_ff >> 5;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    if constexpr (N_SB_FIXED == 2) {
        stage_dn_unaligned_sb_64<kIq2sSbBytes, kIq2sRawStride, kIq2sChunks, true>(
            smem.m.s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
        stage_dn_unaligned_sb_64<kIq2sSbBytes, kIq2sRawStride, kIq2sChunks, true>(
            smem.m.s_raw[1], dn_base, dn_end, r0, row_bytes, 1, tid);
        cp_commit();
    } else {
        stage_dn_unaligned_sb_64<kIq2sSbBytes, kIq2sRawStride, kIq2sChunks, true>(
            smem.m.s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
    }
    for (int i = tid; i < 1024; i += 128) {
        const uint64_t g64 = iq2s_grid[i];
        smem.m.s_grid[2 * i] = static_cast<uint32_t>(g64);
        smem.m.s_grid[2 * i + 1] = static_cast<uint32_t>(g64 >> 32);
    }

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + ((lane >> 3) & 1) * 4;
    const int mr0 = warp * 16 + r_g;
    const int mr1 = mr0 + 8;
    const int rb_mod16 = row_bytes & 15;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if constexpr (N_SB_FIXED == 2) {
            if (kbx == 0) cp_wait<1>();
            else cp_wait<0>();
        } else {
            if (kbx + 1 < n_sb) {
                stage_dn_unaligned_sb_64<kIq2sSbBytes, kIq2sRawStride, kIq2sChunks, true>(
                    smem.m.s_raw[(kbx + 1) & 1], dn_base, dn_end, r0, row_bytes, kbx + 1, tid);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const int k_off = (kbx & 7) * 2;
        const int s_off0 = ((r0 + mr0) * rb_mod16 + k_off) & 15;
        const int s_off1 = ((r0 + mr1) * rb_mod16 + k_off) & 15;
        const uint8_t* const p0 = smem.m.s_raw[kbx & 1][mr0] + s_off0;
        const uint8_t* const p1 = smem.m.s_raw[kbx & 1][mr1] + s_off1;
        const Iq2sRowPairHdr hdr = load_iq2s_hdr_pair(p0, p1);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_64(smem.m.s_x, smem.m.s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll 1
            for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
                const int ib = xh * kXSubs + kb_l;
                uint32_t A[4];
                float w0_l, w0_h, w1_l, w1_h;
                decode_iq2s_a_pair(smem.m.s_grid, p0, p1, hdr, ib, t,
                                   A[0], A[1], A[2], A[3], w0_l, w0_h, w1_l, w1_h);
                const uint32_t* const b_kb = smem.m.s_x + kb_l * 8 + ld_b_lane_off;
                const float2* const xd_kb = smem.m.s_xd + kb_l * kXdStr64;
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[2];
                        ldmatrix_x2(B, b_kb + cb * kXLd);
                        const float2 x0 = xd_kb[(cb >> 1) + t];
                        int ci[4];
                        mma_s8_k16_zero(ci, A[0], A[1], B[0]);
                        acc[nt][0] = fmaf(static_cast<float>(ci[0]), w0_l * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(ci[1]), w0_l * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(ci[2]), w1_l * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(ci[3]), w1_l * x0.y, acc[nt][3]);
                        mma_s8_k16_zero(ci, A[2], A[3], B[1]);
                        acc[nt][0] = fmaf(static_cast<float>(ci[0]), w0_h * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(ci[1]), w0_h * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(ci[2]), w1_h * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(ci[3]), w1_h * x0.y, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        if (kbx + 1 < n_sb) __syncthreads();
    }

    dn_epilogue_scatter_64(smem.e.s_ep, acc, mr0, mr1, warp, lane, t,
                           c0, cn, r0, n_embd, acc_rows, tok_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)row_w; (void)HQ; (void)HD;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 4: dn_iq2s_scatter_128_k<N_SB_FIXED> (256T, TILE_CN=128, 47,136 B SMEM, 2 CTA/SM, m16n8k16, 0-spill)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(256, 2) dn_iq2s_scatter_128_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DnIq2sSmem128 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tg = lane & 3;
    const int mw = warp >> 2;
    const int nw = warp & 3;
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kIq2sSbBytes;
    const int xd_cols = n_ff >> 5;
    const int rb_mod16 = row_bytes & 15;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    stage_dn_unaligned_sb_256<kIq2sSbBytes, kIq2sRawStride, kIq2sChunks, true>(
        smem.m.s_raw, dn_base, dn_end, r0, row_bytes, 0, tid);
    cp_commit();
    for (int i = tid; i < 1024; i += 256) {
        const uint64_t g64 = iq2s_grid[i];
        smem.m.s_grid[2 * i] = static_cast<uint32_t>(g64);
        smem.m.s_grid[2 * i + 1] = static_cast<uint32_t>(g64 >> 32);
    }

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc0[nt][k] = 0.0f;
            acc1[nt][k] = 0.0f;
        }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        const int k_off = (kbx & 7) * 2;  // 82 % 16 == 2

        decode_iq2s_half_sb(smem.m.s_raw, smem.m.s_grid, smem.m.s_w, smem.m.s_wsm, r0, rb_mod16, k_off, 0, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, HQ, HD, c0, cn, n_ff, xd_cols, kbx, 0, tid);
        __syncthreads();

        mma_k16_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xd,
                        row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        __syncthreads();

        decode_iq2s_half_sb(smem.m.s_raw, smem.m.s_grid, smem.m.s_w, smem.m.s_wsm, r0, rb_mod16, k_off, 1, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, HQ, HD, c0, cn, n_ff, xd_cols, kbx, 1, tid);
        __syncthreads();

        if (kbx + 1 < n_sb) {
            stage_dn_unaligned_sb_256<kIq2sSbBytes, kIq2sRawStride, kIq2sChunks, true>(
                smem.m.s_raw, dn_base, dn_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
        }

        mma_k16_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xd,
                        row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);

        if (kbx + 1 < n_sb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    dn_epilogue_scatter_128(smem.e.s_ep, acc0, acc1, mw, cb_warp, warp, lane, g, tg,
                            c0, cn, r0, n_embd, acc_rows, tok_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)row_w; (void)HQ; (void)HD;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 5: dn_iq3xxs_scatter_64_k<N_SB_FIXED> (128T, TILE_CN=64, 25,760 B SMEM, 2 CTA/SM, m16n8k32)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(128, 2) dn_iq3xxs_scatter_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DnIq3xxsSmem64 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kIq3xxsSbBytes;
    const int xd_cols = n_ff >> 5;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    if constexpr (N_SB_FIXED == 2) {
        stage_dn_unaligned_sb_64<kIq3xxsSbBytes, kIq3xxsRawStride, kIq3xxsChunks, true>(
            smem.m.s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
        stage_dn_unaligned_sb_64<kIq3xxsSbBytes, kIq3xxsRawStride, kIq3xxsChunks, true>(
            smem.m.s_raw[1], dn_base, dn_end, r0, row_bytes, 1, tid);
        cp_commit();
    } else {
        stage_dn_unaligned_sb_64<kIq3xxsSbBytes, kIq3xxsRawStride, kIq3xxsChunks, true>(
            smem.m.s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
    }
    for (int i = tid; i < 256; i += 128) smem.m.s_grid[i] = iq3xxs_grid[i];
    smem.m.s_signs[tid] = ksigns_iq2xs[tid];

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    // ldmatrix.m8n8.x4 lane address: loads two consecutive 32-value sub-blocks for B.
    const int ld_b_lane_off = (lane & 7) * kXLd + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const int mr0 = warp * 16 + r_g;
    const int mr1 = mr0 + 8;
    const int rb_mod16 = row_bytes & 15;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if constexpr (N_SB_FIXED == 2) {
            if (kbx == 0) cp_wait<1>();
            else cp_wait<0>();
        } else {
            if (kbx + 1 < n_sb) {
                stage_dn_unaligned_sb_64<kIq3xxsSbBytes, kIq3xxsRawStride, kIq3xxsChunks, true>(
                    smem.m.s_raw[(kbx + 1) & 1], dn_base, dn_end, r0, row_bytes, kbx + 1, tid);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        // 98 % 16 == 2; dn_base is 16B-aligned, so s_off is always even (0, 2, ..., 14).
        const int k_off = (kbx & 7) * 2;
        const int s_off0 = ((r0 + mr0) * rb_mod16 + k_off) & 15;
        const int s_off1 = ((r0 + mr1) * rb_mod16 + k_off) & 15;
        const uint8_t* const p0 = smem.m.s_raw[kbx & 1][mr0] + s_off0;
        const uint8_t* const p1 = smem.m.s_raw[kbx & 1][mr1] + s_off1;
        const float d0_quarter = load_f16_smem(p0) * 0.25f;
        const float d1_quarter = load_f16_smem(p1) * 0.25f;

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_64(smem.m.s_x, smem.m.s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll
            for (int kb_l = 0; kb_l < kXSubs; kb_l += 2) {
                const int ib0 = xh * kXSubs + kb_l;
                uint32_t A0[4], A1[4];
                float ws0_0, ws1_0, ws0_1, ws1_1;
                decode_iq3xxs_a_pair(smem.m.s_grid, smem.m.s_signs, p0, p1, d0_quarter, d1_quarter,
                                     ib0, t, A0[0], A0[1], A0[2], A0[3], ws0_0, ws1_0);
                decode_iq3xxs_a_pair(smem.m.s_grid, smem.m.s_signs, p0, p1, d0_quarter, d1_quarter,
                                     ib0 + 1, t, A1[0], A1[1], A1[2], A1[3], ws0_1, ws1_1);
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[4];
                        ldmatrix_x4(B, smem.m.s_x + cb * kXLd + kb_l * 8 + ld_b_lane_off);
                        const float2 x0 = smem.m.s_xd[kb_l * kXdStr64 + (cb >> 1) + t];
                        const float2 x1 = smem.m.s_xd[(kb_l + 1) * kXdStr64 + (cb >> 1) + t];
                        int c0i[4], c1i[4];
                        mma_s8_k32_zero(c0i, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
                        mma_s8_k32_zero(c1i, A1[0], A1[1], A1[2], A1[3], B[2], B[3]);
                        acc[nt][0] = fmaf(static_cast<float>(c0i[0]), ws0_0 * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c0i[1]), ws0_0 * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c0i[2]), ws1_0 * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c0i[3]), ws1_0 * x0.y, acc[nt][3]);
                        acc[nt][0] = fmaf(static_cast<float>(c1i[0]), ws0_1 * x1.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c1i[1]), ws0_1 * x1.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c1i[2]), ws1_1 * x1.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c1i[3]), ws1_1 * x1.y, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        if (kbx + 1 < n_sb) __syncthreads();
    }

    dn_epilogue_scatter_64(smem.e.s_ep, acc, mr0, mr1, warp, lane, t,
                           c0, cn, r0, n_embd, acc_rows, tok_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)row_w; (void)HQ; (void)HD;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 6: dn_iq3xxs_scatter_128_k<N_SB_FIXED> (256T, TILE_CN=128, 39,328 B SMEM, 2 CTA/SM, m16n8k32, 0-spill)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(256, 2) dn_iq3xxs_scatter_128_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DnIq3xxsSmem128 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tg = lane & 3;
    const int mw = warp >> 2;
    const int nw = warp & 3;
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kIq3xxsSbBytes;
    const int xd_cols = n_ff >> 5;
    const int rb_mod16 = row_bytes & 15;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    stage_dn_unaligned_sb_256<kIq3xxsSbBytes, kIq3xxsRawStride, kIq3xxsChunks, true>(
        smem.m.s_raw, dn_base, dn_end, r0, row_bytes, 0, tid);
    cp_commit();
    smem.m.s_grid[tid] = iq3xxs_grid[tid];
    if (tid < 128) smem.m.s_signs[tid] = ksigns_iq2xs[tid];

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc0[nt][k] = 0.0f;
            acc1[nt][k] = 0.0f;
        }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        const int k_off = (kbx & 7) * 2;  // 98 % 16 == 2

        decode_iq3xxs_half_sb(smem.m.s_raw, smem.m.s_grid, smem.m.s_signs, smem.m.s_w, smem.m.s_ws,
                              r0, rb_mod16, k_off, 0, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, HQ, HD, c0, cn, n_ff, xd_cols, kbx, 0, tid);
        __syncthreads();

        mma_k32_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_ws, smem.m.s_xd,
                        row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        __syncthreads();

        decode_iq3xxs_half_sb(smem.m.s_raw, smem.m.s_grid, smem.m.s_signs, smem.m.s_w, smem.m.s_ws,
                              r0, rb_mod16, k_off, 1, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, HQ, HD, c0, cn, n_ff, xd_cols, kbx, 1, tid);
        __syncthreads();

        if (kbx + 1 < n_sb) {
            stage_dn_unaligned_sb_256<kIq3xxsSbBytes, kIq3xxsRawStride, kIq3xxsChunks, true>(
                smem.m.s_raw, dn_base, dn_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
        }

        mma_k32_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_ws, smem.m.s_xd,
                        row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);

        if (kbx + 1 < n_sb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    dn_epilogue_scatter_128(smem.e.s_ep, acc0, acc1, mw, cb_warp, warp, lane, g, tg,
                            c0, cn, r0, n_embd, acc_rows, tok_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)row_w; (void)HQ; (void)HD;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

bool check_common(const Args& a) noexcept {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    if (!enabled() || !device_supported()) return false;
    if (!a.slot0 || !a.slot_at || !a.bounds || !a.hq || !a.scratch) return false;
    if (a.n_cached <= 0 || a.rc <= 0) return false;
    if (a.n_embd <= 0 || a.n_ff <= 0 || (a.n_embd % 256) != 0 || (a.n_ff % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.slot0) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.hq) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.scratch) & 3u) != 0) return false;
    const size_t max_groups_sz = static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64);
    if (max_groups_sz == 0 || max_groups_sz > static_cast<size_t>(kMaxGridY)) return false;
    if (a.scratch_bytes < required_scratch_bytes(a.n_cached, a.rc)) return false;
    return true;
}

template <class KernelPtr>
int check_kernel_sm80(KernelPtr fn) noexcept {
    cudaFuncAttributes fa{};
    const cudaError_t err = cudaFuncGetAttributes(&fa, fn);
    if (err == cudaErrorStreamCaptureUnsupported) {
        (void)cudaGetLastError();
        return -1;  // transient during CUDA Graph capture: do not cache failure
    }
    if (err != cudaSuccess) {
        (void)cudaGetLastError();
        return (err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction) ? 0 : -1;
    }
    return (fa.ptxVersion >= 80 && fa.binaryVersion >= 80) ? 1 : 0;
}

}  // namespace

bool enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return tier_or_env_enabled();
}

void set_override(int mode) noexcept {
    g_override.store(mode, std::memory_order_relaxed);
}

bool device_supported() noexcept {
    // Never swallow a pre-existing sticky CUDA error.
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= kMaxDevs) return false;
    const int cached = g_dev_supported[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (major < 8) {
        g_dev_supported[dev].store(1, std::memory_order_release);
        return false;
    }
    // Check SM80+ attributes across all 6 kernels (also lazily preloads cubins once per device).
    const int checks[6] = {
        check_kernel_sm80(gu_iq2xs_tc_64_k<8>),
        check_kernel_sm80(gu_iq2s_tc_64_k<8>),
        check_kernel_sm80(dn_iq2s_scatter_64_k<2>),
        check_kernel_sm80(dn_iq2s_scatter_128_k<2>),
        check_kernel_sm80(dn_iq3xxs_scatter_64_k<2>),
        check_kernel_sm80(dn_iq3xxs_scatter_128_k<2>),
    };
    for (int r : checks) {
        if (r < 0) return false;  // transient error: do not cache
        if (r == 0) {
            g_dev_supported[dev].store(1, std::memory_order_release);
            return false;
        }
    }
    g_dev_supported[dev].store(2, std::memory_order_release);
    return true;
}

bool gu_ok(const Args& a) noexcept {
    if (!check_common(a)) return false;
    if (!a.tok_ids || !a.xq || a.q_rows <= 0) return false;
    const bool is_iq2xs = (a.gu_type == kTypeIq2Xs && a.u_type == kTypeIq2Xs);
    const bool is_iq2s = (a.gu_type == kTypeIq2S && a.u_type == kTypeIq2S);
    if (!is_iq2xs && !is_iq2s) return false;
    const size_t sb_bytes = is_iq2xs ? kIq2xsSbBytes : kIq2sSbBytes;
    const size_t exp_gu = static_cast<size_t>(a.n_ff) * static_cast<size_t>(a.n_embd / 256) * sb_bytes;
    if (a.gu_bytes != exp_gu || (a.gu_bytes & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.xq) & 15u) != 0) return false;
    return true;
}

bool dn_scatter_ok(const Args& a) noexcept {
    if (!check_common(a)) return false;
    if (!a.tok_ids || !a.row_w || !a.out || a.acc_rows <= 0) return false;
    if (a.d_type != kTypeIq3Xxs && a.d_type != kTypeIq2S) return false;
    const size_t sb_bytes = (a.d_type == kTypeIq3Xxs) ? kIq3xxsSbBytes : kIq2sSbBytes;
    const size_t exp_dn = static_cast<size_t>(a.n_embd) * static_cast<size_t>(a.n_ff / 256) * sb_bytes;
    if (a.d_bytes != exp_dn || (a.d_bytes & 15u) != 0 || (a.down_off & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.out) & 3u) != 0) return false;
    return true;
}

bool run_gu(const Args& a, void* stream, bool plan_groups) noexcept {
    if (!gu_ok(a)) return false;
    const int max_groups = static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64));
    auto* const groups = static_cast<GroupDesc*>(a.scratch);
    const auto* const x_q = static_cast<const uint8_t*>(a.xq);
    const auto* const x_d = reinterpret_cast<const float*>(
        x_q + static_cast<size_t>(a.q_rows) * static_cast<size_t>(a.n_embd));
    auto* const h_q = static_cast<uint8_t*>(a.hq);
    auto* const h_d = reinterpret_cast<float*>(h_q + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff));
    auto* const h_ds = h_d + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff / 32);

    cudaStream_t s = cs(stream);
    if (plan_groups) {
        plan_groups_k<64><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
        if (!report_cuda_err("run_gu plan_groups_k<64>")) return false;
    }

    const dim3 gu_grid(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(max_groups));
    if (a.gu_type == kTypeIq2S) {
        if (a.n_embd == 2048) {
            gu_iq2s_tc_64_k<8><<<gu_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        } else {
            gu_iq2s_tc_64_k<0><<<gu_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        }
        return report_cuda_err("gu_iq2s_tc_64_k");
    }
    if (a.n_embd == 2048) {
        gu_iq2xs_tc_64_k<8><<<gu_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
            h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    } else {
        gu_iq2xs_tc_64_k<0><<<gu_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
            h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    }
    return report_cuda_err("gu_iq2xs_tc_64_k");
}

bool run_dn_scatter(const Args& a, void* stream, bool plan_groups) noexcept {
    if (!dn_scatter_ok(a)) return false;
    const bool use_128 = uses_128_tile(a.n_cached, a.rc);
    const int max_groups = use_128
                               ? static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 128))
                               : static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64));
    auto* const groups = static_cast<GroupDesc*>(a.scratch);
    const auto* const h_q = static_cast<const uint8_t*>(a.hq);
    const auto* const h_d = reinterpret_cast<const float*>(
        h_q + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff));

    cudaStream_t s = cs(stream);
    if (use_128) {
        // Always replan for 128-row tiles since run_gu produces 64-row tiles.
        plan_groups_k<128><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
        if (!report_cuda_err("run_dn_scatter plan_groups_k<128>")) return false;
    } else if (plan_groups) {
        plan_groups_k<64><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
        if (!report_cuda_err("run_dn_scatter plan_groups_k<64>")) return false;
    }

    const dim3 dn_grid(static_cast<unsigned>(a.n_embd / 64), static_cast<unsigned>(max_groups));
    if (a.d_type == kTypeIq3Xxs) {
        if (use_128) {
            if (a.n_ff == 512) {
                dn_iq3xxs_scatter_128_k<2><<<dn_grid, 256, 0, s>>>(
                    a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
                    a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
            } else {
                dn_iq3xxs_scatter_128_k<0><<<dn_grid, 256, 0, s>>>(
                    a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
                    a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
            }
            return report_cuda_err("dn_iq3xxs_scatter_128_k");
        }
        if (a.n_ff == 512) {
            dn_iq3xxs_scatter_64_k<2><<<dn_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        } else {
            dn_iq3xxs_scatter_64_k<0><<<dn_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        }
        return report_cuda_err("dn_iq3xxs_scatter_64_k");
    }

    if (use_128) {
        if (a.n_ff == 512) {
            dn_iq2s_scatter_128_k<2><<<dn_grid, 256, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        } else {
            dn_iq2s_scatter_128_k<0><<<dn_grid, 256, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        }
        return report_cuda_err("dn_iq2s_scatter_128_k");
    }
    if (a.n_ff == 512) {
        dn_iq2s_scatter_64_k<2><<<dn_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
            a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    } else {
        dn_iq2s_scatter_64_k<0><<<dn_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
            a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    }
    return report_cuda_err("dn_iq2s_scatter_64_k");
}

static void preload_iq2_tc_cubins_impl() noexcept {
#if !defined(STRATA_POLY_NO_SM80_CUDA)
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(plan_groups_k<64>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(plan_groups_k<128>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_iq2xs_tc_64_k<8>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_iq2s_tc_64_k<8>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_iq2s_scatter_64_k<2>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_iq2s_scatter_128_k<2>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_iq3xxs_scatter_64_k<2>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_iq3xxs_scatter_128_k<2>));
    (void) cudaGetLastError();
#endif
}

}  // namespace strata::poly::moe_iq2_tc

namespace strata::poly::qwen4_preload_detail {
void preload_moe_iq2_tc_cubins() noexcept { moe_iq2_tc::preload_iq2_tc_cubins_impl(); }
}  // namespace strata::poly::qwen4_preload_detail
