// src/poly/moe_q6k_q80_tc.cu - Opt-in CUDA SM80+ Q6_K & SM100+ Q8_0 MoE prefill TC kernels.
//
// Strictly SM80+ portable PTX (cp.async, ldmatrix.m8n8.{x2,x4}, mma.sync.m16n8{k16,k32}), zero host sync,
// zero hot-path cudaMalloc, pure static SMEM <= 48 KiB (2 CTA/SM, zero dynamic SMEM, CUDA Graph safe):
//   - gu_q6k_tc_64_k<N_SB_FIXED>         (128T, TILE_CN=64,  41,248 B static SMEM, 2 CTA/SM, m16n8k16)
//   - gu_q6k_tc_128_k<N_SB_FIXED>        (256T, TILE_CN=128, 47,136 B static SMEM, 2 CTA/SM, 2Mx4N, m16n8k16)
//   - gu_q8_0_tc_64_k<N_K128_FIXED>      (128T, 64M x 64N,   30,240 B static SMEM,  2 CTA/SM, m16n8k32, SM100+)
//   - gu_q8_0_tc_128_k<N_K128_FIXED>     (512T, 128M x 128N, 60,448 B dynamic SMEM, 1 CTA/SM, cp.async.cg W + reg-pipe X, SM100+)
//   - dn_q8_0_scatter_64_k<N_K128_FIXED> (128T, 64M x 64N,   29,984 B static SMEM,  2 CTA/SM, m16n8k32, SM100+)
//   - dn_q8_0_scatter_128_k<N_K128_FIXED>(512T, 128M x 128N, 59,936 B dynamic SMEM, 1 CTA/SM, L2-pinned swapped-grid scatter, SM100+)
#include "moe_q6k_q80_tc.hpp"

#if defined(STRATA_POLY_NO_SM80_CUDA)

namespace strata::poly::moe_q6k_q80_tc {

bool enabled() noexcept { return false; }
void set_override(int) noexcept {}
void set_tile_override(int) noexcept {}
bool device_supported() noexcept { return false; }
bool device_supported_q8_0() noexcept { return false; }
bool gu_ok(const Args&) noexcept { return false; }
bool dn_scatter_ok(const Args&) noexcept { return false; }
bool run_gu(const Args&, void*, bool) noexcept { return false; }
bool run_dn_scatter(const Args&, void*, bool) noexcept { return false; }

}  // namespace strata::poly::moe_q6k_q80_tc

namespace strata::poly::qwen4_preload_detail {
void preload_moe_q6k_q80_tc_cubins() noexcept {}
}  // namespace strata::poly::qwen4_preload_detail

#else  // !STRATA_POLY_NO_SM80_CUDA

#include "moe_kquant_tc.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>

namespace strata::poly::moe_q6k_q80_tc {
namespace {

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ6K = 14;
constexpr int kQ80BlkBytes = 34;
constexpr int kQ80SbBytes = 272;            // 8 * 34 B = 17 * 16 B (256 elements)
constexpr int kQ6kSbBytes = 210;

constexpr int kMaxDevs = 64;
constexpr int kMaxGridY = 65535;

constexpr int kSbVals = 256;
constexpr int kSubVals = 32;
constexpr int kXSubs = 4;
constexpr int kWLd = 36;                    // 32 + 4 uint32_t (144 B/row, 0 bank conflicts for ldmatrix)
constexpr int kXLd = kXSubs * 8 + 4;        // 36 uint32_t (144 B/row)

// 64-row tile (128T, static SMEM <= 48 KiB, 2 CTA/SM)
constexpr int kTileCn64 = 64;
constexpr int kXdStr64 = kTileCn64 / 2 + 1; // 33 float2 pairs/sub-block
constexpr int kEpStr64 = 33;                // float[64][33] = 8,448 B
constexpr int kDnEpStr64 = 65;              // float[64][65] = 16,640 B (0 bank conflicts)
constexpr int kQ6kRawStride64 = 240;        // 15 * 16 B >= max(s_off+210)=224 B

// 128-row tile (256T, static SMEM <= 48 KiB, 2 CTA/SM, 2Mx4N NA=2)
constexpr int kTileCn128 = 128;
constexpr int kXdStr128 = kTileCn128 / 2 + 1;  // 65 float2 pairs/sub-block
constexpr int kDnEpStr128 = 65;                // float[128][65] = 33,280 B (0 bank conflicts)
constexpr int kWsmStr = 5;                     // 4 + 1 float2/row (2,560 B, 0 bank conflicts)
constexpr int kWdStr = 5;                      // 4 + 1 float/row  (0 bank conflicts)
constexpr int kQ6kRawStride128 = 224;          // 14 * 16 B >= max(s_off+210)=224 B
constexpr int kQ80RawStride = 144;             //  9 * 16 B == max(sh=8 + 4*34)=144 B (k128)

union GuQ6kSmem128 {
    struct Main {
        alignas(16) uint32_t s_w[64 * kWLd];            //  9,216 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];    // 18,432 B
        alignas(8)  float2   s_wsm[64 * kWsmStr];       //  2,560 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr128];  //  2,080 B
        alignas(16) uint8_t  s_raw[64][kQ6kRawStride128]; // 14,336 B
        alignas(16) int      s_tok[kTileCn128];         //    512 B -> total 47,136 B
    } m;
    struct EpGu {
        alignas(16) float    s_ep[2][kTileCn128][kEpStr64]; // 33,792 B
    } e;
};

union GuQ80Smem64 {
    struct Main {
        alignas(16) uint32_t s_w[64 * kWLd];             //  9,216 B
        alignas(16) uint32_t s_x[kTileCn64 * kXLd];      //  9,216 B
        alignas(16) float    s_wd[64 * kWdStr];          //  1,280 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr64];    //  1,056 B
        alignas(16) uint8_t  s_raw[64][kQ80RawStride];   //  9,216 B
        alignas(16) int      s_tok[kTileCn64];           //    256 B -> total 30,240 B
    } m;
    struct EpGu {
        alignas(16) float    s_ep[2][kTileCn64][kEpStr64]; // 16,896 B
    } e;
};

union GuQ80Smem128 {
    struct Main {
        alignas(16) uint8_t  s_raw[128][kQ80RawStride];       // 18,432 B
        alignas(16) uint32_t s_w[128 * kWLd];                 // 18,432 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];          // 18,432 B
        alignas(16) float    s_wd[128 * kWdStr];              //  2,560 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr128];        //  2,080 B
        alignas(16) int      s_tok[kTileCn128];               //    512 B -> total 60,448 B (59.0 KiB opt-in)
    } m;
    struct EpGu {
        alignas(16) float    s_ep[2][kTileCn128][kEpStr64];   // 33,792 B (2-pass 32-col flush)
    } e;
};

union DnQ80Smem64 {
    struct Main {
        alignas(16) uint32_t s_w[64 * kWLd];             //  9,216 B
        alignas(16) uint32_t s_x[kTileCn64 * kXLd];      //  9,216 B
        alignas(16) float    s_wd[64 * kWdStr];          //  1,280 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr64];    //  1,056 B
        alignas(16) uint8_t  s_raw[64][kQ80RawStride];   //  9,216 B -> total 29,984 B
    } m;
    struct EpDn {
        alignas(16) float    s_ep[kTileCn64][kDnEpStr64]; // 16,640 B
    } e;
};

union DnQ80Smem128 {
    struct Main {
        alignas(16) uint8_t  s_raw[128][kQ80RawStride];       // 18,432 B
        alignas(16) uint32_t s_w[128 * kWLd];                 // 18,432 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];          // 18,432 B
        alignas(16) float    s_wd[128 * kWdStr];              //  2,560 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr128];        //  2,080 B -> total 59,936 B (58.5 KiB opt-in)
    } m;
    struct EpDn {
        alignas(16) float    s_ep[kTileCn128][kDnEpStr128];   // 33,280 B (2-pass 64-col flush)
    } e;
};

constexpr size_t kSmemGuQ6k64 = 2u * 64u * kQ6kRawStride64 + kTileCn64 * kXLd * sizeof(uint32_t) +
                                kXSubs * kXdStr64 * sizeof(float2) + kTileCn64 * sizeof(int);

static_assert(sizeof(block_q8_0) == kQ80BlkBytes, "block_q8_0 must be 34 bytes");
static_assert(sizeof(block_q6_K) == kQ6kSbBytes, "block_q6_K must be 210 bytes");
static_assert(kSmemGuQ6k64 == 41248u && kSmemGuQ6k64 <= 49152u, "gu_q6k_64 SMEM must be <= 48 KiB");
static_assert(sizeof(GuQ6kSmem128) == 47136u && sizeof(GuQ6kSmem128) <= 49152u,
              "GuQ6kSmem128 must be <= 48 KiB for 2 CTA/SM");
static_assert(sizeof(GuQ80Smem64) == 30240u && sizeof(GuQ80Smem64) <= 49152u,
              "GuQ80Smem64 must be <= 48 KiB for 2 CTA/SM");
static_assert(sizeof(GuQ80Smem128) == 60448u && sizeof(GuQ80Smem128) <= 98304u,
              "GuQ80Smem128 must fit SM100+ opt-in dynamic SMEM");
static_assert(sizeof(DnQ80Smem64) == 29984u && sizeof(DnQ80Smem64) <= 49152u,
              "DnQ80Smem64 must be <= 48 KiB for 2 CTA/SM");
static_assert(sizeof(DnQ80Smem128) == 59936u && sizeof(DnQ80Smem128) <= 98304u,
              "DnQ80Smem128 must fit SM100+ opt-in dynamic SMEM");
static_assert(kTileCn64 * kEpStr64 * sizeof(float) <= 64u * kQ6kRawStride64,
              "gu_q6k_64 epilogue must fit s_raw[0]");

std::atomic<int> g_override{-1};
std::atomic<int> g_tile_override{-1};              // -1 = auto, 64 = force 64-row, 128 = force 128-row
std::atomic<int> g_dev_supported[kMaxDevs]{};      // 0 = unknown, 1 = unsupported, 2 = supported (SM80+)
std::atomic<int> g_dev_q80_supported[kMaxDevs]{};  // 0 = unknown, 1 = unsupported, 2 = supported (SM100+)

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

bool resolve_use_128(int n_cached, int rc) noexcept {
    const int ov = g_tile_override.load(std::memory_order_relaxed);
    if (ov == 64) return false;
    if (ov == 128) return true;
    return uses_128_tile(n_cached, rc);
}

bool report_cuda_err(const char* where) noexcept {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[strata-poly] moe_q6k_tc: %s failed: %s\n", where, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// ---- GPU plan kernel (1 block x 256 threads, zero host sync, TILE_CN = 64 or 128) ----
template <int TILE_CN>
__global__ void plan_groups_k(const int32_t* __restrict__ bounds, int n_cached, int rc,
                              GroupDesc* __restrict__ out_groups, int max_groups) {
    static_assert(TILE_CN == 64 || TILE_CN == 128, "TILE_CN must be 64 or 128");
    constexpr int kShift = (TILE_CN == 128) ? 7 : 6;
    __shared__ int s_warp_tot[8];
    __shared__ int s_base_off;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    if (tid == 0) s_base_off = 0;
    __syncthreads();

    for (int e0 = 0; e0 < n_cached; e0 += 256) {
        const int g = e0 + tid;
        int start = 0, cnt = 0, n_grp = 0;
        if (g < n_cached) {
            start = bounds[g];
            const int end = bounds[g + 1];
            cnt = end - start;
            if (cnt > 0) n_grp = (cnt + TILE_CN - 1) >> kShift;
        }
        int excl = n_grp;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, excl, off);
            if (lane >= off) excl += v;
        }
        const int warp_sum = __shfl_sync(0xffffffffu, excl, 31);
        excl -= n_grp;
        if (lane == 31) s_warp_tot[warp] = warp_sum;
        __syncthreads();

        int warp_off = 0;
#pragma unroll
        for (int w = 0; w < 8; ++w) {
            if (w < warp) warp_off += s_warp_tot[w];
        }
        const int chunk_base = s_base_off;
        const int my_base = chunk_base + warp_off + excl;
        for (int k = 0; k < n_grp; ++k) {
            const int pos = my_base + k;
            if (pos < max_groups) {
                const int off = k << kShift;
                const int c = (cnt - off > TILE_CN) ? TILE_CN : (cnt - off);
                out_groups[pos] = GroupDesc{g, start + off, c};
            }
        }
        __syncthreads();
        if (tid == 0) {
            int chunk_tot = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) chunk_tot += s_warp_tot[w];
            s_base_off = chunk_base + chunk_tot;
        }
        __syncthreads();
    }

    const int total = s_base_off;
    for (int pos = total + tid; pos < max_groups; pos += 256) out_groups[pos] = GroupDesc{0, 0, 0};
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// ---- SM80+ PTX primitives ----
__device__ __forceinline__ void mma_s8_k16_zero(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

__device__ __forceinline__ void mma_s8_k32_zero(
    int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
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
__device__ __forceinline__ void cp_async16_full(void* dst, const void* src) {
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src)
                     : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src)
                     : "memory");
    }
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

__device__ __forceinline__ void cp_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_wait() { asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory"); }

__device__ __forceinline__ uint16_t ld_u16_smem(const uint8_t* p) { return *reinterpret_cast<const uint16_t*>(p); }
__device__ __forceinline__ uint32_t ld_u32_smem(const uint8_t* p) { return *reinterpret_cast<const uint32_t*>(p); }
__device__ __forceinline__ uint32_t ld_u32_align2_smem(const uint8_t* p) {
    return static_cast<uint32_t>(ld_u16_smem(p)) | (static_cast<uint32_t>(ld_u16_smem(p + 2)) << 16);
}

__device__ __forceinline__ void ld_4u32_align2_smem(const uint8_t* p, uint32_t sh, uint32_t (&out)[4]) {
    const uint8_t* const b = p - (sh >> 3);
    const uint32_t w0 = ld_u32_smem(b + 0);
    const uint32_t w1 = ld_u32_smem(b + 4);
    const uint32_t w2 = ld_u32_smem(b + 8);
    const uint32_t w3 = ld_u32_smem(b + 12);
    const uint32_t w4 = sh ? static_cast<uint32_t>(ld_u16_smem(b + 16)) : 0u;
    out[0] = __funnelshift_r(w0, w1, sh);
    out[1] = __funnelshift_r(w1, w2, sh);
    out[2] = __funnelshift_r(w2, w3, sh);
    out[3] = __funnelshift_r(w3, w4, sh);
}

__device__ __forceinline__ float load_f16_smem(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16_smem(p)));
}

__device__ __forceinline__ uint32_t q6k_sub32(uint32_t u6) {
    return ((u6 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

// ---- 64-Row Tile Helpers (128T) ----
template <bool USE_CA>
__device__ __forceinline__ void stage_gu_q6k_sb_64(
    uint8_t (*dst)[kQ6kRawStride64],
    const uint8_t* gate_base, const uint8_t* gate_end,
    const uint8_t* up_base, const uint8_t* up_end,
    int r0, int row_bytes, int kbx, int tid) {
    constexpr int kChunks = 14;
    constexpr int kHalfChunks = 32 * kChunks;
    constexpr int kIters = (kHalfChunks + 127) / 128;
    const size_t k_off = static_cast<size_t>(kbx) * kQ6kSbBytes;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 128 + tid;
        if (i < kHalfChunks) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const size_t row_off = static_cast<size_t>(r0 + r) * static_cast<size_t>(row_bytes) + k_off;

            const uint8_t* const g_src = gate_base + row_off;
            const uint8_t* const g_aln =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(g_src) & ~static_cast<uintptr_t>(15u));
            const uint8_t* const g_cp = g_aln + static_cast<size_t>(c) * 16u;
            const bool g_act = (g_cp < g_src + kQ6kSbBytes) && (g_cp < gate_end);
            int g_sz = 0;
            if (g_act) { const ptrdiff_t rem = gate_end - g_cp; g_sz = rem < 16 ? static_cast<int>(rem) : 16; }
            cp_async16_z<USE_CA>(dst[r] + c * 16, g_act ? g_cp : gate_base, g_sz);

            const uint8_t* const u_src = up_base + row_off;
            const uint8_t* const u_aln =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(u_src) & ~static_cast<uintptr_t>(15u));
            const uint8_t* const u_cp = u_aln + static_cast<size_t>(c) * 16u;
            const bool u_act = (u_cp < u_src + kQ6kSbBytes) && (u_cp < up_end);
            int u_sz = 0;
            if (u_act) { const ptrdiff_t rem = up_end - u_cp; u_sz = rem < 16 ? static_cast<int>(rem) : 16; }
            cp_async16_z<USE_CA>(dst[32 + r] + c * 16, u_act ? u_cp : up_base, u_sz);
        }
    }
}

__device__ __forceinline__ void stage_x_and_xd_64(
    uint32_t* __restrict__ s_x, float2* __restrict__ s_xd,
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    const int* __restrict__ s_tok, int k_stride, int xd_cols, int kbx, int xh, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;
    const int x_col_base = kbx * kSbVals + xh * (kXSubs * kSubVals) + c * 16;
    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 16;
        xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(s_tok[r]) * k_stride + x_col_base));
    }
    const int kb_l = tid >> 5;
    const int p = tid & 31;
    const int blk = kbx * 8 + xh * kXSubs + kb_l;
    const float d0 = __ldg(XD + static_cast<size_t>(s_tok[2 * p]) * xd_cols + blk);
    const float d1 = __ldg(XD + static_cast<size_t>(s_tok[2 * p + 1]) * xd_cols + blk);
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        *reinterpret_cast<uint4*>(s_x + (r_base + it * 16) * kXLd + c * 4) = xv[it];
    }
    s_xd[kb_l * kXdStr64 + p] = make_float2(d0, d1);
}

__device__ __forceinline__ void decode_q6k_a_pair(
    const uint8_t* __restrict__ p0, const uint8_t* __restrict__ p1,
    float d0, float d1,
    uint32_t qh0_lo, uint32_t qh0_hi, uint32_t qh1_lo, uint32_t qh1_hi,
    int ib, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& ws0_lo, float& ws0_hi, float& ws1_lo, float& ws1_hi) {
    const int h = ib >> 2;
    const int k4 = ib & 3;
    const int ql_off = 64 * h + 32 * (k4 & 1) + 4 * t;
    const int ql_sh = 4 * (k4 >> 1);
    const int qh_sh = 2 * k4;

    const uint32_t l0_lo = (ld_u32_align2_smem(p0 + ql_off) >> ql_sh) & 0x0F0F0F0Fu;
    const uint32_t l1_lo = (ld_u32_align2_smem(p1 + ql_off) >> ql_sh) & 0x0F0F0F0Fu;
    const uint32_t l0_hi = (ld_u32_align2_smem(p0 + ql_off + 16) >> ql_sh) & 0x0F0F0F0Fu;
    const uint32_t l1_hi = (ld_u32_align2_smem(p1 + ql_off + 16) >> ql_sh) & 0x0F0F0F0Fu;

    a0 = q6k_sub32(l0_lo | (((qh0_lo >> qh_sh) & 0x03030303u) << 4));
    a1 = q6k_sub32(l1_lo | (((qh1_lo >> qh_sh) & 0x03030303u) << 4));
    a2 = q6k_sub32(l0_hi | (((qh0_hi >> qh_sh) & 0x03030303u) << 4));
    a3 = q6k_sub32(l1_hi | (((qh1_hi >> qh_sh) & 0x03030303u) << 4));

    const uint32_t sc0 = ld_u16_smem(p0 + 192 + 2 * ib);
    const uint32_t sc1 = ld_u16_smem(p1 + 192 + 2 * ib);
    ws0_lo = d0 * static_cast<float>(static_cast<int8_t>(sc0 & 0xFFu));
    ws0_hi = d0 * static_cast<float>(static_cast<int8_t>((sc0 >> 8) & 0xFFu));
    ws1_lo = d1 * static_cast<float>(static_cast<int8_t>(sc1 & 0xFFu));
    ws1_hi = d1 * static_cast<float>(static_cast<int8_t>((sc1 >> 8) & 0xFFu));
}

__device__ __forceinline__ void gu_epilogue_swiglu_q8_64(
    uint8_t (*s_raw)[64][kQ6kRawStride64],
    const float (&acc)[kTileCn64 / 8][4],
    int is_up, int row_local, int warp, int lane, int t,
    int c0, int cn, int r0, int n_ff, int h_xd_cols, float limit,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds) {
    float (*s_ep)[kEpStr64] = reinterpret_cast<float (*)[kEpStr64]>(s_raw[is_up]);
    const int f0 = row_local;
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int tl = nt * 8 + 2 * t + l;
            if (tl < cn) {
                s_ep[tl][f0] = acc[nt][l];
                s_ep[tl][f0 + 8] = acc[nt][2 + l];
            }
        }
    }
    __syncthreads();

    float (*s_g_ep)[kEpStr64] = reinterpret_cast<float (*)[kEpStr64]>(s_raw[0]);
    float (*s_u_ep)[kEpStr64] = reinterpret_cast<float (*)[kEpStr64]>(s_raw[1]);
    const int q_blk = static_cast<int>(blockIdx.x);
    for (int tl = warp; tl < cn; tl += 4) {
        const float g = fminf(s_g_ep[tl][lane], limit);
        const float u = fminf(fmaxf(s_u_ep[tl][lane], -limit), limit);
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

// ---- 128-Row Tile Helpers (256T, 2 CTA/SM, 2Mx4N NA=2, 47,136 B static SMEM) ----
template <bool USE_CA>
__device__ __forceinline__ void stage_gu_q6k_sb_256(
    uint8_t (*dst)[kQ6kRawStride128],
    const uint8_t* gate_base, const uint8_t* gate_end,
    const uint8_t* up_base, const uint8_t* up_end,
    int r0, int row_bytes, int kbx, int tid) {
    constexpr int kChunks = 14;
    constexpr int kTot = 64 * kChunks;  // 896 -> 4 iters with 256T
    const size_t k_off = static_cast<size_t>(kbx) * kQ6kSbBytes;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int i = it * 256 + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const bool is_u = (r >= 32);
            const uint8_t* const base = is_u ? up_base : gate_base;
            const uint8_t* const end = is_u ? up_end : gate_end;
            const uint8_t* const src = base + static_cast<size_t>(r0 + (r & 31)) * static_cast<size_t>(row_bytes) + k_off;
            const uint8_t* const src_aln =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
            const uint8_t* const cp = src_aln + static_cast<size_t>(c) * 16u;
            const bool active = (cp < src + kQ6kSbBytes) && (cp < end);
            int sz = 0;
            if (active) { const ptrdiff_t rem = end - cp; sz = rem < 16 ? static_cast<int>(rem) : 16; }
            cp_async16_z<USE_CA>(dst[r] + c * 16, active ? cp : base, sz);
        }
    }
}

__device__ __forceinline__ void stage_x_and_xd_128(
    uint32_t* __restrict__ s_x, float2* __restrict__ s_xd,
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    const int* __restrict__ s_tok, int cn, int k_stride, int xd_cols, int kbx, int xh, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;  // 0..31
    const int x_col_base = kbx * kSbVals + xh * (kXSubs * kSubVals) + c * 16;
    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 32 < cn) {
            const int r = r_base + it * 32;
            xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(s_tok[r]) * k_stride + x_col_base));
        }
    }
    const int kb_l = tid >> 6;  // 0..3
    const int p = tid & 63;     // 0..63
    float2 dv = make_float2(0.0f, 0.0f);
    if (2 * p < cn) {
        const int blk = kbx * 8 + xh * kXSubs + kb_l;
        dv = make_float2(__ldg(XD + static_cast<size_t>(s_tok[2 * p]) * xd_cols + blk),
                         __ldg(XD + static_cast<size_t>(s_tok[2 * p + 1]) * xd_cols + blk));
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 32 < cn) {
            *reinterpret_cast<uint4*>(s_x + (r_base + it * 32) * kXLd + c * 4) = xv[it];
        }
    }
    s_xd[kb_l * kXdStr128 + p] = dv;
}

__device__ __forceinline__ void decode_q6k_half_sb_gu(
    const uint8_t (*s_raw)[kQ6kRawStride128],
    uint32_t* __restrict__ s_w,
    float2* __restrict__ s_wsm,
    int r0, int rb_mod16, int k_off, int xh, int tid) {
    const int row = tid >> 2;
    const int sb = tid & 3;
    const int ib = xh * 4 + sb;
    const int s_off = ((r0 + (row & 31)) * rb_mod16 + k_off) & 15;
    const uint8_t* const p = s_raw[row] + s_off;

    const uint32_t align_sh = static_cast<uint32_t>(s_off & 2) << 3;
    const int ql_sh = 4 * (sb >> 1);
    const int qh_sh = 2 * sb;
    const uint8_t* const ql_base = p + 64 * xh + 32 * (sb & 1);
    const uint8_t* const qh_base = p + 128 + 32 * xh;
    uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        uint32_t ql[4], qh[4];
        ld_4u32_align2_smem(ql_base + half * 16, align_sh, ql);
        ld_4u32_align2_smem(qh_base + half * 16, align_sh, qh);
        const uint32_t q0 = q6k_sub32(((ql[0] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[0] >> qh_sh) & 0x03030303u) << 4));
        const uint32_t q1 = q6k_sub32(((ql[1] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[1] >> qh_sh) & 0x03030303u) << 4));
        const uint32_t q2 = q6k_sub32(((ql[2] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[2] >> qh_sh) & 0x03030303u) << 4));
        const uint32_t q3 = q6k_sub32(((ql[3] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[3] >> qh_sh) & 0x03030303u) << 4));
        dst[half] = make_uint4(q0, q1, q2, q3);
    }

    const uint32_t sc = ld_u16_smem(p + 192 + 2 * ib);
    const float d = load_f16_smem(p + 208);
    s_wsm[row * kWsmStr + sb] = make_float2(
        d * static_cast<float>(static_cast<int8_t>(sc & 0xFFu)),
        d * static_cast<float>(static_cast<int8_t>((sc >> 8) & 0xFFu)));
}

// Proven 2Mx4N NA=2 MMA compute (2x B reuse in registers, ldmatrix.x4 for A, ldmatrix.x2 for B, 0-spill).
__device__ __forceinline__ void mma_q6k_half_sb(
    const uint32_t* __restrict__ s_w, const uint32_t* __restrict__ s_x,
    const float2* __restrict__ s_wsm, const float2* __restrict__ s_xd,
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

__device__ __forceinline__ void gu_epilogue_swiglu_q8_128(
    float (*s_ep)[kTileCn128][kEpStr64],
    const float (&acc0)[4][4], const float (&acc1)[4][4],
    int mw, int cb_warp, int warp, int lane, int g, int tg,
    int c0, int cn, int r0, int n_ff, int h_xd_cols, float limit,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds) {
    __syncthreads();  // protects mainloop SMEM before union EpGu reuse
    if (cb_warp < cn) {
        const int is_up = mw;
        const int mr0 = g, mr1 = g + 8, mr2 = g + 16, mr3 = g + 24;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cb = cb_warp + nt * 8;
            if (cb >= cn) break;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int tl = cb + 2 * tg + l;
                if (tl < cn) {
                    s_ep[is_up][tl][mr0] = acc0[nt][l];
                    s_ep[is_up][tl][mr1] = acc0[nt][2 + l];
                    s_ep[is_up][tl][mr2] = acc1[nt][l];
                    s_ep[is_up][tl][mr3] = acc1[nt][2 + l];
                }
            }
        }
    }
    __syncthreads();

    const int q_blk = static_cast<int>(blockIdx.x);
    for (int tl = warp; tl < cn; tl += 8) {
        const float gv = fminf(s_ep[0][tl][lane], limit);
        const float uv = fminf(fmaxf(s_ep[1][tl][lane], -limit), limit);
        const float v = (gv / (1.0f + expf(-gv))) * uv;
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

// ---- Q8_0 Helpers (64-row 128T & 128-row 256T, m16n8k32, static SMEM <= 48 KiB, 0 OOB) ----
// Every Q8_0 row with K % 256 == 0 has row_bytes = (K / 256) * 272 (exact multiple of 16 B).
// Each k128 half-superblock (4 blocks = 136 B) begins at aln_off = (k128 >> 1) * 272 + (k128 & 1) * 128,
// which is strictly 16B-aligned and guarantees aln_off + 144 <= row_bytes (sh = 0 for even, 8 for odd k128).
template <int THREADS, bool USE_CA>
__device__ __forceinline__ void stage_gu_q80_k128(
    uint8_t (*dst)[kQ80RawStride],
    const uint8_t* gate_base, const uint8_t* up_base,
    int r0, int row_bytes, int k128, int tid) {
    constexpr int kChunks = 9;          // 9 * 16 B = 144 B
    constexpr int kTot = 64 * kChunks;  // 576
    constexpr int kIters = (kTot + THREADS - 1) / THREADS;
    const size_t aln_off = static_cast<size_t>(k128 >> 1) * kQ80SbBytes +
                           static_cast<size_t>(k128 & 1) * 128u;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * THREADS + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const uint8_t* const base = (r >= 32) ? up_base : gate_base;
            const uint8_t* const src = base + static_cast<size_t>(r0 + (r & 31)) * static_cast<size_t>(row_bytes) +
                                       aln_off + static_cast<size_t>(c) * 16u;
            cp_async16_full<USE_CA>(dst[r] + c * 16, src);
        }
    }
}

template <int THREADS, bool USE_CA>
__device__ __forceinline__ void stage_dn_q80_k128(
    uint8_t (*dst)[kQ80RawStride],
    const uint8_t* dn_base,
    int r0, int row_bytes, int k128, int tid) {
    constexpr int kChunks = 9;          // 9 * 16 B = 144 B
    constexpr int kTot = 64 * kChunks;  // 576
    constexpr int kIters = (kTot + THREADS - 1) / THREADS;
    const size_t aln_off = static_cast<size_t>(k128 >> 1) * kQ80SbBytes +
                           static_cast<size_t>(k128 & 1) * 128u;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * THREADS + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const uint8_t* const src = dn_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(row_bytes) +
                                       aln_off + static_cast<size_t>(c) * 16u;
            cp_async16_full<USE_CA>(dst[r] + c * 16, src);
        }
    }
}

template <int THREADS>
__device__ __forceinline__ void unpack_q80_k128(
    const uint8_t (*s_raw)[kQ80RawStride],
    uint32_t* __restrict__ s_w,
    float* __restrict__ s_wd,
    int sh, int tid) {
    constexpr int kIters = 256 / THREADS;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int idx = it * THREADS + tid;
        const int row = idx >> 2;
        const int sb = idx & 3;
        const int blk_off = sh + sb * kQ80BlkBytes;
        const uint8_t* const p = s_raw[row] + blk_off;
        s_wd[row * kWdStr + sb] = load_f16_smem(p);
        const uint32_t align_sh = static_cast<uint32_t>((blk_off + 2) & 2) << 3;
        uint32_t q0[4], q1[4];
        ld_4u32_align2_smem(p + 2, align_sh, q0);
        ld_4u32_align2_smem(p + 18, align_sh, q1);
        uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);
        dst[0] = make_uint4(q0[0], q0[1], q0[2], q0[3]);
        dst[1] = make_uint4(q1[0], q1[1], q1[2], q1[3]);
    }
}

__device__ __forceinline__ void stage_x_and_xd_q80_64(
    uint32_t* __restrict__ s_x, float2* __restrict__ s_xd,
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    const int* __restrict__ s_tok, int c0, int cn, int k_stride, int xd_cols, int k128, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;  // 0..15
    const int x_col_base = k128 * 128 + c * 16;
    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 16 < cn) {
            const int r = r_base + it * 16;
            const int row_idx = s_tok ? s_tok[r] : (c0 + (r < cn ? r : (cn - 1)));
            xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row_idx) * k_stride + x_col_base));
        }
    }
    const int kb_l = tid >> 5;  // 0..3
    const int p = tid & 31;     // 0..31
    float2 dv = make_float2(0.0f, 0.0f);
    if (2 * p < cn) {
        const int t0 = 2 * p;
        const int t1 = (t0 + 1 < cn) ? (t0 + 1) : (cn - 1);
        const int row0 = s_tok ? s_tok[t0] : (c0 + t0);
        const int row1 = s_tok ? s_tok[t1] : (c0 + t1);
        const int blk = k128 * 4 + kb_l;
        dv = make_float2(__ldg(XD + static_cast<size_t>(row0) * xd_cols + blk),
                         __ldg(XD + static_cast<size_t>(row1) * xd_cols + blk));
    }
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 16 < cn) {
            *reinterpret_cast<uint4*>(s_x + (r_base + it * 16) * kXLd + c * 4) = xv[it];
        }
    }
    s_xd[kb_l * kXdStr64 + p] = dv;
}

__device__ __forceinline__ void mma_q80_k128_64(
    const uint32_t* __restrict__ s_w, const uint32_t* __restrict__ s_x,
    const float* __restrict__ s_wd, const float2* __restrict__ s_xd,
    int row_a, int cn, int lane, int g, int tg,
    float (&acc)[kTileCn64 / 8][4]) {
    const uint32_t* const a_ptr = s_w + (row_a + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const b_ptr = s_x + (lane & 7) * kXLd + ((lane >> 3) & 1) * 4;

#pragma unroll 1
    for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
        uint32_t A[4];
        ldmatrix_x4(A, a_ptr + kb_l * 8);
        const float w_t = s_wd[(row_a + g) * kWdStr + kb_l];
        const float w_b = s_wd[(row_a + g + 8) * kWdStr + kb_l];
        const uint32_t* const b_kb = b_ptr + kb_l * 8;
        const float2* const xd_kb = s_xd + kb_l * kXdStr64;

#pragma unroll
        for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
            const int cb = nt * 8;
            if (cb >= cn) break;
            uint32_t B[2];
            ldmatrix_x2(B, b_kb + cb * kXLd);
            const float2 x0 = xd_kb[(cb >> 1) + tg];
            int ci[4];
            mma_s8_k32_zero(ci, A[0], A[1], A[2], A[3], B[0], B[1]);
            acc[nt][0] = fmaf(static_cast<float>(ci[0]), w_t * x0.x, acc[nt][0]);
            acc[nt][1] = fmaf(static_cast<float>(ci[1]), w_t * x0.y, acc[nt][1]);
            acc[nt][2] = fmaf(static_cast<float>(ci[2]), w_b * x0.x, acc[nt][2]);
            acc[nt][3] = fmaf(static_cast<float>(ci[3]), w_b * x0.y, acc[nt][3]);
        }
    }
}

__device__ __forceinline__ void gu_epilogue_swiglu_q8_64_union(
    float (*s_ep)[kTileCn64][kEpStr64],
    const float (&acc)[kTileCn64 / 8][4],
    int is_up, int row_local, int warp, int lane, int tg,
    int c0, int cn, int r0, int n_ff, int h_xd_cols, float limit,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds) {
    __syncthreads();  // protects mainloop SMEM before union EpGu reuse
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
        const int cb = nt * 8;
        if (cb >= cn) break;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int tl = cb + 2 * tg + l;
            if (tl < cn) {
                s_ep[is_up][tl][row_local] = acc[nt][l];
                s_ep[is_up][tl][row_local + 8] = acc[nt][2 + l];
            }
        }
    }
    __syncthreads();

    const int q_blk = static_cast<int>(blockIdx.x);
    for (int tl = warp; tl < cn; tl += 4) {
        const float gv = fminf(s_ep[0][tl][lane], limit);
        const float uv = fminf(fmaxf(s_ep[1][tl][lane], -limit), limit);
        const float v = (gv / (1.0f + expf(-gv))) * uv;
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
    int mr0, int mr1, int warp, int lane, int tg,
    int c0, int cn, int r0, int n_embd, int acc_rows,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    float* __restrict__ out) {
    __syncthreads();  // protects mainloop SMEM before union EpDn reuse
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
        const int cb = nt * 8;
        if (cb >= cn) break;
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int tl = cb + 2 * tg + l;
            if (tl < cn) {
                s_ep[tl][mr0] = acc[nt][l];
                s_ep[tl][mr1] = acc[nt][2 + l];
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

// ---- 128x128 512T K=128 Q8_0 Helpers (cp.async.cg W + register-pipelined X, 100% full unpack, 0 OOB) ----
// Inside each 256-elem (272 B) superblock, the two k128 halves (4 blocks = 136 B each) start at byte offsets
// 0 and 136 -> 16B-aligned offsets aln = 0, 128 with sh = 0, 8 and aln + 144 <= 272 (exact).
// 512 threads unpack 128 rows * 4 Q8_0 blocks = 512 blocks in parallel (100% utilization, 0 idle threads).
template <bool USE_CA>
__device__ __forceinline__ void stage_gu_q80_k128_512(
    uint8_t (*dst)[kQ80RawStride],
    const uint8_t* gate_base, const uint8_t* up_base,
    int r0, int row_bytes, int k128, int tid) {
    constexpr int kChunks = 9;            // 9 * 16 B = 144 B
    constexpr int kTot = 128 * kChunks;   // 1152 -> 3 iters with 512T
    const size_t aln_off = static_cast<size_t>(k128 >> 1) * kQ80SbBytes +
                           static_cast<size_t>(k128 & 1) * 128u;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int i = it * 512 + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const uint8_t* const base = (r >= 64) ? up_base : gate_base;
            const uint8_t* const src = base + static_cast<size_t>(r0 + (r & 63)) * static_cast<size_t>(row_bytes) +
                                       aln_off + static_cast<size_t>(c) * 16u;
            cp_async16_full<USE_CA>(dst[r] + c * 16, src);
        }
    }
}

template <bool USE_CA>
__device__ __forceinline__ void stage_dn_q80_k128_512(
    uint8_t (*dst)[kQ80RawStride],
    const uint8_t* dn_base,
    int r0, int row_bytes, int k128, int tid) {
    constexpr int kChunks = 9;            // 9 * 16 B = 144 B
    constexpr int kTot = 128 * kChunks;   // 1152 -> 3 iters with 512T
    const size_t aln_off = static_cast<size_t>(k128 >> 1) * kQ80SbBytes +
                           static_cast<size_t>(k128 & 1) * 128u;
#pragma unroll
    for (int it = 0; it < 3; ++it) {
        const int i = it * 512 + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const uint8_t* const src = dn_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(row_bytes) +
                                       aln_off + static_cast<size_t>(c) * 16u;
            cp_async16_full<USE_CA>(dst[r] + c * 16, src);
        }
    }
}

__device__ __forceinline__ void prefetch_x_q80_k128_512(
    uint4 (&xv)[2], float2& dv,
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    const int* __restrict__ s_tok, int c0, int cn, int k_stride, int xd_cols, int k128, int tid) {
    // 128 rows * 8 chunks (128 B/row) = 1024 uint4 -> 2 uint4/thread overlapped with MMA!
    const int c = tid & 7;
    const int rb = tid >> 3;  // 0..63
    const int col = k128 * 128 + c * 16;
    const int row0 = s_tok ? s_tok[rb] : (c0 + (rb < cn ? rb : (cn - 1)));
    const int row1 = s_tok ? s_tok[rb + 64] : (c0 + (rb + 64 < cn ? (rb + 64) : (cn - 1)));
    xv[0] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row0) * static_cast<size_t>(k_stride) + col));
    xv[1] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row1) * static_cast<size_t>(k_stride) + col));
    dv = make_float2(0.0f, 0.0f);
    if (tid < 256) {
        const int kb = tid >> 6;  // 0..3
        const int p = tid & 63;   // 0..63
        const int t0 = 2 * p;
        if (t0 < cn) {
            const int t1 = (t0 + 1 < cn) ? (t0 + 1) : (cn - 1);
            const int r0_idx = s_tok ? s_tok[t0] : (c0 + t0);
            const int r1_idx = s_tok ? s_tok[t1] : (c0 + t1);
            const int blk = k128 * 4 + kb;
            dv = make_float2(__ldg(XD + static_cast<size_t>(r0_idx) * xd_cols + blk),
                             __ldg(XD + static_cast<size_t>(r1_idx) * xd_cols + blk));
        }
    }
}

__device__ __forceinline__ void store_x_q80_k128_512(
    uint32_t* __restrict__ s_x, float2* __restrict__ s_xd,
    const uint4 (&xv)[2], float2 dv, int tid) {
    const int c = tid & 7;
    const int rb = tid >> 3;
    *reinterpret_cast<uint4*>(s_x + rb * kXLd + c * 4) = xv[0];
    *reinterpret_cast<uint4*>(s_x + (rb + 64) * kXLd + c * 4) = xv[1];
    if (tid < 256) s_xd[(tid >> 6) * kXdStr128 + (tid & 63)] = dv;
}

__device__ __forceinline__ void unpack_q80_k128_512(
    const uint8_t (*s_raw)[kQ80RawStride],
    uint32_t* __restrict__ s_w,
    float* __restrict__ s_wd,
    int sh, int tid) {
    const int row = tid >> 2;  // 0..127
    const int sb = tid & 3;    // 0..3
    const int blk_off = sh + sb * kQ80BlkBytes;
    const uint8_t* const p = s_raw[row] + blk_off;
    s_wd[row * kWdStr + sb] = load_f16_smem(p);
    const uint32_t align_sh = static_cast<uint32_t>((blk_off + 2) & 2) << 3;
    uint32_t q0[4], q1[4];
    ld_4u32_align2_smem(p + 2, align_sh, q0);
    ld_4u32_align2_smem(p + 18, align_sh, q1);
    uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);
    dst[0] = make_uint4(q0[0], q0[1], q0[2], q0[3]);
    dst[1] = make_uint4(q1[0], q1[1], q1[2], q1[3]);
}

__device__ __forceinline__ void mma_q80_k128_128x128(
    const uint32_t* __restrict__ s_w, const uint32_t* __restrict__ s_x,
    const float* __restrict__ s_wd, const float2* __restrict__ s_xd,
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

        const float w0_t = s_wd[(row_a0 + g) * kWdStr + kb_l];
        const float w0_b = s_wd[(row_a0 + g + 8) * kWdStr + kb_l];
        const float w1_t = s_wd[(row_a1 + g) * kWdStr + kb_l];
        const float w1_b = s_wd[(row_a1 + g + 8) * kWdStr + kb_l];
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

__device__ __forceinline__ void gu_epilogue_swiglu_q8_128x128(
    float (*s_ep)[kTileCn128][kEpStr64],
    const float (&acc0)[4][4], const float (&acc1)[4][4],
    int mw, int cb_warp, int warp, int lane, int g, int tg,
    int c0, int cn, int r0, int n_ff, int h_xd_cols, float limit,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds) {
    const int is_up = mw >> 1;    // 0 = gate, 1 = up
    const int half_id = mw & 1;   // 0 = cols [0..31], 1 = cols [32..63]
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();  // pass 0: protects mainloop SMEM; pass 1: waits for pass 0 reads
        if (half_id == pass && cb_warp < cn) {
            const int mr0 = g, mr1 = g + 8, mr2 = g + 16, mr3 = g + 24;
#pragma unroll
            for (int nt = 0; nt < 4; ++nt) {
                const int cb = cb_warp + nt * 8;
                if (cb >= cn) break;
#pragma unroll
                for (int l = 0; l < 2; ++l) {
                    const int tl = cb + 2 * tg + l;
                    if (tl < cn) {
                        s_ep[is_up][tl][mr0] = acc0[nt][l];
                        s_ep[is_up][tl][mr1] = acc0[nt][2 + l];
                        s_ep[is_up][tl][mr2] = acc1[nt][l];
                        s_ep[is_up][tl][mr3] = acc1[nt][2 + l];
                    }
                }
            }
        }
        __syncthreads();

        const int q_blk = static_cast<int>(blockIdx.x) * 2 + pass;
        const int f_off = r0 + pass * 32;
        for (int tl = warp; tl < cn; tl += 16) {
            const float gv = fminf(s_ep[0][tl][lane], limit);
            const float uv = fminf(fmaxf(s_ep[1][tl][lane], -limit), limit);
            const float v = (gv / (1.0f + expf(-gv))) * uv;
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
                reinterpret_cast<uint32_t*>(hq)[(entry * static_cast<size_t>(n_ff) + f_off + lane) / 4] = w;
            }
            if (lane == 0) {
                const float scale = (am == 0.0f) ? 0.0f : (1.0f / d_inv);
                const size_t idx = entry * static_cast<size_t>(h_xd_cols) + q_blk;
                hd[idx] = scale;
                hds[idx] = scale * static_cast<float>(sum);
            }
        }
    }
}

__device__ __forceinline__ void dn_epilogue_scatter_128x128(
    float (*s_ep)[kDnEpStr128],
    const float (&acc0)[4][4], const float (&acc1)[4][4],
    int mw, int cb_warp, int warp, int lane, int g, int tg,
    int c0, int cn, int r0, int n_embd, int acc_rows,
    const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    float* __restrict__ out) {
    const int half_id = mw >> 1;  // 0 = out [0..63], 1 = out [64..127]
    const int sub_m = mw & 1;     // 0 = [0..31], 1 = [32..63]
#pragma unroll
    for (int pass = 0; pass < 2; ++pass) {
        __syncthreads();  // pass 0: protects mainloop SMEM; pass 1: waits for pass 0 reads
        if (half_id == pass && cb_warp < cn) {
            const int mr0 = sub_m * 32 + g;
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

        const int col_off = r0 + pass * 64;
        for (int tl = warp; tl < cn; tl += 16) {
            const int dst_tok = __ldg(tok_ids + c0 + tl);
            if (dst_tok < 0 || dst_tok >= acc_rows) continue;
            const float w = __ldg(row_w + c0 + tl);
            float* const y_row = out + static_cast<size_t>(dst_tok) * static_cast<size_t>(n_embd) + col_off;
            atomicAdd(y_row + lane, s_ep[tl][lane] * w);
            atomicAdd(y_row + lane + 32, s_ep[tl][lane + 32] * w);
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// ============================================================================================================
// Kernel 1a: gu_q6k_tc_64_k<N_SB_FIXED> (128T, TILE_CN=64, 41,248 B static SMEM, 2 CTA/SM, m16n8k16)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(128, 2) gu_q6k_tc_64_k(
    const uint8_t* __restrict__ slot0, const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups, const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds,
    int n_embd, int n_ff, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kQ6kRawStride64];
    __shared__ __align__(16) uint32_t s_x[kTileCn64 * kXLd];
    __shared__ __align__(8) float2 s_xd[kXSubs * kXdStr64];
    __shared__ int s_tok[kTileCn64];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g, c0 = gd.start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int r_g = lane >> 2, t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = warp >> 1, mw = warp & 1;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_embd >> 8);
    const int row_bytes = n_sb * kQ6kSbBytes;
    const int xd_cols = n_embd >> 5, h_xd_cols = n_ff >> 5;
    const int rb_mod16 = row_bytes & 15;
    const size_t mat_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const gate_end = gate_base + mat_bytes;
    const uint8_t* const up_base = gate_end;
    const uint8_t* const up_end = up_base + mat_bytes;

    stage_gu_q6k_sb_64<true>(s_raw[0], gate_base, gate_end, up_base, up_end, r0, row_bytes, 0, tid);
    cp_commit();
    if (tid < kTileCn64) s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + ((lane >> 3) & 1) * 4;
    const int row_local = mw * 16 + r_g;
    const int row_base = is_up * 32 + row_local;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if (kbx + 1 < n_sb) {
            stage_gu_q6k_sb_64<true>(s_raw[(kbx + 1) & 1], gate_base, gate_end, up_base, up_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const int k_off = (kbx & 7) * 2;
        const int s_off0 = ((r0 + row_local) * rb_mod16 + k_off) & 15;
        const int s_off1 = ((r0 + row_local + 8) * rb_mod16 + k_off) & 15;
        const uint8_t* const p0 = s_raw[kbx & 1][row_base] + s_off0;
        const uint8_t* const p1 = s_raw[kbx & 1][row_base + 8] + s_off1;
        const float d0 = load_f16_smem(p0 + 208);
        const float d1 = load_f16_smem(p1 + 208);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_64(s_x, s_xd, X, XD, s_tok, n_embd, xd_cols, kbx, xh, tid);
            __syncthreads();

            const int qh_off = 128 + 32 * xh + 4 * t;
            const uint32_t qh0_lo = ld_u32_align2_smem(p0 + qh_off);
            const uint32_t qh0_hi = ld_u32_align2_smem(p0 + qh_off + 16);
            const uint32_t qh1_lo = ld_u32_align2_smem(p1 + qh_off);
            const uint32_t qh1_hi = ld_u32_align2_smem(p1 + qh_off + 16);

#pragma unroll 1
            for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
                const int ib = xh * kXSubs + kb_l;
                uint32_t A[4];
                float w0_l, w0_h, w1_l, w1_h;
                decode_q6k_a_pair(p0, p1, d0, d1, qh0_lo, qh0_hi, qh1_lo, qh1_hi,
                                  ib, t, A[0], A[1], A[2], A[3], w0_l, w0_h, w1_l, w1_h);
                const uint32_t* const b_kb = s_x + kb_l * 8 + ld_b_lane_off;
                const float2* const xd_kb = s_xd + kb_l * kXdStr64;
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

    gu_epilogue_swiglu_q8_64(s_raw, acc, is_up, row_local, warp, lane, t,
                             c0, cn, r0, n_ff, h_xd_cols, limit, hq, hd, hds);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 1b: gu_q6k_tc_128_k<N_SB_FIXED> (256T, TILE_CN=128, 47,136 B static SMEM, 2 CTA/SM, 2Mx4N NA=2)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(256, 2) gu_q6k_tc_128_k(
    const uint8_t* __restrict__ slot0, const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups, const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds,
    int n_embd, int n_ff, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ GuQ6kSmem128 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g, c0 = gd.start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tg = lane & 3;
    const int mw = warp >> 2;   // 0 = gate rows [0..31], 1 = up rows [32..63]
    const int nw = warp & 3;    // 0..3 -> 32 act rows/warp
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.x) * 32;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_embd >> 8);
    const int row_bytes = n_sb * kQ6kSbBytes;
    const int xd_cols = n_embd >> 5, h_xd_cols = n_ff >> 5;
    const int rb_mod16 = row_bytes & 15;
    const size_t mat_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const gate_end = gate_base + mat_bytes;
    const uint8_t* const up_base = gate_end;
    const uint8_t* const up_end = up_base + mat_bytes;

    stage_gu_q6k_sb_256<true>(smem.m.s_raw, gate_base, gate_end, up_base, up_end, r0, row_bytes, 0, tid);
    cp_commit();
    if (tid < kTileCn128) smem.m.s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { acc0[nt][k] = 0.0f; acc1[nt][k] = 0.0f; }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        const int k_off = (kbx & 7) * 2;

        decode_q6k_half_sb_gu(smem.m.s_raw, smem.m.s_w, smem.m.s_wsm, r0, rb_mod16, k_off, 0, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, X, XD, smem.m.s_tok, cn, n_embd, xd_cols, kbx, 0, tid);
        __syncthreads();

        mma_q6k_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xd,
                        row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        __syncthreads();

        decode_q6k_half_sb_gu(smem.m.s_raw, smem.m.s_w, smem.m.s_wsm, r0, rb_mod16, k_off, 1, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, X, XD, smem.m.s_tok, cn, n_embd, xd_cols, kbx, 1, tid);
        __syncthreads();

        if (kbx + 1 < n_sb) {
            stage_gu_q6k_sb_256<true>(smem.m.s_raw, gate_base, gate_end, up_base, up_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
        }

        mma_q6k_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xd,
                        row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);

        if (kbx + 1 < n_sb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    gu_epilogue_swiglu_q8_128(smem.e.s_ep, acc0, acc1, mw, cb_warp, warp, lane, g, tg,
                              c0, cn, r0, n_ff, h_xd_cols, limit, hq, hd, hds);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 2a: gu_q8_0_tc_64_k<N_K128_FIXED> (128T, TILE_CN=64, 30,240 B static SMEM, 2 CTA/SM, m16n8k32)
// ============================================================================================================
template <int N_K128_FIXED>
__global__ void __launch_bounds__(128, 2) gu_q8_0_tc_64_k(
    const uint8_t* __restrict__ slot0, const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups, const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds,
    int n_embd, int n_ff, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ GuQ80Smem64 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g, c0 = gd.start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tg = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = warp >> 1, mw = warp & 1;

    const int n_k128 = (N_K128_FIXED > 0) ? N_K128_FIXED : (n_embd >> 7);
    const int row_bytes = (n_k128 >> 1) * kQ80SbBytes;
    const int xd_cols = n_embd >> 5, h_xd_cols = n_ff >> 5;
    const size_t mat_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const up_base = gate_base + mat_bytes;

    stage_gu_q80_k128<128, true>(smem.m.s_raw, gate_base, up_base, r0, row_bytes, 0, tid);
    cp_commit();
    if (tid < kTileCn64) smem.m.s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int row_local = mw * 16 + g;
    const int row_a = is_up * 32 + mw * 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        unpack_q80_k128<128>(smem.m.s_raw, smem.m.s_w, smem.m.s_wd, (k128 & 1) ? 8 : 0, tid);
        stage_x_and_xd_q80_64(smem.m.s_x, smem.m.s_xd, X, XD, smem.m.s_tok, c0, cn, n_embd, xd_cols, k128, tid);
        __syncthreads();

        if (k128 + 1 < n_k128) {
            stage_gu_q80_k128<128, true>(smem.m.s_raw, gate_base, up_base, r0, row_bytes, k128 + 1, tid);
            cp_commit();
        }

        mma_q80_k128_64(smem.m.s_w, smem.m.s_x, smem.m.s_wd, smem.m.s_xd, row_a, cn, lane, g, tg, acc);

        if (k128 + 1 < n_k128) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    gu_epilogue_swiglu_q8_64_union(smem.e.s_ep, acc, is_up, row_local, warp, lane, tg,
                                   c0, cn, r0, n_ff, h_xd_cols, limit, hq, hd, hds);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 2b: gu_q8_0_tc_128_k<N_K128_FIXED> (512T, 128M x 128N, 60,448 B opt-in SMEM, cp.async.cg W + reg X)
// ============================================================================================================
template <int N_K128_FIXED>
__global__ void __launch_bounds__(512, 1) gu_q8_0_tc_128_k(
    const uint8_t* __restrict__ slot0, const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups, const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X, const float* __restrict__ XD,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds,
    int n_embd, int n_ff, float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t dyn_smem[];
    auto& smem = *reinterpret_cast<GuQ80Smem128*>(dyn_smem);

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g, c0 = gd.start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tg = lane & 3;
    const int mw = warp >> 2;    // 0,1 = gate [0..63], 2,3 = up [64..127]
    const int nw = warp & 3;     // 0..3 -> 32 act rows/warp
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_k128 = (N_K128_FIXED > 0) ? N_K128_FIXED : (n_embd >> 7);
    const int row_bytes = (n_k128 >> 1) * kQ80SbBytes;
    const int xd_cols = n_embd >> 5, h_xd_cols = n_ff >> 5;
    const size_t mat_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const up_base = gate_base + mat_bytes;

    if (tid < kTileCn128) smem.m.s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];
    stage_gu_q80_k128_512<false>(smem.m.s_raw, gate_base, up_base, r0, row_bytes, 0, tid);
    cp_commit();
    __syncthreads();  // makes s_tok[0..127] visible before prefetch_x_q80_k128_512

    uint4 xv[2];
    float2 dv;
    prefetch_x_q80_k128_512(xv, dv, X, XD, smem.m.s_tok, c0, cn, n_embd, xd_cols, 0, tid);

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { acc0[nt][k] = 0.0f; acc1[nt][k] = 0.0f; }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        unpack_q80_k128_512(smem.m.s_raw, smem.m.s_w, smem.m.s_wd, (k128 & 1) ? 8 : 0, tid);
        store_x_q80_k128_512(smem.m.s_x, smem.m.s_xd, xv, dv, tid);
        __syncthreads();

        if (k128 + 1 < n_k128) {
            stage_gu_q80_k128_512<false>(smem.m.s_raw, gate_base, up_base, r0, row_bytes, k128 + 1, tid);
            cp_commit();
            prefetch_x_q80_k128_512(xv, dv, X, XD, smem.m.s_tok, c0, cn, n_embd, xd_cols, k128 + 1, tid);
        }

        mma_q80_k128_128x128(smem.m.s_w, smem.m.s_x, smem.m.s_wd, smem.m.s_xd,
                             row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);

        if (k128 + 1 < n_k128) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    gu_epilogue_swiglu_q8_128x128(smem.e.s_ep, acc0, acc1, mw, cb_warp, warp, lane, g, tg,
                                  c0, cn, r0, n_ff, h_xd_cols, limit, hq, hd, hds);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 3a: dn_q8_0_scatter_64_k<N_K128_FIXED> (128T, TILE_CN=64, 29,984 B static SMEM, 2 CTA/SM, m16n8k32)
// ============================================================================================================
template <int N_K128_FIXED>
__global__ void __launch_bounds__(128, 2) dn_q8_0_scatter_64_k(
    const uint8_t* __restrict__ slot0, const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups, const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    const uint8_t* __restrict__ HQ, const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off, int n_embd, int n_ff, int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DnQ80Smem64 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g, c0 = gd.start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tg = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_k128 = (N_K128_FIXED > 0) ? N_K128_FIXED : (n_ff >> 7);
    const int row_bytes = (n_k128 >> 1) * kQ80SbBytes;
    const int xd_cols = n_ff >> 5;

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;

    stage_dn_q80_k128<128, true>(smem.m.s_raw, dn_base, r0, row_bytes, 0, tid);
    cp_commit();

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int row_a = warp * 16;
    const int mr0 = row_a + g;
    const int mr1 = mr0 + 8;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        unpack_q80_k128<128>(smem.m.s_raw, smem.m.s_w, smem.m.s_wd, (k128 & 1) ? 8 : 0, tid);
        stage_x_and_xd_q80_64(smem.m.s_x, smem.m.s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, k128, tid);
        __syncthreads();

        if (k128 + 1 < n_k128) {
            stage_dn_q80_k128<128, true>(smem.m.s_raw, dn_base, r0, row_bytes, k128 + 1, tid);
            cp_commit();
        }

        mma_q80_k128_64(smem.m.s_w, smem.m.s_x, smem.m.s_wd, smem.m.s_xd, row_a, cn, lane, g, tg, acc);

        if (k128 + 1 < n_k128) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    dn_epilogue_scatter_64(smem.e.s_ep, acc, mr0, mr1, warp, lane, tg,
                           c0, cn, r0, n_embd, acc_rows, tok_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)row_w;
    (void)HQ; (void)HD; (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 3b: dn_q8_0_scatter_128_k<N_K128_FIXED> (512T, 128M x 128N, 59,936 B opt-in SMEM, L2-pinned swapped grid)
//   grid = (max_groups, n_embd / 128): blockIdx.x walks groups while blockIdx.y pins each 128-col output slice
//   (8.4 MiB at 16K) in L2 across all atomicAdd writers and maximizes expert-weight L2 reuse across groups.
// ============================================================================================================
template <int N_K128_FIXED>
__global__ void __launch_bounds__(512, 1) dn_q8_0_scatter_128_k(
    const uint8_t* __restrict__ slot0, const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups, const int32_t* __restrict__ tok_ids,
    const float* __restrict__ row_w,
    const uint8_t* __restrict__ HQ, const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off, int n_embd, int n_ff, int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ uint8_t dyn_smem[];
    auto& smem = *reinterpret_cast<DnQ80Smem128*>(dyn_smem);

    const GroupDesc gd = groups[blockIdx.x];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g, c0 = gd.start;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tg = lane & 3;
    const int mw = warp >> 2;
    const int nw = warp & 3;
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.y) * 128;

    const int n_k128 = (N_K128_FIXED > 0) ? N_K128_FIXED : (n_ff >> 7);
    const int row_bytes = (n_k128 >> 1) * kQ80SbBytes;
    const int xd_cols = n_ff >> 5;

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;

    stage_dn_q80_k128_512<false>(smem.m.s_raw, dn_base, r0, row_bytes, 0, tid);
    cp_commit();
    uint4 xv[2];
    float2 dv;
    prefetch_x_q80_k128_512(xv, dv, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, 0, tid);

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) { acc0[nt][k] = 0.0f; acc1[nt][k] = 0.0f; }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int k128 = 0; k128 < n_k128; ++k128) {
        unpack_q80_k128_512(smem.m.s_raw, smem.m.s_w, smem.m.s_wd, (k128 & 1) ? 8 : 0, tid);
        store_x_q80_k128_512(smem.m.s_x, smem.m.s_xd, xv, dv, tid);
        __syncthreads();

        if (k128 + 1 < n_k128) {
            stage_dn_q80_k128_512<false>(smem.m.s_raw, dn_base, r0, row_bytes, k128 + 1, tid);
            cp_commit();
            prefetch_x_q80_k128_512(xv, dv, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, k128 + 1, tid);
        }

        mma_q80_k128_128x128(smem.m.s_w, smem.m.s_x, smem.m.s_wd, smem.m.s_xd,
                             row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);

        if (k128 + 1 < n_k128) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    dn_epilogue_scatter_128x128(smem.e.s_ep, acc0, acc1, mw, cb_warp, warp, lane, g, tg,
                                c0, cn, r0, n_embd, acc_rows, tok_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)row_w;
    (void)HQ; (void)HD; (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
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

}  // namespace

bool enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return moe_kquant_tc::enabled();
}

void set_override(int mode) noexcept { g_override.store(mode, std::memory_order_relaxed); }
void set_tile_override(int mode) noexcept { g_tile_override.store(mode, std::memory_order_relaxed); }

bool device_supported() noexcept {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= kMaxDevs) return false;
    const int cached = g_dev_supported[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (major < 8) {
        g_dev_supported[dev].store(1, std::memory_order_release);
        return false;
    }
    auto check_kernel_sm80 = [&](const void* fn, bool& ok_out) -> bool {
        cudaFuncAttributes fa{};
        const cudaError_t err = cudaFuncGetAttributes(&fa, fn);
        if (err == cudaErrorStreamCaptureUnsupported) {
            (void) cudaGetLastError();
            return false;
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            if (err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction) {
                g_dev_supported[dev].store(1, std::memory_order_release);
            }
            return false;
        }
        ok_out = ok_out && (fa.ptxVersion >= 80 && fa.binaryVersion >= 80);
        return true;
    };
    bool ok = true;
    if (!check_kernel_sm80(reinterpret_cast<const void*>(gu_q6k_tc_64_k<8>), ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(gu_q6k_tc_128_k<8>), ok)) {
        return false;
    }
    g_dev_supported[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

bool device_supported_q8_0() noexcept {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= kMaxDevs) return false;
    const int cached = g_dev_q80_supported[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    // Zero-extrapolation gate: Q8_0 MoE prefill TC is verified and promoted only on SM100+ (Blackwell).
    if (major < 10) {
        g_dev_q80_supported[dev].store(1, std::memory_order_release);
        return false;
    }
    int max_optin_smem = 0;
    if (cudaDeviceGetAttribute(&max_optin_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) != cudaSuccess ||
        max_optin_smem < static_cast<int>(sizeof(GuQ80Smem128))) {
        (void) cudaGetLastError();
        g_dev_q80_supported[dev].store(1, std::memory_order_release);
        return false;
    }
    auto check_kernel_sm80 = [&](const void* fn, int dyn_smem_bytes, bool& ok_out) -> bool {
        cudaFuncAttributes fa{};
        const cudaError_t err = cudaFuncGetAttributes(&fa, fn);
        if (err == cudaErrorStreamCaptureUnsupported) {
            (void) cudaGetLastError();
            return false;
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            if (err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction) {
                g_dev_q80_supported[dev].store(1, std::memory_order_release);
            }
            return false;
        }
        if (dyn_smem_bytes > 0) {
            const cudaError_t serr = cudaFuncSetAttribute(
                fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem_bytes);
            if (serr == cudaErrorStreamCaptureUnsupported) {
                (void) cudaGetLastError();
                return false;
            }
            if (serr != cudaSuccess) {
                (void) cudaGetLastError();
                g_dev_q80_supported[dev].store(1, std::memory_order_release);
                return false;
            }
        }
        ok_out = ok_out && (fa.ptxVersion >= 80 && fa.binaryVersion >= 80);
        return true;
    };
    bool ok = true;
    if (!check_kernel_sm80(reinterpret_cast<const void*>(gu_q8_0_tc_64_k<16>), 0, ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(gu_q8_0_tc_64_k<0>), 0, ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(gu_q8_0_tc_128_k<16>), static_cast<int>(sizeof(GuQ80Smem128)), ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(gu_q8_0_tc_128_k<0>), static_cast<int>(sizeof(GuQ80Smem128)), ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(dn_q8_0_scatter_64_k<4>), 0, ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(dn_q8_0_scatter_64_k<0>), 0, ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(dn_q8_0_scatter_128_k<4>), static_cast<int>(sizeof(DnQ80Smem128)), ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(dn_q8_0_scatter_128_k<0>), static_cast<int>(sizeof(DnQ80Smem128)), ok)) {
        return false;
    }
    g_dev_q80_supported[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

bool gu_ok(const Args& a) noexcept {
    if (!check_common(a)) return false;
    if (!a.tok_ids || !a.xq || a.q_rows <= 0) return false;
    if (a.gu_type != a.u_type) return false;
    size_t sb_bytes = 0;
    if (a.gu_type == kTypeQ6K) {
        sb_bytes = kQ6kSbBytes;
    } else if (a.gu_type == kTypeQ8_0) {
        if (!device_supported_q8_0()) return false;
        sb_bytes = kQ80SbBytes;
    } else {
        return false;
    }
    const size_t exp_gu = static_cast<size_t>(a.n_ff) * static_cast<size_t>(a.n_embd / 256) * sb_bytes;
    if (a.gu_bytes != exp_gu || (a.gu_bytes & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.xq) & 15u) != 0) return false;
    return true;
}

bool dn_scatter_ok(const Args& a) noexcept {
    if (!check_common(a)) return false;
    if (!device_supported_q8_0()) return false;
    if (!a.tok_ids || !a.row_w || !a.out || a.acc_rows <= 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.out) & 3u) != 0) return false;
    if (a.d_type != kTypeQ8_0) return false;
    const size_t exp_dn = static_cast<size_t>(a.n_embd) * static_cast<size_t>(a.n_ff / 256) * kQ80SbBytes;
    if (a.d_bytes != exp_dn || (a.d_bytes & 15u) != 0) return false;
    if ((a.down_off & 15u) != 0) return false;
    return true;
}

bool run_gu(const Args& a, void* stream, bool plan_groups) noexcept {
    if (!gu_ok(a)) return false;
    const bool use_128 = resolve_use_128(a.n_cached, a.rc);
    const int max_groups = use_128
                               ? static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 128))
                               : static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64));
    auto* const groups = static_cast<GroupDesc*>(a.scratch);
    const auto* const x_q = static_cast<const uint8_t*>(a.xq);
    const auto* const x_d = reinterpret_cast<const float*>(
        x_q + static_cast<size_t>(a.q_rows) * static_cast<size_t>(a.n_embd));
    auto* const h_q = static_cast<uint8_t*>(a.hq);
    auto* const h_d = reinterpret_cast<float*>(h_q + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff));
    auto* const h_ds = h_d + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff / 32);

    cudaStream_t s = cs(stream);
    if (plan_groups) {
        if (use_128) {
            plan_groups_k<128><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
            if (!report_cuda_err("run_gu plan_groups_k<128>")) return false;
        } else {
            plan_groups_k<64><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
            if (!report_cuda_err("run_gu plan_groups_k<64>")) return false;
        }
    }

    if (a.gu_type == kTypeQ8_0) {
        if (use_128) {
            const dim3 gu_grid_128(static_cast<unsigned>(a.n_ff / 64), static_cast<unsigned>(max_groups));
            if (a.n_embd == 2048) {
                gu_q8_0_tc_128_k<16><<<gu_grid_128, 512, sizeof(GuQ80Smem128), s>>>(
                    a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                    h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
            } else {
                gu_q8_0_tc_128_k<0><<<gu_grid_128, 512, sizeof(GuQ80Smem128), s>>>(
                    a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                    h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
            }
            return report_cuda_err("gu_q8_0_tc_128_k");
        }
        const dim3 gu_grid_64(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(max_groups));
        if (a.n_embd == 2048) {
            gu_q8_0_tc_64_k<16><<<gu_grid_64, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        } else {
            gu_q8_0_tc_64_k<0><<<gu_grid_64, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        }
        return report_cuda_err("gu_q8_0_tc_64_k");
    }

    const dim3 gu_grid(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(max_groups));

    if (use_128) {
        if (a.n_embd == 2048) {
            gu_q6k_tc_128_k<8><<<gu_grid, 256, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        } else {
            gu_q6k_tc_128_k<0><<<gu_grid, 256, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        }
        return report_cuda_err("gu_q6k_tc_128_k");
    }
    if (a.n_embd == 2048) {
        gu_q6k_tc_64_k<8><<<gu_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
            h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    } else {
        gu_q6k_tc_64_k<0><<<gu_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
            h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    }
    return report_cuda_err("gu_q6k_tc_64_k");
}

bool run_dn_scatter(const Args& a, void* stream, bool plan_groups) noexcept {
    if (!dn_scatter_ok(a)) return false;
    const bool use_128 = resolve_use_128(a.n_cached, a.rc);
    const int max_groups = use_128
                               ? static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 128))
                               : static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64));
    auto* const groups = static_cast<GroupDesc*>(a.scratch);
    const auto* const h_q = static_cast<const uint8_t*>(a.hq);
    const auto* const h_d = reinterpret_cast<const float*>(
        h_q + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff));

    cudaStream_t s = cs(stream);
    if (plan_groups) {
        if (use_128) {
            plan_groups_k<128><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
            if (!report_cuda_err("run_dn_scatter plan_groups_k<128>")) return false;
        } else {
            plan_groups_k<64><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
            if (!report_cuda_err("run_dn_scatter plan_groups_k<64>")) return false;
        }
    }

    if (use_128) {
        const dim3 dn_grid_128(static_cast<unsigned>(max_groups), static_cast<unsigned>(a.n_embd / 128));
        if (a.n_ff == 512) {
            dn_q8_0_scatter_128_k<4><<<dn_grid_128, 512, sizeof(DnQ80Smem128), s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        } else {
            dn_q8_0_scatter_128_k<0><<<dn_grid_128, 512, sizeof(DnQ80Smem128), s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        }
        return report_cuda_err("dn_q8_0_scatter_128_k");
    }
    const dim3 dn_grid_64(static_cast<unsigned>(a.n_embd / 64), static_cast<unsigned>(max_groups));
    if (a.n_ff == 512) {
        dn_q8_0_scatter_64_k<4><<<dn_grid_64, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
            a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    } else {
        dn_q8_0_scatter_64_k<0><<<dn_grid_64, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, a.row_w, h_q, h_d,
            a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    }
    return report_cuda_err("dn_q8_0_scatter_64_k");
}

void preload_cubins_impl() noexcept {
    (void) device_supported();
    (void) device_supported_q8_0();
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_q6k_tc_64_k<8>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_q6k_tc_128_k<8>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_q8_0_tc_64_k<16>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_q8_0_tc_128_k<16>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q8_0_scatter_64_k<4>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q8_0_scatter_128_k<4>));
}

}  // namespace strata::poly::moe_q6k_q80_tc

namespace strata::poly::qwen4_preload_detail {
void preload_moe_q6k_q80_tc_cubins() noexcept { moe_q6k_q80_tc::preload_cubins_impl(); }
}  // namespace strata::poly::qwen4_preload_detail

#endif  // !STRATA_POLY_NO_SM80_CUDA
