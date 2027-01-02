// src/poly/qwen4_gr_prefill_sm120.cu - Blackwell sm_120 L2-tiled Gated-Residual prefill (A1v2):
//   1. gr_norm_fused_inject_sm120_kernel<G_MODE, BO_MODE>:
//        Fused BF16 residual-add (with single-read SMEM bo broadcast) + RMSNorm + INT8 quant
//        (g=1 per-row or g=256 grouped) + 4-row FP16 hc_inject dot product.
//   2. ws_tma_down_64x64_silu_sm120_kernel<ST=3, G_MODE>:
//        Warp-specialized 64x64 BK=128 TMA INT8 hc_down [256, 8192] GEMM (2 CTAs/SM, 0% dead rows,
//        no Split-K) with PDL wait/trigger and direct fused (*0.25f + SFU SiLU -> BF16) epilogue.
//   3. gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<MIXED_MODE, PDL_TRIG_NEXT>:
//        L2-hot BM=128 BD=32 BF16 TC gr_up + mean -> block-32 q8_planes activation tile with
//        SFU sigmoid, warp-split dual-mbarrier r_bf16 DRAM/L2 overlap, XOR-swizzled KS=32 SMEM
//        (49,184 B opt-in, 2 CTAs/SM), and PDL wup/r_bf16 preload before griddepcontrol.wait.
//
// All SM120/SM100+ device code is strictly guarded by `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000`
// (`#else __trap(); #endif`) so sm_89 builds compile cleanly with STACK:0 LOCAL:0 UBLKCP=0.
#if defined(STRATA_POLY_NO_GR_PREFILL_SM100)

#include "qwen4_gr_prefill_sm120.hpp"

namespace strata::poly {

GrPrefillSm120Cache::~GrPrefillSm120Cache() noexcept = default;
bool GrPrefillSm120Cache::device_supported() noexcept { return false; }
size_t GrPrefillSm120Cache::build(const Spec*, size_t, void*, int) noexcept { return 0; }
void GrPrefillSm120Cache::clear() noexcept {}
bool GrPrefillSm120Cache::has(const void*) const noexcept { return false; }
bool GrPrefillSm120Cache::can_run(const RunArgs&) const noexcept { return false; }
bool GrPrefillSm120Cache::run(const RunArgs&) const { return false; }

}  // namespace strata::poly

#else  // !STRATA_POLY_NO_GR_PREFILL_SM100

#include "qwen4_gr_prefill_sm120.hpp"
#include "cuda_tier_query.hpp"
#include "prefill_i8_ws_tma_sm120.hpp"
#include "prefill_q8_fuse_cuda.cuh"
#include "prefill_q8_gemm.hpp"
#include "vram_physical.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
#include <cuda.h>
#define STRATA_GR_SM120_HAVE_TMA_HDR 1
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <stdexcept>
#include <string>
#include <unordered_set>
#include <utility>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_GR_SM120_GRID_CONST
#else
#define STRATA_GR_SM120_GRID_CONST __grid_constant__
#endif

namespace strata::poly {
namespace {

constexpr int kTileM = GrPrefillSm120Cache::kTileM;                    // 2048
constexpr int kHc = GrPrefillSm120Cache::kHc;                          // 4
constexpr int kNEmbd = GrPrefillSm120Cache::kNEmbd;                    // 2048
constexpr int kHcDim = GrPrefillSm120Cache::kHcDim;                    // 8192
constexpr int kHcLr = GrPrefillSm120Cache::kHcLr;                      // 256
constexpr int kDownInjectRows = GrPrefillSm120Cache::kDownInjectRows;  // 260
constexpr size_t kVramReserveBytes = size_t(4) << 30;                  // 4 GiB headroom guard

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

inline size_t align256(size_t v) noexcept { return (v + 255u) & ~size_t(255u); }

inline bool a16(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
inline bool a8(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 7u) == 0u; }

inline size_t effective_free_bytes(size_t free_b, size_t total_b) noexcept {
    free_b = sizing_free_bytes(free_b);
#if defined(__linux__) && !defined(STRATA_USE_HIP)
    cuda_detail::cuda_tier_query_register_anchor();
    free_b = cuda_detail::cuda_tier_uma_clamp_free(free_b, total_b);
#else
    (void) total_b;
#endif
    if (vram_cap_active()) {
        int dev = -1;
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            dev = -1;
        }
        free_b = vram_cap_free_bytes(free_b, dev);
    }
    return free_b;
}

void ck_launch(const char* what) {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("qwen4_gr_prefill_sm120: ") + what + ": " + cudaGetErrorString(e));
    }
}

template <int ST>
constexpr int gr_down_smem_bytes() {
    // ST * 64 * 128 (act) + ST * 64 * 128 (wt) + 2 * ST * 8 (mbar), rounded to 64B.
    return ((ST * 64 * 128 + ST * 64 * 128 + 2 * ST * 8) + 63) & ~63;
}

// stage_buf[0] (16 KiB) + stage_buf[1] (16 KiB) + rq_h0 (16 KiB) + 4 mbarriers (32 B) = 49,184 B (2 CTAs/SM).
constexpr int kUpOverlapSmemBytes = 49184;

// ============================================================================
// SM100+/SM120 Device Helpers & Kernels (sm_89 emits 1-inst __trap(), 0 spills)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
__device__ __forceinline__ unsigned gr_su(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int gr_sw128(int r, int c) {
    return (r << 7) + (((c >> 4) ^ (r & 7)) << 4);
}
__device__ __forceinline__ int gr_sw_kw(int row, int part) {
    return (row << 5) + ((part ^ ((row >> 1) & 3)) << 3);
}
__device__ __forceinline__ int gr_sw_r(int tl, int chunk) {
    return (tl << 7) + ((chunk ^ (tl & 7)) << 3);
}
__device__ __forceinline__ float gr_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}
__device__ __forceinline__ float gr_sigmoid_sfu(float x) {
    return __fdividef(1.0f, 1.0f + __expf(-x));
}
__device__ __forceinline__ void gr_cp16_cg(void* s, const void* gp, bool ok) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                 ::"r"(gr_su(s)), "l"(gp), "r"(ok ? 16 : 0) : "memory");
}
__device__ __forceinline__ void gr_pdl_wait() {
    asm volatile("griddepcontrol.wait;" ::: "memory");
}
__device__ __forceinline__ void gr_pdl_trigger() {
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
}
__device__ __forceinline__ float gr_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ __forceinline__ float gr_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}
__device__ __forceinline__ float2 gr_bf16x2_to_f32x2(uint32_t packed) {
    __nv_bfloat162 b2;
    memcpy(&b2, &packed, sizeof(b2));
    return __bfloat1622float2(b2);
}
__device__ __forceinline__ uint32_t gr_f32x2_to_bf16x2_rn(float lo, float hi) {
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(lo, hi));
    uint32_t packed;
    memcpy(&packed, &b2, sizeof(packed));
    return packed;
}
__device__ __forceinline__ float2 gr_f16x2_to_f32x2(uint32_t packed) {
    __half2 h2;
    memcpy(&h2, &packed, sizeof(h2));
    return __half22float2(h2);
}
__device__ __forceinline__ void gr_ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void gr_mma_s8_acc(int& c0, int& c1, int& c2, int& c3,
                                              unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                              unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void gr_mb_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(gr_su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void gr_mb_wait(unsigned long long* b, unsigned phase) {
    asm volatile(
        "{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra "
        "w_%=;\ne_%=:\n}\n" ::"r"(gr_su(b)),
        "r"(phase), "r"(0x989680u)
        : "memory");
}
__device__ __forceinline__ void gr_mb_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(gr_su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void gr_mb_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(gr_su(b)) : "memory");
}
__device__ __forceinline__ void gr_mb_arrive_cp_async(unsigned long long* b) {
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(gr_su(b)) : "memory");
}
__device__ __forceinline__ void gr_tma2d(void* dst, const GrPrefillSm120Cache::TmaDesc* m, int k, int r,
                                         unsigned long long* b) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
            "r"(gr_su(dst)),
        "l"(m), "r"(k), "r"(r), "r"(gr_su(b))
        : "memory");
}
#endif

// ---- Weight Repack Kernels: q8_planes [260, 8192] -> hc_down [256, 8192] INT8 + w_inject_f16 [4, 8192] ----

template <int G_MODE>
__global__ void __launch_bounds__(256)
repack_gr_down_kernel(const int8_t* __restrict__ src_codes, const uint16_t* __restrict__ src_scales_h,
                      int8_t* __restrict__ dst_codes, void* __restrict__ dst_scales) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp_g = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    constexpr int kNb32 = kHcDim / 32;  // 256
    if constexpr (G_MODE == 1) {
        if (warp_g >= kHcLr) return;
        const int r = warp_g;
        const int8_t* sc_row = src_codes + static_cast<size_t>(r) * kHcDim;
        const uint16_t* sh_row = src_scales_h + static_cast<size_t>(r) * kNb32;
        int8_t* dc_row = dst_codes + static_cast<size_t>(r) * kHcDim;

        float amax = 0.0f;
        for (int b = 0; b < kNb32; ++b) {
            const float d = __half2float(__ushort_as_half(sh_row[b]));
            const float v = static_cast<float>(sc_row[(b << 5) + lane]) * d;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = gr_warp_max(amax);
        const float out_d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float out_id = amax > 0.0f ? (127.0f / amax) : 0.0f;

        for (int b = 0; b < kNb32; ++b) {
            const float d = __half2float(__ushort_as_half(sh_row[b]));
            const float v = static_cast<float>(sc_row[(b << 5) + lane]) * d;
            dc_row[(b << 5) + lane] = q8p_fuse::q8p_quant_clamp(v, out_id);
        }
        if (lane == 0) static_cast<float*>(dst_scales)[r] = out_d;
    } else {
        // G_MODE == 256: 32 groups of 256 (8 block-32s) per row, scales transposed [32][256] FP16.
        constexpr int kNg = kHcDim / 256;  // 32
        constexpr int kB = 8;
        if (warp_g >= kHcLr * kNg) return;
        const int r = warp_g / kNg;
        const int g = warp_g - r * kNg;
        const int b0 = g * kB;
        const int8_t* sc_row = src_codes + static_cast<size_t>(r) * kHcDim + (b0 << 5);
        const uint16_t* sh_row = src_scales_h + static_cast<size_t>(r) * kNb32 + b0;
        int8_t* dc_row = dst_codes + static_cast<size_t>(r) * kHcDim + (b0 << 5);

        float vals[kB];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < kB; ++k) {
            const float d = __half2float(__ushort_as_half(sh_row[k]));
            const float v = static_cast<float>(sc_row[(k << 5) + lane]) * d;
            vals[k] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = gr_warp_max(amax);
        const __half dh = (amax > 0.0f) ? __float2half(amax * (1.0f / 127.0f)) : __float2half(0.0f);
        const float d_eff = __half2float(dh);
        const float id = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
#pragma unroll
        for (int k = 0; k < kB; ++k) {
            dc_row[(k << 5) + lane] = q8p_fuse::q8p_quant_clamp(vals[k], id);
        }
        if (lane == 0) {
            static_cast<uint16_t*>(dst_scales)[g * kHcLr + r] = (d_eff > 0.0f) ? __half_as_ushort(dh) : 0u;
        }
    }
#else
    (void) src_codes; (void) src_scales_h; (void) dst_codes; (void) dst_scales;
    __trap();
#endif
}

__global__ void __launch_bounds__(256)
repack_gr_inject_f16_kernel(const int8_t* __restrict__ src_codes, const uint16_t* __restrict__ src_scales_h,
                            uint16_t* __restrict__ dst_inject_f16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int j = static_cast<int>(blockIdx.y);       // 0..3
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (j >= kHc || col >= kHcDim) return;
    const int src_row = kHcLr + j;
    const int k_blk = col >> 5;
    const float d = __half2float(__ushort_as_half(src_scales_h[static_cast<size_t>(src_row) * (kHcDim / 32) + k_blk]));
    const float v = static_cast<float>(src_codes[static_cast<size_t>(src_row) * kHcDim + col]) * d;
    dst_inject_f16[static_cast<size_t>(j) * kHcDim + col] = __half_as_ushort(__float2half(v));
#else
    (void) src_codes; (void) src_scales_h; (void) dst_inject_f16;
    __trap();
#endif
}

// ---- Weight Repack Kernels: raw GGML Q8_0 [260, 8192] (34 B / 32 elems) -> hc_down INT8 + w_inject_f16 ----

template <int G_MODE>
__global__ void __launch_bounds__(256)
repack_gr_down_q8_0_kernel(const uint8_t* __restrict__ src_q8_0,
                           int8_t* __restrict__ dst_codes, void* __restrict__ dst_scales) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int warp_g = static_cast<int>((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    constexpr int kNb32 = kHcDim / 32;  // 256
    constexpr size_t kBlkBytes = 34u;
    if constexpr (G_MODE == 1) {
        if (warp_g >= kHcLr) return;
        const int r = warp_g;
        const uint8_t* row_src = src_q8_0 + static_cast<size_t>(r) * kNb32 * kBlkBytes;
        int8_t* dc_row = dst_codes + static_cast<size_t>(r) * kHcDim;

        float amax = 0.0f;
        for (int b = 0; b < kNb32; ++b) {
            const uint8_t* blk = row_src + static_cast<size_t>(b) * kBlkBytes;
            uint16_t dh_u16;
            memcpy(&dh_u16, blk, sizeof(dh_u16));
            const float d = __half2float(__ushort_as_half(dh_u16));
            const float v = static_cast<float>(static_cast<int8_t>(blk[2 + lane])) * d;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = gr_warp_max(amax);
        const float out_d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
        const float out_id = amax > 0.0f ? (127.0f / amax) : 0.0f;

        for (int b = 0; b < kNb32; ++b) {
            const uint8_t* blk = row_src + static_cast<size_t>(b) * kBlkBytes;
            uint16_t dh_u16;
            memcpy(&dh_u16, blk, sizeof(dh_u16));
            const float d = __half2float(__ushort_as_half(dh_u16));
            const float v = static_cast<float>(static_cast<int8_t>(blk[2 + lane])) * d;
            dc_row[(b << 5) + lane] = q8p_fuse::q8p_quant_clamp(v, out_id);
        }
        if (lane == 0) static_cast<float*>(dst_scales)[r] = out_d;
    } else {
        // G_MODE == 256: 32 groups of 256 (8 block-32s) per row, scales transposed [32][256] FP16.
        constexpr int kNg = kHcDim / 256;  // 32
        constexpr int kB = 8;
        if (warp_g >= kHcLr * kNg) return;
        const int r = warp_g / kNg;
        const int g = warp_g - r * kNg;
        const int b0 = g * kB;
        const uint8_t* grp_src = src_q8_0 + (static_cast<size_t>(r) * kNb32 + static_cast<size_t>(b0)) * kBlkBytes;
        int8_t* dc_row = dst_codes + static_cast<size_t>(r) * kHcDim + (b0 << 5);

        float vals[kB];
        float amax = 0.0f;
#pragma unroll
        for (int k = 0; k < kB; ++k) {
            const uint8_t* blk = grp_src + static_cast<size_t>(k) * kBlkBytes;
            uint16_t dh_u16;
            memcpy(&dh_u16, blk, sizeof(dh_u16));
            const float d = __half2float(__ushort_as_half(dh_u16));
            const float v = static_cast<float>(static_cast<int8_t>(blk[2 + lane])) * d;
            vals[k] = v;
            amax = fmaxf(amax, fabsf(v));
        }
        amax = gr_warp_max(amax);
        const __half dh = (amax > 0.0f) ? __float2half(amax * (1.0f / 127.0f)) : __float2half(0.0f);
        const float d_eff = __half2float(dh);
        const float id = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
#pragma unroll
        for (int k = 0; k < kB; ++k) {
            dc_row[(k << 5) + lane] = q8p_fuse::q8p_quant_clamp(vals[k], id);
        }
        if (lane == 0) {
            static_cast<uint16_t*>(dst_scales)[g * kHcLr + r] = (d_eff > 0.0f) ? __half_as_ushort(dh) : 0u;
        }
    }
#else
    (void) src_q8_0; (void) dst_codes; (void) dst_scales;
    __trap();
#endif
}

__global__ void __launch_bounds__(256)
repack_gr_inject_q8_0_f16_kernel(const uint8_t* __restrict__ src_q8_0,
                                 uint16_t* __restrict__ dst_inject_f16) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    const int j = static_cast<int>(blockIdx.y);  // 0..3
    const int col = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (j >= kHc || col >= kHcDim) return;
    constexpr int kNb32 = kHcDim / 32;  // 256
    constexpr size_t kBlkBytes = 34u;
    const int src_row = kHcLr + j;
    const int k_blk = col >> 5;
    const int in_blk = col & 31;
    const uint8_t* blk = src_q8_0 + (static_cast<size_t>(src_row) * kNb32 + static_cast<size_t>(k_blk)) * kBlkBytes;
    uint16_t dh_u16;
    memcpy(&dh_u16, blk, sizeof(dh_u16));
    const float d = __half2float(__ushort_as_half(dh_u16));
    const float v = static_cast<float>(static_cast<int8_t>(blk[2 + in_blk])) * d;
    dst_inject_f16[static_cast<size_t>(j) * kHcDim + col] = __half_as_ushort(__float2half(v));
#else
    (void) src_q8_0; (void) dst_inject_f16;
    __trap();
#endif
}

// ============================================================================
// Kernel 1: gr_norm_fused_inject_sm120_kernel<G_MODE, BO_MODE>
//   BO_MODE == 0: r_f32_init != nullptr -> convert FP32 r -> r_bf16, no block_out
//   BO_MODE == 1: block_out != nullptr && bo_bf16 == true (BF16 block_out via 4 KiB SMEM)
//   BO_MODE == 2: block_out != nullptr && bo_bf16 == false (FP32 block_out via 8 KiB SMEM)
//   BO_MODE == 3: r_f32_init == nullptr && block_out == nullptr (read live r_bf16)
// ============================================================================

template <int BO_MODE>
struct GrBoSmem {
    uint4 dummy[1];
};
template <>
struct GrBoSmem<1> {
    uint4 bf16[256];  // 4,096 B: 2048 BF16 elems, 0-bank-conflict LDS.128 across 32 lanes
};
template <>
struct GrBoSmem<2> {
    float4 f32[512];  // 8,192 B: 2048 FP32 elems
};

template <int G_MODE, int BO_MODE>
__global__ void __launch_bounds__(256)
gr_norm_fused_inject_sm120_kernel(uint16_t* __restrict__ r_bf16,
                                  const float* __restrict__ r_f32_init,
                                  const void* __restrict__ block_out,
                                  const float* __restrict__ prev_inj,
                                  const float* __restrict__ w_norm,
                                  const uint16_t* __restrict__ w_inject_f16,
                                  float* __restrict__ gr_inv,
                                  float* __restrict__ out_inj,
                                  int8_t* __restrict__ q8_codes_tile,
                                  float* __restrict__ q8_scales_tile,
                                  int tile_t0, int a_sc_ld, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    __shared__ GrBoSmem<BO_MODE> bo_s;
    __shared__ float ss_smem[4][2];
    __shared__ float inj_smem[4][8];
    __shared__ float amax_smem[8];

    const int tl = static_cast<int>(blockIdx.x);
    const int t = tile_t0 + tl;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int c = tid >> 6;           // 0..3 (stream index)
    const int gt = tid & 63;          // 0..63 (thread within 64-thread stream group)
    const int w_in_c = (tid >> 5) & 1;

    // Load block_out ONCE per token into SMEM (eliminates 3x redundant reads across 4 streams)
    if constexpr (BO_MODE == 1) {
        const uint4* bo_u4 = reinterpret_cast<const uint4*>(
            reinterpret_cast<const uint16_t*>(block_out) + static_cast<size_t>(t) * kNEmbd);
        bo_s.bf16[tid] = __ldcs(bo_u4 + tid);
        __syncthreads();
    } else if constexpr (BO_MODE == 2) {
        const float4* bo_f4 = reinterpret_cast<const float4*>(
            reinterpret_cast<const float*>(block_out) + static_cast<size_t>(t) * kNEmbd);
        bo_s.f32[tid] = __ldcs(bo_f4 + tid);
        bo_s.f32[tid + 256] = __ldcs(bo_f4 + tid + 256);
        __syncthreads();
    }

    const size_t row_off = (static_cast<size_t>(t) * kHc + static_cast<size_t>(c)) * kNEmbd;
    uint4* r_u4 = reinterpret_cast<uint4*>(r_bf16 + row_off);

    float gw = 0.0f;
    if constexpr (BO_MODE == 1 || BO_MODE == 2) {
        gw = 2.0f * gr_sigmoid(prev_inj[static_cast<size_t>(t) * kHc + static_cast<size_t>(c)] * 0.25f);
    }

    float4 v0[4], v1[4];
    float ss = 0.0f;
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u4_idx = it * 64 + gt;
        float4 a0, a1;
        if constexpr (BO_MODE == 0) {
            const float4* rf4 = reinterpret_cast<const float4*>(r_f32_init + row_off);
            a0 = rf4[2 * u4_idx];
            a1 = rf4[2 * u4_idx + 1];
            const uint4 r_out = make_uint4(gr_f32x2_to_bf16x2_rn(a0.x, a0.y), gr_f32x2_to_bf16x2_rn(a0.z, a0.w),
                                           gr_f32x2_to_bf16x2_rn(a1.x, a1.y), gr_f32x2_to_bf16x2_rn(a1.z, a1.w));
            r_u4[u4_idx] = r_out;
        } else {
            const uint4 r_raw = r_u4[u4_idx];
            const float2 f01 = gr_bf16x2_to_f32x2(r_raw.x);
            const float2 f23 = gr_bf16x2_to_f32x2(r_raw.y);
            const float2 f45 = gr_bf16x2_to_f32x2(r_raw.z);
            const float2 f67 = gr_bf16x2_to_f32x2(r_raw.w);
            a0 = make_float4(f01.x, f01.y, f23.x, f23.y);
            a1 = make_float4(f45.x, f45.y, f67.x, f67.y);
            if constexpr (BO_MODE == 1) {
                const uint4 br = bo_s.bf16[u4_idx];
                const float2 b01 = gr_bf16x2_to_f32x2(br.x);
                const float2 b23 = gr_bf16x2_to_f32x2(br.y);
                const float2 b45 = gr_bf16x2_to_f32x2(br.z);
                const float2 b67 = gr_bf16x2_to_f32x2(br.w);
                a0.x = fmaf(b01.x, gw, a0.x); a0.y = fmaf(b01.y, gw, a0.y);
                a0.z = fmaf(b23.x, gw, a0.z); a0.w = fmaf(b23.y, gw, a0.w);
                a1.x = fmaf(b45.x, gw, a1.x); a1.y = fmaf(b45.y, gw, a1.y);
                a1.z = fmaf(b67.x, gw, a1.z); a1.w = fmaf(b67.y, gw, a1.w);
                const uint4 r_out = make_uint4(gr_f32x2_to_bf16x2_rn(a0.x, a0.y), gr_f32x2_to_bf16x2_rn(a0.z, a0.w),
                                               gr_f32x2_to_bf16x2_rn(a1.x, a1.y), gr_f32x2_to_bf16x2_rn(a1.z, a1.w));
                r_u4[u4_idx] = r_out;
            } else if constexpr (BO_MODE == 2) {
                const float4 b0 = bo_s.f32[2 * u4_idx];
                const float4 b1 = bo_s.f32[2 * u4_idx + 1];
                a0.x = fmaf(b0.x, gw, a0.x); a0.y = fmaf(b0.y, gw, a0.y);
                a0.z = fmaf(b0.z, gw, a0.z); a0.w = fmaf(b0.w, gw, a0.w);
                a1.x = fmaf(b1.x, gw, a1.x); a1.y = fmaf(b1.y, gw, a1.y);
                a1.z = fmaf(b1.z, gw, a1.z); a1.w = fmaf(b1.w, gw, a1.w);
                const uint4 r_out = make_uint4(gr_f32x2_to_bf16x2_rn(a0.x, a0.y), gr_f32x2_to_bf16x2_rn(a0.z, a0.w),
                                               gr_f32x2_to_bf16x2_rn(a1.x, a1.y), gr_f32x2_to_bf16x2_rn(a1.z, a1.w));
                r_u4[u4_idx] = r_out;
            }
        }
        v0[it] = a0;
        v1[it] = a1;
        ss = fmaf(a0.x, a0.x, ss); ss = fmaf(a0.y, a0.y, ss);
        ss = fmaf(a0.z, a0.z, ss); ss = fmaf(a0.w, a0.w, ss);
        ss = fmaf(a1.x, a1.x, ss); ss = fmaf(a1.y, a1.y, ss);
        ss = fmaf(a1.z, a1.z, ss); ss = fmaf(a1.w, a1.w, ss);
    }

    ss = gr_warp_sum(ss);
    if (lane == 0) ss_smem[c][w_in_c] = ss;
    __syncthreads();

    const float inv = rsqrtf((ss_smem[c][0] + ss_smem[c][1]) * (1.0f / static_cast<float>(kNEmbd)) + eps);
    if (gt == 0) gr_inv[static_cast<size_t>(t) * kHc + static_cast<size_t>(c)] = inv;

    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + static_cast<size_t>(c) * kNEmbd);
    float inj0 = 0.0f, inj1 = 0.0f, inj2 = 0.0f, inj3 = 0.0f;
    float row_amax = 0.0f;

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u4_idx = it * 64 + gt;
        const float4 w0 = __ldg(wn4 + 2 * u4_idx);
        const float4 w1 = __ldg(wn4 + 2 * u4_idx + 1);
        const float4 x0 = make_float4(v0[it].x * inv * w0.x, v0[it].y * inv * w0.y,
                                      v0[it].z * inv * w0.z, v0[it].w * inv * w0.w);
        const float4 x1 = make_float4(v1[it].x * inv * w1.x, v1[it].y * inv * w1.y,
                                      v1[it].z * inv * w1.z, v1[it].w * inv * w1.w);
        v0[it] = x0;
        v1[it] = x1;

        auto dot8_row = [&](int j) -> float {
            const uint4 wr = __ldg(reinterpret_cast<const uint4*>(
                w_inject_f16 + static_cast<size_t>(j) * kHcDim + static_cast<size_t>(c) * kNEmbd) + u4_idx);
            const float2 f01 = gr_f16x2_to_f32x2(wr.x);
            const float2 f23 = gr_f16x2_to_f32x2(wr.y);
            const float2 f45 = gr_f16x2_to_f32x2(wr.z);
            const float2 f67 = gr_f16x2_to_f32x2(wr.w);
            float s = fmaf(x0.x, f01.x, fmaf(x0.y, f01.y, fmaf(x0.z, f23.x, x0.w * f23.y)));
            return fmaf(x1.x, f45.x, fmaf(x1.y, f45.y, fmaf(x1.z, f67.x, fmaf(x1.w, f67.y, s))));
        };
        inj0 += dot8_row(0);
        inj1 += dot8_row(1);
        inj2 += dot8_row(2);
        inj3 += dot8_row(3);

        if constexpr (G_MODE == 1) {
            const float m0 = fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w)));
            const float m1 = fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w)));
            row_amax = fmaxf(row_amax, fmaxf(m0, m1));
        } else {
            // G_MODE == 256: 32 lanes x 8 elems = exact 1 group of 256 (0 cross-warp sync!)
            float gm = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                             fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
            gm = gr_warp_max(gm);
            const float d = gm > 0.0f ? (gm * (1.0f / 127.0f)) : 0.0f;
            const float id = gm > 0.0f ? (127.0f / gm) : 0.0f;
            const char4 q0{q8p_fuse::q8p_quant_clamp(x0.x, id), q8p_fuse::q8p_quant_clamp(x0.y, id),
                           q8p_fuse::q8p_quant_clamp(x0.z, id), q8p_fuse::q8p_quant_clamp(x0.w, id)};
            const char4 q1{q8p_fuse::q8p_quant_clamp(x1.x, id), q8p_fuse::q8p_quant_clamp(x1.y, id),
                           q8p_fuse::q8p_quant_clamp(x1.z, id), q8p_fuse::q8p_quant_clamp(x1.w, id)};
            uint2 qpack;
            memcpy(&qpack.x, &q0, 4);
            memcpy(&qpack.y, &q1, 4);
            const size_t dst_off = static_cast<size_t>(tl) * kHcDim + static_cast<size_t>(c) * kNEmbd +
                                   static_cast<size_t>(u4_idx) * 8u;
            *reinterpret_cast<uint2*>(q8_codes_tile + dst_off) = qpack;
            if (lane == 0) {
                const int g_idx = c * 8 + it * 2 + w_in_c;
                q8_scales_tile[static_cast<size_t>(g_idx) * static_cast<size_t>(a_sc_ld) + static_cast<size_t>(tl)] = d;
            }
        }
    }

    inj0 = gr_warp_sum(inj0);
    inj1 = gr_warp_sum(inj1);
    inj2 = gr_warp_sum(inj2);
    inj3 = gr_warp_sum(inj3);
    if constexpr (G_MODE == 1) {
        row_amax = gr_warp_max(row_amax);
    }
    if (lane == 0) {
        inj_smem[0][warp] = inj0;
        inj_smem[1][warp] = inj1;
        inj_smem[2][warp] = inj2;
        inj_smem[3][warp] = inj3;
        if constexpr (G_MODE == 1) amax_smem[warp] = row_amax;
    }
    __syncthreads();

    // Warp 0 reduces all 4 inject rows in parallel via 8-lane sub-warp shuffles (0 bank conflicts)
    if (warp == 0) {
        const int sub = lane >> 3;  // 0..3
        const unsigned mask8 = 0xffu << (sub * 8);
        float s = inj_smem[sub][lane & 7];
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) s += __shfl_xor_sync(mask8, s, o);
        const float o0 = __shfl_sync(0xffffffffu, s, 0);
        const float o1 = __shfl_sync(0xffffffffu, s, 8);
        const float o2 = __shfl_sync(0xffffffffu, s, 16);
        const float o3 = __shfl_sync(0xffffffffu, s, 24);
        if (lane == 0) {
            *reinterpret_cast<float4*>(out_inj + static_cast<size_t>(t) * kHc) = make_float4(o0, o1, o2, o3);
        }
    }

    if constexpr (G_MODE == 1) {
        float gm = fmaxf(fmaxf(fmaxf(amax_smem[0], amax_smem[1]), fmaxf(amax_smem[2], amax_smem[3])),
                         fmaxf(fmaxf(amax_smem[4], amax_smem[5]), fmaxf(amax_smem[6], amax_smem[7])));
        const float d = gm > 0.0f ? (gm * (1.0f / 127.0f)) : 0.0f;
        const float id = gm > 0.0f ? (127.0f / gm) : 0.0f;
        if (tid == 0) q8_scales_tile[tl] = d;
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int u4_idx = it * 64 + gt;
            const char4 q0{q8p_fuse::q8p_quant_clamp(v0[it].x, id), q8p_fuse::q8p_quant_clamp(v0[it].y, id),
                           q8p_fuse::q8p_quant_clamp(v0[it].z, id), q8p_fuse::q8p_quant_clamp(v0[it].w, id)};
            const char4 q1{q8p_fuse::q8p_quant_clamp(v1[it].x, id), q8p_fuse::q8p_quant_clamp(v1[it].y, id),
                           q8p_fuse::q8p_quant_clamp(v1[it].z, id), q8p_fuse::q8p_quant_clamp(v1[it].w, id)};
            uint2 qpack;
            memcpy(&qpack.x, &q0, 4);
            memcpy(&qpack.y, &q1, 4);
            const size_t dst_off = static_cast<size_t>(tl) * kHcDim + static_cast<size_t>(c) * kNEmbd +
                                   static_cast<size_t>(u4_idx) * 8u;
            *reinterpret_cast<uint2*>(q8_codes_tile + dst_off) = qpack;
        }
    }
    // Ensure prior tile's gr_up_mean has fully exited (all gr_lob_tile reads & outputs done)
    // before waking ws_tma_down, preserving transitive PDL completion (no-op on t0 == 0).
    gr_pdl_wait();
    gr_pdl_trigger();
#else
    (void) r_bf16; (void) r_f32_init; (void) block_out; (void) prev_inj; (void) w_norm; (void) w_inject_f16;
    (void) gr_inv; (void) out_inj; (void) q8_codes_tile; (void) q8_scales_tile;
    (void) tile_t0; (void) a_sc_ld; (void) eps;
    __trap();
#endif
}

// ============================================================================
// Kernel 2: ws_tma_down_64x64_silu_sm120_kernel<ST=3, G_MODE>
//   Blackwell SM120 Warp-Specialized 64x64 BK=128 TMA INT8 GEMM (5 warps = 160 threads,
//   2 CTAs/SM, 49,216 B SMEM, NO Split-K) with direct (*0.25f + SiLU -> BF16) epilogue.
// ============================================================================

struct GrDownTmaArgs {
    GrPrefillSm120Cache::TmaDesc a_tmap;
    GrPrefillSm120Cache::TmaDesc w_tmap;
    const float* a_scale;
    const float* w_scale_f;   // G_MODE == 1: float[256]
    const __half* w_scale_h;  // G_MODE == 256: __half[32][256]
    uint16_t* lob_bf16;       // [cur_m, 256] BF16
    int cur_m;                // multiple of 128, <= 2048
    int a_sc_ld;              // 2048
};

template <int ST, int G_MODE>
__global__ void __launch_bounds__(160, 2)
ws_tma_down_64x64_silu_sm120_kernel(const STRATA_GR_SM120_GRID_CONST GrDownTmaArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int BT = 64, BR = 64, BK = 128;
    constexpr int WT = 2, WR = 2;
    constexpr int CW = WT * WR;           // 4 consumer warps (128 threads)
    constexpr int WTOK = BT / WT;         // 32
    constexpr int WROW = BR / WR;         // 32
    constexpr int MT = WTOK / 16;         // 2
    constexpr int MR = WROW / 8;          // 4
    constexpr int kKTiles = kHcDim / BK;  // 64

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ST * BT * BK;
    unsigned long long* bars = reinterpret_cast<unsigned long long*>(wt + ST * BR * BK);
    unsigned long long* full = bars;
    unsigned long long* empty = bars + ST;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
#pragma unroll
        for (int s = 0; s < ST; ++s) {
            gr_mb_init(full + s, 1);
            gr_mb_init(empty + s, CW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    // Group the 4 row tiles of each 64-token tile contiguously for L2 act reuse.
    const int tt = static_cast<int>(blockIdx.x) >> 2;
    const int rt = static_cast<int>(blockIdx.x) & 3;
    const int tok0 = tt * BT;
    const int row0 = rt * BR;

    gr_pdl_wait();

    if (warp == CW) {
        if (lane == 0) {
            for (int kt = 0; kt < kKTiles; ++kt) {
                const int st = kt % ST;
                if (kt >= ST) {
                    const unsigned eph = static_cast<unsigned>(((kt - ST) / ST) & 1);
                    gr_mb_wait(empty + st, eph);
                }
                gr_mb_expect(full + st, (BT + BR) * BK);
                gr_tma2d(act + st * BT * BK, &p.a_tmap, kt * BK, tok0, full + st);
                gr_tma2d(wt + st * BR * BK, &p.w_tmap, kt * BK, row0, full + st);
            }
            gr_pdl_trigger();
        }
        return;
    }

    const int wtk = warp >> 1;
    const int wrw = warp & 1;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g_lane = lane >> 2;
    const int c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g_lane;
    const int r_off = wrw * WROW + c2;

    if constexpr (G_MODE == 1) {
        int acc_i[MT][MR][4] = {};
        for (int kt = 0; kt < kKTiles; ++kt) {
            const int st = kt % ST;
            const unsigned ph = static_cast<unsigned>((kt / ST) & 1);
            gr_mb_wait(full + st, ph);
            const unsigned char* as = act + st * BT * BK;
            const unsigned char* ws = wt + st * BR * BK;

            unsigned a_cur[MT][4], a_nxt[MT][4];
            unsigned b_cur[MR][2], b_nxt[MR][2];
#pragma unroll
            for (int m2 = 0; m2 < MR; m2 += 2)
                gr_ldsm4(b_cur[m2][0], b_cur[m2][1], b_cur[m2 + 1][0], b_cur[m2 + 1][1],
                         gr_su(ws + gr_sw128(wrw * WROW + m2 * 8 + b_row, b_col)));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                gr_ldsm4(a_cur[mt][0], a_cur[mt][1], a_cur[mt][2], a_cur[mt][3],
                         gr_su(as + gr_sw128(wtk * WTOK + mt * 16 + a_row, a_col)));
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if (ks < 3) {
#pragma unroll
                    for (int m2 = 0; m2 < MR; m2 += 2)
                        gr_ldsm4(b_nxt[m2][0], b_nxt[m2][1], b_nxt[m2 + 1][0], b_nxt[m2 + 1][1],
                                 gr_su(ws + gr_sw128(wrw * WROW + m2 * 8 + b_row, (ks + 1) * 32 + b_col)));
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
                        gr_ldsm4(a_nxt[mt][0], a_nxt[mt][1], a_nxt[mt][2], a_nxt[mt][3],
                                 gr_su(as + gr_sw128(wtk * WTOK + mt * 16 + a_row, (ks + 1) * 32 + a_col)));
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr)
                        gr_mma_s8_acc(acc_i[mt][mr][0], acc_i[mt][mr][1], acc_i[mt][mr][2], acc_i[mt][mr][3],
                                      a_cur[mt][0], a_cur[mt][1], a_cur[mt][2], a_cur[mt][3],
                                      b_cur[mr][0], b_cur[mr][1]);
                if (ks < 3) {
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr) { b_cur[mr][0] = b_nxt[mr][0]; b_cur[mr][1] = b_nxt[mr][1]; }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                        for (int q = 0; q < 4; ++q) a_cur[mt][q] = a_nxt[mt][q];
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) gr_mb_arrive(empty + st);
        }

        float2 db[MR];
#pragma unroll
        for (int mr = 0; mr < MR; ++mr) {
            db[mr] = __ldg(reinterpret_cast<const float2*>(p.w_scale_f + row0 + r_off + mr * 8));
        }
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tl = tok0 + t_off + mt * 16 + h * 8;
                if (tl >= p.cur_m) continue;
                const float da_q = p.a_scale[tl] * 0.25f;
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int r = row0 + r_off + mr * 8;
                    const float u0 = static_cast<float>(acc_i[mt][mr][2 * h]) * (da_q * db[mr].x);
                    const float u1 = static_cast<float>(acc_i[mt][mr][2 * h + 1]) * (da_q * db[mr].y);
                    const float y0 = u0 * gr_sigmoid_sfu(u0);
                    const float y1 = u1 * gr_sigmoid_sfu(u1);
                    uint16_t* dst = p.lob_bf16 + static_cast<size_t>(tl) * kHcLr + r;
                    *reinterpret_cast<uint32_t*>(dst) = gr_f32x2_to_bf16x2_rn(y0, y1);
                }
            }
        }
    } else {
        // G_MODE == 256: 32 outer groups of 2 K-tiles (8 IMMAs per FP32 rescale).
        constexpr int kNg = kKTiles / 2;  // 32
        float acc_f[MT][MR][4] = {};
        const __half* const w_sc_base = p.w_scale_h + row0 + r_off;
        const float* const a_sc_base = p.a_scale + tok0 + t_off;

        for (int gi = 0; gi < kNg; ++gi) {
            int acc_i[MT][MR][4] = {};
#pragma unroll
            for (int s = 0; s < 2; ++s) {
                const int kt = gi * 2 + s;
                const int st = kt % ST;
                const unsigned ph = static_cast<unsigned>((kt / ST) & 1);
                gr_mb_wait(full + st, ph);
                const unsigned char* as = act + st * BT * BK;
                const unsigned char* ws = wt + st * BR * BK;

                unsigned a_cur[MT][4], a_nxt[MT][4];
                unsigned b_cur[MR][2], b_nxt[MR][2];
#pragma unroll
                for (int m2 = 0; m2 < MR; m2 += 2)
                    gr_ldsm4(b_cur[m2][0], b_cur[m2][1], b_cur[m2 + 1][0], b_cur[m2 + 1][1],
                             gr_su(ws + gr_sw128(wrw * WROW + m2 * 8 + b_row, b_col)));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    gr_ldsm4(a_cur[mt][0], a_cur[mt][1], a_cur[mt][2], a_cur[mt][3],
                             gr_su(as + gr_sw128(wtk * WTOK + mt * 16 + a_row, a_col)));
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks < 3) {
#pragma unroll
                        for (int m2 = 0; m2 < MR; m2 += 2)
                            gr_ldsm4(b_nxt[m2][0], b_nxt[m2][1], b_nxt[m2 + 1][0], b_nxt[m2 + 1][1],
                                     gr_su(ws + gr_sw128(wrw * WROW + m2 * 8 + b_row, (ks + 1) * 32 + b_col)));
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt)
                            gr_ldsm4(a_nxt[mt][0], a_nxt[mt][1], a_nxt[mt][2], a_nxt[mt][3],
                                     gr_su(as + gr_sw128(wtk * WTOK + mt * 16 + a_row, (ks + 1) * 32 + a_col)));
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                        for (int mr = 0; mr < MR; ++mr)
                            gr_mma_s8_acc(acc_i[mt][mr][0], acc_i[mt][mr][1], acc_i[mt][mr][2], acc_i[mt][mr][3],
                                          a_cur[mt][0], a_cur[mt][1], a_cur[mt][2], a_cur[mt][3],
                                          b_cur[mr][0], b_cur[mr][1]);
                    if (ks < 3) {
#pragma unroll
                        for (int mr = 0; mr < MR; ++mr) { b_cur[mr][0] = b_nxt[mr][0]; b_cur[mr][1] = b_nxt[mr][1]; }
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                            for (int q = 0; q < 4; ++q) a_cur[mt][q] = a_nxt[mt][q];
                    }
                }
                asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
                __syncwarp();
                if (lane == 0) gr_mb_arrive(empty + st);
            }
            float2 db[MR];
            const __half* wr = w_sc_base + static_cast<size_t>(gi) * kHcLr;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                db[mr] = __half22float2(__ldg(reinterpret_cast<const __half2*>(wr + mr * 8)));
            }
            const float* ar = a_sc_base + static_cast<size_t>(gi) * static_cast<size_t>(p.a_sc_ld);
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16];
                const float da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    acc_f[mt][mr][0] = fmaf(static_cast<float>(acc_i[mt][mr][0]), da0 * db[mr].x, acc_f[mt][mr][0]);
                    acc_f[mt][mr][1] = fmaf(static_cast<float>(acc_i[mt][mr][1]), da0 * db[mr].y, acc_f[mt][mr][1]);
                    acc_f[mt][mr][2] = fmaf(static_cast<float>(acc_i[mt][mr][2]), da1 * db[mr].x, acc_f[mt][mr][2]);
                    acc_f[mt][mr][3] = fmaf(static_cast<float>(acc_i[mt][mr][3]), da1 * db[mr].y, acc_f[mt][mr][3]);
                }
            }
        }

#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int tl = tok0 + t_off + mt * 16 + h * 8;
                if (tl >= p.cur_m) continue;
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int r = row0 + r_off + mr * 8;
                    const float u0 = acc_f[mt][mr][2 * h] * 0.25f;
                    const float u1 = acc_f[mt][mr][2 * h + 1] * 0.25f;
                    const float y0 = u0 * gr_sigmoid_sfu(u0);
                    const float y1 = u1 * gr_sigmoid_sfu(u1);
                    uint16_t* dst = p.lob_bf16 + static_cast<size_t>(tl) * kHcLr + r;
                    *reinterpret_cast<uint32_t*>(dst) = gr_f32x2_to_bf16x2_rn(y0, y1);
                }
            }
        }
    }
    gr_pdl_trigger();
#else
    (void) p;
    __trap();
#endif
}

// ============================================================================
// Kernel 3: gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<MIXED_MODE, PDL_TRIG_NEXT>
//   BM=128 BD=32 BF16 TC GR-up + mean -> block-32 q8_planes tile operating on L2-hot
//   slice [tile_t0 .. tile_t0 + cur_m) with full-n scale stride q8p_sc_ld:
//     - SFU sigmoid (__fdividef / __expf)
//     - Warp-split dual-mbarrier r_bf16 overlap with K-loop + XOR-swizzled KS=32 SMEM (49,184 B, 2 CTAs/SM)
//     - PDL preload of wup stage 0 + r_bf16 half 0 before griddepcontrol.wait, and optional post-K-loop
//       griddepcontrol.launch_dependents to overlap next tile's gr_norm with this tile's epilogue.
// ============================================================================

template <int MIXED_MODE, bool PDL_TRIG_NEXT>
__global__ void __launch_bounds__(256, 2)
gr_up_mean_tc_q8p_bf16_tile_sm120_kernel(const uint16_t* lob_tile,
                                         const uint16_t* __restrict__ wup,
                                         const uint16_t* __restrict__ r_bf16_tile,
                                         const float* __restrict__ rs_tile,
                                         const float* __restrict__ w_norm,
                                         void* __restrict__ mixed_tile,
                                         int8_t* __restrict__ q8p_codes_tile,
                                         float* __restrict__ q8p_scales_full,
                                         int64_t q8p_sc_ld, int tile_t0, int cur_m) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1000
    constexpr int H = kHc, BM = 128, BD = 32, KC = 32, K = kHcLr;
    constexpr int kStageU16 = 8192;  // (BM + H*BD) * KC = 256 * 32 = 8192 uint16_t = 16,384 B
    extern __shared__ __align__(16) unsigned char dyn_sm[];
    uint16_t* sm_u16 = reinterpret_cast<uint16_t*>(dyn_sm);
    uint16_t* rq_h0 = sm_u16 + 2 * kStageU16;
    unsigned long long* mb_kw = reinterpret_cast<unsigned long long*>(dyn_sm + 49152u);
    unsigned long long* mb_r = mb_kw + 2;

    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31, g = lane >> 2, q = lane & 3;
    const int tl0 = static_cast<int>(blockIdx.y) * BM, d0 = static_cast<int>(blockIdx.x) * BD;

    if (tid == 0) {
        gr_mb_init(&mb_kw[0], 128u);
        gr_mb_init(&mb_kw[1], 128u);
        gr_mb_init(&mb_r[0], 128u);
        gr_mb_init(&mb_r[1], 128u);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    auto issue_w_w03 = [&](int s, int k0) {
        uint16_t* ws = sm_u16 + s * kStageU16 + BM * KC;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u = tid + i * 128, col = u >> 2, part = u & 3, c = col / BD, dl = col - c * BD;
            gr_cp16_cg(ws + gr_sw_kw(col, part),
                       wup + (static_cast<size_t>(c) * kNEmbd + d0 + dl) * K + k0 + part * 8, true);
        }
    };
    auto issue_x_w03 = [&](int s, int k0) {
        uint16_t* xs = sm_u16 + s * kStageU16;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int u = tid + i * 128, row = u >> 2, part = u & 3, tl = tl0 + row;
            gr_cp16_cg(xs + gr_sw_kw(row, part),
                       lob_tile + static_cast<size_t>(tl < cur_m ? tl : 0) * K + k0 + part * 8, tl < cur_m);
        }
    };
    auto issue_kw_w03 = [&](int s, int k0) {
        issue_x_w03(s, k0);
        issue_w_w03(s, k0);
        gr_mb_arrive_cp_async(&mb_kw[s]);
    };
    auto issue_r_128 = [&](uint16_t* dst, int ih, int local_tid, unsigned long long* mb) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int u = local_tid + j * 128, part = u & 3, row = u >> 2, c = row & 3, tl_l = row >> 2;
            const int tl = tl0 + (tl_l >> 3) * 16 + 8 * ih + (tl_l & 7);
            gr_cp16_cg(dst + gr_sw_r(tl_l, c * 4 + part),
                       r_bf16_tile + (static_cast<size_t>(tl < cur_m ? tl : 0) * H + c) * kNEmbd + d0 + part * 8,
                       tl < cur_m);
        }
        gr_mb_arrive_cp_async(mb);
    };

    // Preload constant wup stage 0 + already-committed r_bf16 half 0 while ws_tma_down finishes,
    // then wait for lob_tile before issuing stage 0 lob_tile loads.
    if (tid < 128) {
        issue_w_w03(0, 0);
    } else {
        issue_r_128(rq_h0, 0, tid - 128, &mb_r[0]);
    }
    gr_pdl_wait();
    if (tid < 128) {
        issue_x_w03(0, 0);
        gr_mb_arrive_cp_async(&mb_kw[0]);
    }

    float acc[16][4];
#pragma unroll
    for (int i = 0; i < 16; ++i) acc[i][0] = acc[i][1] = acc[i][2] = acc[i][3] = 0.0f;

    uint32_t par_mask = 0u;
    int s = 0;
    int rq_h1_stage = 1;
    const int a_row = warp * 16 + (lane & 15);
    const int m = lane >> 3;
    const int b_rbase = (m >> 1) * 8 + (lane & 7);

    for (int k0 = 0; k0 < K; k0 += KC) {
        if (k0 + KC < K) {
            if (tid < 128) issue_kw_w03(s ^ 1, k0 + KC);
        } else {
            rq_h1_stage = s ^ 1;
            if (tid < 128) issue_r_128(sm_u16 + rq_h1_stage * kStageU16, 1, tid, &mb_r[1]);
        }

        gr_mb_wait(&mb_kw[s], (par_mask >> s) & 1u);
        par_mask ^= (1u << s);

        const uint16_t* X = sm_u16 + s * kStageU16;
        const uint16_t* W = X + BM * KC;
#pragma unroll
        for (int kk = 0; kk < KC; kk += 16) {
            const int a_part = (kk >> 3) + (lane >> 4);
            const int b_part = (kk >> 3) + (m & 1);
            uint32_t a0, a1, a2, a3;
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                         : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                         : "r"(gr_su(X + gr_sw_kw(a_row, a_part))));
#pragma unroll
            for (int nt = 0; nt < 16; nt += 2) {
                uint32_t b00, b01, b10, b11;
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                             : "=r"(b00), "=r"(b01), "=r"(b10), "=r"(b11)
                             : "r"(gr_su(W + gr_sw_kw(nt * 8 + b_rbase, b_part))));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt][0]), "+f"(acc[nt][1]), "+f"(acc[nt][2]), "+f"(acc[nt][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b00), "r"(b01));
                asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
                             : "+f"(acc[nt + 1][0]), "+f"(acc[nt + 1][1]), "+f"(acc[nt + 1][2]), "+f"(acc[nt + 1][3])
                             : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b10), "r"(b11));
            }
        }
        if (k0 + KC < K) __syncthreads();
        s ^= 1;
    }

    if constexpr (PDL_TRIG_NEXT) {
        // Safe to trigger next tile's gr_norm here: ws_tma_down finished before our gr_pdl_wait(),
        // all CTAs have finished reading lob_tile, and the next tile writes disjoint token slices.
        gr_pdl_trigger();
    }

    constexpr float inv_hc = 1.0f / static_cast<float>(H);
    const int tl_ep = warp * 8 + g;
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        gr_mb_wait(&mb_r[i], 0u);

        const int tl = tl0 + warp * 16 + g + 8 * i;
        const bool ok = tl < cur_m;
        float rsv[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        if (ok) {
            const float4 v = __ldg(reinterpret_cast<const float4*>(rs_tile + static_cast<size_t>(tl) * H));
            rsv[0] = v.x; rsv[1] = v.y; rsv[2] = v.z; rsv[3] = v.w;
        }
        float a[8];
#pragma unroll
        for (int j = 0; j < 8; ++j) a[j] = 0.0f;

        const uint16_t* buf = (i == 0) ? rq_h0 : (sm_u16 + rq_h1_stage * kStageU16);
#pragma unroll
        for (int c = 0; c < H; ++c) {
#pragma unroll
            for (int dlt = 0; dlt < 4; ++dlt) {
                const int d = d0 + dlt * 8 + 2 * q;
                const uint32_t rpack = *reinterpret_cast<const uint32_t*>(buf + gr_sw_r(tl_ep, c * 4 + dlt) + 2 * q);
                const float2 rv = gr_bf16x2_to_f32x2(rpack);
                const float2 wv = __ldg(reinterpret_cast<const float2*>(w_norm + static_cast<size_t>(c) * kNEmbd + d));
                a[dlt * 2]     = fmaf(rv.x * rsv[c] * wv.x, gr_sigmoid_sfu(acc[c * 4 + dlt][i * 2]),     a[dlt * 2]);
                a[dlt * 2 + 1] = fmaf(rv.y * rsv[c] * wv.y, gr_sigmoid_sfu(acc[c * 4 + dlt][i * 2 + 1]), a[dlt * 2 + 1]);
            }
        }

        float y[8];
        float amax = 0.0f;
#pragma unroll
        for (int dlt = 0; dlt < 4; ++dlt) {
            const float v0 = a[dlt * 2] * inv_hc, v1 = a[dlt * 2 + 1] * inv_hc;
            y[dlt * 2] = v0;
            y[dlt * 2 + 1] = v1;
            if constexpr (MIXED_MODE == 1) {
                if (ok) {
                    *reinterpret_cast<float2*>(reinterpret_cast<float*>(mixed_tile) +
                                               static_cast<size_t>(tl) * kNEmbd + d0 + dlt * 8 + 2 * q) =
                        make_float2(v0, v1);
                }
            } else if constexpr (MIXED_MODE == 2) {
                if (ok) {
                    uint16_t* m16 = reinterpret_cast<uint16_t*>(mixed_tile) +
                                    static_cast<size_t>(tl) * kNEmbd + d0 + dlt * 8 + 2 * q;
                    *reinterpret_cast<uint32_t*>(m16) = gr_f32x2_to_bf16x2_rn(v0, v1);
                }
            }
            amax = fmaxf(amax, fmaxf(fabsf(v0), fabsf(v1)));
        }
#pragma unroll
        for (int o = 2; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
        const float dq = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
        const float idq = amax > 0.0f ? (127.0f / amax) : 0.0f;
        uint32_t h[4];
#pragma unroll
        for (int dlt = 0; dlt < 4; ++dlt) {
            h[dlt] = static_cast<uint32_t>(static_cast<uint8_t>(q8p_fuse::q8p_quant_clamp(y[dlt * 2], idq))) |
                     (static_cast<uint32_t>(static_cast<uint8_t>(q8p_fuse::q8p_quant_clamp(y[dlt * 2 + 1], idq))) << 8);
        }
        const bool odd = (q & 1) != 0;
        const uint32_t s0 = __shfl_xor_sync(0xffffffffu, odd ? h[0] : h[2], 1);
        const uint32_t s1 = __shfl_xor_sync(0xffffffffu, odd ? h[1] : h[3], 1);
        const int64_t t_glob = static_cast<int64_t>(tile_t0) + static_cast<int64_t>(tl);
        if (ok) {
            uint32_t* qw = reinterpret_cast<uint32_t*>(
                q8p_codes_tile + static_cast<size_t>(tl) * kNEmbd + static_cast<size_t>(d0));
            const int qp = q >> 1;
            if (!odd) {
                qw[qp] = h[0] | (s0 << 16);
                qw[2 + qp] = h[1] | (s1 << 16);
            } else {
                qw[4 + qp] = s0 | (h[2] << 16);
                qw[6 + qp] = s1 | (h[3] << 16);
            }
            if (q == 0) {
                q8p_scales_full[static_cast<size_t>(d0 >> 5) * static_cast<size_t>(q8p_sc_ld) +
                                static_cast<size_t>(t_glob)] = dq;
            }
        } else if (q == 0 && t_glob < q8p_sc_ld) {
            q8p_scales_full[static_cast<size_t>(d0 >> 5) * static_cast<size_t>(q8p_sc_ld) +
                            static_cast<size_t>(t_glob)] = 0.0f;
        }
    }
#else
    (void) lob_tile; (void) wup; (void) r_bf16_tile; (void) rs_tile; (void) w_norm; (void) mixed_tile;
    (void) q8p_codes_tile; (void) q8p_scales_full; (void) q8p_sc_ld; (void) tile_t0; (void) cur_m;
    __trap();
#endif
}

// ============================================================================
// Driver TMA Descriptor & SM100+ Binary Support Probing
// ============================================================================

#ifdef STRATA_GR_SM120_HAVE_TMA_HDR
static_assert(sizeof(GrPrefillSm120Cache::TmaDesc) == sizeof(CUtensorMap), "TmaDesc size mismatch");

using GrTmaEncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                                   const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                                   CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

GrTmaEncodeFn gr_tma_encode_fn() noexcept {
    static const GrTmaEncodeFn f = []() -> GrTmaEncodeFn {
        void* fp = nullptr;
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12050
        cudaDriverEntryPointQueryResult st{};
        if (cudaGetDriverEntryPointByVersion("cuTensorMapEncodeTiled", &fp, 12000, cudaEnableDefault, &st) !=
                cudaSuccess ||
            !fp) {
            (void) cudaGetLastError();
            return nullptr;
        }
#else
        if (cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", &fp, cudaEnableDefault) != cudaSuccess || !fp) {
            (void) cudaGetLastError();
            return nullptr;
        }
#endif
        return reinterpret_cast<GrTmaEncodeFn>(fp);
    }();
    return f;
}

bool make_gr_tmap_64x128(GrPrefillSm120Cache::TmaDesc* out, const void* base, int64_t rows, int64_t cols) noexcept {
    const GrTmaEncodeFn f = gr_tma_encode_fn();
    if (!f || !out || !base || !a16(base) || rows < 64 || (rows % 64) != 0 || cols < 128 || (cols % 128) != 0) {
        return false;
    }
    CUtensorMap m{};
    const cuuint64_t dim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    const cuuint64_t str[1] = {static_cast<cuuint64_t>(cols)};
    const cuuint32_t box[2] = {128u, 64u};
    const cuuint32_t es[2] = {1u, 1u};
    const CUresult rc =
        f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) return false;
    std::memcpy(out, &m, sizeof(m));
    return true;
}

bool check_sm100_kernel(const void* fn, int dyn_smem = 0) noexcept {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) return false;
    if (fa.ptxVersion < 100 || fa.binaryVersion < 100) return false;
    if (dyn_smem > 0) {
        if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, dyn_smem) != cudaSuccess) {
            return false;
        }
    }
    return true;
}
#endif  // STRATA_GR_SM120_HAVE_TMA_HDR

template <typename... KArgs, typename... Args>
inline void launch_gr_pdl(void (*kernel)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t stream,
                          Args&&... args) {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12030
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = grid;
    cfg.blockDim = block;
    cfg.dynamicSmemBytes = smem;
    cfg.stream = stream;
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr;
    cfg.numAttrs = 1;
    (void) cudaLaunchKernelEx(&cfg, kernel, std::forward<Args>(args)...);
#else
    kernel<<<grid, block, smem, stream>>>(std::forward<Args>(args)...);
#endif
}

template <int G_MODE>
void launch_norm_inject(int bo_mode, bool use_pdl, uint16_t* r_bf16, const float* r_f32_init, const void* block_out,
                        const float* prev_inj, const float* w_norm, const uint16_t* w_inject_f16,
                        float* gr_inv, float* out_inj, int8_t* q8_codes_tile, float* q8_scales_tile,
                        int tile_t0, int cur_m, float eps, cudaStream_t s) {
    const dim3 grid(static_cast<unsigned>(cur_m));
    const dim3 block(256u);
    auto dispatch = [&](auto fn, const float* rf, const void* bo, const float* pi) {
        if (use_pdl) {
            launch_gr_pdl(fn, grid, block, 0, s, r_bf16, rf, bo, pi, w_norm, w_inject_f16,
                          gr_inv, out_inj, q8_codes_tile, q8_scales_tile, tile_t0, kTileM, eps);
        } else {
            fn<<<grid, block, 0, s>>>(r_bf16, rf, bo, pi, w_norm, w_inject_f16,
                                      gr_inv, out_inj, q8_codes_tile, q8_scales_tile, tile_t0, kTileM, eps);
        }
    };
    if (bo_mode == 0) {
        dispatch(gr_norm_fused_inject_sm120_kernel<G_MODE, 0>, r_f32_init, nullptr, nullptr);
    } else if (bo_mode == 1) {
        dispatch(gr_norm_fused_inject_sm120_kernel<G_MODE, 1>, nullptr, block_out, prev_inj);
    } else if (bo_mode == 2) {
        dispatch(gr_norm_fused_inject_sm120_kernel<G_MODE, 2>, nullptr, block_out, prev_inj);
    } else {
        dispatch(gr_norm_fused_inject_sm120_kernel<G_MODE, 3>, nullptr, nullptr, nullptr);
    }
    ck_launch("gr_norm_fused_inject_sm120_kernel");
}

}  // namespace

// ============================================================================
// GrPrefillSm120Cache Public Methods
// ============================================================================

GrPrefillSm120Cache::~GrPrefillSm120Cache() noexcept { clear(); }

bool GrPrefillSm120Cache::device_supported() noexcept {
#ifndef STRATA_GR_SM120_HAVE_TMA_HDR
    return false;
#else
    static std::atomic<int> known[64];  // 0 = unknown, 1 = no, 2 = yes
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    int v = known[dev].load(std::memory_order_acquire);
    if (v == 0) {
        const bool pending = cudaPeekAtLastError() != cudaSuccess;
        int major = 0, max_smem = 0;
        bool ok = false;
        constexpr int kDownSmem = gr_down_smem_bytes<3>();
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            major >= 10 && max_smem >= kDownSmem && max_smem >= kUpOverlapSmemBytes && gr_tma_encode_fn() != nullptr) {
            ok = check_sm100_kernel((const void*) repack_gr_down_kernel<1>) &&
                 check_sm100_kernel((const void*) repack_gr_down_kernel<256>) &&
                 check_sm100_kernel((const void*) repack_gr_inject_f16_kernel) &&
                 check_sm100_kernel((const void*) repack_gr_down_q8_0_kernel<1>) &&
                 check_sm100_kernel((const void*) repack_gr_down_q8_0_kernel<256>) &&
                 check_sm100_kernel((const void*) repack_gr_inject_q8_0_f16_kernel) &&
                 check_sm100_kernel((const void*) gr_norm_fused_inject_sm120_kernel<1, 0>) &&
                 check_sm100_kernel((const void*) gr_norm_fused_inject_sm120_kernel<1, 1>) &&
                 check_sm100_kernel((const void*) gr_norm_fused_inject_sm120_kernel<1, 2>) &&
                 check_sm100_kernel((const void*) gr_norm_fused_inject_sm120_kernel<1, 3>) &&
                 check_sm100_kernel((const void*) gr_norm_fused_inject_sm120_kernel<256, 0>) &&
                 check_sm100_kernel((const void*) gr_norm_fused_inject_sm120_kernel<256, 1>) &&
                 check_sm100_kernel((const void*) gr_norm_fused_inject_sm120_kernel<256, 2>) &&
                 check_sm100_kernel((const void*) gr_norm_fused_inject_sm120_kernel<256, 3>) &&
                 check_sm100_kernel((const void*) ws_tma_down_64x64_silu_sm120_kernel<3, 1>, kDownSmem) &&
                 check_sm100_kernel((const void*) ws_tma_down_64x64_silu_sm120_kernel<3, 256>, kDownSmem) &&
                 check_sm100_kernel((const void*) gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<0, false>, kUpOverlapSmemBytes) &&
                 check_sm100_kernel((const void*) gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<0, true>, kUpOverlapSmemBytes) &&
                 check_sm100_kernel((const void*) gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<1, false>, kUpOverlapSmemBytes) &&
                 check_sm100_kernel((const void*) gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<1, true>, kUpOverlapSmemBytes) &&
                 check_sm100_kernel((const void*) gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<2, false>, kUpOverlapSmemBytes) &&
                 check_sm100_kernel((const void*) gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<2, true>, kUpOverlapSmemBytes);
        }
        if (!pending) (void) cudaGetLastError();
        v = ok ? 2 : 1;
        known[dev].store(v, std::memory_order_release);
    }
    return v == 2;
#endif
}

size_t GrPrefillSm120Cache::build(const Spec* specs, size_t count, void* stream, int gsize_override) noexcept {
#ifndef STRATA_GR_SM120_HAVE_TMA_HDR
    (void) specs; (void) count; (void) stream; (void) gsize_override;
    return 0;
#else
    if (!device_supported() || !specs || count == 0) return 0;
    const int g = (gsize_override > 0) ? gsize_override : prefill_q8::q8_prefill_grp();
    if (g != 1 && g != 256) return 0;

    struct Pending {
        const void* key = nullptr;
        size_t down_c_off = 0;
        size_t down_s_off = 0;
        size_t inj_off = 0;
        bool is_q8_0 = false;
    };

    std::vector<Pending> todo;
    todo.reserve(count);
    std::unordered_set<const void*> seen;
    seen.reserve(count);

    constexpr size_t kDownCodesBytes = static_cast<size_t>(kHcLr) * kHcDim;  // 2,097,152 B
    const size_t down_sc_bytes = (g == 1)
                                     ? (static_cast<size_t>(kHcLr) * sizeof(float))
                                     : (static_cast<size_t>(kHcDim / 256) * kHcLr * sizeof(uint16_t));
    constexpr size_t kInjF16Bytes = static_cast<size_t>(kHc) * kHcDim * sizeof(uint16_t);  // 65,536 B

    size_t total_bytes = 0;
    for (size_t i = 0; i < count; ++i) {
        const Spec& sp = specs[i];
        if (!sp.w_down_inject_planes || (!sp.is_q8_0 && !a16(sp.w_down_inject_planes))) continue;
        if (sp.n_out != kDownInjectRows || sp.n_in != kHcDim) continue;
        if (entries_.find(sp.w_down_inject_planes) != entries_.end()) continue;
        if (!seen.insert(sp.w_down_inject_planes).second) continue;

        total_bytes = align256(total_bytes);
        const size_t c_off = total_bytes;
        total_bytes = align256(total_bytes + kDownCodesBytes);
        const size_t s_off = total_bytes;
        total_bytes = align256(total_bytes + down_sc_bytes);
        const size_t j_off = total_bytes;
        total_bytes = align256(total_bytes + kInjF16Bytes);
        todo.push_back({sp.w_down_inject_planes, c_off, s_off, j_off, sp.is_q8_0});
    }
    if (todo.empty()) return 0;

    // Reusable m_tile=2048 activation scratch (16 MiB codes + up to 256 KiB scales for G256).
    const bool need_tile_act = (tile_act_buf_ == nullptr);
    size_t tile_act_off = 0;
    constexpr size_t kTileActBytes =
        static_cast<size_t>(kTileM) * kHcDim + static_cast<size_t>(kHcDim / 256) * kTileM * sizeof(float);
    if (need_tile_act) {
        total_bytes = align256(total_bytes);
        tile_act_off = total_bytes;
        total_bytes = align256(total_bytes + kTileActBytes);
    }

    size_t free_b = 0, total_b = 0;
    if (cudaMemGetInfo(&free_b, &total_b) != cudaSuccess) {
        (void) cudaGetLastError();
        return 0;
    }
    const size_t avail = effective_free_bytes(free_b, total_b);
    if (avail < total_bytes || (avail - total_bytes) < kVramReserveBytes) return 0;

    void* slab = nullptr;
    if (cudaMalloc(&slab, total_bytes) != cudaSuccess || !slab) {
        (void) cudaGetLastError();
        return 0;
    }

    uint8_t* base = static_cast<uint8_t*>(slab);
    TmaDesc new_act_tmap{};
    if (need_tile_act) {
        if (!make_gr_tmap_64x128(&new_act_tmap, base + tile_act_off, kTileM, kHcDim)) {
            (void) cudaFree(slab);
            return 0;
        }
    }

    std::vector<Entry> built;
    built.reserve(todo.size());
    const cudaStream_t s = cs(stream);
    for (const Pending& pd : todo) {
        int8_t* dst_codes = reinterpret_cast<int8_t*>(base + pd.down_c_off);
        void* dst_scales = static_cast<void*>(base + pd.down_s_off);
        uint16_t* dst_inj = reinterpret_cast<uint16_t*>(base + pd.inj_off);
        TmaDesc w_tmap{};
        if (!make_gr_tmap_64x128(&w_tmap, dst_codes, kHcLr, kHcDim)) {
            (void) cudaFree(slab);
            return 0;
        }

        if (pd.is_q8_0) {
            const uint8_t* src_q8_0 = static_cast<const uint8_t*>(pd.key);
            if (g == 1) {
                repack_gr_down_q8_0_kernel<1><<<kHcLr / 8, 256, 0, s>>>(src_q8_0, dst_codes, dst_scales);
            } else {
                repack_gr_down_q8_0_kernel<256><<<(kHcLr * (kHcDim / 256)) / 8, 256, 0, s>>>(
                    src_q8_0, dst_codes, dst_scales);
            }
            repack_gr_inject_q8_0_f16_kernel<<<dim3(kHcDim / 256, kHc), 256, 0, s>>>(src_q8_0, dst_inj);
        } else {
            const int8_t* src_codes = static_cast<const int8_t*>(pd.key);
            const uint16_t* src_scales = prefill_q8::q8_planes_scales(pd.key, kDownInjectRows, kHcDim);
            if (g == 1) {
                repack_gr_down_kernel<1><<<kHcLr / 8, 256, 0, s>>>(src_codes, src_scales, dst_codes, dst_scales);
            } else {
                repack_gr_down_kernel<256><<<(kHcLr * (kHcDim / 256)) / 8, 256, 0, s>>>(
                    src_codes, src_scales, dst_codes, dst_scales);
            }
            repack_gr_inject_f16_kernel<<<dim3(kHcDim / 256, kHc), 256, 0, s>>>(src_codes, src_scales, dst_inj);
        }
        built.push_back({dst_codes, dst_scales, dst_inj, w_tmap, g});
    }

    if (cudaGetLastError() != cudaSuccess || cudaStreamSynchronize(s) != cudaSuccess) {
        (void) cudaGetLastError();
        (void) cudaFree(slab);
        return 0;
    }

    slabs_.push_back(slab);
    vram_bytes_ += total_bytes;
    if (need_tile_act) {
        tile_act_buf_ = static_cast<void*>(base + tile_act_off);
        tile_act_tmap_ = new_act_tmap;
    }
    for (size_t i = 0; i < todo.size(); ++i) {
        entries_[todo[i].key] = built[i];
    }
    std::fprintf(stderr,
                 "strata-poly: qwen4: cached %zu SM120 L2-tiled GR prefill blocks (g=%d, %.1f MiB VRAM incl. %.1f MiB tile scratch)\n",
                 todo.size(), g, static_cast<double>(total_bytes) / 1048576.0,
                 need_tile_act ? (static_cast<double>(kTileActBytes) / 1048576.0) : 0.0);
    return todo.size();
#endif
}

void GrPrefillSm120Cache::clear() noexcept {
    entries_.clear();
    tile_act_buf_ = nullptr;
    tile_act_tmap_ = {};
    vram_bytes_ = 0;
    for (void* p : slabs_) {
        if (p) (void) cudaFree(p);
    }
    slabs_.clear();
}

bool GrPrefillSm120Cache::has(const void* w_down_inject_planes) const noexcept {
    return tile_act_buf_ != nullptr && w_down_inject_planes != nullptr &&
           entries_.find(w_down_inject_planes) != entries_.end();
}

bool GrPrefillSm120Cache::can_run(const RunArgs& a) const noexcept {
    if (!device_supported() || !prefill_q8::ws_tma_i8_enabled()) return false;
    if (!tile_act_buf_ || !a.w_down_inject_planes) return false;
    const bool rows_ok = (a.n >= kMinRows && (a.n % 128) == 0) || (a.allow_single_tile && a.n == kTileM);
    if (!rows_ok) return false;
    if (a.mixed_mode < 0 || a.mixed_mode > 2) return false;
    const auto it = entries_.find(a.w_down_inject_planes);
    if (it == entries_.end()) return false;
    if (it->second.gsize != 1 && it->second.gsize != 256) return false;
    if (!a.r_bf16 || !a16(a.r_bf16)) return false;
    if (a.r_f32_init != nullptr && a.block_out != nullptr) return false;
    if (a.r_f32_init != nullptr && !a16(a.r_f32_init)) return false;
    if (a.block_out != nullptr && (!a16(a.block_out) || !a.prev_inj)) return false;
    if (!a.w_norm || !a16(a.w_norm)) return false;
    if (!a.w_up_bf16 || !a16(a.w_up_bf16)) return false;
    if (!a.gr_inv || !a16(a.gr_inv)) return false;
    if (!a.gr_lob_tile || !a16(a.gr_lob_tile)) return false;
    if (!a.out_inj || !a16(a.out_inj)) return false;
    if (a.mixed_mode != 0 && (!a.out_mixed || !a8(a.out_mixed))) return false;
    if (!a.q8_act_out || !a16(a.q8_act_out)) return false;
    return true;
}

bool GrPrefillSm120Cache::run(const RunArgs& a) const {
#ifndef STRATA_GR_SM120_HAVE_TMA_HDR
    (void) a;
    return false;
#else
    if (!can_run(a)) return false;
    const Entry& e = entries_.at(a.w_down_inject_planes);
    const cudaStream_t s = cs(a.stream);

    const int bo_mode = (a.r_f32_init != nullptr) ? 0
                      : (a.block_out != nullptr)  ? (a.bo_bf16 ? 1 : 2)
                                                  : 3;

    int8_t* const q8_codes_tile = static_cast<int8_t*>(tile_act_buf_);
    float* const q8_scales_tile = reinterpret_cast<float*>(
        static_cast<uint8_t*>(tile_act_buf_) + static_cast<size_t>(kTileM) * kHcDim);

    int8_t* const q8p_codes_base = static_cast<int8_t*>(a.q8_act_out);
    float* const q8p_scales_full = q8p_fuse::act_scales(a.q8_act_out, a.n, kNEmbd);
    const int64_t q8p_sc_ld = q8p_fuse::act_scale_ld(a.n);

    GrDownTmaArgs down_args{};
    down_args.a_tmap = tile_act_tmap_;
    down_args.w_tmap = e.w_tmap;
    down_args.a_scale = q8_scales_tile;
    down_args.w_scale_f = (e.gsize == 1) ? static_cast<const float*>(e.down_scales) : nullptr;
    down_args.w_scale_h = (e.gsize == 256) ? static_cast<const __half*>(e.down_scales) : nullptr;
    down_args.lob_bf16 = a.gr_lob_tile;
    down_args.a_sc_ld = kTileM;

    constexpr int kDownSmem = gr_down_smem_bytes<3>();

    for (int t0 = 0; t0 < a.n; t0 += kTileM) {
        const int cur_m = std::min(kTileM, a.n - t0);
        const bool norm_pdl = (t0 > 0);
        const bool up_trig_next = (t0 + kTileM < a.n);

        // Step 1: Fused residual update + RMSNorm + INT8 quant + 4-row FP16 hc_inject dot
        if (e.gsize == 1) {
            launch_norm_inject<1>(bo_mode, norm_pdl, a.r_bf16, a.r_f32_init, a.block_out, a.prev_inj, a.w_norm,
                                  e.inject_f16, a.gr_inv, a.out_inj, q8_codes_tile, q8_scales_tile, t0, cur_m, a.eps,
                                  s);
        } else {
            launch_norm_inject<256>(bo_mode, norm_pdl, a.r_bf16, a.r_f32_init, a.block_out, a.prev_inj, a.w_norm,
                                    e.inject_f16, a.gr_inv, a.out_inj, q8_codes_tile, q8_scales_tile, t0, cur_m, a.eps,
                                    s);
        }

        // Step 2: SM120 WS-TMA 64x64 BK=128 INT8 hc_down + fused (*0.25f + SFU SiLU -> BF16) with PDL
        down_args.cur_m = cur_m;
        const dim3 down_grid(static_cast<unsigned>((cur_m / 64) * (kHcLr / 64)));
        if (e.gsize == 1) {
            launch_gr_pdl(ws_tma_down_64x64_silu_sm120_kernel<3, 1>, down_grid, dim3(160u), kDownSmem, s, down_args);
        } else {
            launch_gr_pdl(ws_tma_down_64x64_silu_sm120_kernel<3, 256>, down_grid, dim3(160u), kDownSmem, s, down_args);
        }
        ck_launch("ws_tma_down_64x64_silu_sm120_kernel");

        // Step 3: L2-hot BM=128 BD=32 BF16 TC gr_up + mean -> block-32 q8_planes tile with overlap + PDL
        const uint16_t* r_bf16_tile = a.r_bf16 + static_cast<size_t>(t0) * kHcDim;
        const float* rs_tile = a.gr_inv + static_cast<size_t>(t0) * kHc;
        int8_t* q8p_codes_tile = q8p_codes_base + static_cast<size_t>(t0) * kNEmbd;
        void* mixed_tile = nullptr;
        if (a.mixed_mode == 1) {
            mixed_tile = reinterpret_cast<float*>(a.out_mixed) + static_cast<size_t>(t0) * kNEmbd;
        } else if (a.mixed_mode == 2) {
            mixed_tile = reinterpret_cast<uint16_t*>(a.out_mixed) + static_cast<size_t>(t0) * kNEmbd;
        }
        const dim3 up_grid(static_cast<unsigned>(kNEmbd / 32), static_cast<unsigned>((cur_m + 127) / 128), 1u);
        auto launch_up = [&](auto fn, void* mt) {
            launch_gr_pdl(fn, up_grid, dim3(256u), kUpOverlapSmemBytes, s, a.gr_lob_tile, a.w_up_bf16, r_bf16_tile,
                          rs_tile, a.w_norm, mt, q8p_codes_tile, q8p_scales_full, q8p_sc_ld, t0, cur_m);
        };
        if (a.mixed_mode == 0) {
            if (up_trig_next) launch_up(gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<0, true>, nullptr);
            else launch_up(gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<0, false>, nullptr);
        } else if (a.mixed_mode == 1) {
            if (up_trig_next) launch_up(gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<1, true>, mixed_tile);
            else launch_up(gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<1, false>, mixed_tile);
        } else {
            if (up_trig_next) launch_up(gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<2, true>, mixed_tile);
            else launch_up(gr_up_mean_tc_q8p_bf16_tile_sm120_kernel<2, false>, mixed_tile);
        }
        ck_launch("gr_up_mean_tc_q8p_bf16_tile_sm120_kernel");
    }
    return true;
#endif
}

}  // namespace strata::poly

#endif  // !STRATA_POLY_NO_GR_PREFILL_SM100
