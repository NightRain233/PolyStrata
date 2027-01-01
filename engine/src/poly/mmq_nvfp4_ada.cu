// src/poly/mmq_nvfp4_ada.cu - Native Ada Lovelace (sm_89) open-source block_nvfp4 (type 40)
// W4A16 Tensor Core GEMM & GPU-grouped MoE prefill operators.
#include "mmq_nvfp4_ada.hpp"
#include "mmq_nvfp4_ada_v2.hpp"

#if defined(STRATA_POLY_NO_NVFP4_ADA_CUDA)

namespace strata::poly::nvfp4_ada {

bool device_supported(int) noexcept { return false; }
bool active_for_flags(bool, bool) noexcept { return false; }
bool active() noexcept { return false; }
void set_override(int) noexcept {}
void release_scratch(void*) noexcept {}

bool quantize_f32(const float*, const int32_t*, void*, int64_t, int64_t, int64_t, void*) { return false; }
bool quantize_f32_slice(const float*, const int32_t*, void*, int64_t, int64_t, int64_t, int64_t, int64_t, void*) {
    return false;
}
bool quantize_bf16(const uint16_t*, const int32_t*, void*, int64_t, int64_t, int64_t, void*) { return false; }
bool quantize_bf16_slice(const uint16_t*, const int32_t*, void*, int64_t, int64_t, int64_t, int64_t, int64_t, void*) {
    return false;
}
bool swiglu_quantize(const float*, void*, int, int64_t, float, float, float, const int32_t*, const float*,
                     const float*, void*) {
    return false;
}
bool dense_gemm_f32(const void*, float, const float*, float*, int, int, int, void*, void*, size_t) { return false; }
bool dense_gemm_f16(const void*, float, const void*, float*, int, int, int, void*) { return false; }
bool group_route(const int32_t*, const float*, const float*, int, int, int, int32_t*, int32_t*, int32_t*, float*,
                 int32_t*, uint32_t*, int32_t*, int, void*) {
    return false;
}
bool mul(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*, int64_t, int64_t,
         float*, int64_t, void*, const int32_t*) {
    return false;
}
bool mul_at(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*, int64_t,
            int64_t, float*, int64_t, void*, const int32_t*, bool) {
    return false;
}
bool mul_scatter(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*, const float*,
                 int64_t, int64_t, float*, int64_t, void*, const int32_t*) {
    return false;
}
bool mul_at_scatter(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*,
                    const float*, int64_t, int64_t, float*, int64_t, void*, const int32_t*, bool) {
    return false;
}
bool mul_at_flat(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*, const uint32_t*,
                 const int32_t*, int, const int32_t*, int64_t, float*, int64_t, void*, const int32_t*, bool) {
    return false;
}
bool mul_at_flat_swiglu(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*, const uint32_t*,
                        const int32_t*, int, int64_t, float*, int64_t, float, float, float, const float*, const float*,
                        void*, const int32_t*, bool) {
    return false;
}
bool mul_at_scatter_flat(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*, const uint32_t*,
                         const int32_t*, int, const int32_t*, const float*, int64_t, float*, int64_t, void*,
                         const int32_t*, bool) {
    return false;
}
bool mul_at_flat_swiglu_q64(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                            const uint32_t*, const int32_t*, int, int64_t, int64_t, void*, float, float, float,
                            const float*, const float*, void*, const int32_t*, bool) {
    return false;
}
bool mul_at_scatter_flat_q64(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                             const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t, float*,
                             int64_t, void*, const int32_t*, bool) {
    return false;
}

}  // namespace strata::poly::nvfp4_ada

namespace strata::poly::nvfp4_ada_v2 {

bool check_ptx80() noexcept { return false; }
bool mul_v2(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*, int64_t, int64_t,
            float*, int64_t, void*, const int32_t*) {
    return false;
}
bool mul_at_v2(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*, int64_t,
               int64_t, float*, int64_t, void*, const int32_t*) {
    return false;
}
bool mul_scatter_v2(const void*, int64_t, int64_t, size_t, int, const void*, const int32_t*, const int32_t*,
                    const float*, int64_t, int64_t, float*, int64_t, void*, const int32_t*) {
    return false;
}
bool mul_at_scatter_v2(const void*, const int64_t*, int64_t, int64_t, int, const void*, const int32_t*, const int32_t*,
                       const float*, int64_t, int64_t, float*, int64_t, void*, const int32_t*) {
    return false;
}
bool mul_at_flat_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*, const uint32_t*,
                    const int32_t*, int, const int32_t*, int64_t, float*, int64_t, void*, const int32_t*) {
    return false;
}
bool mul_at_flat_swiglu_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*, const uint32_t*,
                           const int32_t*, int, int64_t, float*, int64_t, float, float, float, const float*,
                           const float*, void*, const int32_t*) {
    return false;
}
bool mul_at_scatter_flat_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                            const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t, float*,
                            int64_t, void*, const int32_t*) {
    return false;
}
bool mul_at_flat_swiglu_q64_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                               const uint32_t*, const int32_t*, int, int64_t, int64_t, void*, float, float, float,
                               const float*, const float*, void*, const int32_t*) {
    return false;
}
bool mul_at_scatter_flat_q64_v2(const void*, const int64_t*, int64_t, int64_t, const void*, const int32_t*,
                                const uint32_t*, const int32_t*, int, const int32_t*, const float*, int64_t, float*,
                                int64_t, void*, const int32_t*) {
    return false;
}

}  // namespace strata::poly::nvfp4_ada_v2

namespace strata::poly::qwen4_preload_detail {
void preload_mmq_nvfp4_ada_cubins() noexcept {}
}  // namespace strata::poly::qwen4_preload_detail

#else  // !STRATA_POLY_NO_NVFP4_ADA_CUDA

#include "cuda_tier_query.hpp"
#include "nvfp4_ada_dev.cuh"
#include "poly_env.hpp"
#if defined(STRATA_POLY_X2)
#include "nvfp4_x2.hpp"
#endif

#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <vector>

namespace strata::poly::nvfp4_ada {
namespace {

using namespace nvfp4_ada_dev;

constexpr int kMaxDevs = 64;
constexpr size_t kMaxStreamScratch = 64;
constexpr int kMoECtaN = 128;
constexpr int kMoECtaM = 64;
constexpr int kMoEStages = 3;
constexpr int kMoESmem = kMoEStages * (kMoECtaN * kWStride40 + kMoECtaM * kX16Stride144);
static_assert(kMoESmem == 43008 && kMoESmem <= 48 * 1024, "42 KiB SMEM fits 2 CTAs/SM without opt-in");

struct DenseStreamScratch {
    cudaStream_t key_stream = nullptr;
    uint8_t* xq = nullptr;
    size_t xq_bytes = 0;
    std::vector<void*> retired;
};

std::atomic<int> g_override{-1};
std::atomic<int> g_dev_supported[kMaxDevs];  // 0 = unknown, 1 = no, 2 = yes
std::atomic<int> g_dev_sms[kMaxDevs];
std::mutex g_probe_mu;
std::vector<DenseStreamScratch> g_scratch[kMaxDevs];
std::mutex g_scratch_mu;

inline cudaStream_t to_stream(void* s) noexcept { return static_cast<cudaStream_t>(s); }
inline bool launch_ok() noexcept { return cudaGetLastError() == cudaSuccess; }

inline dim3 rows_grid_2d(int64_t rows) noexcept {
    const unsigned gx = static_cast<unsigned>(rows < 32768 ? rows : 32768);
    return dim3(gx, static_cast<unsigned>((rows + gx - 1) / gx));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ float block128_row_scale(float m, int warp, int lane, float* s_wmax, float* s_scale,
                                                    float* back_dst) {
    m = warp_max_f32(m);
    if (lane == 0) s_wmax[warp] = m;
    __syncthreads();
    if (warp == 0) {
        float wm = (lane < 4) ? s_wmax[lane] : 0.0f;
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 2));
        wm = fmaxf(wm, __shfl_xor_sync(0xffffffffu, wm, 1));
        if (lane == 0) {
            float f_val, back_val;
            row_pow2_scale(wm, f_val, back_val);
            *s_scale = f_val;
            *back_dst = back_val;
        }
    }
    __syncthreads();
    return *s_scale;
}
#endif  // __CUDA_ARCH__ >= 800

// ============================================================================
// 1. Activation Quantization Kernels (|xq| < 1.0 + float back[r] = 2^e)
// ============================================================================

__global__ void __launch_bounds__(128, 4)
ada_quantize_f32_kernel(const float* __restrict__ x, const int32_t* __restrict__ ids, void* __restrict__ xq,
                        float* __restrict__ back, int cols, int64_t ld, int64_t rows, int64_t row_offset) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int64_t r = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);
    const float* src = x + static_cast<int64_t>(ids ? ids[r] : r) * ld;
    const bool vec4 = (((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((cols & 3) == 0));

    float m = 0.0f;
    if (vec4) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        for (int i = tid; i < (cols >> 2); i += 128) {
            const float4 v = src4[i];
            if (isfinite(v.x)) m = fmaxf(m, fabsf(v.x));
            if (isfinite(v.y)) m = fmaxf(m, fabsf(v.y));
            if (isfinite(v.z)) m = fmaxf(m, fabsf(v.z));
            if (isfinite(v.w)) m = fmaxf(m, fabsf(v.w));
        }
    } else {
        for (int c = tid; c < cols; c += 128) {
            const float v = src[c];
            if (isfinite(v)) m = fmaxf(m, fabsf(v));
        }
    }

    __shared__ float s_wmax[4];
    __shared__ float s_scale;
    const int64_t dst_r = row_offset + r;
    const float f = block128_row_scale(m, tid >> 5, tid & 31, s_wmax, &s_scale, back + dst_r);

    __half* dst = reinterpret_cast<__half*>(xq) + dst_r * cols;
    if (vec4 && ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u)) {
        const float4* src4 = reinterpret_cast<const float4*>(src);
        uint2* dst4 = reinterpret_cast<uint2*>(dst);
        for (int i = tid; i < (cols >> 2); i += 128) {
            const float4 v = src4[i];
            const half2 h01 = __halves2half2(finite_scaled_to_half(v.x, f), finite_scaled_to_half(v.y, f));
            const half2 h23 = __halves2half2(finite_scaled_to_half(v.z, f), finite_scaled_to_half(v.w, f));
            dst4[i] = make_uint2(h2_as_u32(h01), h2_as_u32(h23));
        }
    } else {
        for (int c = tid; c < cols; c += 128) dst[c] = finite_scaled_to_half(src[c], f);
    }
#else
    (void) x; (void) ids; (void) xq; (void) back; (void) cols; (void) ld; (void) rows; (void) row_offset;
#endif
}

__global__ void __launch_bounds__(128, 4)
ada_quantize_bf16_kernel(const uint16_t* __restrict__ x, const int32_t* __restrict__ ids, void* __restrict__ xq,
                         float* __restrict__ back, int cols, int64_t ld, int64_t rows, int64_t row_offset) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int64_t r = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
    if (r >= rows) return;
    const int64_t dst_r = row_offset + r;
    const int tid = static_cast<int>(threadIdx.x);
    const uint16_t* src = x + static_cast<int64_t>(ids ? ids[r] : r) * ld;
    const bool aligned_src = ((reinterpret_cast<uintptr_t>(src) & 15u) == 0u) && ((cols & 7) == 0);
    auto lo_f32 = [](uint32_t u) { return __uint_as_float((u & 0xFFFFu) << 16); };
    auto hi_f32 = [](uint32_t u) { return __uint_as_float(u & 0xFFFF0000u); };
    auto b16_f32 = [](uint16_t b) { return __uint_as_float(static_cast<uint32_t>(b) << 16); };

    float m = 0.0f;
    if (aligned_src) {
        const uint4* src8 = reinterpret_cast<const uint4*>(src);
        const int n8 = cols >> 3;
        for (int i = tid; i < n8; i += 128) {
            const uint4 u = src8[i];
            const float vals[8] = {lo_f32(u.x), hi_f32(u.x), lo_f32(u.y), hi_f32(u.y),
                                   lo_f32(u.z), hi_f32(u.z), lo_f32(u.w), hi_f32(u.w)};
#pragma unroll
            for (int k = 0; k < 8; ++k) {
                if (isfinite(vals[k])) m = fmaxf(m, fabsf(vals[k]));
            }
        }
    } else {
        for (int c = tid; c < cols; c += 128) {
            const float v = b16_f32(src[c]);
            if (isfinite(v)) m = fmaxf(m, fabsf(v));
        }
    }

    __shared__ float s_wmax[4];
    __shared__ float s_scale;
    const float f = block128_row_scale(m, tid >> 5, tid & 31, s_wmax, &s_scale, back + dst_r);

    __half* dst = reinterpret_cast<__half*>(xq) + dst_r * cols;
    const bool aligned_dst = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) && ((cols & 7) == 0);
    if (aligned_src && aligned_dst) {
        const uint4* src8 = reinterpret_cast<const uint4*>(src);
        uint4* dst8 = reinterpret_cast<uint4*>(dst);
        const int n8 = cols >> 3;
        for (int i = tid; i < n8; i += 128) {
            const uint4 u = src8[i];
            const half2 h0 = __halves2half2(finite_scaled_to_half(lo_f32(u.x), f), finite_scaled_to_half(hi_f32(u.x), f));
            const half2 h1 = __halves2half2(finite_scaled_to_half(lo_f32(u.y), f), finite_scaled_to_half(hi_f32(u.y), f));
            const half2 h2 = __halves2half2(finite_scaled_to_half(lo_f32(u.z), f), finite_scaled_to_half(hi_f32(u.z), f));
            const half2 h3 = __halves2half2(finite_scaled_to_half(lo_f32(u.w), f), finite_scaled_to_half(hi_f32(u.w), f));
            dst8[i] = make_uint4(h2_as_u32(h0), h2_as_u32(h1), h2_as_u32(h2), h2_as_u32(h3));
        }
    } else {
        for (int c = tid; c < cols; c += 128) {
            dst[c] = finite_scaled_to_half(b16_f32(src[c]), f);
        }
    }
#else
    (void) x; (void) ids; (void) xq; (void) back; (void) cols; (void) ld; (void) rows; (void) row_offset;
#endif
}

template <int MAX_VEC4>
__global__ void __launch_bounds__(128, 4)
ada_swiglu_quantize_kernel(const float* __restrict__ gu, void* __restrict__ xq, float* __restrict__ back, int n_ff,
                           int64_t rows, float limit, float g_scale, float u_scale, const int32_t* __restrict__ ex_ids,
                           const float* __restrict__ g_scales, const float* __restrict__ u_scales) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int64_t r = static_cast<int64_t>(blockIdx.y) * gridDim.x + blockIdx.x;
    if (r >= rows) return;
    const int tid = static_cast<int>(threadIdx.x);

    float g_sc = g_scale, u_sc = u_scale;
    if (ex_ids && (g_scales || u_scales)) {
        const int32_t e = ex_ids[r];
        if (g_scales) g_sc = g_scales[e];
        if (u_scales) u_sc = u_scales[e];
    }

    const float* base = gu + static_cast<size_t>(r) * static_cast<size_t>(n_ff) * 2u;
    const float4* g4 = reinterpret_cast<const float4*>(base);
    const float4* u4 = reinterpret_cast<const float4*>(base + n_ff);
    const int n4 = n_ff >> 2;
    float m = 0.0f;

    float4 reg[MAX_VEC4 > 0 ? MAX_VEC4 : 1];
    if constexpr (MAX_VEC4 > 0) {
#pragma unroll
        for (int k = 0; k < MAX_VEC4; ++k) {
            const int i = tid + k * 128;
            if (i < n4) {
                const float4 gv = g4[i], uv = u4[i];
                const float h0 = swiglu_elem_ada(gv.x, uv.x, g_sc, u_sc, limit);
                const float h1 = swiglu_elem_ada(gv.y, uv.y, g_sc, u_sc, limit);
                const float h2 = swiglu_elem_ada(gv.z, uv.z, g_sc, u_sc, limit);
                const float h3 = swiglu_elem_ada(gv.w, uv.w, g_sc, u_sc, limit);
                reg[k] = make_float4(h0, h1, h2, h3);
                if (isfinite(h0)) m = fmaxf(m, fabsf(h0));
                if (isfinite(h1)) m = fmaxf(m, fabsf(h1));
                if (isfinite(h2)) m = fmaxf(m, fabsf(h2));
                if (isfinite(h3)) m = fmaxf(m, fabsf(h3));
            }
        }
    } else {
        for (int i = tid; i < n4; i += 128) {
            const float4 gv = g4[i], uv = u4[i];
            const float h0 = swiglu_elem_ada(gv.x, uv.x, g_sc, u_sc, limit);
            const float h1 = swiglu_elem_ada(gv.y, uv.y, g_sc, u_sc, limit);
            const float h2 = swiglu_elem_ada(gv.z, uv.z, g_sc, u_sc, limit);
            const float h3 = swiglu_elem_ada(gv.w, uv.w, g_sc, u_sc, limit);
            if (isfinite(h0)) m = fmaxf(m, fabsf(h0));
            if (isfinite(h1)) m = fmaxf(m, fabsf(h1));
            if (isfinite(h2)) m = fmaxf(m, fabsf(h2));
            if (isfinite(h3)) m = fmaxf(m, fabsf(h3));
        }
    }

    __shared__ float s_wmax[4];
    __shared__ float s_scale;
    const float f = block128_row_scale(m, tid >> 5, tid & 31, s_wmax, &s_scale, back + r);
    uint2* dst4 = reinterpret_cast<uint2*>(reinterpret_cast<__half*>(xq) + r * n_ff);

    if constexpr (MAX_VEC4 > 0) {
#pragma unroll
        for (int k = 0; k < MAX_VEC4; ++k) {
            const int i = tid + k * 128;
            if (i < n4) {
                const float4 h = reg[k];
                const half2 h01 = __halves2half2(finite_scaled_to_half(h.x, f), finite_scaled_to_half(h.y, f));
                const half2 h23 = __halves2half2(finite_scaled_to_half(h.z, f), finite_scaled_to_half(h.w, f));
                dst4[i] = make_uint2(h2_as_u32(h01), h2_as_u32(h23));
            }
        }
    } else {
        for (int i = tid; i < n4; i += 128) {
            const float4 gv = g4[i], uv = u4[i];
            const half2 h01 = __halves2half2(finite_scaled_to_half(swiglu_elem_ada(gv.x, uv.x, g_sc, u_sc, limit), f),
                                             finite_scaled_to_half(swiglu_elem_ada(gv.y, uv.y, g_sc, u_sc, limit), f));
            const half2 h23 = __halves2half2(finite_scaled_to_half(swiglu_elem_ada(gv.z, uv.z, g_sc, u_sc, limit), f),
                                             finite_scaled_to_half(swiglu_elem_ada(gv.w, uv.w, g_sc, u_sc, limit), f));
            dst4[i] = make_uint2(h2_as_u32(h01), h2_as_u32(h23));
        }
    }
#else
    (void) gu; (void) xq; (void) back; (void) n_ff; (void) rows; (void) limit; (void) g_scale; (void) u_scale;
    (void) ex_ids; (void) g_scales; (void) u_scales;
#endif
}

// ============================================================================
// 2. GPU MoE Routing Grouper + Flattened 64-Row Tile Plan (n_expert <= 512)
// ============================================================================

__global__ void __launch_bounds__(256, 1)
ada_group_count_plan_kernel(const int32_t* __restrict__ d_ids, int n_expert, int rr, int32_t* __restrict__ d_bounds,
                            int32_t* __restrict__ d_offsets, uint32_t* __restrict__ d_tiles,
                            int32_t* __restrict__ d_num_tiles, int max_tiles) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ int32_t hist[512], tile_pref[513], w_tot[8], tw_tot[8], w_off[8], tw_off[8], total_rows_smem;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31;

    for (int e = tid; e < n_expert; e += 256) hist[e] = 0;
    __syncthreads();
    for (int i = tid; i < rr; i += 256) {
        const int32_t e = d_ids[i];
        if (e >= 0 && e < n_expert) atomicAdd(&hist[e], 1);
    }
    __syncthreads();

    const int e0 = 2 * tid, e1 = e0 + 1;
    const int c0 = (e0 < n_expert) ? hist[e0] : 0;
    const int c1 = (e1 < n_expert) ? hist[e1] : 0;
    const int sum = c0 + c1;
    const int nt0 = static_cast<int>((static_cast<uint32_t>(c0) + static_cast<uint32_t>(kTileM - 1)) / kTileM);
    const int nt1 = static_cast<int>((static_cast<uint32_t>(c1) + static_cast<uint32_t>(kTileM - 1)) / kTileM);
    const int tsum = nt0 + nt1;

    int w = sum, tw = tsum;
#pragma unroll
    for (int off = 1; off < 32; off <<= 1) {
        const int v = __shfl_up_sync(0xffffffffu, w, off), tv = __shfl_up_sync(0xffffffffu, tw, off);
        if (lane >= off) { w += v; tw += tv; }
    }
    if (lane == 31) { w_tot[warp] = w; tw_tot[warp] = tw; }
    __syncthreads();

    if (warp == 0) {
        int ws = (lane < 8) ? w_tot[lane] : 0, tws = (lane < 8) ? tw_tot[lane] : 0;
#pragma unroll
        for (int off = 1; off < 8; off <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, ws, off), tv = __shfl_up_sync(0xffffffffu, tws, off);
            if (lane >= off) { ws += v; tws += tv; }
        }
        if (lane < 8) { w_off[lane] = ws - w_tot[lane]; tw_off[lane] = tws - tw_tot[lane]; }
        if (lane == 7) { total_rows_smem = ws; tile_pref[n_expert] = tws; }
    }
    __syncthreads();

    const int base = w_off[warp] + (w - sum), tbase = tw_off[warp] + (tw - tsum);
    if (e0 < n_expert) { d_bounds[e0] = base; d_offsets[e0] = base; tile_pref[e0] = tbase; }
    if (e1 < n_expert) { d_bounds[e1] = base + c0; d_offsets[e1] = base + c0; tile_pref[e1] = tbase + nt0; }
    if (tid == 0) {
        d_bounds[n_expert] = total_rows_smem;
        const int total_tiles = tile_pref[n_expert];
        d_num_tiles[0] = total_tiles < max_tiles ? total_tiles : max_tiles;
    }
    __syncthreads();

    for (int e = tid; e < n_expert; e += 256) {
        const int t0 = tile_pref[e], nt = tile_pref[e + 1] - t0;
        for (int ty = 0; ty < nt; ++ty) {
            const int idx = t0 + ty;
            if (idx < max_tiles && ty <= 0xFFFF) {
                d_tiles[idx] = (static_cast<uint32_t>(e) << 16) | static_cast<uint32_t>(ty);
            }
        }
    }
#else
    (void) d_ids; (void) n_expert; (void) rr; (void) d_bounds; (void) d_offsets;
    (void) d_tiles; (void) d_num_tiles; (void) max_tiles;
#endif
}

__global__ void __launch_bounds__(256, 4)
ada_group_scatter_kernel(const int32_t* __restrict__ d_ids, const float* __restrict__ d_wts,
                         const float* __restrict__ d_s_down, int n_expert, int n_used, int rr,
                         int32_t* __restrict__ d_offsets, int32_t* __restrict__ d_tok, float* __restrict__ d_row_w,
                         int32_t* __restrict__ d_ex) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= rr) return;
    const int32_t e = d_ids[i];
    if (e < 0 || e >= n_expert) return;
    const int32_t row = atomicAdd(&d_offsets[e], 1);
    d_tok[row] = i / n_used;
    float wi = d_wts[i];
    if (d_s_down) wi *= d_s_down[e];
    d_row_w[row] = wi;
    if (d_ex) d_ex[row] = e;
#else
    (void) d_ids; (void) d_wts; (void) d_s_down; (void) n_expert; (void) n_used;
    (void) rr; (void) d_offsets; (void) d_tok; (void) d_row_w; (void) d_ex;
#endif
}

// ============================================================================
// 3. Overflow-Proof 1B_fp16_f16acc Tensor Core Tile Engine (K=128 FP32 Flush)
// ============================================================================

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <int CTA_N, int CTA_M, int WARPS_N, int WARPS_M, int STAGES, bool PAIRED_GU>
__device__ __forceinline__ void ada_nvfp4_tc_tile_to_smem(
    uint8_t* smem_raw, const block_nvfp4_ada* __restrict__ w, int w_rows, int n_kblks_total, int kb_start, int kb_end,
    const __half* __restrict__ x_f16, int k_cols, const int32_t* __restrict__ from, int r0, int t0, int b1,
    int n_ff_paired = 0) {
    constexpr int THREADS = WARPS_N * WARPS_M * 32;
    constexpr int WM_N = CTA_N / WARPS_N, WN_M = CTA_M / WARPS_M;
    constexpr int W_TILES = WM_N / 16, M_TILES = WN_M / 8;
    constexpr int W_STAGE_BYTES = CTA_N * kWStride40;
    constexpr int X_STAGE_BYTES = CTA_M * kX16Stride144;
    constexpr int STAGE_BYTES = W_STAGE_BYTES + X_STAGE_BYTES;
    constexpr int kOutStride = CTA_N + 4;
    static_assert(CTA_M * kOutStride * static_cast<int>(sizeof(float)) <= STAGES * STAGE_BYTES,
                  "output transpose fits inside pipeline SMEM");

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
    const int warp_n = warp % WARPS_N, warp_m = warp / WARPS_N;
    const int n_steps = kb_end - kb_start;

    __shared__ int s_xr[CTA_M];
    if (tid < CTA_M) {
        const int r_eff = min(t0 + tid, b1 - 1);
        s_xr[tid] = from ? from[r_eff] : r_eff;
    }
    __syncthreads();

    const bool x_aligned16 = ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u);

    auto issue_stage = [&](int stage, int kb) {
        uint8_t* s_w = smem_raw + stage * STAGE_BYTES;
        uint8_t* s_x = s_w + W_STAGE_BYTES;
        constexpr int W_WORDS = CTA_N * 9;
#pragma unroll
        for (int idx = tid; idx < W_WORDS; idx += THREADS) {
            const int row = idx / 9, w_off = idx - row * 9;
            int wr;
            if constexpr (PAIRED_GU) {
                wr = (row < (CTA_N / 2)) ? (r0 + row) : (n_ff_paired + r0 + (row - (CTA_N / 2)));
            } else {
                wr = min(r0 + row, w_rows - 1);
            }
            const uint32_t* src = reinterpret_cast<const uint32_t*>(
                w + static_cast<size_t>(wr) * n_kblks_total + kb) + w_off;
            cp_async_ca_4(smem_u32(s_w + row * kWStride40 + w_off * 4), src);
        }
        if (x_aligned16) {
            constexpr int X_VECS = CTA_M * 8;
#pragma unroll
            for (int idx = tid; idx < X_VECS; idx += THREADS) {
                const int m = idx >> 3, v = idx & 7;
                const void* src = x_f16 + static_cast<size_t>(s_xr[m]) * k_cols + (kb << 6) + (v << 3);
                cp_async_cg_16(smem_u32(s_x + m * kX16Stride144 + v * 16), src);
            }
        } else {
            constexpr int X_WORDS = CTA_M * 32;
            for (int idx = tid; idx < X_WORDS; idx += THREADS) {
                const int m = idx >> 5, v = idx & 31;
                const void* src = x_f16 + static_cast<size_t>(s_xr[m]) * k_cols + (kb << 6) + (v << 1);
                cp_async_ca_4(smem_u32(s_x + m * kX16Stride144 + v * 4), src);
            }
        }
        cp_async_commit();
    };

    const int prime = min(STAGES - 1, n_steps);
    for (int s = 0; s < prime; ++s) issue_stage(s, kb_start + s);

    float facc[W_TILES][M_TILES][4];
    uint32_t hacc[W_TILES][M_TILES][2];
#pragma unroll
    for (int wm = 0; wm < W_TILES; ++wm) {
#pragma unroll
        for (int wn = 0; wn < M_TILES; ++wn) {
            facc[wm][wn][0] = facc[wm][wn][1] = facc[wm][wn][2] = facc[wm][wn][3] = 0.0f;
            hacc[wm][wn][0] = hacc[wm][wn][1] = 0u;
        }
    }

    const half2 kPreScaleH2 = __float2half2_rn(kWeightPreScale);

    for (int step = 0; step < n_steps; ++step) {
        const int next_step = step + STAGES - 1;
        if (next_step < n_steps) {
            issue_stage(next_step % STAGES, kb_start + next_step);
            cp_async_wait<STAGES - 2>();
        } else {
            cp_async_wait<0>();
        }
        __syncthreads();

        const uint8_t* s_w = smem_raw + (step % STAGES) * STAGE_BYTES;
        const uint8_t* s_x = s_w + W_STAGE_BYTES;

        half2 da01[W_TILES], da23[W_TILES], db01[W_TILES], db23[W_TILES];
#pragma unroll
        for (int wm = 0; wm < W_TILES; ++wm) {
            const int r_a = warp_n * WM_N + wm * 16 + g, r_b = r_a + 8;
            const uint32_t dw0 = *reinterpret_cast<const uint32_t*>(s_w + r_a * kWStride40);
            const uint32_t dw1 = *reinterpret_cast<const uint32_t*>(s_w + r_b * kWStride40);
            da01[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(dw0), static_cast<uint8_t>(dw0 >> 8), kPreScaleH2);
            da23[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(dw0 >> 16), static_cast<uint8_t>(dw0 >> 24), kPreScaleH2);
            db01[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(dw1), static_cast<uint8_t>(dw1 >> 8), kPreScaleH2);
            db23[wm] = ue4m3x2_to_h2_prescaled(static_cast<uint8_t>(dw1 >> 16), static_cast<uint8_t>(dw1 >> 24), kPreScaleH2);
        }

#pragma unroll
        for (int sb = 0; sb < 4; ++sb) {
            uint32_t a_frag[W_TILES][4];
#pragma unroll
            for (int wm = 0; wm < W_TILES; ++wm) {
                const int r_a = warp_n * WM_N + wm * 16 + g, r_b = r_a + 8;
                const uint16_t b2_a = *reinterpret_cast<const uint16_t*>(s_w + r_a * kWStride40 + 4 + 8 * sb + 2 * t);
                const uint16_t b2_b = *reinterpret_cast<const uint16_t*>(s_w + r_b * kWStride40 + 4 + 8 * sb + 2 * t);
                half2 hlo_a, hhi_a, hlo_b, hhi_b;
                e2m1_b2_to_h2x2(b2_a, hlo_a, hhi_a);
                e2m1_b2_to_h2x2(b2_b, hlo_b, hhi_b);
                const half2 sa = (sb == 0) ? __low2half2(da01[wm]) : (sb == 1) ? __high2half2(da01[wm])
                               : (sb == 2) ? __low2half2(da23[wm]) : __high2half2(da23[wm]);
                const half2 sb_s = (sb == 0) ? __low2half2(db01[wm]) : (sb == 1) ? __high2half2(db01[wm])
                                 : (sb == 2) ? __low2half2(db23[wm]) : __high2half2(db23[wm]);
                a_frag[wm][0] = h2_as_u32(__hmul2(hlo_a, sa));
                a_frag[wm][1] = h2_as_u32(__hmul2(hlo_b, sb_s));
                a_frag[wm][2] = h2_as_u32(__hmul2(hhi_a, sa));
                a_frag[wm][3] = h2_as_u32(__hmul2(hhi_b, sb_s));
            }
#pragma unroll
            for (int wn = 0; wn < M_TILES; ++wn) {
                const uint32_t* xp = reinterpret_cast<const uint32_t*>(
                    s_x + (warp_m * WN_M + wn * 8 + g) * kX16Stride144 + sb * 32);
                const uint32_t b0 = xp[t], b1 = xp[4 + t];
#pragma unroll
                for (int wm = 0; wm < W_TILES; ++wm) {
                    mma_f16_f16_16x8x16(hacc[wm][wn], a_frag[wm][0], a_frag[wm][1], a_frag[wm][2], a_frag[wm][3], b0, b1);
                }
            }
        }

        // Flush FP16 accumulator to FP32 every K=128 (worst-case 21,504 << 65,504 -> mathematically zero overflow).
        if (((step & 1) == 1) || (step == n_steps - 1)) {
#pragma unroll
            for (int wm = 0; wm < W_TILES; ++wm) {
#pragma unroll
                for (int wn = 0; wn < M_TILES; ++wn) {
                    const float2 f0 = __half22float2(u32_as_h2(hacc[wm][wn][0]));
                    const float2 f1 = __half22float2(u32_as_h2(hacc[wm][wn][1]));
                    facc[wm][wn][0] += f0.x;
                    facc[wm][wn][1] += f0.y;
                    facc[wm][wn][2] += f1.x;
                    facc[wm][wn][3] += f1.y;
                    hacc[wm][wn][0] = hacc[wm][wn][1] = 0u;
                }
            }
        }
        __syncthreads();
    }

    float* out = reinterpret_cast<float*>(smem_raw);
    const int wr0 = warp_n * WM_N, wt0 = warp_m * WN_M;
#pragma unroll
    for (int wm = 0; wm < W_TILES; ++wm) {
#pragma unroll
        for (int wn = 0; wn < M_TILES; ++wn) {
            const int m0 = wt0 + wn * 8 + 2 * t, n0 = wr0 + wm * 16 + g;
            out[(m0 + 0) * kOutStride + (n0 + 0)] = facc[wm][wn][0];
            out[(m0 + 1) * kOutStride + (n0 + 0)] = facc[wm][wn][1];
            out[(m0 + 0) * kOutStride + (n0 + 8)] = facc[wm][wn][2];
            out[(m0 + 1) * kOutStride + (n0 + 8)] = facc[wm][wn][3];
        }
    }
    __syncthreads();
}

#endif  // __CUDA_ARCH__ >= 800

// ============================================================================
// 4. Dense NVFP4 Kernels (GEMV for M=1..4 + TC for M>=5)
// ============================================================================

template <int TM, int WARPS_PER_CTA>
__global__ void __launch_bounds__(WARPS_PER_CTA * 32, 4)
ada_dense_gemv_kernel(const block_nvfp4_ada* __restrict__ w, const __half* __restrict__ x_f16,
                      const float* __restrict__ back, float* __restrict__ y, int N, int K, float w_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    const int warp = static_cast<int>(threadIdx.x) >> 5, lane = static_cast<int>(threadIdx.x) & 31;
    const int row = static_cast<int>(blockIdx.x) * WARPS_PER_CTA + warp;
    if (row >= N) return;

    const block_nvfp4_ada* w_row = w + static_cast<size_t>(row) * (K >> 6);
    float sum[TM];
#pragma unroll
    for (int m = 0; m < TM; ++m) sum[m] = 0.0f;

    const bool fast_cp16 = (((reinterpret_cast<uintptr_t>(w) & 15u) == 0u) && ((K & 511) == 0) &&
                            ((reinterpret_cast<uintptr_t>(x_f16) & 15u) == 0u));

    auto accum_subblock = [&](float d_f, uint32_t w0, uint32_t w1, int k_base) {
        half2 wl0, wh0, wl1, wh1, wl2, wh2, wl3, wh3;
        e2m1_b2_to_h2x2(w0 & 0xFFFFu, wl0, wh0);
        e2m1_b2_to_h2x2(w0 >> 16, wl1, wh1);
        e2m1_b2_to_h2x2(w1 & 0xFFFFu, wl2, wh2);
        e2m1_b2_to_h2x2(w1 >> 16, wl3, wh3);
#pragma unroll
        for (int m = 0; m < TM; ++m) {
            const uint32_t* xp = reinterpret_cast<const uint32_t*>(x_f16 + static_cast<size_t>(m) * K + k_base);
            half2 acc0, acc1;
            if (fast_cp16) {
                const uint4 x_lo = reinterpret_cast<const uint4*>(xp)[0];
                const uint4 x_hi = reinterpret_cast<const uint4*>(xp)[1];
                acc0 = __hmul2(wl0, u32_as_h2(x_lo.x));
                acc1 = __hmul2(wl1, u32_as_h2(x_lo.y));
                acc0 = __hfma2(wl2, u32_as_h2(x_lo.z), acc0);
                acc1 = __hfma2(wl3, u32_as_h2(x_lo.w), acc1);
                acc0 = __hfma2(wh0, u32_as_h2(x_hi.x), acc0);
                acc1 = __hfma2(wh1, u32_as_h2(x_hi.y), acc1);
                acc0 = __hfma2(wh2, u32_as_h2(x_hi.z), acc0);
                acc1 = __hfma2(wh3, u32_as_h2(x_hi.w), acc1);
            } else {
                acc0 = __hmul2(wl0, u32_as_h2(__ldg(xp + 0)));
                acc1 = __hmul2(wl1, u32_as_h2(__ldg(xp + 1)));
                acc0 = __hfma2(wl2, u32_as_h2(__ldg(xp + 2)), acc0);
                acc1 = __hfma2(wl3, u32_as_h2(__ldg(xp + 3)), acc1);
                acc0 = __hfma2(wh0, u32_as_h2(__ldg(xp + 4)), acc0);
                acc1 = __hfma2(wh1, u32_as_h2(__ldg(xp + 5)), acc1);
                acc0 = __hfma2(wh2, u32_as_h2(__ldg(xp + 6)), acc0);
                acc1 = __hfma2(wh3, u32_as_h2(__ldg(xp + 7)), acc1);
            }
            const float2 f0 = __half22float2(acc0), f1 = __half22float2(acc1);
            sum[m] += d_f * ((f0.x + f0.y) + (f1.x + f1.y));
        }
    };

    if (fast_cp16) {
        __shared__ __align__(16) uint4 smem_w[WARPS_PER_CTA][2][19];
        const int n_ch = K >> 9;
        if (lane < 18) cp_async_cg_16(smem_u32(&smem_w[warp][0][lane]), reinterpret_cast<const uint4*>(w_row) + lane);
        cp_async_commit();
        for (int ch = 0; ch < n_ch; ++ch) {
            const int cur = ch & 1, nxt = cur ^ 1;
            if (ch + 1 < n_ch) {
                if (lane < 18) {
                    cp_async_cg_16(smem_u32(&smem_w[warp][nxt][lane]),
                                   reinterpret_cast<const uint4*>(w_row + (ch + 1) * 8) + lane);
                }
                cp_async_commit();
                cp_async_wait<1>();
            } else {
                cp_async_wait<0>();
            }
            __syncwarp();
            const block_nvfp4_ada* blk = reinterpret_cast<const block_nvfp4_ada*>(smem_w[warp][cur]) + (lane >> 2);
            const int sub = lane & 3;
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk->qs + 8 * sub);
            accum_subblock(ue4m3_byte_to_f32(blk->d[sub]), q32[0], q32[1], (ch << 9) + (lane << 4));
            __syncwarp();
        }
    } else {
        for (int sb = lane; sb < (K >> 4); sb += 32) {
            const block_nvfp4_ada* blk = w_row + (sb >> 2);
            const int sub = sb & 3;
            const uint32_t* q32 = reinterpret_cast<const uint32_t*>(blk->qs + 8 * sub);
            accum_subblock(ue4m3_byte_to_f32(blk->d[sub]), __ldg(q32), __ldg(q32 + 1), sb << 4);
        }
    }

#pragma unroll
    for (int m = 0; m < TM; ++m) {
        const float v = warp_sum_f32(sum[m]);
        if (lane == 0) y[static_cast<size_t>(m) * N + row] = v * (back[m] * w_scale);
    }
#else
    (void) w; (void) x_f16; (void) back; (void) y; (void) N; (void) K; (void) w_scale;
#endif
}

template <int CTA_N, int CTA_M, int WARPS_N, int WARPS_M, int STAGES>
__global__ void __launch_bounds__(WARPS_N * WARPS_M * 32, 2)
ada_dense_tc_kernel(const block_nvfp4_ada* __restrict__ w, const __half* __restrict__ x_f16,
                    const float* __restrict__ back, float* __restrict__ y, int M, int N, int K, int kb_per_split,
                    float w_scale) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int THREADS = WARPS_N * WARPS_M * 32;
    constexpr int kOutStride = CTA_N + 4;
    constexpr int kSmemBytes = STAGES * (CTA_N * kWStride40 + CTA_M * kX16Stride144);
    __shared__ __align__(16) uint8_t smem[kSmemBytes];

    const int r0 = static_cast<int>(blockIdx.x) * CTA_N, t0 = static_cast<int>(blockIdx.y) * CTA_M;
    if (r0 >= N || t0 >= M) return;
    const int n_kblks = K >> 6;
    const int kb_start = static_cast<int>(blockIdx.z) * kb_per_split;
    const int kb_end = min(kb_start + kb_per_split, n_kblks);
    if (kb_start >= kb_end) return;

    ada_nvfp4_tc_tile_to_smem<CTA_N, CTA_M, WARPS_N, WARPS_M, STAGES, false>(
        smem, w, N, n_kblks, kb_start, kb_end, x_f16, K, nullptr, r0, t0, M);

    const float* out = reinterpret_cast<const float*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int cols = min(CTA_N, N - r0);
    const bool use_atomic = (gridDim.z > 1);
    const bool full_vec4 = (!use_atomic && cols == CTA_N && CTA_N == 128 &&
                            ((reinterpret_cast<uintptr_t>(y) & 15u) == 0u) && ((N & 3) == 0));

    for (int tok = warp; tok < CTA_M && t0 + tok < M; tok += THREADS / 32) {
        const int r = t0 + tok;
        const float sc = back[r] * (kWeightInvPreScale * w_scale);
        float* d = y + static_cast<size_t>(r) * N + r0;
        const float* o = out + tok * kOutStride;
        if (full_vec4) {
            const float4 v = reinterpret_cast<const float4*>(o)[lane];
            reinterpret_cast<float4*>(d)[lane] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
        } else {
            for (int c = lane; c < cols; c += 32) {
                if (use_atomic) atomicAdd(d + c, o[c] * sc);
                else d[c] = o[c] * sc;
            }
        }
    }
#else
    (void) w; (void) x_f16; (void) back; (void) y; (void) M; (void) N; (void) K; (void) kb_per_split; (void) w_scale;
#endif
}

// ============================================================================
// 5. Grouped & Flattened MoE Prefill Kernels (Mmq Contract)
// ============================================================================

struct AdaMoEArgs {
    const uint8_t* w;
    const int64_t* at;
    size_t stride;
    int w_rows;
    int k_cols;
    const __half* x_f16;
    const float* back;
    const int32_t* bounds;
    const int32_t* ids;      // output row map (mul) or row_tok (scatter)
    const float* row_w;      // scatter weight (scatter only)
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    int total_rows;
    float* dst;
    int64_t ld_dst;
    bool vec4;
};

struct AdaSwigluFlatArgs {
    const uint8_t* w;
    const int64_t* at;
    int n_ff;
    int k_cols;
    const __half* x_f16;
    const float* back;
    const int32_t* bounds;
    const int32_t* from;
    const uint32_t* tiles;
    const int32_t* num_tiles;
    float* dst;
    int64_t ld_dst;
    float limit;
    float g_scale;
    float u_scale;
    const float* g_scales;
    const float* u_scales;
    bool vec2;
};

template <bool FLAT, bool SCATTER>
__global__ void __launch_bounds__(256, 2)
ada_moe_tc_kernel(const AdaMoEArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kOutStride = kMoECtaN + 4;
    __shared__ __align__(16) uint8_t smem[kMoESmem];
    int e, b0, b1, t0;
    if constexpr (FLAT) {
        const int tile_idx = static_cast<int>(blockIdx.y);
        if (tile_idx >= *a.num_tiles) return;
        const uint32_t td = a.tiles[tile_idx];
        e = static_cast<int>(td >> 16);
        b0 = a.bounds[e];
        b1 = a.bounds[e + 1];
        t0 = b0 + static_cast<int>(td & 0xFFFFu) * kMoECtaM;
    } else {
        e = static_cast<int>(blockIdx.z);
        b0 = a.bounds ? a.bounds[e] : 0;
        b1 = a.bounds ? a.bounds[e + 1] : a.total_rows;
        t0 = b0 + static_cast<int>(blockIdx.y) * kMoECtaM;
    }
    if (t0 >= b1) return;
    const int r0 = static_cast<int>(blockIdx.x) * kMoECtaN;
    if (r0 >= a.w_rows) return;

    const block_nvfp4_ada* w = reinterpret_cast<const block_nvfp4_ada*>(
        a.at ? (a.w + a.at[e]) : (a.w + static_cast<size_t>(e) * a.stride));
    ada_nvfp4_tc_tile_to_smem<kMoECtaN, kMoECtaM, 4, 2, kMoEStages, false>(
        smem, w, a.w_rows, a.k_cols >> 6, 0, a.k_cols >> 6, a.x_f16, a.k_cols, a.from, r0, t0, b1);

    const float* out = reinterpret_cast<const float*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const int cols = min(kMoECtaN, a.w_rows - r0);
    for (int tok = warp; tok < kMoECtaM && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float b_sc = a.back[a.from ? a.from[r] : r];
        const float* o = out + tok * kOutStride;
        if constexpr (SCATTER) {
            const float sc = b_sc * (kWeightInvPreScale * a.row_w[r]);
            float* d = a.dst + static_cast<int64_t>(a.ids[r]) * a.ld_dst + r0;
            for (int c = lane; c < cols; c += 32) atomicAdd(d + c, o[c] * sc);
        } else {
            const float sc = b_sc * kWeightInvPreScale;
            float* d = a.dst + static_cast<int64_t>(a.ids ? a.ids[r] : r) * a.ld_dst + r0;
            if (a.vec4 && cols == kMoECtaN) {
                const float4 v = reinterpret_cast<const float4*>(o)[lane];
                reinterpret_cast<float4*>(d)[lane] = make_float4(v.x * sc, v.y * sc, v.z * sc, v.w * sc);
            } else {
                for (int c = lane; c < cols; c += 32) d[c] = o[c] * sc;
            }
        }
    }
#else
    (void) a;
#endif
}

__global__ void __launch_bounds__(256, 2)
ada_mul_flat_swiglu_kernel(const AdaSwigluFlatArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kOutStride = kMoECtaN + 4;
    __shared__ __align__(16) uint8_t smem[kMoESmem];
    const int tile_idx = static_cast<int>(blockIdx.y);
    if (tile_idx >= *a.num_tiles) return;
    const uint32_t td = a.tiles[tile_idx];
    const int e = static_cast<int>(td >> 16);
    const int b0 = a.bounds[e], b1 = a.bounds[e + 1];
    const int t0 = b0 + static_cast<int>(td & 0xFFFFu) * kMoECtaM;
    if (t0 >= b1) return;
    const int r0 = static_cast<int>(blockIdx.x) * 64;
    const block_nvfp4_ada* w = reinterpret_cast<const block_nvfp4_ada*>(a.w + a.at[e]);
    ada_nvfp4_tc_tile_to_smem<kMoECtaN, kMoECtaM, 4, 2, kMoEStages, true>(
        smem, w, 2 * a.n_ff, a.k_cols >> 6, 0, a.k_cols >> 6, a.x_f16, a.k_cols, a.from, r0, t0, b1, a.n_ff);

    const float* out = reinterpret_cast<const float*>(smem);
    const int tid = static_cast<int>(threadIdx.x), warp = tid >> 5, lane = tid & 31;
    const float g_sc = a.g_scales ? a.g_scales[e] : a.g_scale;
    const float u_sc = a.u_scales ? a.u_scales[e] : a.u_scale;
    for (int tok = warp; tok < kMoECtaM && t0 + tok < b1; tok += 8) {
        const int r = t0 + tok;
        const float sc = a.back[a.from ? a.from[r] : r] * kWeightInvPreScale;
        const float* o = out + tok * kOutStride;
        const float2 gv = reinterpret_cast<const float2*>(o)[lane];
        const float2 uv = reinterpret_cast<const float2*>(o + 64)[lane];
        const float h0 = swiglu_elem_ada(gv.x * sc, uv.x * sc, g_sc, u_sc, a.limit);
        const float h1 = swiglu_elem_ada(gv.y * sc, uv.y * sc, g_sc, u_sc, a.limit);
        float* d = a.dst + static_cast<int64_t>(r) * a.ld_dst + r0;
        if (a.vec2) {
            reinterpret_cast<float2*>(d)[lane] = make_float2(h0, h1);
        } else {
            d[2 * lane] = h0;
            d[2 * lane + 1] = h1;
        }
    }
#else
    (void) a;
#endif
}

// ============================================================================
// 6. Scratch & Split-K Helpers
// ============================================================================

uint8_t* acquire_dense_scratch_locked(int dev, cudaStream_t cs, size_t need_bytes, bool capturing) noexcept {
    if (dev < 0 || dev >= kMaxDevs || need_bytes == 0u) return nullptr;
    auto& slots = g_scratch[dev];
    DenseStreamScratch* found = nullptr;
    for (auto& st : slots) {
        if (st.key_stream == cs) { found = &st; break; }
    }
    if (found && found->xq_bytes >= need_bytes && found->xq != nullptr) return found->xq;
    if (capturing || (!found && slots.size() >= kMaxStreamScratch)) return nullptr;

    const size_t alloc_bytes =
        (found && found->xq_bytes <= SIZE_MAX / 2) ? std::max(need_bytes, found->xq_bytes * 2u) : need_bytes;
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    uint8_t* p = nullptr;
    if (cudaMalloc(&p, alloc_bytes) != cudaSuccess) {
        if (!pending) (void) cudaGetLastError();
        return nullptr;
    }
    try {
        if (!found) {
            slots.push_back(DenseStreamScratch{cs, p, alloc_bytes, {}});
        } else {
            if (found->xq) found->retired.push_back(found->xq);
            found->xq = p;
            found->xq_bytes = alloc_bytes;
        }
    } catch (...) {
        (void) cudaFree(p);
        if (!pending) (void) cudaGetLastError();
        return nullptr;
    }
    return p;
}

int choose_dense_split_k(int base_ctas, int k_cols, int num_sms) noexcept {
    if (num_sms <= 0 || base_ctas <= 0 || base_ctas >= num_sms) return 1;
    const int max_sk = (k_cols >> 6) / 2;
    if (max_sk <= 1) return 1;
    const int capped = std::min((num_sms + base_ctas - 1) / base_ctas, max_sk);
    int p2 = 1;
    while (p2 * 2 <= capped) p2 *= 2;
    return p2;
}

template <bool FLAT, bool SCATTER>
bool launch_moe_tc(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, size_t stride, int n,
                   const void* xq, const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles,
                   int max_tiles, const int32_t* ids, const float* row_w, int64_t total_rows, int64_t max_rows,
                   float* dst, int64_t ld_dst, void* stream, const int32_t* from) {
    if (!w || !xq || !dst || w_cols < kBlock || (w_cols % kBlock) != 0 || w_cols > INT_MAX || w_rows > INT_MAX ||
        (w_rows > 0 && ld_dst < w_rows) || ((reinterpret_cast<uintptr_t>(w) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u)) {
        return false;
    }
    if constexpr (SCATTER) {
        if (!ids || !row_w) return false;
    }
    if constexpr (FLAT) {
        if (!at || !bounds || !tiles || !num_tiles || max_tiles < 0 || max_tiles > 65535) return false;
        if (max_tiles == 0 || total_rows <= 0 || w_rows <= 0) return true;
    } else {
        if (n <= 0 || total_rows <= 0 || max_rows <= 0 || w_rows <= 0) return true;
        if (n > 1 && !bounds) return false;
        if (!at && n > 1 && (stride & 3u) != 0u) return false;
    }
    AdaMoEArgs a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.stride = stride;
    a.w_rows = static_cast<int>(w_rows);
    a.k_cols = static_cast<int>(w_cols);
    a.x_f16 = static_cast<const __half*>(xq);
    a.back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(xq) + halves_bytes(total_rows, w_cols));
    a.bounds = bounds;
    a.ids = ids;
    a.row_w = row_w;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.total_rows = static_cast<int>(total_rows);
    a.dst = dst;
    a.ld_dst = ld_dst;
    a.vec4 = ((reinterpret_cast<uintptr_t>(dst) & 15u) == 0u) && ((ld_dst & 3) == 0);
    const dim3 grid = FLAT ? dim3(static_cast<unsigned>((w_rows + kMoECtaN - 1) / kMoECtaN),
                                  static_cast<unsigned>(max_tiles), 1)
                           : dim3(static_cast<unsigned>((w_rows + kMoECtaN - 1) / kMoECtaN),
                                  static_cast<unsigned>((max_rows + kMoECtaM - 1) / kMoECtaM),
                                  static_cast<unsigned>(n));
    ada_moe_tc_kernel<FLAT, SCATTER><<<grid, 256, 0, to_stream(stream)>>>(a);
    return launch_ok();
}

}  // namespace

// ============================================================================
// 7. Public API
// ============================================================================

bool device_supported(int device) noexcept {
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int dev = device;
    if (dev < 0 && cudaGetDevice(&dev) != cudaSuccess) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= kMaxDevs) return false;
    int state = g_dev_supported[dev].load(std::memory_order_acquire);
    if (state != 0) return state == 2;

    std::lock_guard<std::mutex> lk(g_probe_mu);
    state = g_dev_supported[dev].load(std::memory_order_acquire);
    if (state != 0) return state == 2;

    int major = 0, minor = 0, sms = 0;
    const bool attrs_ok =
        cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, dev) == cudaSuccess &&
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev) == cudaSuccess;
    if (!attrs_ok) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }

    bool ok = (major == 8 && minor == 9);
    if (ok) {
        auto check_ptx80 = [](const void* fn) noexcept {
            cudaFuncAttributes fa{};
            return cudaFuncGetAttributes(&fa, fn) == cudaSuccess && fa.ptxVersion >= 80;
        };
        ok = check_ptx80(reinterpret_cast<const void*>(ada_quantize_f32_kernel)) &&
             check_ptx80(reinterpret_cast<const void*>(ada_mul_flat_swiglu_kernel)) &&
             check_ptx80(reinterpret_cast<const void*>(ada_dense_tc_kernel<128, 64, 4, 2, 3>)) &&
             nvfp4_ada_v2::check_ptx80();
    }
    if (!pending) (void) cudaGetLastError();
    g_dev_sms[dev].store(sms > 0 ? sms : 1, std::memory_order_release);
    g_dev_supported[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

bool active_for_flags(bool tier_gpu_group, bool tier_nvfp4_fast) noexcept {
    const int ov = g_override.load(std::memory_order_acquire);
    const bool dev_ok = device_supported();
#if defined(STRATA_POLY_X2)
    const bool x2_ok = dev_ok && nvfp4_x2_built();
#else
    const bool x2_ok = false;
#endif
    struct Flags {
        bool nvfp4_gpu_group;
        bool nvfp4_fast;
    };
    const Flags flags{tier_gpu_group, tier_nvfp4_fast};
    return resolve_active(ov, env::env_nonempty_str("STRATA_PREFILL_NVFP4"),
                          env::env_nonempty_str("STRATA_POLY_NVFP4_FAST"), cuda_detail::cuda_autotune_enabled(),
                          dev_ok, x2_ok, flags);
}

bool active() noexcept {
    return active_for_flags(STRATA_CUDA_TIER_BOOL("nvfp4_gpu_group"),
                            STRATA_CUDA_TIER_BOOL_DEFAULT("nvfp4_fast", true));
}

void set_override(int mode) noexcept { g_override.store(mode, std::memory_order_release); }

void release_scratch(void* stream) noexcept {
    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int orig_dev = -1;
    const bool have_orig = (cudaGetDevice(&orig_dev) == cudaSuccess);
    auto free_slot = [](const DenseStreamScratch& s) noexcept {
        for (void* p : s.retired) { if (p) (void) cudaFree(p); }
        if (s.xq) (void) cudaFree(s.xq);
    };

    if (stream != nullptr) {
        const cudaStream_t key_s = to_stream(stream);
        for (int dev = 0; dev < kMaxDevs; ++dev) {
            DenseStreamScratch removed{};
            bool found = false;
            try {
                std::lock_guard<std::mutex> lk(g_scratch_mu);
                auto& slots = g_scratch[dev];
                for (auto it = slots.begin(); it != slots.end(); ++it) {
                    if (it->key_stream == key_s) {
                        removed = std::move(*it);
                        slots.erase(it);
                        found = true;
                        break;
                    }
                }
            } catch (...) { continue; }
            if (found && cudaSetDevice(dev) == cudaSuccess) {
                (void) cudaStreamSynchronize(key_s);
                free_slot(removed);
            }
        }
    } else {
        for (int dev = 0; dev < kMaxDevs; ++dev) {
            std::vector<DenseStreamScratch> removed;
            try {
                std::lock_guard<std::mutex> lk(g_scratch_mu);
                if (!g_scratch[dev].empty()) removed.swap(g_scratch[dev]);
            } catch (...) { continue; }
            if (!removed.empty() && cudaSetDevice(dev) == cudaSuccess) {
                (void) cudaDeviceSynchronize();
                for (const auto& s : removed) free_slot(s);
            }
        }
    }
    if (have_orig && orig_dev >= 0) (void) cudaSetDevice(orig_dev);
    if (!pending) (void) cudaGetLastError();
}

bool quantize_f32_slice(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t pack_rows,
                        int64_t row_offset, int64_t total_rows, void* stream) {
    if (pack_rows <= 0) return true;
    if (!x || !xq || cols < kBlock || (cols % kBlock) != 0 || cols > INT_MAX || ld < cols ||
        row_offset < 0 || total_rows <= 0 || row_offset > total_rows - pack_rows ||
        ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u)) {
        return false;
    }
    float* back = reinterpret_cast<float*>(static_cast<uint8_t*>(xq) + halves_bytes(total_rows, cols));
    ada_quantize_f32_kernel<<<rows_grid_2d(pack_rows), 128, 0, to_stream(stream)>>>(
        x, ids, xq, back, static_cast<int>(cols), ld, pack_rows, row_offset);
    return launch_ok();
}

bool quantize_f32(const float* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t rows, void* stream) {
    return quantize_f32_slice(x, ids, xq, cols, ld, rows, 0, rows, stream);
}

bool quantize_bf16_slice(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t pack_rows,
                         int64_t row_offset, int64_t total_rows, void* stream) {
    if (pack_rows == 0) return true;
    if (pack_rows < 0 || !x || !xq || cols < kBlock || (cols % kBlock) != 0 || cols > INT_MAX || ld < cols ||
        row_offset < 0 || total_rows <= 0 || row_offset > total_rows - pack_rows ||
        ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u)) {
        return false;
    }
    if (pack_rows > static_cast<int64_t>(32768) * 65535) return false;
    const size_t total_u = static_cast<size_t>(total_rows);
    const size_t cols_u = static_cast<size_t>(cols);
    if (total_u > (std::numeric_limits<size_t>::max() - 3u) / (cols_u * 2u)) return false;
    float* back = reinterpret_cast<float*>(static_cast<uint8_t*>(xq) + halves_bytes(total_rows, cols));
    ada_quantize_bf16_kernel<<<rows_grid_2d(pack_rows), 128, 0, to_stream(stream)>>>(
        x, ids, xq, back, static_cast<int>(cols), ld, pack_rows, row_offset);
    return launch_ok();
}

bool quantize_bf16(const uint16_t* x, const int32_t* ids, void* xq, int64_t cols, int64_t ld, int64_t rows,
                   void* stream) {
    if (rows <= 0) return true;
    if (!x || !xq || cols < kBlock || (cols % kBlock) != 0 || cols > INT_MAX || ld < cols || (ld & 7) != 0 ||
        ((reinterpret_cast<uintptr_t>(x) & 15u) != 0u) || ((reinterpret_cast<uintptr_t>(xq) & 15u) != 0u)) {
        return false;
    }
    return quantize_bf16_slice(x, ids, xq, cols, ld, rows, 0, rows, stream);
}

bool swiglu_quantize(const float* gu, void* xq, int n_ff, int64_t rows, float limit, float g_scale, float u_scale,
                     const int32_t* ex_ids, const float* g_scales, const float* u_scales, void* stream) {
    if (rows <= 0) return true;
    if (!gu || !xq || n_ff < kBlock || (n_ff % kBlock) != 0 ||
        ((reinterpret_cast<uintptr_t>(gu) & 15u) != 0u) || ((reinterpret_cast<uintptr_t>(xq) & 7u) != 0u) ||
        ((g_scales || u_scales) && !ex_ids)) {
        return false;
    }
    float* back = reinterpret_cast<float*>(static_cast<uint8_t*>(xq) + halves_bytes(rows, n_ff));
    const dim3 grid = rows_grid_2d(rows);
    const cudaStream_t cs = to_stream(stream);
    if (n_ff <= 512) {
        ada_swiglu_quantize_kernel<1><<<grid, 128, 0, cs>>>(
            gu, xq, back, n_ff, rows, limit, g_scale, u_scale, ex_ids, g_scales, u_scales);
    } else if (n_ff <= 1024) {
        ada_swiglu_quantize_kernel<2><<<grid, 128, 0, cs>>>(
            gu, xq, back, n_ff, rows, limit, g_scale, u_scale, ex_ids, g_scales, u_scales);
    } else {
        ada_swiglu_quantize_kernel<0><<<grid, 128, 0, cs>>>(
            gu, xq, back, n_ff, rows, limit, g_scale, u_scale, ex_ids, g_scales, u_scales);
    }
    return launch_ok();
}

bool dense_gemm_f16(const void* w_nvfp4, float w_scale, const void* x_xq_packed, float* y_f32, int M, int N, int K,
                    void* stream) {
    if (M <= 0 || N <= 0) return true;
    if (!w_nvfp4 || !x_xq_packed || !y_f32 || K < kBlock || (K % kBlock) != 0 ||
        ((reinterpret_cast<uintptr_t>(w_nvfp4) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(x_xq_packed) & 3u) != 0u) || !device_supported()) {
        return false;
    }
    const auto* w = static_cast<const block_nvfp4_ada*>(w_nvfp4);
    const auto* x_f16 = static_cast<const __half*>(x_xq_packed);
    const auto* back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(x_xq_packed) + halves_bytes(M, K));
    const cudaStream_t cs = to_stream(stream);

    if (M <= 4) {
        constexpr int kWpc = 4;
        const unsigned gx = static_cast<unsigned>((N + kWpc - 1) / kWpc);
        if (M == 1) ada_dense_gemv_kernel<1, kWpc><<<gx, kWpc * 32, 0, cs>>>(w, x_f16, back, y_f32, N, K, w_scale);
        else if (M == 2) ada_dense_gemv_kernel<2, kWpc><<<gx, kWpc * 32, 0, cs>>>(w, x_f16, back, y_f32, N, K, w_scale);
        else if (M == 3) ada_dense_gemv_kernel<3, kWpc><<<gx, kWpc * 32, 0, cs>>>(w, x_f16, back, y_f32, N, K, w_scale);
        else ada_dense_gemv_kernel<4, kWpc><<<gx, kWpc * 32, 0, cs>>>(w, x_f16, back, y_f32, N, K, w_scale);
        return launch_ok();
    }

    int dev = 0;
    const int num_sms = (cudaGetDevice(&dev) == cudaSuccess && dev >= 0 && dev < kMaxDevs)
                            ? g_dev_sms[dev].load(std::memory_order_acquire)
                            : 114;

    auto launch_tc = [&](auto cn_tag, auto cm_tag, auto wn_tag, auto wm_tag) -> bool {
        constexpr int CN = decltype(cn_tag)::value, CM = decltype(cm_tag)::value;
        constexpr int WN = decltype(wn_tag)::value, WM = decltype(wm_tag)::value;
        const int gx = (N + CN - 1) / CN, gy = (M + CM - 1) / CM;
        const int sk = choose_dense_split_k(gx * gy, K, num_sms);
        const int kb_per_split = ((K >> 6) + sk - 1) / sk;
        if (sk > 1 && cudaMemsetAsync(y_f32, 0, static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float), cs) !=
                          cudaSuccess) {
            return false;
        }
        ada_dense_tc_kernel<CN, CM, WN, WM, 3><<<dim3(gx, gy, sk), WN * WM * 32, 0, cs>>>(
            w, x_f16, back, y_f32, M, N, K, kb_per_split, w_scale);
        return launch_ok();
    };

    if (M <= 16) {
        return launch_tc(std::integral_constant<int, 64>{}, std::integral_constant<int, 16>{},
                         std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    }
    if (M <= 64 && N <= 2048) {
        return launch_tc(std::integral_constant<int, 64>{}, std::integral_constant<int, 32>{},
                         std::integral_constant<int, 4>{}, std::integral_constant<int, 1>{});
    }
    return launch_tc(std::integral_constant<int, 128>{}, std::integral_constant<int, 64>{},
                     std::integral_constant<int, 4>{}, std::integral_constant<int, 2>{});
}

bool dense_gemm_f32(const void* w_nvfp4, float w_scale, const float* x_f32, float* y_f32, int M, int N, int K,
                    void* stream, void* xq_scratch, size_t xq_scratch_bytes) {
    if (M <= 0 || N <= 0) return true;
    if (!w_nvfp4 || !x_f32 || !y_f32 || K < kBlock || (K % kBlock) != 0 ||
        ((reinterpret_cast<uintptr_t>(w_nvfp4) & 3u) != 0u) || !device_supported()) {
        return false;
    }

    const size_t need = dense_xq_bytes(M, K);
    if (xq_scratch != nullptr) {
        if (xq_scratch_bytes < need || ((reinterpret_cast<uintptr_t>(xq_scratch) & 15u) != 0u)) return false;
        if (!quantize_f32(x_f32, nullptr, xq_scratch, K, K, M, stream)) return false;
        return dense_gemm_f16(w_nvfp4, w_scale, xq_scratch, y_f32, M, N, K, stream);
    }

    const bool pending = cudaPeekAtLastError() != cudaSuccess;
    int dev = 0;
    const cudaStream_t cs = to_stream(stream);
    cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
    if (cudaGetDevice(&dev) != cudaSuccess || cudaStreamIsCapturing(cs, &cap_st) != cudaSuccess) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }
    std::lock_guard<std::mutex> lk(g_scratch_mu);
    void* xq = acquire_dense_scratch_locked(dev, cs, need, cap_st != cudaStreamCaptureStatusNone);
    if (!xq) return false;
    if (!quantize_f32(x_f32, nullptr, xq, K, K, M, stream)) return false;
    return dense_gemm_f16(w_nvfp4, w_scale, xq, y_f32, M, N, K, stream);
}

bool group_route(const int32_t* d_ids, const float* d_wts, const float* d_s_down, int n_expert, int n_used, int n_tok,
                 int32_t* d_bounds, int32_t* d_offsets, int32_t* d_tok, float* d_row_w, int32_t* d_ex,
                 uint32_t* d_tiles, int32_t* d_num_tiles, int max_tiles, void* stream) {
    if (n_expert < 1 || n_expert > 512 || n_used <= 0 || n_tok < 0 || max_tiles < 0 || max_tiles > 65535 ||
        !d_bounds || !d_num_tiles) {
        return false;
    }
    const int64_t rr64 = static_cast<int64_t>(n_tok) * static_cast<int64_t>(n_used);
    if (rr64 > static_cast<int64_t>(INT_MAX) - 255) return false;
    const cudaStream_t cs = to_stream(stream);
    if (n_tok == 0) {
        return cudaMemsetAsync(d_bounds, 0, static_cast<size_t>(n_expert + 1) * sizeof(int32_t), cs) == cudaSuccess &&
               cudaMemsetAsync(d_num_tiles, 0, sizeof(int32_t), cs) == cudaSuccess;
    }
    if (!d_ids || !d_wts || !d_offsets || !d_tok || !d_row_w || !d_tiles || max_tiles <= 0) return false;
    const int rr = static_cast<int>(rr64);
    ada_group_count_plan_kernel<<<1, 256, 0, cs>>>(
        d_ids, n_expert, rr, d_bounds, d_offsets, d_tiles, d_num_tiles, max_tiles);
    if (!launch_ok()) return false;
    ada_group_scatter_kernel<<<static_cast<unsigned>((rr + 255) / 256), 256, 0, cs>>>(
        d_ids, d_wts, d_s_down, n_expert, n_used, rr, d_offsets, d_tok, d_row_w, d_ex);
    return launch_ok();
}

bool mul(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq, const int32_t* bounds,
         const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst, int64_t ld_dst, void* stream,
         const int32_t* from) {
    if (nvfp4_ada_v2_grouped_eligible(w, nullptr, stride, w_rows, w_cols, n, xq, bounds, ids, nullptr, max_rows, dst,
                                      ld_dst, /*at_aligned16=*/false, /*scatter=*/false)) {
        return nvfp4_ada_v2::mul_v2(w, w_rows, w_cols, stride, n, xq, bounds, ids, total_rows, max_rows, dst, ld_dst,
                                    stream, from);
    }
    return launch_moe_tc<false, false>(w, nullptr, w_rows, w_cols, stride, n, xq, bounds, nullptr, nullptr, 0, ids,
                                       nullptr, total_rows, max_rows, dst, ld_dst, stream, from);
}

bool mul_at(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
            const int32_t* bounds, const int32_t* ids, int64_t total_rows, int64_t max_rows, float* dst,
            int64_t ld_dst, void* stream, const int32_t* from, bool at_aligned16) {
    if (!at && n > 0) return false;
    if (at && nvfp4_ada_v2_grouped_eligible(w, at, 0, w_rows, w_cols, n, xq, bounds, ids, nullptr, max_rows, dst,
                                            ld_dst, at_aligned16, /*scatter=*/false)) {
        return nvfp4_ada_v2::mul_at_v2(w, at, w_rows, w_cols, n, xq, bounds, ids, total_rows, max_rows, dst, ld_dst,
                                       stream, from);
    }
    return launch_moe_tc<false, false>(w, at, w_rows, w_cols, 0, n, xq, bounds, nullptr, nullptr, 0, ids, nullptr,
                                       total_rows, max_rows, dst, ld_dst, stream, from);
}

bool mul_scatter(const void* w, int64_t w_rows, int64_t w_cols, size_t stride, int n, const void* xq,
                 const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                 int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from) {
    if (nvfp4_ada_v2_grouped_eligible(w, nullptr, stride, w_rows, w_cols, n, xq, bounds, row_tok, row_w, max_rows, dst,
                                      ld_dst, /*at_aligned16=*/false, /*scatter=*/true)) {
        return nvfp4_ada_v2::mul_scatter_v2(w, w_rows, w_cols, stride, n, xq, bounds, row_tok, row_w, total_rows,
                                            max_rows, dst, ld_dst, stream, from);
    }
    return launch_moe_tc<false, true>(w, nullptr, w_rows, w_cols, stride, n, xq, bounds, nullptr, nullptr, 0, row_tok,
                                      row_w, total_rows, max_rows, dst, ld_dst, stream, from);
}

bool mul_at_scatter(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, int n, const void* xq,
                    const int32_t* bounds, const int32_t* row_tok, const float* row_w, int64_t total_rows,
                    int64_t max_rows, float* dst, int64_t ld_dst, void* stream, const int32_t* from,
                    bool at_aligned16) {
    if (!at && n > 0) return false;
    if (at && nvfp4_ada_v2_grouped_eligible(w, at, 0, w_rows, w_cols, n, xq, bounds, row_tok, row_w, max_rows, dst,
                                            ld_dst, at_aligned16, /*scatter=*/true)) {
        return nvfp4_ada_v2::mul_at_scatter_v2(w, at, w_rows, w_cols, n, xq, bounds, row_tok, row_w, total_rows,
                                               max_rows, dst, ld_dst, stream, from);
    }
    return launch_moe_tc<false, true>(w, at, w_rows, w_cols, 0, n, xq, bounds, nullptr, nullptr, 0, row_tok, row_w,
                                      total_rows, max_rows, dst, ld_dst, stream, from);
}

bool mul_at_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                 const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                 const int32_t* ids, int64_t total_rows, float* dst, int64_t ld_dst, void* stream,
                 const int32_t* from, bool at_aligned16) {
    if (nvfp4_ada_v2_eligible(w_cols, reinterpret_cast<uintptr_t>(w), reinterpret_cast<uintptr_t>(xq), at_aligned16)) {
        return nvfp4_ada_v2::mul_at_flat_v2(w, at, w_rows, w_cols, xq, bounds, tiles, num_tiles, max_tiles, ids,
                                            total_rows, dst, ld_dst, stream, from);
    }
    return launch_moe_tc<true, false>(w, at, w_rows, w_cols, 0, 0, xq, bounds, tiles, num_tiles, max_tiles, ids,
                                      nullptr, total_rows, 0, dst, ld_dst, stream, from);
}

bool mul_at_flat_swiglu(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                        const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                        int64_t total_rows, float* dst, int64_t ld_dst, float limit, float g_scale, float u_scale,
                        const float* g_scales, const float* u_scales, void* stream, const int32_t* from,
                        bool at_aligned16) {
    if (nvfp4_ada_v2_eligible(w_cols, reinterpret_cast<uintptr_t>(w), reinterpret_cast<uintptr_t>(xq), at_aligned16)) {
        return nvfp4_ada_v2::mul_at_flat_swiglu_v2(w, at, n_ff, w_cols, xq, bounds, tiles, num_tiles, max_tiles,
                                                   total_rows, dst, ld_dst, limit, g_scale, u_scale, g_scales, u_scales,
                                                   stream, from);
    }
    if (!w || !at || !xq || !bounds || !tiles || !num_tiles || !dst || n_ff <= 0 || (n_ff % 64) != 0 ||
        w_cols < kBlock || (w_cols % kBlock) != 0 || w_cols > INT_MAX || n_ff > INT_MAX / 2 || ld_dst < n_ff ||
        max_tiles < 0 || max_tiles > 65535 || ((reinterpret_cast<uintptr_t>(w) & 3u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(xq) & 3u) != 0u)) {
        return false;
    }
    if (max_tiles == 0 || total_rows <= 0) return true;
    AdaSwigluFlatArgs a{};
    a.w = static_cast<const uint8_t*>(w);
    a.at = at;
    a.n_ff = static_cast<int>(n_ff);
    a.k_cols = static_cast<int>(w_cols);
    a.x_f16 = static_cast<const __half*>(xq);
    a.back = reinterpret_cast<const float*>(static_cast<const uint8_t*>(xq) + halves_bytes(total_rows, w_cols));
    a.bounds = bounds;
    a.from = from;
    a.tiles = tiles;
    a.num_tiles = num_tiles;
    a.dst = dst;
    a.ld_dst = ld_dst;
    a.limit = limit;
    a.g_scale = g_scale;
    a.u_scale = u_scale;
    a.g_scales = g_scales;
    a.u_scales = u_scales;
    a.vec2 = ((reinterpret_cast<uintptr_t>(dst) & 7u) == 0u) && ((ld_dst & 1) == 0);
    const dim3 grid(static_cast<unsigned>(n_ff / 64), static_cast<unsigned>(max_tiles), 1);
    ada_mul_flat_swiglu_kernel<<<grid, 256, 0, to_stream(stream)>>>(a);
    return launch_ok();
}

bool mul_at_scatter_flat(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* xq,
                         const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                         const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                         void* stream, const int32_t* from, bool at_aligned16) {
    if (nvfp4_ada_v2_eligible(w_cols, reinterpret_cast<uintptr_t>(w), reinterpret_cast<uintptr_t>(xq), at_aligned16)) {
        return nvfp4_ada_v2::mul_at_scatter_flat_v2(w, at, w_rows, w_cols, xq, bounds, tiles, num_tiles, max_tiles,
                                                    row_tok, row_w, total_rows, dst, ld_dst, stream, from);
    }
    return launch_moe_tc<true, true>(w, at, w_rows, w_cols, 0, 0, xq, bounds, tiles, num_tiles, max_tiles, row_tok,
                                     row_w, total_rows, 0, dst, ld_dst, stream, from);
}

bool mul_at_flat_swiglu_q64(const void* w, const int64_t* at, int64_t n_ff, int64_t w_cols, const void* xq,
                            const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                            int64_t total_rows, int64_t out_rows, void* hq_q64, float limit, float g_scale,
                            float u_scale, const float* g_scales, const float* u_scales, void* stream,
                            const int32_t* from, bool at_aligned16) {
    if (!at_aligned16) return false;
    return nvfp4_ada_v2::mul_at_flat_swiglu_q64_v2(w, at, n_ff, w_cols, xq, bounds, tiles, num_tiles, max_tiles,
                                                   total_rows, out_rows, hq_q64, limit, g_scale, u_scale, g_scales,
                                                   u_scales, stream, from);
}

bool mul_at_scatter_flat_q64(const void* w, const int64_t* at, int64_t w_rows, int64_t w_cols, const void* hq_q64,
                             const int32_t* bounds, const uint32_t* tiles, const int32_t* num_tiles, int max_tiles,
                             const int32_t* row_tok, const float* row_w, int64_t total_rows, float* dst, int64_t ld_dst,
                             void* stream, const int32_t* from, bool at_aligned16) {
    if (!at_aligned16) return false;
    return nvfp4_ada_v2::mul_at_scatter_flat_q64_v2(w, at, w_rows, w_cols, hq_q64, bounds, tiles, num_tiles, max_tiles,
                                                    row_tok, row_w, total_rows, dst, ld_dst, stream, from);
}

void preload_cubins_impl() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(ada_quantize_bf16_kernel));
}

}  // namespace strata::poly::nvfp4_ada

namespace strata::poly::qwen4_preload_detail {
void preload_mmq_nvfp4_ada_cubins() noexcept { nvfp4_ada::preload_cubins_impl(); }
}  // namespace strata::poly::qwen4_preload_detail

#endif  // !STRATA_POLY_NO_NVFP4_ADA_CUDA
