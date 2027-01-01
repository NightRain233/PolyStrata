// src/poly/prefill_i8_ws_tma_sm120.cu - Blackwell sm_120 (SM90+ TMA) warp-specialized
// 128x128 BK=128 Dense INT8 prefill GEMM (Per-Row / G128 / G256 INT32-accumulated IMMA)
// and weight/activation conversion helpers.
//
// All SM90+ TMA/mbarrier/bar.sync/IMMA device code is strictly guarded by
// `#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900` so SM89 builds emit zero UBLKCP
// and compile cleanly on CUDA 12.4+.
#include "cuda_tier_query.hpp"
#include "prefill_i8_ws_tma_sm120.hpp"
#include "prefill_q8_gemm.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#if defined(CUDART_VERSION) && CUDART_VERSION >= 12000
#include <cuda.h>
#define STRATA_WS_TMA_I8_HAVE_HDR 1
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <stdexcept>
#include <string>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 700
#define STRATA_WS_GRID_CONST
#else
#define STRATA_WS_GRID_CONST __grid_constant__
#endif

namespace strata::poly::prefill_q8 {
namespace {

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("prefill_i8_ws_tma: ") + what + ": " + cudaGetErrorString(e));
    }
}

inline size_t code_plane_bytes_aligned(int64_t rows, int64_t cols) noexcept {
    return (static_cast<size_t>(rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
}

__device__ __forceinline__ int8_t qclamp_i8(float v, float id) {
    if (isnan(v)) return 0;
    const float qf = fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rn(qf));
}

// ---- Weight conversion: read-only q8_planes -> grouped/per-row INT8 codes + zero-padded scales ----

__global__ void __launch_bounds__(256)
repack_w_per_row_kernel(const int8_t* __restrict__ src_codes, const uint16_t* __restrict__ src_scales_h,
                        int64_t n_out, int64_t n_in, int64_t sc_ld,
                        int8_t* __restrict__ dst_codes, float* __restrict__ dst_scales_f) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (r >= sc_ld) return;
    if (r >= n_out) {
        if (lane == 0) dst_scales_f[r] = 0.0f;
        return;
    }
    const int64_t nb32 = n_in >> 5;
    const int8_t* sc_row = src_codes + r * n_in;
    const uint16_t* sh_row = src_scales_h + r * nb32;
    int8_t* dc_row = dst_codes + r * n_in;

    float amax = 0.0f;
    for (int64_t b = 0; b < nb32; ++b) {
        const float d = __half2float(__ushort_as_half(sh_row[b]));
        const float v = static_cast<float>(sc_row[(b << 5) + lane]) * d;
        amax = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float out_d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float out_id = amax > 0.0f ? (127.0f / amax) : 0.0f;

    for (int64_t b = 0; b < nb32; ++b) {
        const float d = __half2float(__ushort_as_half(sh_row[b]));
        const float v = static_cast<float>(sc_row[(b << 5) + lane]) * d;
        dc_row[(b << 5) + lane] = qclamp_i8(v, out_id);
    }
    if (lane == 0) dst_scales_f[r] = out_d;
}

template <int GSIZE>
__global__ void __launch_bounds__(256)
repack_w_grp_kernel(const int8_t* __restrict__ src_codes, const uint16_t* __restrict__ src_scales_h,
                    int64_t n_out, int64_t n_in, int64_t sc_ld,
                    int8_t* __restrict__ dst_codes, uint16_t* __restrict__ dst_scales_h) {
    constexpr int B = GSIZE / 32;  // 4 for G128, 8 for G256
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t ng = n_in / GSIZE;
    const int64_t wg = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (wg >= sc_ld * ng) return;
    const int64_t r = wg / ng;
    const int64_t g = wg - r * ng;
    if (r >= n_out) {
        if (lane == 0) dst_scales_h[g * sc_ld + r] = 0u;
        return;
    }
    const int64_t nb32 = n_in >> 5;
    const int64_t b0 = g * B;
    const int8_t* sc_row = src_codes + r * n_in + (b0 << 5);
    const uint16_t* sh_row = src_scales_h + r * nb32 + b0;
    int8_t* dc_row = dst_codes + r * n_in + (b0 << 5);

    float vals[B];
    float amax = 0.0f;
#pragma unroll
    for (int k = 0; k < B; ++k) {
        const float d = __half2float(__ushort_as_half(sh_row[k]));
        const float v = static_cast<float>(sc_row[(k << 5) + lane]) * d;
        vals[k] = v;
        amax = fmaxf(amax, fabsf(v));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const __half dh = (amax > 0.0f) ? __float2half(amax * (1.0f / 127.0f)) : __float2half(0.0f);
    const float d_eff = __half2float(dh);
    const float id = (d_eff > 0.0f) ? (1.0f / d_eff) : 0.0f;
#pragma unroll
    for (int k = 0; k < B; ++k) {
        dc_row[(k << 5) + lane] = qclamp_i8(vals[k], id);
    }
    if (lane == 0) dst_scales_h[g * sc_ld + r] = (d_eff > 0.0f) ? __half_as_ushort(dh) : 0u;
}

// ---- Activation FP32 -> Per-Row INT8 quantizer ----

template <bool ALIGNED>
__global__ void __launch_bounds__(256)
quantize_f32_per_row_kernel(const float* __restrict__ x, int64_t rows, int64_t cols, int64_t ld, int64_t sc_ld,
                            int8_t* __restrict__ codes, float* __restrict__ scales) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (r >= sc_ld) return;
    if (r >= rows) {
        if (lane == 0) scales[r] = 0.0f;
        return;
    }
    const float* xr = x + r * ld;
    int8_t* dr = codes + r * cols;
    float amax = 0.0f;
    if constexpr (ALIGNED) {
        const int64_t c4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        for (int64_t i = lane; i < c4; i += 32) {
            const float4 v = x4[i];
            amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
    } else {
        for (int64_t i = lane; i < cols; i += 32) amax = fmaxf(amax, fabsf(xr[i]));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;

    if constexpr (ALIGNED) {
        const int64_t c4 = cols >> 2;
        const float4* x4 = reinterpret_cast<const float4*>(xr);
        char4* d4 = reinterpret_cast<char4*>(dr);
        for (int64_t i = lane; i < c4; i += 32) {
            const float4 v = x4[i];
            d4[i] = make_char4(qclamp_i8(v.x, id), qclamp_i8(v.y, id), qclamp_i8(v.z, id), qclamp_i8(v.w, id));
        }
    } else {
        for (int64_t i = lane; i < cols; i += 32) dr[i] = qclamp_i8(xr[i], id);
    }
    if (lane == 0) scales[r] = d;
}

// ---- Activation converter: block-32 q8_act_ -> grouped/per-row q8_act_grp_ ----

__global__ void __launch_bounds__(256)
repack_act_b32_per_row_kernel(const int8_t* __restrict__ in_codes, const float* __restrict__ in_scales,
                              int64_t rows, int64_t cols, int64_t sc_ld,
                              int8_t* __restrict__ out_codes, float* __restrict__ out_scales) {
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t r = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (r >= sc_ld) return;
    if (r >= rows) {
        if (lane == 0) out_scales[r] = 0.0f;
        return;
    }
    const int64_t nb32 = cols >> 5;
    const int sub = lane >> 3;        // 0..3 (4 consecutive block-32s = 128B per warp iter)
    const int idx = (lane & 7) << 2;  // 0, 4, ..., 28
    const int8_t* ic_row = in_codes + r * cols;
    int8_t* oc_row = out_codes + r * cols;

    float amax = 0.0f;
    for (int64_t b0 = 0; b0 < nb32; b0 += 4) {
        const int64_t b = b0 + sub;
        const char4 q = *reinterpret_cast<const char4*>(ic_row + (b << 5) + idx);
        const float d = fabsf(in_scales[b * sc_ld + r]);
        const float qm = fmaxf(fmaxf(fabsf(static_cast<float>(q.x)), fabsf(static_cast<float>(q.y))),
                               fmaxf(fabsf(static_cast<float>(q.z)), fabsf(static_cast<float>(q.w))));
        amax = fmaxf(amax, qm * d);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float out_d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float out_id = amax > 0.0f ? (127.0f / amax) : 0.0f;

    for (int64_t b0 = 0; b0 < nb32; b0 += 4) {
        const int64_t b = b0 + sub;
        const char4 q = *reinterpret_cast<const char4*>(ic_row + (b << 5) + idx);
        const float d = in_scales[b * sc_ld + r];
        const char4 out_q = make_char4(
            qclamp_i8(static_cast<float>(q.x) * d, out_id),
            qclamp_i8(static_cast<float>(q.y) * d, out_id),
            qclamp_i8(static_cast<float>(q.z) * d, out_id),
            qclamp_i8(static_cast<float>(q.w) * d, out_id));
        *reinterpret_cast<char4*>(oc_row + (b << 5) + idx) = out_q;
    }
    if (lane == 0) out_scales[r] = out_d;
}

template <int GSIZE>
__global__ void __launch_bounds__(256)
repack_act_b32_grp_kernel(const int8_t* __restrict__ in_codes, const float* __restrict__ in_scales,
                          int64_t rows, int64_t cols, int64_t sc_ld,
                          int8_t* __restrict__ out_codes, float* __restrict__ out_scales) {
    constexpr int ITERS = GSIZE / 128;  // 1 for G128, 2 for G256
    const int lane = static_cast<int>(threadIdx.x & 31);
    const int64_t ng = cols / GSIZE;
    const int64_t wg = (static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x) >> 5;
    if (wg >= sc_ld * ng) return;
    const int64_t r = wg / ng;
    const int64_t g = wg - r * ng;
    if (r >= rows) {
        if (lane == 0) out_scales[g * sc_ld + r] = 0.0f;
        return;
    }
    const int sub = lane >> 3;
    const int idx = (lane & 7) << 2;
    const int64_t b_base = g * (GSIZE / 32);
    const int8_t* ic_row = in_codes + r * cols;
    int8_t* oc_row = out_codes + r * cols;

    float v[ITERS][4];
    float amax = 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int64_t b = b_base + it * 4 + sub;
        const char4 q = *reinterpret_cast<const char4*>(ic_row + (b << 5) + idx);
        const float d = in_scales[b * sc_ld + r];
        v[it][0] = static_cast<float>(q.x) * d;
        v[it][1] = static_cast<float>(q.y) * d;
        v[it][2] = static_cast<float>(q.z) * d;
        v[it][3] = static_cast<float>(q.w) * d;
        amax = fmaxf(amax, fmaxf(fmaxf(fabsf(v[it][0]), fabsf(v[it][1])),
                                 fmaxf(fabsf(v[it][2]), fabsf(v[it][3]))));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
    const float out_d = amax > 0.0f ? (amax * (1.0f / 127.0f)) : 0.0f;
    const float out_id = amax > 0.0f ? (127.0f / amax) : 0.0f;
#pragma unroll
    for (int it = 0; it < ITERS; ++it) {
        const int64_t b = b_base + it * 4 + sub;
        const char4 out_q = make_char4(
            qclamp_i8(v[it][0], out_id), qclamp_i8(v[it][1], out_id),
            qclamp_i8(v[it][2], out_id), qclamp_i8(v[it][3], out_id));
        *reinterpret_cast<char4*>(oc_row + (b << 5) + idx) = out_q;
    }
    if (lane == 0) out_scales[g * sc_ld + r] = out_d;
}

// ---- SM90+/SM120 Warp-Specialized 128x128 BK=128 TMA INT8 GEMM ----

#ifdef STRATA_WS_TMA_I8_HAVE_HDR
struct alignas(64) TmaDesc {
    unsigned long long w[16];
};
static_assert(sizeof(TmaDesc) == sizeof(CUtensorMap), "TmaDesc size mismatch");

struct WsTmaSeg {
    const float* w_scale_f;   // MODE == 1: [scale_plane_ld(rows)]
    const __half* w_scale_h;  // MODE == 128/256: [k_cols/MODE][scale_plane_ld(rows)]
    float* dst;
    int64_t ld;
    float out_scale;
    int rows;
    int w_sc_ld;
    int tile0;
    const float* row_gate;
    int epi;
};

struct WsTmaArgs {
    TmaDesc tm[1 + kMaxSegments];
    WsTmaSeg seg[kMaxSegments];
    const float* a_scale;
    int nseg;
    int ntok;
    int k_tiles;
    int a_sc_ld;
    int tok_tiles;
    int total_tiles;
};

template <int ST, int MODE>
constexpr int ws_smem_bytes() {
    constexpr int BT = 128, BR = 128, BK = 128;
    constexpr int sc_bytes = (MODE == 1) ? ((BT + BR) * 4) : 0;
    return ST * BT * BK + ST * BR * BK + sc_bytes + (2 * ST) * 8;
}

constexpr int ws_smem_64x128_bytes() {
    constexpr int ST = 2, BT = 64, BR = 128, BK = 128;
    return ST * BT * BK + ST * BR * BK + (2 * ST) * 8;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
__device__ __forceinline__ unsigned su(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ int sw128(int r, int c) {
    return (r << 7) + (((c >> 4) ^ (r & 7)) << 4);
}
__device__ __forceinline__ void ldsm4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void mma_s8_acc(int& c0, int& c1, int& c2, int& c3,
                                           unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                           unsigned b0, unsigned b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
        : "+r"(c0), "+r"(c1), "+r"(c2), "+r"(c3)
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void mb_init(unsigned long long* b, unsigned n) {
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(su(b)), "r"(n) : "memory");
}
__device__ __forceinline__ void mb_wait(unsigned long long* b, unsigned phase) {
    asm volatile(
        "{\n.reg .pred d;\nw_%=:\nmbarrier.try_wait.parity.shared::cta.b64 d, [%0], %1, %2;\n@d bra e_%=;\nbra "
        "w_%=;\ne_%=:\n}\n" ::"r"(su(b)),
        "r"(phase), "r"(0x989680u)
        : "memory");
}
__device__ __forceinline__ void mb_expect(unsigned long long* b, unsigned bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(su(b)), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mb_arrive(unsigned long long* b) {
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(su(b)) : "memory");
}
__device__ __forceinline__ void tma2d(void* dst, const TmaDesc* m, int k, int r, unsigned long long* b) {
    asm volatile(
        "cp.async.bulk.tensor.2d.shared::cta.global.tile.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];" ::
            "r"(su(dst)),
        "l"(m), "r"(k), "r"(r), "r"(su(b))
        : "memory");
}
struct alignas(8) Bf16x4 {
    __nv_bfloat162 lo;
    __nv_bfloat162 hi;
};
static_assert(sizeof(Bf16x4) == 8 && alignof(Bf16x4) == 8, "Bf16x4 layout");

// Bank-conflict-free XOR swizzle for 128-wide FP32 epilogue staging buffer inside dead tile SMEM:
// preserves float2 (2-elem) and float4 (4-elem) alignment while mapping every STS.64 half-warp and
// every LDS.128 quarter-warp to 32 distinct SMEM banks (0 conflicts, 0 extra SMEM bytes).
__device__ __forceinline__ int ep_swz128(int r, int c) {
    return (r << 7) + (c ^ ((r & 3) << 3));
}

template <int CW, int BT, bool HAS_ROW_GATE>
__device__ __forceinline__ void drain_epilogue_ws128(const float* __restrict__ ep, const WsTmaSeg& seg,
                                                     int tok0, int ntok, int row0, int warp, int lane) {
    const float sc = seg.out_scale;
    const int epi = seg.epi;
    const int rows = seg.rows;
    const int64_t ld = seg.ld;
    const int c = lane << 2;
    const int r = row0 + c;
    const bool in_r = (r < rows);
    const bool vec_r = (r + 3 < rows);

    if (epi == static_cast<int>(Epilogue::StoreBF16)) {
        uint16_t* const base16 = reinterpret_cast<uint16_t*>(seg.dst);
        for (int lt = warp; lt < BT; lt += CW) {
            const int tk = tok0 + lt;
            if (tk >= ntok) break;
            float rg_mul = 1.0f;
            if constexpr (HAS_ROW_GATE) {
                if (seg.row_gate) {
                    const float g = (lane == 0) ? (1.0f / (1.0f + expf(-seg.row_gate[tk]))) : 0.0f;
                    rg_mul = __shfl_sync(0xffffffffu, g, 0);
                }
            }
            if (!in_r) continue;
            float4 v = *reinterpret_cast<const float4*>(ep + ep_swz128(lt, c));
            if (sc != 1.0f) {
                v.x *= sc;
                v.y *= sc;
                v.z *= sc;
                v.w *= sc;
            }
            if constexpr (HAS_ROW_GATE) {
                if (seg.row_gate) {
                    v.x *= rg_mul;
                    v.y *= rg_mul;
                    v.z *= rg_mul;
                    v.w *= rg_mul;
                }
            }
            uint16_t* dst16 = base16 + static_cast<int64_t>(tk) * ld + r;
            if (vec_r && ((reinterpret_cast<uintptr_t>(dst16) & 7u) == 0u)) {
                *reinterpret_cast<Bf16x4*>(dst16) = {__floats2bfloat162_rn(v.x, v.y),
                                                     __floats2bfloat162_rn(v.z, v.w)};
            } else {
                dst16[0] = __bfloat16_as_ushort(__float2bfloat16_rn(v.x));
                if (r + 1 < rows) dst16[1] = __bfloat16_as_ushort(__float2bfloat16_rn(v.y));
                if (r + 2 < rows) dst16[2] = __bfloat16_as_ushort(__float2bfloat16_rn(v.z));
                if (r + 3 < rows) dst16[3] = __bfloat16_as_ushort(__float2bfloat16_rn(v.w));
            }
        }
    } else if (epi == static_cast<int>(Epilogue::Add)) {
        for (int lt = warp; lt < BT; lt += CW) {
            const int tk = tok0 + lt;
            if (tk >= ntok) break;
            float rg_mul = 1.0f;
            if constexpr (HAS_ROW_GATE) {
                if (seg.row_gate) {
                    const float g = (lane == 0) ? (1.0f / (1.0f + expf(-seg.row_gate[tk]))) : 0.0f;
                    rg_mul = __shfl_sync(0xffffffffu, g, 0);
                }
            }
            if (!in_r) continue;
            float4 v = *reinterpret_cast<const float4*>(ep + ep_swz128(lt, c));
            if (sc != 1.0f) {
                v.x *= sc;
                v.y *= sc;
                v.z *= sc;
                v.w *= sc;
            }
            if constexpr (HAS_ROW_GATE) {
                if (seg.row_gate) {
                    v.x *= rg_mul;
                    v.y *= rg_mul;
                    v.z *= rg_mul;
                    v.w *= rg_mul;
                }
            }
            float* p_dst = seg.dst + static_cast<int64_t>(tk) * ld + r;
            if (vec_r && ((reinterpret_cast<uintptr_t>(p_dst) & 15u) == 0u)) {
                float4* p4 = reinterpret_cast<float4*>(p_dst);
                float4 cur = *p4;
                cur.x += v.x;
                cur.y += v.y;
                cur.z += v.z;
                cur.w += v.w;
                *p4 = cur;
            } else {
                p_dst[0] += v.x;
                if (r + 1 < rows) p_dst[1] += v.y;
                if (r + 2 < rows) p_dst[2] += v.z;
                if (r + 3 < rows) p_dst[3] += v.w;
            }
        }
    } else {
        for (int lt = warp; lt < BT; lt += CW) {
            const int tk = tok0 + lt;
            if (tk >= ntok) break;
            float rg_mul = 1.0f;
            if constexpr (HAS_ROW_GATE) {
                if (seg.row_gate) {
                    const float g = (lane == 0) ? (1.0f / (1.0f + expf(-seg.row_gate[tk]))) : 0.0f;
                    rg_mul = __shfl_sync(0xffffffffu, g, 0);
                }
            }
            if (!in_r) continue;
            float4 v = *reinterpret_cast<const float4*>(ep + ep_swz128(lt, c));
            if (sc != 1.0f) {
                v.x *= sc;
                v.y *= sc;
                v.z *= sc;
                v.w *= sc;
            }
            if constexpr (HAS_ROW_GATE) {
                if (seg.row_gate) {
                    v.x *= rg_mul;
                    v.y *= rg_mul;
                    v.z *= rg_mul;
                    v.w *= rg_mul;
                }
            }
            float* p_dst = seg.dst + static_cast<int64_t>(tk) * ld + r;
            if (vec_r && ((reinterpret_cast<uintptr_t>(p_dst) & 15u) == 0u)) {
                *reinterpret_cast<float4*>(p_dst) = v;
            } else {
                p_dst[0] = v.x;
                if (r + 1 < rows) p_dst[1] = v.y;
                if (r + 2 < rows) p_dst[2] = v.z;
                if (r + 3 < rows) p_dst[3] = v.w;
            }
        }
    }
}
#endif  // __CUDA_ARCH__ >= 900

// MODE == 1: Per-Row full-K INT32 accumulation (ST=3, 99,376 B SMEM, single epilogue rescale)
// MODE == 128: G128 INT32 accumulation (ST=2, 65,568 B SMEM, rescale every 4 IMMAs)
// MODE == 256: G256 INT32 accumulation (ST=2, 65,568 B SMEM, rescale every 8 IMMAs)
template <int ST, int MODE, bool HAS_ROW_GATE>
__global__ void __launch_bounds__(288, 1)
ws_tma_i8_seg_kernel(const STRATA_WS_GRID_CONST WsTmaArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int BT = 128, BR = 128, BK = 128;
    constexpr int WT = 2, WR = 4;
    constexpr int CW = WT * WR;  // 8 consumer warps (256 threads)
    constexpr int CN = CW * 32;  // 256 consumer threads
    constexpr int WTOK = BT / WT, WROW = BR / WR;
    constexpr int MT = WTOK / 16, MR = WROW / 8;

    extern __shared__ __align__(1024) unsigned char raw[];
    unsigned char* act = raw;
    unsigned char* wt = raw + ST * BT * BK;
    unsigned char* tail = wt + ST * BR * BK;
    float* asc = reinterpret_cast<float*>(tail);
    float* wsc_f = reinterpret_cast<float*>(tail + BT * 4);
    unsigned long long* bars = reinterpret_cast<unsigned long long*>(
        tail + ((MODE == 1) ? ((BT + BR) * 4) : 0));
    unsigned long long* full = bars;
    unsigned long long* empty = bars + ST;

    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if (tid == 0) {
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(empty + s, CW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) {
        if (rt >= p.seg[i].tile0) si = i;
    }
    const int row0 = (rt - p.seg[si].tile0) * BR;
    const int tok0 = tt * BT;

    if (warp == CW) {
        if (lane == 0) {
            for (int kt = 0; kt < p.k_tiles; ++kt) {
                const int st = kt % ST;
                if (kt >= ST) {
                    const unsigned eph = static_cast<unsigned>(((kt - ST) / ST) & 1);
                    mb_wait(empty + st, eph);
                }
                mb_expect(full + st, (BT + BR) * BK);
                tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
                tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
            }
        }
        return;
    }

    // Consumer warps (0..7)
    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g_lane = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g_lane, r_off = wrw * WROW + c2;

    if constexpr (MODE == 1) {
        int acc_i[MT][MR][4] = {};
        for (int kt = 0; kt < p.k_tiles; ++kt) {
            const int st = kt % ST;
            const unsigned ph = static_cast<unsigned>((kt / ST) & 1);
            mb_wait(full + st, ph);
            const unsigned char* as = act + st * BT * BK;
            const unsigned char* ws = wt + st * BR * BK;

            unsigned a_cur[MT][4], a_nxt[MT][4];
            unsigned b_cur[MR][2], b_nxt[MR][2];
#pragma unroll
            for (int m2 = 0; m2 < MR; m2 += 2)
                ldsm4(b_cur[m2][0], b_cur[m2][1], b_cur[m2 + 1][0], b_cur[m2 + 1][1],
                      su(ws + sw128(wrw * WROW + m2 * 8 + b_row, b_col)));
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
                ldsm4(a_cur[mt][0], a_cur[mt][1], a_cur[mt][2], a_cur[mt][3],
                      su(as + sw128(wtk * WTOK + mt * 16 + a_row, a_col)));
#pragma unroll
            for (int ks = 0; ks < 4; ++ks) {
                if (ks < 3) {
#pragma unroll
                    for (int m2 = 0; m2 < MR; m2 += 2)
                        ldsm4(b_nxt[m2][0], b_nxt[m2][1], b_nxt[m2 + 1][0], b_nxt[m2 + 1][1],
                              su(ws + sw128(wrw * WROW + m2 * 8 + b_row, (ks + 1) * 32 + b_col)));
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
                        ldsm4(a_nxt[mt][0], a_nxt[mt][1], a_nxt[mt][2], a_nxt[mt][3],
                              su(as + sw128(wtk * WTOK + mt * 16 + a_row, (ks + 1) * 32 + a_col)));
                }
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr)
                        mma_s8_acc(acc_i[mt][mr][0], acc_i[mt][mr][1], acc_i[mt][mr][2], acc_i[mt][mr][3],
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
            if (lane == 0) mb_arrive(empty + st);
        }
        // Load per-row scales into SMEM (at `tail`, outside [raw, tail)) and synchronize consumer warps ONLY
        // so all K-loop ldmatrix reads from `raw` complete before reusing `raw[0..65535]` as coalesced epilogue staging.
        const WsTmaSeg& seg = p.seg[si];
        for (int i = tid; i < BT; i += CN) asc[i] = (tok0 + i < p.ntok) ? p.a_scale[tok0 + i] : 0.0f;
        for (int i = tid; i < BR; i += CN) wsc_f[i] = (row0 + i < seg.rows) ? seg.w_scale_f[row0 + i] : 0.0f;
        asm volatile("bar.sync 1, %0;" ::"n"(CN) : "memory");
        float2 db[MR];
#pragma unroll
        for (int mr = 0; mr < MR; ++mr) db[mr] = *reinterpret_cast<const float2*>(wsc_f + r_off + mr * 8);
        float* ep = reinterpret_cast<float*>(raw);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lt = t_off + mt * 16 + h * 8;
                const float da = asc[lt];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int lr = r_off + mr * 8;
                    const float v0 = static_cast<float>(acc_i[mt][mr][2 * h]) * (da * db[mr].x);
                    const float v1 = static_cast<float>(acc_i[mt][mr][2 * h + 1]) * (da * db[mr].y);
                    *reinterpret_cast<float2*>(ep + ep_swz128(lt, lr)) = make_float2(v0, v1);
                }
            }
        }
        asm volatile("bar.sync 1, %0;" ::"n"(CN) : "memory");
        drain_epilogue_ws128<CW, BT, HAS_ROW_GATE>(ep, seg, tok0, p.ntok, row0, warp, lane);
    } else if constexpr (MODE == 128) {
        // MODE == 128 (1 K-tile per group): process MT=4 in two halves (mh=0..1, 32-reg acc_i) with
        // #pragma unroll 1 on kt/ks so ptxas stays well under the 9-warp 168-reg/thread ceiling (STACK:0 LOCAL:0).
        float acc_f[MT][MR][4] = {};
        const __half* const w_sc_base = p.seg[si].w_scale_h + row0 + r_off;
        const int w_sc_ld = p.seg[si].w_sc_ld;
        const float* const a_sc_base = p.a_scale + tok0 + t_off;
        const int a_sc_ld = p.a_sc_ld;
#pragma unroll 1
        for (int kt = 0; kt < p.k_tiles; ++kt) {
            const int st = kt % ST;
            const unsigned ph = static_cast<unsigned>((kt / ST) & 1);
            mb_wait(full + st, ph);
            const unsigned char* as = act + st * BT * BK;
            const unsigned char* ws = wt + st * BR * BK;
            const __half* wr = w_sc_base + static_cast<int64_t>(kt) * w_sc_ld;
            const float* ar = a_sc_base + static_cast<int64_t>(kt) * a_sc_ld;

#pragma unroll
            for (int mh = 0; mh < 2; ++mh) {
                int acc_i[2][MR][4] = {};
#pragma unroll 1
                for (int ks = 0; ks < 4; ++ks) {
                    unsigned a_cur[2][4];
                    unsigned b_cur[MR][2];
#pragma unroll
                    for (int m2 = 0; m2 < MR; m2 += 2)
                        ldsm4(b_cur[m2][0], b_cur[m2][1], b_cur[m2 + 1][0], b_cur[m2 + 1][1],
                              su(ws + sw128(wrw * WROW + m2 * 8 + b_row, ks * 32 + b_col)));
#pragma unroll
                    for (int h = 0; h < 2; ++h)
                        ldsm4(a_cur[h][0], a_cur[h][1], a_cur[h][2], a_cur[h][3],
                              su(as + sw128(wtk * WTOK + (mh * 2 + h) * 16 + a_row, ks * 32 + a_col)));
#pragma unroll
                    for (int h = 0; h < 2; ++h)
#pragma unroll
                        for (int mr = 0; mr < MR; ++mr)
                            mma_s8_acc(acc_i[h][mr][0], acc_i[h][mr][1], acc_i[h][mr][2], acc_i[h][mr][3],
                                       a_cur[h][0], a_cur[h][1], a_cur[h][2], a_cur[h][3],
                                       b_cur[mr][0], b_cur[mr][1]);
                }
                float2 db[MR];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    const int mt = mh * 2 + h;
                    const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                    for (int mr = 0; mr < MR; ++mr) {
                        acc_f[mt][mr][0] = fmaf(static_cast<float>(acc_i[h][mr][0]), da0 * db[mr].x, acc_f[mt][mr][0]);
                        acc_f[mt][mr][1] = fmaf(static_cast<float>(acc_i[h][mr][1]), da0 * db[mr].y, acc_f[mt][mr][1]);
                        acc_f[mt][mr][2] = fmaf(static_cast<float>(acc_i[h][mr][2]), da1 * db[mr].x, acc_f[mt][mr][2]);
                        acc_f[mt][mr][3] = fmaf(static_cast<float>(acc_i[h][mr][3]), da1 * db[mr].y, acc_f[mt][mr][3]);
                    }
                }
            }
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            __syncwarp();
            if (lane == 0) mb_arrive(empty + st);
        }
        // Reuse dead tile SMEM [raw, tail) (65,536 B) as coalesced 128x128 FP32 epilogue staging.
        asm volatile("bar.sync 1, %0;" ::"n"(CN) : "memory");
        float* ep = reinterpret_cast<float*>(raw);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lt = t_off + mt * 16 + h * 8;
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int lr = r_off + mr * 8;
                    *reinterpret_cast<float2*>(ep + ep_swz128(lt, lr)) =
                        make_float2(acc_f[mt][mr][2 * h], acc_f[mt][mr][2 * h + 1]);
                }
            }
        }
        asm volatile("bar.sync 1, %0;" ::"n"(CN) : "memory");
        drain_epilogue_ws128<CW, BT, HAS_ROW_GATE>(ep, p.seg[si], tok0, p.ntok, row0, warp, lane);
    } else {
        // MODE == 256 (STEP=2: 2 K-tiles = 8 IMMAs per FP32 rescale).
        constexpr int STEP = 2;
        float acc_f[MT][MR][4] = {};
        const int ng = p.k_tiles / STEP;
        const __half* const w_sc_base = p.seg[si].w_scale_h + row0 + r_off;
        const int w_sc_ld = p.seg[si].w_sc_ld;
        const float* const a_sc_base = p.a_scale + tok0 + t_off;
        const int a_sc_ld = p.a_sc_ld;
        for (int gi = 0; gi < ng; ++gi) {
            int acc_i[MT][MR][4] = {};
#pragma unroll
            for (int s = 0; s < STEP; ++s) {
                const int kt = gi * STEP + s;
                const int st = kt % ST;
                const unsigned ph = static_cast<unsigned>((kt / ST) & 1);
                mb_wait(full + st, ph);
                const unsigned char* as = act + st * BT * BK;
                const unsigned char* ws = wt + st * BR * BK;

                unsigned a_cur[MT][4], a_nxt[MT][4];
                unsigned b_cur[MR][2], b_nxt[MR][2];
#pragma unroll
                for (int m2 = 0; m2 < MR; m2 += 2)
                    ldsm4(b_cur[m2][0], b_cur[m2][1], b_cur[m2 + 1][0], b_cur[m2 + 1][1],
                          su(ws + sw128(wrw * WROW + m2 * 8 + b_row, b_col)));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ldsm4(a_cur[mt][0], a_cur[mt][1], a_cur[mt][2], a_cur[mt][3],
                          su(as + sw128(wtk * WTOK + mt * 16 + a_row, a_col)));
#pragma unroll
                for (int ks = 0; ks < 4; ++ks) {
                    if (ks < 3) {
#pragma unroll
                        for (int m2 = 0; m2 < MR; m2 += 2)
                            ldsm4(b_nxt[m2][0], b_nxt[m2][1], b_nxt[m2 + 1][0], b_nxt[m2 + 1][1],
                                  su(ws + sw128(wrw * WROW + m2 * 8 + b_row, (ks + 1) * 32 + b_col)));
#pragma unroll
                        for (int mt = 0; mt < MT; ++mt)
                            ldsm4(a_nxt[mt][0], a_nxt[mt][1], a_nxt[mt][2], a_nxt[mt][3],
                                  su(as + sw128(wtk * WTOK + mt * 16 + a_row, (ks + 1) * 32 + a_col)));
                    }
#pragma unroll
                    for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                        for (int mr = 0; mr < MR; ++mr)
                            mma_s8_acc(acc_i[mt][mr][0], acc_i[mt][mr][1], acc_i[mt][mr][2], acc_i[mt][mr][3],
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
                if (lane == 0) mb_arrive(empty + st);
            }
            // Coalesced group scale loads directly from L2 (zero extra barrier).
            float2 db[MR];
            const __half* wr = w_sc_base + static_cast<int64_t>(gi) * w_sc_ld;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) db[mr] = __half22float2(*reinterpret_cast<const __half2*>(wr + mr * 8));
            const float* ar = a_sc_base + static_cast<int64_t>(gi) * a_sc_ld;
#pragma unroll
            for (int mt = 0; mt < MT; ++mt) {
                const float da0 = ar[mt * 16], da1 = ar[mt * 16 + 8];
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    acc_f[mt][mr][0] = fmaf(static_cast<float>(acc_i[mt][mr][0]), da0 * db[mr].x, acc_f[mt][mr][0]);
                    acc_f[mt][mr][1] = fmaf(static_cast<float>(acc_i[mt][mr][1]), da0 * db[mr].y, acc_f[mt][mr][1]);
                    acc_f[mt][mr][2] = fmaf(static_cast<float>(acc_i[mt][mr][2]), da1 * db[mr].x, acc_f[mt][mr][2]);
                    acc_f[mt][mr][3] = fmaf(static_cast<float>(acc_i[mt][mr][3]), da1 * db[mr].y, acc_f[mt][mr][3]);
                }
            }
        }
        // Reuse dead tile SMEM [raw, tail) (65,536 B) as coalesced 128x128 FP32 epilogue staging.
        asm volatile("bar.sync 1, %0;" ::"n"(CN) : "memory");
        float* ep = reinterpret_cast<float*>(raw);
#pragma unroll
        for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int lt = t_off + mt * 16 + h * 8;
#pragma unroll
                for (int mr = 0; mr < MR; ++mr) {
                    const int lr = r_off + mr * 8;
                    *reinterpret_cast<float2*>(ep + ep_swz128(lt, lr)) =
                        make_float2(acc_f[mt][mr][2 * h], acc_f[mt][mr][2 * h + 1]);
                }
            }
        }
        asm volatile("bar.sync 1, %0;" ::"n"(CN) : "memory");
        drain_epilogue_ws128<CW, BT, HAS_ROW_GATE>(ep, p.seg[si], tok0, p.ntok, row0, warp, lane);
    }
#else
    (void) p;
#endif
}

// Per-Row (MODE == 1) 64x128 BK=128 ST=2 2-CTA/SM kernel for small-K (K <= 512):
// 49,184 B dyn SMEM (<= 49,664 B 2-CTA/SM ceiling on sm_120), 8 consumer warps + 1 producer warp (288 threads).
template <bool HAS_ROW_GATE>
__global__ void __launch_bounds__(288, 2)
ws_tma_i8_seg_64x128_kernel(const STRATA_WS_GRID_CONST WsTmaArgs p) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 900
    constexpr int ST = 2, BT = 64, BR = 128, BK = 128;
    constexpr int WT = 2, WR = 4;
    constexpr int CW = WT * WR;  // 8 consumer warps (256 threads)
    constexpr int CN = CW * 32;  // 256 consumer threads
    constexpr int WTOK = BT / WT, WROW = BR / WR;
    constexpr int MT = WTOK / 16, MR = WROW / 8;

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
        for (int s = 0; s < ST; ++s) {
            mb_init(full + s, 1);
            mb_init(empty + s, CW);
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();

    constexpr int G = 8;
    const int gsz = G * p.tok_tiles;
    const int grp = static_cast<int>(blockIdx.x) / gsz;
    const int rem = static_cast<int>(blockIdx.x) - grp * gsz;
    const int rg = (grp + 1) * G <= p.total_tiles ? G : (p.total_tiles - grp * G);
    const int rt = grp * G + rem % rg;
    const int tt = rem / rg;
    int si = 0;
    for (int i = 1; i < p.nseg; ++i) {
        if (rt >= p.seg[i].tile0) si = i;
    }
    const int row0 = (rt - p.seg[si].tile0) * BR;
    const int tok0 = tt * BT;

    if (warp == CW) {
        if (lane == 0) {
            for (int kt = 0; kt < p.k_tiles; ++kt) {
                const int st = kt % ST;
                if (kt >= ST) {
                    const unsigned eph = static_cast<unsigned>(((kt - ST) / ST) & 1);
                    mb_wait(empty + st, eph);
                }
                mb_expect(full + st, (BT + BR) * BK);
                tma2d(act + st * BT * BK, &p.tm[0], kt * BK, tok0, full + st);
                tma2d(wt + st * BR * BK, &p.tm[1 + si], kt * BK, row0, full + st);
            }
        }
        return;
    }

    const int wtk = warp / WR, wrw = warp % WR;
    const int am = lane >> 3;
    const int a_row = (lane & 7) + ((am & 1) << 3);
    const int a_col = (am >> 1) * 16;
    const int b_row = (lane & 7) + ((am >> 1) << 3);
    const int b_col = (am & 1) * 16;
    const int g_lane = lane >> 2, c2 = 2 * (lane & 3);
    const int t_off = wtk * WTOK + g_lane, r_off = wrw * WROW + c2;

    int acc_i[MT][MR][4] = {};
    for (int kt = 0; kt < p.k_tiles; ++kt) {
        const int st = kt % ST;
        const unsigned ph = static_cast<unsigned>((kt / ST) & 1);
        mb_wait(full + st, ph);
        const unsigned char* as = act + st * BT * BK;
        const unsigned char* ws = wt + st * BR * BK;

        unsigned a_cur[MT][4], a_nxt[MT][4];
        unsigned b_cur[MR][2], b_nxt[MR][2];
#pragma unroll
        for (int m2 = 0; m2 < MR; m2 += 2)
            ldsm4(b_cur[m2][0], b_cur[m2][1], b_cur[m2 + 1][0], b_cur[m2 + 1][1],
                  su(ws + sw128(wrw * WROW + m2 * 8 + b_row, b_col)));
#pragma unroll
        for (int mt = 0; mt < MT; ++mt)
            ldsm4(a_cur[mt][0], a_cur[mt][1], a_cur[mt][2], a_cur[mt][3],
                  su(as + sw128(wtk * WTOK + mt * 16 + a_row, a_col)));
#pragma unroll
        for (int ks = 0; ks < 4; ++ks) {
            if (ks < 3) {
#pragma unroll
                for (int m2 = 0; m2 < MR; m2 += 2)
                    ldsm4(b_nxt[m2][0], b_nxt[m2][1], b_nxt[m2 + 1][0], b_nxt[m2 + 1][1],
                          su(ws + sw128(wrw * WROW + m2 * 8 + b_row, (ks + 1) * 32 + b_col)));
#pragma unroll
                for (int mt = 0; mt < MT; ++mt)
                    ldsm4(a_nxt[mt][0], a_nxt[mt][1], a_nxt[mt][2], a_nxt[mt][3],
                          su(as + sw128(wtk * WTOK + mt * 16 + a_row, (ks + 1) * 32 + a_col)));
            }
#pragma unroll
            for (int mt = 0; mt < MT; ++mt)
#pragma unroll
                for (int mr = 0; mr < MR; ++mr)
                    mma_s8_acc(acc_i[mt][mr][0], acc_i[mt][mr][1], acc_i[mt][mr][2], acc_i[mt][mr][3],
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
        if (lane == 0) mb_arrive(empty + st);
    }

    // Reuse dead tile SMEM raw[0..32767] (64x128 FP32) for coalesced epilogue (0 extra SMEM).
    const WsTmaSeg& seg = p.seg[si];
    asm volatile("bar.sync 1, %0;" ::"n"(CN) : "memory");
    float2 db[MR];
#pragma unroll
    for (int mr = 0; mr < MR; ++mr) {
        const int r0 = row0 + r_off + mr * 8;
        db[mr].x = (r0 < seg.rows) ? seg.w_scale_f[r0] : 0.0f;
        db[mr].y = (r0 + 1 < seg.rows) ? seg.w_scale_f[r0 + 1] : 0.0f;
    }
    float* ep = reinterpret_cast<float*>(raw);
#pragma unroll
    for (int mt = 0; mt < MT; ++mt) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const int lt = t_off + mt * 16 + h * 8;
            const int tk = tok0 + lt;
            const float da = (tk < p.ntok) ? p.a_scale[tk] : 0.0f;
#pragma unroll
            for (int mr = 0; mr < MR; ++mr) {
                const int lr = r_off + mr * 8;
                const float v0 = static_cast<float>(acc_i[mt][mr][2 * h]) * (da * db[mr].x);
                const float v1 = static_cast<float>(acc_i[mt][mr][2 * h + 1]) * (da * db[mr].y);
                *reinterpret_cast<float2*>(ep + ep_swz128(lt, lr)) = make_float2(v0, v1);
            }
        }
    }
    asm volatile("bar.sync 1, %0;" ::"n"(CN) : "memory");
    drain_epilogue_ws128<CW, BT, HAS_ROW_GATE>(ep, seg, tok0, p.ntok, row0, warp, lane);
#else
    (void) p;
#endif
}

using EncodeFn = CUresult (*)(CUtensorMap*, CUtensorMapDataType, cuuint32_t, void*, const cuuint64_t*,
                              const cuuint64_t*, const cuuint32_t*, const cuuint32_t*, CUtensorMapInterleave,
                              CUtensorMapSwizzle, CUtensorMapL2promotion, CUtensorMapFloatOOBfill);

EncodeFn ws_tma_encode_fn() noexcept {
    static const EncodeFn f = []() -> EncodeFn {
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
        return reinterpret_cast<EncodeFn>(fp);
    }();
    return f;
}

bool make_ws_tmap(TmaDesc* out, const void* base, int64_t rows, int64_t cols, cuuint32_t box_rows = 128u) noexcept {
    const EncodeFn f = ws_tma_encode_fn();
    if (!f || ((reinterpret_cast<uintptr_t>(base) & 15u) != 0u) || (cols & 15) != 0) return false;
    CUtensorMap m{};
    const cuuint64_t dim[2] = {static_cast<cuuint64_t>(cols), static_cast<cuuint64_t>(rows)};
    const cuuint64_t str[1] = {static_cast<cuuint64_t>(cols)};
    const cuuint32_t box[2] = {128u, box_rows};
    const cuuint32_t es[2] = {1u, 1u};
    const CUresult rc =
        f(&m, CU_TENSOR_MAP_DATA_TYPE_UINT8, 2, const_cast<void*>(base), dim, str, box, es,
          CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
          CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    if (rc != CUDA_SUCCESS) return false;
    std::memcpy(out, &m, sizeof(m));
    return true;
}

bool check_and_optin_kernel(const void* fn, int smem_bytes) noexcept {
    cudaFuncAttributes fa{};
    if (cudaFuncGetAttributes(&fa, fn) != cudaSuccess) return false;
    if (fa.ptxVersion < 90 || fa.binaryVersion < 90) return false;
    if (cudaFuncSetAttribute(fn, cudaFuncAttributeMaxDynamicSharedMemorySize, smem_bytes) != cudaSuccess) return false;
    return true;
}
#endif  // STRATA_WS_TMA_I8_HAVE_HDR

}  // namespace

bool ws_tma_i8_device_supported() noexcept {
#ifndef STRATA_WS_TMA_I8_HAVE_HDR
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
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess &&
            cudaDeviceGetAttribute(&max_smem, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
            major >= 9 && max_smem >= ws_smem_bytes<3, 1>() && ws_tma_encode_fn() != nullptr) {
            ok = check_and_optin_kernel((const void*) ws_tma_i8_seg_kernel<3, 1, false>, ws_smem_bytes<3, 1>()) &&
                 check_and_optin_kernel((const void*) ws_tma_i8_seg_kernel<3, 1, true>, ws_smem_bytes<3, 1>()) &&
                 check_and_optin_kernel((const void*) ws_tma_i8_seg_kernel<2, 128, false>, ws_smem_bytes<2, 128>()) &&
                 check_and_optin_kernel((const void*) ws_tma_i8_seg_kernel<2, 128, true>, ws_smem_bytes<2, 128>()) &&
                 check_and_optin_kernel((const void*) ws_tma_i8_seg_kernel<2, 256, false>, ws_smem_bytes<2, 256>()) &&
                 check_and_optin_kernel((const void*) ws_tma_i8_seg_kernel<2, 256, true>, ws_smem_bytes<2, 256>()) &&
                 check_and_optin_kernel((const void*) ws_tma_i8_seg_64x128_kernel<false>, ws_smem_64x128_bytes()) &&
                 check_and_optin_kernel((const void*) ws_tma_i8_seg_64x128_kernel<true>, ws_smem_64x128_bytes());
        }
        if (!pending) (void) cudaGetLastError();
        v = ok ? 2 : 1;
        known[dev].store(v, std::memory_order_release);
    }
    return v == 2;
#endif
}

bool ws_tma_i8_enabled() noexcept {
    if (!ws_tma_i8_device_supported()) return false;
    if (!q8_tc_enabled() || !q8_tma_bk64_enabled()) return false;
    const int g = q8_prefill_grp();
    if (g != 1 && g != 128 && g != 256) return false;
    return STRATA_CUDA_TIER_BOOL("q8_ws_tma_bk128") || q8_prefill_grp_explicit_ws();
}

void repack_q8_planes_to_grp(const void* q8_planes, int64_t n_out, int64_t n_in, int gsize,
                             int8_t* dst_codes, void* dst_scales, void* stream) {
    if (n_out <= 0 || n_in <= 0) return;
    if (!q8_planes || !dst_codes || !dst_scales || (n_in % 128) != 0) {
        throw std::runtime_error("prefill_i8_ws_tma: invalid repack_q8_planes_to_grp arguments");
    }
    if (gsize != 1 && gsize != 128 && gsize != 256) {
        throw std::runtime_error("prefill_i8_ws_tma: unsupported gsize");
    }
    if (gsize > 1 && (n_in % gsize) != 0) {
        throw std::runtime_error("prefill_i8_ws_tma: n_in must be a multiple of gsize");
    }
    const int8_t* src_codes = static_cast<const int8_t*>(q8_planes);
    const uint16_t* src_sc = q8_planes_scales(q8_planes, n_out, n_in);
    const int64_t sc_ld = scale_plane_ld(n_out);
    constexpr int kWarpsPerBlock = 8;
    if (gsize == 1) {
        const unsigned blocks = static_cast<unsigned>((sc_ld + kWarpsPerBlock - 1) / kWarpsPerBlock);
        repack_w_per_row_kernel<<<blocks, kWarpsPerBlock * 32, 0, cs(stream)>>>(
            src_codes, src_sc, n_out, n_in, sc_ld, dst_codes, static_cast<float*>(dst_scales));
    } else if (gsize == 128) {
        const int64_t total_warps = sc_ld * (n_in / 128);
        const unsigned blocks = static_cast<unsigned>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
        repack_w_grp_kernel<128><<<blocks, kWarpsPerBlock * 32, 0, cs(stream)>>>(
            src_codes, src_sc, n_out, n_in, sc_ld, dst_codes, static_cast<uint16_t*>(dst_scales));
    } else {
        const int64_t total_warps = sc_ld * (n_in / 256);
        const unsigned blocks = static_cast<unsigned>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
        repack_w_grp_kernel<256><<<blocks, kWarpsPerBlock * 32, 0, cs(stream)>>>(
            src_codes, src_sc, n_out, n_in, sc_ld, dst_codes, static_cast<uint16_t*>(dst_scales));
    }
    ck(cudaGetLastError(), "repack_q8_planes_to_grp");
}

void quantize_f32_ws_grp(const float* x, int64_t rows, int64_t cols, int64_t ld, int gsize,
                         void* act_out, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (!x || !act_out || (cols % 128) != 0 || ld < cols) {
        throw std::invalid_argument("prefill_i8_ws_tma: invalid quantize_f32_ws_grp arguments");
    }
    if ((reinterpret_cast<uintptr_t>(act_out) & 15u) != 0u) {
        throw std::invalid_argument("prefill_i8_ws_tma: quantize_f32_ws_grp act_out must be 16-byte aligned");
    }
    if (gsize == 128 || gsize == 256) {
        quantize_f32_grp(x, rows, cols, ld, gsize, act_out, stream);
        return;
    }
    if (gsize != 1) {
        throw std::invalid_argument("prefill_i8_ws_tma: quantize_f32_ws_grp unsupported gsize");
    }
    int8_t* codes = static_cast<int8_t*>(act_out);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_out) + code_plane_bytes_aligned(rows, cols));
    const int64_t sc_ld = act_scale_ld(rows);
    constexpr int kWarpsPerBlock = 8;
    const unsigned blocks = static_cast<unsigned>((sc_ld + kWarpsPerBlock - 1) / kWarpsPerBlock);
    const bool aligned = ((reinterpret_cast<uintptr_t>(x) & 15u) == 0u) && ((ld & 3) == 0) &&
                         ((reinterpret_cast<uintptr_t>(act_out) & 3u) == 0u);
    if (aligned) {
        quantize_f32_per_row_kernel<true><<<blocks, kWarpsPerBlock * 32, 0, cs(stream)>>>(
            x, rows, cols, ld, sc_ld, codes, scales);
    } else {
        quantize_f32_per_row_kernel<false><<<blocks, kWarpsPerBlock * 32, 0, cs(stream)>>>(
            x, rows, cols, ld, sc_ld, codes, scales);
    }
    ck(cudaGetLastError(), "quantize_f32_ws_grp");
}

void repack_act_b32_to_grp(const void* act_b32, int64_t rows, int64_t cols, int gsize,
                           void* act_grp_out, void* stream) {
    if (rows <= 0 || cols <= 0) return;
    if (!act_b32 || !act_grp_out || (cols % 128) != 0) {
        throw std::invalid_argument("prefill_i8_ws_tma: invalid repack_act_b32_to_grp arguments");
    }
    if (((reinterpret_cast<uintptr_t>(act_b32) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(act_grp_out) & 15u) != 0u)) {
        throw std::invalid_argument("prefill_i8_ws_tma: repack_act_b32_to_grp buffers must be 16-byte aligned");
    }
    if (gsize != 1 && gsize != 128 && gsize != 256) {
        throw std::invalid_argument("prefill_i8_ws_tma: repack_act_b32_to_grp unsupported gsize");
    }
    if (gsize > 1 && (cols % gsize) != 0) {
        throw std::invalid_argument("prefill_i8_ws_tma: cols must be a multiple of gsize");
    }
    const size_t sc_off = code_plane_bytes_aligned(rows, cols);
    const int8_t* in_codes = static_cast<const int8_t*>(act_b32);
    const float* in_scales = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_b32) + sc_off);
    int8_t* out_codes = static_cast<int8_t*>(act_grp_out);
    float* out_scales = reinterpret_cast<float*>(static_cast<uint8_t*>(act_grp_out) + sc_off);
    const int64_t sc_ld = act_scale_ld(rows);
    constexpr int kWarpsPerBlock = 8;
    if (gsize == 1) {
        const unsigned blocks = static_cast<unsigned>((sc_ld + kWarpsPerBlock - 1) / kWarpsPerBlock);
        repack_act_b32_per_row_kernel<<<blocks, kWarpsPerBlock * 32, 0, cs(stream)>>>(
            in_codes, in_scales, rows, cols, sc_ld, out_codes, out_scales);
    } else if (gsize == 128) {
        const int64_t total_warps = sc_ld * (cols / 128);
        const unsigned blocks = static_cast<unsigned>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
        repack_act_b32_grp_kernel<128><<<blocks, kWarpsPerBlock * 32, 0, cs(stream)>>>(
            in_codes, in_scales, rows, cols, sc_ld, out_codes, out_scales);
    } else {
        const int64_t total_warps = sc_ld * (cols / 256);
        const unsigned blocks = static_cast<unsigned>((total_warps + kWarpsPerBlock - 1) / kWarpsPerBlock);
        repack_act_b32_grp_kernel<256><<<blocks, kWarpsPerBlock * 32, 0, cs(stream)>>>(
            in_codes, in_scales, rows, cols, sc_ld, out_codes, out_scales);
    }
    ck(cudaGetLastError(), "repack_act_b32_to_grp");
}

bool ws_tma_i8_gemm_segmented(const WsTmaSegment* segs, int nseg, int64_t k_cols, const void* act_grp,
                              int64_t ntok, int gsize, Epilogue epi, void* stream) {
#ifndef STRATA_WS_TMA_I8_HAVE_HDR
    (void) segs; (void) nseg; (void) k_cols; (void) act_grp; (void) ntok; (void) gsize; (void) epi; (void) stream;
    return false;
#else
    if (!ws_tma_i8_device_supported()) return false;
    if (!segs || !act_grp || nseg < 1 || nseg > kMaxSegments) return false;
    if (ntok < 256 || k_cols < 128 || (k_cols % 128) != 0) return false;
    if (gsize != 1 && gsize != 128 && gsize != 256) return false;
    if (gsize == 256 && (k_cols % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(act_grp) & 15u) != 0u) return false;

    int total_tiles = 0;
    bool any_row_gate = false;
    for (int i = 0; i < nseg; ++i) {
        const WsTmaSegment& s = segs[i];
        if (!s.w || !s.w_scales || !s.dst || s.rows < 1 || s.ld_dst < s.rows) return false;
        if ((reinterpret_cast<uintptr_t>(s.w) & 15u) != 0u) return false;
        if (gsize == 1 && (reinterpret_cast<uintptr_t>(s.w_scales) & 3u) != 0u) return false;
        if (gsize > 1 && (reinterpret_cast<uintptr_t>(s.w_scales) & 3u) != 0u) return false;
        if (s.row_gate) any_row_gate = true;
        total_tiles += static_cast<int>((s.rows + 127) / 128);
    }
    if (!ws_tma_i8_grid_eligible(ntok, total_tiles)) return false;
    const bool use_64x128 = (gsize == 1) && (k_cols <= 512);
    const int tok_tiles = use_64x128 ? static_cast<int>((ntok + 63) / 64) : static_cast<int>((ntok + 127) / 128);

    WsTmaArgs tp{};
    if (!make_ws_tmap(&tp.tm[0], act_grp, ntok, k_cols, use_64x128 ? 64u : 128u)) return false;
    int tile_cur = 0;
    for (int i = 0; i < nseg; ++i) {
        const WsTmaSegment& s = segs[i];
        if (!make_ws_tmap(&tp.tm[1 + i], s.w, s.rows, k_cols, 128u)) return false;
        const int seg_epi = (s.epi_override >= 0) ? s.epi_override : static_cast<int>(epi);
        tp.seg[i] = {
            (gsize == 1) ? static_cast<const float*>(s.w_scales) : nullptr,
            (gsize > 1) ? static_cast<const __half*>(s.w_scales) : nullptr,
            s.dst,
            s.ld_dst,
            s.out_scale,
            static_cast<int>(s.rows),
            static_cast<int>(scale_plane_ld(s.rows)),
            tile_cur,
            s.row_gate,
            seg_epi,
        };
        tile_cur += static_cast<int>((s.rows + 127) / 128);
    }
    tp.a_scale = reinterpret_cast<const float*>(static_cast<const uint8_t*>(act_grp) +
                                                code_plane_bytes_aligned(ntok, k_cols));
    tp.nseg = nseg;
    tp.ntok = static_cast<int>(ntok);
    tp.k_tiles = static_cast<int>(k_cols / 128);
    tp.a_sc_ld = static_cast<int>(act_scale_ld(ntok));
    tp.tok_tiles = tok_tiles;
    tp.total_tiles = total_tiles;

    const unsigned grid = static_cast<unsigned>(tok_tiles * total_tiles);
    if (gsize == 1) {
        if (use_64x128) {
            if (any_row_gate) {
                ws_tma_i8_seg_64x128_kernel<true><<<grid, 288, ws_smem_64x128_bytes(), cs(stream)>>>(tp);
            } else {
                ws_tma_i8_seg_64x128_kernel<false><<<grid, 288, ws_smem_64x128_bytes(), cs(stream)>>>(tp);
            }
        } else {
            if (any_row_gate) {
                ws_tma_i8_seg_kernel<3, 1, true><<<grid, 288, ws_smem_bytes<3, 1>(), cs(stream)>>>(tp);
            } else {
                ws_tma_i8_seg_kernel<3, 1, false><<<grid, 288, ws_smem_bytes<3, 1>(), cs(stream)>>>(tp);
            }
        }
    } else if (gsize == 128) {
        if (any_row_gate) {
            ws_tma_i8_seg_kernel<2, 128, true><<<grid, 288, ws_smem_bytes<2, 128>(), cs(stream)>>>(tp);
        } else {
            ws_tma_i8_seg_kernel<2, 128, false><<<grid, 288, ws_smem_bytes<2, 128>(), cs(stream)>>>(tp);
        }
    } else {
        if (any_row_gate) {
            ws_tma_i8_seg_kernel<2, 256, true><<<grid, 288, ws_smem_bytes<2, 256>(), cs(stream)>>>(tp);
        } else {
            ws_tma_i8_seg_kernel<2, 256, false><<<grid, 288, ws_smem_bytes<2, 256>(), cs(stream)>>>(tp);
        }
    }
    ck(cudaGetLastError(), "ws_tma_i8_seg_kernel");
    return true;
#endif
}

static void preload_ws_tma_cubins_impl() noexcept {
#ifdef STRATA_WS_TMA_I8_HAVE_HDR
    // Only preload WS-TMA cubins on SM90+ devices; strict no-op on sm_89 and older.
    if (!ws_tma_i8_device_supported()) return;
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(repack_w_per_row_kernel));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(repack_w_grp_kernel<128>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(repack_w_grp_kernel<256>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(quantize_f32_per_row_kernel<true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(quantize_f32_per_row_kernel<false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(repack_act_b32_per_row_kernel));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(repack_act_b32_grp_kernel<128>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(repack_act_b32_grp_kernel<256>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(ws_tma_i8_seg_kernel<3, 1, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(ws_tma_i8_seg_kernel<3, 1, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(ws_tma_i8_seg_kernel<2, 128, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(ws_tma_i8_seg_kernel<2, 128, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(ws_tma_i8_seg_kernel<2, 256, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(ws_tma_i8_seg_kernel<2, 256, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(ws_tma_i8_seg_64x128_kernel<false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(ws_tma_i8_seg_64x128_kernel<true>));
    (void) cudaGetLastError();
#endif
}

}  // namespace strata::poly::prefill_q8

namespace strata::poly::qwen4_preload_detail {
void preload_prefill_i8_ws_tma_sm120_cubins() noexcept { prefill_q8::preload_ws_tma_cubins_impl(); }
}  // namespace strata::poly::qwen4_preload_detail
