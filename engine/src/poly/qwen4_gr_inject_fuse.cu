// src/poly/qwen4_gr_inject_fuse.cu - Universal CUDA SM80+ fused Gated Residual (HC) residual update +
// per-stream RMSNorm + direct prefill_q8 activation planes + inline 4-row Q8_0 hc_*.inject dot product.
//
// Eliminates the redundant 3x DRAM reads of block_out (via 1 CTA/token SMEM staging) and the full
// gemm_cpasync<64,64,1> pass over [rows, 8192] q8_act for the tiny 34 KiB (4 x 256 x 34 B) Q8_0 inject matrix.
#include "qwen4_kernels.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    !defined(STRATA_POLY_NO_SM80_CUDA)

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace strata::poly {
namespace {

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

inline bool a16(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }
inline bool a4(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 3u) == 0u; }
inline bool a2(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 1u) == 0u; }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

template <bool WRITE_PREV, bool BO_BF16>
struct GrInjectSmem {
    float ss[4][8];
    float inj[4][8];
};

template <>
struct GrInjectSmem<true, true> {
    uint4 bo_bf16[256];
    float ss[4][8];
    float inj[4][8];
};

template <>
struct GrInjectSmem<true, false> {
    float4 bo_f32[512];
    float ss[4][8];
    float inj[4][8];
};

__device__ __forceinline__ float q4_sigmoid_sm80(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float2 q4_bf16x2_to_f32x2_sm80(uint32_t packed) {
    __nv_bfloat162 b2;
    memcpy(&b2, &packed, sizeof(b2));
    return __bfloat1622float2(b2);
}

__device__ __forceinline__ uint32_t q4_f32x2_to_bf16x2_rn_sm80(float lo, float hi) {
    const __nv_bfloat162 b2 = __float22bfloat162_rn(make_float2(lo, hi));
    uint32_t packed;
    memcpy(&packed, &b2, sizeof(packed));
    return packed;
}

__device__ __forceinline__ int8_t q4_q8p_quant_clamp_sm80(float v, float id) {
    if (isnan(v)) return 0;
    const float qf = fminf(fmaxf(rintf(v * id), -127.0f), 127.0f);
    return static_cast<int8_t>(__float2int_rn(qf));
}

__device__ __forceinline__ float warp_sum_sm80(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        v += __shfl_xor_sync(0xffffffffu, v, o);
    }
    return v;
}

__device__ __forceinline__ float sq_f4_pair_sm80(float4 a, float4 b) {
    float s = 0.0f;
    s = fmaf(a.x, a.x, s);
    s = fmaf(a.y, a.y, s);
    s = fmaf(a.z, a.z, s);
    s = fmaf(a.w, a.w, s);
    s = fmaf(b.x, b.x, s);
    s = fmaf(b.y, b.y, s);
    s = fmaf(b.z, b.z, s);
    s = fmaf(b.w, b.w, s);
    return s;
}

__device__ __forceinline__ float block_sum_8_tree_sm80(const float (&p)[8]) {
    // Matches qwen4.cu block_sum_256 warp_sum(4, 2, 1) reduction tree bit-for-bit.
    return ((p[0] + p[4]) + (p[2] + p[6])) + ((p[1] + p[5]) + (p[3] + p[7]));
}

__device__ __forceinline__ void emit_q8p_and_inject_sm80(
    const float4 (&v0)[4], const float4 (&v1)[4],
    const float* __restrict__ w_norm,
    const uint8_t* __restrict__ w_inj_bytes,
    float w_inject_scale,
    float inv,
    int8_t* __restrict__ codes,
    float* __restrict__ scales,
    float* __restrict__ out_inj,
    float (&inj_smem)[4][8],
    int t, int c, int gt, int tid, int warp, int lane,
    int rows, int64_t sc_ld) {
    const int sub4 = lane >> 2;
    const int sl = lane & 3;
    const unsigned mask4 = 0xfu << (sub4 * 4);
    const size_t row_off = (static_cast<size_t>(t) * 4u + static_cast<size_t>(c)) * 2048u;
    const float4* wn4 = reinterpret_cast<const float4*>(w_norm + static_cast<size_t>(c) * 2048u);

    float inj[4] = {0.0f, 0.0f, 0.0f, 0.0f};

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u4_idx = it * 64 + gt;
        const float4 w0 = __ldg(wn4 + 2 * u4_idx);
        const float4 w1 = __ldg(wn4 + 2 * u4_idx + 1);
        const float4 a0 = v0[it];
        const float4 a1 = v1[it];
        const float4 x0 = make_float4(a0.x * inv * w0.x, a0.y * inv * w0.y, a0.z * inv * w0.z, a0.w * inv * w0.w);
        const float4 x1 = make_float4(a1.x * inv * w1.x, a1.y * inv * w1.y, a1.z * inv * w1.z, a1.w * inv * w1.w);

        // 4 consecutive lanes x 8 consecutive elements = 32-element Q8 block kb.
        float amax = fmaxf(fmaxf(fmaxf(fabsf(x0.x), fabsf(x0.y)), fmaxf(fabsf(x0.z), fabsf(x0.w))),
                           fmaxf(fmaxf(fabsf(x1.x), fabsf(x1.y)), fmaxf(fabsf(x1.z), fabsf(x1.w))));
        amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 2));
        amax = fmaxf(amax, __shfl_xor_sync(mask4, amax, 1));
        const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;

        const char4 q0{q4_q8p_quant_clamp_sm80(x0.x, id), q4_q8p_quant_clamp_sm80(x0.y, id),
                       q4_q8p_quant_clamp_sm80(x0.z, id), q4_q8p_quant_clamp_sm80(x0.w, id)};
        const char4 q1{q4_q8p_quant_clamp_sm80(x1.x, id), q4_q8p_quant_clamp_sm80(x1.y, id),
                       q4_q8p_quant_clamp_sm80(x1.z, id), q4_q8p_quant_clamp_sm80(x1.w, id)};
        uint2 qpack;
        memcpy(&qpack.x, &q0, 4);
        memcpy(&qpack.y, &q1, 4);
        *reinterpret_cast<uint2*>(codes + row_off + static_cast<size_t>(u4_idx) * 8u) = qpack;

        const int kb = c * 64 + it * 16 + (gt >> 2);
        if (sl == 0) {
            scales[static_cast<size_t>(kb) * static_cast<size_t>(sc_ld) + static_cast<size_t>(t)] = d;
        }

        const int32_t aq0 = static_cast<int32_t>(qpack.x);
        const int32_t aq1 = static_cast<int32_t>(qpack.y);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            // Q8_0 block is 34 bytes (2-byte aligned): uint16_t half scale at [0], int8_t qs[32] at [1..16].
            const uint16_t* wblk = reinterpret_cast<const uint16_t*>(
                w_inj_bytes + (static_cast<size_t>(j) * 256u + static_cast<size_t>(kb)) * 34u);
            const uint32_t wq0 = static_cast<uint32_t>(__ldg(wblk + (1 + sl * 4))) |
                                 (static_cast<uint32_t>(__ldg(wblk + (2 + sl * 4))) << 16);
            const uint32_t wq1 = static_cast<uint32_t>(__ldg(wblk + (3 + sl * 4))) |
                                 (static_cast<uint32_t>(__ldg(wblk + (4 + sl * 4))) << 16);
            int32_t dp = __dp4a(aq0, static_cast<int32_t>(wq0), __dp4a(aq1, static_cast<int32_t>(wq1), 0));
            dp += __shfl_xor_sync(mask4, dp, 2);
            dp += __shfl_xor_sync(mask4, dp, 1);
            if (sl == 0) {
                const float wd = __half2float(__ushort_as_half(__ldg(wblk)));
                inj[j] = fmaf(static_cast<float>(dp), d * wd, inj[j]);
            }
        }
    }

    // Reduce inj[0..3] across the 8 blocks/warp (only sl == 0 lanes hold non-zero partials) and 8 warps/CTA.
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        float v = inj[j];
        v += __shfl_xor_sync(0xffffffffu, v, 16);
        v += __shfl_xor_sync(0xffffffffu, v, 8);
        v += __shfl_xor_sync(0xffffffffu, v, 4);
        if (lane == 0) inj_smem[j][warp] = v;
    }
    __syncthreads();
    if (tid < 4) {
        float sum = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) sum += inj_smem[tid][w];
        out_inj[static_cast<size_t>(t) * 4u + static_cast<size_t>(tid)] =
            (w_inject_scale == 1.0f) ? sum : (sum * w_inject_scale);
    }

    // Zero-pad scale tail rows [rows, sc_ld) across all 256 blocks (one block per thread).
    const size_t k_base = static_cast<size_t>(tid) * static_cast<size_t>(sc_ld);
    for (int64_t rr = static_cast<int64_t>(rows) + static_cast<int64_t>(t); rr < sc_ld; rr += rows) {
        scales[k_base + static_cast<size_t>(rr)] = 0.0f;
    }
}

#endif  // __CUDA_ARCH__ >= 800

template <bool WRITE_PREV>
__global__ void __launch_bounds__(256)
q4_gr_norm_rs_q8_planes_inject_f32_kernel(float* __restrict__ r,
                                          const float* __restrict__ block_out,
                                          const float* __restrict__ prev_inject,
                                          const float* __restrict__ w_norm,
                                          const uint8_t* __restrict__ w_inj_bytes,
                                          float w_inject_scale,
                                          float* __restrict__ rs,
                                          float* __restrict__ out_inj,
                                          int8_t* __restrict__ codes,
                                          float* __restrict__ scales,
                                          int rows, int64_t sc_ld, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ GrInjectSmem<WRITE_PREV, false> smem;
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid >> 6;
    const int gt = tid & 63;
    const int w_in_c = (tid >> 5) & 1;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (WRITE_PREV) {
        const float4* bo4 = reinterpret_cast<const float4*>(block_out + static_cast<size_t>(t) * 2048u);
        smem.bo_f32[tid] = bo4[tid];
        smem.bo_f32[tid + 256] = bo4[tid + 256];
        __syncthreads();
    }

    const size_t row_off = (static_cast<size_t>(t) * 4u + static_cast<size_t>(c)) * 2048u;
    float4* rf4 = reinterpret_cast<float4*>(r + row_off);
    const float gw =
        WRITE_PREV ? (2.0f * q4_sigmoid_sm80(prev_inject[static_cast<size_t>(t) * 4u + static_cast<size_t>(c)] / 4.0f))
                   : 0.0f;

    float4 v0[4];
    float4 v1[4];

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u4_idx = it * 64 + gt;
        float4 a0 = rf4[2 * u4_idx];
        float4 a1 = rf4[2 * u4_idx + 1];
        if constexpr (WRITE_PREV) {
            const float4 b0 = smem.bo_f32[2 * u4_idx];
            const float4 b1 = smem.bo_f32[2 * u4_idx + 1];
            a0.x = fmaf(b0.x, gw, a0.x);
            a0.y = fmaf(b0.y, gw, a0.y);
            a0.z = fmaf(b0.z, gw, a0.z);
            a0.w = fmaf(b0.w, gw, a0.w);
            a1.x = fmaf(b1.x, gw, a1.x);
            a1.y = fmaf(b1.y, gw, a1.y);
            a1.z = fmaf(b1.z, gw, a1.z);
            a1.w = fmaf(b1.w, gw, a1.w);
            rf4[2 * u4_idx] = a0;
            rf4[2 * u4_idx + 1] = a1;
        }
        v0[it] = a0;
        v1[it] = a1;
    }

    // Match q4_gr_norm_rs_q8_planes_kernel's exact 256-thread virtual-warp reduction tree (0-ULP bit-exact):
    // vt = 2*gt (even) pairs r4[vt] with r4[vt+256] (v0[it_lo] with v0[it_lo+2]),
    // vt = 2*gt+1 (odd) pairs r4[vt] with r4[vt+256] (v1[it_lo] with v1[it_lo+2]).
    const unsigned mask16 = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
#pragma unroll
    for (int it_lo = 0; it_lo < 2; ++it_lo) {
        float se = sq_f4_pair_sm80(v0[it_lo], v0[it_lo + 2]);
        float so = sq_f4_pair_sm80(v1[it_lo], v1[it_lo + 2]);
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) {
            se += __shfl_xor_sync(mask16, se, o);
            so += __shfl_xor_sync(mask16, so, o);
        }
        const float ws = se + so;
        if ((lane & 15) == 0) {
            smem.ss[c][it_lo * 4 + w_in_c * 2 + (lane >> 4)] = ws;
        }
    }
    __syncthreads();
    const float total_ss = block_sum_8_tree_sm80(smem.ss[c]);
    const float inv = rsqrtf(total_ss / 2048.0f + eps);
    if (gt == 0) rs[static_cast<size_t>(t) * 4u + static_cast<size_t>(c)] = inv;

    emit_q8p_and_inject_sm80(v0, v1, w_norm, w_inj_bytes, w_inject_scale, inv,
                             codes, scales, out_inj, smem.inj,
                             t, c, gt, tid, warp, lane, rows, sc_ld);
#else
    (void) r; (void) block_out; (void) prev_inject; (void) w_norm; (void) w_inj_bytes;
    (void) w_inject_scale; (void) rs; (void) out_inj; (void) codes; (void) scales;
    (void) rows; (void) sc_ld; (void) eps;
#endif
}

template <bool WRITE_PREV, bool BO_BF16, bool INIT_FROM_F32_R>
__global__ void __launch_bounds__(256)
q4_gr_norm_rs_q8_planes_inject_bf16_kernel(uint16_t* __restrict__ r_bf16,
                                           const float* __restrict__ r_f32_init,
                                           const void* __restrict__ block_out,
                                           const float* __restrict__ prev_inject,
                                           const float* __restrict__ w_norm,
                                           const uint8_t* __restrict__ w_inj_bytes,
                                           float w_inject_scale,
                                           float* __restrict__ rs,
                                           float* __restrict__ out_inj,
                                           int8_t* __restrict__ codes,
                                           float* __restrict__ scales,
                                           int rows, int64_t sc_ld, float eps) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ GrInjectSmem<WRITE_PREV, BO_BF16> smem;
    const int t = static_cast<int>(blockIdx.x);
    const int tid = static_cast<int>(threadIdx.x);
    const int c = tid >> 6;
    const int gt = tid & 63;
    const int w_in_c = (tid >> 5) & 1;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    if constexpr (WRITE_PREV) {
        if constexpr (BO_BF16) {
            const uint4* bo_u4 = reinterpret_cast<const uint4*>(
                reinterpret_cast<const uint16_t*>(block_out) + static_cast<size_t>(t) * 2048u);
            smem.bo_bf16[tid] = bo_u4[tid];
        } else {
            const float4* bo4 = reinterpret_cast<const float4*>(
                reinterpret_cast<const float*>(block_out) + static_cast<size_t>(t) * 2048u);
            smem.bo_f32[tid] = bo4[tid];
            smem.bo_f32[tid + 256] = bo4[tid + 256];
        }
        __syncthreads();
    }

    const size_t row_off = (static_cast<size_t>(t) * 4u + static_cast<size_t>(c)) * 2048u;
    uint4* r_u4 = reinterpret_cast<uint4*>(r_bf16 + row_off);
    const float gw =
        WRITE_PREV ? (2.0f * q4_sigmoid_sm80(prev_inject[static_cast<size_t>(t) * 4u + static_cast<size_t>(c)] / 4.0f))
                   : 0.0f;

    float4 v0[4];
    float4 v1[4];

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int u4_idx = it * 64 + gt;
        float4 a0, a1;
        if constexpr (INIT_FROM_F32_R) {
            const float4* rf4 = reinterpret_cast<const float4*>(r_f32_init + row_off);
            a0 = rf4[2 * u4_idx];
            a1 = rf4[2 * u4_idx + 1];
            r_u4[u4_idx] = make_uint4(q4_f32x2_to_bf16x2_rn_sm80(a0.x, a0.y),
                                      q4_f32x2_to_bf16x2_rn_sm80(a0.z, a0.w),
                                      q4_f32x2_to_bf16x2_rn_sm80(a1.x, a1.y),
                                      q4_f32x2_to_bf16x2_rn_sm80(a1.z, a1.w));
        } else {
            const uint4 r_raw = r_u4[u4_idx];
            const float2 rv01 = q4_bf16x2_to_f32x2_sm80(r_raw.x);
            const float2 rv23 = q4_bf16x2_to_f32x2_sm80(r_raw.y);
            const float2 rv45 = q4_bf16x2_to_f32x2_sm80(r_raw.z);
            const float2 rv67 = q4_bf16x2_to_f32x2_sm80(r_raw.w);
            a0 = make_float4(rv01.x, rv01.y, rv23.x, rv23.y);
            a1 = make_float4(rv45.x, rv45.y, rv67.x, rv67.y);
        }

        if constexpr (WRITE_PREV) {
            float4 b0, b1;
            if constexpr (BO_BF16) {
                const uint4 br = smem.bo_bf16[u4_idx];
                const float2 bf01 = q4_bf16x2_to_f32x2_sm80(br.x);
                const float2 bf23 = q4_bf16x2_to_f32x2_sm80(br.y);
                const float2 bf45 = q4_bf16x2_to_f32x2_sm80(br.z);
                const float2 bf67 = q4_bf16x2_to_f32x2_sm80(br.w);
                b0 = make_float4(bf01.x, bf01.y, bf23.x, bf23.y);
                b1 = make_float4(bf45.x, bf45.y, bf67.x, bf67.y);
            } else {
                b0 = smem.bo_f32[2 * u4_idx];
                b1 = smem.bo_f32[2 * u4_idx + 1];
            }
            a0.x = fmaf(b0.x, gw, a0.x);
            a0.y = fmaf(b0.y, gw, a0.y);
            a0.z = fmaf(b0.z, gw, a0.z);
            a0.w = fmaf(b0.w, gw, a0.w);
            a1.x = fmaf(b1.x, gw, a1.x);
            a1.y = fmaf(b1.y, gw, a1.y);
            a1.z = fmaf(b1.z, gw, a1.z);
            a1.w = fmaf(b1.w, gw, a1.w);
            r_u4[u4_idx] = make_uint4(q4_f32x2_to_bf16x2_rn_sm80(a0.x, a0.y),
                                      q4_f32x2_to_bf16x2_rn_sm80(a0.z, a0.w),
                                      q4_f32x2_to_bf16x2_rn_sm80(a1.x, a1.y),
                                      q4_f32x2_to_bf16x2_rn_sm80(a1.z, a1.w));
        }

        v0[it] = a0;
        v1[it] = a1;
        // Match q4_gr_norm_rs_q8_planes_bf16_kernel's exact 8-warp block_sum_256 reduction tree (0-ULP bit-exact):
        // u4_idx = (it*2 + w_in_c)*32 + lane maps directly onto virtual warp (it*2 + w_in_c), lane.
        const float ws = warp_sum_sm80(sq_f4_pair_sm80(a0, a1));
        if (lane == 0) smem.ss[c][it * 2 + w_in_c] = ws;
    }

    __syncthreads();
    const float total_ss = block_sum_8_tree_sm80(smem.ss[c]);
    const float inv = rsqrtf(total_ss / 2048.0f + eps);
    if (gt == 0) rs[static_cast<size_t>(t) * 4u + static_cast<size_t>(c)] = inv;

    emit_q8p_and_inject_sm80(v0, v1, w_norm, w_inj_bytes, w_inject_scale, inv,
                             codes, scales, out_inj, smem.inj,
                             t, c, gt, tid, warp, lane, rows, sc_ld);
#else
    (void) r_bf16; (void) r_f32_init; (void) block_out; (void) prev_inject; (void) w_norm;
    (void) w_inj_bytes; (void) w_inject_scale; (void) rs; (void) out_inj; (void) codes;
    (void) scales; (void) rows; (void) sc_ld; (void) eps;
#endif
}

bool device_is_sm80() noexcept {
    // Never swallow a pre-existing sticky CUDA error.
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    static std::atomic<int> known[64];
    const int cached = known[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;

    int maj = 0;
    if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (maj < 8) {
        known[dev].store(1, std::memory_order_release);
        return false;
    }

    auto check_fn = [&](auto fn) noexcept -> int {
        cudaFuncAttributes fa{};
        const cudaError_t err = cudaFuncGetAttributes(&fa, fn);
        if (err == cudaErrorStreamCaptureUnsupported) {
            // Transient during CUDA Graph capture before first warm-up: do not cache failure.
            (void) cudaGetLastError();
            return 0;
        }
        if (err != cudaSuccess) {
            (void) cudaGetLastError();
            return -1;
        }
        return (fa.ptxVersion >= 80 && fa.binaryVersion >= 80) ? 1 : -1;
    };

    const int checks[6] = {
        check_fn(q4_gr_norm_rs_q8_planes_inject_f32_kernel<false>),
        check_fn(q4_gr_norm_rs_q8_planes_inject_f32_kernel<true>),
        check_fn(q4_gr_norm_rs_q8_planes_inject_bf16_kernel<false, false, false>),
        check_fn(q4_gr_norm_rs_q8_planes_inject_bf16_kernel<true, false, false>),
        check_fn(q4_gr_norm_rs_q8_planes_inject_bf16_kernel<true, true, false>),
        check_fn(q4_gr_norm_rs_q8_planes_inject_bf16_kernel<false, false, true>),
    };
    for (int st : checks) {
        if (st == 0) return false;
        if (st < 0) {
            known[dev].store(1, std::memory_order_release);
            return false;
        }
    }
    known[dev].store(2, std::memory_order_release);
    return true;
}

}  // namespace

bool q4_gr_norm_rs_q8_planes_inject(float* r, const float* block_out, const float* prev_inject,
                                    const float* w_norm, const void* w_inject_q8_0, float w_inject_scale,
                                    float* rs, float* out_inj, void* q8_act,
                                    int n_embd, int hc, int rows, float eps, void* stream) {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    if (n_embd != 2048 || hc != 4 || rows <= 0) return false;
    if (!r || !w_norm || !w_inject_q8_0 || !rs || !out_inj || !q8_act) return false;
    if (block_out != nullptr && !prev_inject) return false;
    if (!a16(r) || !a16(w_norm) || !a16(q8_act) || (block_out != nullptr && !a16(block_out))) return false;
    if (!a2(w_inject_q8_0) || !a4(rs) || !a4(out_inj) || (block_out != nullptr && !a4(prev_inject))) return false;
    if (!device_is_sm80()) return false;

    const int64_t sc_ld = (static_cast<int64_t>(rows) + 127) & ~int64_t(127);
    const size_t sc_off = (static_cast<size_t>(rows) * 8192u + 15u) & ~size_t(15u);
    int8_t* codes = static_cast<int8_t*>(q8_act);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(q8_act) + sc_off);
    const uint8_t* w_inj_bytes = static_cast<const uint8_t*>(w_inject_q8_0);

    const dim3 grid(static_cast<unsigned>(rows));
    const dim3 block(256);
    if (block_out != nullptr) {
        q4_gr_norm_rs_q8_planes_inject_f32_kernel<true><<<grid, block, 0, cs(stream)>>>(
            r, block_out, prev_inject, w_norm, w_inj_bytes, w_inject_scale,
            rs, out_inj, codes, scales, rows, sc_ld, eps);
    } else {
        q4_gr_norm_rs_q8_planes_inject_f32_kernel<false><<<grid, block, 0, cs(stream)>>>(
            r, nullptr, nullptr, w_norm, w_inj_bytes, w_inject_scale,
            rs, out_inj, codes, scales, rows, sc_ld, eps);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

bool q4_gr_norm_rs_q8_planes_bf16_inject(uint16_t* r_bf16, const float* r_f32_init, const void* block_out,
                                         bool bo_bf16, const float* prev_inject, const float* w_norm,
                                         const void* w_inject_q8_0, float w_inject_scale,
                                         float* rs, float* out_inj, void* q8_act,
                                         int n_embd, int hc, int rows, float eps, void* stream) {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    if (n_embd != 2048 || hc != 4 || rows <= 0) return false;
    if (!r_bf16 || !w_norm || !w_inject_q8_0 || !rs || !out_inj || !q8_act) return false;
    if (r_f32_init != nullptr && block_out != nullptr) return false;
    if (block_out != nullptr && !prev_inject) return false;
    if (!a16(r_bf16) || !a16(w_norm) || !a16(q8_act) ||
        (r_f32_init != nullptr && !a16(r_f32_init)) ||
        (block_out != nullptr && !a16(block_out))) {
        return false;
    }
    if (!a2(w_inject_q8_0) || !a4(rs) || !a4(out_inj) || (block_out != nullptr && !a4(prev_inject))) return false;
    if (!device_is_sm80()) return false;

    const int64_t sc_ld = (static_cast<int64_t>(rows) + 127) & ~int64_t(127);
    const size_t sc_off = (static_cast<size_t>(rows) * 8192u + 15u) & ~size_t(15u);
    int8_t* codes = static_cast<int8_t*>(q8_act);
    float* scales = reinterpret_cast<float*>(static_cast<uint8_t*>(q8_act) + sc_off);
    const uint8_t* w_inj_bytes = static_cast<const uint8_t*>(w_inject_q8_0);

    const dim3 grid(static_cast<unsigned>(rows));
    const dim3 block(256);
    if (r_f32_init != nullptr) {
        q4_gr_norm_rs_q8_planes_inject_bf16_kernel<false, false, true><<<grid, block, 0, cs(stream)>>>(
            r_bf16, r_f32_init, nullptr, nullptr, w_norm, w_inj_bytes, w_inject_scale,
            rs, out_inj, codes, scales, rows, sc_ld, eps);
    } else if (block_out != nullptr) {
        if (bo_bf16) {
            q4_gr_norm_rs_q8_planes_inject_bf16_kernel<true, true, false><<<grid, block, 0, cs(stream)>>>(
                r_bf16, nullptr, block_out, prev_inject, w_norm, w_inj_bytes, w_inject_scale,
                rs, out_inj, codes, scales, rows, sc_ld, eps);
        } else {
            q4_gr_norm_rs_q8_planes_inject_bf16_kernel<true, false, false><<<grid, block, 0, cs(stream)>>>(
                r_bf16, nullptr, block_out, prev_inject, w_norm, w_inj_bytes, w_inject_scale,
                rs, out_inj, codes, scales, rows, sc_ld, eps);
        }
    } else {
        q4_gr_norm_rs_q8_planes_inject_bf16_kernel<false, false, false><<<grid, block, 0, cs(stream)>>>(
            r_bf16, nullptr, nullptr, nullptr, w_norm, w_inj_bytes, w_inject_scale,
            rs, out_inj, codes, scales, rows, sc_ld, eps);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

}  // namespace strata::poly

#else

namespace strata::poly {

bool q4_gr_norm_rs_q8_planes_inject(float*, const float*, const float*, const float*, const void*, float,
                                    float*, float*, void*, int, int, int, float, void*) {
    return false;
}

bool q4_gr_norm_rs_q8_planes_bf16_inject(uint16_t*, const float*, const void*, bool, const float*, const float*,
                                         const void*, float, float*, float*, void*, int, int, int, float, void*) {
    return false;
}

}  // namespace strata::poly

#endif
