// src/poly/qwen4_qsa_score_f16acc_ada.cu - CUDA Ada (sm_89) FP16-acc QSA prompt scorer
// (QT=64, 512 threads, 32 KiB XOR-swizzled SMEM, ldmatrix.x4, full-rate 311 TF/s mma.m16n8k16.f16,
// overflow/underflow-safe query prescaling, 1-wave exact-fit grid, 0 B extra VRAM, CUDA Graph safe).
#include "qwen4_qsa_score_f16acc_ada.hpp"

#if !defined(STRATA_NO_GPU) && !defined(STRATA_POLY_NO_SM80_CUDA) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)

#include "cuda_tier_query.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstddef>
#include <cstdint>

namespace strata::poly {
namespace {

constexpr int IDX_DIM = 128;
constexpr int IDX_HEADS = 4;
constexpr int ADA_QT = 64;
constexpr int ADA_NB = 64;
constexpr int ADA_THREADS = 512;
constexpr int ADA_SMEM = 2 * ADA_NB * IDX_DIM * static_cast<int>(sizeof(uint16_t));  // 32,768 B

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

// -1 = auto (tier whitelist + STRATA_CUDA_AUTOTUNE), 0 = force off, 1 = force on.
std::atomic<int> g_f16acc_ada_override{-1};

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ float sel_neg_inf() { return -__int_as_float(0x7f800000); }

__device__ __forceinline__ int swz_off(int row, int col) {
    return row * IDX_DIM + (((col >> 3) ^ (row & 7)) << 3) + (col & 7);
}

__device__ __forceinline__ uint32_t f16x2_cvt(float lo, float hi) {
    uint32_t r;
    asm("cvt.rn.f16x2.f32 %0, %1, %2;" : "=r"(r) : "f"(hi), "f"(lo));
    return r;
}

__device__ __forceinline__ void ldsm4(uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3,
                                      const void* smem) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(sa));
}

__device__ __forceinline__ void mma_f16_acc_sel(uint32_t* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}

__device__ __forceinline__ float clamp_f16(float x) {
    return fminf(fmaxf(x, -65504.0f), 65504.0f);
}

__device__ __forceinline__ uint32_t hmax2_zero(uint32_t x) {
    uint32_t r;
    const uint32_t z = 0u;
    asm("max.f16x2 %0, %1, %2;" : "=r"(r) : "r"(x), "r"(z));
    return r;
}
#endif

// SM80+/Ada FP16-acc QSA prompt scorer:
//   - ADA_QT = 64 queries/CTA (16 warps x 4 queries/warp, 16 query-head rows/warp), ADA_NB = 64 blocks/stage
//   - 128 FLOP/B arithmetic intensity vs FP32 idx_pool (2x vs QT=32), 0 B extra VRAM, CUDA Graph safe
//   - Per-head prescale (max_abs_q -> 0.5f) + key clamp [-65504, 65504] + FP32 4-head reduction eliminates
//     FP16 overflow/underflow, cross-head scale imbalance, and 0 * Inf = NaN key poisoning
//   - Double-buffered XOR-swizzled 32 KiB SMEM + ldmatrix.x4 + full-rate 311 TF/s mma.m16n8k16.f16
//   - Separate post-loop -INF masked tail preserves 100% API compatibility with zero hot-loop branch penalty
template <bool TWO_SEG>
__global__ void __launch_bounds__(ADA_THREADS, 1)
block_scores_f16acc_ada_kernel(const float* __restrict__ idx_q,
                               const float* __restrict__ idx_pool,
                               const float* __restrict__ pfx_idx_pool,
                               int pfx_blocks,
                               float* __restrict__ score,
                               int score_stride,
                               int max_blocks,
                               int idx_block,
                               long long pos,
                               int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    if constexpr (!TWO_SEG) {
        (void) pfx_idx_pool;
        (void) pfx_blocks;
    }
    extern __shared__ __align__(16) uint16_t ksm[];
    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int q0 = static_cast<int>(blockIdx.x) * ADA_QT;
    if (q0 >= rows) return;
    const int q_end = (q0 + ADA_QT < rows) ? (q0 + ADA_QT) : rows;
    const long long hi_num = pos + static_cast<long long>(q_end);
    const int64_t hi_clamped = hi_num > 0LL ? static_cast<int64_t>(hi_num / static_cast<long long>(idx_block))
                                            : static_cast<int64_t>(0);
    const int64_t hi = (hi_clamped < static_cast<int64_t>(max_blocks))
                           ? hi_clamped
                           : static_cast<int64_t>(max_blocks);
    const int64_t first = static_cast<int64_t>(blockIdx.y) * ADA_NB;
    const int64_t stride = static_cast<int64_t>(gridDim.y) * ADA_NB;
    const float inv_sqrt_d = rsqrtf(static_cast<float>(IDX_DIM));
    const float NEG = sel_neg_inf();

    int64_t b0 = first;
    if (b0 < hi) {
        uint32_t qa[IDX_DIM / 16][4];
        int64_t nbid[2];
        int qrow[2];
        float inv_scale[2];
#pragma unroll
        for (int half = 0; half < 2; ++half) {
            const int r = warp * 16 + gid + half * 8;
            qrow[half] = q0 + (r >> 2);
            const long long pv = pos + static_cast<long long>(qrow[half]) + 1LL;
            const int64_t raw_nb = (qrow[half] < rows && pv > 0LL)
                                       ? static_cast<int64_t>(pv / static_cast<long long>(idx_block))
                                       : static_cast<int64_t>(0);
            nbid[half] = (raw_nb < static_cast<int64_t>(max_blocks)) ? raw_nb : static_cast<int64_t>(max_blocks);
            const float* const qp =
                idx_q + static_cast<size_t>(qrow[half] < rows ? qrow[half] : 0) * IDX_HEADS * IDX_DIM +
                static_cast<size_t>(r & 3) * IDX_DIM;
            float2 vals[IDX_DIM / 16][2];
            float amax = 0.0f;
#pragma unroll
            for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
                for (int col = 0; col < 2; ++col) {
                    float2 v = make_float2(0.f, 0.f);
                    if (qrow[half] < rows) v = *reinterpret_cast<const float2*>(qp + k * 16 + lid * 2 + col * 8);
                    vals[k][col] = v;
                    amax = fmaxf(amax, fmaxf(fabsf(v.x), fabsf(v.y)));
                }
            }
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 1));
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, 2));
            const float q_scale = (amax > 1e-30f) ? (0.5f / amax) : 0.0f;
            inv_scale[half] = (amax > 1e-30f) ? (amax * (2.0f * inv_sqrt_d)) : 0.0f;
#pragma unroll
            for (int k = 0; k < IDX_DIM / 16; ++k) {
#pragma unroll
                for (int col = 0; col < 2; ++col) {
                    qa[k][half + 2 * col] = f16x2_cvt(vals[k][col].x * q_scale, vals[k][col].y * q_scale);
                }
            }
        }

        constexpr int PF = (ADA_NB * IDX_DIM / 4) / ADA_THREADS;  // 4 float4s per thread
        float4 pf[PF];
        auto load = [&](int64_t stage_b0) {
#pragma unroll
            for (int i = 0; i < PF; ++i) {
                const int e = i * ADA_THREADS + t;
                const int row = e / (IDX_DIM / 4);
                const int c = (e % (IDX_DIM / 4)) * 4;
                const int64_t idx_b = stage_b0 + row;
                if (idx_b < hi) {
                    if constexpr (TWO_SEG) {
                        const float* const rp =
                            (idx_b < static_cast<int64_t>(pfx_blocks))
                                ? (pfx_idx_pool + static_cast<size_t>(idx_b) * IDX_DIM)
                                : (idx_pool + static_cast<size_t>(idx_b - pfx_blocks) * IDX_DIM);
                        pf[i] = __ldg(reinterpret_cast<const float4*>(rp + c));
                    } else {
                        pf[i] = __ldg(reinterpret_cast<const float4*>(idx_pool + static_cast<size_t>(idx_b) * IDX_DIM + c));
                    }
                } else {
                    pf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
                }
            }
        };
        auto store = [&](int buf_idx) {
            uint16_t* const dst = ksm + buf_idx * (ADA_NB * IDX_DIM);
#pragma unroll
            for (int i = 0; i < PF; ++i) {
                const int e = i * ADA_THREADS + t;
                const int row = e / (IDX_DIM / 4);
                const int c = (e % (IDX_DIM / 4)) * 4;
                *reinterpret_cast<uint2*>(dst + swz_off(row, c)) = make_uint2(
                    f16x2_cvt(clamp_f16(pf[i].x), clamp_f16(pf[i].y)),
                    f16x2_cvt(clamp_f16(pf[i].z), clamp_f16(pf[i].w)));
            }
        };

        load(b0);
        store(0);
        __syncthreads();

        const int ld_row_off = ((lane >> 4) & 1) * 8 + (lane & 7);
        const int ld_col_off = ((lane >> 3) & 1) * 8;

        int buf = 0;
        for (; b0 < hi; b0 += stride) {
            const bool more = (b0 + stride < hi);
            if (more) load(b0 + stride);
            const uint16_t* const keys = ksm + buf * (ADA_NB * IDX_DIM);
            uint32_t acc[ADA_NB / 8][2];
#pragma unroll
            for (int n = 0; n < ADA_NB / 8; ++n) acc[n][0] = acc[n][1] = 0u;

#pragma unroll
            for (int k = 0; k < IDX_DIM / 16; ++k) {
                const int kc = k * 16 + ld_col_off;
#pragma unroll
                for (int n = 0; n < ADA_NB / 8; n += 2) {
                    uint32_t b00, b01, b10, b11;
                    ldsm4(b00, b01, b10, b11, keys + swz_off(n * 8 + ld_row_off, kc));
                    mma_f16_acc_sel(acc[n], qa[k], b00, b01);
                    mma_f16_acc_sel(acc[n + 1], qa[k], b10, b11);
                }
            }

#pragma unroll
            for (int n = 0; n < ADA_NB / 8; ++n) {
                const bool odd_h = (gid & 1) != 0;
                const int64_t b = b0 + static_cast<int64_t>(n) * 8 + static_cast<int64_t>(lid) * 2 + (gid & 1);
#pragma unroll
                for (int half = 0; half < 2; ++half) {
                    const uint32_t hr = hmax2_zero(acc[n][half]);
                    const float2 f2 = __half22float2(*reinterpret_cast<const __half2*>(&hr));
                    const float v0 = f2.x * inv_scale[half];
                    const float v1 = f2.y * inv_scale[half];
                    // 2-shuffle transposed FP32 4-head reduction: (gid&1)==0 accumulates b+0, (gid&1)==1 accumulates b+1.
                    float s = (odd_h ? v1 : v0) + __shfl_xor_sync(0xffffffffu, odd_h ? v0 : v1, 4);
                    s += __shfl_xor_sync(0xffffffffu, s, 8);
                    if ((gid & 2) == 0 && qrow[half] < rows && b < static_cast<int64_t>(max_blocks)) {
                        score[static_cast<size_t>(qrow[half]) * static_cast<size_t>(score_stride) +
                              static_cast<size_t>(b)] = (b < nbid[half]) ? s : NEG;
                    }
                }
            }

            if (more) {
                store(1 - buf);
                __syncthreads();
                buf = 1 - buf;
            }
        }
    }

    // Post-loop masked tail [b0, max_blocks) -> -INF (exact contract with block_scores_bf16_kernel).
    for (; b0 < static_cast<int64_t>(max_blocks); b0 += stride) {
        const int64_t rem = static_cast<int64_t>(max_blocks) - b0;
        const int nb_here =
            static_cast<int>(rem < static_cast<int64_t>(ADA_NB) ? rem : static_cast<int64_t>(ADA_NB));
        const int q_cnt = q_end - q0;
        for (int e = t; e < q_cnt * nb_here; e += ADA_THREADS) {
            const int qr = e / nb_here;
            const int bc = e - qr * nb_here;
            score[static_cast<size_t>(q0 + qr) * static_cast<size_t>(score_stride) +
                  static_cast<size_t>(b0 + bc)] = NEG;
        }
    }
#else
    (void) idx_q;
    (void) idx_pool;
    (void) pfx_idx_pool;
    (void) pfx_blocks;
    (void) score;
    (void) score_stride;
    (void) max_blocks;
    (void) idx_block;
    (void) pos;
    (void) rows;
    __trap();
#endif
}

bool is_capture_error(cudaError_t e) noexcept {
    return e == cudaErrorStreamCaptureUnsupported || e == cudaErrorStreamCaptureInvalidated ||
           e == cudaErrorStreamCaptureImplicit || e == cudaErrorStreamCaptureIsolation;
}

bool f16acc_ada_device_ready(cudaStream_t st, int& dev_out, int& sms_out) noexcept {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        cudaGetLastError();
        return false;
    }
    dev_out = dev;
    static std::atomic<int> state[64];  // 0 = unknown, 1 = ready, -1 = unsupported
    static std::atomic<int> sm_count[64];
    int cur = state[dev].load(std::memory_order_acquire);
    if (cur == 0) {
        // Never query driver attributes during stream capture: fail closed without poisoning state[dev].
        cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
        if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
            cudaGetLastError();
            return false;
        }
        int maj = 0;
        int sms = 0;
        const cudaError_t e_maj = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
        if (is_capture_error(e_maj)) {
            cudaGetLastError();
            return false;
        }
        bool ok = (e_maj == cudaSuccess) && maj >= 8;
        if (ok) {
            cudaFuncAttributes fa0{}, fa1{};
            const cudaError_t e0 = cudaFuncGetAttributes(&fa0, block_scores_f16acc_ada_kernel<false>);
            if (is_capture_error(e0)) {
                cudaGetLastError();
                return false;
            }
            const cudaError_t e1 =
                (e0 == cudaSuccess) ? cudaFuncGetAttributes(&fa1, block_scores_f16acc_ada_kernel<true>) : e0;
            if (is_capture_error(e1)) {
                cudaGetLastError();
                return false;
            }
            ok = (e0 == cudaSuccess && e1 == cudaSuccess) &&
                 (fa0.ptxVersion >= 80 && fa0.binaryVersion >= 80) &&
                 (fa1.ptxVersion >= 80 && fa1.binaryVersion >= 80);
        }
        if (ok) {
            const cudaError_t e_sms = cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
            if (is_capture_error(e_sms)) {
                cudaGetLastError();
                return false;
            }
            if (e_sms != cudaSuccess || sms <= 0) {
                cudaGetLastError();
                sms = 64;
            }
            sm_count[dev].store(sms, std::memory_order_relaxed);
        }
        cudaGetLastError();
        cur = ok ? 1 : -1;
        state[dev].store(cur, std::memory_order_release);
    }
    if (cur <= 0) return false;
    sms_out = sm_count[dev].load(std::memory_order_relaxed);
    return sms_out > 0;
}

bool validate_pool_ptrs(const float* idx_pool, const float* pfx_pool, int pfx_blocks, int conv_blocks,
                        const float*& norm_pfx, int& norm_pfx_blocks) noexcept {
    if (conv_blocks < 0 || pfx_blocks < 0) return false;
    if (pfx_blocks > 0 && !pfx_pool) return false;
    const bool two_seg = (pfx_pool != nullptr && pfx_blocks > 0);
    if (two_seg && (reinterpret_cast<uintptr_t>(pfx_pool) & 15u) != 0u) return false;
    if (conv_blocks > 0 && !idx_pool && (!two_seg || conv_blocks > pfx_blocks)) return false;
    if (idx_pool && (reinterpret_cast<uintptr_t>(idx_pool) & 15u) != 0u) return false;
    norm_pfx = two_seg ? pfx_pool : nullptr;
    norm_pfx_blocks = two_seg ? pfx_blocks : 0;
    return true;
}

// 1-wave exact-fit stripes chooser for 1-CTA/SM (512-thread) kernels: picks floor(sms/tiles) vs ceil
// by highest SM wave fill ratio (stripes * tiles) / (waves * sms), capped at max(1, stages / 8).
int pick_stripes_w1_fit(int tiles, int stages, int sms) noexcept {
    const int s_lo = std::max(1, sms / tiles);
    const int s_hi = s_lo + 1;
    const int w_lo = (s_lo * tiles + sms - 1) / sms;
    const int w_hi = (s_hi * tiles + sms - 1) / sms;
    const int64_t lhs = static_cast<int64_t>(s_hi) * static_cast<int64_t>(tiles) * static_cast<int64_t>(w_lo);
    const int64_t rhs = static_cast<int64_t>(s_lo) * static_cast<int64_t>(tiles) * static_cast<int64_t>(w_hi);
    int stripes = (lhs > rhs) ? s_hi : s_lo;
    const int max_s = std::max(1, stages / 8);
    if (stripes > max_s) stripes = max_s;
    if (stripes < 1) stripes = 1;
    return stripes;
}

}  // namespace

bool q4_qsa_score_f16acc_ada_enabled() noexcept {
    const int ov = g_f16acc_ada_override.load(std::memory_order_acquire);
    if (ov == 0) return false;
    if (ov > 0) return true;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return STRATA_CUDA_TIER_BOOL("cuda_qsa_bscores_f16acc");
}

bool q4_qsa_score_f16acc_ada_ready(void* stream) noexcept {
    if (!q4_qsa_score_f16acc_ada_enabled()) return false;
    int dev = -1;
    int sms = 0;
    return f16acc_ada_device_ready(cs(stream), dev, sms);
}

void q4_qsa_score_f16acc_ada_override(int mode) noexcept {
    g_f16acc_ada_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_release);
}

void q4_qsa_score_f16acc_ada_preload() noexcept {
    int dev = -1;
    int sms = 0;
    (void) f16acc_ada_device_ready(nullptr, dev, sms);
}

bool q4_qsa_score_f16acc_ada_try(const float* idx_q, const float* idx_pool,
                                 const float* pfx_pool, int pfx_blocks,
                                 float* score, int score_stride,
                                 int max_blocks, int idx_heads, int idx_dim, int idx_block,
                                 int64_t pos, int rows, void* stream, const long long* at) noexcept {
    if (!q4_qsa_score_f16acc_ada_enabled()) return false;
    if (at != nullptr) return false;
    if (rows <= 16 || max_blocks <= 0 || idx_heads != IDX_HEADS || idx_dim != IDX_DIM || idx_block <= 0) return false;
    if (score_stride < max_blocks || !idx_q || !score) return false;
    if ((reinterpret_cast<uintptr_t>(idx_q) & 15u) != 0u) return false;

    const int64_t hi_num = pos + static_cast<int64_t>(rows);
    const int64_t hi_nv = hi_num > 0 ? (hi_num / static_cast<int64_t>(idx_block)) : int64_t(0);
    const int conv_blocks = static_cast<int>(
        std::clamp<int64_t>(hi_nv, static_cast<int64_t>(0), static_cast<int64_t>(max_blocks)));

    const float* norm_pfx = nullptr;
    int norm_pfx_blocks = 0;
    if (!validate_pool_ptrs(idx_pool, pfx_pool, pfx_blocks, conv_blocks, norm_pfx, norm_pfx_blocks)) return false;

    const cudaStream_t st = cs(stream);
    int dev = -1;
    int sms = 0;
    if (!f16acc_ada_device_ready(st, dev, sms)) return false;

    const int tiles = (rows + ADA_QT - 1) / ADA_QT;
    const int stages = (max_blocks + ADA_NB - 1) / ADA_NB;
    const int stripes = pick_stripes_w1_fit(tiles, stages, sms);
    // Tile-first grid: concurrent query tiles share each key stripe in L2 (0-ULP identical).
    const dim3 grid(static_cast<unsigned>(tiles), static_cast<unsigned>(stripes));

    if (norm_pfx != nullptr) {
        block_scores_f16acc_ada_kernel<true><<<grid, ADA_THREADS, ADA_SMEM, st>>>(
            idx_q, idx_pool, norm_pfx, norm_pfx_blocks, score, score_stride, max_blocks,
            idx_block, static_cast<long long>(pos), rows);
    } else {
        block_scores_f16acc_ada_kernel<false><<<grid, ADA_THREADS, ADA_SMEM, st>>>(
            idx_q, idx_pool, nullptr, 0, score, score_stride, max_blocks,
            idx_block, static_cast<long long>(pos), rows);
    }
    if (cudaGetLastError() != cudaSuccess) return false;
    return true;
}

}  // namespace strata::poly

#endif
