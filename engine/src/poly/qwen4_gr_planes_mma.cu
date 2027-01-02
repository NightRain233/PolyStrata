// src/poly/qwen4_gr_planes_mma.cu - Opt-in CUDA SM80+ q8_planes INT8 Tensor Core Gated Residual (HC/GR) kernels
// for Qwen4 (STRATA_POLY_CUDA_GR_PLANES_MMA=1, default OFF).
//
// Zero register spills, PDL-compatible, and CUDA-Graph capturable.
#define STRATA_Q81_FASTMATH_DIV 1
#include "cuda_batch_mtp_policy.hpp"
#include "cuda_cpasync_ca.hpp"
#include "cuda_tier_query.hpp"
#include "cuda_sm120_decode_opt_policy.hpp"
#include "poly_env.hpp"
#include "qwen4_gr_planes_mma.hpp"

#include "prefill_q8_gemm.hpp"

#if defined(__CUDACC__) && !defined(STRATA_USE_HIP) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__) && \
    !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)

#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <vector>
#if defined(__linux__)
#include <unistd.h>
#endif

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void launched(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

struct alignas(4) Q81B {
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(Q81B) == 36 && alignof(Q81B) == 4 && offsetof(Q81B, qs) == 4, "Q81B layout");

__device__ __forceinline__ float gr_sigmoid(float x) {
    return 1.0f / (1.0f + expf(-x));
}

__device__ __forceinline__ float f4_at(float4 v, int i) {
    return i == 0 ? v.x : (i == 1 ? v.y : (i == 2 ? v.z : v.w));
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <bool USE_CA = false>
__device__ __forceinline__ void cp16(void* smem, const void* gmem, bool pred = true) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sa), "l"(gmem), "r"(pred ? 16 : 0) : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(sa), "l"(gmem), "r"(pred ? 16 : 0) : "memory");
    }
}

__device__ __forceinline__ void cp8(void* smem, const void* gmem, bool pred = true) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n"
                 :: "r"(sa), "l"(gmem), "r"(pred ? 8 : 0) : "memory");
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ void ldsm4(uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3, const void* smem) {
    const uint32_t sa = static_cast<uint32_t>(__cvta_generic_to_shared(smem));
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(a0), "=r"(a1), "=r"(a2), "=r"(a3)
                 : "r"(sa));
}

__device__ __forceinline__ void mma_s8(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                       uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
                 : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ uint4 ld_v4_cs_gr(const void* ptr) {
    uint4 r;
    asm volatile("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r.x), "=r"(r.y), "=r"(r.z), "=r"(r.w)
                 : "l"(ptr));
    return r;
}

__device__ __forceinline__ uint32_t atomic_inc_acq_rel_gpu_gr(uint32_t* addr) {
    uint32_t old;
    asm volatile("atom.global.acq_rel.gpu.add.u32 %0, [%1], 1;" : "=r"(old) : "l"(addr) : "memory");
    return old;
}

__device__ __forceinline__ float ld_rel_gpu_f32_gr(const float* ptr) {
    float v;
    asm volatile("ld.global.relaxed.gpu.f32 %0, [%1];" : "=f"(v) : "l"(ptr) : "memory");
    return v;
}

__device__ __forceinline__ void st_rel_gpu_f32_gr(float* ptr, float v) {
    asm volatile("st.global.relaxed.gpu.f32 [%0], %1;" :: "l"(ptr), "f"(v) : "memory");
}

__device__ __forceinline__ void st_rel_gpu_u32_gr(uint32_t* ptr, uint32_t v) {
    asm volatile("st.global.relaxed.gpu.u32 [%0], %1;" :: "l"(ptr), "r"(v) : "memory");
}

__device__ __forceinline__ float warp_sum_gr(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
#endif

// ---- Zero-part 1-launch GR Down (+Inject) + SiLU(/hc) + Q8_1 for Linux RTX 4090 D (sm_89, 114 SMs, 20..28 GiB) ----
// 130 CTAs x 2 output rows/CTA (260 rows), 256 threads (8 warps), coalesced Q8_0 DP4A streaming read,
// zero split-K part buffer, zero second kernel launch; 8 blk_done flags self-reset to 0 by the 16th CTA.
template <int RM>
__global__ void __launch_bounds__(256)
gr_down_2row_130cta_q8_kernel(const int8_t* __restrict__ w_codes, const __half* __restrict__ w_scales,
                              const Q81B* x_, uint32_t* __restrict__ blk_done,
                              float* __restrict__ lo, Q81B* __restrict__ lo_xq, float* __restrict__ inject) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int kHcDim = 8192;
    constexpr int kHcLr = 256;
    constexpr int kHC = 4;
    constexpr int kNb = kHcDim >> 5;  // 256
    constexpr int kWP = 8;

    pdl_wait();
    const Q81B* STRATA_PDL_RESTRICT x = x_;

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int bid = int(blockIdx.x);
    const int r0 = bid * 2;
    const int r1 = r0 + 1;

    const int8_t* wc0 = w_codes + static_cast<size_t>(r0) * kHcDim;
    const int8_t* wc1 = w_codes + static_cast<size_t>(r1) * kHcDim;
    const __half* ws0 = w_scales + static_cast<size_t>(r0) * kNb;
    const __half* ws1 = w_scales + static_cast<size_t>(r1) * kNb;

    float acc0[RM] = {};
    float acc1[RM] = {};
#pragma unroll
    for (int p = 0; p < 2; ++p) {
        const int seg = p * kWP + wp;
        const int byte_off = seg * 512 + lane * 16;
        const int kb = seg * 16 + (lane >> 1);
        const int qoff = (lane & 1) * 16;

        const uint4 w0 = ld_v4_cs_gr(wc0 + byte_off);
        const uint4 w1 = ld_v4_cs_gr(wc1 + byte_off);
        const float s0 = __half2float(__ldg(ws0 + kb));
        const float s1 = __half2float(__ldg(ws1 + kb));

#pragma unroll
        for (int m = 0; m < RM; ++m) {
            const Q81B* blk = x + static_cast<size_t>(m) * kNb + kb;
            const float dx = __low2float(__ldg(&blk->ds));
            const int32_t* qp = reinterpret_cast<const int32_t*>(blk->qs + qoff);
            const int x0 = __ldg(qp + 0);
            const int x1 = __ldg(qp + 1);
            const int x2 = __ldg(qp + 2);
            const int x3 = __ldg(qp + 3);
            int d0 = 0, d1 = 0;
            d0 = __dp4a(static_cast<int>(w0.x), x0, d0);
            d0 = __dp4a(static_cast<int>(w0.y), x1, d0);
            d0 = __dp4a(static_cast<int>(w0.z), x2, d0);
            d0 = __dp4a(static_cast<int>(w0.w), x3, d0);
            d1 = __dp4a(static_cast<int>(w1.x), x0, d1);
            d1 = __dp4a(static_cast<int>(w1.y), x1, d1);
            d1 = __dp4a(static_cast<int>(w1.z), x2, d1);
            d1 = __dp4a(static_cast<int>(w1.w), x3, d1);
            acc0[m] = fmaf(s0 * dx, float(d0), acc0[m]);
            acc1[m] = fmaf(s1 * dx, float(d1), acc1[m]);
        }
    }

    __shared__ float s_red[2][RM][kWP];
#pragma unroll
    for (int m = 0; m < RM; ++m) {
        const float v0 = warp_sum_gr(acc0[m]);
        const float v1 = warp_sum_gr(acc1[m]);
        if (lane == 0) {
            s_red[0][m][wp] = v0;
            s_red[1][m][wp] = v1;
        }
    }
    __syncthreads();

    if (wp < 2 && lane < RM) {
        const int gr = r0 + wp;
        float s = 0.0f;
#pragma unroll
        for (int w = 0; w < kWP; ++w) s += s_red[wp][lane][w];
        if (gr >= kHcLr) {
            inject[static_cast<size_t>(lane) * kHC + (gr - kHcLr)] = s;
        } else {
            const float v = s * (1.0f / float(kHC));
            const float y = v * gr_sigmoid(v);
            st_rel_gpu_f32_gr(lo + static_cast<size_t>(lane) * kHcLr + gr, y);
        }
    }

    if (r0 >= kHcLr) {
        pdl_trigger();
        return;
    }
    __shared__ bool s_is_last;
    __syncthreads();
    const int blk = r0 >> 5;  // 0..7 (16 CTAs per 32-row Q8_1 block)
    if (tid == 0) {
        const uint32_t old = atomic_inc_acq_rel_gpu_gr(blk_done + blk);
        s_is_last = (old == 15u);
        if (s_is_last) st_rel_gpu_u32_gr(blk_done + blk, 0u);
    }
    __syncthreads();
    if (s_is_last) {
        constexpr int n_lo_blks = kHcLr >> 5;
        for (int col = wp; col < RM; col += kWP) {
            const int gr = (blk << 5) + lane;
            const float y = ld_rel_gpu_f32_gr(lo + static_cast<size_t>(col) * kHcLr + gr);
            float amax = fabsf(y);
            float sum = y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            Q81B* dst = lo_xq + static_cast<size_t>(col) * n_lo_blks + blk;
            dst->qs[lane] = strata::kernels::q8_1_quant(y, d, amax);
            if (lane == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
        }
    }
    pdl_trigger();
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w_codes; (void) w_scales; (void) x_; (void) blk_done;
    (void) lo; (void) lo_xq; (void) inject;
#endif
}

void launch_gr_down_2row_130cta(int rows, const int8_t* w_codes, const __half* w_scales,
                                const Q81B* x, uint32_t* blk_done,
                                float* lo, Q81B* lo_xq, float* inject, cudaStream_t stream) {
    switch (rows) {
    case 1:
        launch_pdl(gr_down_2row_130cta_q8_kernel<1>, dim3(130u), dim3(256u), 0, stream,
                   w_codes, w_scales, x, blk_done, lo, lo_xq, inject);
        break;
    case 2:
        launch_pdl(gr_down_2row_130cta_q8_kernel<2>, dim3(130u), dim3(256u), 0, stream,
                   w_codes, w_scales, x, blk_done, lo, lo_xq, inject);
        break;
    case 3:
        launch_pdl(gr_down_2row_130cta_q8_kernel<3>, dim3(130u), dim3(256u), 0, stream,
                   w_codes, w_scales, x, blk_done, lo, lo_xq, inject);
        break;
    default:
        launch_pdl(gr_down_2row_130cta_q8_kernel<4>, dim3(130u), dim3(256u), 0, stream,
                   w_codes, w_scales, x, blk_done, lo, lo_xq, inject);
        break;
    }
}

struct GrDown2RowDoneSlot {
    int dev = -1;
    cudaStream_t st = nullptr;
    uint32_t* ptr = nullptr;
};

constexpr size_t kMaxGrDown2RowDonePerDev = 64u;
std::atomic<int8_t> g_sm89_24g_114sm[64] = {};
std::atomic<uint64_t> g_gr_down_2row_launches{0};
std::mutex g_gr_down_2row_done_mu;
std::vector<GrDown2RowDoneSlot> g_gr_down_2row_done_slots;

inline bool ranges_overlap_gr(const void* a, size_t ab, const void* b, size_t bb) noexcept {
    if (!a || !b || ab == 0u || bb == 0u) return false;
    const uintptr_t a0 = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b0 = reinterpret_cast<uintptr_t>(b);
    if (a0 > UINTPTR_MAX - ab || b0 > UINTPTR_MAX - bb) return true;
    return a0 < b0 + bb && b0 < a0 + ab;
}

bool stream_is_capturing_gr(cudaStream_t st) noexcept {
#if defined(CUDART_VERSION) && CUDART_VERSION >= 10000
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &status) != cudaSuccess) {
        (void) cudaGetLastError();
        return true;  // fail closed
    }
    return status != cudaStreamCaptureStatusNone;
#else
    (void) st;
    return false;
#endif
}

bool is_sm89_24g_linux_114sm(int dev, cudaStream_t st) noexcept {
#if defined(__linux__)
    if (dev < 0 || dev >= 64) return false;
    const int8_t cur = g_sm89_24g_114sm[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
    if (::access("/dev/dxg", F_OK) == 0) {
        g_sm89_24g_114sm[dev].store(int8_t{-1}, std::memory_order_release);
        return false;
    }
    if (stream_is_capturing_gr(st)) return false;
    cudaDeviceProp prop{};
    if (cudaGetDeviceProperties(&prop, dev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;  // do not cache transient query failure
    }
    constexpr size_t k20GiB = static_cast<size_t>(20) << 30;
    constexpr size_t k28GiB = static_cast<size_t>(28) << 30;
    const bool ok = (prop.major == 8 && prop.minor == 9 &&
                     prop.multiProcessorCount == 114 &&
                     prop.totalGlobalMem >= k20GiB && prop.totalGlobalMem <= k28GiB);
    g_sm89_24g_114sm[dev].store(ok ? int8_t{1} : int8_t{-1}, std::memory_order_release);
    return ok;
#else
    (void) dev;
    (void) st;
    return false;
#endif
}

uint32_t* ensure_gr_down_2row_done(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 64) return nullptr;
    {
        std::lock_guard<std::mutex> lock(g_gr_down_2row_done_mu);
        size_t dev_count = 0;
        for (const auto& s : g_gr_down_2row_done_slots) {
            if (s.dev == dev) {
                if (s.st == st) return s.ptr;
                ++dev_count;
            }
        }
        if (dev_count >= kMaxGrDown2RowDonePerDev) return nullptr;
    }
    if (stream_is_capturing_gr(st)) return nullptr;

    uint32_t* ptr = nullptr;
    if (cudaMalloc(&ptr, 8u * sizeof(uint32_t)) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    if (cudaMemsetAsync(ptr, 0, 8u * sizeof(uint32_t), st) != cudaSuccess ||
        cudaStreamSynchronize(st) != cudaSuccess) {
        (void) cudaGetLastError();
        if (cudaFree(ptr) != cudaSuccess) (void) cudaGetLastError();
        return nullptr;
    }

    uint32_t* chosen = ptr;
    bool drop_ptr = false;
    {
        std::lock_guard<std::mutex> lock(g_gr_down_2row_done_mu);
        size_t dev_count = 0;
        for (const auto& s : g_gr_down_2row_done_slots) {
            if (s.dev == dev) {
                if (s.st == st) {
                    chosen = s.ptr;
                    drop_ptr = true;
                    break;
                }
                ++dev_count;
            }
        }
        if (!drop_ptr) {
            if (dev_count >= kMaxGrDown2RowDonePerDev) {
                chosen = nullptr;
                drop_ptr = true;
            } else {
                try {
                    g_gr_down_2row_done_slots.push_back(GrDown2RowDoneSlot{dev, st, ptr});
                } catch (...) {
                    chosen = nullptr;
                    drop_ptr = true;
                }
            }
        }
    }
    if (drop_ptr) {
        if (cudaFree(ptr) != cudaSuccess) (void) cudaGetLastError();
    }
    return chosen;
}

// ---- Stage 1: q8_planes INT8 TC GR Down (+Inject) Split-K Kernel ----
// 16 output rows/CTA, COLS = 8 * CT * CG tokens, NS-stage cp.async pipeline (128 K-elements / 4 Q8 blocks per step).
// Writes deterministic partial sums to part[((col * split_k + sk) * n_out) + gr].

template <int CT, int CG, int NS>
constexpr int kDownSmemBytes() {
    constexpr int COLS = 8 * CT * CG;
    constexpr int STR = 144;
    constexpr int SB = (16 + COLS) * STR + 16 * 8;
    return NS * SB + (4 * COLS + 64) * static_cast<int>(sizeof(float));
}

template <int CT, int CG, int NS, bool COL_X_MAJOR = false, bool USE_CA = false>
__global__ void __launch_bounds__(32 * CG, 2)
q4_gr_down_q8p_splitk_kernel(const int8_t* __restrict__ w_codes, const __half* __restrict__ w_scales,
                             const Q81B* x_, float* part_,
                             int n_out, int hc_dim, int rows, int split_k) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int COLS = 8 * CT * CG;
    constexpr int NT = 32 * CG;
    constexpr int STR = 144;
    constexpr int SB = (16 + COLS) * STR + 16 * 8;
    extern __shared__ __align__(128) uint8_t smem[];

    pdl_wait();
    const Q81B* STRATA_PDL_RESTRICT x = x_;
    float* __restrict__ part = part_;

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int row0 = (COL_X_MAJOR ? int(blockIdx.y) : int(blockIdx.x)) * 16;
    const int sk = COL_X_MAJOR ? int(blockIdx.z) : int(blockIdx.y);
    const int nb = hc_dim >> 5;
    const int steps_total = nb >> 2;
    const int steps_per_sk = steps_total / split_k;
    const int st0 = sk * steps_per_sk;
    const int st1 = st0 + steps_per_sk;
    const int c0 = (COL_X_MAJOR ? int(blockIdx.x) : int(blockIdx.z)) * COLS;
    const int nc = min(COLS, rows - c0);
    if (nc <= 0) {
        pdl_trigger();
        return;
    }

    const uint8_t* xb = reinterpret_cast<const uint8_t*>(x + (size_t) c0 * (size_t) nb);
    const int r_valid_max = n_out - 1;
    __shared__ const int8_t* s_wc[16];
    __shared__ const __half* s_ws[16];
    if (tid < 16) {
        const int rr = min(row0 + tid, r_valid_max);
        s_wc[tid] = w_codes + (size_t) rr * (size_t) hc_dim;
        s_ws[tid] = w_scales + (size_t) rr * (size_t) nb;
    }
    __syncthreads();

    constexpr int AP = (9 * COLS + NT - 1) / NT;
    int aoff[AP], adst[AP];
#pragma unroll
    for (int j = 0; j < AP; ++j) {
        const int i = tid + j * NT;
        const int c = i / 9;
        const int p = i - 9 * c;
        aoff[j] = (c < nc) ? (c * nb * 36 + p * 16) : -1;
        adst[j] = (16 + c) * STR + p * 16;
    }

    auto issue = [&](int st, int slot) {
        uint8_t* sm = smem + slot * SB;
#pragma unroll
        for (int i = tid; i < 128; i += NT) {
            cp16<USE_CA>(sm + (i >> 3) * STR + (i & 7) * 16, s_wc[i >> 3] + st * 128 + (i & 7) * 16);
        }
        if (tid < 16) cp8(sm + (16 + COLS) * STR + tid * 8, s_ws[tid] + st * 4);
#pragma unroll
        for (int j = 0; j < AP; ++j) {
            if (aoff[j] >= 0) cp16<USE_CA>(sm + adst[j], xb + aoff[j] + st * 144);
        }
        cp_commit();
    };

    // Always emit exactly NS commits during priming so cp_wait<NS - 1>() tracks the exact stage on tail steps.
#pragma unroll
    for (int j = 0; j < NS; ++j) {
        if (st0 + j < st1) issue(st0 + j, j);
        else cp_commit();
    }

    float acc[4][CT][4] = {};
    float* const dxf = reinterpret_cast<float*>(smem + NS * SB);
    float* const dwf = dxf + 4 * COLS;

    for (int st = st0; st < st1; ++st) {
        const int loc = st - st0;
        const uint8_t* sm = smem + (loc % NS) * SB;
        cp_wait<NS - 1>();
        __syncthreads();
        const uint8_t* wsm = sm;
        const uint8_t* xs = sm + 16 * STR;
        const __half* scs = reinterpret_cast<const __half*>(sm + (16 + COLS) * STR);
        for (int i = tid; i < 4 * COLS; i += NT) {
            const int c = i >> 2;
            const int kb = i & 3;
            dxf[kb * COLS + c] = (c < nc)
                ? __low2float(*reinterpret_cast<const __half2*>(xs + c * STR + kb * 36))
                : 0.0f;
        }
        for (int i = tid; i < 64; i += NT) dwf[i] = __half2float(scs[i]);
        __syncthreads();

        const float4 sga = *reinterpret_cast<const float4*>(dwf + g * 4);
        const float4 sgb = *reinterpret_cast<const float4*>(dwf + (g + 8) * 4);
        const uint8_t* wl = wsm + ((lane & 7) + ((lane >> 3) & 1) * 8) * STR + (lane >> 4) * 16;

#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0, a1, a2, a3;
            ldsm4(a0, a1, a2, a3, wl + kb * 32);
            const float da = f4_at(sga, kb);
            const float db = f4_at(sgb, kb);
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int cb = 8 * CT * wp + 8 * ct;
                const bool cg_ok = (cb + g < nc);
                const uint8_t* xg = xs + (cb + g) * STR + kb * 36 + 4 + 4 * t;
                const uint32_t b0 = cg_ok ? *reinterpret_cast<const uint32_t*>(xg) : 0u;
                const uint32_t b1 = cg_ok ? *reinterpret_cast<const uint32_t*>(xg + 16) : 0u;
                const float2 dx = *reinterpret_cast<const float2*>(dxf + kb * COLS + cb + 2 * t);
                int d[4];
                mma_s8(d, a0, a1, a2, a3, b0, b1);
                acc[kb][ct][0] = fmaf(da * dx.x, float(d[0]), acc[kb][ct][0]);
                acc[kb][ct][1] = fmaf(da * dx.y, float(d[1]), acc[kb][ct][1]);
                acc[kb][ct][2] = fmaf(db * dx.x, float(d[2]), acc[kb][ct][2]);
                acc[kb][ct][3] = fmaf(db * dx.y, float(d[3]), acc[kb][ct][3]);
            }
        }
        __syncthreads();
        if (st + NS < st1) issue(st + NS, loc % NS);
        else cp_commit();
    }
    cp_wait<0>();

#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int gr = row0 + g + 8 * (q >> 1);
            const int col = 8 * CT * wp + 8 * ct + 2 * t + (q & 1);
            if (gr < n_out && col < nc) {
                const float v = (acc[0][ct][q] + acc[1][ct][q]) + (acc[2][ct][q] + acc[3][ct][q]);
                part[((size_t) (c0 + col) * (size_t) split_k + (size_t) sk) * (size_t) n_out + (size_t) gr] = v;
            }
        }
    }
    pdl_trigger();
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w_codes; (void) w_scales; (void) x_; (void) part_;
    (void) n_out; (void) hc_dim; (void) rows; (void) split_k;
#endif
}

// ---- Stage 2: Deterministic Split-K Reduce + SiLU(/hc) + Optional Q8_1 Quant ----

template <bool QUANT>
__global__ void __launch_bounds__(32)
q4_gr_down_q8p_reduce_silu_q8_kernel(const float* part_, float* lo_, Q81B* lo_xq_,
                                     float* inject_, int n_out, int hc_lr, int hc, int split_k) {
    pdl_wait();
    const float* STRATA_PDL_RESTRICT part = part_;
    float* __restrict__ lo = lo_;
    Q81B* __restrict__ lo_xq = lo_xq_;
    float* __restrict__ inject = inject_;

    const int blk = int(blockIdx.x);
    const int col = int(blockIdx.y);
    const int lane = int(threadIdx.x);
    const int n_lo_blks = hc_lr >> 5;
    const float* pbase = part + (size_t) col * (size_t) split_k * (size_t) n_out;

    if (blk >= n_lo_blks) {
        if (lane < hc && inject != nullptr) {
            float s = 0.0f;
            for (int sk = 0; sk < split_k; ++sk) s += pbase[(size_t) sk * (size_t) n_out + (size_t) (hc_lr + lane)];
            inject[(size_t) col * (size_t) hc + (size_t) lane] = s;
        }
        pdl_trigger();
        return;
    }

    const int gr = (blk << 5) + lane;
    float s = 0.0f;
    for (int sk = 0; sk < split_k; ++sk) s += pbase[(size_t) sk * (size_t) n_out + (size_t) gr];
    const float v = s * (1.0f / float(hc));
    const float y = v * gr_sigmoid(v);
    lo[(size_t) col * (size_t) hc_lr + (size_t) gr] = y;

    if constexpr (QUANT) {
        float amax = fabsf(y);
        float sum = y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            sum += __shfl_xor_sync(0xffffffffu, sum, o);
        }
        const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
        Q81B* dst = lo_xq + (size_t) col * (size_t) n_lo_blks + (size_t) blk;
        dst->qs[lane] = strata::kernels::q8_1_quant(y, d, amax);
        if (lane == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
    }
    pdl_trigger();
}

// ---- Stage 3: q8_planes INT8 TC GR Up + Sigmoid Gate + Stream Mean + Inline Q8_1 Quant ----
// 32 output embd rows/CTA (n_embd / 32 CTAs), 256 threads = 8 warps (2 row-halves x 4 HC streams), hc == 4, hc_lr == 256.

template <int CT>
constexpr int kUpSmemBytes() {
    constexpr int COLS = 8 * CT;
    constexpr int STR = 144;
    constexpr int W_SB = 128 * STR + 128 * 8;  // 19,456 B per K-half stage
    return 2 * W_SB + COLS * 288 + 8 * COLS * static_cast<int>(sizeof(float));
}

template <int CT, bool USE_CA = false>
__global__ void __launch_bounds__(256, 2)
q4_gr_up_q8p_32row_q8_kernel(const int8_t* __restrict__ w_codes, const __half* __restrict__ w_scales,
                             const Q81B* lo_xq_, const float* xn_,
                             float* mixed_, Q81B* mixed_xq_,
                             int n_embd, int rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int COLS = 8 * CT;
    constexpr int STR = 144;
    constexpr int W_SB = 128 * STR + 128 * 8;
    extern __shared__ __align__(128) uint8_t smem[];

    pdl_wait();
    const Q81B* STRATA_PDL_RESTRICT lo_xq = lo_xq_;
    const float* STRATA_PDL_RESTRICT xn = xn_;
    float* __restrict__ mixed = mixed_;
    Q81B* __restrict__ mixed_xq = mixed_xq_;

    const int tid = int(threadIdx.x);
    const int wp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int t = lane & 3;
    const int sc_w = wp & 3;   // HC stream 0..3
    const int rh_w = wp >> 2;  // row half 0..1 (0..15 or 16..31)
    const int d0 = int(blockIdx.x) * 32;
    const int c0 = int(blockIdx.y) * COLS;
    const int nc = min(COLS, rows - c0);
    if (nc <= 0) {
        pdl_trigger();
        return;
    }

    uint8_t* w_buf[2] = {smem, smem + W_SB};
    uint8_t* x_buf = smem + 2 * W_SB;
    float* dxf = reinterpret_cast<float*>(x_buf + COLS * 288);

    const uint8_t* xb = reinterpret_cast<const uint8_t*>(lo_xq + (size_t) c0 * 8u);
    const int x_chunks = nc * 18;
    for (int i = tid; i < x_chunks; i += 256) cp16<USE_CA>(x_buf + i * 16, xb + i * 16);

    auto issue_w = [&](int kh, int slot) {
        uint8_t* dst = w_buf[slot];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int idx = tid + j * 256;
            const int rw = idx >> 3;
            const int ch = idx & 7;
            const int sc = rw >> 5;
            const int dr = rw & 31;
            const size_t row_id = (size_t) sc * (size_t) n_embd + (size_t) (d0 + dr);
            cp16<USE_CA>(dst + rw * STR + ch * 16, w_codes + row_id * 256u + (size_t) kh * 128u + (size_t) ch * 16u);
        }
        if (tid < 128) {
            const int sc = tid >> 5;
            const int dr = tid & 31;
            const size_t row_id = (size_t) sc * (size_t) n_embd + (size_t) (d0 + dr);
            cp8(dst + 128 * STR + tid * 8, w_scales + row_id * 8u + (size_t) kh * 4u);
        }
        cp_commit();
    };

    issue_w(0, 0);
    issue_w(1, 1);

    float acc[CT][4] = {};
    cp_wait<1>();
    __syncthreads();
    for (int i = tid; i < nc * 8; i += 256) {
        const int c = i >> 3;
        const int kb = i & 7;
        dxf[kb * COLS + c] = __low2float(*reinterpret_cast<const __half2*>(x_buf + c * 288 + kb * 36));
    }
    __syncthreads();

#pragma unroll
    for (int kh = 0; kh < 2; ++kh) {
        if (kh == 1) {
            cp_wait<0>();
            __syncthreads();
        }
        const int rw_base = sc_w * 32 + rh_w * 16;
        const uint8_t* wsm = w_buf[kh] + rw_base * STR;
        const __half* scs = reinterpret_cast<const __half*>(w_buf[kh] + 128 * STR) + rw_base * 4;
        const uint8_t* wl = wsm + ((lane & 7) + ((lane >> 3) & 1) * 8) * STR + (lane >> 4) * 16;
#pragma unroll
        for (int kb = 0; kb < 4; ++kb) {
            uint32_t a0, a1, a2, a3;
            ldsm4(a0, a1, a2, a3, wl + kb * 32);
            const float da = __half2float(scs[g * 4 + kb]);
            const float db = __half2float(scs[(g + 8) * 4 + kb]);
            const int k_abs = kh * 4 + kb;
#pragma unroll
            for (int ct = 0; ct < CT; ++ct) {
                const int cb = 8 * ct;
                const uint8_t* xg = x_buf + (cb + g) * 288 + k_abs * 36 + 4 + 4 * t;
                const uint32_t b0 = (cb + g < nc) ? *reinterpret_cast<const uint32_t*>(xg) : 0u;
                const uint32_t b1 = (cb + g < nc) ? *reinterpret_cast<const uint32_t*>(xg + 16) : 0u;
                const float dx0 = (cb + 2 * t < nc) ? dxf[k_abs * COLS + cb + 2 * t] : 0.0f;
                const float dx1 = (cb + 2 * t + 1 < nc) ? dxf[k_abs * COLS + cb + 2 * t + 1] : 0.0f;
                int d[4];
                mma_s8(d, a0, a1, a2, a3, b0, b1);
                acc[ct][0] = fmaf(da * dx0, float(d[0]), acc[ct][0]);
                acc[ct][1] = fmaf(da * dx1, float(d[1]), acc[ct][1]);
                acc[ct][2] = fmaf(db * dx0, float(d[2]), acc[ct][2]);
                acc[ct][3] = fmaf(db * dx1, float(d[3]), acc[ct][3]);
            }
        }
    }
    __syncthreads();

    // Reuse SMEM for [4][COLS][32] FP32 stream reduction + fused inline warp Q8_1 quantization.
    float* sm_mix = reinterpret_cast<float*>(smem);
#pragma unroll
    for (int ct = 0; ct < CT; ++ct) {
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            const int er = rh_w * 16 + g + 8 * (q >> 1);
            const int ec = 8 * ct + 2 * t + (q & 1);
            if (ec < nc) {
                const float xv = xn[((size_t) (c0 + ec) * 4u + (size_t) sc_w) * (size_t) n_embd + (size_t) (d0 + er)];
                sm_mix[(sc_w * COLS + ec) * 32 + er] = xv * gr_sigmoid(acc[ct][q]);
            }
        }
    }
    __syncthreads();

    const int n_blk_out = n_embd >> 5;
    for (int ec = wp; ec < nc; ec += 8) {
        const float y = ((sm_mix[(0 * COLS + ec) * 32 + lane] + sm_mix[(1 * COLS + ec) * 32 + lane]) +
                         (sm_mix[(2 * COLS + ec) * 32 + lane] + sm_mix[(3 * COLS + ec) * 32 + lane])) *
                        0.25f;
        mixed[(size_t) (c0 + ec) * (size_t) n_embd + (size_t) (d0 + lane)] = y;
        if (mixed_xq != nullptr) {
            float amax = fabsf(y);
            float sum = y;
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) {
                amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
                sum += __shfl_xor_sync(0xffffffffu, sum, o);
            }
            const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
            Q81B* dst = mixed_xq + (size_t) (c0 + ec) * (size_t) n_blk_out + (size_t) blockIdx.x;
            dst->qs[lane] = strata::kernels::q8_1_quant(y, d, amax);
            if (lane == 0) dst->ds = strata::kernels::q8_1_ds(d, sum);
        }
    }
    pdl_trigger();
#elif defined(__CUDA_ARCH__)
    __trap();
#else
    (void) w_codes; (void) w_scales; (void) lo_xq_; (void) xn_;
    (void) mixed_; (void) mixed_xq_; (void) n_embd; (void) rows;
#endif
}

// ---- Device Capability & SMEM Opt-In State ----

std::atomic<int> g_override{-1};
std::atomic<int> g_dev_supported[64] = {};

// 3-state per-device SMEM opt-in cache: 0 = untested, 1 = ok, -1 = failed (never retries inside graph capture).
// Index 0 = USE_CA=false (default cg), index 1 = USE_CA=true (opt-in STRATA_POLY_Q8P_WIDE_TC=ca).
std::atomic<int8_t> g_dn8_ready[2][64] = {};
std::atomic<int8_t> g_dn16_ready[2][64] = {};
std::atomic<int8_t> g_dn32_ready[2][64] = {};
std::atomic<int8_t> g_dn64_ready[2][64] = {};
std::atomic<int8_t> g_dn64_xmajor_ready[2][64] = {};
std::atomic<int8_t> g_up8_ready[2][64] = {};
std::atomic<int8_t> g_up16_ready[2][64] = {};
std::atomic<int8_t> g_up32_ready[2][64] = {};

template <typename Fn>
bool opt_in_smem_once(int dev, std::atomic<int8_t> (&state)[64], Fn kernel, int bytes) noexcept {
    if (dev < 0 || dev >= 64) return false;
    const int8_t cur = state[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes) != cudaSuccess) {
        (void) cudaGetLastError();
        state[dev].store(-1, std::memory_order_release);
        return false;
    }
    (void) cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    (void) cudaGetLastError();
    state[dev].store(1, std::memory_order_release);
    return true;
}

template <bool USE_CA>
bool ensure_down_smem_t(int dev, int tier) noexcept {
    constexpr int idx = USE_CA ? 1 : 0;
    switch (tier) {
    case 0:
        return opt_in_smem_once(dev, g_dn8_ready[idx], q4_gr_down_q8p_splitk_kernel<1, 1, 3, false, USE_CA>,
                                kDownSmemBytes<1, 1, 3>());
    case 1:
        return opt_in_smem_once(dev, g_dn16_ready[idx], q4_gr_down_q8p_splitk_kernel<1, 2, 3, false, USE_CA>,
                                kDownSmemBytes<1, 2, 3>());
    case 2:
        return opt_in_smem_once(dev, g_dn32_ready[idx], q4_gr_down_q8p_splitk_kernel<2, 2, 3, false, USE_CA>,
                                kDownSmemBytes<2, 2, 3>());
    case 4:
        return opt_in_smem_once(dev, g_dn64_xmajor_ready[idx], q4_gr_down_q8p_splitk_kernel<2, 4, 3, true, USE_CA>,
                                kDownSmemBytes<2, 4, 3>());
    default:
        return opt_in_smem_once(dev, g_dn64_ready[idx], q4_gr_down_q8p_splitk_kernel<2, 4, 3, false, USE_CA>,
                                kDownSmemBytes<2, 4, 3>());
    }
}

bool ensure_down_smem(int dev, int tier, bool use_ca) noexcept {
    return use_ca ? ensure_down_smem_t<true>(dev, tier) : ensure_down_smem_t<false>(dev, tier);
}

template <bool USE_CA>
bool ensure_up_smem_t(int dev, int tier) noexcept {
    constexpr int idx = USE_CA ? 1 : 0;
    switch (tier) {
    case 0: return opt_in_smem_once(dev, g_up8_ready[idx], q4_gr_up_q8p_32row_q8_kernel<1, USE_CA>, kUpSmemBytes<1>());
    case 1: return opt_in_smem_once(dev, g_up16_ready[idx], q4_gr_up_q8p_32row_q8_kernel<2, USE_CA>, kUpSmemBytes<2>());
    default: return opt_in_smem_once(dev, g_up32_ready[idx], q4_gr_up_q8p_32row_q8_kernel<4, USE_CA>, kUpSmemBytes<4>());
    }
}

bool ensure_up_smem(int dev, int tier, bool use_ca) noexcept {
    return use_ca ? ensure_up_smem_t<true>(dev, tier) : ensure_up_smem_t<false>(dev, tier);
}

template <bool USE_CA>
void launch_down_splitk_t(int tier, dim3 grid_dn, cudaStream_t stream,
                          const int8_t* w_codes, const __half* w_scales,
                          const Q81B* x_c, float* scratch,
                          int n_out, int hc_dim, int chunk, int split_k) {
    if (tier == 0) {
        launch_pdl(q4_gr_down_q8p_splitk_kernel<1, 1, 3, false, USE_CA>, grid_dn, dim3(32),
                   static_cast<size_t>(kDownSmemBytes<1, 1, 3>()), stream,
                   w_codes, w_scales, x_c, scratch, n_out, hc_dim, chunk, split_k);
    } else if (tier == 1) {
        launch_pdl(q4_gr_down_q8p_splitk_kernel<1, 2, 3, false, USE_CA>, grid_dn, dim3(64),
                   static_cast<size_t>(kDownSmemBytes<1, 2, 3>()), stream,
                   w_codes, w_scales, x_c, scratch, n_out, hc_dim, chunk, split_k);
    } else if (tier == 2) {
        launch_pdl(q4_gr_down_q8p_splitk_kernel<2, 2, 3, false, USE_CA>, grid_dn, dim3(64),
                   static_cast<size_t>(kDownSmemBytes<2, 2, 3>()), stream,
                   w_codes, w_scales, x_c, scratch, n_out, hc_dim, chunk, split_k);
    } else {
        launch_pdl(q4_gr_down_q8p_splitk_kernel<2, 4, 3, false, USE_CA>, grid_dn, dim3(128),
                   static_cast<size_t>(kDownSmemBytes<2, 4, 3>()), stream,
                   w_codes, w_scales, x_c, scratch, n_out, hc_dim, chunk, split_k);
    }
}

template <bool USE_CA>
void launch_up_32row_t(int tier, bool use_low_cta_occ_up, unsigned grid_x, cudaStream_t stream,
                       const int8_t* w_codes, const __half* w_scales,
                       const Q81B* lo_q, const float* xn, float* mixed, Q81B* mix_q,
                       int n_embd, int rows) {
    if (use_low_cta_occ_up) {
        launch_pdl(q4_gr_up_q8p_32row_q8_kernel<1, USE_CA>, dim3(grid_x, 2u), dim3(256),
                   static_cast<size_t>(kUpSmemBytes<1>()), stream,
                   w_codes, w_scales, lo_q, xn, mixed, mix_q, n_embd, rows);
    } else if (tier == 0) {
        launch_pdl(q4_gr_up_q8p_32row_q8_kernel<1, USE_CA>, dim3(grid_x, 1u), dim3(256),
                   static_cast<size_t>(kUpSmemBytes<1>()), stream,
                   w_codes, w_scales, lo_q, xn, mixed, mix_q, n_embd, rows);
    } else if (tier == 1) {
        launch_pdl(q4_gr_up_q8p_32row_q8_kernel<2, USE_CA>, dim3(grid_x, 1u), dim3(256),
                   static_cast<size_t>(kUpSmemBytes<2>()), stream,
                   w_codes, w_scales, lo_q, xn, mixed, mix_q, n_embd, rows);
    } else {
        const unsigned grid_y = static_cast<unsigned>((rows + 31) / 32);
        launch_pdl(q4_gr_up_q8p_32row_q8_kernel<4, USE_CA>, dim3(grid_x, grid_y), dim3(256),
                   static_cast<size_t>(kUpSmemBytes<4>()), stream,
                   w_codes, w_scales, lo_q, xn, mixed, mix_q, n_embd, rows);
    }
}

int down_tier_for_chunk(int chunk) noexcept {
    if (chunk <= 8) return 0;
    if (chunk <= 16) return 1;
    if (chunk <= 32) return 2;
    return 3;
}

int up_tier_for_rows(int rows) noexcept {
    if (rows <= 8) return 0;
    if (rows <= 16) return 1;
    return 2;
}

}  // namespace

bool q4_gr_planes_mma_enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const int env = []() noexcept {
        const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_GR_PLANES_MMA");
        if (!v) return -1;
        return cuda_detail::resolve_cuda_gr_planes_mma_enabled(v, false) ? 1 : 0;
    }();
    if (env >= 0) return env != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return STRATA_CUDA_TIER_BOOL("cuda_gr_planes_mma");
#else
    return false;
#endif
}

void q4_gr_planes_mma_override(int mode) noexcept {
    g_override.store(mode, std::memory_order_relaxed);
}

bool q4_gr_planes_mma_supported(int dev) noexcept {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess || dev < 0) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (dev >= 64) return false;
    const int cached = g_dev_supported[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;

    int major = 0;
    int max_smem_optin = 0;
    bool ok = false;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) == cudaSuccess && major >= 8 &&
        cudaDeviceGetAttribute(&max_smem_optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, dev) == cudaSuccess &&
        max_smem_optin >= kUpSmemBytes<4>()) {
        int prev = dev;
        if (cudaGetDevice(&prev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        bool restore = false;
        if (prev != dev) {
            if (cudaSetDevice(dev) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            restore = true;
        }
        cudaFuncAttributes attr{};
        if (cudaFuncGetAttributes(&attr, q4_gr_down_q8p_splitk_kernel<1, 1, 3>) == cudaSuccess) {
            // Require both ptxVersion >= 80 and binaryVersion >= 80 so compute_75 PTX JIT'd on SM80+ does not trap.
            ok = (attr.ptxVersion >= 80 && attr.binaryVersion >= 80);
        }
        if (restore) (void) cudaSetDevice(prev);
    }
    (void) cudaGetLastError();
    g_dev_supported[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

bool q4_gr_planes_mma_warmup(int dev) {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
    }
    if (dev < 0 || dev >= 64 || !q4_gr_planes_mma_supported(dev)) return false;
    int prev = dev;
    if (cudaGetDevice(&prev) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    bool restore = false;
    if (prev != dev) {
        if (cudaSetDevice(dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        restore = true;
    }
    bool ok = true;
    ok = ensure_down_smem(dev, 0, false) && ok;
    ok = ensure_down_smem(dev, 1, false) && ok;
    ok = ensure_down_smem(dev, 2, false) && ok;
    ok = ensure_down_smem(dev, 3, false) && ok;
    ok = ensure_down_smem(dev, 4, false) && ok;
    ok = ensure_up_smem(dev, 0, false) && ok;
    ok = ensure_up_smem(dev, 1, false) && ok;
    ok = ensure_up_smem(dev, 2, false) && ok;
    if (cuda_cpasync_ca_enabled()) {
        ok = ensure_down_smem(dev, 0, true) && ok;
        ok = ensure_down_smem(dev, 1, true) && ok;
        ok = ensure_down_smem(dev, 2, true) && ok;
        ok = ensure_down_smem(dev, 3, true) && ok;
        ok = ensure_down_smem(dev, 4, true) && ok;
        ok = ensure_up_smem(dev, 0, true) && ok;
        ok = ensure_up_smem(dev, 1, true) && ok;
        ok = ensure_up_smem(dev, 2, true) && ok;
    }
    if (restore) {
        (void) cudaSetDevice(prev);
        (void) cudaGetLastError();
    }
    return ok;
}

bool q4_gr_planes_down_silu_q8(const void* w_planes, const void* xn_xq, float* lo, void* lo_xq,
                               float* inject, float* scratch, size_t scratch_floats,
                               int hc_dim, int hc_lr, int hc, bool has_inject, int rows, void* stream) {
    if (rows <= 0) return true;
    if (!w_planes || !xn_xq || !lo || !scratch) return false;
    if (hc != 4 || hc_lr != 256 || hc_dim < 128 || (hc_dim % 128) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(w_planes) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(xn_xq) & 15u) != 0u)) {
        return false;
    }
    if (lo_xq != nullptr && lo_xq == xn_xq) return false;

    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !q4_gr_planes_mma_supported(dev)) {
        (void) cudaGetLastError();
        return false;
    }

    const int n_out = has_inject ? (hc_lr + hc) : hc_lr;
    const int nb = hc_dim >> 5;
    const int steps_total = nb >> 2;
    const int first_chunk = std::min(64, rows);
    if (static_cast<size_t>(first_chunk) * static_cast<size_t>(n_out) > scratch_floats) return false;

    const int8_t* w_codes = static_cast<const int8_t*>(w_planes);
    const __half* w_scales = reinterpret_cast<const __half*>(prefill_q8::q8_planes_scales(w_planes, n_out, hc_dim));
    const Q81B* x_base = static_cast<const Q81B*>(xn_xq);
    Q81B* lo_xq_base = static_cast<Q81B*>(lo_xq);

    // Zero-part 1-launch DP4A fast path strictly scoped to Linux RTX 4090 D (sm_89, 114 SMs, 20..28 GiB).
    if (rows >= 1 && rows <= 4 && has_inject && n_out == 260 && hc_dim == 8192 &&
        lo_xq_base != nullptr && inject != nullptr &&
        ((reinterpret_cast<uintptr_t>(lo) | reinterpret_cast<uintptr_t>(inject) |
          reinterpret_cast<uintptr_t>(lo_xq_base)) & 3u) == 0u &&
        q4_gr_planes_mma_enabled() && cuda_detail::cuda_autotune_enabled() &&
        is_sm89_24g_linux_114sm(dev, cs(stream))) {
        constexpr size_t kGrDown2RowWBytes =
            static_cast<size_t>(260) * (static_cast<size_t>(8192) + static_cast<size_t>(256) * sizeof(__half));
        const size_t lo_bytes = static_cast<size_t>(rows) * 256u * sizeof(float);
        const size_t inj_bytes = static_cast<size_t>(rows) * 4u * sizeof(float);
        const size_t lo_xq_bytes = static_cast<size_t>(rows) * 8u * sizeof(Q81B);
        const size_t xn_xq_bytes = static_cast<size_t>(rows) * 256u * sizeof(Q81B);
        const bool no_alias =
            !ranges_overlap_gr(lo, lo_bytes, inject, inj_bytes) &&
            !ranges_overlap_gr(lo, lo_bytes, lo_xq_base, lo_xq_bytes) &&
            !ranges_overlap_gr(lo, lo_bytes, x_base, xn_xq_bytes) &&
            !ranges_overlap_gr(lo, lo_bytes, w_planes, kGrDown2RowWBytes) &&
            !ranges_overlap_gr(inject, inj_bytes, lo_xq_base, lo_xq_bytes) &&
            !ranges_overlap_gr(inject, inj_bytes, x_base, xn_xq_bytes) &&
            !ranges_overlap_gr(inject, inj_bytes, w_planes, kGrDown2RowWBytes) &&
            !ranges_overlap_gr(lo_xq_base, lo_xq_bytes, x_base, xn_xq_bytes) &&
            !ranges_overlap_gr(lo_xq_base, lo_xq_bytes, w_planes, kGrDown2RowWBytes) &&
            !ranges_overlap_gr(x_base, xn_xq_bytes, w_planes, kGrDown2RowWBytes);
        if (no_alias) {
            if (uint32_t* blk_done = ensure_gr_down_2row_done(dev, cs(stream))) {
                launch_gr_down_2row_130cta(rows, w_codes, w_scales, x_base, blk_done, lo, lo_xq_base, inject, cs(stream));
                launched("q4_gr_down_2row_130cta_q8");
                g_gr_down_2row_launches.fetch_add(1u, std::memory_order_relaxed);
                return true;
            }
        }
    }

    // Validate dynamic SMEM readiness for all chunk tiers needed by `rows` before launching anything.
    const bool use_ca = cuda_cpasync_ca_enabled();
    const int first_tier = down_tier_for_chunk(first_chunk);
    if (!ensure_down_smem(dev, first_tier, use_ca)) return false;
    if (rows > 64) {
        const int tail = rows % 64;
        if (tail > 0) {
            const int tail_tier = down_tier_for_chunk(tail);
            if (tail_tier != first_tier && !ensure_down_smem(dev, tail_tier, use_ca)) return false;
        }
    }

    const int n_tiles16 = (n_out + 15) >> 4;
    const int n_red_blks = (hc_lr >> 5) + ((has_inject && inject != nullptr) ? 1 : 0);

    // Opt-in wide Batch-MTP single-pass path (rows in 65..256): col-chunk x-major grid launches all
    // n_col_chunks CTAs of each (tile, sk) concurrently so w_codes/w_scales stay 1x-read in L2.
    if (rows > 64 && rows <= 256 && cuda_batch_mtp_wide_enabled() &&
        static_cast<size_t>(rows) * static_cast<size_t>(n_out) <= scratch_floats &&
        ensure_down_smem(dev, 4, use_ca)) {
        int split_k = 16;
        while (split_k > 1 &&
               ((steps_total % split_k) != 0 ||
                static_cast<size_t>(rows) * static_cast<size_t>(split_k) * static_cast<size_t>(n_out) >
                    scratch_floats)) {
            split_k >>= 1;
        }
        const int n_col_chunks = (rows + 63) >> 6;
        const dim3 grid_dn(static_cast<unsigned>(n_col_chunks), static_cast<unsigned>(n_tiles16),
                           static_cast<unsigned>(split_k));
        if (use_ca) {
            launch_pdl(q4_gr_down_q8p_splitk_kernel<2, 4, 3, true, true>, grid_dn, dim3(128),
                       static_cast<size_t>(kDownSmemBytes<2, 4, 3>()), cs(stream),
                       w_codes, w_scales, x_base, scratch, n_out, hc_dim, rows, split_k);
        } else {
            launch_pdl(q4_gr_down_q8p_splitk_kernel<2, 4, 3, true, false>, grid_dn, dim3(128),
                       static_cast<size_t>(kDownSmemBytes<2, 4, 3>()), cs(stream),
                       w_codes, w_scales, x_base, scratch, n_out, hc_dim, rows, split_k);
        }
        launched("q4_gr_down_q8p_splitk_wide");

        float* inj_base = (has_inject && inject != nullptr) ? inject : nullptr;
        const dim3 grid_red(static_cast<unsigned>(n_red_blks), static_cast<unsigned>(rows));
        if (lo_xq_base != nullptr) {
            launch_pdl(q4_gr_down_q8p_reduce_silu_q8_kernel<true>, grid_red, dim3(32), 0, cs(stream),
                       scratch, lo, lo_xq_base, inj_base, n_out, hc_lr, hc, split_k);
        } else {
            launch_pdl(q4_gr_down_q8p_reduce_silu_q8_kernel<false>, grid_red, dim3(32), 0, cs(stream),
                       scratch, lo, static_cast<Q81B*>(nullptr), inj_base, n_out, hc_lr, hc, split_k);
        }
        launched("q4_gr_down_q8p_reduce_silu_q8_wide");
        return true;
    }

    for (int c0 = 0; c0 < rows; c0 += 64) {
        const int chunk = std::min(64, rows - c0);
        int split_k = 16;
        while (split_k > 1 &&
               ((steps_total % split_k) != 0 ||
                static_cast<size_t>(chunk) * static_cast<size_t>(split_k) * static_cast<size_t>(n_out) >
                    scratch_floats)) {
            split_k >>= 1;
        }

        const Q81B* x_c = x_base + static_cast<size_t>(c0) * static_cast<size_t>(nb);
        float* lo_c = lo + static_cast<size_t>(c0) * static_cast<size_t>(hc_lr);
        Q81B* lo_xq_c = lo_xq_base ? (lo_xq_base + static_cast<size_t>(c0) * static_cast<size_t>(hc_lr >> 5)) : nullptr;
        float* inj_c = (has_inject && inject != nullptr) ? (inject + static_cast<size_t>(c0) * static_cast<size_t>(hc)) : nullptr;

        const dim3 grid_dn(static_cast<unsigned>(n_tiles16), static_cast<unsigned>(split_k), 1u);
        const int tier = down_tier_for_chunk(chunk);
        if (use_ca) {
            launch_down_splitk_t<true>(tier, grid_dn, cs(stream), w_codes, w_scales, x_c, scratch,
                                       n_out, hc_dim, chunk, split_k);
        } else {
            launch_down_splitk_t<false>(tier, grid_dn, cs(stream), w_codes, w_scales, x_c, scratch,
                                        n_out, hc_dim, chunk, split_k);
        }
        launched("q4_gr_down_q8p_splitk");

        const dim3 grid_red(static_cast<unsigned>(n_red_blks), static_cast<unsigned>(chunk));
        if (lo_xq_c != nullptr) {
            launch_pdl(q4_gr_down_q8p_reduce_silu_q8_kernel<true>, grid_red, dim3(32), 0, cs(stream),
                       scratch, lo_c, lo_xq_c, inj_c, n_out, hc_lr, hc, split_k);
        } else {
            launch_pdl(q4_gr_down_q8p_reduce_silu_q8_kernel<false>, grid_red, dim3(32), 0, cs(stream),
                       scratch, lo_c, static_cast<Q81B*>(nullptr), inj_c, n_out, hc_lr, hc, split_k);
        }
        launched("q4_gr_down_q8p_reduce_silu_q8");
    }
    return true;
}

bool q4_gr_planes_up_gate_mean_q8(const void* w_planes, const void* lo_xq, const float* xn,
                                  float* mixed, void* mixed_xq,
                                  int n_embd, int hc, int hc_lr, int rows, void* stream) {
    if (rows <= 0) return true;
    if (!w_planes || !lo_xq || !xn || !mixed) return false;
    if (hc != 4 || hc_lr != 256 || n_embd <= 0 || (n_embd % 32) != 0) return false;
    if (((reinterpret_cast<uintptr_t>(w_planes) & 15u) != 0u) ||
        ((reinterpret_cast<uintptr_t>(lo_xq) & 15u) != 0u)) {
        return false;
    }
    if (mixed_xq != nullptr && mixed_xq == lo_xq) return false;

    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || !q4_gr_planes_mma_supported(dev)) {
        (void) cudaGetLastError();
        return false;
    }

    const bool use_ca = cuda_cpasync_ca_enabled();
    const bool use_low_cta_occ_up =
        cuda_low_cta_occ_enabled() && rows > 8 && rows <= 16 && ensure_up_smem(dev, 0, use_ca);
    const int tier = use_low_cta_occ_up ? 0 : up_tier_for_rows(rows);
    if (!use_low_cta_occ_up && !ensure_up_smem(dev, tier, use_ca)) return false;

    const int8_t* w_codes = static_cast<const int8_t*>(w_planes);
    const __half* w_scales = reinterpret_cast<const __half*>(
        prefill_q8::q8_planes_scales(w_planes, static_cast<int64_t>(hc) * static_cast<int64_t>(n_embd), hc_lr));
    const Q81B* lo_q = static_cast<const Q81B*>(lo_xq);
    Q81B* mix_q = static_cast<Q81B*>(mixed_xq);
    const unsigned grid_x = static_cast<unsigned>(n_embd >> 5);

    if (use_ca) {
        launch_up_32row_t<true>(tier, use_low_cta_occ_up, grid_x, cs(stream), w_codes, w_scales, lo_q, xn, mixed,
                                mix_q, n_embd, rows);
    } else {
        launch_up_32row_t<false>(tier, use_low_cta_occ_up, grid_x, cs(stream), w_codes, w_scales, lo_q, xn, mixed,
                                 mix_q, n_embd, rows);
    }
    launched("q4_gr_up_q8p_32row_q8");
    return true;
}

uint64_t q4_gr_down_2row_launch_count_for_test() noexcept {
    return g_gr_down_2row_launches.load(std::memory_order_relaxed);
}

size_t q4_gr_down_2row_max_local_bytes_for_test() noexcept {
    size_t max_local = 0;
    cudaFuncAttributes fa{};
    auto check = [&](auto fn) {
        if (cudaFuncGetAttributes(&fa, fn) == cudaSuccess) {
            max_local = std::max(max_local, fa.localSizeBytes);
        } else {
            (void) cudaGetLastError();
            max_local = static_cast<size_t>(-1);
        }
    };
    check(gr_down_2row_130cta_q8_kernel<1>);
    check(gr_down_2row_130cta_q8_kernel<2>);
    check(gr_down_2row_130cta_q8_kernel<3>);
    check(gr_down_2row_130cta_q8_kernel<4>);
    return max_local;
}

namespace qwen4_preload_detail {
void preload_qwen4_gr_planes_mma_cubins() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(q4_gr_down_q8p_splitk_kernel<1, 1, 3>));
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#endif
