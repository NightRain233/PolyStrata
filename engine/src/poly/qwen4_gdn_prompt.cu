// src/poly/qwen4_gdn_prompt.cu - Fused chunk-16 GDN prompt recurrence for Qwen4 / Qwen3.5
// (s_dim=128, k_heads=16, v_heads=32 or 48, conv_k=4, CUDA SM80+).
//
// Per chunk and key head, vectorized 4-row/warp gdn_prepare_kernel fuses 4-tap conv1d+SiLU on q/k, L2 norm,
// BF16 MMA Gram matrices (K K^T and Q K^T), and forward-substitution (I + L)^-1 diag(beta), packing solve
// and mqk directly as BF16 m16n8k16 A-fragments (1152 B Control packets) while reusing dead qk SMEM for
// solve_f. gdn_chunk_kernel streams chunks through a compact ST=3 (HV=32 BF16) / ST=2 (HV=48 BF16) / ST=4
// mbarrier ring with a dedicated producer warp and zero block barriers per chunk, running BF16 MMA for
// K*S, Q*S, within-chunk solve/mqk, and movmatrix FP32 state updates directly on PolyStrata's
// state[head][v_col][key] layout. Super-chunk slicing caps workspace at 128 chunks (2048 tokens) and
// auto-sizes slices to L2 cache on integrated GPUs while reusing y in-place across slices.
//
// Adapted from Infernix / NInfer (Ian Ranson, Neroued, and contributors) and Basalt under the Apache-2.0 license.
#include "qwen4_kernels.hpp"

#if defined(STRATA_POLY_NO_SM80_CUDA)

namespace strata::poly {

bool q4_gdn_prompt_enabled() { return false; }

void q4_gdn_prompt_override(int) {}

size_t q4_gdn_prompt_work_bytes(int, int) { return 0; }

bool q4_gdn_prompt_fused(const float*, int, const float*, int, const float*, const float*, int, const float*, float*,
                         const float*, const float*, float*, const float*, float*, float*, float*, void*, size_t, int,
                         int, int, int, float, bool, void*) {
    return false;
}

bool q4_gdn_prompt_fused_q8p(const float*, int, const float*, int, const float*, const float*, int, const float*,
                             float*, const float*, const float*, float*, const float*, void*, float*, float*, void*,
                             size_t, int, int, int, int, float, bool, void*) {
    return false;
}

bool q4_gdn_prompt_fused_bf16(const uint16_t*, int, const uint16_t*, int, const float*, const float*, int, const float*,
                              float*, const float*, const float*, float*, const float*, float*, float*, float*, void*,
                              size_t, int, int, int, int, float, bool, void*) {
    return false;
}

bool q4_gdn_prompt_fused_q8p_bf16(const uint16_t*, int, const uint16_t*, int, const float*, const float*, int,
                                  const float*, float*, const float*, const float*, float*, const float*, void*,
                                  float*, float*, void*, size_t, int, int, int, int, float, bool, void*) {
    return false;
}

namespace qwen4_preload_detail {
void preload_qwen4_gdn_prompt_cubins() noexcept {}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#else  // !STRATA_POLY_NO_SM80_CUDA

#include "cuda_tier_query.hpp"
#include "prefill_q8_fuse_cuda.cuh"

#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace strata::poly {
namespace {

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

std::atomic<int> g_gdn_prompt_override{-1};

bool gdn_prompt_is_on() {
    const int ov = g_gdn_prompt_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = []() {
        const char* s = std::getenv("STRATA_POLY_GDN_PROMPT");
        return !(s && s[0] == '0');
    }();
    return env_on;
}

bool device_is_sm80(int& dev_out) {
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) return false;
    dev_out = dev;
    static std::atomic<int> sm_cache[64];
    int major = sm_cache[dev].load(std::memory_order_relaxed);
    if (major == 0) {
        int attr = 0;
        if (cudaDeviceGetAttribute(&attr, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) return false;
        major = attr > 0 ? attr : -1;
        sm_cache[dev].store(major, std::memory_order_relaxed);
    }
    return major >= 8;
}

constexpr int S = 128;
constexpr int HK = 16;
constexpr int CK = 16;
constexpr int NTH = 256;
constexpr int kMaxSliceChunks = 128;
constexpr float kLog2E = 1.4426950408889634f;

template <int HV>
__host__ __device__ constexpr int conv_channels() {
    return 2 * HK * S + HV * S;
}

struct alignas(256) QkChunk {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};

// With G_i = sum_{t<=i} g_t and L_ij = beta_i exp(G_i - G_j) k_i.k_j (j < i):
// solve = (I + L)^-1 diag(beta), mqk_ij = exp(G_i - G_j) q_i.k_j (j <= i),
// packed directly as BF16 m16n8k16 A-fragments (1 uint4 per lane).
struct alignas(128) Control {
    uint4 solve[32];    // 512 B: 16x16 BF16 A-fragment
    uint4 mqk[32];      // 512 B: 16x16 BF16 A-fragment
    float prefix[CK];   //  64 B: exp(G_i)
    float suffix[CK];   //  64 B: exp(G_last - G_i)
};
static_assert(sizeof(QkChunk) == 8192 && sizeof(Control) == 1152, "GDN packet sizes");

__host__ __device__ constexpr int vector_index(int row, int col) { return row * S + (col ^ (row * 8)); }

__device__ __forceinline__ unsigned smem_addr(const void* p) { return (unsigned) __cvta_generic_to_shared(p); }
__device__ __forceinline__ float ex2_approx(float x) {
    float y;
    asm("ex2.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float rsqrt_fast(float x) {
    float y;
    asm("rsqrt.approx.f32 %0, %1;" : "=f"(y) : "f"(x));
    return y;
}
__device__ __forceinline__ float sigm_fast(float x) { return __fdividef(1.0f, 1.0f + __expf(-x)); }

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ uint32_t pack_bf16x2(float lo, float hi) {
    uint32_t out;
    asm("cvt.rn.bf16x2.f32 %0, %1, %2;\n" : "=r"(out) : "r"(__float_as_uint(hi)), "r"(__float_as_uint(lo)));
    return out;
}
__device__ __forceinline__ void ldsm_x2(unsigned& r0, unsigned& r1, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r0), "=r"(r1) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(unsigned& r0, unsigned& r1, unsigned& r2, unsigned& r3, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                 : "r"(a));
}
__device__ __forceinline__ void mma_bf16(float (&c)[4], unsigned a0, unsigned a1, unsigned a2, unsigned a3,
                                         unsigned b0, unsigned b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void cp16(void* dst, const void* src, int bytes) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(smem_addr(dst)), "l"(src), "r"(bytes)
                 : "memory");
}
__device__ __forceinline__ void mbar_init(uint64_t* b, unsigned count) {
#if __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
#else
    asm volatile("mbarrier.init.shared.b64 [%0], %1;" ::"r"(smem_addr(b)), "r"(count) : "memory");
#endif
}
__device__ __forceinline__ void mbar_wait(uint64_t* b, unsigned parity) {
#if __CUDA_ARCH__ >= 900
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.try_wait.parity.shared::cta.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
#else
    asm volatile("{\n"
                 ".reg .pred done;\n"
                 "wait_%=:\n"
                 "mbarrier.test_wait.parity.shared.b64 done, [%0], %1;\n"
                 "@!done bra wait_%=;\n"
                 "}" ::"r"(smem_addr(b)),
                 "r"(parity)
                 : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive(uint64_t* b) {
#if __CUDA_ARCH__ >= 900
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
#else
    asm volatile("mbarrier.arrive.shared.b64 _, [%0];" ::"r"(smem_addr(b)) : "memory");
#endif
}
__device__ __forceinline__ void mbar_arrive_cp_async(uint64_t* b) {
#if __CUDA_ARCH__ >= 900
    asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
#else
    asm volatile("cp.async.mbarrier.arrive.noinc.shared.b64 [%0];" ::"r"(smem_addr(b)) : "memory");
#endif
}
__device__ __forceinline__ unsigned movmatrix_t(unsigned pair) {
    unsigned v;
    asm("movmatrix.sync.aligned.m8n8.trans.b16 %0, %1;" : "=r"(v) : "r"(pair));
    return v;
}
__device__ __forceinline__ void load_bf16_a(const __nv_bfloat16* p, int k, int lane, unsigned (&a)[4]) {
    ldsm_x4(a[0], a[1], a[2], a[3],
            smem_addr(p + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, k + (lane >> 4) * 8)));
}
__device__ __forceinline__ void load_bf16_at(const __nv_bfloat16* p, int key, int lane, unsigned (&a)[4]) {
    ldsm_x4_t(a[0], a[1], a[2], a[3],
              smem_addr(p + vector_index((lane & 7) + (lane >> 4) * 8, key + ((lane >> 3) & 1) * 8)));
}
// acc += M[16 x 16] x X[16 x 8] on BF16 tensor cores, X in accumulator layout and M pre-packed as BF16 A-frag.
__device__ __forceinline__ void matrix_x_bf16(float (&acc)[4], const uint4* m, const float (&x)[4], int lane) {
    const unsigned b0 = movmatrix_t(pack_bf16x2(x[0], x[1]));
    const unsigned b1 = movmatrix_t(pack_bf16x2(x[2], x[3]));
    const uint4 a = m[lane];
    mma_bf16(acc, a.x, a.y, a.z, a.w, b0, b1);
}

template <bool IN_BF16>
struct RawTap4 {
    using type = typename std::conditional<IN_BF16, uint2, float4>::type;
    __device__ __forceinline__ static type load(const void* base, int64_t idx) {
        if constexpr (IN_BF16) {
            return *reinterpret_cast<const uint2*>(reinterpret_cast<const __nv_bfloat16*>(base) + idx);
        } else {
            return *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(base) + idx);
        }
    }
    __device__ __forceinline__ static float4 unpack(type v) {
        if constexpr (IN_BF16) {
            __nv_bfloat162 b0, b1;
            memcpy(&b0, &v.x, sizeof(b0));
            memcpy(&b1, &v.y, sizeof(b1));
            const float2 lo = __bfloat1622float2(b0);
            const float2 hi = __bfloat1622float2(b1);
            return make_float4(lo.x, lo.y, hi.x, hi.y);
        } else {
            return v;
        }
    }
};
#endif

__device__ __forceinline__ float conv_silu_f32(float v0, float v1, float v2, float x, const float (&w)[4]) {
    const float s = __fmaf_rn(x, w[3], __fmaf_rn(v2, w[2], __fmaf_rn(v1, w[1], __fmul_rn(v0, w[0]))));
    return __fdividef(s, 1.0f + __expf(-s));
}

// ---- 1. Gates kernel (handles both merged beta_alpha_ [beta, alpha] and separate alpha_/beta_) ----

template <int HV>
__global__ void gdn_gates_prompt_kernel(const float* alpha_in, const float* beta_in, int ab_stride,
                                        const float* __restrict__ dt, const float* __restrict__ ssm_a,
                                        float* gate_out, float* beta_out, int64_t T) {
    const int64_t i = (int64_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= T * HV) return;
    const int64_t t = i / HV;
    const int h = (int) (i - t * HV);
    const float a_val = alpha_in[t * ab_stride + h];
    const float b_val = beta_in[t * ab_stride + h];
    const float v = a_val + dt[h];
    gate_out[i] = (v > 20.0f ? v : log1pf(__expf(v))) * ssm_a[h];
    beta_out[i] = __fdividef(1.0f, 1.0f + __expf(-b_val));
}

// ---- 2. Prepare kernel: vectorized 4-row/warp conv1d+SiLU + L2 norm + BF16 Gram + BF16 Control packets ----

template <int G>
struct PrepareShared {
    union {
        QkChunk qk;
        float solve_f[G][CK * CK];   // reuses qk after qk has been streamed to global memory
    } u;
    Control control[G];
    float gram[2][CK * CK];
    float prefix[G][CK];
    float inv_prefix[G][CK];
    float beta[G][CK];
    float lower[G][CK * CK];
    int fast_mul[G];
};

template <int HV, bool IN_BF16 = false>
__global__ void __launch_bounds__(NTH, 4)
gdn_prepare_kernel(const float* __restrict__ hist, const void* __restrict__ qkv, int qkv_stride,
                   const float* __restrict__ conv_w, const float* __restrict__ gate,
                   const float* __restrict__ beta, float eps, int t0, int slice_T,
                   QkChunk* __restrict__ qk_out, Control* __restrict__ ctl_out) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int G = HV / HK;
    static_assert(CK * G <= 64, "gdn_prepare_kernel warp phases assume at most 64 decay lanes");
    static_assert(sizeof(QkChunk) >= sizeof(float) * G * CK * CK, "solve_f must fit inside QkChunk");
    __shared__ PrepareShared<G> sm;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int qh = blockIdx.x % HK, chunk = blockIdx.x / HK;
    const int start = t0 + chunk * CK, length = min(CK, t0 + slice_T - start);

    // Warps 0..3 convolve and L2-normalize Q (4 rows/warp, 4 contiguous channels/lane); warps 4..7 do K.
    {
        const bool is_k = warp >= 4;
        const int r0 = (warp & 3) * 4;
        const int col0 = lane * 4;
        const int ch0 = (is_k ? HK * S : 0) + qh * S + col0;
        float w[4][4];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const float4 wv = *reinterpret_cast<const float4*>(conv_w + (ch0 + i) * 4);
            w[i][0] = wv.x;
            w[i][1] = wv.y;
            w[i][2] = wv.z;
            w[i][3] = wv.w;
        }
        using T4 = typename RawTap4<IN_BF16>::type;
        auto tap4 = [&](int t) -> float4 {
            if (t >= 0) return RawTap4<IN_BF16>::unpack(RawTap4<IN_BF16>::load(qkv, (int64_t) t * qkv_stride + ch0));
            const int h = t + 3;
            return make_float4(hist[(ch0 + 0) * 3 + h], hist[(ch0 + 1) * 3 + h],
                               hist[(ch0 + 2) * 3 + h], hist[(ch0 + 3) * 3 + h]);
        };
        float4 x0{}, x1{}, x2{};
        T4 raw[4];
        if (r0 < length) {
            x0 = tap4(start + r0 - 3);
            x1 = tap4(start + r0 - 2);
            x2 = tap4(start + r0 - 1);
#pragma unroll
            for (int rr = 0; rr < 4; ++rr) {
                if (r0 + rr < length) raw[rr] = RawTap4<IN_BF16>::load(qkv, (int64_t) (start + r0 + rr) * qkv_stride + ch0);
            }
        }
        __nv_bfloat16* dst = is_k ? sm.u.qk.k : sm.u.qk.q;
#pragma unroll
        for (int rr = 0; rr < 4; ++rr) {
            const int r = r0 + rr;
            uint2 pk = make_uint2(0, 0);
            if (r < length) {
                const float4 x = RawTap4<IN_BF16>::unpack(raw[rr]);
                const float y0 = conv_silu_f32(x0.x, x1.x, x2.x, x.x, w[0]);
                const float y1 = conv_silu_f32(x0.y, x1.y, x2.y, x.y, w[1]);
                const float y2 = conv_silu_f32(x0.z, x1.z, x2.z, x.z, w[2]);
                const float y3 = conv_silu_f32(x0.w, x1.w, x2.w, x.w, w[3]);
                x0 = x1;
                x1 = x2;
                x2 = x;
                float sq = y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3;
#pragma unroll
                for (int o = 16; o > 0; o >>= 1) sq += __shfl_xor_sync(0xffffffffu, sq, o);
                const float inv = rsqrt_fast(sq + eps);
                pk = make_uint2(pack_bf16x2(y0 * inv, y1 * inv), pack_bf16x2(y2 * inv, y3 * inv));
            }
            *reinterpret_cast<uint2*>(dst + vector_index(r, col0)) = pk;
        }
    }
    __syncthreads();

    // Three concurrent phases after sm.u.qk is ready:
    //   warps 0..1: K K^T and Q K^T into sm.gram
    //   warps 2..3 (first CK*G lanes): gate/beta loads and cumulative decays
    //   warps 4..7: stream sm.u.qk to qk_out
    const int chunks = (slice_T + CK - 1) / CK;
    if (tid < 64) {
        const __nv_bfloat16* a = tid < 32 ? sm.u.qk.k : sm.u.qk.q;
        float acc[2][4] = {};
#pragma unroll
        for (int off = 0; off < S; off += 16) {
            unsigned af[4];
            ldsm_x4(af[0], af[1], af[2], af[3],
                    smem_addr(a + vector_index((lane & 7) + ((lane >> 3) & 1) * 8, off + (lane >> 4) * 8)));
#pragma unroll
            for (int n = 0; n < 2; ++n) {
                unsigned b[2];
                ldsm_x2(b[0], b[1],
                        smem_addr(sm.u.qk.k + vector_index(n * 8 + (lane & 7), off + ((lane >> 3) & 1) * 8)));
                mma_bf16(acc[n], af[0], af[1], af[2], af[3], b[0], b[1]);
            }
        }
#pragma unroll
        for (int n = 0; n < 2; ++n)
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                const int r = lane / 4 + (i / 2) * 8, c = n * 8 + (lane & 3) * 2 + (i & 1);
                sm.gram[warp][r * CK + c] = acc[n][i];
            }
    } else if (tid < 64 + CK * G) {
        const int dtid = tid - 64, dwarp = dtid >> 5;
        const int j = dtid / CK, i = dtid % CK, head = qh + j * HK;
        const int live = min(32, CK * G - 32 * dwarp);
        const unsigned mask = live == 32 ? 0xffffffffu : (1u << live) - 1u;
        const int64_t off = (int64_t) (start + i) * HV + head;
        float g = i < length ? gate[off] : 0.0f;
        sm.beta[j][i] = i < length ? beta[off] : 0.0f;
#pragma unroll
        for (int o = 1; o < CK; o <<= 1) {
            const float prev = __shfl_up_sync(mask, g, o, CK);
            if (i >= o) g += prev;
        }
        sm.prefix[j][i] = g;
        const float p0 = ex2_approx(g * kLog2E);
        sm.control[j].prefix[i] = p0;
        sm.inv_prefix[j][i] = (p0 > 0.0f) ? __fdividef(1.0f, p0) : 0.0f;
        const float last = __shfl_sync(mask, g, CK - 1, CK);
        sm.control[j].suffix[i] = ex2_approx((last - g) * kLog2E);
        int ok = (g > -80.0f && g < 80.0f && p0 > 1e-30f && p0 < 1e30f) ? 1 : 0;
#pragma unroll
        for (int o = 8; o > 0; o >>= 1) ok &= __shfl_xor_sync(mask, ok, o, CK);
        if (i == CK - 1) sm.fast_mul[j] = ok;
    } else if (tid >= 128) {
        uint4* qd = reinterpret_cast<uint4*>(qk_out + (int64_t) qh * chunks + chunk);
        const uint4* qs4 = reinterpret_cast<const uint4*>(&sm.u.qk);
#pragma unroll
        for (int i = tid - 128; i < (int) (sizeof(QkChunk) / 16); i += 128) qd[i] = qs4[i];
    }
    __syncthreads();

    // Warps 0..3 build strictly-lower L; warps 4..4+G-1 pack BF16 mqk A-frags concurrently.
    if (tid < 128) {
        for (int e = tid; e < G * CK * CK; e += 128) {
            const int j = e / (CK * CK), r = (e / CK) % CK, c = e % CK;
            float v_l = 0.0f;
            if (r > c) {
                const float decay = sm.fast_mul[j] ? (sm.control[j].prefix[r] * sm.inv_prefix[j][c])
                                                   : ex2_approx((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E);
                v_l = sm.beta[j][r] * sm.gram[0][r * CK + c] * decay;
            }
            sm.lower[j][r * CK + c] = v_l;
        }
    } else if (tid < 128 + G * 32) {
        const int j = (tid - 128) >> 5;
        const int g = lane >> 2, t4 = lane & 3;
        const int r0 = g, r1 = g + 8, c00 = 2 * t4, c01 = c00 + 1, c10 = 8 + c00, c11 = c10 + 1;
        const bool fm = sm.fast_mul[j] != 0;
        auto eval_m = [&](int r, int c) -> float {
            if (r < c) return 0.0f;
            const float d = fm ? (sm.control[j].prefix[r] * sm.inv_prefix[j][c])
                               : ex2_approx((sm.prefix[j][r] - sm.prefix[j][c]) * kLog2E);
            return sm.gram[1][r * CK + c] * d;
        };
        sm.control[j].mqk[lane] = make_uint4(
            pack_bf16x2(eval_m(r0, c00), eval_m(r0, c01)), pack_bf16x2(eval_m(r1, c00), eval_m(r1, c01)),
            pack_bf16x2(eval_m(r0, c10), eval_m(r0, c11)), pack_bf16x2(eval_m(r1, c10), eval_m(r1, c11)));
    }
    __syncthreads();

    // Warps 0..1 solve (I + L)^-1 diag(beta) into sm.u.solve_f (reusing dead qk) while warps 2..7 stream the
    // already-finished mqk/prefix/suffix tail of Control to ctl_out.
    constexpr int CW = (int) (sizeof(Control) / 16);
    constexpr int SW = 32;   // sizeof(solve) / 16
    constexpr int TW = CW - SW;
    if (tid < G * CK) {
        const int head = tid / CK, c = tid % CK;
        const float* lower = sm.lower[head];
        const float scale = sm.beta[head][c];
        float column[CK];
#pragma unroll
        for (int r = 0; r < CK; ++r) {
            float val = r == c ? 1.0f : 0.0f;
#pragma unroll
            for (int k = 0; k < r; ++k) val = fmaf(-lower[r * CK + k], column[k], val);
            column[r] = val;
            sm.u.solve_f[head][r * CK + c] = val * scale;
        }
    } else if (tid >= 64) {
        for (int e = tid - 64; e < G * TW; e += NTH - 64) {
            const int j = e / TW, w = SW + (e % TW);
            reinterpret_cast<uint4*>(ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)[w] =
                reinterpret_cast<const uint4*>(&sm.control[j])[w];
        }
    }
    __syncthreads();

    if (tid < G * 32) {
        const int j = tid >> 5;
        const int g = lane >> 2, t4 = lane & 3;
        const int r0 = g, r1 = g + 8, c00 = 2 * t4, c01 = c00 + 1, c10 = 8 + c00, c11 = c10 + 1;
        const float* sf = sm.u.solve_f[j];
        (ctl_out + (int64_t) (qh + j * HK) * chunks + chunk)->solve[lane] = make_uint4(
            pack_bf16x2(sf[r0 * CK + c00], sf[r0 * CK + c01]), pack_bf16x2(sf[r1 * CK + c00], sf[r1 * CK + c01]),
            pack_bf16x2(sf[r0 * CK + c10], sf[r0 * CK + c11]), pack_bf16x2(sf[r1 * CK + c10], sf[r1 * CK + c11]));
    }
#endif
}

// ---- 3. Recurrence kernel: producer warp + compact mbarrier ring + BF16 MMA on PolyStrata state layout ----

struct alignas(16) QkTile {
    __nv_bfloat16 q[CK * S];
    __nv_bfloat16 k[CK * S];
};
struct alignas(16) ControlTile {
    uint4 solve[32];
    uint4 mqk[32];
    float prefix[CK];
    float suffix[CK];
};
static_assert(sizeof(QkTile) == sizeof(QkChunk) && sizeof(ControlTile) == sizeof(Control), "tile sizes");

template <int DV, bool IN_BF16 = false>
struct alignas(16) Stage {
    using ValT = typename std::conditional<IN_BF16, __nv_bfloat16, float>::type;
    QkTile qk;
    ControlTile control;
    ValT value[CK * DV];
};

template <int HV, int DV, bool IN_BF16 = false>
struct alignas(16) ChunkShared {
    // With 1152 B BF16 ControlTile, a DV=32 BF16 stage is 10,368 B:
    //   - ST=3 (30.4 KiB) lets 3 blocks reside per SM on 99 KiB SMs (single wave on 48-SM cards).
    //   - ST=2 (20.3 KiB) lets 4 blocks reside per SM for HV=48.
    static constexpr int ST = (DV == 32 && IN_BF16) ? (HV == 48 ? 2 : 3) : 4;
    Stage<DV, IN_BF16> stage[ST];
    uint64_t full[ST];
    uint64_t empty[ST];
};

template <int DV>
__device__ __forceinline__ int value_index(int row, int col) {
    if constexpr (DV >= 32) return row * DV + (col ^ ((row & 3) * 8));
    else if constexpr (DV == 16) return row * DV + (col ^ (((row >> 1) & 1) * 8));
    else return row * DV + col;
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
template <int HV, int DV, bool IN_BF16 = false>
__device__ __forceinline__ void produce(ChunkShared<HV, DV, IN_BF16>& sm, const void* __restrict__ qkv, int qkv_stride,
                                        const QkChunk* __restrict__ qk, const Control* __restrict__ ctl,
                                        int head, int vstart, int chunks, int t0, int slice_T, int lane) {
    using ValT = typename std::conditional<IN_BF16, __nv_bfloat16, float>::type;
    constexpr int ST = ChunkShared<HV, DV, IN_BF16>::ST;
    constexpr int PER_ROW = (DV * (int) sizeof(ValT)) / 16;
    constexpr int EL = 16 / (int) sizeof(ValT);
    const QkChunk* qsrc = qk + (int64_t) (head % HK) * chunks;
    const Control* csrc = ctl + (int64_t) head * chunks;
    const ValT* vsrc = reinterpret_cast<const ValT*>(qkv) + 2 * HK * S + head * S + vstart;
    const int t_end = t0 + slice_T;
    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        if (chunk >= ST) {
            const unsigned prev_p = ((chunk / ST) - 1) & 1;
            mbar_wait(&sm.empty[slot], prev_p);
            mbar_wait(&sm.full[slot], prev_p);   // already complete; satisfies per-thread arrive->wait order
        }
        Stage<DV, IN_BF16>& st = sm.stage[slot];
        const uint4* qs = reinterpret_cast<const uint4*>(qsrc + chunk);
        uint4* qd = reinterpret_cast<uint4*>(&st.qk);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(QkTile) / 16); i += 32) cp16(qd + i, qs + i, 16);
        const uint4* cs_p = reinterpret_cast<const uint4*>(csrc + chunk);
        uint4* cd = reinterpret_cast<uint4*>(&st.control);
#pragma unroll
        for (int i = lane; i < (int) (sizeof(ControlTile) / 16); i += 32) cp16(cd + i, cs_p + i, 16);
#pragma unroll
        for (int i = lane; i < CK * PER_ROW; i += 32) {
            const int row = i / PER_ROW, col = (i % PER_ROW) * EL, t = t0 + chunk * CK + row;
            cp16(st.value + value_index<DV>(row, col), vsrc + (int64_t) (t < t_end ? t : 0) * qkv_stride + col,
                 t < t_end ? 16 : 0);
        }
        mbar_arrive_cp_async(&sm.full[slot]);
    }
}

template <int HV, int DV, bool IN_BF16 = false>
__device__ __forceinline__ void consume(ChunkShared<HV, DV, IN_BF16>& sm, float* __restrict__ state,
                                        const float* __restrict__ hist, const void* __restrict__ qkv, int qkv_stride,
                                        const float* __restrict__ conv_w, __nv_bfloat16* __restrict__ y,
                                        int head, int vstart, int chunks, int t0, int slice_T, int warp, int lane) {
    constexpr int ST = ChunkShared<HV, DV, IN_BF16>::ST;
    constexpr int MT = S / 16;
    const int g = lane >> 2, t = lane & 3;
    const float scale = rsqrtf((float) S);
    const int col = warp * 8 + t * 2;
    const int v0 = vstart + col;
    const int v1 = v0 + 1;

    // PolyStrata state layout: state[((head * S + v_col) * S) + key].
    float* st_col0 = state + ((size_t) head * S + (size_t) v0) * S;
    float* st_col1 = state + ((size_t) head * S + (size_t) v1) * S;
    float st[MT][4];
#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g;
        st[m][0] = st_col0[key];
        st[m][1] = st_col1[key];
        st[m][2] = st_col0[key + 8];
        st[m][3] = st_col1[key + 8];
    }

    const int ch = 2 * HK * S + head * S + v0;
    float w0[4], w1[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        w0[i] = conv_w[ch * 4 + i];
        w1[i] = conv_w[(ch + 1) * 4 + i];
    }
    float2 last = make_float2(0.0f, 0.0f);
    if (g >= 5) {
        if (t0 > 0) {
            const int64_t idx = (int64_t) (t0 + g - 8) * qkv_stride + ch;
            if constexpr (IN_BF16) {
                last = __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(reinterpret_cast<const __nv_bfloat16*>(qkv) + idx));
            } else {
                last = *reinterpret_cast<const float2*>(reinterpret_cast<const float*>(qkv) + idx);
            }
        } else {
            last = make_float2(hist[ch * 3 + g - 5], hist[(ch + 1) * 3 + g - 5]);
        }
    }

    for (int chunk = 0; chunk < chunks; ++chunk) {
        const int slot = chunk % ST;
        float2 prev[3];
#pragma unroll
        for (int i = 0; i < 3; ++i) {
            prev[i] = make_float2(__shfl_sync(0xffffffffu, last.x, (5 + i) * 4 + t),
                                  __shfl_sync(0xffffffffu, last.y, (5 + i) * 4 + t));
        }
        mbar_wait(&sm.full[slot], (chunk / ST) & 1);
        if (lane == 0 && chunk >= ST) mbar_wait(&sm.empty[slot], ((chunk / ST) - 1) & 1);
        const Stage<DV, IN_BF16>& sg = sm.stage[slot];
        const ControlTile& p = sg.control;

        float hist_acc[4] = {}, pred[4] = {};
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            unsigned ka[4], qa[4];
            load_bf16_a(sg.qk.k, m * 16, lane, ka);
            load_bf16_a(sg.qk.q, m * 16, lane, qa);
            const unsigned b0 = movmatrix_t(pack_bf16x2(st[m][0], st[m][1]));
            const unsigned b1 = movmatrix_t(pack_bf16x2(st[m][2], st[m][3]));
            mma_bf16(pred, ka[0], ka[1], ka[2], ka[3], b0, b1);
            mma_bf16(hist_acc, qa[0], qa[1], qa[2], qa[3], b0, b1);
        }

        auto load_v2 = [&](int row_idx) -> float2 {
            if constexpr (IN_BF16) {
                return __bfloat1622float2(
                    *reinterpret_cast<const __nv_bfloat162*>(sg.value + value_index<DV>(row_idx, col)));
            } else {
                return *reinterpret_cast<const float2*>(sg.value + value_index<DV>(row_idx, col));
            }
        };
        float2 x[8];
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int row = g - 3 + i;
            x[i] = row >= 0 ? load_v2(row) : (row == -3 ? prev[0] : (row == -2 ? prev[1] : prev[2]));
            x[4 + i] = load_v2(g + 5 + i);
        }
        last = x[7];
        const int t_rel = chunk * CK + g;
        const bool live0 = t_rel < slice_T;
        const bool live1 = t_rel + 8 < slice_T;
        const float v00 = live0 ? conv_silu_f32(x[0].x, x[1].x, x[2].x, x[3].x, w0) : 0.0f;
        const float v01 = live0 ? conv_silu_f32(x[0].y, x[1].y, x[2].y, x[3].y, w1) : 0.0f;
        const float v10 = live1 ? conv_silu_f32(x[4].x, x[5].x, x[6].x, x[7].x, w0) : 0.0f;
        const float v11 = live1 ? conv_silu_f32(x[4].y, x[5].y, x[6].y, x[7].y, w1) : 0.0f;

        const float r[4] = {v00 - p.prefix[g] * pred[0], v01 - p.prefix[g] * pred[1],
                            v10 - p.prefix[g + 8] * pred[2], v11 - p.prefix[g + 8] * pred[3]};
        float d[4] = {};
        matrix_x_bf16(d, p.solve, r, lane);

        hist_acc[0] *= p.prefix[g];
        hist_acc[1] *= p.prefix[g];
        hist_acc[2] *= p.prefix[g + 8];
        hist_acc[3] *= p.prefix[g + 8];
        matrix_x_bf16(hist_acc, p.mqk, d, lane);

        {
            __nv_bfloat16* o = y + ((int64_t) t_rel * HV + head) * S + v0;
            if (live0)
                *reinterpret_cast<__nv_bfloat162*>(o) = __floats2bfloat162_rn(hist_acc[0] * scale, hist_acc[1] * scale);
            if (live1)
                *reinterpret_cast<__nv_bfloat162*>(o + (int64_t) 8 * HV * S) =
                    __floats2bfloat162_rn(hist_acc[2] * scale, hist_acc[3] * scale);
        }

        const unsigned db0 = movmatrix_t(pack_bf16x2(d[0] * p.suffix[g], d[1] * p.suffix[g]));
        const unsigned db1 = movmatrix_t(pack_bf16x2(d[2] * p.suffix[g + 8], d[3] * p.suffix[g + 8]));
        const float decay = p.prefix[CK - 1];
#pragma unroll
        for (int m = 0; m < MT; ++m) {
            st[m][0] *= decay;
            st[m][1] *= decay;
            st[m][2] *= decay;
            st[m][3] *= decay;
            unsigned af[4];
            load_bf16_at(sg.qk.k, m * 16, lane, af);
            mma_bf16(st[m], af[0], af[1], af[2], af[3], db0, db1);
        }
        __syncwarp();
        if (lane == 0 && chunk + ST < chunks) mbar_arrive(&sm.empty[slot]);
    }

#pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int key = m * 16 + g;
        st_col0[key] = st[m][0];
        st_col1[key] = st[m][1];
        st_col0[key + 8] = st[m][2];
        st_col1[key + 8] = st[m][3];
    }
}
#endif

template <int HV, int DV, bool IN_BF16 = false>
__global__ void __launch_bounds__((DV / 8 + 1) * 32)
gdn_chunk_kernel(float* __restrict__ state, const float* __restrict__ hist,
                 const void* __restrict__ qkv, int qkv_stride,
                 const float* __restrict__ conv_w, const QkChunk* __restrict__ qk,
                 const Control* __restrict__ ctl, __nv_bfloat16* __restrict__ y, int t0, int slice_T) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    constexpr int ST = ChunkShared<HV, DV, IN_BF16>::ST;
    constexpr int NC = DV / 8;
    extern __shared__ __align__(16) unsigned char backing[];
    auto& sm = *reinterpret_cast<ChunkShared<HV, DV, IN_BF16>*>(backing);
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int head = blockIdx.x / (S / DV), vstart = (blockIdx.x % (S / DV)) * DV;
    const int chunks = (slice_T + CK - 1) / CK;
    if (threadIdx.x == 0) {
#pragma unroll
        for (int i = 0; i < ST; ++i) {
            mbar_init(&sm.full[i], 32);
            mbar_init(&sm.empty[i], NC);
        }
#if __CUDA_ARCH__ >= 900
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
#endif
    }
    __syncthreads();
    if (warp == NC) produce<HV, DV, IN_BF16>(sm, qkv, qkv_stride, qk, ctl, head, vstart, chunks, t0, slice_T, lane);
    else consume<HV, DV, IN_BF16>(sm, state, hist, qkv, qkv_stride, conv_w, y, head, vstart, chunks, t0, slice_T, warp, lane);
    __syncthreads();
#endif
}

// ---- 4. Conv history update + fused gated output RMSNorm (sigmoid for Qwen4, SiLU for Qwen3.5) ----

template <int HV, bool IN_BF16 = false>
__global__ void gdn_conv_hist_kernel(float* __restrict__ hist, const void* __restrict__ qkv,
                                     int qkv_stride, int64_t T) {
    constexpr int C = conv_channels<HV>();
    const int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;
    float v[3];
#pragma unroll
    for (int k = 0; k < 3; ++k) {
        const int64_t t = T - 3 + k;
        if (t >= 0) {
            const int64_t idx = t * qkv_stride + c;
            if constexpr (IN_BF16) {
                v[k] = __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(qkv)[idx]);
            } else {
                v[k] = reinterpret_cast<const float*>(qkv)[idx];
            }
        } else {
            v[k] = hist[c * 3 + (int) (t + 3)];
        }
    }
    hist[c * 3 + 0] = v[0];
    hist[c * 3 + 1] = v[1];
    hist[c * 3 + 2] = v[2];
}

constexpr int kNormWarps = 16;
constexpr int kNormWarpsVec = 8;

template <int HV, bool SIGMOID_GATE, bool Z_BF16 = false>
__global__ void __launch_bounds__(kNormWarps * 32)
gdn_out_norm_kernel(const void* __restrict__ z, int z_stride, const float* __restrict__ gamma, float eps,
                    const __nv_bfloat16* __restrict__ y, float* __restrict__ out, int t0) {
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t_rel = blockIdx.x;
    const int64_t t = (int64_t) t0 + t_rel;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t y_base = (size_t) t_rel * HV * S + (size_t) head * S;
        const size_t out_base = (size_t) t * HV * S + (size_t) head * S;
        const size_t z_base = (size_t) t * z_stride + (size_t) head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[y_base + lane + 32 * k]);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = Z_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(z)[z_base + col])
                                    : reinterpret_cast<const float*>(z)[z_base + col];
            const float g = SIGMOID_GATE ? sigm_fast(zv) : (zv * sigm_fast(zv));
            out[out_base + col] = oc[k] * inv * gamma[col] * g;
        }
    }
}

template <int HV, bool SIGMOID_GATE, bool Z_BF16 = false>
__global__ void __launch_bounds__(kNormWarps * 32)
gdn_out_norm_q8p_kernel(const void* __restrict__ z, int z_stride, const float* __restrict__ gamma, float eps,
                        const __nv_bfloat16* __restrict__ y, int8_t* __restrict__ codes,
                        float* __restrict__ scales, int t0, int rows, int64_t sc_ld) {
    constexpr int kNormHeads = (HV + kNormWarps - 1) / kNormWarps;
    const int64_t t_rel = blockIdx.x;
    const int64_t t = (int64_t) t0 + t_rel;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarps;
        if (head >= HV) break;
        const size_t y_base = (size_t) t_rel * HV * S + (size_t) head * S;
        const size_t out_base = (size_t) t * HV * S + (size_t) head * S;
        const size_t z_base = (size_t) t * z_stride + (size_t) head * S;
        float oc[4], w[4];
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            oc[k] = __bfloat162float(y[y_base + lane + 32 * k]);
            float sp = oc[k] * oc[k];
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
            w[k] = sp;
        }
        const float ss = w[0] + w[1] + w[2] + w[3];
        const float inv = rsqrtf(ss / (float) S + eps);
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            const int col = lane + 32 * k;
            const float zv = Z_BF16 ? __bfloat162float(reinterpret_cast<const __nv_bfloat16*>(z)[z_base + col])
                                    : reinterpret_cast<const float*>(z)[z_base + col];
            const float g = SIGMOID_GATE ? sigm_fast(zv) : (zv * sigm_fast(zv));
            const float val = oc[k] * inv * gamma[col] * g;
            float amax = fabsf(val);
#pragma unroll
            for (int o = 16; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
            const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
            codes[out_base + col] = q8p_fuse::q8p_quant_clamp(val, id);
            if (lane == 0) {
                const size_t blk_off = (size_t) (head * 4 + k) * (size_t) sc_ld;
                scales[blk_off + (size_t) t] = d;
                for (int64_t rr = (int64_t) rows + t; rr < sc_ld; rr += rows) {
                    scales[blk_off + (size_t) rr] = 0.0f;
                }
            }
        }
    }
}

__device__ __forceinline__ float2 gdn_bf16x2_to_f32x2(uint32_t packed) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __nv_bfloat162 b2;
    memcpy(&b2, &packed, sizeof(b2));
    return __bfloat1622float2(b2);
#else
    return make_float2(__uint_as_float((packed & 0xffffu) << 16),
                       __uint_as_float(packed & 0xffff0000u));
#endif
}

template <bool Z_BF16>
__device__ __forceinline__ float4 gdn_load_z4_cs(const void* z, size_t z_base, int lane, bool z_vec) {
    if constexpr (Z_BF16) {
        const __nv_bfloat16* zp = reinterpret_cast<const __nv_bfloat16*>(z) + z_base;
        if (z_vec) {
            const uint2 zv = __ldcs(reinterpret_cast<const uint2*>(zp) + lane);
            const float2 f01 = gdn_bf16x2_to_f32x2(zv.x);
            const float2 f23 = gdn_bf16x2_to_f32x2(zv.y);
            return make_float4(f01.x, f01.y, f23.x, f23.y);
        }
        const int col0 = lane * 4;
        return make_float4(__bfloat162float(zp[col0 + 0]), __bfloat162float(zp[col0 + 1]),
                           __bfloat162float(zp[col0 + 2]), __bfloat162float(zp[col0 + 3]));
    } else {
        const float* zp = reinterpret_cast<const float*>(z) + z_base;
        if (z_vec) return __ldcs(reinterpret_cast<const float4*>(zp) + lane);
        const int col0 = lane * 4;
        return make_float4(zp[col0 + 0], zp[col0 + 1], zp[col0 + 2], zp[col0 + 3]);
    }
}

template <int HV, bool SIGMOID_GATE, bool Z_BF16 = false>
__global__ void __launch_bounds__(kNormWarpsVec * 32)
gdn_out_norm_vec_kernel(const void* __restrict__ z, int z_stride, const float* __restrict__ gamma, float eps,
                        const __nv_bfloat16* __restrict__ y, float* __restrict__ out, int t0) {
    constexpr int kNormHeads = (HV + kNormWarpsVec - 1) / kNormWarpsVec;
    const int64_t t_rel = blockIdx.x;
    const int64_t t = (int64_t) t0 + t_rel;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col0 = lane * 4;
    const bool z_vec = ((z_stride & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(z) & (Z_BF16 ? 7u : 15u)) == 0u);
    const bool out_vec = (reinterpret_cast<uintptr_t>(out) & 15u) == 0u;
    const float4 gm = ((reinterpret_cast<uintptr_t>(gamma) & 15u) == 0u)
                          ? __ldg(reinterpret_cast<const float4*>(gamma) + lane)
                          : make_float4(gamma[col0 + 0], gamma[col0 + 1], gamma[col0 + 2], gamma[col0 + 3]);
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarpsVec;
        if (head >= HV) break;
        const size_t y_base = (size_t) t_rel * HV * S + (size_t) head * S;
        const size_t out_base = (size_t) t * HV * S + (size_t) head * S;
        const size_t z_base = (size_t) t * z_stride + (size_t) head * S;
        const uint2 yv = reinterpret_cast<const uint2*>(y + y_base)[lane];
        const float2 yf0 = gdn_bf16x2_to_f32x2(yv.x);
        const float2 yf1 = gdn_bf16x2_to_f32x2(yv.y);
        float sp = yf0.x * yf0.x + yf0.y * yf0.y + yf1.x * yf1.x + yf1.y * yf1.y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
        const float inv = rsqrtf(sp * (1.0f / (float) S) + eps);
        const float4 zf = gdn_load_z4_cs<Z_BF16>(z, z_base, lane, z_vec);
        const float g0 = SIGMOID_GATE ? sigm_fast(zf.x) : (zf.x * sigm_fast(zf.x));
        const float g1 = SIGMOID_GATE ? sigm_fast(zf.y) : (zf.y * sigm_fast(zf.y));
        const float g2 = SIGMOID_GATE ? sigm_fast(zf.z) : (zf.z * sigm_fast(zf.z));
        const float g3 = SIGMOID_GATE ? sigm_fast(zf.w) : (zf.w * sigm_fast(zf.w));
        const float v0 = yf0.x * inv * gm.x * g0;
        const float v1 = yf0.y * inv * gm.y * g1;
        const float v2 = yf1.x * inv * gm.z * g2;
        const float v3 = yf1.y * inv * gm.w * g3;
        if (out_vec) {
            __stcs(reinterpret_cast<float4*>(out + out_base) + lane, make_float4(v0, v1, v2, v3));
        } else {
            out[out_base + col0 + 0] = v0;
            out[out_base + col0 + 1] = v1;
            out[out_base + col0 + 2] = v2;
            out[out_base + col0 + 3] = v3;
        }
    }
}

template <int HV, bool SIGMOID_GATE, bool Z_BF16 = false>
__global__ void __launch_bounds__(kNormWarpsVec * 32)
gdn_out_norm_q8p_vec_kernel(const void* __restrict__ z, int z_stride, const float* __restrict__ gamma, float eps,
                            const __nv_bfloat16* __restrict__ y, int8_t* __restrict__ codes,
                            float* __restrict__ scales, int t0, int rows, int64_t sc_ld) {
    constexpr int kNormHeads = (HV + kNormWarpsVec - 1) / kNormWarpsVec;
    const int64_t t_rel = blockIdx.x;
    const int64_t t = (int64_t) t0 + t_rel;
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int col0 = lane * 4;
    const int sub = lane >> 3;
    const unsigned mask8 = 0xffu << (sub * 8);
    const bool z_vec = ((z_stride & 3) == 0) &&
                       ((reinterpret_cast<uintptr_t>(z) & (Z_BF16 ? 7u : 15u)) == 0u);
    const float4 gm = ((reinterpret_cast<uintptr_t>(gamma) & 15u) == 0u)
                          ? __ldg(reinterpret_cast<const float4*>(gamma) + lane)
                          : make_float4(gamma[col0 + 0], gamma[col0 + 1], gamma[col0 + 2], gamma[col0 + 3]);
#pragma unroll
    for (int i = 0; i < kNormHeads; ++i) {
        const int head = warp + i * kNormWarpsVec;
        if (head >= HV) break;
        const size_t y_base = (size_t) t_rel * HV * S + (size_t) head * S;
        const size_t out_base = (size_t) t * HV * S + (size_t) head * S;
        const size_t z_base = (size_t) t * z_stride + (size_t) head * S;
        const uint2 yv = reinterpret_cast<const uint2*>(y + y_base)[lane];
        const float2 yf0 = gdn_bf16x2_to_f32x2(yv.x);
        const float2 yf1 = gdn_bf16x2_to_f32x2(yv.y);
        float sp = yf0.x * yf0.x + yf0.y * yf0.y + yf1.x * yf1.x + yf1.y * yf1.y;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sp += __shfl_xor_sync(0xffffffffu, sp, o);
        const float inv = rsqrtf(sp * (1.0f / (float) S) + eps);
        const float4 zf = gdn_load_z4_cs<Z_BF16>(z, z_base, lane, z_vec);
        const float g0 = SIGMOID_GATE ? sigm_fast(zf.x) : (zf.x * sigm_fast(zf.x));
        const float g1 = SIGMOID_GATE ? sigm_fast(zf.y) : (zf.y * sigm_fast(zf.y));
        const float g2 = SIGMOID_GATE ? sigm_fast(zf.z) : (zf.z * sigm_fast(zf.z));
        const float g3 = SIGMOID_GATE ? sigm_fast(zf.w) : (zf.w * sigm_fast(zf.w));
        const float v0 = yf0.x * inv * gm.x * g0;
        const float v1 = yf0.y * inv * gm.y * g1;
        const float v2 = yf1.x * inv * gm.z * g2;
        const float v3 = yf1.y * inv * gm.w * g3;
        float amax = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
#pragma unroll
        for (int o = 4; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(mask8, amax, o));
        const float d = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
        const float id = amax > 0.0f ? (127.0f / amax) : 0.0f;
        const char4 q4{q8p_fuse::q8p_quant_clamp(v0, id), q8p_fuse::q8p_quant_clamp(v1, id),
                       q8p_fuse::q8p_quant_clamp(v2, id), q8p_fuse::q8p_quant_clamp(v3, id)};
        uint32_t qpack;
        memcpy(&qpack, &q4, sizeof(qpack));
        __stcs(reinterpret_cast<uint32_t*>(codes + out_base) + lane, qpack);
        if ((lane & 7) == 0) {
            const size_t blk_off = (size_t) (head * 4 + sub) * (size_t) sc_ld;
            scales[blk_off + (size_t) t] = d;
            for (int64_t rr = (int64_t) rows + t; rr < sc_ld; rr += rows) {
                scales[blk_off + (size_t) rr] = 0.0f;
            }
        }
    }
}

struct StripeCost {
    int width, resident;
    double one_ns, full_ns;
};
constexpr StripeCost kStripes[] = {{8, 2, 463, 621}, {16, 2, 486, 812}, {32, 2, 530, 912}, {64, 1, 884, 884}};

int pick_stripe(int v_heads, int sms, bool bf16) {
    if (bf16 && v_heads == 32 && v_heads * (S / 64) <= sms && sms < v_heads * (S / 32)) return 64;
    int best = 64;
    double lowest = 1e300;
    for (const StripeCost& c : kStripes) {
        const int resident = (bf16 && c.width == 32) ? (v_heads == 48 ? 4 : 3) : c.resident;
        const int64_t blocks = (int64_t) v_heads * (S / c.width);
        const int64_t capacity = (int64_t) sms * resident;
        const int64_t waves = blocks / capacity;
        const int64_t rest = blocks % capacity;
        double ns = (double) waves * c.full_ns;
        if (rest) {
            ns += c.one_ns;
            if (rest > sms && resident > 1) {
                ns += (double) (rest - sms) / ((double) (resident - 1) * sms) * (c.full_ns - c.one_ns);
            }
        }
        if (ns < lowest) {
            lowest = ns;
            best = c.width;
        }
    }
    return best;
}

template <int HV, int DV, bool IN_BF16 = false>
bool launch_chunk_dv(float* state, const float* hist, const void* qkv, int qkv_stride, const float* conv_w,
                     const QkChunk* qk, const Control* ctl, __nv_bfloat16* y, int t0, int slice_T, int dev,
                     cudaStream_t s) {
    static std::atomic<int> attr[64];
    constexpr size_t bytes = sizeof(ChunkShared<HV, DV, IN_BF16>);
    int st = attr[dev].load(std::memory_order_acquire);
    if (st == 0) {
        // Explicit opt-in above 32 KiB for Blackwell sm_120+ CUDA graph & runtime compatibility.
        if (bytes > 32 * 1024) {
            if (cudaFuncSetAttribute(gdn_chunk_kernel<HV, DV, IN_BF16>, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                     (int) bytes) != cudaSuccess) {
                cudaGetLastError();
                attr[dev].store(-1, std::memory_order_release);
                return false;
            }
        }
        cudaFuncSetAttribute(gdn_chunk_kernel<HV, DV, IN_BF16>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
        attr[dev].store(1, std::memory_order_release);
        st = 1;
    }
    if (st < 0) return false;
    gdn_chunk_kernel<HV, DV, IN_BF16><<<HV * (S / DV), (DV / 8 + 1) * 32, bytes, s>>>(
        state, hist, qkv, qkv_stride, conv_w, qk, ctl, y, t0, slice_T);
    return true;
}

size_t align256(size_t n) { return (n + 255u) & ~size_t(255u); }

std::atomic<int> g_sms_cache[64];
std::atomic<int> g_l2_cache[64];

template <int HV, bool IN_BF16 = false>
bool run_gdn_prompt(const void* qkv_in, int qkv_stride, const void* z_in, int z_stride,
                    const float* alpha_in, const float* beta_in, int ab_stride,
                    const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                    float* state, const float* o_norm, float* out, void* q8p_out,
                    float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                    int rows, float eps, bool sigmoid_gate, int dev, cudaStream_t s) {
    const int total_chunks = (rows + CK - 1) / CK;
    const int cap_chunks = total_chunks < kMaxSliceChunks ? total_chunks : kMaxSliceChunks;
    const int cap_y_rows = rows < (kMaxSliceChunks * CK) ? rows : (kMaxSliceChunks * CK);
    const size_t need_qk = align256((size_t) HK * (size_t) cap_chunks * sizeof(QkChunk));
    const size_t need_ctl = align256((size_t) HV * (size_t) cap_chunks * sizeof(Control));
    const size_t need_y = (size_t) cap_y_rows * (size_t) HV * S * sizeof(__nv_bfloat16);

    uint8_t* wbase = static_cast<uint8_t*>(work);
    const size_t misalign = reinterpret_cast<uintptr_t>(wbase) & 255u;
    const size_t pad = misalign ? (256u - misalign) : 0u;
    if (pad + need_qk + need_ctl + need_y > work_bytes) return false;
    wbase += pad;

    int sms = g_sms_cache[dev].load(std::memory_order_acquire);
    int l2 = g_l2_cache[dev].load(std::memory_order_relaxed);
    if (sms == 0) {
        cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, dev);
        if (sms <= 0) sms = 32;
        int integrated = 0;
        cudaDeviceGetAttribute(&integrated, cudaDevAttrIntegrated, dev);
        if (integrated) cudaDeviceGetAttribute(&l2, cudaDevAttrL2CacheSize, dev);
        g_l2_cache[dev].store(l2, std::memory_order_relaxed);
        g_sms_cache[dev].store(sms, std::memory_order_release);
    }

    // Slice into super-chunks (multiple of CK). Integrated GPUs take L2-sized slices so qk, ctl, and y stay
    // L2-resident between prepare -> chunk -> out_norm, snapped to a full 4-block/SM prepare wave. Discrete GPUs
    // take up to kMaxSliceChunks (2048 tokens) per slice so workspace stays bounded and y_slice is reused.
    const int64_t bytes_per_chunk = (int64_t) HK * (int64_t) sizeof(QkChunk) +
                                    (int64_t) HV * (int64_t) sizeof(Control) +
                                    (int64_t) CK * (int64_t) HV * S * (int64_t) sizeof(__nv_bfloat16);
    int slice_chunks = kMaxSliceChunks;
    if (l2 > 0) {
        int64_t sc = ((int64_t) l2 * 3 / 10) / bytes_per_chunk;
        const int64_t prep_wave = (int64_t) 4 * sms / HK;
        if (prep_wave > 0 && sc >= prep_wave) sc = (sc / prep_wave) * prep_wave;
        if (sc < 8) sc = 8;
        if (sc > kMaxSliceChunks) sc = kMaxSliceChunks;
        slice_chunks = (int) sc;
    }
    const int slice_step = slice_chunks * CK;
    const int dv = pick_stripe(HV, sms, IN_BF16);
    const bool use_vec_norm = cuda_detail::cuda_autotune_enabled() && rows >= 256;

    const int64_t total_gates = (int64_t) rows * HV;
    gdn_gates_prompt_kernel<HV><<<(unsigned) ((total_gates + 255) / 256), 256, 0, s>>>(
        alpha_in, beta_in, ab_stride, dt, ssm_a, gate_tmp, beta_tmp, rows);

    for (int t0 = 0; t0 < rows;) {
        int slice_T = (rows - t0 < slice_step) ? (rows - t0) : slice_step;
        const int rem = rows - (t0 + slice_T);
        if (rem > 0 && rem <= slice_step / 4 && (slice_T + rem + CK - 1) / CK <= kMaxSliceChunks &&
            (slice_T + rem) <= cap_y_rows) {
            slice_T += rem;
        }
        const int chunks = (slice_T + CK - 1) / CK;
        const size_t qk_bytes = align256((size_t) HK * (size_t) chunks * sizeof(QkChunk));
        const size_t ctl_bytes = align256((size_t) HV * (size_t) chunks * sizeof(Control));
        QkChunk* qk = reinterpret_cast<QkChunk*>(wbase);
        Control* ctl = reinterpret_cast<Control*>(wbase + qk_bytes);
        __nv_bfloat16* y_slice = reinterpret_cast<__nv_bfloat16*>(wbase + qk_bytes + ctl_bytes);

        gdn_prepare_kernel<HV, IN_BF16><<<(unsigned) (HK * chunks), NTH, 0, s>>>(
            hist, qkv_in, qkv_stride, conv_w, gate_tmp, beta_tmp, eps, t0, slice_T, qk, ctl);

        bool ok = false;
        if (dv == 8) ok = launch_chunk_dv<HV, 8, IN_BF16>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y_slice, t0, slice_T, dev, s);
        else if (dv == 16) ok = launch_chunk_dv<HV, 16, IN_BF16>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y_slice, t0, slice_T, dev, s);
        else if (dv == 32) ok = launch_chunk_dv<HV, 32, IN_BF16>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y_slice, t0, slice_T, dev, s);
        else ok = launch_chunk_dv<HV, 64, IN_BF16>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y_slice, t0, slice_T, dev, s);
        if (!ok) {
            ok = launch_chunk_dv<HV, 16, IN_BF16>(state, hist, qkv_in, qkv_stride, conv_w, qk, ctl, y_slice, t0, slice_T, dev, s);
            if (!ok) return false;
        }

        if (q8p_out != nullptr) {
            const int64_t cols = static_cast<int64_t>(HV) * S;
            const int64_t sc_ld = q8p_fuse::act_scale_ld(rows);
            int8_t* codes = static_cast<int8_t*>(q8p_out);
            float* scales = q8p_fuse::act_scales(q8p_out, rows, cols);
            if (use_vec_norm) {
                if (sigmoid_gate) {
                    gdn_out_norm_q8p_vec_kernel<HV, true, IN_BF16><<<(unsigned) slice_T, kNormWarpsVec * 32, 0, s>>>(
                        z_in, z_stride, o_norm, eps, y_slice, codes, scales, t0, rows, sc_ld);
                } else {
                    gdn_out_norm_q8p_vec_kernel<HV, false, IN_BF16><<<(unsigned) slice_T, kNormWarpsVec * 32, 0, s>>>(
                        z_in, z_stride, o_norm, eps, y_slice, codes, scales, t0, rows, sc_ld);
                }
            } else {
                if (sigmoid_gate) {
                    gdn_out_norm_q8p_kernel<HV, true, IN_BF16><<<(unsigned) slice_T, kNormWarps * 32, 0, s>>>(
                        z_in, z_stride, o_norm, eps, y_slice, codes, scales, t0, rows, sc_ld);
                } else {
                    gdn_out_norm_q8p_kernel<HV, false, IN_BF16><<<(unsigned) slice_T, kNormWarps * 32, 0, s>>>(
                        z_in, z_stride, o_norm, eps, y_slice, codes, scales, t0, rows, sc_ld);
                }
            }
        } else {
            if (use_vec_norm) {
                if (sigmoid_gate) {
                    gdn_out_norm_vec_kernel<HV, true, IN_BF16><<<(unsigned) slice_T, kNormWarpsVec * 32, 0, s>>>(
                        z_in, z_stride, o_norm, eps, y_slice, out, t0);
                } else {
                    gdn_out_norm_vec_kernel<HV, false, IN_BF16><<<(unsigned) slice_T, kNormWarpsVec * 32, 0, s>>>(
                        z_in, z_stride, o_norm, eps, y_slice, out, t0);
                }
            } else {
                if (sigmoid_gate) {
                    gdn_out_norm_kernel<HV, true, IN_BF16><<<(unsigned) slice_T, kNormWarps * 32, 0, s>>>(
                        z_in, z_stride, o_norm, eps, y_slice, out, t0);
                } else {
                    gdn_out_norm_kernel<HV, false, IN_BF16><<<(unsigned) slice_T, kNormWarps * 32, 0, s>>>(
                        z_in, z_stride, o_norm, eps, y_slice, out, t0);
                }
            }
        }

        t0 += slice_T;
    }

    constexpr int C = conv_channels<HV>();
    gdn_conv_hist_kernel<HV, IN_BF16><<<C / 128, 128, 0, s>>>(hist, qkv_in, qkv_stride, rows);

    if (q8p_out != nullptr) {
        checked_launch(IN_BF16 ? "q4_gdn_prompt_fused_q8p_bf16" : "q4_gdn_prompt_fused_q8p");
    } else {
        checked_launch(IN_BF16 ? "q4_gdn_prompt_fused_bf16" : "q4_gdn_prompt_fused");
    }
    return true;
}

}  // namespace

bool q4_gdn_prompt_enabled() { return gdn_prompt_is_on(); }

void q4_gdn_prompt_override(int mode) { g_gdn_prompt_override.store(mode, std::memory_order_relaxed); }

size_t q4_gdn_prompt_work_bytes(int rows, int v_heads) {
    if (rows <= 0 || v_heads <= 0) return 0;
    const int total_chunks = (rows + CK - 1) / CK;
    const int slice_chunks = total_chunks < kMaxSliceChunks ? total_chunks : kMaxSliceChunks;
    const int y_rows = rows < (kMaxSliceChunks * CK) ? rows : (kMaxSliceChunks * CK);
    return 256u + align256((size_t) HK * (size_t) slice_chunks * sizeof(QkChunk)) +
           align256((size_t) v_heads * (size_t) slice_chunks * sizeof(Control)) +
           (size_t) y_rows * (size_t) v_heads * S * sizeof(__nv_bfloat16);
}

bool q4_gdn_prompt_fused(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                         const float* alpha_in, const float* beta_in, int ab_stride,
                         const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                         float* state, const float* o_norm, float* out,
                         float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                         int s_dim, int v_heads, int k_heads, int rows, float eps,
                         bool sigmoid_gate, void* stream) {
    if (!gdn_prompt_is_on() || rows <= 0) return false;
    int dev = 0;
    if (!device_is_sm80(dev)) return false;
    if (s_dim != S || k_heads != HK || (v_heads != 32 && v_heads != 48)) return false;
    if (!qkv_in || !z_in || !alpha_in || !beta_in || !conv_w || !hist || !dt || !ssm_a || !state || !o_norm ||
        !out || !gate_tmp || !beta_tmp || !work)
        return false;
    if ((reinterpret_cast<uintptr_t>(qkv_in) & 15u) != 0 || (qkv_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) != 0) return false;
    if (work_bytes < q4_gdn_prompt_work_bytes(rows, v_heads)) return false;

    const cudaStream_t s = cs(stream);
    if (v_heads == 32) {
        return run_gdn_prompt<32>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                  conv_w, hist, dt, ssm_a, state, o_norm, out, nullptr, gate_tmp, beta_tmp,
                                  work, work_bytes, rows, eps, sigmoid_gate, dev, s);
    }
    return run_gdn_prompt<48>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                              conv_w, hist, dt, ssm_a, state, o_norm, out, nullptr, gate_tmp, beta_tmp,
                              work, work_bytes, rows, eps, sigmoid_gate, dev, s);
}

bool q4_gdn_prompt_fused_q8p(const float* qkv_in, int qkv_stride, const float* z_in, int z_stride,
                             const float* alpha_in, const float* beta_in, int ab_stride,
                             const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                             float* state, const float* o_norm, void* q8p_out,
                             float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                             int s_dim, int v_heads, int k_heads, int rows, float eps,
                             bool sigmoid_gate, void* stream) {
    if (!gdn_prompt_is_on() || rows <= 0) return false;
    int dev = 0;
    if (!device_is_sm80(dev)) return false;
    if (s_dim != S || k_heads != HK || (v_heads != 32 && v_heads != 48)) return false;
    if (!qkv_in || !z_in || !alpha_in || !beta_in || !conv_w || !hist || !dt || !ssm_a || !state || !o_norm ||
        !q8p_out || !gate_tmp || !beta_tmp || !work)
        return false;
    if ((reinterpret_cast<uintptr_t>(qkv_in) & 15u) != 0 || (qkv_stride & 3) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(q8p_out) & 15u) != 0) return false;
    if (work_bytes < q4_gdn_prompt_work_bytes(rows, v_heads)) return false;

    const cudaStream_t s = cs(stream);
    if (v_heads == 32) {
        return run_gdn_prompt<32>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                  conv_w, hist, dt, ssm_a, state, o_norm, nullptr, q8p_out, gate_tmp, beta_tmp,
                                  work, work_bytes, rows, eps, sigmoid_gate, dev, s);
    }
    return run_gdn_prompt<48>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                              conv_w, hist, dt, ssm_a, state, o_norm, nullptr, q8p_out, gate_tmp, beta_tmp,
                              work, work_bytes, rows, eps, sigmoid_gate, dev, s);
}

bool q4_gdn_prompt_fused_bf16(const uint16_t* qkv_in, int qkv_stride, const uint16_t* z_in, int z_stride,
                              const float* alpha_in, const float* beta_in, int ab_stride,
                              const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                              float* state, const float* o_norm, float* out,
                              float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                              int s_dim, int v_heads, int k_heads, int rows, float eps,
                              bool sigmoid_gate, void* stream) {
    if (!gdn_prompt_is_on() || rows <= 0) return false;
    int dev = 0;
    if (!device_is_sm80(dev)) return false;
    if (s_dim != S || k_heads != HK || (v_heads != 32 && v_heads != 48)) return false;
    if (!qkv_in || !z_in || !alpha_in || !beta_in || !conv_w || !hist || !dt || !ssm_a || !state || !o_norm ||
        !out || !gate_tmp || !beta_tmp || !work)
        return false;
    if ((reinterpret_cast<uintptr_t>(qkv_in) & 15u) != 0 || (qkv_stride & 7) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) != 0) return false;
    if (work_bytes < q4_gdn_prompt_work_bytes(rows, v_heads)) return false;

    const cudaStream_t s = cs(stream);
    if (v_heads == 32) {
        return run_gdn_prompt<32, true>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                        conv_w, hist, dt, ssm_a, state, o_norm, out, nullptr, gate_tmp, beta_tmp,
                                        work, work_bytes, rows, eps, sigmoid_gate, dev, s);
    }
    return run_gdn_prompt<48, true>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                    conv_w, hist, dt, ssm_a, state, o_norm, out, nullptr, gate_tmp, beta_tmp,
                                    work, work_bytes, rows, eps, sigmoid_gate, dev, s);
}

bool q4_gdn_prompt_fused_q8p_bf16(const uint16_t* qkv_in, int qkv_stride, const uint16_t* z_in, int z_stride,
                                  const float* alpha_in, const float* beta_in, int ab_stride,
                                  const float* conv_w, float* hist, const float* dt, const float* ssm_a,
                                  float* state, const float* o_norm, void* q8p_out,
                                  float* gate_tmp, float* beta_tmp, void* work, size_t work_bytes,
                                  int s_dim, int v_heads, int k_heads, int rows, float eps,
                                  bool sigmoid_gate, void* stream) {
    if (!gdn_prompt_is_on() || rows <= 0) return false;
    int dev = 0;
    if (!device_is_sm80(dev)) return false;
    if (s_dim != S || k_heads != HK || (v_heads != 32 && v_heads != 48)) return false;
    if (!qkv_in || !z_in || !alpha_in || !beta_in || !conv_w || !hist || !dt || !ssm_a || !state || !o_norm ||
        !q8p_out || !gate_tmp || !beta_tmp || !work)
        return false;
    if ((reinterpret_cast<uintptr_t>(qkv_in) & 15u) != 0 || (qkv_stride & 7) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(conv_w) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(q8p_out) & 15u) != 0) return false;
    if (work_bytes < q4_gdn_prompt_work_bytes(rows, v_heads)) return false;

    const cudaStream_t s = cs(stream);
    if (v_heads == 32) {
        return run_gdn_prompt<32, true>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                        conv_w, hist, dt, ssm_a, state, o_norm, nullptr, q8p_out, gate_tmp, beta_tmp,
                                        work, work_bytes, rows, eps, sigmoid_gate, dev, s);
    }
    return run_gdn_prompt<48, true>(qkv_in, qkv_stride, z_in, z_stride, alpha_in, beta_in, ab_stride,
                                    conv_w, hist, dt, ssm_a, state, o_norm, nullptr, q8p_out, gate_tmp, beta_tmp,
                                    work, work_bytes, rows, eps, sigmoid_gate, dev, s);
}

namespace qwen4_preload_detail {
void preload_qwen4_gdn_prompt_cubins() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gdn_chunk_kernel<32, 32, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gdn_chunk_kernel<32, 64, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gdn_chunk_kernel<32, 32, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gdn_prepare_kernel<32, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gdn_gates_prompt_kernel<32>));
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#endif  // !STRATA_POLY_NO_SM80_CUDA
