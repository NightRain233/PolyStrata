// src/poly/qwen4_qsa_pair_f16pv_sm120.cu - Blackwell sm_120a native mxf4nvf4 2-Term FP4 QK +
// FP16-acc PV 2-query paired NVFP4 QSA prompt attention (G == 8, HD == 256, 3 CTAs/SM, 25,152 B SMEM,
// 0 __syncthreads() in main loop, 0 spills, 0 B extra VRAM, CUDA Graph capture safe).
//
// Compiled exclusively on _strata_poly_sm120_archs (120a-real / 121a-real); on non-SM120 or
// CUDA < 12.8 builds, compiles cleanly as zero-overhead stubs returning false.
#if defined(STRATA_POLY_NO_QSA_PAIR_F16PV_SM120) || defined(STRATA_NO_GPU) || defined(STRATA_GPU_METAL) || \
    defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(STRATA_HIP_GFX906) || \
    defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)

#include "qwen4_qsa_pair_f16pv_sm120.hpp"

namespace strata::poly {

bool q4_qsa_pair_f16pv_sm120_enabled() noexcept { return false; }
void q4_qsa_pair_f16pv_sm120_set_override(int) noexcept {}
bool q4_qsa_pair_f16pv_sm120_ready(void*) noexcept { return false; }
void q4_qsa_pair_f16pv_sm120_preload(void*) noexcept {}
bool q4_qsa_pair_f16pv_sm120_try_launch(const QsaPairNvfp4F16PvArgs&, bool, int, void*) { return false; }

}  // namespace strata::poly

#else  // CUDA target with sm_120a enabled

#include <cuda_runtime.h>

#if !defined(CUDART_VERSION) || CUDART_VERSION < 12080

#include "qwen4_qsa_pair_f16pv_sm120.hpp"

namespace strata::poly {

bool q4_qsa_pair_f16pv_sm120_enabled() noexcept { return false; }
void q4_qsa_pair_f16pv_sm120_set_override(int) noexcept {}
bool q4_qsa_pair_f16pv_sm120_ready(void*) noexcept { return false; }
void q4_qsa_pair_f16pv_sm120_preload(void*) noexcept {}
bool q4_qsa_pair_f16pv_sm120_try_launch(const QsaPairNvfp4F16PvArgs&, bool, int, void*) { return false; }

}  // namespace strata::poly

#else  // CUDA >= 12.8 && !STRATA_POLY_NO_QSA_PAIR_F16PV_SM120

#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_qsa_pair_f16pv_sm120.hpp"
#include "cuda_hw_topo.hpp"
#include "prefill_q8_fuse_cuda.cuh"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_fp4.h>
#include <cuda_fp8.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

inline cudaStream_t cs(void* s) noexcept { return static_cast<cudaStream_t>(s); }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

bool is_capture_error(cudaError_t e) noexcept {
    return e == cudaErrorStreamCaptureUnsupported || e == cudaErrorStreamCaptureInvalidated ||
           e == cudaErrorStreamCaptureImplicit || e == cudaErrorStreamCaptureIsolation;
}

std::atomic<int> g_qsa_pair_f16pv_sm120_override{-1};
std::atomic<int> g_sm120_ready_state[64];  // 0 = unknown, 1 = ready, -1 = unsupported
std::mutex g_sm120_ready_mu;

struct QB {  // q8_1 block matching native_quantize_q8_1 (36 bytes)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

constexpr int HD = 256;
constexpr int G = 8;
constexpr int TILE = 16;
constexpr int THREADS = 128;
constexpr int NWARP = THREADS / 32;
constexpr int NV4_ROWB = 144;
constexpr int NV4_RAW_BYTES = TILE * NV4_ROWB;                     // 2,304 B
constexpr int NV4_SCALE_BYTES = TILE * 32;                         //   512 B
constexpr int NVFP4_TILE_BYTES = NV4_RAW_BYTES + NV4_SCALE_BYTES;  // 2,816 B
constexpr int NV4_RAW_OFF = 0;
constexpr int NV4_SCALE_OFF = NV4_RAW_BYTES;

// 25,152 B total SMEM (-6,112 B vs FP16-QK pair_f16pv's 31,264 B):
//   - Q planar 2-term NVFP4 (4,672 B) unioned with epilogue mw/lw (512 B; separated by __syncthreads())
//   - Per-warp K raw (4 * 2,304 B = 9,216 B, zero K-scale decode buffer) + V stage (4 * 2,816 B = 11,264 B)
//     unioned with 4-pass epilogue merge buffer (4 * 16 * 80 * 4 = 20,480 B exact fit).
struct SmemPairMxf4Qk {
    static constexpr int K_STAGE = NV4_RAW_BYTES;     // 2,304 B
    static constexpr int V_STAGE = NVFP4_TILE_BYTES;  // 2,816 B
    static constexpr int PASSES = 4;
    static constexpr int OSTRIDE = HD / PASSES + 16;  // 80 floats

    union {
        struct {
            alignas(16) unsigned char q_codes[2][16 * 128];  // 4,096 B (XOR-swizzled)
            alignas(16) uint32_t q_scales[2][4][16];         //   512 B (0-conflict broadcast)
            alignas(16) float q_gscale[16];                  //    64 B
        };
        struct {
            alignas(16) float mw[NWARP][16];                 //   256 B
            alignas(16) float lw[NWARP][16];                 //   256 B
        };
    };
    union {
        struct {
            alignas(16) unsigned char k_raw[NWARP][K_STAGE];  //  9,216 B
            alignas(16) unsigned char v_stg[NWARP][V_STAGE];  // 11,264 B
        };
        alignas(16) float mrg[NWARP * 16 * OSTRIDE];          // 20,480 B
    };
};

static_assert(sizeof(SmemPairMxf4Qk) == 25152, "SmemPairMxf4Qk exact size 25,152 B");
static_assert(sizeof(SmemPairMxf4Qk) <= 32768, "SmemPairMxf4Qk fits 3 CTAs/SM");

__host__ __device__ __forceinline__ const float* qg_ptr_offset(const float* qg, size_t elems, bool bf16) {
    if (!qg) return nullptr;
    return bf16 ? reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(qg) + elems)
                : (qg + elems);
}

#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)

__device__ __forceinline__ float4 load_qg4(const float* qg, size_t idx, bool bf16) {
    if (bf16) {
        const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(qg) + idx);
        return make_float4(__uint_as_float((u.x & 0xFFFFu) << 16), __uint_as_float(u.x & 0xFFFF0000u),
                           __uint_as_float((u.y & 0xFFFFu) << 16), __uint_as_float(u.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(qg + idx);
}

__device__ __forceinline__ float neg_inf() { return -__int_as_float(0x7f800000); }

__device__ __forceinline__ float ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

__device__ __forceinline__ float gate_fast(float x, float raw) {
    float y;
    asm("{\n\t.reg .f32 t, e, d, r;\n\t"
        "mul.ftz.f32 t, %2, 0fBFB8AA3B;\n\t"
        "ex2.approx.ftz.f32 e, t;\n\t"
        "add.ftz.f32 d, e, 0f3F800000;\n\t"
        "rcp.approx.ftz.f32 r, d;\n\t"
        "mul.ftz.f32 %0, %1, r;\n\t}"
        : "=f"(y)
        : "f"(x), "f"(raw));
    return y;
}

__device__ __forceinline__ uint32_t h2_to_u32(__half2 h) {
    uint32_t u;
    memcpy(&u, &h, sizeof(u));
    return u;
}

__device__ __forceinline__ __half2 u32_to_h2(uint32_t u) {
    __half2 h;
    memcpy(&h, &u, sizeof(h));
    return h;
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    return h2_to_u32(__floats2half2_rn(lo, hi));
}

// Official <cuda_fp4.h> per-byte E2M1x2 -> FP16x2 conversion (avoids CUDA 12.8 ptxas inline-PTX bug).
__device__ __forceinline__ void safe_e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    const __half2_raw h0 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(w), __NV_E2M1);
    const __half2_raw h1 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(w >> 8), __NV_E2M1);
    const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(w >> 16), __NV_E2M1);
    const __half2_raw h3 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(w >> 24), __NV_E2M1);
    memcpy(&d[0], &h0, sizeof(uint32_t));
    memcpy(&d[1], &h1, sizeof(uint32_t));
    memcpy(&d[2], &h2, sizeof(uint32_t));
    memcpy(&d[3], &h3, sizeof(uint32_t));
}

__device__ __forceinline__ __half2 safe_ue4m3x2_to_h2(uint32_t db) {
    const uint32_t b0 = db & 0xffu;
    const uint32_t b1 = (db >> 8) & 0xffu;
    const uint32_t clean = (b0 < 0x7Fu ? b0 : 0u) | ((b1 < 0x7Fu ? b1 : 0u) << 8);
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2(static_cast<__nv_fp8x2_storage_t>(clean), __NV_E4M3);
    __half2 h;
    memcpy(&h, &hr, sizeof(h));
    return h;
}

__device__ __forceinline__ float e2m1_val(unsigned code) {
    const unsigned m = code & 7u;
    const float mag = (m < 2u) ? (0.5f * static_cast<float>(m))
                               : (static_cast<float>(2u + (m & 1u)) * static_cast<float>(1u << (m >> 1)) * 0.25f);
    return (code & 8u) ? -mag : mag;
}

__device__ __forceinline__ float ue4m3_val(uint8_t s) {
    return __half2float(__half(__nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(s), __NV_E4M3)));
}

// Quantize one 16-element group v[0..15] into one NVFP4 term and subtract in place for term 2.
__device__ __forceinline__ void quant_term16_adj(float (&v)[16], float g_r,
                                                 uint32_t& c_lo, uint32_t& c_hi, uint32_t& d_byte) {
    float amax = 0.0f;
#pragma unroll
    for (int i = 0; i < 16; ++i) amax = fmaxf(amax, fabsf(v[i]));
    uint8_t d = 0u;
    if (g_r > 0.0f) {
        d = static_cast<uint8_t>(__nv_cvt_float_to_fp8(amax / (6.0f * g_r), __NV_SATFINITE, __NV_E4M3));
        if (d >= 0x7Fu) d = 0x7Eu;
    }
    d_byte = static_cast<uint32_t>(d);
    const float step = ue4m3_val(d) * g_r;
    const float inv = (step > 0.0f) ? (1.0f / step) : 0.0f;
    uint32_t lo = 0u, hi = 0u;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        uint8_t b0 = 0u, b1 = 0u;
        if (step > 0.0f) {
            b0 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
                make_float2(v[2 * j] * inv, v[2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest));
            if ((b0 & 0x07u) == 0u) b0 &= 0xF0u;
            if ((b0 & 0x70u) == 0u) b0 &= 0x0Fu;

            b1 = static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(
                make_float2(v[8 + 2 * j] * inv, v[8 + 2 * j + 1] * inv), __NV_E2M1, cudaRoundNearest));
            if ((b1 & 0x07u) == 0u) b1 &= 0xF0u;
            if ((b1 & 0x70u) == 0u) b1 &= 0x0Fu;
        }
        lo |= static_cast<uint32_t>(b0) << (j * 8);
        hi |= static_cast<uint32_t>(b1) << (j * 8);
        v[2 * j]         -= e2m1_val(b0 & 15u) * step;
        v[2 * j + 1]     -= e2m1_val(b0 >> 4)  * step;
        v[8 + 2 * j]     -= e2m1_val(b1 & 15u) * step;
        v[8 + 2 * j + 1] -= e2m1_val(b1 >> 4)  * step;
    }
    c_lo = lo;
    c_hi = hi;
}

__device__ __forceinline__ int swz_q128(int row, int chunk) {
    return (row << 7) + ((chunk ^ (row & 7)) << 4);
}

__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}

__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}

__device__ __forceinline__ void mma16816_f16(uint32_t* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}

__device__ __forceinline__ void mma_nvfp4_m16n8k64(
    float* d, const uint32_t* a, uint32_t b0, uint32_t b1, uint32_t sfa, uint32_t sfb) {
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3}, %10, {0, 0}, %11, {0, 0};\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1), "r"(sfa), "r"(sfb));
}

template <int BYTES>
__device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = smem_addr(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], %2, %3;\n" ::"r"(sa), "l"(gmem), "n"(BYTES),
                 "r"(valid ? BYTES : 0));
}

__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::: "memory"); }

template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N) : "memory");
}

__device__ __forceinline__ int pair_lower_bound(const int32_t* __restrict__ arr, int lo, int hi, int32_t target) {
    while (lo < hi) {
        const int mid = lo + ((hi - lo) >> 1);
        if (__ldg(arr + mid) < target) lo = mid + 1;
        else hi = mid;
    }
    return lo;
}

__device__ __forceinline__ int pair_shfl_lb16(int32_t arr_lane, int rem, int32_t target) {
    int lo = 0;
#pragma unroll
    for (int step = 8; step >= 1; step >>= 1) {
        const int mid = lo + step;
        const int32_t v = __shfl_sync(0xffffffffu, arr_lane, mid);
        if (mid < rem && v < target) lo = mid;
    }
    const int32_t v0 = __shfl_sync(0xffffffffu, arr_lane, lo);
    if (lo < rem && v0 < target) ++lo;
    return lo;
}

__device__ __forceinline__ bool pair_next_merged_tile(const int32_t* __restrict__ ids0,
                                                      const int32_t* __restrict__ ids1,
                                                      int& p0, int e0, int& p1, int e1,
                                                      int lane, int& cells_lane,
                                                      uint32_t& m0_bits, uint32_t& m1_bits) {
    const int rem0 = min(TILE, e0 - p0);
    const int rem1 = min(TILE, e1 - p1);
    if (rem0 == 0 && rem1 == 0) {
        cells_lane = -1;
        m0_bits = 0u;
        m1_bits = 0u;
        return false;
    }
    if (rem1 == 0) {
        const int r = lane & 15;
        cells_lane = (r < rem0) ? __ldg(ids0 + p0 + r) : -1;
        m0_bits = (1u << rem0) - 1u;
        m1_bits = 0u;
        p0 += rem0;
        return true;
    }
    if (rem0 == 0) {
        const int r = lane & 15;
        cells_lane = (r < rem1) ? __ldg(ids1 + p1 + r) : -1;
        m0_bits = 0u;
        m1_bits = (1u << rem1) - 1u;
        p1 += rem1;
        return true;
    }

    const int32_t a_val = (lane < rem0) ? __ldg(ids0 + p0 + lane) : 0x7fffffff;
    const int32_t b_val = (lane < rem1) ? __ldg(ids1 + p1 + lane) : 0x7fffffff;

    const int lb_b = pair_shfl_lb16(b_val, rem1, a_val);
    const int lb_a = pair_shfl_lb16(a_val, rem0, b_val);

    const int32_t a_at_lba = __shfl_sync(0xffffffffu, a_val, lb_a & 15);
    const bool b_is_dup = (lane < rem1) && (lb_a < rem0) && (a_at_lba == b_val);
    const uint32_t b_uniq_mask = __ballot_sync(0xffffffffu, (lane < rem1) && !b_is_dup);

    const int rank_a = lane + __popc(b_uniq_mask & ((1u << lb_b) - 1u));
    const int rank_b = lb_a + __popc(b_uniq_mask & ((1u << lane) - 1u));

    const bool take_a = (lane < rem0) && (rank_a < TILE);
    const bool take_b = (lane < rem1) && (rank_b < TILE);

    const int take0 = __popc(__ballot_sync(0xffffffffu, take_a));
    const int take1 = __popc(__ballot_sync(0xffffffffu, take_b));

    uint32_t m0 = take_a ? (1u << rank_a) : 0u;
    uint32_t m1 = take_b ? (1u << rank_b) : 0u;
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) {
        m0 |= __shfl_xor_sync(0xffffffffu, m0, o);
        m1 |= __shfl_xor_sync(0xffffffffu, m1, o);
    }

    const int r = lane & 15;
    const uint32_t lo_mask = (1u << r) - 1u;
    const int src_a = __popc(m0 & lo_mask);
    const int src_b = __popc(m1 & lo_mask);
    const int32_t ca = __shfl_sync(0xffffffffu, a_val, src_a & 15);
    const int32_t cb = __shfl_sync(0xffffffffu, b_val, src_b & 15);
    cells_lane = ((m0 >> r) & 1u) ? ca : (((m1 >> r) & 1u) ? cb : -1);

    m0_bits = m0;
    m1_bits = m1;
    p0 += take0;
    p1 += take1;
    return true;
}

#endif  // __CUDA_ARCH_FEAT_SM120_ALL || __CUDA_ARCH_FEAT_SM121_ALL

template <bool GATE, bool HAS_PFX>
__global__ void __launch_bounds__(THREADS, 3)
prompt_attn_pair_nvfp4_f16pv_sm120_kernel(QsaPairNvfp4F16PvArgs a) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    extern __shared__ __align__(16) unsigned char smem_raw[];
    SmemPairMxf4Qk& S = *reinterpret_cast<SmemPairMxf4Qk*>(smem_raw);

    const int pair_idx = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int q0 = pair_idx * 2;
    const int q1 = q0 + 1;
    const bool has_q1 = (q1 < a.rows);
    const int n_head = a.n_head;
    const int n_kv = a.n_kv;

    const float* const q0_ptr = a.q + ((size_t) q0 * n_head + (size_t) kvh * G) * HD;
    const float* const q1_ptr = has_q1 ? (a.q + ((size_t) q1 * n_head + (size_t) kvh * G) * HD) : nullptr;

    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // Prologue: quantize Q0[8] + Q1[8] (16 rows x 256 dims) ONCE into 2-term XOR-swizzled planar NVFP4.
    // Each row r gets an independent global scale g_r so q0/q1 (and individual heads) never interfere.
    {
        const int grp = lane & 15;
        const int sub_r = lane >> 4;
#pragma unroll
        for (int it = 0; it < 2; ++it) {
            const int r = warp * 4 + it * 2 + sub_r;
            const bool is_q1 = (r >= G);
            const int h = is_q1 ? (r - G) : r;
            const bool live = !is_q1 || has_q1;
            const float* const qp = is_q1 ? q1_ptr : q0_ptr;

            float v[16];
            float amax = 0.0f;
            if (live) {
                const float4* const p4 = reinterpret_cast<const float4*>(qp + (size_t) h * HD + grp * 16);
#pragma unroll
                for (int q = 0; q < 4; ++q) {
                    const float4 t4 = p4[q];
                    v[4 * q + 0] = t4.x;
                    v[4 * q + 1] = t4.y;
                    v[4 * q + 2] = t4.z;
                    v[4 * q + 3] = t4.w;
                    amax = fmaxf(amax, fmaxf(fmaxf(fabsf(t4.x), fabsf(t4.y)), fmaxf(fabsf(t4.z), fabsf(t4.w))));
                }
            } else {
#pragma unroll
                for (int i = 0; i < 16; ++i) v[i] = 0.0f;
            }
#pragma unroll
            for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o));
            const float g_r = (amax < 7.88860905e-31f) ? 0.0f : (amax / (6.0f * 448.0f));
            if (grp == 0) S.q_gscale[r] = g_r * a.scale_log2;

            const int swz_off = swz_q128(r, grp >> 1) + ((grp & 1) << 3);
#pragma unroll
            for (int tm = 0; tm < 2; ++tm) {
                uint32_t c_lo, c_hi, d_byte;
                quant_term16_adj(v, g_r, c_lo, c_hi, d_byte);
                *reinterpret_cast<uint2*>(S.q_codes[tm] + swz_off) = make_uint2(c_lo, c_hi);

                const uint32_t s0 = d_byte;
                const uint32_t s1 = __shfl_xor_sync(0xffffffffu, d_byte, 1);
                const uint32_t s2 = __shfl_xor_sync(0xffffffffu, d_byte, 2);
                const uint32_t s3 = __shfl_xor_sync(0xffffffffu, s1, 2);
                if ((grp & 3) == 0) {
                    S.q_scales[tm][grp >> 2][r] = s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
                }
            }
        }
    }
    __syncthreads();

    const float qdown0 = S.q_gscale[gid];
    const float qdown1 = S.q_gscale[gid + 8];

    const int32_t* const ids0 = a.sel_ids + (size_t) q0 * a.sel_cap;
    const int32_t* const ids1 = has_q1 ? (a.sel_ids + (size_t) q1 * a.sel_cap) : nullptr;
    const int n0 = __ldg(a.sel_count + q0);
    const int n1 = has_q1 ? __ldg(a.sel_count + q1) : 0;

    int p0 = 0, e0 = 0, p1 = 0, e1 = 0;
    if (n0 >= n1 && n0 > 0) {
        p0 = (n0 * warp) / NWARP;
        e0 = (n0 * (warp + 1)) / NWARP;
        if (n1 > 0) {
            p1 = (warp == 0) ? 0 : pair_lower_bound(ids1, 0, n1, __ldg(ids0 + p0));
            e1 = (warp == NWARP - 1) ? n1 : pair_lower_bound(ids1, 0, n1, __ldg(ids0 + e0));
        }
    } else if (n1 > 0) {
        p1 = (n1 * warp) / NWARP;
        e1 = (n1 * (warp + 1)) / NWARP;
        if (n0 > 0) {
            p0 = (warp == 0) ? 0 : pair_lower_bound(ids0, 0, n0, __ldg(ids1 + p1));
            e0 = (warp == NWARP - 1) ? n0 : pair_lower_bound(ids0, 0, n0, __ldg(ids1 + e1));
        }
    }

    unsigned char* const k_s = &S.k_raw[warp][0];
    unsigned char* const v_s = &S.v_stg[warp][0];
    const __half* const vsc = reinterpret_cast<const __half*>(v_s + NV4_SCALE_OFF);

    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1LL;
        if constexpr (HAS_PFX) {
            return static_cast<long long>(cell);  // ring == 0 enforced by host launcher for 2-segment CoW
        } else {
            return a.ring > 0 ? static_cast<long long>(cell % a.ring) : static_cast<long long>(cell);
        }
    };

    auto issue_nvfp4_raw = [&](long long r, const uint8_t* pool, const uint8_t* pfx_pool, unsigned char* dst) {
        if constexpr (!HAS_PFX) (void) pfx_pool;
        constexpr int PIECES = TILE * (NV4_ROWB / 16);  // 144 16B pieces
#pragma unroll
        for (int k = 0; k < (PIECES + 31) / 32; ++k) {
            const int i = lane + 32 * k;
            const int row = min(i, PIECES - 1) / (NV4_ROWB / 16);
            const int pc = i % (NV4_ROWB / 16);
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            if (i < PIECES) {
                const bool ok = rr >= 0;
                if constexpr (HAS_PFX) {
                    const bool in_pfx = !ok || (rr < a.pfx_len);
                    const long long lr = in_pfx ? rr : (rr - a.pfx_len);
                    const uint8_t* src = in_pfx ? pfx_pool : pool;
                    const size_t off = ok ? (((size_t) lr * n_kv + kvh) * NV4_ROWB + pc * 16) : 0;
                    cp_async_zfill<16>(dst + NV4_RAW_OFF + row * NV4_ROWB + pc * 16, src + off, ok);
                } else {
                    const size_t off = ok ? (((size_t) rr * n_kv + kvh) * NV4_ROWB + pc * 16) : 0;
                    cp_async_zfill<16>(dst + NV4_RAW_OFF + row * NV4_ROWB + pc * 16, pool + off, ok);
                }
            }
        }
    };

    auto decode_v_scales = [&]() {
        const uint16_t* const raw16 = reinterpret_cast<const uint16_t*>(v_s + NV4_RAW_OFF);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = lane + 32 * it;
            const int row = item >> 3, p = item & 7;
            const uint32_t db = raw16[row * (NV4_ROWB / 2) + 64 + p];
            *reinterpret_cast<__half2*>(v_s + NV4_SCALE_OFF + row * 32 + 4 * p) = safe_ue4m3x2_to_h2(db);
        }
        __syncwarp();
    };

    uint32_t oh[16][2][2];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) oh[b][h][0] = oh[b][h][1] = 0u;
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0f, l1 = 0.0f;

    int cur_cell = -1, next_cell = -1;
    uint32_t cur_m0 = 0u, cur_m1 = 0u, next_m0 = 0u, next_m1 = 0u;
    bool has_cur = pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, cur_cell, cur_m0, cur_m1);
    bool has_next = has_cur ? pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, next_cell, next_m0, next_m1)
                            : false;

    const long long r_cur = has_cur ? row_of(cur_cell) : -1LL;
    long long r_next = has_next ? row_of(next_cell) : -1LL;
    if (has_cur) issue_nvfp4_raw(r_cur, a.k_nv4, a.pfx_k_nv4, k_s);
    cp_async_commit();
    if (has_cur) issue_nvfp4_raw(r_cur, a.v_nv4, a.pfx_v_nv4, v_s);
    cp_async_commit();

    const int a_mat = lane >> 3;
    const int a_row = (lane & 7) + ((a_mat & 1) << 3);
    const int a_sub = a_mat >> 1;
    const int q_sc_row = gid + ((lid & 1) << 3);
    // 0-bank-conflict ldmatrix.x4 loads all 16 keys x 32 bytes (nt=0 in kb[0..1], nt=1 in kb[2..3]).
    const int k_ld_row = (lane & 7) + ((a_mat >> 1) << 3);
    const int k_ld_sub = (a_mat & 1) << 4;
    const float NEG = neg_inf();

    // Main loop: 0 __syncthreads(), 0 K-unpack, 0 K-scale-decode.
    while (has_cur) {
        cp_async_wait<1>();
        __syncwarp();

        float score[2][4];
        score[0][0] = score[0][1] = score[0][2] = score[0][3] = 0.0f;
        score[1][0] = score[1][1] = score[1][2] = score[1][3] = 0.0f;

#pragma unroll
        for (int k64 = 0; k64 < 4; ++k64) {
            uint32_t kb[4];
            ldsm_x4(kb, smem_addr(k_s + k_ld_row * NV4_ROWB + k64 * 32 + k_ld_sub));
            const uint32_t sfb0 = *reinterpret_cast<const uint32_t*>(k_s + gid * NV4_ROWB + 128 + k64 * 4);
            const uint32_t sfb1 = *reinterpret_cast<const uint32_t*>(k_s + (gid + 8) * NV4_ROWB + 128 + k64 * 4);

            uint32_t qa0[4], qa1[4];
            ldsm_x4(qa0, smem_addr(S.q_codes[0] + swz_q128(a_row, 2 * k64 + a_sub)));
            const uint32_t sfa0 = S.q_scales[0][k64][q_sc_row];
            mma_nvfp4_m16n8k64(score[0], qa0, kb[0], kb[1], sfa0, sfb0);
            mma_nvfp4_m16n8k64(score[1], qa0, kb[2], kb[3], sfa0, sfb1);

            ldsm_x4(qa1, smem_addr(S.q_codes[1] + swz_q128(a_row, 2 * k64 + a_sub)));
            const uint32_t sfa1 = S.q_scales[1][k64][q_sc_row];
            mma_nvfp4_m16n8k64(score[0], qa1, kb[0], kb[1], sfa1, sfb0);
            mma_nvfp4_m16n8k64(score[1], qa1, kb[2], kb[3], sfa1, sfb1);
        }

        __syncwarp();
        if (has_next) issue_nvfp4_raw(r_next, a.k_nv4, a.pfx_k_nv4, k_s);
        cp_async_commit();

        float bm0 = NEG, bm1 = NEG;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int k0 = nt * 8 + 2 * lid;
            const int k1 = k0 + 1;
            score[nt][0] = ((cur_m0 >> k0) & 1u) ? score[nt][0] * qdown0 : NEG;
            score[nt][1] = ((cur_m0 >> k1) & 1u) ? score[nt][1] * qdown0 : NEG;
            score[nt][2] = ((cur_m1 >> k0) & 1u) ? score[nt][2] * qdown1 : NEG;
            score[nt][3] = ((cur_m1 >> k1) & 1u) ? score[nt][3] * qdown1 : NEG;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
        }

        // Overflow-safe uniform re-anchoring (identical to prompt_attn_pair_nvfp4_f16pv_kernel).
        float nm0 = fmaxf(m0, bm0);
        float nm1 = fmaxf(m1, bm1);
        if (l0 > 128.0f && nm0 != NEG) nm0 += 4.0f;
        if (l1 > 128.0f && nm1 != NEG) nm1 += 4.0f;
        const float base0 = (nm0 == NEG) ? 0.0f : nm0;
        const float base1 = (nm1 == NEG) ? 0.0f : nm1;
        const float al0 = (m0 == NEG || nm0 == NEG) ? 0.0f : ex2_ftz(m0 - nm0);
        const float al1 = (m1 == NEG || nm1 == NEG) ? 0.0f : ex2_ftz(m1 - nm1);
        m0 = nm0;
        m1 = nm1;

        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = (score[nt][0] == NEG) ? 0.0f : ex2_ftz(score[nt][0] - base0);
            pr[nt][1] = (score[nt][1] == NEG) ? 0.0f : ex2_ftz(score[nt][1] - base0);
            pr[nt][2] = (score[nt][2] == NEG) ? 0.0f : ex2_ftz(score[nt][2] - base1);
            pr[nt][3] = (score[nt][3] == NEG) ? 0.0f : ex2_ftz(score[nt][3] - base1);
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bl0 += __shfl_xor_sync(0xffffffffu, bl0, x);
            bl1 += __shfl_xor_sync(0xffffffffu, bl1, x);
        }
        const __half2 h_al0 = __float2half2_rn(al0);
        const __half2 h_al1 = __float2half2_rn(al1);
        const float q_al0 = __half2float(__low2half(h_al0));
        const float q_al1 = __half2float(__low2half(h_al1));
        l0 = fmaf(l0, q_al0, bl0);
        l1 = fmaf(l1, q_al1, bl1);
        if (!__all_sync(0xffffffffu, q_al0 == 1.0f && q_al1 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    oh[b][h][0] = h2_to_u32(__hmul2(u32_to_h2(oh[b][h][0]), h_al0));
                    oh[b][h][1] = h2_to_u32(__hmul2(u32_to_h2(oh[b][h][1]), h_al1));
                }
        }

        cp_async_wait<1>();
        __syncwarp();
        decode_v_scales();
        uint32_t pa[4];
        pa[0] = pack_h2(pr[0][0], pr[0][1]);
        pa[1] = pack_h2(pr[0][2], pr[0][3]);
        pa[2] = pack_h2(pr[1][0], pr[1][1]);
        pa[3] = pack_h2(pr[1][2], pr[1][3]);
        const int key = 2 * lid;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            const unsigned char* const vb = v_s + NV4_RAW_OFF + 8 * g + gid;
            const uint32_t w = static_cast<uint32_t>(vb[NV4_ROWB * key]) |
                               (static_cast<uint32_t>(vb[NV4_ROWB * (key + 1)]) << 8) |
                               (static_cast<uint32_t>(vb[NV4_ROWB * (key + 8)]) << 16) |
                               (static_cast<uint32_t>(vb[NV4_ROWB * (key + 9)]) << 24);
            uint32_t d[4];
            safe_e2m1x8_f16x2(w, d);
            const __half2 s01 = __halves2half2(vsc[key * 16 + g], vsc[(key + 1) * 16 + g]);
            const __half2 s89 = __halves2half2(vsc[(key + 8) * 16 + g], vsc[(key + 9) * 16 + g]);
            const uint32_t pe0 = __byte_perm(d[0], d[1], 0x5410u);
            const uint32_t po0 = __byte_perm(d[0], d[1], 0x7632u);
            const uint32_t pe1 = __byte_perm(d[2], d[3], 0x5410u);
            const uint32_t po1 = __byte_perm(d[2], d[3], 0x7632u);
            const uint32_t be[2] = {h2_to_u32(__hmul2(u32_to_h2(pe0), s01)),
                                    h2_to_u32(__hmul2(u32_to_h2(pe1), s89))};
            const uint32_t bo[2] = {h2_to_u32(__hmul2(u32_to_h2(po0), s01)),
                                    h2_to_u32(__hmul2(u32_to_h2(po1), s89))};
            mma16816_f16(oh[g][0], pa, be);
            mma16816_f16(oh[g][1], pa, bo);
        }

        __syncwarp();
        if (has_next) issue_nvfp4_raw(r_next, a.v_nv4, a.pfx_v_nv4, v_s);
        cp_async_commit();

        has_cur = has_next;
        cur_m0 = next_m0;
        cur_m1 = next_m1;
        if (has_cur) {
            has_next = pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, next_cell, next_m0, next_m1);
            r_next = has_next ? row_of(next_cell) : -1LL;
        }
    }
    cp_async_wait<0>();
    // Ensure all warps have finished reading S.q_* and S.k_raw/v_stg before writing S.mw/S.lw/S.mrg.
    __syncthreads();

    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();

    float* const out0 = a.out ? (a.out + ((size_t) q0 * n_head + (size_t) kvh * G) * HD) : nullptr;
    float* const out1 = (a.out && has_q1) ? (a.out + ((size_t) q1 * n_head + (size_t) kvh * G) * HD) : nullptr;
    const float* qf0 = nullptr;
    const float* qf1 = nullptr;
    QB* q8_out0 = nullptr;
    QB* q8_out1 = nullptr;
    if constexpr (GATE) {
        qf0 = qg_ptr_offset(a.qg, ((size_t) q0 * n_head + (size_t) kvh * G) * (2 * HD) + HD, a.qg_bf16);
        if (has_q1) qf1 = qg_ptr_offset(a.qg, ((size_t) q1 * n_head + (size_t) kvh * G) * (2 * HD) + HD, a.qg_bf16);
        if (a.q8_out) {
            QB* const qb_base = reinterpret_cast<QB*>(a.q8_out);
            q8_out0 = qb_base + (((size_t) q0 * n_head + (size_t) kvh * G) * HD) / 32;
            if (has_q1) q8_out1 = qb_base + (((size_t) q1 * n_head + (size_t) kvh * G) * HD) / 32;
        }
    }

    float M0 = NEG, M1 = NEG;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = (m0 == NEG || M0 == NEG) ? 0.0f : ex2_ftz(m0 - M0);
    const float f1 = (m1 == NEG || M1 == NEG) ? 0.0f : ex2_ftz(m1 - M1);

    float* const mrg = S.mrg;
    constexpr int PASSES = SmemPairMxf4Qk::PASSES;
    constexpr int OSTRIDE = SmemPairMxf4Qk::OSTRIDE;
    constexpr int PD = HD / PASSES;  // 64 dims/pass
    constexpr int PB = 16 / PASSES;  // 4 blocks/pass
    const int n_rows_out = has_q1 ? 16 : 8;
    const int total_i = n_rows_out * (PD / 4);

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int bi = 0; bi < PB; ++bi) {
            const int b = pass * PB + bi;
            const int dl = 16 * bi + 4 * lid;
            const float2 e0 = __half22float2(u32_to_h2(oh[b][0][0]));
            const float2 o0 = __half22float2(u32_to_h2(oh[b][1][0]));
            float* const r0 = mrg + ((size_t) warp * 16 + gid) * OSTRIDE;
            *reinterpret_cast<float4*>(r0 + dl) = make_float4(e0.x * f0, o0.x * f0, e0.y * f0, o0.y * f0);
            if (has_q1) {
                const float2 e1 = __half22float2(u32_to_h2(oh[b][0][1]));
                const float2 o1 = __half22float2(u32_to_h2(oh[b][1][1]));
                float* const r1 = mrg + ((size_t) warp * 16 + gid + 8) * OSTRIDE;
                *reinterpret_cast<float4*>(r1 + dl) = make_float4(e1.x * f1, o1.x * f1, e1.y * f1, o1.y * f1);
            }
        }
        __syncthreads();

        for (int i = t; i < total_i; i += THREADS) {
            const int r = i / (PD / 4);
            const int dl = (i % (PD / 4)) * 4;
            const int d = pass * PD + dl;
            const bool is_q1 = (r >= G);
            const int h = is_q1 ? (r - G) : r;

            float Mr = NEG;
#pragma unroll
            for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
            float L = 0.0f;
            float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
            for (int w = 0; w < NWARP; ++w) {
                const float mw = S.mw[w][r];
                L += (mw == NEG || Mr == NEG) ? 0.0f : S.lw[w][r] * ex2_ftz(mw - Mr);
                const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * 16 + r) * OSTRIDE + dl);
                acc.x += v.x;
                acc.y += v.y;
                acc.z += v.z;
                acc.w += v.w;
            }
            const float inv = L > 0.0f ? 1.0f / L : 0.0f;
            float4 out_v = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
            if constexpr (GATE) {
                const float* const qf = is_q1 ? qf1 : qf0;
                const float4 g = load_qg4(qf, (size_t) h * (2 * HD) + d, a.qg_bf16);
                out_v = make_float4(gate_fast(out_v.x, g.x), gate_fast(out_v.y, g.y),
                                    gate_fast(out_v.z, g.z), gate_fast(out_v.w, g.w));
            }
            float* const attn = is_q1 ? out1 : out0;
            if (attn) *reinterpret_cast<float4*>(attn + (size_t) h * HD + d) = out_v;

            if constexpr (GATE) {
                QB* const q8_dst = is_q1 ? q8_out1 : q8_out0;
                if (q8_dst) {
                    float amax = fmaxf(fmaxf(fabsf(out_v.x), fabsf(out_v.y)),
                                       fmaxf(fabsf(out_v.z), fabsf(out_v.w)));
                    float sum = (out_v.x + out_v.y) + (out_v.z + out_v.w);
#pragma unroll
                    for (int o_s = 4; o_s > 0; o_s >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o_s));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o_s);
                    }
                    const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                    QB* const qb = q8_dst + ((size_t) h * HD + d) / 32;
                    const int sub = (d & 31) >> 2;
                    qb->qs[4 * sub + 0] = strata::kernels::q8_1_quant(out_v.x, d_q, amax);
                    qb->qs[4 * sub + 1] = strata::kernels::q8_1_quant(out_v.y, d_q, amax);
                    qb->qs[4 * sub + 2] = strata::kernels::q8_1_quant(out_v.z, d_q, amax);
                    qb->qs[4 * sub + 3] = strata::kernels::q8_1_quant(out_v.w, d_q, amax);
                    if (sub == 0) qb->ds = strata::kernels::q8_1_ds(d_q, sum);
                } else if (a.q8p_codes) {
                    const int q_global = a.q8p_row_off + (is_q1 ? q1 : q0);
                    const int col = (kvh * G + h) * HD + d;
                    const unsigned mask = 0xffu << (((t & 31) >> 3) * 8);
                    float amax = fmaxf(fmaxf(fabsf(out_v.x), fabsf(out_v.y)),
                                       fmaxf(fabsf(out_v.z), fabsf(out_v.w)));
#pragma unroll
                    for (int o_s = 4; o_s > 0; o_s >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(mask, amax, o_s));
                    }
                    const float d_q = amax > 0.0f ? amax * (1.0f / 127.0f) : 0.0f;
                    const float id_q = amax > 0.0f ? (127.0f / amax) : 0.0f;
                    const char4 q4{q8p_fuse::q8p_quant_clamp(out_v.x, id_q),
                                   q8p_fuse::q8p_quant_clamp(out_v.y, id_q),
                                   q8p_fuse::q8p_quant_clamp(out_v.z, id_q),
                                   q8p_fuse::q8p_quant_clamp(out_v.w, id_q)};
                    *reinterpret_cast<char4*>(a.q8p_codes + (size_t) q_global * (size_t) (n_head * HD) +
                                              (size_t) col) = q4;
                    if ((d & 31) == 0) {
                        a.q8p_scales[(size_t) (col >> 5) * (size_t) a.q8p_sc_ld + (size_t) q_global] = d_q;
                    }
                }
            }
        }
    }
#else
    (void) a;
    __trap();
#endif
}

__global__ void q4_qsa_pair_f16pv_sm120_probe_kernel(int* out) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    *out = 1;
#else
    *out = 0;
#endif
}

bool ensure_sm120_ready(int dev, cudaStream_t st) noexcept {
    if (dev < 0 || dev >= 64) return false;
    const bool pending = (cudaPeekAtLastError() != cudaSuccess);
    int cur_dev = -1;
    if (cudaGetDevice(&cur_dev) != cudaSuccess || cur_dev != dev) {
        if (!pending) (void) cudaGetLastError();
        return false;
    }

    int cur = g_sm120_ready_state[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;

    // Never clobber a pre-existing sticky CUDA error on cold probe.
    if (pending) return false;

    // Capture-safe: fail closed on cold capture without poisoning g_sm120_ready_state[dev].
    cudaStreamCaptureStatus cap = cudaStreamCaptureStatusNone;
    if (cudaStreamIsCapturing(st, &cap) != cudaSuccess || cap != cudaStreamCaptureStatusNone) {
        (void) cudaGetLastError();
        return false;
    }

    std::lock_guard<std::mutex> lk(g_sm120_ready_mu);
    cur = g_sm120_ready_state[dev].load(std::memory_order_acquire);
    if (cur != 0) return cur > 0;

    int maj = 0, min = 0;
    const cudaError_t e_maj = cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, dev);
    const cudaError_t e_min =
        (e_maj == cudaSuccess) ? cudaDeviceGetAttribute(&min, cudaDevAttrComputeCapabilityMinor, dev) : e_maj;
    if (is_capture_error(e_maj) || is_capture_error(e_min)) {
        (void) cudaGetLastError();
        return false;
    }
    if (e_maj != cudaSuccess || e_min != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    if (maj != 12 || (min != 0 && min != 1)) {
        g_sm120_ready_state[dev].store(-1, std::memory_order_release);
        return false;
    }

    const void* const kfns[4] = {
        reinterpret_cast<const void*>(prompt_attn_pair_nvfp4_f16pv_sm120_kernel<false, false>),
        reinterpret_cast<const void*>(prompt_attn_pair_nvfp4_f16pv_sm120_kernel<true, false>),
        reinterpret_cast<const void*>(prompt_attn_pair_nvfp4_f16pv_sm120_kernel<false, true>),
        reinterpret_cast<const void*>(prompt_attn_pair_nvfp4_f16pv_sm120_kernel<true, true>),
    };
    const void* const all_fns[5] = {
        kfns[0],
        kfns[1],
        kfns[2],
        kfns[3],
        reinterpret_cast<const void*>(q4_qsa_pair_f16pv_sm120_probe_kernel),
    };
    for (const void* fn : all_fns) {
        cudaFuncAttributes fa{};
        const cudaError_t ef = cudaFuncGetAttributes(&fa, fn);
        if (is_capture_error(ef)) {
            (void) cudaGetLastError();
            return false;
        }
        if (ef != cudaSuccess || fa.ptxVersion < 120 || fa.binaryVersion < 120) {
            (void) cudaGetLastError();
            g_sm120_ready_state[dev].store(-1, std::memory_order_release);
            return false;
        }
    }
    for (const void* fn : kfns) {
        const cudaError_t ec = cudaFuncSetAttribute(fn, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        if (is_capture_error(ec)) {
            (void) cudaGetLastError();
            return false;
        }
        if (ec != cudaSuccess) (void) cudaGetLastError();
    }

    // Execute 1-thread probe to confirm the loaded cubin was actually compiled with sm_120a/sm_121a
    // arch-accelerated feature macros (not plain sm_120 PTX/cubin whose main kernel would __trap()).
    int* d = nullptr;
    if (cudaMalloc(&d, sizeof(int)) != cudaSuccess) {
        // Transient OOM or global capture on another stream: fail closed without caching -1.
        (void) cudaGetLastError();
        return false;
    }
    int h = 0;
    q4_qsa_pair_f16pv_sm120_probe_kernel<<<1, 1, 0, st>>>(d);
    cudaError_t probe_err = cudaGetLastError();
    if (probe_err == cudaSuccess) probe_err = cudaMemcpyAsync(&h, d, sizeof(int), cudaMemcpyDeviceToHost, st);
    if (probe_err == cudaSuccess) probe_err = cudaStreamSynchronize(st);
    (void) cudaFree(d);
    (void) cudaGetLastError();

    if (probe_err != cudaSuccess) {
        if (probe_err == cudaErrorNoKernelImageForDevice || probe_err == cudaErrorInvalidDeviceFunction) {
            g_sm120_ready_state[dev].store(-1, std::memory_order_release);
        }
        return false;
    }
    cur = (h == 1) ? 1 : -1;
    g_sm120_ready_state[dev].store(cur, std::memory_order_release);
    return h == 1;
}

template <bool GATE, bool HAS_PFX>
bool launch_sm120(const QsaPairNvfp4F16PvArgs& a, cudaStream_t st) {
    constexpr size_t bytes = sizeof(SmemPairMxf4Qk);
    const size_t hq = static_cast<size_t>(a.n_head) * HD;
    constexpr int kMaxChunkRows = 65535 * 2;
    for (int q0 = 0; q0 < a.rows; q0 += kMaxChunkRows) {
        const int nb = std::min(a.rows - q0, kMaxChunkRows);
        const int pairs = (nb + 1) >> 1;
        QsaPairNvfp4F16PvArgs sub = a;
        sub.q = a.q + static_cast<size_t>(q0) * hq;
        if (a.out) sub.out = a.out + static_cast<size_t>(q0) * hq;
        if (a.qg) sub.qg = qg_ptr_offset(a.qg, static_cast<size_t>(q0) * (2 * hq), a.qg_bf16);
        if (a.q8_out) sub.q8_out = reinterpret_cast<QB*>(a.q8_out) + static_cast<size_t>(q0) * (hq / 32);
        sub.sel_ids = a.sel_ids + static_cast<size_t>(q0) * a.sel_cap;
        sub.sel_count = a.sel_count + q0;
        sub.rows = nb;
        sub.q8p_row_off = a.q8p_row_off + q0;
        prompt_attn_pair_nvfp4_f16pv_sm120_kernel<GATE, HAS_PFX>
            <<<dim3(static_cast<unsigned>(pairs), static_cast<unsigned>(a.n_kv)), THREADS, bytes, st>>>(sub);
    }
    checked_launch("prompt_attn_pair_nvfp4_f16pv_sm120_kernel");
    return true;
}

}  // namespace

bool q4_qsa_pair_f16pv_sm120_enabled() noexcept {
    const int ov = g_qsa_pair_f16pv_sm120_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    if (!cuda_detail::cuda_autotune_enabled()) return false;
    return cuda_detail::active_cuda_tier_defaults().cuda_qsa_pair_nvfp4_mxf4qk;
}

void q4_qsa_pair_f16pv_sm120_set_override(int mode) noexcept {
    g_qsa_pair_f16pv_sm120_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_release);
}

bool q4_qsa_pair_f16pv_sm120_ready(void* stream) noexcept {
    if (!q4_qsa_pair_f16pv_sm120_enabled()) return false;
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return false;
    }
    return ensure_sm120_ready(dev, cs(stream));
}

void q4_qsa_pair_f16pv_sm120_preload(void* stream) noexcept {
    if (cudaPeekAtLastError() != cudaSuccess) return;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess || dev < 0 || dev >= 64) {
        (void) cudaGetLastError();
        return;
    }
    (void) ensure_sm120_ready(dev, cs(stream));
}

bool q4_qsa_pair_f16pv_sm120_try_launch(const QsaPairNvfp4F16PvArgs& a, bool has_pfx, int dev, void* stream) {
    if (!q4_qsa_pair_f16pv_sm120_enabled()) return false;
    if (dev < 0 || dev >= 64 || a.rows < 2 || a.n_kv <= 0 || a.n_head != a.n_kv * G || a.sel_cap <= 0) {
        return false;
    }
    if (!a.q || !a.k_nv4 || !a.v_nv4 || !a.sel_ids || !a.sel_count) return false;
    if ((reinterpret_cast<uintptr_t>(a.q) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(a.k_nv4) & 15u) != 0u) return false;
    if ((reinterpret_cast<uintptr_t>(a.v_nv4) & 15u) != 0u) return false;
    if (a.out && (reinterpret_cast<uintptr_t>(a.out) & 15u) != 0u) return false;
    if (a.qg && (reinterpret_cast<uintptr_t>(a.qg) & (a.qg_bf16 ? 7u : 15u)) != 0u) return false;
    if (has_pfx && (!a.pfx_k_nv4 || !a.pfx_v_nv4 || a.pfx_len < 0 || a.ring > 0 ||
                    (reinterpret_cast<uintptr_t>(a.pfx_k_nv4) & 15u) != 0u ||
                    (reinterpret_cast<uintptr_t>(a.pfx_v_nv4) & 15u) != 0u)) {
        return false;
    }
    if (a.q8p_codes && ((reinterpret_cast<uintptr_t>(a.q8p_codes) & 3u) != 0u || !a.q8p_scales ||
                        a.q8p_sc_ld <= 0 || a.q8p_row_off < 0)) {
        return false;
    }

    const cudaStream_t st = cs(stream);
    if (!ensure_sm120_ready(dev, st)) return false;

    if (has_pfx) {
        return (a.qg != nullptr) ? launch_sm120<true, true>(a, st)
                                 : launch_sm120<false, true>(a, st);
    }
    return (a.qg != nullptr) ? launch_sm120<true, false>(a, st)
                             : launch_sm120<false, false>(a, st);
}

}  // namespace strata::poly

#endif  // CUDART_VERSION >= 12080
#endif  // !STRATA_POLY_NO_QSA_PAIR_F16PV_SM120
