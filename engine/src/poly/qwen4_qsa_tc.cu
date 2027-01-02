// src/poly/qwen4_qsa_tc.cu - Opt-in (STRATA_QSA_V3=1) QSA v3 warp-specialized Tensor Core prompt attention,
// split-K attn_chunk_v2, and Tensor Core verify_attn (G=8, HD=256) for FP16, Q8_0 (Kvq8), and unrotated NVFP4-G16.
//
// Portions of the warp-specialized prompt attention and compact verify attention kernels are adapted from
// Basalt / Infernix (NInfer) under the Apache-2.0 license.
//
// Unlike rotated NVFP4 KV caches, PolyStrata's Qwen4 NVFP4-G16 cache is unrotated (128 packed contiguous-pair E2M1
// bytes + 16 UE4M3 scales = 144 B/head at HD=256), so both prompt_attn_warp_kernel and verify_attn execute directly
// on NVFP4-G16 with zero FWHT-256 overhead and full fused output sigmoid gating + optional Q8_1 quantization.
#if defined(STRATA_POLY_NO_SM80_CUDA)

#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"

namespace strata::poly {

bool q4_qsa_v3_enabled() { return false; }
void q4_qsa_v3_warmup(int) {}
void q4_qsa_v3_override(int) {}
bool q4_qsa_pair_nvfp4_enabled() noexcept { return false; }
void q4_qsa_pair_nvfp4_override(int) noexcept {}
bool q4_qsa_pair_q8_enabled() noexcept { return false; }
void q4_qsa_pair_q8_override(int) noexcept {}
bool q4_qsa_union_enabled() noexcept { return false; }
void q4_qsa_union_override(int) noexcept {}
int q4_qsa_union_cap() noexcept { return 0; }
void q4_qsa_union_set_cap(int) noexcept {}

bool q4_qsa_attend_v3(const float*, const uint16_t*, const uint16_t*, Kvq8, Kvq8,
                      const uint8_t*, const uint8_t*,
                      const int32_t*, int, const int32_t*,
                      float*, float*, size_t,
                      int, int, int, int, float, int, void*,
                      const float*, void*, int
#if defined(STRATA_POLY_HAS_KV_COW)
                      , const QsaKv2Seg*
#endif
                      , bool,
                      void*, int64_t, int,
                      bool) {
    return false;
}

bool q4_fattn_nvfp4_v3(const float*, const uint8_t*, const uint8_t*, int64_t, int,
                       float*, int, int, int, float, void*,
                       const float*, void*
#if defined(STRATA_POLY_HAS_KV_COW)
                       , const QsaKv2Seg*
#endif
                       ) {
    return false;
}

bool q4_multi_seg_attn_enabled() { return false; }
void q4_multi_seg_attn_override(int) {}
void q4_seg_attn_warmup(int) {}

bool q4_seg_attend_tc(const float*, const QsaSegSlot*, QsaSegRowMap,
                      const long long*, const int32_t*, int, const int32_t*,
                      float*, float*, size_t,
                      int, bool, int, int, int, int,
                      size_t, int, float, void*,
                      const float*, void*, const QsaSegRowMap*, bool) {
    return false;
}

namespace qwen4_preload_detail {
void preload_qwen4_qsa_tc_cubins() noexcept {}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#else  // !STRATA_POLY_NO_SM80_CUDA

#define STRATA_Q81_FASTMATH_DIV 1
#include "cuda_tier_query.hpp"
#include "poly_env.hpp"
#include "prefill_q8_fuse_cuda.cuh"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_qsa_pair_f16pv.hpp"
#include "qwen4_qsa_pair_q8_f16pv.hpp"
#include "strata/kernels/pdl.hpp"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

using strata::kernels::launch_pdl;
using strata::kernels::pdl_trigger;
using strata::kernels::pdl_wait;

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

// Default ON on CUDA SM80+ (STRATA_QSA_V3=0 turns OFF, STRATA_QSA_V3=2 forces attn_chunk_v2 for decode).
std::atomic<int> g_qsa_v3_override{-1};
std::atomic<int> g_qsa_union_override{-1};
std::atomic<int> g_qsa_union_cap_override{0};
std::atomic<int> g_qsa_pair_nvfp4_override{-1};
std::atomic<int> g_qsa_pair_q8_override{-1};

constexpr int UQ = 8;
constexpr int UHEADS = 8;
constexpr int UWIN = 32768;
constexpr int UWORDS = UWIN / 32;
constexpr int ULIMIT_MAX = 2048;   // PR #1964: raised from 1280 -> 2048
constexpr int UFALLBACK = -1;

struct UnionBlock {
    int id;
    unsigned membership;   // bit 8 * (cell & 3) + query_in_tile
};

struct UnionTile {
    int count;
    unsigned live;
    UnionBlock blocks[ULIMIT_MAX];
};

int qsa_union_mode() {
    const int ov = g_qsa_union_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0 ? 2 : 0;   // override 1 = all 3 KV formats, 0 = off
    static const int env_mode = []() {
        const char* s = env::env_nonempty_str("STRATA_POLY_QSA_UNION");
        // Default auto (1) on SM80+: enabled for FP16 KV (validated +0.10..+2.00% on RTX 4090 D with KLD <= 2.1e-5);
        // STRATA_POLY_QSA_UNION=1 forces all 3 KV formats (FP16/Q8_0/NVFP4); =0 disables completely.
        if (!s) return 1;
        return s[0] != '0' ? 2 : 0;
    }();
    return env_mode;
}

int qsa_union_cap_limit() {
    const int ov = g_qsa_union_cap_override.load(std::memory_order_relaxed);
    if (ov > 0) return std::min(ov, ULIMIT_MAX);
    return ULIMIT_MAX;
}

int qsa_v3_mode() {
    const int ov = g_qsa_v3_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov;
    static const int env_mode = []() {
        const char* s = env::env_nonempty_str("STRATA_QSA_V3");
        if (!s) return 1;
        if (s[0] == '0') return 0;
        const int v = std::atoi(s);
        return v > 0 ? v : 1;
    }();
    return env_mode;
}

bool qsa_pair_nvfp4_enabled() noexcept {
    const int ov = g_qsa_pair_nvfp4_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const int env_v = []() noexcept {
        const char* s = env::env_nonempty_str("STRATA_POLY_QSA_PAIR_NVFP4");
        if (!s) return -1;
        return s[0] != '0' ? 1 : 0;
    }();
    if (env_v >= 0) return env_v != 0;
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return STRATA_CUDA_TIER_BOOL("qsa_pair_nvfp4");
#else
    return false;
#endif
}

bool qsa_pair_q8_enabled() noexcept {
    const int ov = g_qsa_pair_q8_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    if (const char* s = env::env_nonempty_str("STRATA_POLY_QSA_PAIR_Q8")) return s[0] != '0';
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return STRATA_CUDA_TIER_BOOL("qsa_pair_q8");
#else
    return false;
#endif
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

bool a16(const void* p) { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0; }

struct QB {   // q8_1 block matching native_quantize_q8_1 (36 bytes)
    half2 ds;
    int8_t qs[32];
};
static_assert(sizeof(QB) == 36, "q8_1 block");

constexpr int HD = 256;
constexpr int TILE = 16;
constexpr int THREADS = 128;
constexpr int NWARP = THREADS / 32;
constexpr int QROW = HD * 2;
constexpr int KROW = HD;
constexpr int NSC_Q8 = HD / 32;            // PolyStrata Kvq8: 8 FP16 scales per 256-dim head (16 bytes)
constexpr int HALF_BYTES_Q8 = TILE * KROW + TILE * (NSC_Q8 * 2);   // 4096 + 256 = 4352 B
constexpr int F16_ROW = HD * 2;
constexpr int F16_TILE_BYTES = TILE * F16_ROW;                      // 8192 B
constexpr int NV4_ROWB = 144;                                       // 128 B packed E2M1 + 16 B UE4M3 scales
constexpr int NV4_RAW_BYTES = TILE * NV4_ROWB;                      // 2304 B
constexpr int NV4_SCALE_BYTES = TILE * 32;                          // 16 decoded FP16 scales per cell = 512 B
constexpr int NVFP4_TILE_BYTES = NV4_RAW_BYTES + NV4_SCALE_BYTES;   // 2816 B
constexpr int NV4_RAW_OFF = 0;
constexpr int NV4_SCALE_OFF = NV4_RAW_BYTES;

constexpr int KV3_FP16 = 0;
constexpr int KV3_Q8 = 1;
constexpr int KV3_NVFP4 = 2;

// ---- Device math & PTX helpers ----

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ float neg_inf() { return -__int_as_float(0x7f800000); }

__device__ __forceinline__ float ex2_ftz(float x) {
    float y;
    asm("ex2.approx.ftz.f32 %0, %1;\n" : "=f"(y) : "f"(x));
    return y;
}

// Fast-math sigmoid gate matching Basalt's gate_fast / native_qsa_gate_apply.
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

__device__ __forceinline__ void q8_put_warp(QB* row_q, int elem_idx, float xi) {
    const float amax = warp_max(fabsf(xi));
    const float sum = warp_sum(xi);
    const float d = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
    const int8_t q = strata::kernels::q8_1_quant(xi, d, amax);
    row_q[elem_idx >> 5].qs[elem_idx & 31] = q;
    if ((elem_idx & 31) == 0) row_q[elem_idx >> 5].ds = strata::kernels::q8_1_ds(d, sum);
}

// INT8 KV finite-scale guard on read (#1999): non-finite FP16 scales (inf/NaN) read as 0.0f so 0 * inf != NaN.
__device__ __forceinline__ uint16_t kv_q8_finite_hbits(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u ? 0u : h;
}
__device__ __forceinline__ __half kv_q8_finite_half(uint16_t h) {
    return __ushort_as_half(kv_q8_finite_hbits(h));
}
__device__ __forceinline__ __half kv_q8_finite_h(__half h) {
    return kv_q8_finite_half(__half_as_ushort(h));
}
__device__ __forceinline__ float kv_q8_finite_f32(uint16_t h) {
    return __half2float(kv_q8_finite_half(h));
}
__device__ __forceinline__ float kv_q8_finite_hf(__half h) {
    return __half2float(kv_q8_finite_h(h));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

// Exact E2M1x2 -> FP16x2 conversion (low nibble -> low half, high nibble -> high half).
// Uses <cuda_fp4.h> __nv_cvt_fp4x2_to_halfraw2 on sm_120a/sm_121a (avoids CUDA 12.8 ptxas .b8 aliasing bug)
// and a branchless 5-op __byte_perm sequence on sm_80/sm_89/sm_90.
__device__ __forceinline__ uint32_t poly_e2m1x2_f16x2(uint32_t byte_val) {
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    (defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL))
    const __half2_raw hr = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte_val), __NV_E2M1);
    uint32_t out;
    memcpy(&out, &hr, sizeof(out));
    return out;
#else
    const uint32_t sel = ((byte_val & 7u) << 4) | (((byte_val >> 4) & 7u) << 12);
    return __byte_perm(0x3E3C3800u, 0x46444240u, sel) | ((byte_val & 0x08u) << 12) | ((byte_val & 0x80u) << 24);
#endif
}

__device__ __forceinline__ void poly_e2m1x8_f16x2(uint32_t w, uint32_t (&d)[4]) {
    d[0] = poly_e2m1x2_f16x2(w);
    d[1] = poly_e2m1x2_f16x2(w >> 8);
    d[2] = poly_e2m1x2_f16x2(w >> 16);
    d[3] = poly_e2m1x2_f16x2(w >> 24);
}

// 5-bit cyclic permutation within each 32-dim slice of Q so ldmatrix.x4 K loads (4 bytes = 8 nibbles
// per thread) unpack straight into MMA B fragments without byte_perm or register shuffles.
__device__ __forceinline__ int q_pos_nv4(int d) {
    const int local = d & 31;
    return (d & ~31) | ((local & 2) << 3) | ((local & 1) << 3) | ((local & 24) >> 2) | ((local & 4) >> 2);
}

// Exact (0-ULP) FP16-exponent E2M1 unpack of 8 nibbles u = [n7..n0] into 4 raw half2 words:
//   r[j] = half2(E2M1(n_j), E2M1(n_{j+4})) * 2^-14  for j = 0..3.
// Caller folds 2^7 into UE4M3 scales (max 448*128 = 57344 <= 65504, min 0.5*2^-9*2^-7 = 2^-17 exact
// in FP16) and the remaining 2^7 into qdown (K) and P weights (V) so inner loops pay zero extra mul.
__device__ __forceinline__ void poly_e2m1x8_raw_f16x2(uint32_t u, uint32_t (&r)[4]) {
    constexpr uint32_t kMag = 0x0E000E00u;
    constexpr uint32_t kSgn = 0x80008000u;
    r[0] = ((u << 9) & kMag) | ((u << 12) & kSgn);
    r[1] = ((u << 5) & kMag) | ((u << 8) & kSgn);
    r[2] = ((u << 1) & kMag) | ((u << 4) & kSgn);
    r[3] = ((u >> 3) & kMag) | (u & kSgn);
}

// Exact UE4M3x2 -> FP16x2 conversion matching kv_nvfp4_ue4m3_to_f32 (bytes >= 0x7F map to 0.0f).
__device__ __forceinline__ __half2 poly_ue4m3x2_to_h2(uint32_t db) {
    const uint32_t b0 = db & 0xffu;
    const uint32_t b1 = (db >> 8) & 0xffu;
    const uint32_t clean = (b0 < 0x7Fu ? b0 : 0u) | ((b1 < 0x7Fu ? b1 : 0u) << 8);
    const __half2_raw hr = __nv_cvt_fp8x2_to_halfraw2((__nv_fp8x2_storage_t) clean, __NV_E4M3);
    return *reinterpret_cast<const __half2*>(&hr);
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
__device__ __forceinline__ int swz16(int row, int row_bytes, int chunk) {
    return row * row_bytes + ((chunk ^ (row & 7)) << 4);
}
__device__ __forceinline__ unsigned smem_addr(const void* p) {
    return (unsigned) __cvta_generic_to_shared(p);
}
__device__ __forceinline__ void mma16816(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma16816_2(float* c, const uint32_t* a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void ldsm_x2(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
template <int BYTES>
__device__ __forceinline__ void cp_async_zfill(void* smem, const void* gmem, bool valid) {
    const unsigned sa = smem_addr(smem);
    if constexpr (BYTES == 16) {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 16 : 0));
    } else {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 8, %2;\n" ::"r"(sa), "l"(gmem), "r"(valid ? 8 : 0));
    }
}
__device__ __forceinline__ void cp_async16(void* smem, const void* gmem) {
    const unsigned s = smem_addr(smem);
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(s), "l"(gmem));
}
__device__ __forceinline__ void cp_async_commit() { asm volatile("cp.async.commit_group;\n" ::); }
template <int N>
__device__ __forceinline__ void cp_async_wait() {
    asm volatile("cp.async.wait_group %0;\n" ::"n"(N));
}
__device__ __forceinline__ void cp_async_wait_all() {
    asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;\n" ::);
}
__device__ __forceinline__ void v_wait(int pending) {
    switch (pending) {
        case 0: cp_async_wait<0>(); break;
        case 1: cp_async_wait<1>(); break;
        case 2: cp_async_wait<2>(); break;
        case 3: cp_async_wait<3>(); break;
        case 4: cp_async_wait<4>(); break;
        case 5: cp_async_wait<5>(); break;
        case 6: cp_async_wait<6>(); break;
        default: cp_async_wait<7>(); break;
    }
}
#endif

__device__ __forceinline__ int q_position(int d) {
    const int local = d & 15;
    return (d & ~15) + (((local & 2) != 0 ? 8 : 0) + 2 * (local >> 2) + (local & 1));
}

__device__ __forceinline__ void widen_codes(uint32_t codes, uint32_t& lo, uint32_t& hi) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x5140);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x7362);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 l = __hsub2(*reinterpret_cast<const __half2*>(&e), off);
    const __half2 h = __hsub2(*reinterpret_cast<const __half2*>(&o), off);
    lo = *reinterpret_cast<const uint32_t*>(&l);
    hi = *reinterpret_cast<const uint32_t*>(&h);
}

__device__ __forceinline__ void decode_v_pair(uint32_t codes, __half2 scales, uint32_t& even, uint32_t& odd) {
    const uint32_t biased = codes ^ 0x80808080u;
    const uint32_t e = __byte_perm(biased, 0x64646464u, 0x4240);
    const uint32_t o = __byte_perm(biased, 0x64646464u, 0x4341);
    const __half2 off = __float2half2_rn(1152.0f);
    const __half2 ve = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&e), off), scales);
    const __half2 vo = __hmul2(__hsub2(*reinterpret_cast<const __half2*>(&o), off), scales);
    even = *reinterpret_cast<const uint32_t*>(&ve);
    odd = *reinterpret_cast<const uint32_t*>(&vo);
}

// ============================================================================
// 1. QSA v3 Warp-Specialized TC Prompt Attention (FP16, Kvq8, Unrotated NVFP4)
// ============================================================================

template <int KIND, int G_MAX>
struct Smem3 {
    static constexpr int STAGE = KIND == KV3_FP16 ? F16_TILE_BYTES
                               : KIND == KV3_NVFP4 ? NVFP4_TILE_BYTES
                                                   : HALF_BYTES_Q8;
    static constexpr int PASSES = (KIND == KV3_FP16) ? (G_MAX <= 8 ? 1 : 2)
                                : (KIND == KV3_Q8)   ? (G_MAX <= 8 ? 1 : 2)
                                                     : (G_MAX <= 8 ? 2 : 4);
    static constexpr int OSTRIDE = (KIND == KV3_Q8 && G_MAX > 8) ? (HD / PASSES + 8) : (HD / PASSES + 16);

    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][STAGE];
    float qmax[NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
};

static_assert(NWARP * 8 * Smem3<KV3_FP16, 8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_FP16, 8>::STAGE, "fp16 g8 merge");
static_assert(NWARP * 16 * Smem3<KV3_FP16, 16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_FP16, 16>::STAGE, "fp16 g16 merge");
static_assert(NWARP * 8 * Smem3<KV3_Q8, 8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_Q8, 8>::STAGE, "q8 g8 merge");
static_assert(NWARP * 16 * Smem3<KV3_Q8, 16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_Q8, 16>::STAGE, "q8 g16 merge");
static_assert(NWARP * 8 * Smem3<KV3_NVFP4, 8>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_NVFP4, 8>::STAGE, "nvfp4 g8 merge");
static_assert(NWARP * 16 * Smem3<KV3_NVFP4, 16>::OSTRIDE * 4 <= NWARP * 2 * Smem3<KV3_NVFP4, 16>::STAGE, "nvfp4 g16 merge");

struct PromptV3Args {
    const float* q;
    const uint16_t* k_f16;
    const uint16_t* v_f16;
    const int8_t* k_q8;
    const uint16_t* k_sc;
    const int8_t* v_q8;
    const uint16_t* v_sc;
    size_t q8_cs;
    size_t q8_ss;
    const uint8_t* k_nv4;
    const uint8_t* v_nv4;
    const int8_t* pfx_k_q8;
    const uint16_t* pfx_k_sc;
    const int8_t* pfx_v_q8;
    const uint16_t* pfx_v_sc;
    const uint8_t* pfx_k_nv4;
    const uint8_t* pfx_v_nv4;
    int64_t pfx_len;
    const int32_t* sel_ids;
    const int32_t* sel_count;
    int sel_cap;
    int rows;
    int64_t pos0;
    int n_head;
    int n_kv;
    int G;
    int ring;
    float scale_log2;
    float* out;
    const float* qg;
    QB* q8_out;
    const UnionTile* union_tiles;
    int8_t* q8p_codes = nullptr;
    float* q8p_scales = nullptr;
    int64_t q8p_sc_ld = 0;
    int q8p_row_off = 0;
    bool qg_bf16 = false;
};

__host__ __device__ __forceinline__ const float* qg_ptr_offset(const float* qg, size_t elems, bool bf16) {
    if (!qg) return nullptr;
    return bf16 ? reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(qg) + elems)
                : (qg + elems);
}

__device__ __forceinline__ float load_qg1(const float* qg, size_t idx, bool bf16) {
    if (bf16) {
        return __uint_as_float(static_cast<uint32_t>(reinterpret_cast<const uint16_t*>(qg)[idx]) << 16);
    }
    return qg[idx];
}

__device__ __forceinline__ float2 load_qg2(const float* qg, size_t idx, bool bf16) {
    if (bf16) {
        const uint32_t u = *reinterpret_cast<const uint32_t*>(reinterpret_cast<const uint16_t*>(qg) + idx);
        return make_float2(__uint_as_float((u & 0xFFFFu) << 16), __uint_as_float(u & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float2*>(qg + idx);
}

__device__ __forceinline__ float4 load_qg4(const float* qg, size_t idx, bool bf16) {
    if (bf16) {
        const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(qg) + idx);
        return make_float4(__uint_as_float((u.x & 0xFFFFu) << 16), __uint_as_float(u.x & 0xFFFF0000u),
                           __uint_as_float((u.y & 0xFFFFu) << 16), __uint_as_float(u.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(qg + idx);
}

template <int KIND, int G_MAX, bool GATE, bool DENSE, bool TWO_SEG = false>
__global__ void __launch_bounds__(THREADS, KIND == KV3_FP16 ? 1 : 2)
prompt_attn_warp_kernel(PromptV3Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3<KIND, G_MAX>& S = *reinterpret_cast<Smem3<KIND, G_MAX>*>(smem_raw);
    const int qi = blockIdx.x, kvh = blockIdx.y;
    if constexpr (!DENSE && !TWO_SEG) {
        if (a.union_tiles && a.union_tiles[qi >> 3].count != UFALLBACK) return;
    }
    const int G = a.G;
    const int n_head = a.n_head;
    const int n_kv = a.n_kv;
    const float* q = a.q + ((size_t) qi * n_head + (size_t) kvh * G) * HD;
    float* attn = a.out ? (a.out + ((size_t) qi * n_head + (size_t) kvh * G) * HD) : nullptr;
    const float* qf = nullptr;
    QB* q8_out = nullptr;
    if constexpr (GATE) {
        qf = qg_ptr_offset(a.qg, ((size_t) qi * n_head + (size_t) kvh * G) * (2 * HD) + HD, a.qg_bf16);
        if (a.q8_out) q8_out = a.q8_out + (((size_t) qi * n_head + (size_t) kvh * G) * HD) / 32;
    }
    const int32_t* ids = DENSE ? nullptr : (a.sel_ids + (size_t) qi * a.sel_cap);
    const int n = DENSE ? (int) (a.pos0 + qi + 1) : __ldg(a.sel_count + qi);
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // Power-of-two prescale over all G query heads so FP16 MMA stays out of overflow and subnormals.
    float qm = 0.0f;
    const float4* const qv = reinterpret_cast<const float4*>(q);
    for (int i = t; i < G * (HD / 4); i += THREADS) {
        const float4 v = qv[i];
        qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
    }
    qm = warp_max(qm);
    if (lane == 0) S.qmax[warp] = qm;
    __syncthreads();
    qm = fmaxf(fmaxf(S.qmax[0], S.qmax[1]), fmaxf(S.qmax[2], S.qmax[3]));
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = (KIND == KV3_NVFP4) ? ldexpf(a.scale_log2, qe - 7) : ldexpf(a.scale_log2, qe - 14);

    // Stage Q in SMEM: FP16 uses natural d order; Q8 uses q_position(d); NVFP4 uses q_pos_nv4(d) for ldsm_x4.
    for (int r = warp; r < 16; r += NWARP) {
#pragma unroll
        for (int k = 0; k < HD / 32; ++k) {
            const int d = lane + 32 * k;
            const int e = (KIND == KV3_Q8) ? q_position(d) : ((KIND == KV3_NVFP4) ? q_pos_nv4(d) : d);
            const float v = r < G ? q[(size_t) r * HD + d] * qup : 0.0f;
            *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
        }
    }
    __syncthreads();

    const int n_tiles = (n > 0) ? ((n + TILE - 1) / TILE) : 0;
    unsigned char* stg = &S.stage[warp][0][0];

    auto cell_of = [&](int tile) -> int {
        const int c = tile * TILE + (lane & 15);
        if (c >= n) return -1;
        return DENSE ? c : __ldg(ids + c);
    };

    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1LL;
        if constexpr (TWO_SEG) {
            return (long long) cell;   // ring == 0 enforced by host launcher for 2-segment CoW
        } else {
            return a.ring > 0 ? (long long) (cell % a.ring) : (long long) cell;
        }
    };

    auto issue_f16 = [&](long long r, const uint16_t* pool, unsigned char* dst) {
#pragma unroll
        for (int row = 0; row < TILE; ++row) {
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            const size_t off = ok ? (((size_t) rr * n_kv + kvh) * HD + lane * 8) : 0;
            cp_async_zfill<16>(dst + swz16(row, F16_ROW, lane), pool + off, ok);
        }
    };

    auto issue_q8 = [&](long long r, const int8_t* codes, const uint16_t* scales,
                        const int8_t* pfx_codes, const uint16_t* pfx_scales, unsigned char* dst) {
        if constexpr (!TWO_SEG) {
            (void) pfx_codes;
            (void) pfx_scales;
        }
        const size_t cs_row = a.q8_cs;
        const size_t ss_row = a.q8_ss;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const int row = 2 * j + (lane >> 4), c = lane & 15;
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            if constexpr (TWO_SEG) {
                const bool in_pfx = !ok || (rr < a.pfx_len);
                const long long lr = in_pfx ? rr : (rr - a.pfx_len);
                const int8_t* src = in_pfx ? pfx_codes : codes;
                const size_t off = ok ? ((size_t) lr * cs_row + (size_t) kvh * HD + c * 16) : 0;
                cp_async_zfill<16>(dst + swz16(row, KROW, c), src + off, ok);
            } else {
                const size_t off = ok ? ((size_t) rr * cs_row + (size_t) kvh * HD + c * 16) : 0;
                cp_async_zfill<16>(dst + swz16(row, KROW, c), codes + off, ok);
            }
        }
        if (lane < 16) {
            const bool ok = r >= 0;
            if constexpr (TWO_SEG) {
                const bool in_pfx = !ok || (r < a.pfx_len);
                const long long lr = in_pfx ? r : (r - a.pfx_len);
                const uint16_t* ssrc = in_pfx ? pfx_scales : scales;
                const size_t soff = ok ? ((size_t) lr * ss_row + (size_t) kvh * NSC_Q8) : 0;
                cp_async_zfill<16>(dst + TILE * KROW + lane * 16, ssrc + soff, ok);
            } else {
                const size_t soff = ok ? ((size_t) r * ss_row + (size_t) kvh * NSC_Q8) : 0;
                cp_async_zfill<16>(dst + TILE * KROW + lane * 16, scales + soff, ok);
            }
        }
    };

    auto issue_nvfp4_raw = [&](long long r, const uint8_t* pool, const uint8_t* pfx_pool, unsigned char* dst) {
        if constexpr (!TWO_SEG) (void) pfx_pool;
        constexpr int PIECES = TILE * (NV4_ROWB / 16);   // 16 * 9 = 144 16-byte pieces
#pragma unroll
        for (int k = 0; k < (PIECES + 31) / 32; ++k) {
            const int i = lane + 32 * k;
            const int row = min(i, PIECES - 1) / (NV4_ROWB / 16);
            const int pc = i % (NV4_ROWB / 16);
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            if (i < PIECES) {
                const bool ok = rr >= 0;
                if constexpr (TWO_SEG) {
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

    // PolyStrata NVFP4-G16: bytes [128..143] of each 144-byte row are the 16 contiguous UE4M3 scales.
    // Fold 2^7 into decoded scales (max 448*128 = 57344 <= 65504) to pair with poly_e2m1x8_raw_f16x2.
    auto decode_nvfp4_scales = [&](unsigned char* dst) {
        const uint16_t* const raw16 = reinterpret_cast<const uint16_t*>(dst + NV4_RAW_OFF);
        const __half2 sc_bias = __float2half2_rn(128.0f);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = lane + 32 * it;
            const int row = item >> 3, p = item & 7;
            const uint32_t db = raw16[row * (NV4_ROWB / 2) + 64 + p];
            *reinterpret_cast<__half2*>(dst + NV4_SCALE_OFF + row * 32 + 4 * p) =
                __hmul2(poly_ue4m3x2_to_h2(db), sc_bias);
        }
        __syncwarp();
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0f, l1 = 0.0f;

    const int my_tiles = warp < n_tiles ? (n_tiles - warp + NWARP - 1) / NWARP : 0;
    constexpr int VOFF = Smem3<KIND, G_MAX>::STAGE;

    auto issue_k = [&](long long r) {
        if constexpr (KIND == KV3_FP16) issue_f16(r, a.k_f16, stg);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, a.k_nv4, a.pfx_k_nv4, stg);
        else issue_q8(r, a.k_q8, a.k_sc, a.pfx_k_q8, a.pfx_k_sc, stg);
    };
    auto issue_v = [&](long long r) {
        if constexpr (KIND == KV3_FP16) issue_f16(r, a.v_f16, stg + VOFF);
        else if constexpr (KIND == KV3_NVFP4) issue_nvfp4_raw(r, a.v_nv4, a.pfx_v_nv4, stg + VOFF);
        else issue_q8(r, a.v_q8, a.v_sc, a.pfx_v_q8, a.pfx_v_sc, stg + VOFF);
    };

    const int c0 = my_tiles > 0 ? cell_of(warp) : -1;
    const int c1 = my_tiles > 1 ? cell_of(warp + NWARP) : -1;
    int cell_p = my_tiles > 2 ? cell_of(warp + 2 * NWARP) : -1;
    long long r0_row = row_of(c0);
    long long r_a = row_of(c1);
    if (my_tiles > 0) issue_k(r0_row);
    cp_async_commit();
    if (my_tiles > 0) issue_v(r0_row);
    cp_async_commit();

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    for (int j = 0; j < my_tiles; ++j) {
        const int tile = warp + j * NWARP;
        const unsigned char* k_s = stg;
        const unsigned char* v_s = stg + VOFF;
        constexpr int SCOFF = (KIND == KV3_NVFP4) ? NV4_SCALE_OFF : TILE * KROW;
        const __half* ksc = (KIND == KV3_FP16) ? nullptr : reinterpret_cast<const __half*>(k_s + SCOFF);
        const __half* vsc = (KIND == KV3_FP16) ? nullptr : reinterpret_cast<const __half*>(v_s + SCOFF);

        cp_async_wait<1>();
        __syncwarp();
        if constexpr (KIND == KV3_NVFP4) decode_nvfp4_scales(stg);

        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;

        if constexpr (KIND == KV3_FP16) {
            const int k_row = (lane & 7) + ((lane >> 4) << 3), k_half = (lane >> 3) & 1;
#pragma unroll
            for (int kb = 0; kb < HD / 16; ++kb) {
                uint32_t qa[4], kb_reg[4];
                ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x4(kb_reg, smem_addr(k_s + swz16(k_row, F16_ROW, 2 * kb + k_half)));
                mma16816(score[0], qa, kb_reg);
                mma16816(score[1], qa, kb_reg + 2);
            }
        } else if constexpr (KIND == KV3_Q8) {
            // PolyStrata Kvq8: 8 scale groups of 32 dims (2 MMA k-steps per scale group).
#pragma unroll
            for (int g = 0; g < NSC_Q8; ++g) {
                float acc[2][4];
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
                for (int kk = 0; kk < 2; ++kk) {
                    const int kb = g * 2 + kk;
                    uint32_t qa[4], rb[2], b[2];
                    ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                    ldsm_x2(rb, smem_addr(k_s + swz16(lane & 15, KROW, kb)));
                    widen_codes(rb[0], b[0], b[1]);
                    mma16816(acc[0], qa, b);
                    widen_codes(rb[1], b[0], b[1]);
                    mma16816(acc[1], qa, b);
                }
#pragma unroll
                for (int nt = 0; nt < 2; ++nt) {
                    const int key = nt * 8 + 2 * lid;
                    const float ks0 = kv_q8_finite_hf(ksc[key * NSC_Q8 + g]);
                    const float ks1 = kv_q8_finite_hf(ksc[(key + 1) * NSC_Q8 + g]);
                    score[nt][0] = fmaf(ks0, acc[nt][0], score[nt][0]);
                    score[nt][1] = fmaf(ks1, acc[nt][1], score[nt][1]);
                    score[nt][2] = fmaf(ks0, acc[nt][2], score[nt][2]);
                    score[nt][3] = fmaf(ks1, acc[nt][3], score[nt][3]);
                }
            }
        } else {
            // Vectorized NVFP4-G16 K: 4 zero-bank-conflict ldmatrix.x4 loads + exact FP16-exponent E2M1 unpack.
            const int k_ld_row = (lane & 7) + ((a_mat >> 1) << 3), k_ld_sub = (a_mat & 1) << 4;
            const int k_sg_sub = lid >> 1;
            float score_odd[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
                score_odd[nt][0] = score_odd[nt][1] = score_odd[nt][2] = score_odd[nt][3] = 0.0f;
#pragma unroll
            for (int g2 = 0; g2 < 4; ++g2) {
                uint32_t kb[4];
                ldsm_x4(kb, smem_addr(k_s + NV4_RAW_OFF + k_ld_row * NV4_ROWB + g2 * 32 + k_ld_sub));
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sg = g2 * 4 + sub * 2 + k_sg_sub;
                    const __half2 sc0 = __half2half2(ksc[gid * 16 + sg]);
                    const __half2 sc1 = __half2half2(ksc[(gid + 8) * 16 + sg]);
                    uint32_t r0[4], r1[4];
                    poly_e2m1x8_raw_f16x2(kb[sub], r0);
                    poly_e2m1x8_raw_f16x2(kb[sub + 2], r1);
                    const int g_base = g2 * 4 + sub * 2;
                    {
                        uint32_t qa[4];
                        ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * g_base + (a_mat >> 1))));
                        const __half2 h00 = __hmul2(*reinterpret_cast<const __half2*>(&r0[0]), sc0);
                        const __half2 h01 = __hmul2(*reinterpret_cast<const __half2*>(&r0[1]), sc0);
                        const __half2 h10 = __hmul2(*reinterpret_cast<const __half2*>(&r1[0]), sc1);
                        const __half2 h11 = __hmul2(*reinterpret_cast<const __half2*>(&r1[1]), sc1);
                        const uint32_t b0[2] = {*reinterpret_cast<const uint32_t*>(&h00),
                                                *reinterpret_cast<const uint32_t*>(&h01)};
                        const uint32_t b1[2] = {*reinterpret_cast<const uint32_t*>(&h10),
                                                *reinterpret_cast<const uint32_t*>(&h11)};
                        mma16816(score[0], qa, b0);
                        mma16816(score[1], qa, b1);
                    }
                    {
                        uint32_t qa[4];
                        ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * (g_base + 1) + (a_mat >> 1))));
                        const __half2 h00 = __hmul2(*reinterpret_cast<const __half2*>(&r0[2]), sc0);
                        const __half2 h01 = __hmul2(*reinterpret_cast<const __half2*>(&r0[3]), sc0);
                        const __half2 h10 = __hmul2(*reinterpret_cast<const __half2*>(&r1[2]), sc1);
                        const __half2 h11 = __hmul2(*reinterpret_cast<const __half2*>(&r1[3]), sc1);
                        const uint32_t b0[2] = {*reinterpret_cast<const uint32_t*>(&h00),
                                                *reinterpret_cast<const uint32_t*>(&h01)};
                        const uint32_t b1[2] = {*reinterpret_cast<const uint32_t*>(&h10),
                                                *reinterpret_cast<const uint32_t*>(&h11)};
                        mma16816(score_odd[0], qa, b0);
                        mma16816(score_odd[1], qa, b1);
                    }
                }
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt)
#pragma unroll
                for (int i = 0; i < 4; ++i) score[nt][i] += score_odd[nt][i];
        }

        // K consumed: kick off next tile's K while softmax and P*V run.
        __syncwarp();
        if (j + 1 < my_tiles) issue_k(r_a);
        cp_async_commit();

        // NaN-safe online softmax (log2 domain).
        const float NEG = neg_inf();
        float bm0 = NEG, bm1 = NEG;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            const int c = tile * TILE + nt * 8 + 2 * lid;
            score[nt][0] = c < n ? score[nt][0] * qdown : NEG;
            score[nt][1] = c + 1 < n ? score[nt][1] * qdown : NEG;
            score[nt][2] = c < n ? score[nt][2] * qdown : NEG;
            score[nt][3] = c + 1 < n ? score[nt][3] * qdown : NEG;
            bm0 = fmaxf(bm0, fmaxf(score[nt][0], score[nt][1]));
            bm1 = fmaxf(bm1, fmaxf(score[nt][2], score[nt][3]));
        }
#pragma unroll
        for (int x = 1; x < 4; x <<= 1) {
            bm0 = fmaxf(bm0, __shfl_xor_sync(0xffffffffu, bm0, x));
            bm1 = fmaxf(bm1, __shfl_xor_sync(0xffffffffu, bm1, x));
        }
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
        const float base0 = nm0 == NEG ? 0.0f : nm0;
        const float base1 = nm1 == NEG ? 0.0f : nm1;
        const float al0 = (m0 == NEG || nm0 == NEG) ? 0.0f : ex2_ftz(m0 - nm0);
        const float al1 = (m1 == NEG || nm1 == NEG) ? 0.0f : ex2_ftz(m1 - nm1);
        m0 = nm0;
        m1 = nm1;

        float pr[2][4], bl0 = 0.0f, bl1 = 0.0f;
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            pr[nt][0] = score[nt][0] == NEG ? 0.0f : ex2_ftz(score[nt][0] - base0);
            pr[nt][1] = score[nt][1] == NEG ? 0.0f : ex2_ftz(score[nt][1] - base0);
            pr[nt][2] = score[nt][2] == NEG ? 0.0f : ex2_ftz(score[nt][2] - base1);
            pr[nt][3] = score[nt][3] == NEG ? 0.0f : ex2_ftz(score[nt][3] - base1);
            bl0 += pr[nt][0] + pr[nt][1];
            bl1 += pr[nt][2] + pr[nt][3];
        }
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        }

        if constexpr (KIND == KV3_FP16) {
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0], pr[0][1]);
            pa[1] = pack_h2(pr[0][2], pr[0][3]);
            pa[2] = pack_h2(pr[1][0], pr[1][1]);
            pa[3] = pack_h2(pr[1][2], pr[1][3]);
            cp_async_wait<1>();
            __syncwarp();
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_half = lane >> 4;
#pragma unroll
            for (int c = 0; c < HD / 8; c += 2) {
                uint32_t r[4];
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, F16_ROW, c + v_half)));
                mma16816(o[c / 2][0], pa, r);
                mma16816(o[c / 2][1], pa, r + 2);
            }
        } else if constexpr (KIND == KV3_Q8) {
            cp_async_wait<1>();
            __syncwarp();
            // Scan all 16 * 8 = 128 FP16 scales (4 halves = 2 half2 per lane) to keep code*scale in FP16 range.
            const __half2* vp = reinterpret_cast<const __half2*>(vsc) + 2 * lane;
            const __half2 p0 = vp[0], p1 = vp[1];
            float vmax = fmaxf(fmaxf(fabsf(kv_q8_finite_hf(__low2half(p0))), fabsf(kv_q8_finite_hf(__high2half(p0)))),
                               fmaxf(fabsf(kv_q8_finite_hf(__low2half(p1))), fabsf(kv_q8_finite_hf(__high2half(p1)))));
            vmax = warp_max(vmax);
            int shift = 0;
            while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
            const float up = ldexpf(1.0f, shift);
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
            pa[1] = pack_h2(pr[0][2] * up, pr[0][3] * up);
            pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
            pa[3] = pack_h2(pr[1][2] * up, pr[1][3] * up);
            const __half2 down = __float2half2_rn(ldexpf(1.0f, -shift));

            const int key = 2 * lid;
            const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
#pragma unroll
            for (int db = 0; db < 16; db += 2) {
                uint32_t r[4];
                ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, KROW, db + v_mat2)));
                const int g = db >> 1;   // 32-dim scale group covering chunks db and db+1
                const __half2 s01 = __hmul2(
                    __halves2half2(kv_q8_finite_h(vsc[key * NSC_Q8 + g]), kv_q8_finite_h(vsc[(key + 1) * NSC_Q8 + g])),
                    down);
                const __half2 s89 = __hmul2(__halves2half2(kv_q8_finite_h(vsc[(key + 8) * NSC_Q8 + g]),
                                                           kv_q8_finite_h(vsc[(key + 9) * NSC_Q8 + g])),
                                            down);
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    uint32_t e0, o0, e1, o1;
                    decode_v_pair(r[2 * h], s01, e0, o0);
                    decode_v_pair(r[2 * h + 1], s89, e1, o1);
                    const uint32_t be[2] = {e0, e1}, bo[2] = {o0, o1};
                    mma16816(o[db + h][0], pa, be);
                    mma16816(o[db + h][1], pa, bo);
                }
            }
        } else {
            // Vectorized NVFP4-G16 P*V: 4 zero-bank-conflict ldmatrix.x4.trans loads + FP16-exponent unpack.
            // Fold remaining 2^7 into P (2^7 already in vsc, 2^-14 in raw E2M1) so o keeps exact scale.
            cp_async_wait<1>();
            __syncwarp();
            decode_nvfp4_scales(stg + VOFF);
            uint32_t pa[4];
            pa[0] = pack_h2(pr[0][0] * 128.0f, pr[0][1] * 128.0f);
            pa[1] = pack_h2(pr[0][2] * 128.0f, pr[0][3] * 128.0f);
            pa[2] = pack_h2(pr[1][0] * 128.0f, pr[1][1] * 128.0f);
            pa[3] = pack_h2(pr[1][2] * 128.0f, pr[1][3] * 128.0f);
            const int key = 2 * lid;
            const int v_row_nv4 = (lane & 7) + (((lane >> 3) & 1) << 3), v_sub_nv4 = (lane >> 4) << 4;
            const int v_sg_sub = gid >> 2;
#pragma unroll
            for (int q = 0; q < 4; ++q) {
                uint32_t vr[4];
                ldsm_x4_t(vr, smem_addr(v_s + NV4_RAW_OFF + v_row_nv4 * NV4_ROWB + q * 32 + v_sub_nv4));
#pragma unroll
                for (int sub = 0; sub < 2; ++sub) {
                    const int sg = q * 4 + sub * 2 + v_sg_sub;
                    const __half2 s01 = __halves2half2(vsc[key * 16 + sg], vsc[(key + 1) * 16 + sg]);
                    const __half2 s89 = __halves2half2(vsc[(key + 8) * 16 + sg], vsc[(key + 9) * 16 + sg]);
                    uint32_t r0[4], r1[4];
                    poly_e2m1x8_raw_f16x2(vr[2 * sub], r0);
                    poly_e2m1x8_raw_f16x2(vr[2 * sub + 1], r1);
                    const int c = q * 2 + sub;
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&r0[j]), s01);
                        const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&r1[j]), s89);
                        const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(&v0),
                                               *reinterpret_cast<const uint32_t*>(&v1)};
                        mma16816(o[2 * c + (j >> 1)][j & 1], pa, b);
                    }
                }
            }
        }

        __syncwarp();
        if (j + 1 < my_tiles) issue_v(r_a);
        cp_async_commit();
        r_a = (j + 2 < my_tiles) ? row_of(cell_p) : -1LL;
        cell_p = (j + 3 < my_tiles) ? cell_of(warp + (j + 3) * NWARP) : -1;
    }
    cp_async_wait<0>();

    // Merge the four warps' partial softmaxes through SMEM.
    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();

    const float NEG_M = neg_inf();
    float M0 = NEG_M, M1 = NEG_M;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = (m0 == NEG_M || M0 == NEG_M) ? 0.0f : ex2_ftz(m0 - M0);
    const float f1 = (m1 == NEG_M || M1 == NEG_M) ? 0.0f : ex2_ftz(m1 - M1);
    float* mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = Smem3<KIND, G_MAX>::PASSES;
    constexpr int OSTRIDE = Smem3<KIND, G_MAX>::OSTRIDE;
    constexpr int PD = HD / PASSES;
    constexpr int PB = 16 / PASSES;

    const int total_i = G * (PD / 4);
    const int loop_end = (total_i + THREADS - 1) & ~(THREADS - 1);

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
        if constexpr (KIND == KV3_NVFP4) {
            constexpr int PC = 8 / PASSES;
#pragma unroll
            for (int ci = 0; ci < PC; ++ci) {
                const int c = pass * PC + ci;
                const int dl = 32 * ci + 8 * lid;
                float* r0 = mrg + ((size_t) warp * G + gid) * OSTRIDE + dl;
                float* r1 = mrg + ((size_t) warp * G + gid + 8) * OSTRIDE + dl;
                if (gid < G) {
                    *reinterpret_cast<float4*>(r0) = make_float4(
                        o[2 * c][0][0] * f0, o[2 * c][1][0] * f0, o[2 * c + 1][0][0] * f0, o[2 * c + 1][1][0] * f0);
                    *reinterpret_cast<float4*>(r0 + 4) = make_float4(
                        o[2 * c][0][1] * f0, o[2 * c][1][1] * f0, o[2 * c + 1][0][1] * f0, o[2 * c + 1][1][1] * f0);
                }
                if (gid + 8 < G) {
                    *reinterpret_cast<float4*>(r1) = make_float4(
                        o[2 * c][0][2] * f1, o[2 * c][1][2] * f1, o[2 * c + 1][0][2] * f1, o[2 * c + 1][1][2] * f1);
                    *reinterpret_cast<float4*>(r1 + 4) = make_float4(
                        o[2 * c][0][3] * f1, o[2 * c][1][3] * f1, o[2 * c + 1][0][3] * f1, o[2 * c + 1][1][3] * f1);
                }
            }
        } else {
#pragma unroll
            for (int bi = 0; bi < PB; ++bi) {
                const int b = pass * PB + bi;
                float* r0 = mrg + ((size_t) warp * G + gid) * OSTRIDE;
                float* r1 = mrg + ((size_t) warp * G + gid + 8) * OSTRIDE;
                if constexpr (KIND == KV3_FP16) {
                    const int dl = 16 * bi + 2 * lid;
                    if (gid < G) {
                        *reinterpret_cast<float2*>(r0 + dl) = make_float2(o[b][0][0] * f0, o[b][0][1] * f0);
                        *reinterpret_cast<float2*>(r0 + dl + 8) = make_float2(o[b][1][0] * f0, o[b][1][1] * f0);
                    }
                    if (gid + 8 < G) {
                        *reinterpret_cast<float2*>(r1 + dl) = make_float2(o[b][0][2] * f1, o[b][0][3] * f1);
                        *reinterpret_cast<float2*>(r1 + dl + 8) = make_float2(o[b][1][2] * f1, o[b][1][3] * f1);
                    }
                } else {
                    const int dl = 16 * bi + 4 * lid;
                    if (gid < G) {
                        *reinterpret_cast<float4*>(r0 + dl) =
                            make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
                    }
                    if (gid + 8 < G) {
                        *reinterpret_cast<float4*>(r1 + dl) =
                            make_float4(o[b][0][2] * f1, o[b][1][2] * f1, o[b][0][3] * f1, o[b][1][3] * f1);
                    }
                }
            }
        }
        __syncthreads();

        for (int i = t; i < loop_end; i += THREADS) {
            float4 out_v = make_float4(0.f, 0.f, 0.f, 0.f);
            int r = 0, d = 0;
            if (i < total_i) {
                r = i / (PD / 4);
                const int dl = (i % (PD / 4)) * 4;
                d = pass * PD + dl;
                float Mr = NEG_M;
#pragma unroll
                for (int w = 0; w < NWARP; ++w) Mr = fmaxf(Mr, S.mw[w][r]);
                float L = 0.0f;
                float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
                for (int w = 0; w < NWARP; ++w) {
                    const float mw = S.mw[w][r];
                    L += (mw == NEG_M || Mr == NEG_M) ? 0.0f : S.lw[w][r] * ex2_ftz(mw - Mr);
                    const float4 v = *reinterpret_cast<const float4*>(mrg + ((size_t) w * G + r) * OSTRIDE + dl);
                    acc.x += v.x;
                    acc.y += v.y;
                    acc.z += v.z;
                    acc.w += v.w;
                }
                const float inv = L > 0.0f ? 1.0f / L : 0.0f;
                out_v = make_float4(acc.x * inv, acc.y * inv, acc.z * inv, acc.w * inv);
                if constexpr (GATE) {
                    const float4 g = load_qg4(qf, (size_t) r * (2 * HD) + d, a.qg_bf16);
                    out_v = make_float4(gate_fast(out_v.x, g.x), gate_fast(out_v.y, g.y),
                                        gate_fast(out_v.z, g.z), gate_fast(out_v.w, g.w));
                }
                if (attn) *reinterpret_cast<float4*>(attn + (size_t) r * HD + d) = out_v;
            }
            if constexpr (GATE) {
                if (q8_out) {
                    // 8 consecutive lanes hold 8 * float4 = 32 consecutive dims = 1 Q8_1 block.
                    float amax = fmaxf(fmaxf(fabsf(out_v.x), fabsf(out_v.y)),
                                       fmaxf(fabsf(out_v.z), fabsf(out_v.w)));
                    float sum = (out_v.x + out_v.y) + (out_v.z + out_v.w);
#pragma unroll
                    for (int o_s = 4; o_s > 0; o_s >>= 1) {
                        amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o_s));
                        sum += __shfl_xor_sync(0xffffffffu, sum, o_s);
                    }
                    if (i < total_i) {
                        const float d_q = strata::kernels::q8_1_finite(strata::kernels::q81_div(amax, 127.0f));
                        QB* qb = q8_out + ((size_t) r * HD + d) / 32;
                        const int sub = (d & 31) >> 2;
                        qb->qs[4 * sub + 0] = strata::kernels::q8_1_quant(out_v.x, d_q, amax);
                        qb->qs[4 * sub + 1] = strata::kernels::q8_1_quant(out_v.y, d_q, amax);
                        qb->qs[4 * sub + 2] = strata::kernels::q8_1_quant(out_v.z, d_q, amax);
                        qb->qs[4 * sub + 3] = strata::kernels::q8_1_quant(out_v.w, d_q, amax);
                        if (sub == 0) qb->ds = strata::kernels::q8_1_ds(d_q, sum);
                    }
                }
            }
        }
    }
#endif
}

// ============================================================================
// 1b. Opt-in 2-Query Paired NVFP4 QSA Prompt Attention (STRATA_POLY_QSA_PAIR_NVFP4=1)
//     Packs adjacent queries (q0, q1) into rows 0..7 and 8..15 of each mma16816
//     (G == 8, HD == 256, 2 CTAs/SM) with 4-warp value-partitioned streaming merge
//     over strictly ascending sel_ids (unbounded sel_cap, zero global scratch).
// ============================================================================

struct Smem3PairNvfp4 {
    static constexpr int STAGE = NVFP4_TILE_BYTES;   // 2816 B
    static constexpr int PASSES = 4;
    static constexpr int OSTRIDE = HD / PASSES + 16;   // 80 floats

    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][STAGE];
    float qmax[2][NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
};

static_assert(NWARP * 16 * Smem3PairNvfp4::OSTRIDE * 4 <= NWARP * 2 * Smem3PairNvfp4::STAGE,
              "pair nvfp4 merge fits stage");

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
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

// Warp-cooperative sorted union step: merges up to TILE (16) smallest distinct cells from
// strictly ascending slices ids0[p0..e0) and ids1[p1..e1) in O(log 16) shuffle steps.
// Outputs:
//   cells_lane: cell id at position (lane & 15), or -1 if fewer than 16 cells remain.
//   m0_bits / m1_bits: 16-bit membership masks for q0 / q1 (uniform across all 32 lanes).
// Advances (p0, p1) uniformly across the warp. Returns false iff both slices are exhausted.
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
#endif

template <bool GATE, bool HAS_PFX = false>
__global__ void __launch_bounds__(THREADS, 2)
prompt_attn_pair_nvfp4_kernel(PromptV3Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3PairNvfp4& S = *reinterpret_cast<Smem3PairNvfp4*>(smem_raw);

    const int pair_idx = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int q0 = pair_idx * 2;
    const int q1 = q0 + 1;
    const bool has_q1 = (q1 < a.rows);
    constexpr int G = 8;
    const int n_head = a.n_head;
    const int n_kv = a.n_kv;

    const float* q0_ptr = a.q + ((size_t) q0 * n_head + (size_t) kvh * G) * HD;
    const float* q1_ptr = has_q1 ? (a.q + ((size_t) q1 * n_head + (size_t) kvh * G) * HD) : nullptr;
    float* out0 = a.out ? (a.out + ((size_t) q0 * n_head + (size_t) kvh * G) * HD) : nullptr;
    float* out1 = (a.out && has_q1) ? (a.out + ((size_t) q1 * n_head + (size_t) kvh * G) * HD) : nullptr;
    const float* qf0 = nullptr;
    const float* qf1 = nullptr;
    QB* q8_out0 = nullptr;
    QB* q8_out1 = nullptr;
    if constexpr (GATE) {
        qf0 = qg_ptr_offset(a.qg, ((size_t) q0 * n_head + (size_t) kvh * G) * (2 * HD) + HD, a.qg_bf16);
        if (has_q1) qf1 = qg_ptr_offset(a.qg, ((size_t) q1 * n_head + (size_t) kvh * G) * (2 * HD) + HD, a.qg_bf16);
        if (a.q8_out) {
            q8_out0 = a.q8_out + (((size_t) q0 * n_head + (size_t) kvh * G) * HD) / 32;
            if (has_q1) q8_out1 = a.q8_out + (((size_t) q1 * n_head + (size_t) kvh * G) * HD) / 32;
        }
    }

    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // Independent per-query FP16 power-of-two prescales so q0 and q1 magnitudes never interfere.
    float qm0 = 0.0f, qm1 = 0.0f;
    const float4* const qv0 = reinterpret_cast<const float4*>(q0_ptr);
    const float4* const qv1 = has_q1 ? reinterpret_cast<const float4*>(q1_ptr) : nullptr;
    for (int i = t; i < G * (HD / 4); i += THREADS) {
        const float4 v0 = qv0[i];
        qm0 = fmaxf(qm0, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        if (has_q1) {
            const float4 v1 = qv1[i];
            qm1 = fmaxf(qm1, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
    }
    qm0 = warp_max(qm0);
    qm1 = warp_max(qm1);
    if (lane == 0) {
        S.qmax[0][warp] = qm0;
        S.qmax[1][warp] = qm1;
    }
    __syncthreads();
    qm0 = fmaxf(fmaxf(S.qmax[0][0], S.qmax[0][1]), fmaxf(S.qmax[0][2], S.qmax[0][3]));
    qm1 = fmaxf(fmaxf(S.qmax[1][0], S.qmax[1][1]), fmaxf(S.qmax[1][2], S.qmax[1][3]));
    int qe0 = 0, qe1 = 0;
    if (qm0 > 0.0f) frexpf(qm0, &qe0);
    if (qm1 > 0.0f) frexpf(qm1, &qe1);
    // Fold 2^7 into qdown (remaining 2^7 lives in decode_nvfp4_scales) to undo the 2^-14 raw E2M1 bias.
    const float qup0 = ldexpf(1.0f, 14 - qe0);
    const float qdown0 = ldexpf(a.scale_log2, qe0 - 7);
    const float qup1 = ldexpf(1.0f, 14 - qe1);
    const float qdown1 = ldexpf(a.scale_log2, qe1 - 7);

    // Stage q0 into rows 0..7 and q1 (or 0.0f when !has_q1) into rows 8..15 using q_pos_nv4(d).
    for (int r = warp; r < 16; r += NWARP) {
        const bool is_q1 = (r >= G);
        const int h = is_q1 ? (r - G) : r;
        const float* const qp = is_q1 ? q1_ptr : q0_ptr;
        const float qup = is_q1 ? qup1 : qup0;
        const bool live = !is_q1 || has_q1;
#pragma unroll
        for (int k = 0; k < HD / 32; ++k) {
            const int d = lane + 32 * k;
            const int e = q_pos_nv4(d);
            const float v = live ? qp[(size_t) h * HD + d] * qup : 0.0f;
            *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
        }
    }
    __syncthreads();

    // 4-warp disjoint value-partitioned streaming merge over strictly ascending (ids0, ids1).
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

    unsigned char* const stg = &S.stage[warp][0][0];
    constexpr int VOFF = Smem3PairNvfp4::STAGE;

    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1LL;
        if constexpr (HAS_PFX) {
            return (long long) cell;   // ring == 0 enforced by host launcher for 2-segment CoW
        } else {
            return a.ring > 0 ? (long long) (cell % a.ring) : (long long) cell;
        }
    };

    auto issue_nvfp4_raw = [&](long long r, const uint8_t* pool, const uint8_t* pfx_pool, unsigned char* dst) {
        if constexpr (!HAS_PFX) (void) pfx_pool;
        constexpr int PIECES = TILE * (NV4_ROWB / 16);   // 16 * 9 = 144 16-byte pieces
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

    auto decode_nvfp4_scales = [&](unsigned char* dst) {
        const uint16_t* const raw16 = reinterpret_cast<const uint16_t*>(dst + NV4_RAW_OFF);
        const __half2 sc_bias = __float2half2_rn(128.0f);
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = lane + 32 * it;
            const int row = item >> 3, p = item & 7;
            const uint32_t db = raw16[row * (NV4_ROWB / 2) + 64 + p];
            *reinterpret_cast<__half2*>(dst + NV4_SCALE_OFF + row * 32 + 4 * p) =
                __hmul2(poly_ue4m3x2_to_h2(db), sc_bias);
        }
        __syncwarp();
    };

    float o[8][4][4];
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int j = 0; j < 4; ++j) o[c][j][0] = o[c][j][1] = o[c][j][2] = o[c][j][3] = 0.0f;
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0f, l1 = 0.0f;

    int cur_cell = -1, next_cell = -1;
    uint32_t cur_m0 = 0u, cur_m1 = 0u, next_m0 = 0u, next_m1 = 0u;
    bool has_cur = pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, cur_cell, cur_m0, cur_m1);
    bool has_next = has_cur ? pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, next_cell, next_m0, next_m1)
                            : false;

    const long long r_cur = has_cur ? row_of(cur_cell) : -1LL;
    long long r_next = has_next ? row_of(next_cell) : -1LL;
    if (has_cur) issue_nvfp4_raw(r_cur, a.k_nv4, a.pfx_k_nv4, stg);
    cp_async_commit();
    if (has_cur) issue_nvfp4_raw(r_cur, a.v_nv4, a.pfx_v_nv4, stg + VOFF);
    cp_async_commit();

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    const int k_ld_row = (lane & 7) + ((a_mat >> 1) << 3), k_ld_sub = (a_mat & 1) << 4;
    const int k_sg_sub = lid >> 1;
    const int v_row_nv4 = (lane & 7) + (((lane >> 3) & 1) << 3), v_sub_nv4 = (lane >> 4) << 4;
    const int v_sg_sub = gid >> 2;
    const unsigned char* const k_s = stg;
    const unsigned char* const v_s = stg + VOFF;
    const __half* const ksc = reinterpret_cast<const __half*>(k_s + NV4_SCALE_OFF);
    const __half* const vsc = reinterpret_cast<const __half*>(v_s + NV4_SCALE_OFF);
    const float NEG = neg_inf();

    while (has_cur) {
        cp_async_wait<1>();
        __syncwarp();
        decode_nvfp4_scales(stg);

        float score[2][4], score_odd[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) {
            score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;
            score_odd[nt][0] = score_odd[nt][1] = score_odd[nt][2] = score_odd[nt][3] = 0.0f;
        }

#pragma unroll
        for (int g2 = 0; g2 < 4; ++g2) {
            uint32_t kb[4];
            ldsm_x4(kb, smem_addr(k_s + NV4_RAW_OFF + k_ld_row * NV4_ROWB + g2 * 32 + k_ld_sub));
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int sg = g2 * 4 + sub * 2 + k_sg_sub;
                const __half2 sc0 = __half2half2(ksc[gid * 16 + sg]);
                const __half2 sc1 = __half2half2(ksc[(gid + 8) * 16 + sg]);
                uint32_t r0[4], r1[4];
                poly_e2m1x8_raw_f16x2(kb[sub], r0);
                poly_e2m1x8_raw_f16x2(kb[sub + 2], r1);
                const int g_base = g2 * 4 + sub * 2;
                {
                    uint32_t qa[4];
                    ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * g_base + (a_mat >> 1))));
                    const __half2 h00 = __hmul2(*reinterpret_cast<const __half2*>(&r0[0]), sc0);
                    const __half2 h01 = __hmul2(*reinterpret_cast<const __half2*>(&r0[1]), sc0);
                    const __half2 h10 = __hmul2(*reinterpret_cast<const __half2*>(&r1[0]), sc1);
                    const __half2 h11 = __hmul2(*reinterpret_cast<const __half2*>(&r1[1]), sc1);
                    const uint32_t b0[2] = {*reinterpret_cast<const uint32_t*>(&h00),
                                            *reinterpret_cast<const uint32_t*>(&h01)};
                    const uint32_t b1[2] = {*reinterpret_cast<const uint32_t*>(&h10),
                                            *reinterpret_cast<const uint32_t*>(&h11)};
                    mma16816(score[0], qa, b0);
                    mma16816(score[1], qa, b1);
                }
                {
                    uint32_t qa[4];
                    ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * (g_base + 1) + (a_mat >> 1))));
                    const __half2 h00 = __hmul2(*reinterpret_cast<const __half2*>(&r0[2]), sc0);
                    const __half2 h01 = __hmul2(*reinterpret_cast<const __half2*>(&r0[3]), sc0);
                    const __half2 h10 = __hmul2(*reinterpret_cast<const __half2*>(&r1[2]), sc1);
                    const __half2 h11 = __hmul2(*reinterpret_cast<const __half2*>(&r1[3]), sc1);
                    const uint32_t b0[2] = {*reinterpret_cast<const uint32_t*>(&h00),
                                            *reinterpret_cast<const uint32_t*>(&h01)};
                    const uint32_t b1[2] = {*reinterpret_cast<const uint32_t*>(&h10),
                                            *reinterpret_cast<const uint32_t*>(&h11)};
                    mma16816(score_odd[0], qa, b0);
                    mma16816(score_odd[1], qa, b1);
                }
            }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) score[nt][i] += score_odd[nt][i];

        // K consumed: kick off next tile's K while softmax and P*V run.
        __syncwarp();
        if (has_next) issue_nvfp4_raw(r_next, a.k_nv4, a.pfx_k_nv4, stg);
        cp_async_commit();

        // Independent per-query NaN-safe online softmax (rows 0..7 = q0, rows 8..15 = q1).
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
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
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
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int c = 0; c < 8; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    o[c][j][0] *= al0;
                    o[c][j][1] *= al0;
                    o[c][j][2] *= al1;
                    o[c][j][3] *= al1;
                }
        }

        // Vectorized NVFP4-G16 P*V MMA: 4 ldmatrix.x4.trans + exact FP16-exponent E2M1 unpack.
        // Fold remaining 2^7 into P (2^7 already in vsc, 2^-14 in raw E2M1) so o keeps exact scale.
        cp_async_wait<1>();
        __syncwarp();
        decode_nvfp4_scales(stg + VOFF);
        uint32_t pa[4];
        pa[0] = pack_h2(pr[0][0] * 128.0f, pr[0][1] * 128.0f);
        pa[1] = pack_h2(pr[0][2] * 128.0f, pr[0][3] * 128.0f);
        pa[2] = pack_h2(pr[1][0] * 128.0f, pr[1][1] * 128.0f);
        pa[3] = pack_h2(pr[1][2] * 128.0f, pr[1][3] * 128.0f);
        const int key = 2 * lid;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t vr[4];
            ldsm_x4_t(vr, smem_addr(v_s + NV4_RAW_OFF + v_row_nv4 * NV4_ROWB + q * 32 + v_sub_nv4));
#pragma unroll
            for (int sub = 0; sub < 2; ++sub) {
                const int sg = q * 4 + sub * 2 + v_sg_sub;
                const __half2 s01 = __halves2half2(vsc[key * 16 + sg], vsc[(key + 1) * 16 + sg]);
                const __half2 s89 = __halves2half2(vsc[(key + 8) * 16 + sg], vsc[(key + 9) * 16 + sg]);
                uint32_t r0[4], r1[4];
                poly_e2m1x8_raw_f16x2(vr[2 * sub], r0);
                poly_e2m1x8_raw_f16x2(vr[2 * sub + 1], r1);
                const int c = q * 2 + sub;
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 v0 = __hmul2(*reinterpret_cast<const __half2*>(&r0[j]), s01);
                    const __half2 v1 = __hmul2(*reinterpret_cast<const __half2*>(&r1[j]), s89);
                    const uint32_t b[2] = {*reinterpret_cast<const uint32_t*>(&v0),
                                           *reinterpret_cast<const uint32_t*>(&v1)};
                    mma16816(o[c][j], pa, b);
                }
            }
        }

        // V consumed: kick off next tile's V and advance the streaming merge cursor.
        __syncwarp();
        if (has_next) issue_nvfp4_raw(r_next, a.v_nv4, a.pfx_v_nv4, stg + VOFF);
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

    // Cross-warp softmax reduction across all 16 packed rows (0..7 = q0, 8..15 = q1).
    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();

    float M0 = NEG, M1 = NEG;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = (m0 == NEG || M0 == NEG) ? 0.0f : ex2_ftz(m0 - M0);
    const float f1 = (m1 == NEG || M1 == NEG) ? 0.0f : ex2_ftz(m1 - M1);

    float* const mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = Smem3PairNvfp4::PASSES;
    constexpr int OSTRIDE = Smem3PairNvfp4::OSTRIDE;
    constexpr int PD = HD / PASSES;   // 64 dims/pass
    constexpr int PC = 8 / PASSES;    // 2 32-dim chunks/pass
    const int n_rows_out = has_q1 ? 16 : 8;
    const int total_i = n_rows_out * (PD / 4);   // 256 (or 128 when !has_q1), exact multiple of THREADS (128)

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int ci = 0; ci < PC; ++ci) {
            const int c = pass * PC + ci;
            const int dl = 32 * ci + 8 * lid;
            float* const r0 = mrg + ((size_t) warp * 16 + gid) * OSTRIDE + dl;
            *reinterpret_cast<float4*>(r0) =
                make_float4(o[c][0][0] * f0, o[c][1][0] * f0, o[c][2][0] * f0, o[c][3][0] * f0);
            *reinterpret_cast<float4*>(r0 + 4) =
                make_float4(o[c][0][1] * f0, o[c][1][1] * f0, o[c][2][1] * f0, o[c][3][1] * f0);
            if (has_q1) {
                float* const r1 = mrg + ((size_t) warp * 16 + gid + 8) * OSTRIDE + dl;
                *reinterpret_cast<float4*>(r1) =
                    make_float4(o[c][0][2] * f1, o[c][1][2] * f1, o[c][2][2] * f1, o[c][3][2] * f1);
                *reinterpret_cast<float4*>(r1 + 4) =
                    make_float4(o[c][0][3] * f1, o[c][1][3] * f1, o[c][2][3] * f1, o[c][3][3] * f1);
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
                    // 8 consecutive lanes hold 8 * float4 = 32 consecutive dims = 1 Q8_1 block.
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
                    // 8 consecutive lanes hold 8 * float4 = 32 consecutive dims = 1 prefill_q8 block.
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
#endif
}

// ============================================================================
// 1c. Opt-in 2-Query Paired Q8_0 QSA Prompt Attention (STRATA_POLY_QSA_PAIR_Q8=1)
//     Packs adjacent queries (q0, q1) into rows 0..7 and 8..15 of each mma16816
//     (G == 8, HD == 256, 2 CTAs/SM) with 4-warp value-partitioned streaming merge
//     over strictly ascending sel_ids (unbounded sel_cap, zero global scratch).
// ============================================================================

struct Smem3PairQ8 {
    static constexpr int STAGE = HALF_BYTES_Q8;        // 4352 B
    static constexpr int PASSES = 4;
    static constexpr int OSTRIDE = HD / PASSES + 16;   // 80 floats

    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][STAGE];
    float qmax[2][NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
};

static_assert(NWARP * 16 * Smem3PairQ8::OSTRIDE * 4 <= NWARP * 2 * Smem3PairQ8::STAGE,
              "pair q8 merge fits stage");
static_assert(sizeof(Smem3PairQ8) <= 49152, "pair q8 smem fits 2 CTAs/SM");

template <bool GATE, bool HAS_PFX = false>
__global__ void __launch_bounds__(THREADS, 2)
prompt_attn_pair_q8_kernel(PromptV3Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3PairQ8& S = *reinterpret_cast<Smem3PairQ8*>(smem_raw);

    const int pair_idx = (int) blockIdx.x;
    const int kvh = (int) blockIdx.y;
    const int q0 = pair_idx * 2;
    const int q1 = q0 + 1;
    const bool has_q1 = (q1 < a.rows);
    constexpr int G = 8;
    const int n_head = a.n_head;

    const float* q0_ptr = a.q + ((size_t) q0 * n_head + (size_t) kvh * G) * HD;
    const float* q1_ptr = has_q1 ? (a.q + ((size_t) q1 * n_head + (size_t) kvh * G) * HD) : nullptr;
    float* out0 = a.out ? (a.out + ((size_t) q0 * n_head + (size_t) kvh * G) * HD) : nullptr;
    float* out1 = (a.out && has_q1) ? (a.out + ((size_t) q1 * n_head + (size_t) kvh * G) * HD) : nullptr;
    const float* qf0 = nullptr;
    const float* qf1 = nullptr;
    QB* q8_out0 = nullptr;
    QB* q8_out1 = nullptr;
    if constexpr (GATE) {
        qf0 = qg_ptr_offset(a.qg, ((size_t) q0 * n_head + (size_t) kvh * G) * (2 * HD) + HD, a.qg_bf16);
        if (has_q1) qf1 = qg_ptr_offset(a.qg, ((size_t) q1 * n_head + (size_t) kvh * G) * (2 * HD) + HD, a.qg_bf16);
        if (a.q8_out) {
            q8_out0 = a.q8_out + (((size_t) q0 * n_head + (size_t) kvh * G) * HD) / 32;
            if (has_q1) q8_out1 = a.q8_out + (((size_t) q1 * n_head + (size_t) kvh * G) * HD) / 32;
        }
    }

    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int gid = lane >> 2, lid = lane & 3;

    // Independent per-query FP16 power-of-two prescales so q0 and q1 magnitudes never interfere.
    float qm0 = 0.0f, qm1 = 0.0f;
    const float4* const qv0 = reinterpret_cast<const float4*>(q0_ptr);
    const float4* const qv1 = has_q1 ? reinterpret_cast<const float4*>(q1_ptr) : nullptr;
    for (int i = t; i < G * (HD / 4); i += THREADS) {
        const float4 v0 = qv0[i];
        qm0 = fmaxf(qm0, fmaxf(fmaxf(fabsf(v0.x), fabsf(v0.y)), fmaxf(fabsf(v0.z), fabsf(v0.w))));
        if (has_q1) {
            const float4 v1 = qv1[i];
            qm1 = fmaxf(qm1, fmaxf(fmaxf(fabsf(v1.x), fabsf(v1.y)), fmaxf(fabsf(v1.z), fabsf(v1.w))));
        }
    }
    qm0 = warp_max(qm0);
    qm1 = warp_max(qm1);
    if (lane == 0) {
        S.qmax[0][warp] = qm0;
        S.qmax[1][warp] = qm1;
    }
    __syncthreads();
    qm0 = fmaxf(fmaxf(S.qmax[0][0], S.qmax[0][1]), fmaxf(S.qmax[0][2], S.qmax[0][3]));
    qm1 = fmaxf(fmaxf(S.qmax[1][0], S.qmax[1][1]), fmaxf(S.qmax[1][2], S.qmax[1][3]));
    int qe0 = 0, qe1 = 0;
    if (qm0 > 0.0f) frexpf(qm0, &qe0);
    if (qm1 > 0.0f) frexpf(qm1, &qe1);
    const float qup0 = ldexpf(1.0f, 14 - qe0);
    const float qdown0 = ldexpf(a.scale_log2, qe0 - 14);
    const float qup1 = ldexpf(1.0f, 14 - qe1);
    const float qdown1 = ldexpf(a.scale_log2, qe1 - 14);

    // Stage q0 into rows 0..7 and q1 (or 0.0f when !has_q1) into rows 8..15 using q_position(d) for ldsm_x2 + widen_codes.
    for (int r = warp; r < 16; r += NWARP) {
        const bool is_q1 = (r >= G);
        const int h = is_q1 ? (r - G) : r;
        const float* const qp = is_q1 ? q1_ptr : q0_ptr;
        const float qup = is_q1 ? qup1 : qup0;
        const bool live = !is_q1 || has_q1;
#pragma unroll
        for (int k = 0; k < HD / 32; ++k) {
            const int d = lane + 32 * k;
            const int e = q_position(d);
            const float v = live ? qp[(size_t) h * HD + d] * qup : 0.0f;
            *reinterpret_cast<__half*>(S.q + swz16(r, QROW, e >> 3) + 2 * (e & 7)) = __float2half_rn(v);
        }
    }
    __syncthreads();

    // 4-warp disjoint value-partitioned streaming merge over strictly ascending (ids0, ids1).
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

    unsigned char* const stg = &S.stage[warp][0][0];
    constexpr int VOFF = Smem3PairQ8::STAGE;

    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1LL;
        if constexpr (HAS_PFX) {
            return (long long) cell;   // ring == 0 enforced by host launcher for 2-segment CoW
        } else {
            return a.ring > 0 ? (long long) (cell % a.ring) : (long long) cell;
        }
    };

    auto issue_q8 = [&](long long r, const int8_t* codes, const uint16_t* scales,
                        const int8_t* pfx_codes, const uint16_t* pfx_scales, unsigned char* dst) {
        if constexpr (!HAS_PFX) {
            (void) pfx_codes;
            (void) pfx_scales;
        }
        const size_t cs_row = a.q8_cs;
        const size_t ss_row = a.q8_ss;
        if constexpr (HAS_PFX) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 1200
#pragma unroll 1
#else
#pragma unroll
#endif
            for (int j = 0; j < 8; ++j) {
                const int row = 2 * j + (lane >> 4), c = lane & 15;
                const long long rr = __shfl_sync(0xffffffffu, r, row);
                const bool ok = rr >= 0;
                const bool in_pfx = !ok || (rr < a.pfx_len);
                const long long lr = in_pfx ? rr : (rr - a.pfx_len);
                const int8_t* src = in_pfx ? pfx_codes : codes;
                const size_t off = ok ? ((size_t) lr * cs_row + (size_t) kvh * HD + c * 16) : 0;
                cp_async_zfill<16>(dst + swz16(row, KROW, c), src + off, ok);
            }
        } else {
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const int row = 2 * j + (lane >> 4), c = lane & 15;
                const long long rr = __shfl_sync(0xffffffffu, r, row);
                const bool ok = rr >= 0;
                const size_t off = ok ? ((size_t) rr * cs_row + (size_t) kvh * HD + c * 16) : 0;
                cp_async_zfill<16>(dst + swz16(row, KROW, c), codes + off, ok);
            }
        }
        if (lane < 16) {
            const bool ok = r >= 0;
            if constexpr (HAS_PFX) {
                const bool in_pfx = !ok || (r < a.pfx_len);
                const long long lr = in_pfx ? r : (r - a.pfx_len);
                const uint16_t* ssrc = in_pfx ? pfx_scales : scales;
                const size_t soff = ok ? ((size_t) lr * ss_row + (size_t) kvh * NSC_Q8) : 0;
                cp_async_zfill<16>(dst + TILE * KROW + lane * 16, ssrc + soff, ok);
            } else {
                const size_t soff = ok ? ((size_t) r * ss_row + (size_t) kvh * NSC_Q8) : 0;
                cp_async_zfill<16>(dst + TILE * KROW + lane * 16, scales + soff, ok);
            }
        }
    };

    float o[16][2][4];
#pragma unroll
    for (int b = 0; b < 16; ++b)
#pragma unroll
        for (int h = 0; h < 2; ++h) o[b][h][0] = o[b][h][1] = o[b][h][2] = o[b][h][3] = 0.0f;
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0f, l1 = 0.0f;

    int cur_cell = -1, next_cell = -1;
    uint32_t cur_m0 = 0u, cur_m1 = 0u, next_m0 = 0u, next_m1 = 0u;
    bool has_cur = pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, cur_cell, cur_m0, cur_m1);
    bool has_next = has_cur ? pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, next_cell, next_m0, next_m1)
                            : false;

    const long long r_cur = has_cur ? row_of(cur_cell) : -1LL;
    long long r_next = has_next ? row_of(next_cell) : -1LL;
    if (has_cur) issue_q8(r_cur, a.k_q8, a.k_sc, a.pfx_k_q8, a.pfx_k_sc, stg);
    cp_async_commit();
    if (has_cur) issue_q8(r_cur, a.v_q8, a.v_sc, a.pfx_v_q8, a.pfx_v_sc, stg + VOFF);
    cp_async_commit();

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    const unsigned char* const k_s = stg;
    const unsigned char* const v_s = stg + VOFF;
    const __half* const ksc = reinterpret_cast<const __half*>(k_s + TILE * KROW);
    const __half* const vsc = reinterpret_cast<const __half*>(v_s + TILE * KROW);
    const float NEG = neg_inf();

    while (has_cur) {
        cp_async_wait<1>();
        __syncwarp();

        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;

        // PolyStrata Kvq8: 8 scale groups of 32 dims (2 MMA k-steps per scale group).
#pragma unroll
        for (int g = 0; g < NSC_Q8; ++g) {
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int kb = g * 2 + kk;
                uint32_t qa[4], rb[2], b[2];
                ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x2(rb, smem_addr(k_s + swz16(lane & 15, KROW, kb)));
                widen_codes(rb[0], b[0], b[1]);
                mma16816(acc[0], qa, b);
                widen_codes(rb[1], b[0], b[1]);
                mma16816(acc[1], qa, b);
            }
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) {
                const int key = nt * 8 + 2 * lid;
                const float ks0 = kv_q8_finite_hf(ksc[key * NSC_Q8 + g]);
                const float ks1 = kv_q8_finite_hf(ksc[(key + 1) * NSC_Q8 + g]);
                score[nt][0] = fmaf(ks0, acc[nt][0], score[nt][0]);
                score[nt][1] = fmaf(ks1, acc[nt][1], score[nt][1]);
                score[nt][2] = fmaf(ks0, acc[nt][2], score[nt][2]);
                score[nt][3] = fmaf(ks1, acc[nt][3], score[nt][3]);
            }
        }

        // K consumed: kick off next tile's K while softmax and P*V run.
        __syncwarp();
        if (has_next) issue_q8(r_next, a.k_q8, a.k_sc, a.pfx_k_q8, a.pfx_k_sc, stg);
        cp_async_commit();

        // Independent per-query NaN-safe online softmax (rows 0..7 = q0, rows 8..15 = q1).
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
        const float nm0 = fmaxf(m0, bm0), nm1 = fmaxf(m1, bm1);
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
        l0 = fmaf(l0, al0, bl0);
        l1 = fmaf(l1, al1, bl1);
        if (!__all_sync(0xffffffffu, al0 == 1.0f && al1 == 1.0f)) {
#pragma unroll
            for (int b = 0; b < 16; ++b)
#pragma unroll
                for (int h = 0; h < 2; ++h) {
                    o[b][h][0] *= al0;
                    o[b][h][1] *= al0;
                    o[b][h][2] *= al1;
                    o[b][h][3] *= al1;
                }
        }

        // Q8_0 P*V MMA: scan all 16 * 8 = 128 FP16 scales to keep code*scale in FP16 range.
        cp_async_wait<1>();
        __syncwarp();
        const __half2* const vp = reinterpret_cast<const __half2*>(vsc) + 2 * lane;
        const __half2 p0_h2 = vp[0], p1_h2 = vp[1];
        float vmax = fmaxf(fmaxf(fabsf(kv_q8_finite_hf(__low2half(p0_h2))), fabsf(kv_q8_finite_hf(__high2half(p0_h2)))),
                           fmaxf(fabsf(kv_q8_finite_hf(__low2half(p1_h2))), fabsf(kv_q8_finite_hf(__high2half(p1_h2)))));
        vmax = warp_max(vmax);
        int shift = 0;
        while (shift < 14 && ldexpf(vmax, -shift) > 256.0f) ++shift;
        const float up = ldexpf(1.0f, shift);
        uint32_t pa[4];
        pa[0] = pack_h2(pr[0][0] * up, pr[0][1] * up);
        pa[1] = pack_h2(pr[0][2] * up, pr[0][3] * up);
        pa[2] = pack_h2(pr[1][0] * up, pr[1][1] * up);
        pa[3] = pack_h2(pr[1][2] * up, pr[1][3] * up);
        const __half2 down = __float2half2_rn(ldexpf(1.0f, -shift));

        const int key = 2 * lid;
        const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
#pragma unroll
        for (int db = 0; db < 16; db += 2) {
            uint32_t r[4];
            ldsm_x4_t(r, smem_addr(v_s + swz16(v_row, KROW, db + v_mat2)));
            const int g = db >> 1;   // 32-dim scale group covering chunks db and db+1
            const __half2 s01 = __hmul2(
                __halves2half2(kv_q8_finite_h(vsc[key * NSC_Q8 + g]), kv_q8_finite_h(vsc[(key + 1) * NSC_Q8 + g])),
                down);
            const __half2 s89 = __hmul2(__halves2half2(kv_q8_finite_h(vsc[(key + 8) * NSC_Q8 + g]),
                                                       kv_q8_finite_h(vsc[(key + 9) * NSC_Q8 + g])),
                                        down);
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                uint32_t e0_v, o0_v, e1_v, o1_v;
                decode_v_pair(r[2 * h], s01, e0_v, o0_v);
                decode_v_pair(r[2 * h + 1], s89, e1_v, o1_v);
                const uint32_t be[2] = {e0_v, e1_v}, bo[2] = {o0_v, o1_v};
                mma16816(o[db + h][0], pa, be);
                mma16816(o[db + h][1], pa, bo);
            }
        }

        // V consumed: kick off next tile's V and advance the streaming merge cursor.
        __syncwarp();
        if (has_next) issue_q8(r_next, a.v_q8, a.v_sc, a.pfx_v_q8, a.pfx_v_sc, stg + VOFF);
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

    // Cross-warp softmax reduction across all 16 packed rows (0..7 = q0, 8..15 = q1).
    if (lid == 0) {
        S.mw[warp][gid] = m0;
        S.mw[warp][gid + 8] = m1;
    }
#pragma unroll
    for (int x = 1; x < 4; x <<= 1) {
        l0 += __shfl_xor_sync(0xffffffffu, l0, x);
        l1 += __shfl_xor_sync(0xffffffffu, l1, x);
    }
    if (lid == 0) {
        S.lw[warp][gid] = l0;
        S.lw[warp][gid + 8] = l1;
    }
    __syncthreads();

    float M0 = NEG, M1 = NEG;
#pragma unroll
    for (int w = 0; w < NWARP; ++w) {
        M0 = fmaxf(M0, S.mw[w][gid]);
        M1 = fmaxf(M1, S.mw[w][gid + 8]);
    }
    const float f0 = (m0 == NEG || M0 == NEG) ? 0.0f : ex2_ftz(m0 - M0);
    const float f1 = (m1 == NEG || M1 == NEG) ? 0.0f : ex2_ftz(m1 - M1);

    float* const mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = Smem3PairQ8::PASSES;
    constexpr int OSTRIDE = Smem3PairQ8::OSTRIDE;
    constexpr int PD = HD / PASSES;   // 64 dims/pass
    constexpr int PB = 16 / PASSES;   // 4 blocks/pass
    const int n_rows_out = has_q1 ? 16 : 8;
    const int total_i = n_rows_out * (PD / 4);   // 256 (or 128 when !has_q1), exact multiple of THREADS (128)

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int bi = 0; bi < PB; ++bi) {
            const int b = pass * PB + bi;
            const int dl = 16 * bi + 4 * lid;
            float* const r0 = mrg + ((size_t) warp * 16 + gid) * OSTRIDE;
            *reinterpret_cast<float4*>(r0 + dl) =
                make_float4(o[b][0][0] * f0, o[b][1][0] * f0, o[b][0][1] * f0, o[b][1][1] * f0);
            if (has_q1) {
                float* const r1 = mrg + ((size_t) warp * 16 + gid + 8) * OSTRIDE;
                *reinterpret_cast<float4*>(r1 + dl) =
                    make_float4(o[b][0][2] * f1, o[b][1][2] * f1, o[b][0][3] * f1, o[b][1][3] * f1);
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
                    // 8 consecutive lanes hold 8 * float4 = 32 consecutive dims = 1 Q8_1 block.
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
                    // 8 consecutive lanes hold 8 * float4 = 32 consecutive dims = 1 prefill_q8 block.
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
#endif
}

// ============================================================================
// 2. Split-K Decode: attn_chunk_v2 + attn_merge_v2 (FP16, Kvq8, Unrotated NVFP4)
// ============================================================================

constexpr int DEC_CHUNK = 64;
constexpr int DEC_THREADS = 256;
constexpr int DEC_WARPS = DEC_THREADS / 32;

template <int KV_MODE, int G_MAX>
struct ChunkSmem {
    static constexpr int ROW = (KV_MODE == 0) ? (HD * 2) : (KV_MODE == 2 || KV_MODE == 3) ? NV4_ROWB : HD;
    static constexpr int NS = (KV_MODE == 1) ? NSC_Q8 : 1;
    alignas(16) unsigned char k[DEC_CHUNK][ROW];
    alignas(16) unsigned char v[DEC_CHUNK][ROW];
    alignas(16) uint16_t ks[DEC_CHUNK][NS];
    alignas(16) uint16_t vs[DEC_CHUNK][NS];
    float sp[G_MAX][DEC_CHUNK];
    alignas(16) float spt[DEC_CHUNK][G_MAX];
    long long row[DEC_CHUNK];
};

struct DecV3Args {
    const float* q;
    const uint16_t* k_f16;
    const uint16_t* v_f16;
    const int8_t* k_q8;
    const uint16_t* k_sc;
    const int8_t* v_q8;
    const uint16_t* v_sc;
    size_t q8_cs;
    size_t q8_ss;
    const uint8_t* k_nv4;
    const uint8_t* v_nv4;
    const int32_t* sel_ids;
    const int32_t* sel_count;
    int sel_cap;
    int n_head;
    int n_kv;
    int G;
    int n_chunks;
    int ring;
    int n_rows;
    long long stride;
    float scale;
    float* scratch;
    float* out;
    const float* qg;
    QB* q8_out;
    bool qg_bf16 = false;
};

__device__ __forceinline__ float reduce8(const float (&part)[8], int lane) {
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 16) != 0;
        r4[i] = (hi ? part[i + 4] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 4], 16);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 8) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 8);
    }
    const bool hi4 = (lane & 4) != 0;
    float r1 = (hi4 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi4 ? r2[0] : r2[1], 4);
    r1 += __shfl_xor_sync(0xffffffffu, r1, 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

__device__ __forceinline__ float reduce16(const float (&part)[16], int lane) {
    float r8[8];
#pragma unroll
    for (int i = 0; i < 8; ++i) {
        const bool hi = (lane & 16) != 0;
        r8[i] = (hi ? part[i + 8] : part[i]) + __shfl_xor_sync(0xffffffffu, hi ? part[i] : part[i + 8], 16);
    }
    float r4[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const bool hi = (lane & 8) != 0;
        r4[i] = (hi ? r8[i + 4] : r8[i]) + __shfl_xor_sync(0xffffffffu, hi ? r8[i] : r8[i + 4], 8);
    }
    float r2[2];
#pragma unroll
    for (int i = 0; i < 2; ++i) {
        const bool hi = (lane & 4) != 0;
        r2[i] = (hi ? r4[i + 2] : r4[i]) + __shfl_xor_sync(0xffffffffu, hi ? r4[i] : r4[i + 2], 4);
    }
    const bool hi2 = (lane & 2) != 0;
    const float r1 = (hi2 ? r2[1] : r2[0]) + __shfl_xor_sync(0xffffffffu, hi2 ? r2[0] : r2[1], 2);
    return r1 + __shfl_xor_sync(0xffffffffu, r1, 1);
}

template <int KV_MODE, int G_MAX>
__device__ __forceinline__ void k8_from_chunk(const ChunkSmem<KV_MODE, G_MAX>& sm, int c, int d0, float* out) {
    if constexpr (KV_MODE == 0) {
        const uint4 raw = *reinterpret_cast<const uint4*>(&sm.k[c][d0 * 2]);
        const __half2* h2 = reinterpret_cast<const __half2*>(&raw);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float2 f = __half22float2(h2[j]);
            out[2 * j] = f.x;
            out[2 * j + 1] = f.y;
        }
    } else if constexpr (KV_MODE == 2) {
        const uint32_t w = *reinterpret_cast<const uint32_t*>(&sm.k[c][d0 >> 1]);
        const uint8_t sb = sm.k[c][128 + (d0 >> 4)];
        const __half2 s2 = __half2half2(__low2half(poly_ue4m3x2_to_h2(sb)));
        uint32_t h[4];
        poly_e2m1x8_f16x2(w, h);
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const __half2 prod = __hmul2(*reinterpret_cast<const __half2*>(&h[j]), s2);
            const float2 f = __half22float2(prod);
            out[2 * j] = f.x;
            out[2 * j + 1] = f.y;
        }
    } else if constexpr (KV_MODE == 3) {
        const int blk = d0 >> 5;
        const int in_b = d0 & 31;
        const unsigned char* bp = &sm.k[c][blk * 18];
        const uint16_t db = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
        const float sc = kv_q8_finite_f32(db);
        const int qoff = 2 + (in_b & 15);
        const bool hi = (in_b >= 16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint8_t byte = bp[qoff + j];
            const int qv = hi ? (int) (byte >> 4) : (int) (byte & 0x0Fu);
            out[j] = (float) (qv - 8) * sc;
        }
    } else {
        const float sc = kv_q8_finite_f32(sm.ks[c][d0 >> 5]);
        const uint2 raw = *reinterpret_cast<const uint2*>(&sm.k[c][d0]);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            const uint32_t word = (j < 4) ? raw.x : raw.y;
            const int8_t code = (int8_t) ((word >> (8 * (j & 3))) & 0xffu);
            out[j] = (float) code * sc;
        }
    }
}

template <int KV_MODE, int G_MAX>
__global__ void __launch_bounds__(DEC_THREADS, (KV_MODE != 0 && G_MAX <= 8) ? 2 : 1)
attn_chunk_v2_kernel(DecV3Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    ChunkSmem<KV_MODE, G_MAX>& sm = *reinterpret_cast<ChunkSmem<KV_MODE, G_MAX>*>(smem_raw);
    pdl_trigger();
    pdl_wait();
    const int chunk = blockIdx.x, kvh = blockIdx.y, qi = blockIdx.z;
    const int G = a.G;
    const int n_kv = a.n_kv;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * DEC_CHUNK;
    const int32_t* ids = a.sel_ids + (size_t) qi * a.sel_cap;
    const int cell = (t < DEC_CHUNK && c0 + t < a.sel_cap) ? ids[c0 + t] : -1;
    const int n_ids = a.sel_count[qi];

    const float* q = a.q + ((size_t) qi * a.n_head + (size_t) kvh * G) * HD;
    float qr[G_MAX][8];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) {
        if (h < G) {
            const float4 qa = *reinterpret_cast<const float4*>(q + (size_t) h * HD + lane * 8);
            const float4 qb = *reinterpret_cast<const float4*>(q + (size_t) h * HD + lane * 8 + 4);
            qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
            qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) qr[h][e] = 0.0f;
        }
    }

    const int n_here = min(DEC_CHUNK, n_ids - c0);
    if (n_here <= 0) return;

    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_head * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_head;
    const int slot = kvh * a.n_chunks + chunk;

    if (t < DEC_CHUNK) {
        long long r = -1;
        if (t < n_here && cell >= 0) r = a.ring > 0 ? (long long) (cell % a.ring) : (long long) cell;
        sm.row[t] = r;
    }
    __syncthreads();

    constexpr int ROW = ChunkSmem<KV_MODE, G_MAX>::ROW;
    constexpr int PER = ROW / 16;
    for (int i = t; i < DEC_CHUNK * PER; i += DEC_THREADS) {
        const int c = i / PER, j = i % PER;
        const long long r = sm.row[c];
        if (r < 0) {
            *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) = make_uint4(0, 0, 0, 0);
            continue;
        }
        if constexpr (KV_MODE == 0) {
            const size_t off = ((size_t) r * n_kv + kvh) * HD;
            cp_async16(&sm.k[c][j * 16], reinterpret_cast<const unsigned char*>(a.k_f16 + off) + j * 16);
            cp_async16(&sm.v[c][j * 16], reinterpret_cast<const unsigned char*>(a.v_f16 + off) + j * 16);
        } else if constexpr (KV_MODE == 2) {
            const size_t off = ((size_t) r * n_kv + kvh) * NV4_ROWB;
            cp_async16(&sm.k[c][j * 16], a.k_nv4 + off + j * 16);
            cp_async16(&sm.v[c][j * 16], a.v_nv4 + off + j * 16);
        } else {
            const size_t off = (size_t) r * a.q8_cs + (size_t) kvh * HD;
            cp_async16(&sm.k[c][j * 16], a.k_q8 + off + j * 16);
            cp_async16(&sm.v[c][j * 16], a.v_q8 + off + j * 16);
        }
    }
    if constexpr (KV_MODE == 1) {
        if (t < 2 * DEC_CHUNK) {
            const int c = t & (DEC_CHUNK - 1);
            const long long r = sm.row[c];
            if (r >= 0) {
                const size_t soff = (size_t) r * a.q8_ss + (size_t) kvh * NSC_Q8;
                if (t < DEC_CHUNK) cp_async16(&sm.ks[c][0], a.k_sc + soff);
                else cp_async16(&sm.vs[c][0], a.v_sc + soff);
            } else if (t >= DEC_CHUNK) {
                *reinterpret_cast<uint4*>(&sm.vs[c][0]) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    cp_async_wait_all();
    __syncthreads();

    // Scores: two cells per warp pass with reduce-scatter across heads.
    constexpr int NC = 2;
#pragma unroll 1
    for (int i = 0; i < DEC_CHUNK / DEC_WARPS; i += NC) {
        int cc[NC];
        bool ok[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + DEC_WARPS * (i + j);
            ok[j] = cc[j] < n_here && sm.row[cc[j]] >= 0;
        }
        float kk[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (ok[j]) k8_from_chunk<KV_MODE, G_MAX>(sm, cc[j], lane * 8, kk[j]);
            else {
#pragma unroll
                for (int e = 0; e < 8; ++e) kk[j][e] = 0.0f;
            }
        }
        float pp[NC][G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                pp[j][h] = kk[j][0] * qr[h][0] + kk[j][1] * qr[h][1] + kk[j][2] * qr[h][2] + kk[j][3] * qr[h][3] +
                           kk[j][4] * qr[h][4] + kk[j][5] * qr[h][5] + kk[j][6] * qr[h][6] + kk[j][7] * qr[h][7];
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if constexpr (G_MAX == 8) {
                const float sj = reduce8(pp[j], lane);
                const int hd = (lane >> 2) & 7;
                if (ok[j]) {
                    if ((lane & 3) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
                } else if (lane < G) {
                    sm.sp[lane][cc[j]] = neg_inf();
                }
            } else {
                const float sj = reduce16(pp[j], lane);
                const int hd = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 +
                               ((lane >> 1) & 1);
                if (ok[j]) {
                    if ((lane & 1) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
                } else if (lane < G) {
                    sm.sp[lane][cc[j]] = neg_inf();
                }
            }
        }
    }
    __syncthreads();

    // Per-head chunk max and exp-sum (NaN-safe).
    {
        const float NEG = neg_inf();
        const bool ok0 = lane < n_here && sm.row[lane] >= 0;
        const bool ok1 = lane + 32 < n_here && sm.row[lane + 32] >= 0;
        for (int pass = 0; pass < (G_MAX + DEC_WARPS - 1) / DEC_WARPS; ++pass) {
            const int h = warp + pass * DEC_WARPS;
            if (h >= G) continue;
            const float x0 = ok0 ? sm.sp[h][lane] : NEG;
            const float x1 = ok1 ? sm.sp[h][lane + 32] : NEG;
            const float m = warp_max(fmaxf(x0, x1));
            const float e0 = (ok0 && m > NEG) ? __expf(x0 - m) : 0.0f;
            const float e1 = (ok1 && m > NEG) ? __expf(x1 - m) : 0.0f;
            sm.spt[lane][h] = e0;
            sm.spt[lane + 32][h] = e1;
            const float l = warp_sum(e0 + e1);
            if (lane == 0) {
                part_m[slot * G + h] = m;
                part_l[slot * G + h] = l;
            }
        }
    }
    __syncthreads();

    if (t >= HD / 2) return;
    float acc[G_MAX][2];
#pragma unroll
    for (int i = 0; i < G_MAX; ++i) acc[i][0] = acc[i][1] = 0.0f;
#pragma unroll 8
    for (int c = 0; c < DEC_CHUNK; ++c) {
        float v0, v1;
        if constexpr (KV_MODE == 0) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&sm.v[c][t * 4]));
            v0 = f.x;
            v1 = f.y;
        } else if constexpr (KV_MODE == 2) {
            // Contiguous-pair NVFP4-G16: byte t holds elems {2*t, 2*t+1} directly!
            const uint32_t h2 = poly_e2m1x2_f16x2(sm.v[c][t]);
            const __half2 s2 = __half2half2(__low2half(poly_ue4m3x2_to_h2(sm.v[c][128 + (t >> 3)])));
            const float2 f = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h2), s2));
            v0 = f.x;
            v1 = f.y;
        } else {
            const float sc = kv_q8_finite_f32(sm.vs[c][t >> 4]);
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(&sm.v[c][t * 2]);
            v0 = (float) (int8_t) (raw & 0xff) * sc;
            v1 = (float) (int8_t) (raw >> 8) * sc;
        }
#pragma unroll
        for (int i = 0; i < G_MAX; ++i) {
            if (i < G) {
                const float wi = sm.spt[c][i];
                acc[i][0] = fmaf(wi, v0, acc[i][0]);
                acc[i][1] = fmaf(wi, v1, acc[i][1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < G_MAX; ++i) {
        if (i < G) {
            *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + i) * HD + 2 * t]) =
                make_float2(acc[i][0], acc[i][1]);
        }
    }
#endif
}

template <bool LOG2_DOMAIN>
__global__ void __launch_bounds__(DEC_THREADS)
qsa_merge_v2_kernel(DecV3Args a, int span_cells) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[DEC_WARPS];
    pdl_trigger();
    pdl_wait();
    const int h = blockIdx.x, qi = blockIdx.y, d = threadIdx.x;
    const int G = a.G;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * a.n_head * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * a.n_head;
    const int n_ids = a.sel_count[qi];
    const int nc = (n_ids > 0) ? min(a.n_chunks, (n_ids + span_cells - 1) / span_cells) : 0;
    const int kvh = h / G, hl = h % G;

    const float NEG = neg_inf();
    float mx = NEG;
    for (int c = d; c < nc; c += DEC_THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        const float l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }

    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * G + hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = (j < nc) ? pa[(size_t) j * cs] : 0.0f;

    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < DEC_WARPS; ++w) M = fmaxf(M, s_red[w]);

    for (int c = d; c < nc; c += DEC_THREADS) {
        if (s_l[c] > 0.0f && M > NEG && s_w[c] > NEG) {
            s_w[c] = LOG2_DOMAIN ? ex2_ftz(s_w[c] - M) : __expf(s_w[c] - M);
        } else {
            s_w[c] = 0.0f;
        }
    }
    __syncthreads();

    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }

    const float o = L > 0.0f ? acc / L : 0.0f;
    const size_t out_idx = ((size_t) qi * a.n_head + h) * HD + d;
    if (a.qg != nullptr) {
        const float raw = load_qg1(a.qg, ((size_t) qi * a.n_head + h) * (2 * HD) + HD + d, a.qg_bf16);
        const float gv = gate_fast(o, raw);
        if (a.out != nullptr) a.out[out_idx] = gv;
        if (a.q8_out != nullptr)
            q8_put_warp(a.q8_out + (size_t) qi * ((size_t) a.n_head * HD >> 5), h * HD + d, gv);
    } else if (a.out != nullptr) {
        a.out[out_idx] = o;
    }
}

// ============================================================================
// 3. Tensor Core verify_attn (G=8, HD=256) for FP16, Kvq8, AND Unrotated NVFP4
// ============================================================================

constexpr int VT = 32;
constexpr int VSPAN = 128;
constexpr int VTPS = VSPAN / VT;
constexpr int VROW = HD + 8;   // 264 halves = 528 B (16-byte aligned, bank-conflict-free for ldsm_x4)

template <int KV_MODE, int STG>
struct VSmem;

template <int STG>
struct VSmem<0, STG> {   // FP16: staged directly into bank-free VROW tiles (zero expand)
    alignas(16) __half k_tile[STG][VT][VROW];
    alignas(16) __half v_tile[STG][VT][VROW];
    long long row[VSPAN];
};

template <int STG>
struct VSmem<1, STG> {   // PolyStrata Kvq8: 8 FP16 scales/head + shared FP16 expand tile
    alignas(16) int8_t kc[STG][VT][HD];
    alignas(16) int8_t vc[STG][VT][HD];
    alignas(16) uint16_t ks[STG][VT][NSC_Q8];
    alignas(16) uint16_t vs[STG][VT][NSC_Q8];
    alignas(16) __half tile[VT][VROW];
    long long row[VSPAN];
};

template <int STG>
struct VSmem<2, STG> {   // PolyStrata Unrotated NVFP4-G16: 144 B/head + shared FP16 expand tile
    alignas(16) uint8_t kc[STG][VT][NV4_ROWB];
    alignas(16) uint8_t vc[STG][VT][NV4_ROWB];
    alignas(16) __half tile[VT][VROW];
    long long row[VSPAN];
};

template <int STG>
struct VSmem<3, STG> {   // PolyStrata Q4_0: 8 x 18 B = 144 B/head + shared FP16 expand tile
    alignas(16) uint8_t kc[STG][VT][NV4_ROWB];
    alignas(16) uint8_t vc[STG][VT][NV4_ROWB];
    alignas(16) __half tile[VT][VROW];
    long long row[VSPAN];
};

template <int RP>
struct VCombine {
    float acc[RP][8][HD];
    float m[RP][8];
    float l[RP][8];
};

__device__ __forceinline__ uint4 v_expand8_q8(uint2 packed, __half scale) {
    unsigned out[4];
    const __half2 s2 = __halves2half2(scale, scale);
    const unsigned bias = 0x64806480u;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const unsigned word = (i < 2 ? packed.x : packed.y) ^ 0x80808080u;
        const unsigned bits = __byte_perm(word, 0x64646464u, (i & 1) ? 0x4342 : 0x4140);
        const __half2 codes =
            __hsub2(*reinterpret_cast<const __half2*>(&bits), *reinterpret_cast<const __half2*>(&bias));
        const __half2 value = __hmul2(codes, s2);
        out[i] = *reinterpret_cast<const unsigned*>(&value);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ uint4 v_expand8_nv4(uint32_t packed4, uint8_t scale_byte) {
    const __half2 s2 = __half2half2(__low2half(poly_ue4m3x2_to_h2(scale_byte)));
    uint32_t d[4];
    poly_e2m1x8_f16x2(packed4, d);
    unsigned out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const __half2 v = __hmul2(*reinterpret_cast<const __half2*>(&d[i]), s2);
        out[i] = *reinterpret_cast<const unsigned*>(&v);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

__device__ __forceinline__ uint4 v_expand8_q4(const uint8_t* blk18, int sub) {
    const uint16_t db = (uint16_t) blk18[0] | ((uint16_t) blk18[1] << 8);
    const __half2 s2 = __half2half2(kv_q8_finite_half(db));
    const int qoff = 2 + ((sub & 1) << 3);
    const bool hi = (sub >= 2);
    unsigned out[4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const uint8_t b0 = blk18[qoff + 2 * i];
        const uint8_t b1 = blk18[qoff + 2 * i + 1];
        const int c0 = hi ? ((int) (b0 >> 4) - 8) : ((int) (b0 & 0x0Fu) - 8);
        const int c1 = hi ? ((int) (b1 >> 4) - 8) : ((int) (b1 & 0x0Fu) - 8);
        const __half2 v = __hmul2(__halves2half2(__int2half_rn(c0), __int2half_rn(c1)), s2);
        out[i] = *reinterpret_cast<const unsigned*>(&v);
    }
    return make_uint4(out[0], out[1], out[2], out[3]);
}

// Compact TC verify_attn (G == 8, HD == 256) for FP16 (KV_MODE=0), Kvq8 (KV_MODE=1), and Unrotated NVFP4 (KV_MODE=2).
template <int KV_MODE, int RP, int NW, int STG>
__global__ void __launch_bounds__(32 * NW)
verify_attn_kernel(DecV3Args a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(VSmem<KV_MODE, STG>) && STG <= 4,
                  "verify_attn: shape");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    VSmem<KV_MODE, STG>& sm = *reinterpret_cast<VSmem<KV_MODE, STG>*>(smem_raw);
    constexpr int NT = 32 * NW;
    pdl_trigger();
    pdl_wait();

    const int span = blockIdx.x, kvh = blockIdx.y, z = blockIdx.z;
    const int t = threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int n_kv = a.n_kv;

    // Sparse QSA rows each have independent sel_ids[z], so each CTA serves row z (nr = 1).
    const int row = z;
    const int n_ids = a.sel_count[row];
    const int e0 = span * VSPAN;
    if (e0 >= n_ids) return;

    const int ntiles = min(VTPS, (n_ids - e0 + VT - 1) / VT);
    const int32_t* ids = a.sel_ids + (size_t) row * a.sel_cap;
    const int g = warp >> 1, w = warp & 1;   // g == 0 warps (w=0,1) run MMA; helper warps assist stage/expand
    const bool live = (g == 0);

    // Load 8 query heads into B operand registers (dims x 8 heads, FP16).
    uint32_t qf[HD / 16][2];
    if (live) {
        const float* q = a.q + ((size_t) row * a.n_head + (size_t) kvh * 8 + gid) * HD + 2 * lid;
#pragma unroll
        for (int k = 0; k < HD / 16; ++k) {
            const float2 x0 = *reinterpret_cast<const float2*>(q + 16 * k);
            const float2 x1 = *reinterpret_cast<const float2*>(q + 16 * k + 8);
            qf[k][0] = pack_h2(x0.x, x0.y);
            qf[k][1] = pack_h2(x1.x, x1.y);
        }
    }

    for (int j = t; j < ntiles * VT; j += NT) {
        const int e = e0 + j;
        long long r = -1;
        if (e < n_ids) {
            const int cell = ids[e];
            if (cell >= 0) r = a.ring > 0 ? (long long) (cell % a.ring) : (long long) cell;
        }
        sm.row[j] = r;
    }

    auto stage = [&](int i, bool key) {
        const long long* rr = sm.row + i * VT;
        if constexpr (KV_MODE == 0) {
            __half(*dst)[VROW] = key ? sm.k_tile[i % STG] : sm.v_tile[i % STG];
            const uint16_t* src = key ? a.k_f16 : a.v_f16;
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t off = ((size_t) r * n_kv + kvh) * HD + o * 8;
                    cp_async16(&dst[c][o * 8], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 8]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else if constexpr (KV_MODE == 1) {
            int8_t(*dst)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            uint16_t(*dsc)[NSC_Q8] = key ? sm.ks[i % STG] : sm.vs[i % STG];
            const int8_t* src = key ? a.k_q8 : a.v_q8;
            const uint16_t* ssc = key ? a.k_sc : a.v_sc;
            for (int j = t; j < VT * (HD / 16); j += NT) {
                const int c = j / (HD / 16), o = j % (HD / 16);
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t off = (size_t) r * a.q8_cs + (size_t) kvh * HD + o * 16;
                    cp_async16(&dst[c][o * 16], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            for (int c = t; c < VT; c += NT) {
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t soff = (size_t) r * a.q8_ss + (size_t) kvh * NSC_Q8;
                    cp_async16(&dsc[c][0], ssc + soff);
                } else {
                    *reinterpret_cast<uint4*>(&dsc[c][0]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            uint8_t(*dst)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            const uint8_t* src = key ? a.k_nv4 : a.v_nv4;
            constexpr int PER = NV4_ROWB / 16;   // 9 chunks of 16 B per row
            for (int j = t; j < VT * PER; j += NT) {
                const int c = j / PER, o = j % PER;
                const long long r = rr[c];
                if (r >= 0) {
                    const size_t off = ((size_t) r * n_kv + kvh) * NV4_ROWB + o * 16;
                    cp_async16(&dst[c][o * 16], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };

    auto expand = [&](int i, bool key) {
        if constexpr (KV_MODE == 1) {
            const int8_t(*src)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            const uint16_t(*sc)[NSC_Q8] = key ? sm.ks[i % STG] : sm.vs[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const uint2 packed = *reinterpret_cast<const uint2*>(&src[c][o * 8]);
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) =
                    v_expand8_q8(packed, kv_q8_finite_half(sc[c][o >> 2]));
            }
        } else if constexpr (KV_MODE == 2) {
            const uint8_t(*src)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(&src[c][o * 4]);
                const uint8_t sb = src[c][128 + (o >> 1)];
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) = v_expand8_nv4(packed4, sb);
            }
        }
    };

    const float scale_log2 = a.scale * 1.4426950408889634f;
    const float NEG = neg_inf();
    float acc[HD / 16][4];
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) acc[n_i][0] = acc[n_i][1] = acc[n_i][2] = acc[n_i][3] = 0.0f;
    float m_run[2] = {NEG, NEG}, l_run[2] = {0.0f, 0.0f};

    __syncthreads();
    const int pro = min(STG, ntiles);
    for (int j = 0; j < pro; ++j) {
        stage(j, true);
        cp_async_commit();
        stage(j, false);
        cp_async_commit();
    }

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
        const int issued = 2 * min(ntiles, STG + i);
        const bool more = (i + STG) < ntiles;
        v_wait(issued - (2 * i + 1));
        __syncthreads();
        if constexpr (KV_MODE != 0) {
            expand(i, true);
            __syncthreads();
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
        }

        const __half(*k_src)[VROW] = [&]() {
            if constexpr (KV_MODE == 0) return sm.k_tile[i % STG];
            else return sm.tile;
        }();

        uint32_t pb[2] = {0u, 0u};
        float al[2] = {1.0f, 1.0f};
        if (live) {
            float sq[4][4] = {};
#pragma unroll
            for (int k = 0; k < HD / 16; ++k) {
                uint32_t af[4];
                ldsm_x4(af, smem_addr(&k_src[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]));
                mma16816_2(sq[k & 3], af, qf[k][0], qf[k][1]);
            }
            float sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);

            const int eb = e0 + i * VT + w * 16 + gid;
            const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
            const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
            const float x0 = v0 ? sc[0] * scale_log2 : NEG;
            const float x1 = v0 ? sc[1] * scale_log2 : NEG;
            const float x2 = v1 ? sc[2] * scale_log2 : NEG;
            const float x3 = v1 ? sc[3] * scale_log2 : NEG;
            float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
            for (int o_s = 4; o_s <= 16; o_s <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_s));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_s));
            }
            const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
            const float b0 = mn0 == NEG ? 0.0f : mn0;
            const float b1 = mn1 == NEG ? 0.0f : mn1;
            al[0] = (m_run[0] == NEG || mn0 == NEG) ? (mn0 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[0] - mn0);
            al[1] = (m_run[1] == NEG || mn1 == NEG) ? (mn1 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[1] - mn1);
            m_run[0] = mn0;
            m_run[1] = mn1;
            const float p0 = v0 ? ex2_ftz(x0 - b0) : 0.0f;
            const float p1 = v0 ? ex2_ftz(x1 - b1) : 0.0f;
            const float p2 = v1 ? ex2_ftz(x2 - b0) : 0.0f;
            const float p3 = v1 ? ex2_ftz(x3 - b1) : 0.0f;
            l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
            l_run[1] = fmaf(l_run[1], al[1], p1 + p3);

            const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
            const int src = lid * 8 + gid / 2;
            const unsigned sel = (gid & 1) ? 0x7632u : 0x5410u;
            pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
            pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
        }

        if constexpr (KV_MODE == 0) {
            v_wait(issued - (2 * i + 2));
            __syncthreads();   // k_tile[i % STG] fully consumed, v_tile[i % STG] ready
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
        } else {
            v_wait(issued + (more ? 1 : 0) - (2 * i + 2));
            __syncthreads();
            expand(i, false);
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
        }

        const __half(*v_src)[VROW] = [&]() {
            if constexpr (KV_MODE == 0) return sm.v_tile[i % STG];
            else return sm.tile;
        }();

        if (live) {
#pragma unroll
            for (int n_i = 0; n_i < HD / 16; ++n_i) {
                acc[n_i][0] *= al[0];
                acc[n_i][1] *= al[1];
                acc[n_i][2] *= al[0];
                acc[n_i][3] *= al[1];
                uint32_t af[4];
                ldsm_x4_t(af, smem_addr(&v_src[w * 16 + (lane & 7) + (lane >> 4) * 8]
                                              [n_i * 16 + ((lane >> 3) & 1) * 8]));
                mma16816_2(acc[n_i], af, pb[0], pb[1]);
            }
        }

        if constexpr (KV_MODE == 0) {
            __syncthreads();   // v_tile[i % STG] fully consumed before staging i + STG
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
        }
    }
    cp_async_wait<0>();

    if (live) {
#pragma unroll
        for (int o_s = 4; o_s <= 16; o_s <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o_s);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o_s);
        }
    }

    VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
    __syncthreads();
    if (live && w == 1) {
#pragma unroll
        for (int n_i = 0; n_i < HD / 16; ++n_i) {
            cb.acc[0][2 * lid][16 * n_i + gid] = acc[n_i][0];
            cb.acc[0][2 * lid + 1][16 * n_i + gid] = acc[n_i][1];
            cb.acc[0][2 * lid][16 * n_i + gid + 8] = acc[n_i][2];
            cb.acc[0][2 * lid + 1][16 * n_i + gid + 8] = acc[n_i][3];
        }
        if (gid == 0) {
            cb.m[0][2 * lid] = m_run[0];
            cb.m[0][2 * lid + 1] = m_run[1];
            cb.l[0][2 * lid] = l_run[0];
            cb.l[0][2 * lid + 1] = l_run[1];
        }
    }
    __syncthreads();
    if (!live || w != 0) return;

    float w0[2], w1[2], mc[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float m1 = cb.m[0][2 * lid + j], l1 = cb.l[0][2 * lid + j];
        mc[j] = fmaxf(m_run[j], m1);
        w0[j] = (l_run[j] > 0.0f && mc[j] > NEG) ? ex2_ftz(m_run[j] - mc[j]) : 0.0f;
        w1[j] = (l1 > 0.0f && mc[j] > NEG) ? ex2_ftz(m1 - mc[j]) : 0.0f;
        l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
    }

    float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * a.n_head * HD;
    float* part_l = part_m + (size_t) a.n_chunks * a.n_head;
    const int slot = kvh * a.n_chunks + span;
    float* pa = part_acc + (size_t) slot * 8 * HD;
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) {
        pa[(2 * lid) * HD + 16 * n_i + gid] = fmaf(cb.acc[0][2 * lid][16 * n_i + gid], w1[0], acc[n_i][0] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid], w1[1], acc[n_i][1] * w0[1]);
        pa[(2 * lid) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid][16 * n_i + gid + 8], w1[0], acc[n_i][2] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid + 8], w1[1], acc[n_i][3] * w0[1]);
    }
    if (gid == 0) {
        part_m[slot * 8 + 2 * lid] = mc[0];
        part_m[slot * 8 + 2 * lid + 1] = mc[1];
        part_l[slot * 8 + 2 * lid] = l_run[0];
        part_l[slot * 8 + 2 * lid + 1] = l_run[1];
    }
#endif
}

// ============================================================================
// 4. QSA Prompt Block-Union Attention (ULIMIT = 2048, PR #1964)
//    Eight adjacent queries share one CTA per KV head (G == 8, HD == 256):
//    walks the ascending 4-cell block union once for FP16, Kvq8, or unrotated
//    NVFP4-G16, seamlessly falling back to prompt_attn_warp_kernel per tile
//    whenever the tile's union exceeds `limit` (<= 2048).
// ============================================================================

__device__ __forceinline__ int swz_u(int row, int col) { return col ^ ((row & 7) << 3); }

__global__ void __launch_bounds__(256)
q4_qsa_union_build_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ sel_count,
                          int n_q, int sel_cap, int limit, UnionTile* __restrict__ tiles) {
    __shared__ unsigned bits[UWORDS];
    __shared__ int pre[UWORDS];
    __shared__ int wsum[8], wmax[8];

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int w = t >> 5;
    const int q = static_cast<int>(blockIdx.x) * UQ + w;
    const int n = (q < n_q) ? __ldg(sel_count + q) : 0;
    const int32_t* my = ids + static_cast<size_t>(q) * sel_cap;
    UnionTile& tile = tiles[blockIdx.x];

    int my_hi = -1;
    for (int i = lane; i < n; i += 32) {
        const int c = __ldg(my + i);
        if (c >= 0) my_hi = max(my_hi, c >> 2);
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) my_hi = max(my_hi, __shfl_xor_sync(0xffffffffu, my_hi, o));
    const bool my_live = (my_hi >= 0 && n > 0);
    if (lane == 0) wmax[w] = my_hi;
    __syncthreads();

    int hi = -1;
#pragma unroll
    for (int i = 0; i < 8; ++i) hi = max(hi, wmax[i]);

    int base = 0;
    for (int b0 = 0; b0 <= hi; b0 += UWIN) {
        const int nw = min(UWORDS, ((hi - b0) >> 5) + 1);
        for (int i = t; i < nw; i += 256) bits[i] = 0u;
        __syncthreads();

        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i);
            if (cell >= 0) {
                const int b = (cell >> 2) - b0;
                if (b >= 0 && b < UWIN) atomicOr(&bits[b >> 5], 1u << (b & 31));
            }
        }
        __syncthreads();

        int c[4], s = 0;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            c[j] = (i < nw) ? __popc(bits[i]) : 0;
            s += c[j];
        }
        int inc = s;
#pragma unroll
        for (int o = 1; o < 32; o <<= 1) {
            const int v = __shfl_up_sync(0xffffffffu, inc, o);
            if (lane >= o) inc += v;
        }
        if (lane == 31) wsum[w] = inc;
        __syncthreads();

        int wb = 0, total = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            wb += (i < w) ? wsum[i] : 0;
            total += wsum[i];
        }
        if (base + total > limit) {
            if (t == 0) {
                tile.count = UFALLBACK;
                tile.live = 0u;
            }
            return;
        }

        int run = base + wb + inc - s;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int i = t * 4 + j;
            if (i < nw) {
                pre[i] = run;
                unsigned m = bits[i];
                int r = run;
                while (m) {
                    const int bit = __ffs(m) - 1;
                    m &= m - 1;
                    if (r < ULIMIT_MAX) tile.blocks[r] = UnionBlock{b0 + i * 32 + bit, 0u};
                    ++r;
                }
            }
            run += c[j];
        }
        __syncthreads();

        for (int i = lane; i < n; i += 32) {
            const int cell = __ldg(my + i);
            if (cell >= 0) {
                const int b = (cell >> 2) - b0;
                if (b >= 0 && b < UWIN) {
                    const int r = pre[b >> 5] + __popc(bits[b >> 5] & ((1u << (b & 31)) - 1u));
                    if (r < ULIMIT_MAX) atomicOr(&tile.blocks[r].membership, 1u << (8 * (cell & 3) + w));
                }
            }
        }
        base += total;
        __syncthreads();
    }

    if (lane == 0) wsum[w] = my_live ? 1 : 0;
    __syncthreads();
    if (t == 0) {
        unsigned m = 0u;
        for (int i = 0; i < 8; ++i) m |= static_cast<unsigned>(wsum[i]) << i;
        tile.count = min(base, ULIMIT_MAX);
        tile.live = m;
    }
}

template <int KIND>
struct UnionSmem {
    static constexpr int N = (KIND == KV3_FP16) ? 32 : 64;   // keys per stage
    union {
        struct {
            alignas(16) uint16_t dec[KIND == KV3_FP16 ? 2 * N * HD : N * HD];
            alignas(16) uint8_t raw[KIND == KV3_Q8 ? N * HD : (KIND == KV3_NVFP4 ? N * NV4_ROWB : 16)];
            alignas(16) uint16_t scales[KIND == KV3_Q8 ? N * NSC_Q8 : 8];
        } c;
        alignas(16) uint16_t queries[UQ * UHEADS * HD];
        alignas(16) float epilogue_buf[UQ * 2 * HD];
    };
    long long rows[N];
    unsigned mask[N / 4];
};

template <int KIND, bool GATE>
__global__ void __launch_bounds__(256, 1)
q4_qsa_prompt_union_kernel(PromptV3Args a, const UnionTile* __restrict__ tiles, int n_q) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    using S = UnionSmem<KIND>;
    constexpr int N = S::N;
    extern __shared__ __align__(16) unsigned char smem_raw[];
    S& s = *reinterpret_cast<S*>(smem_raw);

    const int group = static_cast<int>(gridDim.x) - 1 - static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const UnionTile& tile = tiles[group];
    const int count = tile.count;
    if (count == UFALLBACK) return;

    const int t = static_cast<int>(threadIdx.x);
    const int lane = t & 31;
    const int warp = t >> 5;
    const int gid = lane >> 2;
    const int lid = lane & 3;
    const int qi = group * UQ + warp;
    const bool live = (qi < n_q) && (((tile.live >> warp) & 1u) != 0u);
    const int n_head = a.n_head;
    const int n_kv = a.n_kv;
    const int ring = a.ring;
    const int end = count * 4;

    // Per-query power-of-two prescale so FP16 MMA stays out of overflow and subnormals.
    float qm = 0.0f;
    const float* q_ptr = (qi < n_q) ? (a.q + (static_cast<size_t>(qi) * n_head + static_cast<size_t>(kvh) * UHEADS) * HD)
                                    : nullptr;
    if (q_ptr) {
        const float4* qv = reinterpret_cast<const float4*>(q_ptr);
#pragma unroll
        for (int it = 0; it < (UHEADS * (HD / 4)) / 32; ++it) {
            const float4 v = __ldg(qv + lane + it * 32);
            qm = fmaxf(qm, fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w))));
        }
        qm = warp_max(qm);
    }
    int qe = 0;
    if (qm > 0.0f) frexpf(qm, &qe);
    const float qup = ldexpf(1.0f, 14 - qe);
    const float qdown = ldexpf(a.scale_log2, qe - 14);

    // Each warp stages its own 8 query heads into s.queries[warp*8 .. warp*8+7] and loads B fragments qf[16][2].
    for (int i = lane; i < UHEADS * 32; i += 32) {
        const int h = i >> 5;
        const int d = (i & 31) * 8;
        const int row = warp * UHEADS + h;
        uint4 v = make_uint4(0u, 0u, 0u, 0u);
        if (q_ptr) {
            const float4* src = reinterpret_cast<const float4*>(q_ptr + static_cast<size_t>(h) * HD + d);
            const float4 x = __ldg(src);
            const float4 y = __ldg(src + 1);
            v = make_uint4(pack_h2(x.x * qup, x.y * qup), pack_h2(x.z * qup, x.w * qup),
                           pack_h2(y.x * qup, y.y * qup), pack_h2(y.z * qup, y.w * qup));
        }
        *reinterpret_cast<uint4*>(s.queries + row * HD + swz_u(row, d)) = v;
    }
    __syncwarp();
    uint32_t qf[16][2];
#pragma unroll
    for (int k = 0; k < 16; ++k) {
        const int r = warp * UHEADS + (lane & 7);
        const int d = k * 16 + ((lane >> 3) & 1) * 8;
        ldsm_x2(qf[k], smem_addr(s.queries + r * HD + swz_u(r, d)));
    }
    __syncthreads();

    struct Rows {
        unsigned m;
        long long row[4];
    };
    auto fetch = [&](int start) {
        Rows f{0u, {-1LL, -1LL, -1LL, -1LL}};
        if (t < N / 4) {
            const int e = (start >> 2) + t;
            int id = -1;
            if (e < count) {
                const UnionBlock b = tile.blocks[e];
                id = b.id;
                f.m = b.membership;
            }
#pragma unroll
            for (int r = 0; r < 4; ++r) {
                if (id >= 0 && ((f.m >> (8 * r)) & 0xffu)) {
                    const int cell = id * 4 + r;
                    f.row[r] = ring > 0 ? static_cast<long long>(cell % ring) : static_cast<long long>(cell);
                }
            }
        }
        return f;
    };
    auto publish = [&](const Rows& f) {
        if (t < N / 4) {
            s.mask[t] = f.m;
#pragma unroll
            for (int r = 0; r < 4; ++r) s.rows[t * 4 + r] = f.row[r];
        }
        __syncthreads();
    };

    auto stage = [&](bool key) {
        if constexpr (KIND == KV3_FP16) {
            const uint16_t* pool = key ? a.k_f16 : a.v_f16;
            uint16_t* base = s.c.dec + (key ? 0 : N * HD);
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5;
                const int d = (i & 31) * 8;
                const long long r = s.rows[row];
                const bool ok = r >= 0;
                const size_t off = ok ? ((static_cast<size_t>(r) * n_kv + kvh) * HD + d) : 0u;
                cp_async_zfill<16>(base + row * HD + swz_u(row, d), pool + off, ok);
            }
        } else if constexpr (KIND == KV3_Q8) {
            const int8_t* codes = key ? a.k_q8 : a.v_q8;
            const uint16_t* sc = key ? a.k_sc : a.v_sc;
            for (int i = t; i < N * 16; i += 256) {
                const int row = i >> 4;
                const int c = i & 15;
                const long long r = s.rows[row];
                const bool ok = r >= 0;
                const size_t off = ok ? (static_cast<size_t>(r) * a.q8_cs + static_cast<size_t>(kvh) * HD + c * 16) : 0u;
                cp_async_zfill<16>(s.c.raw + row * HD + c * 16, codes + off, ok);
            }
            if (t < N) {
                const long long r = s.rows[t];
                const bool ok = r >= 0;
                const size_t soff = ok ? (static_cast<size_t>(r) * a.q8_ss + static_cast<size_t>(kvh) * NSC_Q8) : 0u;
                cp_async_zfill<16>(s.c.scales + t * NSC_Q8, sc + soff, ok);
            }
        } else {
            const uint8_t* pool = key ? a.k_nv4 : a.v_nv4;
            constexpr int PER = NV4_ROWB / 16;   // 9 chunks of 16 B per row
            for (int i = t; i < N * PER; i += 256) {
                const int row = i / PER;
                const int pc = i % PER;
                const long long r = s.rows[row];
                const bool ok = r >= 0;
                const size_t off = ok ? ((static_cast<size_t>(r) * n_kv + kvh) * NV4_ROWB + pc * 16) : 0u;
                cp_async_zfill<16>(s.c.raw + row * NV4_ROWB + pc * 16, pool + off, ok);
            }
        }
    };

    auto expand = [&]() {
        if constexpr (KIND == KV3_Q8) {
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5;
                const int d = (i & 31) * 8;
                const uint2 packed = *reinterpret_cast<const uint2*>(s.c.raw + row * HD + d);
                const __half sc = kv_q8_finite_half(s.c.scales[row * NSC_Q8 + (d >> 5)]);
                *reinterpret_cast<uint4*>(s.c.dec + row * HD + swz_u(row, d)) = v_expand8_q8(packed, sc);
            }
            __syncthreads();
        } else if constexpr (KIND == KV3_NVFP4) {
            for (int i = t; i < N * 32; i += 256) {
                const int row = i >> 5;
                const int d = (i & 31) * 8;
                const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(s.c.raw + row * NV4_ROWB + (d >> 1));
                const uint8_t sb = s.c.raw[row * NV4_ROWB + 128 + (d >> 4)];
                *reinterpret_cast<uint4*>(s.c.dec + row * HD + swz_u(row, d)) = v_expand8_nv4(packed4, sb);
            }
            __syncthreads();
        }
    };

    const float NEG = neg_inf();
    float acc[16][4];
#pragma unroll
    for (int n = 0; n < 16; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;
    float mx[2] = {NEG, NEG};
    float smx[2] = {0.0f, 0.0f};
    float sum[2] = {0.0f, 0.0f};

    Rows ahead{};
    if (end > 0) {
        publish(fetch(0));
        stage(true);
        cp_async_commit();
        ahead = fetch(N);
    }

    for (int start = 0; start < end; start += N) {
        cp_async_wait<0>();
        __syncthreads();
        expand();
        stage(false);
        cp_async_commit();

        const bool mine = live && __any_sync(0xffffffffu, lane < N / 4 && (s.mask[lane] & (0x01010101u << warp)));
        float score[N / 16][4];
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = NEG;
            if (!mine) continue;
            score[n][0] = score[n][1] = score[n][2] = score[n][3] = 0.0f;
#pragma unroll
            for (int k = 0; k < 16; ++k) {
                uint32_t kf[4];
                const int r = n * 16 + (lane & 7) + ((lane >> 3) & 1) * 8;
                const int d = k * 16 + (lane >> 4) * 8;
                ldsm_x4(kf, smem_addr(s.c.dec + r * HD + swz_u(r, d)));
                mma16816_2(score[n], kf, qf[k][0], qf[k][1]);
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int r = n * 16 + gid + (j >> 1) * 8;
                if (!(s.mask[r >> 2] & (1u << (8 * (r & 3) + warp)))) score[n][j] = NEG;
            }
        }

        cp_async_wait<0>();
        __syncthreads();
        expand();
        const uint16_t* vs = s.c.dec + (KIND == KV3_FP16 ? N * HD : 0);
        if (start + N < end) {
            publish(ahead);
            stage(true);
            cp_async_commit();
            ahead = fetch(start + 2 * N);
        }

        if (!mine) continue;

        float m[2] = {NEG, NEG};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) m[j & 1] = fmaxf(m[j & 1], score[n][j]);
        }
        float alpha[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) m[h] = fmaxf(m[h], __shfl_xor_sync(0xffffffffu, m[h], o));
            const float prev = mx[h];
            mx[h] = fmaxf(mx[h], m[h]);
            smx[h] = (mx[h] == NEG) ? 0.0f : mx[h] * qdown;
            alpha[h] = (prev == NEG || mx[h] == NEG) ? 0.0f : ex2_ftz(__fmaf_rn(prev, qdown, -smx[h]));
        }

        uint32_t pf[N / 16][2];
        float ts[2] = {0.0f, 0.0f};
#pragma unroll
        for (int n = 0; n < N / 16; ++n) {
            float pr[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                pr[j] = (score[n][j] == NEG) ? 0.0f : ex2_ftz(__fmaf_rn(score[n][j], qdown, -smx[j & 1]));
                ts[j & 1] += pr[j];
            }
            const uint32_t packed[2] = {pack_h2(pr[0], pr[1]), pack_h2(pr[2], pr[3])};
            const int src = lid * 8 + (gid >> 1);
            const unsigned sel = (gid & 1) ? 0x7632u : 0x5410u;
#pragma unroll
            for (int j = 0; j < 2; ++j) {
                const uint32_t lo = __shfl_sync(0xffffffffu, packed[j], src);
                const uint32_t hi = __shfl_sync(0xffffffffu, packed[j], src + 4);
                pf[n][j] = __byte_perm(lo, hi, sel);
            }
        }
        sum[0] = __fmaf_rn(sum[0], alpha[0], ts[0]);
        sum[1] = __fmaf_rn(sum[1], alpha[1], ts[1]);

#pragma unroll
        for (int n = 0; n < 16; ++n) {
#pragma unroll
            for (int j = 0; j < 4; ++j) acc[n][j] *= alpha[j & 1];
#pragma unroll
            for (int k = 0; k < N / 16; ++k) {
                uint32_t vf[4];
                const int r = k * 16 + (lane & 7) + (lane >> 4) * 8;
                const int d = n * 16 + ((lane >> 3) & 1) * 8;
                ldsm_x4_t(vf, smem_addr(vs + r * HD + swz_u(r, d)));
                mma16816_2(acc[n], vf, pf[k][0], pf[k][1]);
            }
        }
    }
    cp_async_wait<0>();

    float inv[2] = {0.0f, 0.0f};
    if (live) {
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            float l = sum[h];
#pragma unroll
            for (int o = 4; o <= 16; o <<= 1) l += __shfl_xor_sync(0xffffffffu, l, o);
            inv[h] = (l > 0.0f) ? (1.0f / l) : 0.0f;
        }
    }

    if constexpr (GATE) {
        if (a.q8_out != nullptr) {
            __syncthreads();
            float* wbuf = s.epilogue_buf + warp * (2 * HD);
#pragma unroll
            for (int hp = 0; hp < UHEADS; hp += 2) {
#pragma unroll
                for (int n = 0; n < 16; ++n) {
#pragma unroll
                    for (int j = 0; j < 4; ++j) {
                        const int lh = 2 * lid + (j & 1);
                        if (lh == hp || lh == hp + 1) {
                            const int d = n * 16 + gid + (j >> 1) * 8;
                            wbuf[(lh - hp) * HD + d] = live ? (acc[n][j] * inv[j & 1]) : 0.0f;
                        }
                    }
                }
                __syncwarp();
                if (qi < n_q) {
#pragma unroll
                    for (int dh = 0; dh < 2; ++dh) {
                        const int h = kvh * UHEADS + hp + dh;
                        const size_t base_out = (static_cast<size_t>(qi) * n_head + h) * HD;
                        const size_t base_qg = (static_cast<size_t>(qi) * n_head + h) * (2 * HD) + HD;
                        QB* row_q = a.q8_out + (base_out >> 5);
#pragma unroll
                        for (int blk = 0; blk < HD / 32; ++blk) {
                            const int d = blk * 32 + lane;
                            const float gv = gate_fast(wbuf[dh * HD + d], load_qg1(a.qg, base_qg + d, a.qg_bf16));
                            if (a.out) a.out[base_out + d] = gv;
                            q8_put_warp(row_q, d, gv);
                        }
                    }
                }
                __syncwarp();
            }
            return;
        }
    }

    if (qi >= n_q) return;
#pragma unroll
    for (int n = 0; n < 16; ++n) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const float x = live ? (acc[n][j] * inv[j & 1]) : 0.0f;
            const float y = __shfl_xor_sync(0xffffffffu, x, 4);
            if (!(gid & 1)) {
                const int h = kvh * UHEADS + lid * 2 + (j & 1);
                const int d = n * 16 + gid + (j >> 1) * 8;
                const size_t at = (static_cast<size_t>(qi) * n_head + h) * HD + d;
                float vx = x, vy = y;
                if constexpr (GATE) {
                    const size_t gat = (static_cast<size_t>(qi) * n_head + h) * (2 * HD) + HD + d;
                    const float2 g = load_qg2(a.qg, gat, a.qg_bf16);
                    vx = gate_fast(x, g.x);
                    vy = gate_fast(y, g.y);
                }
                if (a.out) *reinterpret_cast<float2*>(a.out + at) = make_float2(vx, vy);
            }
        }
    }
#endif
}

// ---- Dynamic shared memory opt-in helpers ----

template <typename Fn>
bool opt_in_smem_once(int dev, std::atomic<bool> (&done)[64], Fn kernel, size_t bytes, bool prefer_smem = true) {
    if (done[dev].load(std::memory_order_acquire)) return true;
    // Blackwell sm_120 reserves 1 KiB SMEM/CTA: opt in whenever dynamic SMEM exceeds 32 KiB.
    if (bytes > 32 * 1024) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    if (prefer_smem) {
        cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
        cudaGetLastError();
    }
    done[dev].store(true, std::memory_order_release);
    return true;
}

template <typename Fn>
bool opt_in_smem_grow(int dev, std::atomic<size_t> (&cap_set)[64], Fn kernel, size_t bytes) {
    if (bytes <= 32 * 1024) return true;
    if (bytes <= cap_set[dev].load(std::memory_order_acquire)) return true;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    if (bytes <= cap_set[dev].load(std::memory_order_relaxed)) return true;
    if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int) bytes) != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    cap_set[dev].store(bytes, std::memory_order_release);
    return true;
}

// ---- Launchers ----

template <int KIND, int G_MAX, bool GATE, bool DENSE, bool TWO_SEG = false>
bool launch_prompt_warp(PromptV3Args a, int rows, int dev, cudaStream_t st) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(Smem3<KIND, G_MAX>);
    if (!opt_in_smem_once(dev, done, prompt_attn_warp_kernel<KIND, G_MAX, GATE, DENSE, TWO_SEG>, bytes)) return false;
    const size_t hq = (size_t) a.n_head * HD;
    for (int q0 = 0; q0 < rows; q0 += 65535) {
        const int nb = std::min(rows - q0, 65535);
        PromptV3Args sub = a;
        sub.q = a.q + (size_t) q0 * hq;
        if (a.out) sub.out = a.out + (size_t) q0 * hq;
        if (a.qg) sub.qg = qg_ptr_offset(a.qg, (size_t) q0 * (2 * hq), a.qg_bf16);
        if (a.q8_out) sub.q8_out = a.q8_out + (size_t) q0 * (hq / 32);
        if (!DENSE) {
            sub.sel_ids = a.sel_ids + (size_t) q0 * a.sel_cap;
            sub.sel_count = a.sel_count + q0;
        } else {
            sub.pos0 = a.pos0 + q0;
        }
        prompt_attn_warp_kernel<KIND, G_MAX, GATE, DENSE, TWO_SEG>
            <<<dim3((unsigned) nb, (unsigned) a.n_kv), THREADS, bytes, st>>>(sub);
    }
    checked_launch("prompt_attn_warp_kernel");
    return true;
}

template <int KIND, bool GATE>
bool launch_prompt_union_typed(PromptV3Args a, int rows, void* scratch, size_t scratch_bytes, int dev, cudaStream_t st) {
    static std::atomic<bool> done_u[64];
    static std::atomic<bool> done_w[64];
    constexpr size_t u_bytes = sizeof(UnionSmem<KIND>);
    constexpr size_t w_bytes = sizeof(Smem3<KIND, 8>);
    if (!opt_in_smem_once(dev, done_u, q4_qsa_prompt_union_kernel<KIND, GATE>, u_bytes)) return false;
    if (!opt_in_smem_once(dev, done_w, prompt_attn_warp_kernel<KIND, 8, GATE, false>, w_bytes)) return false;

    const uintptr_t raw_addr = reinterpret_cast<uintptr_t>(scratch);
    const uintptr_t aligned_addr = (raw_addr + 255u) & ~uintptr_t(255u);
    const size_t pad = static_cast<size_t>(aligned_addr - raw_addr);
    if (scratch_bytes < pad + sizeof(UnionTile)) return false;
    UnionTile* tiles = reinterpret_cast<UnionTile*>(aligned_addr);
    const int max_groups = static_cast<int>(std::min<size_t>((scratch_bytes - pad) / sizeof(UnionTile), 8191u));
    if (max_groups < 1) return false;
    const int max_chunk_rows = max_groups * UQ;
    const int limit = qsa_union_cap_limit();
    const size_t hq = static_cast<size_t>(a.n_head) * HD;

    for (int q0 = 0; q0 < rows; q0 += max_chunk_rows) {
        const int nb = std::min(rows - q0, max_chunk_rows);
        const int groups = (nb + UQ - 1) / UQ;
        PromptV3Args sub = a;
        sub.q = a.q + static_cast<size_t>(q0) * hq;
        if (a.out) sub.out = a.out + static_cast<size_t>(q0) * hq;
        if (a.qg) sub.qg = qg_ptr_offset(a.qg, static_cast<size_t>(q0) * (2 * hq), a.qg_bf16);
        if (a.q8_out) sub.q8_out = a.q8_out + static_cast<size_t>(q0) * (hq / 32);
        sub.sel_ids = a.sel_ids + static_cast<size_t>(q0) * a.sel_cap;
        sub.sel_count = a.sel_count + q0;
        sub.union_tiles = tiles;

        q4_qsa_union_build_kernel<<<static_cast<unsigned>(groups), 256, 0, st>>>(
            sub.sel_ids, sub.sel_count, nb, sub.sel_cap, limit, tiles);
        q4_qsa_prompt_union_kernel<KIND, GATE><<<dim3(static_cast<unsigned>(groups), static_cast<unsigned>(sub.n_kv)),
                                                 256, u_bytes, st>>>(sub, tiles, nb);
        // Overflow tiles (tile.count == UFALLBACK) fall back seamlessly to prompt_attn_warp_kernel.
        prompt_attn_warp_kernel<KIND, 8, GATE, false>
            <<<dim3(static_cast<unsigned>(nb), static_cast<unsigned>(sub.n_kv)), THREADS, w_bytes, st>>>(sub);
    }
    checked_launch("q4_qsa_prompt_union");
    return true;
}

template <int KIND>
bool dispatch_prompt_union(PromptV3Args a, int rows, void* scratch, size_t scratch_bytes, int dev, cudaStream_t st) {
    const bool gate = (a.qg != nullptr);
    return gate ? launch_prompt_union_typed<KIND, true>(a, rows, scratch, scratch_bytes, dev, st)
                : launch_prompt_union_typed<KIND, false>(a, rows, scratch, scratch_bytes, dev, st);
}

template <int KIND, bool DENSE, bool TWO_SEG = false>
bool dispatch_prompt_warp(PromptV3Args a, int rows, int dev, cudaStream_t st) {
    const bool gate = (a.qg != nullptr);
    if (a.G <= 8) {
        return gate ? launch_prompt_warp<KIND, 8, true, DENSE, TWO_SEG>(a, rows, dev, st)
                    : launch_prompt_warp<KIND, 8, false, DENSE, TWO_SEG>(a, rows, dev, st);
    }
    return gate ? launch_prompt_warp<KIND, 16, true, DENSE, TWO_SEG>(a, rows, dev, st)
                : launch_prompt_warp<KIND, 16, false, DENSE, TWO_SEG>(a, rows, dev, st);
}

template <bool GATE, bool HAS_PFX = false>
bool launch_prompt_pair_nvfp4(PromptV3Args a, int rows, int dev, cudaStream_t st) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(Smem3PairNvfp4);
    if (!opt_in_smem_once(dev, done, prompt_attn_pair_nvfp4_kernel<GATE, HAS_PFX>, bytes)) return false;
    const size_t hq = (size_t) a.n_head * HD;
    // Keep chunk size even so only the very last chunk can have an odd tail row.
    constexpr int kMaxChunkRows = 65535 * 2;
    for (int q0 = 0; q0 < rows; q0 += kMaxChunkRows) {
        const int nb = std::min(rows - q0, kMaxChunkRows);
        const int pairs = (nb + 1) >> 1;
        PromptV3Args sub = a;
        sub.q = a.q + (size_t) q0 * hq;
        if (a.out) sub.out = a.out + (size_t) q0 * hq;
        if (a.qg) sub.qg = qg_ptr_offset(a.qg, (size_t) q0 * (2 * hq), a.qg_bf16);
        if (a.q8_out) sub.q8_out = a.q8_out + (size_t) q0 * (hq / 32);
        sub.sel_ids = a.sel_ids + (size_t) q0 * a.sel_cap;
        sub.sel_count = a.sel_count + q0;
        sub.rows = nb;
        sub.q8p_row_off = a.q8p_row_off + q0;
        prompt_attn_pair_nvfp4_kernel<GATE, HAS_PFX>
            <<<dim3((unsigned) pairs, (unsigned) a.n_kv), THREADS, bytes, st>>>(sub);
    }
    checked_launch("prompt_attn_pair_nvfp4_kernel");
    return true;
}

bool dispatch_prompt_pair_nvfp4(PromptV3Args a, int rows, bool has_pfx, int dev, cudaStream_t st) {
    if (has_pfx) {
        return (a.qg != nullptr) ? launch_prompt_pair_nvfp4<true, true>(a, rows, dev, st)
                                 : launch_prompt_pair_nvfp4<false, true>(a, rows, dev, st);
    }
    return (a.qg != nullptr) ? launch_prompt_pair_nvfp4<true, false>(a, rows, dev, st)
                             : launch_prompt_pair_nvfp4<false, false>(a, rows, dev, st);
}

template <bool GATE, bool HAS_PFX = false>
bool launch_prompt_pair_q8(PromptV3Args a, int rows, int dev, cudaStream_t st) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(Smem3PairQ8);
    if (!opt_in_smem_once(dev, done, prompt_attn_pair_q8_kernel<GATE, HAS_PFX>, bytes)) return false;
    const size_t hq = (size_t) a.n_head * HD;
    // Keep chunk size even so only the very last chunk can have an odd tail row.
    constexpr int kMaxChunkRows = 65535 * 2;
    for (int q0 = 0; q0 < rows; q0 += kMaxChunkRows) {
        const int nb = std::min(rows - q0, kMaxChunkRows);
        const int pairs = (nb + 1) >> 1;
        PromptV3Args sub = a;
        sub.q = a.q + (size_t) q0 * hq;
        if (a.out) sub.out = a.out + (size_t) q0 * hq;
        if (a.qg) sub.qg = qg_ptr_offset(a.qg, (size_t) q0 * (2 * hq), a.qg_bf16);
        if (a.q8_out) sub.q8_out = a.q8_out + (size_t) q0 * (hq / 32);
        sub.sel_ids = a.sel_ids + (size_t) q0 * a.sel_cap;
        sub.sel_count = a.sel_count + q0;
        sub.rows = nb;
        sub.q8p_row_off = a.q8p_row_off + q0;
        prompt_attn_pair_q8_kernel<GATE, HAS_PFX>
            <<<dim3((unsigned) pairs, (unsigned) a.n_kv), THREADS, bytes, st>>>(sub);
    }
    checked_launch("prompt_attn_pair_q8_kernel");
    return true;
}

bool dispatch_prompt_pair_q8(PromptV3Args a, int rows, bool has_pfx, int dev, cudaStream_t st) {
    if (has_pfx) {
        return (a.qg != nullptr) ? launch_prompt_pair_q8<true, true>(a, rows, dev, st)
                                 : launch_prompt_pair_q8<false, true>(a, rows, dev, st);
    }
    return (a.qg != nullptr) ? launch_prompt_pair_q8<true, false>(a, rows, dev, st)
                             : launch_prompt_pair_q8<false, false>(a, rows, dev, st);
}

template <int KV_MODE>
std::atomic<bool> g_verify_attn_one_done[64]{};
template <int KV_MODE>
std::atomic<bool> g_verify_attn_wide_done[64]{};

template <int KV_MODE>
bool launch_verify_attn(DecV3Args a, int rows, int dev, cudaStream_t st) {
    const int n_spans = (a.sel_cap + VSPAN - 1) / VSPAN;
    if (n_spans <= 0) return false;
    a.n_chunks = n_spans;
    a.n_rows = rows;
    a.stride = (long long) n_spans * a.n_head * (HD + 2);
    const dim3 grid((unsigned) n_spans, (unsigned) a.n_kv, (unsigned) rows);

    if (rows == 1) {
        constexpr int STG_ONE = (KV_MODE == 0) ? 2 : 4;
        constexpr int NW_ONE = 8;
        constexpr size_t bytes = sizeof(VSmem<KV_MODE, STG_ONE>);
        if (!opt_in_smem_once(dev, g_verify_attn_one_done<KV_MODE>, verify_attn_kernel<KV_MODE, 1, NW_ONE, STG_ONE>, bytes))
            return false;
        launch_pdl(verify_attn_kernel<KV_MODE, 1, NW_ONE, STG_ONE>, grid, dim3(32 * NW_ONE), bytes, st, a);
    } else {
        constexpr int RP_WIDE = 2;
        constexpr int NW_WIDE = 4;
        constexpr int STG_WIDE = 1;
        constexpr size_t bytes = sizeof(VSmem<KV_MODE, STG_WIDE>);
        if (!opt_in_smem_once(dev, g_verify_attn_wide_done<KV_MODE>, verify_attn_kernel<KV_MODE, RP_WIDE, NW_WIDE, STG_WIDE>, bytes))
            return false;
        launch_pdl(verify_attn_kernel<KV_MODE, RP_WIDE, NW_WIDE, STG_WIDE>, grid, dim3(32 * NW_WIDE), bytes, st, a);
    }

    const size_t mbytes = (size_t) 2 * (size_t) n_spans * sizeof(float);
    static std::atomic<size_t> mcap[64];
    if (!opt_in_smem_grow(dev, mcap, qsa_merge_v2_kernel<true>, mbytes)) return false;
    launch_pdl(qsa_merge_v2_kernel<true>, dim3((unsigned) a.n_head, (unsigned) rows), dim3(DEC_THREADS), mbytes, st, a,
               VSPAN);
    checked_launch("verify_attn");
    return true;
}

template <int KV_MODE, int G_MAX>
bool launch_chunk_v2(DecV3Args a, int rows, int dev, cudaStream_t st) {
    const int n_chunks = (a.sel_cap + DEC_CHUNK - 1) / DEC_CHUNK;
    if (n_chunks <= 0) return false;
    a.n_chunks = n_chunks;
    a.n_rows = rows;
    a.stride = (long long) n_chunks * a.n_head * (HD + 2);
    constexpr size_t bytes = sizeof(ChunkSmem<KV_MODE, G_MAX>);
    static std::atomic<bool> done[64];
    if (!opt_in_smem_once(dev, done, attn_chunk_v2_kernel<KV_MODE, G_MAX>, bytes)) return false;
    const dim3 grid((unsigned) n_chunks, (unsigned) a.n_kv, (unsigned) rows);
    launch_pdl(attn_chunk_v2_kernel<KV_MODE, G_MAX>, grid, dim3(DEC_THREADS), bytes, st, a);

    const size_t mbytes = (size_t) 2 * (size_t) n_chunks * sizeof(float);
    static std::atomic<size_t> mcap[64];
    if (!opt_in_smem_grow(dev, mcap, qsa_merge_v2_kernel<false>, mbytes)) return false;
    launch_pdl(qsa_merge_v2_kernel<false>, dim3((unsigned) a.n_head, (unsigned) rows), dim3(DEC_THREADS), mbytes, st, a,
               DEC_CHUNK);
    checked_launch("attn_chunk_v2");
    return true;
}

}  // namespace

bool q4_qsa_v3_enabled() { return qsa_v3_mode() > 0; }

void q4_qsa_v3_warmup(int dev) {
    if (dev < 0) {
        if (cudaGetDevice(&dev) != cudaSuccess) {
            (void) cudaGetLastError();
            return;
        }
    }
    if (dev < 0 || dev >= 64) return;
    int prev = dev;
    bool restore = false;
    if (cudaGetDevice(&prev) == cudaSuccess && prev != dev) {
        if (cudaSetDevice(dev) == cudaSuccess) restore = true;
    }
    int dchk = dev;
    if (device_is_sm80(dchk)) {
        (void) opt_in_smem_once(dev, g_verify_attn_one_done<0>, verify_attn_kernel<0, 1, 8, 2>, sizeof(VSmem<0, 2>));
        (void) opt_in_smem_once(dev, g_verify_attn_one_done<1>, verify_attn_kernel<1, 1, 8, 4>, sizeof(VSmem<1, 4>));
        (void) opt_in_smem_once(dev, g_verify_attn_one_done<2>, verify_attn_kernel<2, 1, 8, 4>, sizeof(VSmem<2, 4>));
        (void) opt_in_smem_once(dev, g_verify_attn_wide_done<0>, verify_attn_kernel<0, 2, 4, 1>, sizeof(VSmem<0, 1>));
        (void) opt_in_smem_once(dev, g_verify_attn_wide_done<1>, verify_attn_kernel<1, 2, 4, 1>, sizeof(VSmem<1, 1>));
        (void) opt_in_smem_once(dev, g_verify_attn_wide_done<2>, verify_attn_kernel<2, 2, 4, 1>, sizeof(VSmem<2, 1>));
    }
    if (restore) (void) cudaSetDevice(prev);
}

void q4_qsa_v3_override(int mode) { g_qsa_v3_override.store(mode, std::memory_order_relaxed); }

bool q4_qsa_pair_nvfp4_enabled() noexcept { return qsa_pair_nvfp4_enabled(); }

void q4_qsa_pair_nvfp4_override(int mode) noexcept {
    g_qsa_pair_nvfp4_override.store(mode, std::memory_order_relaxed);
}

bool q4_qsa_pair_q8_enabled() noexcept { return qsa_pair_q8_enabled(); }

void q4_qsa_pair_q8_override(int mode) noexcept {
    g_qsa_pair_q8_override.store(mode, std::memory_order_relaxed);
}

bool q4_qsa_union_enabled() noexcept { return qsa_union_mode() > 0; }

void q4_qsa_union_override(int mode) noexcept { g_qsa_union_override.store(mode, std::memory_order_relaxed); }

int q4_qsa_union_cap() noexcept { return qsa_union_cap_limit(); }

void q4_qsa_union_set_cap(int cap) noexcept {
    if (cap <= 0) g_qsa_union_cap_override.store(0, std::memory_order_relaxed);
    else g_qsa_union_cap_override.store(std::min(cap, ULIMIT_MAX), std::memory_order_relaxed);
}

bool q4_qsa_attend_v3(const float* q, const uint16_t* keys, const uint16_t* vals, Kvq8 kq8, Kvq8 vq8,
                      const uint8_t* k_nvfp4, const uint8_t* v_nvfp4,
                      const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                      float* out, float* part_buf, size_t part_floats,
                      int dim, int n_head, int n_kv, int rows, float scale, int ring, void* stream,
                      const float* qg, void* q8_out, int kv_len_hint
#if defined(STRATA_POLY_HAS_KV_COW)
                      , const QsaKv2Seg* pfx
#endif
                      , bool sel_sorted,
                      void* q8p_act, int64_t q8p_total_rows, int q8p_row_off,
                      bool qg_bf16) {
    const int mode = qsa_v3_mode();
    if (mode <= 0 || rows <= 0) return false;
    int dev = 0;
    if (!device_is_sm80(dev)) return false;
    if (dim != HD || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (G < 1 || G > 16) return false;
    if (!q || !a16(q) || !sel_ids || !sel_count || sel_cap <= 0) return false;
    if (out && !a16(out)) return false;
    if (qg && !a16(qg)) return false;
    if (q8_out && !qg) return false;

    int kv_mode = -1;
    size_t q8_cs = 0, q8_ss = 0;
    if (k_nvfp4 && v_nvfp4) {
        if (!a16(k_nvfp4) || !a16(v_nvfp4)) return false;
        kv_mode = KV3_NVFP4;
    } else if (kq8.codes && vq8.codes) {
        if (!kq8.scales || !vq8.scales || kq8.rs != vq8.rs) return false;
        q8_cs = kq8.rs ? kq8.rs : (size_t) n_kv * HD;
        q8_ss = q8_cs >> 5;
        if ((q8_cs & 31u) != 0 || (q8_ss & 7u) != 0) return false;
        if (!a16(kq8.codes) || !a16(vq8.codes) || !a16(kq8.scales) || !a16(vq8.scales)) return false;
        kv_mode = KV3_Q8;
    } else if (keys && vals) {
        if (!a16(keys) || !a16(vals)) return false;
        kv_mode = KV3_FP16;
    } else {
        return false;
    }

    bool has_pfx = false;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (pfx && pfx->pfx_len > 0) {
        if (ring != 0 || kv_mode == KV3_FP16) return false;
        if (kv_mode == KV3_Q8) {
            if (!pfx->k.codes || !pfx->k.scales || !pfx->v.codes || !pfx->v.scales) return false;
            if (!a16(pfx->k.codes) || !a16(pfx->k.scales) || !a16(pfx->v.codes) || !a16(pfx->v.scales)) return false;
        } else {
            if (!pfx->k_nvfp4 || !pfx->v_nvfp4) return false;
            if (!a16(pfx->k_nvfp4) || !a16(pfx->v_nvfp4)) return false;
        }
        has_pfx = true;
    }
#endif

    const cudaStream_t st = cs(stream);

    if (q8p_act != nullptr) {
        if (!qg || q8_out != nullptr || !sel_sorted || G != 8 || rows < 2) return false;
        if (!a16(q8p_act) || q8p_total_rows <= 0 || q8p_row_off < 0 || q8p_row_off > q8p_total_rows - rows)
            return false;
        const bool pair_ok =
            (kv_mode == KV3_NVFP4 && qsa_pair_nvfp4_enabled()) ||
            (kv_mode == KV3_Q8 && qsa_pair_q8_enabled()) ||
            (kv_mode == KV3_FP16 && rows >= 32 && q4_qsa_pair_fp16_f16pv_enabled());
        if (!pair_ok) return false;
    }

    // Small batch / decode / speculative verify (rows <= 16): split-K TC verify_attn (G==8) or attn_chunk_v2.
    // Neither single-segment decode kernel supports 2-seg CoW prefix routing; fail closed so the caller
    // uses the split-K 2-seg decode kernel (high SM occupancy) instead of 2-CTA prompt_attn_warp_kernel.
    if (q8p_act == nullptr && rows <= 16 && part_buf != nullptr) {
        if (has_pfx) return false;
        DecV3Args da{};
        da.q = q;
        da.k_f16 = keys;
        da.v_f16 = vals;
        da.k_q8 = kq8.codes;
        da.k_sc = kq8.scales;
        da.v_q8 = vq8.codes;
        da.v_sc = vq8.scales;
        da.q8_cs = q8_cs;
        da.q8_ss = q8_ss;
        da.k_nv4 = k_nvfp4;
        da.v_nv4 = v_nvfp4;
        da.sel_ids = sel_ids;
        da.sel_count = sel_count;
        da.sel_cap = sel_cap;
        da.n_head = n_head;
        da.n_kv = n_kv;
        da.G = G;
        da.ring = ring;
        da.scale = scale;
        da.scratch = part_buf;
        da.out = out;
        da.qg = qg;
        da.q8_out = reinterpret_cast<QB*>(q8_out);
        da.qg_bf16 = qg_bf16;

        // Prefer TC verify_attn for G == 8 unless STRATA_QSA_V3=2 forces attn_chunk_v2.
        if (G == 8 && mode != 2) {
            const int n_spans = (sel_cap + VSPAN - 1) / VSPAN;
            const size_t need = (size_t) rows * (size_t) n_spans * (size_t) n_head * (size_t) (HD + 2);
            if (part_floats >= need) {
                if (kv_mode == KV3_FP16 && launch_verify_attn<0>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_Q8 && launch_verify_attn<1>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_NVFP4 && launch_verify_attn<2>(da, rows, dev, st)) return true;
            }
        }

        // General split-K attn_chunk_v2 (G != 8 or STRATA_QSA_V3=2).
        const int n_chunks = (sel_cap + DEC_CHUNK - 1) / DEC_CHUNK;
        const size_t need = (size_t) rows * (size_t) n_chunks * (size_t) n_head * (size_t) (HD + 2);
        if (part_floats >= need) {
            if (G <= 8) {
                if (kv_mode == KV3_FP16 && launch_chunk_v2<0, 8>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_Q8 && launch_chunk_v2<1, 8>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_NVFP4 && launch_chunk_v2<2, 8>(da, rows, dev, st)) return true;
            } else {
                if (kv_mode == KV3_FP16 && launch_chunk_v2<0, 16>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_Q8 && launch_chunk_v2<1, 16>(da, rows, dev, st)) return true;
                if (kv_mode == KV3_NVFP4 && launch_chunk_v2<2, 16>(da, rows, dev, st)) return true;
            }
        }
    }

    // Prompt (rows > 16) or scratch-free fallback: warp-specialized TC prompt_attn_warp_kernel.
    PromptV3Args pa{};
    pa.q = q;
    pa.k_f16 = keys;
    pa.v_f16 = vals;
    pa.k_q8 = kq8.codes;
    pa.k_sc = kq8.scales;
    pa.v_q8 = vq8.codes;
    pa.v_sc = vq8.scales;
    pa.q8_cs = q8_cs;
    pa.q8_ss = q8_ss;
    pa.k_nv4 = k_nvfp4;
    pa.v_nv4 = v_nvfp4;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (has_pfx) {
        if (kv_mode == KV3_Q8) {
            pa.pfx_k_q8 = pfx->k.codes;
            pa.pfx_k_sc = pfx->k.scales;
            pa.pfx_v_q8 = pfx->v.codes;
            pa.pfx_v_sc = pfx->v.scales;
        } else {
            pa.pfx_k_nv4 = pfx->k_nvfp4;
            pa.pfx_v_nv4 = pfx->v_nvfp4;
        }
        pa.pfx_len = pfx->pfx_len;
    }
#endif
    pa.sel_ids = sel_ids;
    pa.sel_count = sel_count;
    pa.sel_cap = sel_cap;
    pa.rows = rows;
    pa.n_head = n_head;
    pa.n_kv = n_kv;
    pa.G = G;
    pa.ring = ring;
    pa.scale_log2 = scale * 1.4426950408889634f;
    pa.out = out;
    pa.qg = qg;
    pa.q8_out = reinterpret_cast<QB*>(q8_out);
    pa.qg_bf16 = qg_bf16;
    pa.union_tiles = nullptr;
    if (q8p_act != nullptr) {
        const int64_t cols = static_cast<int64_t>(n_head) * HD;
        pa.q8p_codes = static_cast<int8_t*>(q8p_act);
        pa.q8p_scales = q8p_fuse::act_scales(q8p_act, q8p_total_rows, cols);
        pa.q8p_sc_ld = q8p_fuse::act_scale_ld(q8p_total_rows);
        pa.q8p_row_off = q8p_row_off;
    }

    // QSA Prompt Block-Union Attention (STRATA_POLY_QSA_UNION, G == 8, ULIMIT=2048, PR #1964):
    // reuses dead `part_buf` (score_) for UnionTile scratch (0 extra VRAM), falling back per tile to
    // prompt_attn_warp_kernel whenever a tile's block union exceeds ULIMIT.
    // Auto default (mode 1) engages for FP16 KV on short-to-medium contexts (kv_len <= 16384) and full chunks
    // (rows >= 128), where adjacent queries share enough selected blocks for unioning to pay off; at 32K-100K+
    // diverse contexts or short multi-turn resume batches, union overflow + fallback costs +25-30% prefill time.
    // Explicit STRATA_POLY_QSA_UNION=1 (mode 2) forces all 3 KV formats and all lengths.
    // Always bypassed when 2-segment KV CoW (`has_pfx`) is active so queries run through
    // prompt_attn_pair_{nvfp4,q8}_kernel<..., true> (or prompt_attn_warp_kernel<..., true> fallback) across any pfx_len boundary.
    const int u_mode = qsa_union_mode();
    const bool pair_fp16_ok = !has_pfx && sel_sorted && kv_mode == KV3_FP16 && G == 8 && rows >= 32 &&
                              q4_qsa_pair_fp16_f16pv_enabled();
    const bool auto_union_ok = (kv_mode == KV3_FP16) && (rows >= 128) && (kv_len_hint == 0 || kv_len_hint <= 16384) &&
                               !pair_fp16_ok;
    const bool use_union = !has_pfx && ((u_mode >= 2) || (u_mode == 1 && auto_union_ok));
    if (q8p_act != nullptr && use_union) return false;
    if (G == UHEADS && use_union && part_buf != nullptr &&
        part_floats * sizeof(float) >= sizeof(UnionTile) + 256u) {
        const size_t scratch_b = part_floats * sizeof(float);
        if (kv_mode == KV3_FP16 && dispatch_prompt_union<KV3_FP16>(pa, rows, part_buf, scratch_b, dev, st)) return true;
        if (kv_mode == KV3_Q8 && dispatch_prompt_union<KV3_Q8>(pa, rows, part_buf, scratch_b, dev, st)) return true;
        if (kv_mode == KV3_NVFP4 && dispatch_prompt_union<KV3_NVFP4>(pa, rows, part_buf, scratch_b, dev, st))
            return true;
    }

    // Opt-in 2-query paired NVFP4 / Q8_0 QSA prompt attention (STRATA_POLY_QSA_PAIR_NVFP4 / STRATA_POLY_QSA_PAIR_Q8):
    // supports both single-segment and 2-segment KV CoW (`has_pfx`) when `sel_ids` is strictly ascending
    // (all q4_qsa_topk / q4_qsa_topk_v2 prompt emitters satisfy this; host-KV translated hk_ids_ passes sel_sorted=false).
    if (!use_union && sel_sorted && kv_mode == KV3_NVFP4 && G == 8 && rows >= 2 && qsa_pair_nvfp4_enabled()) {
        if (rows >= 32 && q4_qsa_pair_nvfp4_f16pv_enabled()) {
            QsaPairNvfp4F16PvArgs f16_args{};
            f16_args.q = pa.q;
            f16_args.k_nv4 = pa.k_nv4;
            f16_args.v_nv4 = pa.v_nv4;
            f16_args.pfx_k_nv4 = pa.pfx_k_nv4;
            f16_args.pfx_v_nv4 = pa.pfx_v_nv4;
            f16_args.pfx_len = pa.pfx_len;
            f16_args.sel_ids = pa.sel_ids;
            f16_args.sel_count = pa.sel_count;
            f16_args.sel_cap = pa.sel_cap;
            f16_args.rows = rows;
            f16_args.n_head = pa.n_head;
            f16_args.n_kv = pa.n_kv;
            f16_args.ring = pa.ring;
            f16_args.scale_log2 = pa.scale_log2;
            f16_args.out = pa.out;
            f16_args.qg = pa.qg;
            f16_args.q8_out = pa.q8_out;
            f16_args.q8p_codes = pa.q8p_codes;
            f16_args.q8p_scales = pa.q8p_scales;
            f16_args.q8p_sc_ld = pa.q8p_sc_ld;
            f16_args.q8p_row_off = pa.q8p_row_off;
            f16_args.qg_bf16 = pa.qg_bf16;
            if (q4_qsa_dispatch_pair_nvfp4_f16pv(f16_args, has_pfx, dev, st)) return true;
        }
        if (dispatch_prompt_pair_nvfp4(pa, rows, has_pfx, dev, st)) return true;
    }
    if (!use_union && sel_sorted && kv_mode == KV3_Q8 && G == 8 && rows >= 2 && qsa_pair_q8_enabled()) {
        if (rows >= 32 && q4_qsa_pair_q8_f16pv_enabled()) {
            QsaPairQ8F16PvArgs f16_args{};
            f16_args.q = pa.q;
            f16_args.k_qs = pa.k_q8;
            f16_args.k_sc = pa.k_sc;
            f16_args.v_qs = pa.v_q8;
            f16_args.v_sc = pa.v_sc;
            f16_args.q8_cs = pa.q8_cs;
            f16_args.q8_ss = pa.q8_ss;
            f16_args.pfx_k_qs = pa.pfx_k_q8;
            f16_args.pfx_k_sc = pa.pfx_k_sc;
            f16_args.pfx_v_qs = pa.pfx_v_q8;
            f16_args.pfx_v_sc = pa.pfx_v_sc;
            f16_args.pfx_len = pa.pfx_len;
            f16_args.sel_ids = pa.sel_ids;
            f16_args.sel_count = pa.sel_count;
            f16_args.sel_cap = pa.sel_cap;
            f16_args.rows = rows;
            f16_args.n_head = pa.n_head;
            f16_args.n_kv = pa.n_kv;
            f16_args.ring = pa.ring;
            f16_args.scale_log2 = pa.scale_log2;
            f16_args.out = pa.out;
            f16_args.qg = pa.qg;
            f16_args.q8_out = pa.q8_out;
            f16_args.q8p_codes = pa.q8p_codes;
            f16_args.q8p_scales = pa.q8p_scales;
            f16_args.q8p_sc_ld = pa.q8p_sc_ld;
            f16_args.q8p_row_off = pa.q8p_row_off;
            f16_args.qg_bf16 = pa.qg_bf16;
            if (q4_qsa_dispatch_pair_q8_f16pv(f16_args, has_pfx, dev, st)) return true;
        }
        if (dispatch_prompt_pair_q8(pa, rows, has_pfx, dev, st)) return true;
    }
    if (!use_union && pair_fp16_ok) {
        QsaPairFp16F16PvArgs f16_args{};
        f16_args.q = pa.q;
        f16_args.k_f16 = pa.k_f16;
        f16_args.v_f16 = pa.v_f16;
        f16_args.sel_ids = pa.sel_ids;
        f16_args.sel_count = pa.sel_count;
        f16_args.sel_cap = pa.sel_cap;
        f16_args.rows = rows;
        f16_args.n_head = pa.n_head;
        f16_args.n_kv = pa.n_kv;
        f16_args.ring = pa.ring;
        f16_args.scale_log2 = pa.scale_log2;
        f16_args.out = pa.out;
        f16_args.qg = pa.qg;
        f16_args.q8_out = pa.q8_out;
        f16_args.q8p_codes = pa.q8p_codes;
        f16_args.q8p_scales = pa.q8p_scales;
        f16_args.q8p_sc_ld = pa.q8p_sc_ld;
        f16_args.q8p_row_off = pa.q8p_row_off;
        f16_args.qg_bf16 = pa.qg_bf16;
        if (q4_qsa_dispatch_pair_fp16_f16pv(f16_args, dev, st)) return true;
    }
    if (q8p_act != nullptr) return false;

    if (has_pfx) {
        if (kv_mode == KV3_Q8) return dispatch_prompt_warp<KV3_Q8, false, true>(pa, rows, dev, st);
        if (kv_mode == KV3_NVFP4) return dispatch_prompt_warp<KV3_NVFP4, false, true>(pa, rows, dev, st);
        return false;
    }

    if (kv_mode == KV3_FP16) return dispatch_prompt_warp<KV3_FP16, false, false>(pa, rows, dev, st);
    if (kv_mode == KV3_Q8) return dispatch_prompt_warp<KV3_Q8, false, false>(pa, rows, dev, st);
    return dispatch_prompt_warp<KV3_NVFP4, false, false>(pa, rows, dev, st);
}

bool q4_fattn_nvfp4_v3(const float* q, const uint8_t* k_nvfp4, const uint8_t* v_nvfp4, int64_t pos, int n,
                       float* out, int dim, int n_head, int n_kv, float scale, void* stream,
                       const float* qg, void* q8_out
#if defined(STRATA_POLY_HAS_KV_COW)
                       , const QsaKv2Seg* pfx
#endif
                       ) {
    if (!q4_qsa_v3_enabled() || n <= 0) return false;
    int dev = 0;
    if (!device_is_sm80(dev)) return false;
    if (dim != HD || n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    if (G < 1 || G > 16) return false;
    if (!q || !a16(q) || !k_nvfp4 || !v_nvfp4 || !a16(k_nvfp4) || !a16(v_nvfp4)) return false;
    if (out && !a16(out)) return false;
    if (qg && !a16(qg)) return false;
    if (q8_out && !qg) return false;
    if (pos < 0) return false;
    bool has_pfx = false;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (pfx && pfx->pfx_len > 0) {
        if (!pfx->k_nvfp4 || !pfx->v_nvfp4 || !a16(pfx->k_nvfp4) || !a16(pfx->v_nvfp4)) return false;
        has_pfx = true;
    }
#endif

    PromptV3Args pa{};
    pa.q = q;
    pa.k_nv4 = k_nvfp4;
    pa.v_nv4 = v_nvfp4;
#if defined(STRATA_POLY_HAS_KV_COW)
    if (has_pfx) {
        pa.pfx_k_nv4 = pfx->k_nvfp4;
        pa.pfx_v_nv4 = pfx->v_nvfp4;
        pa.pfx_len = pfx->pfx_len;
    }
#endif
    pa.pos0 = pos;
    pa.n_head = n_head;
    pa.n_kv = n_kv;
    pa.G = G;
    pa.ring = 0;
    pa.scale_log2 = scale * 1.4426950408889634f;
    pa.out = out;
    pa.qg = qg;
    pa.q8_out = reinterpret_cast<QB*>(q8_out);
    pa.qg_bf16 = false;

    if (has_pfx) return dispatch_prompt_warp<KV3_NVFP4, true, true>(pa, n, dev, cs(stream));
    return dispatch_prompt_warp<KV3_NVFP4, true, false>(pa, n, dev, cs(stream));
}

// ============================================================================
// 4. Multi-Segment Single-Launch Concurrent Batch Windows (QsaSegSlot, ALL 4 KV formats)
// ============================================================================

namespace {

std::atomic<int> g_multi_seg_override{-1};

struct SegDecArgs {
    const float* q;
    const QsaSegSlot* slots;
    QsaSegRowMap row_map;
    const QsaSegRowMap* d_row_map;
    int row_off;
    const long long* at;
    const int32_t* sel_ids;
    const int32_t* sel_count;
    size_t q8_cs;
    size_t q8_ss;
    int sel_cap;
    int n_head;
    int n_kv;
    int G;
    int n_chunks;
    int n_rows;
    long long stride;
    float scale;
    float* scratch;
    float* out;
    const float* qg;
    QB* q8_out;
};

template <int KV_MODE, int G_MAX, bool SPARSE, bool TWO_SEG>
__global__ void __launch_bounds__(DEC_THREADS, (KV_MODE != 0 && G_MAX <= 8) ? 2 : 1)
attn_chunk_v2_seg_kernel(SegDecArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    ChunkSmem<KV_MODE, G_MAX>& sm = *reinterpret_cast<ChunkSmem<KV_MODE, G_MAX>*>(smem_raw);
    pdl_trigger();
    pdl_wait();
    const int chunk = (int) blockIdx.x, kvh = (int) blockIdx.y, qi = (int) blockIdx.z;
    const int G = a.G;
    const int n_kv = a.n_kv;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5;
    const int c0 = chunk * DEC_CHUNK;

    const int n_ids = SPARSE ? a.sel_count[qi] : (int) (a.at[2 * qi] + 1);
    const int n_here = min(DEC_CHUNK, n_ids - c0);
    if (n_here <= 0) return;

    const uint8_t sid = a.d_row_map ? a.d_row_map->slot[a.row_off + qi] : a.row_map.at(qi);
    const QsaSegSlot* const slp = &a.slots[sid];
    const int32_t* ids = SPARSE ? (a.sel_ids + (size_t) qi * (size_t) a.sel_cap) : nullptr;
    const int cell = (t < n_here) ? (SPARSE ? ((c0 + t < a.sel_cap) ? ids[c0 + t] : -1) : (c0 + t)) : -1;

    const float* q = a.q + ((size_t) qi * (size_t) a.n_head + (size_t) kvh * (size_t) G) * HD;
    float qr[G_MAX][8];
#pragma unroll
    for (int h = 0; h < G_MAX; ++h) {
        if (h < G) {
            const float4 qa = *reinterpret_cast<const float4*>(q + (size_t) h * HD + lane * 8);
            const float4 qb = *reinterpret_cast<const float4*>(q + (size_t) h * HD + lane * 8 + 4);
            qr[h][0] = qa.x; qr[h][1] = qa.y; qr[h][2] = qa.z; qr[h][3] = qa.w;
            qr[h][4] = qb.x; qr[h][5] = qb.y; qr[h][6] = qb.z; qr[h][7] = qb.w;
        } else {
#pragma unroll
            for (int e = 0; e < 8; ++e) qr[h][e] = 0.0f;
        }
    }

    float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * (size_t) a.n_head * HD;
    float* part_l = part_m + (size_t) a.n_chunks * (size_t) a.n_head;
    const int slot = kvh * a.n_chunks + chunk;

    if (t < DEC_CHUNK) sm.row[t] = (t < n_here && cell >= 0) ? (long long) cell : -1LL;
    __syncthreads();

    const void* const k_pri = slp->k_primary;
    const void* const v_pri = slp->v_primary;
    const void* pfx_k_pri = nullptr;
    const void* pfx_v_pri = nullptr;
    long long pfx_len = 0;
    if constexpr (TWO_SEG) {
        pfx_k_pri = slp->pfx_k_primary;
        pfx_v_pri = slp->pfx_v_primary;
        const long long pl = (long long) slp->pfx_len;
        pfx_len = pl > 0 ? pl : 0LL;
    }

    constexpr int ROW = ChunkSmem<KV_MODE, G_MAX>::ROW;
    constexpr int PER = ROW / 16;
    for (int i = t; i < DEC_CHUNK * PER; i += DEC_THREADS) {
        const int c = i / PER, j = i % PER;
        const long long r = sm.row[c];
        if (r < 0) {
            *reinterpret_cast<uint4*>(&sm.v[c][j * 16]) = make_uint4(0, 0, 0, 0);
            continue;
        }
        size_t lr;
        const void* kp_base;
        const void* vp_base;
        if constexpr (TWO_SEG) {
            const bool in_pfx = (r < pfx_len);
            lr = (size_t) (in_pfx ? r : (r - pfx_len));
            kp_base = in_pfx ? pfx_k_pri : k_pri;
            vp_base = in_pfx ? pfx_v_pri : v_pri;
        } else {
            lr = (size_t) r;
            kp_base = k_pri;
            vp_base = v_pri;
        }
        if constexpr (KV_MODE == 0) {
            const size_t off = (lr * (size_t) n_kv + (size_t) kvh) * HD;
            const uint16_t* kf = static_cast<const uint16_t*>(kp_base);
            const uint16_t* vf = static_cast<const uint16_t*>(vp_base);
            cp_async16(&sm.k[c][j * 16], reinterpret_cast<const unsigned char*>(kf + off) + j * 16);
            cp_async16(&sm.v[c][j * 16], reinterpret_cast<const unsigned char*>(vf + off) + j * 16);
        } else if constexpr (KV_MODE == 2 || KV_MODE == 3) {
            const size_t off = (lr * (size_t) n_kv + (size_t) kvh) * NV4_ROWB;
            const uint8_t* kp = static_cast<const uint8_t*>(kp_base);
            const uint8_t* vp = static_cast<const uint8_t*>(vp_base);
            cp_async16(&sm.k[c][j * 16], kp + off + j * 16);
            cp_async16(&sm.v[c][j * 16], vp + off + j * 16);
        } else {
            const size_t off = lr * a.q8_cs + (size_t) kvh * HD;
            const int8_t* kq = static_cast<const int8_t*>(kp_base);
            const int8_t* vq = static_cast<const int8_t*>(vp_base);
            cp_async16(&sm.k[c][j * 16], kq + off + j * 16);
            cp_async16(&sm.v[c][j * 16], vq + off + j * 16);
        }
    }
    if constexpr (KV_MODE == 1) {
        if (t < 2 * DEC_CHUNK) {
            const int c = t & (DEC_CHUNK - 1);
            const long long r = sm.row[c];
            if (r >= 0) {
                size_t lr;
                const uint16_t* sc_base;
                if constexpr (TWO_SEG) {
                    const bool in_pfx = (r < pfx_len);
                    lr = (size_t) (in_pfx ? r : (r - pfx_len));
                    if (t < DEC_CHUNK) sc_base = static_cast<const uint16_t*>(in_pfx ? slp->pfx_k_aux : slp->k_aux);
                    else sc_base = static_cast<const uint16_t*>(in_pfx ? slp->pfx_v_aux : slp->v_aux);
                } else {
                    lr = (size_t) r;
                    sc_base = static_cast<const uint16_t*>((t < DEC_CHUNK) ? slp->k_aux : slp->v_aux);
                }
                const size_t soff = lr * a.q8_ss + (size_t) kvh * NSC_Q8;
                if (t < DEC_CHUNK) cp_async16(&sm.ks[c][0], sc_base + soff);
                else cp_async16(&sm.vs[c][0], sc_base + soff);
            } else if (t >= DEC_CHUNK) {
                *reinterpret_cast<uint4*>(&sm.vs[c][0]) = make_uint4(0, 0, 0, 0);
            }
        }
    }
    cp_async_wait_all();
    __syncthreads();

    constexpr int NC = 2;
#pragma unroll 1
    for (int i = 0; i < DEC_CHUNK / DEC_WARPS; i += NC) {
        int cc[NC];
        bool ok[NC];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            cc[j] = warp + DEC_WARPS * (i + j);
            ok[j] = cc[j] < n_here && sm.row[cc[j]] >= 0;
        }
        float kk[NC][8];
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if (ok[j]) k8_from_chunk<KV_MODE, G_MAX>(sm, cc[j], lane * 8, kk[j]);
            else {
#pragma unroll
                for (int e = 0; e < 8; ++e) kk[j][e] = 0.0f;
            }
        }
        float pp[NC][G_MAX];
#pragma unroll
        for (int h = 0; h < G_MAX; ++h) {
#pragma unroll
            for (int j = 0; j < NC; ++j) {
                pp[j][h] = kk[j][0] * qr[h][0] + kk[j][1] * qr[h][1] + kk[j][2] * qr[h][2] + kk[j][3] * qr[h][3] +
                           kk[j][4] * qr[h][4] + kk[j][5] * qr[h][5] + kk[j][6] * qr[h][6] + kk[j][7] * qr[h][7];
            }
        }
#pragma unroll
        for (int j = 0; j < NC; ++j) {
            if constexpr (G_MAX == 8) {
                const float sj = reduce8(pp[j], lane);
                const int hd = (lane >> 2) & 7;
                if (ok[j]) {
                    if ((lane & 3) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
                } else if (lane < G) {
                    sm.sp[lane][cc[j]] = neg_inf();
                }
            } else {
                const float sj = reduce16(pp[j], lane);
                const int hd = ((lane >> 4) & 1) * 8 + ((lane >> 3) & 1) * 4 + ((lane >> 2) & 1) * 2 +
                               ((lane >> 1) & 1);
                if (ok[j]) {
                    if ((lane & 1) == 0 && hd < G) sm.sp[hd][cc[j]] = sj * a.scale;
                } else if (lane < G) {
                    sm.sp[lane][cc[j]] = neg_inf();
                }
            }
        }
    }
    __syncthreads();

    {
        const float NEG = neg_inf();
        const bool ok0 = lane < n_here && sm.row[lane] >= 0;
        const bool ok1 = lane + 32 < n_here && sm.row[lane + 32] >= 0;
        for (int pass = 0; pass < (G_MAX + DEC_WARPS - 1) / DEC_WARPS; ++pass) {
            const int h = warp + pass * DEC_WARPS;
            if (h >= G) continue;
            const float x0 = ok0 ? sm.sp[h][lane] : NEG;
            const float x1 = ok1 ? sm.sp[h][lane + 32] : NEG;
            const float m = warp_max(fmaxf(x0, x1));
            const float e0 = (ok0 && m > NEG) ? __expf(x0 - m) : 0.0f;
            const float e1 = (ok1 && m > NEG) ? __expf(x1 - m) : 0.0f;
            sm.spt[lane][h] = e0;
            sm.spt[lane + 32][h] = e1;
            const float l = warp_sum(e0 + e1);
            if (lane == 0) {
                part_m[slot * G + h] = m;
                part_l[slot * G + h] = l;
            }
        }
    }
    __syncthreads();

    if (t >= HD / 2) return;
    float acc[G_MAX][2];
#pragma unroll
    for (int i = 0; i < G_MAX; ++i) acc[i][0] = acc[i][1] = 0.0f;
#pragma unroll 8
    for (int c = 0; c < DEC_CHUNK; ++c) {
        float v0, v1;
        if constexpr (KV_MODE == 0) {
            const float2 f = __half22float2(*reinterpret_cast<const __half2*>(&sm.v[c][t * 4]));
            v0 = f.x;
            v1 = f.y;
        } else if constexpr (KV_MODE == 2) {
            const uint32_t h2 = poly_e2m1x2_f16x2(sm.v[c][t]);
            const __half2 s2 = __half2half2(__low2half(poly_ue4m3x2_to_h2(sm.v[c][128 + (t >> 3)])));
            const float2 f = __half22float2(__hmul2(*reinterpret_cast<const __half2*>(&h2), s2));
            v0 = f.x;
            v1 = f.y;
        } else if constexpr (KV_MODE == 3) {
            const int blk = t >> 4;
            const int in_b = (t << 1) & 31;
            const unsigned char* bp = &sm.v[c][blk * 18];
            const uint16_t db = (uint16_t) bp[0] | ((uint16_t) bp[1] << 8);
            const float sc = kv_q8_finite_f32(db);
            const int qoff = 2 + (in_b & 15);
            const uint8_t b0 = bp[qoff];
            const uint8_t b1 = bp[qoff + 1];
            if (in_b < 16) {
                v0 = (float) ((int) (b0 & 0x0Fu) - 8) * sc;
                v1 = (float) ((int) (b1 & 0x0Fu) - 8) * sc;
            } else {
                v0 = (float) ((int) (b0 >> 4) - 8) * sc;
                v1 = (float) ((int) (b1 >> 4) - 8) * sc;
            }
        } else {
            const float sc = kv_q8_finite_f32(sm.vs[c][t >> 4]);
            const uint16_t raw = *reinterpret_cast<const uint16_t*>(&sm.v[c][t * 2]);
            v0 = (float) (int8_t) (raw & 0xff) * sc;
            v1 = (float) (int8_t) (raw >> 8) * sc;
        }
#pragma unroll
        for (int i = 0; i < G_MAX; ++i) {
            if (i < G) {
                const float wi = sm.spt[c][i];
                acc[i][0] = fmaf(wi, v0, acc[i][0]);
                acc[i][1] = fmaf(wi, v1, acc[i][1]);
            }
        }
    }
#pragma unroll
    for (int i = 0; i < G_MAX; ++i) {
        if (i < G) {
            *reinterpret_cast<float2*>(&part_acc[((size_t) slot * G + i) * HD + 2 * t]) =
                make_float2(acc[i][0], acc[i][1]);
        }
    }
#endif
}

template <int KV_MODE, bool SPARSE, int RP, int NW, int STG, bool TWO_SEG>
__global__ void __launch_bounds__(32 * NW)
verify_attn_seg_kernel(SegDecArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    static_assert(NW >= 2 * RP && sizeof(VCombine<RP>) <= sizeof(VSmem<KV_MODE, STG>) && STG <= 4,
                  "verify_attn_seg: shape");
    extern __shared__ __align__(16) unsigned char smem_raw[];
    VSmem<KV_MODE, STG>& sm = *reinterpret_cast<VSmem<KV_MODE, STG>*>(smem_raw);
    constexpr int NT = 32 * NW;
    pdl_trigger();
    pdl_wait();

    const int span = (int) blockIdx.x, kvh = (int) blockIdx.y, row = (int) blockIdx.z;
    const int t = (int) threadIdx.x, lane = t & 31, warp = t >> 5, gid = lane >> 2, lid = lane & 3;
    const int n_kv = a.n_kv;

    const int n_ids = SPARSE ? a.sel_count[row] : (int) (a.at[2 * row] + 1);
    const int e0 = span * VSPAN;
    if (e0 >= n_ids) return;

    const uint8_t sid = a.d_row_map ? a.d_row_map->slot[a.row_off + row] : a.row_map.at(row);
    const QsaSegSlot* const slp = &a.slots[sid];
    const int ntiles = min(VTPS, (n_ids - e0 + VT - 1) / VT);
    const int32_t* ids = SPARSE ? (a.sel_ids + (size_t) row * (size_t) a.sel_cap) : nullptr;
    const int g = warp >> 1, w = warp & 1;
    const bool live = (g == 0);

    uint32_t qf[HD / 16][2];
    if (live) {
        const float* q = a.q + ((size_t) row * (size_t) a.n_head + (size_t) kvh * 8 + (size_t) gid) * HD + 2 * lid;
#pragma unroll
        for (int k = 0; k < HD / 16; ++k) {
            const float2 x0 = *reinterpret_cast<const float2*>(q + 16 * k);
            const float2 x1 = *reinterpret_cast<const float2*>(q + 16 * k + 8);
            qf[k][0] = pack_h2(x0.x, x0.y);
            qf[k][1] = pack_h2(x1.x, x1.y);
        }
    }

    for (int j = t; j < ntiles * VT; j += NT) {
        const int e = e0 + j;
        long long r = -1;
        if (e < n_ids) {
            const int cell = SPARSE ? ((e < a.sel_cap) ? ids[e] : -1) : e;
            if (cell >= 0) r = (long long) cell;
        }
        sm.row[j] = r;
    }

    auto stage = [&](int i, bool key) {
        const long long* rr = sm.row + i * VT;
        long long pfx_len = 0;
        if constexpr (TWO_SEG) {
            const long long pl = (long long) slp->pfx_len;
            pfx_len = pl > 0 ? pl : 0LL;
        }
        if constexpr (KV_MODE == 0) {
            __half(*dst)[VROW] = key ? sm.k_tile[i % STG] : sm.v_tile[i % STG];
            const uint16_t* const tail_src = static_cast<const uint16_t*>(key ? slp->k_primary : slp->v_primary);
            const uint16_t* pfx_src = nullptr;
            if constexpr (TWO_SEG) {
                pfx_src = static_cast<const uint16_t*>(key ? slp->pfx_k_primary : slp->pfx_v_primary);
            }
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const long long r = rr[c];
                if (r >= 0) {
                    size_t lr;
                    const uint16_t* src;
                    if constexpr (TWO_SEG) {
                        const bool in_pfx = (r < pfx_len);
                        lr = (size_t) (in_pfx ? r : (r - pfx_len));
                        src = in_pfx ? pfx_src : tail_src;
                    } else {
                        lr = (size_t) r;
                        src = tail_src;
                    }
                    const size_t off = (lr * (size_t) n_kv + (size_t) kvh) * HD + (size_t) o * 8;
                    cp_async16(&dst[c][o * 8], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 8]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else if constexpr (KV_MODE == 1) {
            int8_t(*dst)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            uint16_t(*dsc)[NSC_Q8] = key ? sm.ks[i % STG] : sm.vs[i % STG];
            const int8_t* const tail_src = static_cast<const int8_t*>(key ? slp->k_primary : slp->v_primary);
            const int8_t* pfx_src = nullptr;
            if constexpr (TWO_SEG) {
                pfx_src = static_cast<const int8_t*>(key ? slp->pfx_k_primary : slp->pfx_v_primary);
            }
            for (int j = t; j < VT * (HD / 16); j += NT) {
                const int c = j / (HD / 16), o = j % (HD / 16);
                const long long r = rr[c];
                if (r >= 0) {
                    size_t lr;
                    const int8_t* src;
                    if constexpr (TWO_SEG) {
                        const bool in_pfx = (r < pfx_len);
                        lr = (size_t) (in_pfx ? r : (r - pfx_len));
                        src = in_pfx ? pfx_src : tail_src;
                    } else {
                        lr = (size_t) r;
                        src = tail_src;
                    }
                    const size_t off = lr * a.q8_cs + (size_t) kvh * HD + (size_t) o * 16;
                    cp_async16(&dst[c][o * 16], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
            const uint16_t* const tail_ssc = static_cast<const uint16_t*>(key ? slp->k_aux : slp->v_aux);
            const uint16_t* pfx_ssc = nullptr;
            if constexpr (TWO_SEG) {
                pfx_ssc = static_cast<const uint16_t*>(key ? slp->pfx_k_aux : slp->pfx_v_aux);
            }
            for (int c = t; c < VT; c += NT) {
                const long long r = rr[c];
                if (r >= 0) {
                    size_t lr;
                    const uint16_t* ssc;
                    if constexpr (TWO_SEG) {
                        const bool in_pfx = (r < pfx_len);
                        lr = (size_t) (in_pfx ? r : (r - pfx_len));
                        ssc = in_pfx ? pfx_ssc : tail_ssc;
                    } else {
                        lr = (size_t) r;
                        ssc = tail_ssc;
                    }
                    const size_t soff = lr * a.q8_ss + (size_t) kvh * NSC_Q8;
                    cp_async16(&dsc[c][0], ssc + soff);
                } else {
                    *reinterpret_cast<uint4*>(&dsc[c][0]) = make_uint4(0, 0, 0, 0);
                }
            }
        } else {
            uint8_t(*dst)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            const uint8_t* const tail_src = static_cast<const uint8_t*>(key ? slp->k_primary : slp->v_primary);
            const uint8_t* pfx_src = nullptr;
            if constexpr (TWO_SEG) {
                pfx_src = static_cast<const uint8_t*>(key ? slp->pfx_k_primary : slp->pfx_v_primary);
            }
            constexpr int PER = NV4_ROWB / 16;
            for (int j = t; j < VT * PER; j += NT) {
                const int c = j / PER, o = j % PER;
                const long long r = rr[c];
                if (r >= 0) {
                    size_t lr;
                    const uint8_t* src;
                    if constexpr (TWO_SEG) {
                        const bool in_pfx = (r < pfx_len);
                        lr = (size_t) (in_pfx ? r : (r - pfx_len));
                        src = in_pfx ? pfx_src : tail_src;
                    } else {
                        lr = (size_t) r;
                        src = tail_src;
                    }
                    const size_t off = (lr * (size_t) n_kv + (size_t) kvh) * NV4_ROWB + (size_t) o * 16;
                    cp_async16(&dst[c][o * 16], src + off);
                } else {
                    *reinterpret_cast<uint4*>(&dst[c][o * 16]) = make_uint4(0, 0, 0, 0);
                }
            }
        }
    };

    auto expand = [&](int i, bool key) {
        if constexpr (KV_MODE == 1) {
            const int8_t(*src)[HD] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            const uint16_t(*sc)[NSC_Q8] = key ? sm.ks[i % STG] : sm.vs[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const uint2 packed = *reinterpret_cast<const uint2*>(&src[c][o * 8]);
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) =
                    v_expand8_q8(packed, kv_q8_finite_half(sc[c][o >> 2]));
            }
        } else if constexpr (KV_MODE == 2) {
            const uint8_t(*src)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                const uint32_t packed4 = *reinterpret_cast<const uint32_t*>(&src[c][o * 4]);
                const uint8_t sb = src[c][128 + (o >> 1)];
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) = v_expand8_nv4(packed4, sb);
            }
        } else if constexpr (KV_MODE == 3) {
            const uint8_t(*src)[NV4_ROWB] = key ? sm.kc[i % STG] : sm.vc[i % STG];
            for (int j = t; j < VT * (HD / 8); j += NT) {
                const int c = j / (HD / 8), o = j % (HD / 8);
                *reinterpret_cast<uint4*>(&sm.tile[c][o * 8]) = v_expand8_q4(&src[c][(o >> 2) * 18], o & 3);
            }
        }
    };

    const float scale_log2 = a.scale * 1.4426950408889634f;
    const float NEG = neg_inf();
    float acc[HD / 16][4];
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) acc[n_i][0] = acc[n_i][1] = acc[n_i][2] = acc[n_i][3] = 0.0f;
    float m_run[2] = {NEG, NEG}, l_run[2] = {0.0f, 0.0f};

    __syncthreads();
    const int pro = min(STG, ntiles);
    for (int j = 0; j < pro; ++j) {
        stage(j, true);
        cp_async_commit();
        stage(j, false);
        cp_async_commit();
    }

#pragma unroll 1
    for (int i = 0; i < ntiles; ++i) {
        const int issued = 2 * min(ntiles, STG + i);
        const bool more = (i + STG) < ntiles;
        v_wait(issued - (2 * i + 1));
        __syncthreads();
        if constexpr (KV_MODE != 0) {
            expand(i, true);
            __syncthreads();
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
        }

        const __half(*k_src)[VROW] = [&]() {
            if constexpr (KV_MODE == 0) return sm.k_tile[i % STG];
            else return sm.tile;
        }();

        uint32_t pb[2] = {0u, 0u};
        float al[2] = {1.0f, 1.0f};
        if (live) {
            float sq[4][4] = {};
#pragma unroll
            for (int k = 0; k < HD / 16; ++k) {
                uint32_t af[4];
                ldsm_x4(af, smem_addr(&k_src[w * 16 + (lane & 7) + ((lane >> 3) & 1) * 8][k * 16 + (lane >> 4) * 8]));
                mma16816_2(sq[k & 3], af, qf[k][0], qf[k][1]);
            }
            float sc[4];
#pragma unroll
            for (int j = 0; j < 4; ++j) sc[j] = (sq[0][j] + sq[1][j]) + (sq[2][j] + sq[3][j]);

            const int eb = e0 + i * VT + w * 16 + gid;
            const bool v0 = eb < n_ids && sm.row[i * VT + w * 16 + gid] >= 0;
            const bool v1 = eb + 8 < n_ids && sm.row[i * VT + w * 16 + gid + 8] >= 0;
            const float x0 = v0 ? sc[0] * scale_log2 : NEG;
            const float x1 = v0 ? sc[1] * scale_log2 : NEG;
            const float x2 = v1 ? sc[2] * scale_log2 : NEG;
            const float x3 = v1 ? sc[3] * scale_log2 : NEG;
            float mx0 = fmaxf(x0, x2), mx1 = fmaxf(x1, x3);
#pragma unroll
            for (int o_s = 4; o_s <= 16; o_s <<= 1) {
                mx0 = fmaxf(mx0, __shfl_xor_sync(0xffffffffu, mx0, o_s));
                mx1 = fmaxf(mx1, __shfl_xor_sync(0xffffffffu, mx1, o_s));
            }
            const float mn0 = fmaxf(m_run[0], mx0), mn1 = fmaxf(m_run[1], mx1);
            const float b0 = mn0 == NEG ? 0.0f : mn0;
            const float b1 = mn1 == NEG ? 0.0f : mn1;
            al[0] = (m_run[0] == NEG || mn0 == NEG) ? (mn0 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[0] - mn0);
            al[1] = (m_run[1] == NEG || mn1 == NEG) ? (mn1 == NEG ? 1.0f : 0.0f) : ex2_ftz(m_run[1] - mn1);
            m_run[0] = mn0;
            m_run[1] = mn1;
            const float p0 = v0 ? ex2_ftz(x0 - b0) : 0.0f;
            const float p1 = v0 ? ex2_ftz(x1 - b1) : 0.0f;
            const float p2 = v1 ? ex2_ftz(x2 - b0) : 0.0f;
            const float p3 = v1 ? ex2_ftz(x3 - b1) : 0.0f;
            l_run[0] = fmaf(l_run[0], al[0], p0 + p2);
            l_run[1] = fmaf(l_run[1], al[1], p1 + p3);

            const uint32_t pk0 = pack_h2(p0, p1), pk1 = pack_h2(p2, p3);
            const int src = lid * 8 + gid / 2;
            const unsigned sel = (gid & 1) ? 0x7632u : 0x5410u;
            pb[0] = __byte_perm(__shfl_sync(0xffffffffu, pk0, src), __shfl_sync(0xffffffffu, pk0, src + 4), sel);
            pb[1] = __byte_perm(__shfl_sync(0xffffffffu, pk1, src), __shfl_sync(0xffffffffu, pk1, src + 4), sel);
        }

        if constexpr (KV_MODE == 0) {
            v_wait(issued - (2 * i + 2));
            __syncthreads();
            if (more) {
                stage(i + STG, true);
                cp_async_commit();
            }
        } else {
            v_wait(issued + (more ? 1 : 0) - (2 * i + 2));
            __syncthreads();
            expand(i, false);
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
        }

        const __half(*v_src)[VROW] = [&]() {
            if constexpr (KV_MODE == 0) return sm.v_tile[i % STG];
            else return sm.tile;
        }();

        if (live) {
#pragma unroll
            for (int n_i = 0; n_i < HD / 16; ++n_i) {
                acc[n_i][0] *= al[0];
                acc[n_i][1] *= al[1];
                acc[n_i][2] *= al[0];
                acc[n_i][3] *= al[1];
                uint32_t af[4];
                ldsm_x4_t(af, smem_addr(&v_src[w * 16 + (lane & 7) + (lane >> 4) * 8]
                                              [n_i * 16 + ((lane >> 3) & 1) * 8]));
                mma16816_2(acc[n_i], af, pb[0], pb[1]);
            }
        }

        if constexpr (KV_MODE == 0) {
            __syncthreads();
            if (more) {
                stage(i + STG, false);
                cp_async_commit();
            }
        }
    }
    cp_async_wait<0>();

    if (live) {
#pragma unroll
        for (int o_s = 4; o_s <= 16; o_s <<= 1) {
            l_run[0] += __shfl_xor_sync(0xffffffffu, l_run[0], o_s);
            l_run[1] += __shfl_xor_sync(0xffffffffu, l_run[1], o_s);
        }
    }

    VCombine<RP>& cb = *reinterpret_cast<VCombine<RP>*>(smem_raw);
    __syncthreads();
    if (live && w == 1) {
#pragma unroll
        for (int n_i = 0; n_i < HD / 16; ++n_i) {
            cb.acc[0][2 * lid][16 * n_i + gid] = acc[n_i][0];
            cb.acc[0][2 * lid + 1][16 * n_i + gid] = acc[n_i][1];
            cb.acc[0][2 * lid][16 * n_i + gid + 8] = acc[n_i][2];
            cb.acc[0][2 * lid + 1][16 * n_i + gid + 8] = acc[n_i][3];
        }
        if (gid == 0) {
            cb.m[0][2 * lid] = m_run[0];
            cb.m[0][2 * lid + 1] = m_run[1];
            cb.l[0][2 * lid] = l_run[0];
            cb.l[0][2 * lid + 1] = l_run[1];
        }
    }
    __syncthreads();
    if (!live || w != 0) return;

    float w0[2], w1[2], mc[2];
#pragma unroll
    for (int j = 0; j < 2; ++j) {
        const float m1 = cb.m[0][2 * lid + j], l1 = cb.l[0][2 * lid + j];
        mc[j] = fmaxf(m_run[j], m1);
        w0[j] = (l_run[j] > 0.0f && mc[j] > NEG) ? ex2_ftz(m_run[j] - mc[j]) : 0.0f;
        w1[j] = (l1 > 0.0f && mc[j] > NEG) ? ex2_ftz(m1 - mc[j]) : 0.0f;
        l_run[j] = fmaf(l1, w1[j], l_run[j] * w0[j]);
    }

    float* part_acc = a.scratch + (size_t) row * (size_t) a.stride;
    float* part_m = part_acc + (size_t) a.n_chunks * (size_t) a.n_head * HD;
    float* part_l = part_m + (size_t) a.n_chunks * (size_t) a.n_head;
    const int slot = kvh * a.n_chunks + span;
    float* pa = part_acc + (size_t) slot * 8 * HD;
#pragma unroll
    for (int n_i = 0; n_i < HD / 16; ++n_i) {
        pa[(2 * lid) * HD + 16 * n_i + gid] = fmaf(cb.acc[0][2 * lid][16 * n_i + gid], w1[0], acc[n_i][0] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid], w1[1], acc[n_i][1] * w0[1]);
        pa[(2 * lid) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid][16 * n_i + gid + 8], w1[0], acc[n_i][2] * w0[0]);
        pa[(2 * lid + 1) * HD + 16 * n_i + gid + 8] =
            fmaf(cb.acc[0][2 * lid + 1][16 * n_i + gid + 8], w1[1], acc[n_i][3] * w0[1]);
    }
    if (gid == 0) {
        part_m[slot * 8 + 2 * lid] = mc[0];
        part_m[slot * 8 + 2 * lid + 1] = mc[1];
        part_l[slot * 8 + 2 * lid] = l_run[0];
        part_l[slot * 8 + 2 * lid + 1] = l_run[1];
    }
#endif
}

template <bool SPARSE, bool BASE2>
__global__ void __launch_bounds__(DEC_THREADS)
qsa_merge_seg_kernel(SegDecArgs a, int chunk_size) {
    extern __shared__ __align__(16) float msm[];
    float* s_w = msm;
    float* s_l = msm + a.n_chunks;
    __shared__ float s_red[DEC_WARPS];
    pdl_trigger();
    pdl_wait();
    const int h = (int) blockIdx.x, qi = (int) blockIdx.y, d = (int) threadIdx.x;
    const int G = a.G;
    const float* part_acc = a.scratch + (size_t) qi * (size_t) a.stride;
    const float* part_m = part_acc + (size_t) a.n_chunks * (size_t) a.n_head * HD;
    const float* part_l = part_m + (size_t) a.n_chunks * (size_t) a.n_head;
    const int n_ids = SPARSE ? a.sel_count[qi] : (int) (a.at[2 * qi] + 1);
    const int nc = (n_ids > 0) ? min(a.n_chunks, (n_ids + chunk_size - 1) / chunk_size) : 0;
    const int kvh = h / G, hl = h % G;

    const float NEG = neg_inf();
    float mx = NEG;
    for (int c = d; c < nc; c += DEC_THREADS) {
        const int slot = kvh * a.n_chunks + c;
        const float m = part_m[slot * G + hl];
        const float l = part_l[slot * G + hl];
        s_w[c] = m;
        s_l[c] = l;
        if (l > 0.0f) mx = fmaxf(mx, m);
    }

    constexpr int PRE = 36;
    const float* pa = part_acc + ((size_t) (kvh * a.n_chunks) * (size_t) G + (size_t) hl) * HD + d;
    const size_t cs = (size_t) G * HD;
    float xp[PRE];
#pragma unroll
    for (int j = 0; j < PRE; ++j) xp[j] = (j < nc) ? pa[(size_t) j * cs] : 0.0f;

    mx = warp_max(mx);
    if ((d & 31) == 0) s_red[d >> 5] = mx;
    __syncthreads();
    float M = s_red[0];
#pragma unroll
    for (int w = 1; w < DEC_WARPS; ++w) M = fmaxf(M, s_red[w]);

    for (int c = d; c < nc; c += DEC_THREADS) {
        if (s_l[c] > 0.0f && M > NEG && s_w[c] > NEG) {
            if constexpr (BASE2) s_w[c] = ex2_ftz(s_w[c] - M);
            else s_w[c] = __expf(s_w[c] - M);
        } else {
            s_w[c] = 0.0f;
        }
    }
    __syncthreads();

    float L = 0.0f, acc = 0.0f;
#pragma unroll
    for (int j = 0; j < PRE; ++j) {
        if (j >= nc) break;
        const float w = s_w[j];
        if (w == 0.0f) continue;
        L = fmaf(s_l[j], w, L);
        acc = fmaf(xp[j], w, acc);
    }
    for (int c = PRE; c < nc; ++c) {
        const float w = s_w[c];
        if (w == 0.0f) continue;
        L = fmaf(s_l[c], w, L);
        acc = fmaf(pa[(size_t) c * cs], w, acc);
    }

    const float o = L > 0.0f ? acc / L : 0.0f;
    const size_t out_idx = ((size_t) qi * (size_t) a.n_head + (size_t) h) * HD + d;
    if (a.qg != nullptr) {
        const float raw = a.qg[((size_t) qi * (size_t) a.n_head + (size_t) h) * (2 * HD) + HD + d];
        const float gv = gate_fast(o, raw);
        if (a.out != nullptr) a.out[out_idx] = gv;
        if (a.q8_out != nullptr)
            q8_put_warp(a.q8_out + (size_t) qi * ((size_t) a.n_head * HD >> 5), h * HD + d, gv);
    } else if (a.out != nullptr) {
        a.out[out_idx] = o;
    }
}

template <int KV_MODE, int G_MAX, bool SPARSE, bool TWO_SEG>
bool opt_in_seg_chunk(int dev) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(ChunkSmem<KV_MODE, G_MAX>);
    return opt_in_smem_once(dev, done, attn_chunk_v2_seg_kernel<KV_MODE, G_MAX, SPARSE, TWO_SEG>, bytes,
                            /*prefer_smem=*/true);
}

template <int KV_MODE, bool SPARSE, bool TWO_SEG>
bool opt_in_seg_verify(int dev) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(VSmem<KV_MODE, 1>);
    return opt_in_smem_once(dev, done, verify_attn_seg_kernel<KV_MODE, SPARSE, 2, 4, 1, TWO_SEG>, bytes,
                            /*prefer_smem=*/true);
}

template <bool SPARSE, bool BASE2>
bool opt_in_seg_merge(int dev, size_t mbytes) {
    static std::atomic<size_t> mcap[64];
    return opt_in_smem_grow(dev, mcap, qsa_merge_seg_kernel<SPARSE, BASE2>, mbytes);
}

template <int KV_MODE, int G_MAX, bool SPARSE, bool TWO_SEG>
bool launch_seg_chunk_v2(SegDecArgs a, int rows, int dev, cudaStream_t st) {
    constexpr size_t bytes = sizeof(ChunkSmem<KV_MODE, G_MAX>);
    if (!opt_in_seg_chunk<KV_MODE, G_MAX, SPARSE, TWO_SEG>(dev)) return false;
    const size_t mbytes = 2 * (size_t) a.n_chunks * sizeof(float);
    if (!opt_in_seg_merge<SPARSE, false>(dev, mbytes)) return false;
    const dim3 grid((unsigned) a.n_chunks, (unsigned) a.n_kv, (unsigned) rows);
    launch_pdl(attn_chunk_v2_seg_kernel<KV_MODE, G_MAX, SPARSE, TWO_SEG>, grid, dim3(DEC_THREADS), bytes, st, a);
    launch_pdl(qsa_merge_seg_kernel<SPARSE, false>, dim3((unsigned) a.n_head, (unsigned) rows), dim3(DEC_THREADS),
               mbytes, st, a, DEC_CHUNK);
    checked_launch("attn_chunk_v2_seg");
    return true;
}

template <int KV_MODE, bool SPARSE, bool TWO_SEG>
bool launch_seg_verify(SegDecArgs a, int rows, int dev, cudaStream_t st) {
    constexpr size_t bytes = sizeof(VSmem<KV_MODE, 1>);
    if (!opt_in_seg_verify<KV_MODE, SPARSE, TWO_SEG>(dev)) return false;
    const size_t mbytes = 2 * (size_t) a.n_chunks * sizeof(float);
    if (!opt_in_seg_merge<SPARSE, true>(dev, mbytes)) return false;
    const dim3 grid((unsigned) a.n_chunks, (unsigned) a.n_kv, (unsigned) rows);
    launch_pdl(verify_attn_seg_kernel<KV_MODE, SPARSE, 2, 4, 1, TWO_SEG>, grid, dim3(128), bytes, st, a);
    launch_pdl(qsa_merge_seg_kernel<SPARSE, true>, dim3((unsigned) a.n_head, (unsigned) rows), dim3(DEC_THREADS),
               mbytes, st, a, VSPAN);
    checked_launch("verify_attn_seg");
    return true;
}

template <int KV_MODE, bool SPARSE, bool TWO_SEG>
bool dispatch_seg_chunk_g(SegDecArgs a, int rows, int dev, cudaStream_t st) {
    if (a.G <= 8) return launch_seg_chunk_v2<KV_MODE, 8, SPARSE, TWO_SEG>(a, rows, dev, st);
    return launch_seg_chunk_v2<KV_MODE, 16, SPARSE, TWO_SEG>(a, rows, dev, st);
}

template <bool TWO_SEG>
bool dispatch_seg_attend(bool use_tc_verify, bool sparse, int kv_mode, SegDecArgs da, int nr, int dev,
                         cudaStream_t st) {
    if (use_tc_verify) {
        if (sparse) {
            if (kv_mode == kQsaSegFp16) return launch_seg_verify<0, true, TWO_SEG>(da, nr, dev, st);
            if (kv_mode == kQsaSegQ8_0) return launch_seg_verify<1, true, TWO_SEG>(da, nr, dev, st);
            if (kv_mode == kQsaSegNvfp4) return launch_seg_verify<2, true, TWO_SEG>(da, nr, dev, st);
            return launch_seg_verify<3, true, TWO_SEG>(da, nr, dev, st);
        }
        if (kv_mode == kQsaSegFp16) return launch_seg_verify<0, false, TWO_SEG>(da, nr, dev, st);
        if (kv_mode == kQsaSegQ8_0) return launch_seg_verify<1, false, TWO_SEG>(da, nr, dev, st);
        if (kv_mode == kQsaSegNvfp4) return launch_seg_verify<2, false, TWO_SEG>(da, nr, dev, st);
        return launch_seg_verify<3, false, TWO_SEG>(da, nr, dev, st);
    }
    if (sparse) {
        if (kv_mode == kQsaSegFp16) return dispatch_seg_chunk_g<0, true, TWO_SEG>(da, nr, dev, st);
        if (kv_mode == kQsaSegQ8_0) return dispatch_seg_chunk_g<1, true, TWO_SEG>(da, nr, dev, st);
        if (kv_mode == kQsaSegNvfp4) return dispatch_seg_chunk_g<2, true, TWO_SEG>(da, nr, dev, st);
        return dispatch_seg_chunk_g<3, true, TWO_SEG>(da, nr, dev, st);
    }
    if (kv_mode == kQsaSegFp16) return dispatch_seg_chunk_g<0, false, TWO_SEG>(da, nr, dev, st);
    if (kv_mode == kQsaSegQ8_0) return dispatch_seg_chunk_g<1, false, TWO_SEG>(da, nr, dev, st);
    if (kv_mode == kQsaSegNvfp4) return dispatch_seg_chunk_g<2, false, TWO_SEG>(da, nr, dev, st);
    return dispatch_seg_chunk_g<3, false, TWO_SEG>(da, nr, dev, st);
}

template <bool TWO_SEG>
void warmup_seg_kernels(int dev) {
    (void) opt_in_seg_chunk<0, 8, false, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<0, 8, true, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<0, 16, false, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<0, 16, true, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<1, 8, false, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<1, 8, true, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<1, 16, false, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<1, 16, true, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<2, 8, false, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<2, 8, true, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<2, 16, false, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<2, 16, true, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<3, 8, false, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<3, 8, true, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<3, 16, false, TWO_SEG>(dev);
    (void) opt_in_seg_chunk<3, 16, true, TWO_SEG>(dev);
    (void) opt_in_seg_verify<0, false, TWO_SEG>(dev);
    (void) opt_in_seg_verify<0, true, TWO_SEG>(dev);
    (void) opt_in_seg_verify<1, false, TWO_SEG>(dev);
    (void) opt_in_seg_verify<1, true, TWO_SEG>(dev);
    (void) opt_in_seg_verify<2, false, TWO_SEG>(dev);
    (void) opt_in_seg_verify<2, true, TWO_SEG>(dev);
    (void) opt_in_seg_verify<3, false, TWO_SEG>(dev);
    (void) opt_in_seg_verify<3, true, TWO_SEG>(dev);
}

}  // namespace

bool q4_multi_seg_attn_enabled() {
    const int ov = g_multi_seg_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const bool env_on = env::env_flag_default("STRATA_POLY_MULTI_SEG_ATTN", true);
    if (!env_on) return false;
    int dev = 0;
    return device_is_sm80(dev);
}

void q4_multi_seg_attn_override(int mode) {
    g_multi_seg_override.store(mode, std::memory_order_relaxed);
}

void q4_seg_attn_warmup(int dev) {
    if (dev < 0 || dev >= 64) return;
    int cur = -1;
    if (cudaGetDevice(&cur) != cudaSuccess) {
        cudaGetLastError();
        return;
    }
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess || major < 8) {
        cudaGetLastError();
        return;
    }
    if (cur != dev) cudaSetDevice(dev);
    // Pre-initialize ALL SMEM attributes (> 32 KiB for Blackwell sm_120) BEFORE CUDA Graph capture!
    warmup_seg_kernels<false>(dev);
    warmup_seg_kernels<true>(dev);
    (void) opt_in_seg_merge<false, false>(dev, 64 * 1024);
    (void) opt_in_seg_merge<true, false>(dev, 64 * 1024);
    (void) opt_in_seg_merge<false, true>(dev, 64 * 1024);
    (void) opt_in_seg_merge<true, true>(dev, 64 * 1024);
    if (cur != dev) cudaSetDevice(cur);
}

bool q4_seg_attend_tc(const float* q, const QsaSegSlot* d_slots, QsaSegRowMap row_map,
                      const long long* at, const int32_t* sel_ids, int sel_cap, const int32_t* sel_count,
                      float* out, float* part_buf, size_t part_floats,
                      int kv_mode, bool sparse, int max_kv_cells, int dim, int n_head, int n_kv,
                      size_t q8_rs, int rows, float scale, void* stream,
                      const float* qg, void* q8_out, const QsaSegRowMap* d_row_map, bool any_cow) {
    if (rows <= 0 || rows > kQsaSegMaxRows || !q || !d_slots) return false;
    if (!sparse && !at) return false;
    if (sparse && (!sel_ids || !sel_count || sel_cap <= 0)) return false;
    if (kv_mode < kQsaSegFp16 || kv_mode > kQsaSegQ4_0) return false;
    if (n_kv <= 0 || n_head <= 0 || (n_head % n_kv) != 0) return false;
    const int G = n_head / n_kv;
    int dev = 0;
    const bool sm80 = device_is_sm80(dev);
    if (!sm80 || dim != HD || G < 1 || G > 16 || !part_buf || max_kv_cells <= 0 ||
        !a16(q) || (out && !a16(out)) || (qg && !a16(qg)) || (q8_out && !qg)) {
        return false;
    }

    const size_t q8_cs = q8_rs ? q8_rs : (size_t) n_kv * HD;
    const size_t q8_ss = q8_cs >> 5;
    if (kv_mode == kQsaSegQ8_0 && ((q8_cs & 15u) != 0 || ((q8_ss * sizeof(uint16_t)) & 15u) != 0)) {
        return false;
    }

    // Prefer Tensor Core verify_attn_seg (mma.m16n8k16, VSPAN=128) for G == 8 when STRATA_QSA_V3=1 on sparse QSA
    // or long dense batches (>= 256 cells): 0-ULP bit-exact with single-seq verify_attn_kernel + higher TC throughput.
    const bool use_tc_verify = (G == 8 && qsa_v3_mode() == 1 && (sparse || max_kv_cells >= 256));
    const int chunk_sz = use_tc_verify ? VSPAN : DEC_CHUNK;
    const int n_chunks = std::max(1, (max_kv_cells + chunk_sz - 1) / chunk_sz);
    const size_t stride = (size_t) n_chunks * (size_t) n_head * (size_t) (HD + 2);
    if (part_floats < stride) {
        return false;
    }

    const int max_rows_pass = std::max(1, (int) std::min<size_t>((size_t) rows, part_floats / stride));
    const size_t hq = (size_t) n_head * HD;
    cudaStream_t st = cs(stream);

    for (int q0 = 0; q0 < rows; q0 += max_rows_pass) {
        const int nr = std::min(rows - q0, max_rows_pass);
        SegDecArgs da{};
        da.q = q + (size_t) q0 * hq;
        da.slots = d_slots;
        da.d_row_map = d_row_map;
        da.row_off = q0;
        if (!d_row_map) {
            for (int r = 0; r < nr; ++r) da.row_map.slot[r] = row_map.slot[q0 + r];
        }
        da.at = at ? (at + (size_t) (2 * q0)) : nullptr;
        da.sel_ids = sel_ids ? (sel_ids + (size_t) q0 * (size_t) sel_cap) : nullptr;
        da.sel_count = sel_count ? (sel_count + q0) : nullptr;
        da.q8_cs = q8_cs;
        da.q8_ss = q8_ss;
        da.sel_cap = sel_cap;
        da.n_head = n_head;
        da.n_kv = n_kv;
        da.G = G;
        da.n_chunks = n_chunks;
        da.n_rows = nr;
        da.stride = (long long) stride;
        da.scale = scale;
        da.scratch = part_buf;
        da.out = out ? (out + (size_t) q0 * hq) : nullptr;
        da.qg = qg ? (qg + (size_t) q0 * (2 * hq)) : nullptr;
        da.q8_out = q8_out ? (reinterpret_cast<QB*>(q8_out) + (size_t) q0 * (hq >> 5)) : nullptr;

        const bool ok = any_cow ? dispatch_seg_attend<true>(use_tc_verify, sparse, kv_mode, da, nr, dev, st)
                                : dispatch_seg_attend<false>(use_tc_verify, sparse, kv_mode, da, nr, dev, st);
        if (!ok) return false;
    }
    return true;
}

namespace qwen4_preload_detail {
void preload_qwen4_qsa_tc_cubins() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_pair_q8_kernel<true, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_warp_kernel<1, 8, true, false, false>));
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#endif  // !STRATA_POLY_NO_SM80_CUDA
