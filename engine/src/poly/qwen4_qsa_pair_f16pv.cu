// src/poly/qwen4_qsa_pair_f16pv.cu - 3-CTA/SM FP16-acc PV 2-query paired NVFP4 QSA prompt attention
// (G == 8, HD == 256, Q*K^T FP32-acc, P*V FP16-acc with overflow-safe uniform softmax re-anchoring).
// Compiled in strata_poly_qsa_tc_obj for SM80+ (with sm_120a/sm_121a native E2M1 PTX and sm_80/sm_89
// branchless __byte_perm fallback).
#if defined(STRATA_POLY_NO_SM80_CUDA)

#include "qwen4_qsa_pair_f16pv.hpp"

namespace strata::poly {

bool q4_qsa_pair_nvfp4_f16pv_enabled() noexcept { return false; }
void q4_qsa_pair_nvfp4_f16pv_override(int) noexcept {}
bool q4_qsa_dispatch_pair_nvfp4_f16pv(const QsaPairNvfp4F16PvArgs&, bool, int, void*) { return false; }

namespace qwen4_preload_detail {
void preload_qwen4_qsa_pair_f16pv_cubins() noexcept {}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#else  // !STRATA_POLY_NO_SM80_CUDA

#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_qsa_pair_f16pv.hpp"
#include "qwen4_qsa_pair_f16pv_sm120.hpp"
#include "cuda_hw_topo.hpp"
#include "prefill_q8_fuse_cuda.cuh"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(CUDART_VERSION) && CUDART_VERSION >= 12080
#include <cuda_fp4.h>
#endif

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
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

std::atomic<int> g_qsa_pair_nvfp4_f16pv_override{-1};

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
constexpr int NV4_ROWB = 144;
constexpr int NV4_RAW_BYTES = TILE * NV4_ROWB;                      // 2304 B
constexpr int NV4_SCALE_BYTES = TILE * 32;                          // 512 B
constexpr int NVFP4_TILE_BYTES = NV4_RAW_BYTES + NV4_SCALE_BYTES;   // 2816 B
constexpr int NV4_RAW_OFF = 0;
constexpr int NV4_SCALE_OFF = NV4_RAW_BYTES;

struct Smem3PairNvfp4F16Pv {
    static constexpr int STAGE = NVFP4_TILE_BYTES;   // 2816 B
    static constexpr int PASSES = 4;
    static constexpr int OSTRIDE = HD / PASSES + 16;   // 80 floats

    alignas(16) unsigned char q[16 * QROW];
    alignas(16) unsigned char stage[NWARP][2][STAGE];
    float qmax[2][NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
};

static_assert(sizeof(Smem3PairNvfp4F16Pv) <= 32768, "pair nvfp4 f16pv smem fits 3 CTAs/SM");
static_assert(NWARP * 16 * Smem3PairNvfp4F16Pv::OSTRIDE * 4 <= NWARP * 2 * Smem3PairNvfp4F16Pv::STAGE,
              "pair nvfp4 f16pv merge fits stage");

__host__ __device__ __forceinline__ const float* qg_ptr_offset(const float* qg, size_t elems, bool bf16) {
    if (!qg) return nullptr;
    return bf16 ? reinterpret_cast<const float*>(reinterpret_cast<const uint16_t*>(qg) + elems)
                : (qg + elems);
}

__device__ __forceinline__ float4 load_qg4(const float* qg, size_t idx, bool bf16) {
    if (bf16) {
        const uint2 u = *reinterpret_cast<const uint2*>(reinterpret_cast<const uint16_t*>(qg) + idx);
        return make_float4(__uint_as_float((u.x & 0xFFFFu) << 16), __uint_as_float(u.x & 0xFFFF0000u),
                           __uint_as_float((u.y & 0xFFFFu) << 16), __uint_as_float(u.y & 0xFFFF0000u));
    }
    return *reinterpret_cast<const float4*>(qg + idx);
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

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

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
    return static_cast<unsigned>(__cvta_generic_to_shared(p));
}
__device__ __forceinline__ void ldsm_x4(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(a));
}
__device__ __forceinline__ void mma16816_f32(float* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, "
                 "{%0,%1,%2,%3};\n"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
}
__device__ __forceinline__ void mma16816_f16(uint32_t* c, const uint32_t* a, const uint32_t* b) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f16.f16.f16.f16 {%0,%1}, {%2,%3,%4,%5}, {%6,%7}, {%0,%1};\n"
                 : "+r"(c[0]), "+r"(c[1])
                 : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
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
#endif

template <bool GATE, bool HAS_PFX>
__global__ void __launch_bounds__(THREADS, 3)
prompt_attn_pair_nvfp4_f16pv_kernel(QsaPairNvfp4F16PvArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3PairNvfp4F16Pv& S = *reinterpret_cast<Smem3PairNvfp4F16Pv*>(smem_raw);

    const int pair_idx = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int q0 = pair_idx * 2;
    const int q1 = q0 + 1;
    const bool has_q1 = (q1 < a.rows);
    constexpr int G = 8;
    const int n_head = a.n_head;
    const int n_kv = a.n_kv;

    const float* const q0_ptr = a.q + ((size_t) q0 * n_head + (size_t) kvh * G) * HD;
    const float* const q1_ptr = has_q1 ? (a.q + ((size_t) q1 * n_head + (size_t) kvh * G) * HD) : nullptr;

    const int t = static_cast<int>(threadIdx.x), lane = t & 31, warp = t >> 5;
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

    for (int r = warp; r < 16; r += NWARP) {
        const bool is_q1 = (r >= G);
        const int h = is_q1 ? (r - G) : r;
        const float* const qp = is_q1 ? q1_ptr : q0_ptr;
        const float qup = is_q1 ? qup1 : qup0;
        const bool live = !is_q1 || has_q1;
#pragma unroll
        for (int k = 0; k < HD / 32; ++k) {
            const int d = lane + 32 * k;
            const float v = live ? qp[(size_t) h * HD + d] * qup : 0.0f;
            *reinterpret_cast<__half*>(S.q + swz16(r, QROW, d >> 3) + 2 * (d & 7)) = __float2half_rn(v);
        }
    }
    __syncthreads();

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
    constexpr int VOFF = Smem3PairNvfp4F16Pv::STAGE;

    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1LL;
        if constexpr (HAS_PFX) {
            return static_cast<long long>(cell);   // ring == 0 enforced by host launcher for 2-segment CoW
        } else {
            return a.ring > 0 ? static_cast<long long>(cell % a.ring) : static_cast<long long>(cell);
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
#pragma unroll
        for (int it = 0; it < 4; ++it) {
            const int item = lane + 32 * it;
            const int row = item >> 3, p = item & 7;
            const uint32_t db = raw16[row * (NV4_ROWB / 2) + 64 + p];
            *reinterpret_cast<__half2*>(dst + NV4_SCALE_OFF + row * 32 + 4 * p) = poly_ue4m3x2_to_h2(db);
        }
        __syncwarp();
    };

    // 64 FP16x2 accumulator regs (half of FP32-acc 128 regs) -> <= 168 regs/thread -> 3 CTAs/SM.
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
    if (has_cur) issue_nvfp4_raw(r_cur, a.k_nv4, a.pfx_k_nv4, stg);
    cp_async_commit();
    if (has_cur) issue_nvfp4_raw(r_cur, a.v_nv4, a.pfx_v_nv4, stg + VOFF);
    cp_async_commit();

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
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

        const int k_row = gid;
#pragma unroll
        for (int g = 0; g < 16; ++g) {
            uint32_t qa[4];
            ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * g + (a_mat >> 1))));
            const unsigned char* const r0p = k_s + NV4_RAW_OFF + NV4_ROWB * k_row + 8 * g;
            const unsigned char* const r1p = r0p + NV4_ROWB * 8;
            const uint32_t w = static_cast<uint32_t>(r0p[lid]) | (static_cast<uint32_t>(r0p[lid + 4]) << 8) |
                               (static_cast<uint32_t>(r1p[lid]) << 16) |
                               (static_cast<uint32_t>(r1p[lid + 4]) << 24);
            uint32_t d[4];
            poly_e2m1x8_f16x2(w, d);
            const __half2 sc0 = __half2half2(ksc[k_row * 16 + g]);
            const __half2 sc1 = __half2half2(ksc[(k_row + 8) * 16 + g]);
            const __half2 h00 = __hmul2(*reinterpret_cast<const __half2*>(&d[0]), sc0);
            const __half2 h01 = __hmul2(*reinterpret_cast<const __half2*>(&d[1]), sc0);
            const __half2 h10 = __hmul2(*reinterpret_cast<const __half2*>(&d[2]), sc1);
            const __half2 h11 = __hmul2(*reinterpret_cast<const __half2*>(&d[3]), sc1);
            const uint32_t b0[2] = {*reinterpret_cast<const uint32_t*>(&h00),
                                    *reinterpret_cast<const uint32_t*>(&h01)};
            const uint32_t b1[2] = {*reinterpret_cast<const uint32_t*>(&h10),
                                    *reinterpret_cast<const uint32_t*>(&h11)};
            if ((g & 1) == 0) {
                mma16816_f32(score[0], qa, b0);
                mma16816_f32(score[1], qa, b1);
            } else {
                mma16816_f32(score_odd[0], qa, b0);
                mma16816_f32(score_odd[1], qa, b1);
            }
        }
#pragma unroll
        for (int nt = 0; nt < 2; ++nt)
#pragma unroll
            for (int i = 0; i < 4; ++i) score[nt][i] += score_odd[nt][i];

        __syncwarp();
        if (has_next) issue_nvfp4_raw(r_next, a.k_nv4, a.pfx_k_nv4, stg);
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

        // Overflow-safe uniform re-anchoring: l > 128 triggers nm += 4 (dividing l by 16), keeping
        // per-warp row sum l <= 144 across all 4 lid lanes (+16 max per tile) so FP16 accumulator
        // oh stays below 65504 for |V| <= ~450 under flat attention without extra accum regs.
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
        // Apply the exact same FP16-rounded rescale factor to both denominator l and FP16
        // accumulator oh so slowly-rising tile maxima never drift between numerator and denominator.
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
                    const __half2 t0 = __hmul2(*reinterpret_cast<const __half2*>(&oh[b][h][0]), h_al0);
                    const __half2 t1 = __hmul2(*reinterpret_cast<const __half2*>(&oh[b][h][1]), h_al1);
                    oh[b][h][0] = *reinterpret_cast<const uint32_t*>(&t0);
                    oh[b][h][1] = *reinterpret_cast<const uint32_t*>(&t1);
                }
        }

        cp_async_wait<1>();
        __syncwarp();
        decode_nvfp4_scales(stg + VOFF);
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
            poly_e2m1x8_f16x2(w, d);
            const __half2 s01 = __halves2half2(vsc[key * 16 + g], vsc[(key + 1) * 16 + g]);
            const __half2 s89 = __halves2half2(vsc[(key + 8) * 16 + g], vsc[(key + 9) * 16 + g]);
            const uint32_t pe0 = __byte_perm(d[0], d[1], 0x5410u);
            const uint32_t po0 = __byte_perm(d[0], d[1], 0x7632u);
            const uint32_t pe1 = __byte_perm(d[2], d[3], 0x5410u);
            const uint32_t po1 = __byte_perm(d[2], d[3], 0x7632u);
            const __half2 ve0 = __hmul2(*reinterpret_cast<const __half2*>(&pe0), s01);
            const __half2 vo0 = __hmul2(*reinterpret_cast<const __half2*>(&po0), s01);
            const __half2 ve1 = __hmul2(*reinterpret_cast<const __half2*>(&pe1), s89);
            const __half2 vo1 = __hmul2(*reinterpret_cast<const __half2*>(&po1), s89);
            const uint32_t be[2] = {*reinterpret_cast<const uint32_t*>(&ve0),
                                    *reinterpret_cast<const uint32_t*>(&ve1)};
            const uint32_t bo[2] = {*reinterpret_cast<const uint32_t*>(&vo0),
                                    *reinterpret_cast<const uint32_t*>(&vo1)};
            mma16816_f16(oh[g][0], pa, be);
            mma16816_f16(oh[g][1], pa, bo);
        }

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

    // l0/l1 are already uniformly reduced across lid=0..3 on every iteration (do NOT reduce again).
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

    float* const mrg = reinterpret_cast<float*>(&S.stage[0][0][0]);
    constexpr int PASSES = Smem3PairNvfp4F16Pv::PASSES;
    constexpr int OSTRIDE = Smem3PairNvfp4F16Pv::OSTRIDE;
    constexpr int PD = HD / PASSES;   // 64 dims/pass
    constexpr int PB = 16 / PASSES;   // 4 blocks/pass
    const int n_rows_out = has_q1 ? 16 : 8;
    const int total_i = n_rows_out * (PD / 4);

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int bi = 0; bi < PB; ++bi) {
            const int b = pass * PB + bi;
            const int dl = 16 * bi + 4 * lid;
            const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][0][0]));
            const float2 o0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][1][0]));
            float* const r0 = mrg + ((size_t) warp * 16 + gid) * OSTRIDE;
            *reinterpret_cast<float4*>(r0 + dl) = make_float4(e0.x * f0, o0.x * f0, e0.y * f0, o0.y * f0);
            if (has_q1) {
                const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][0][1]));
                const float2 o1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][1][1]));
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
#endif
}

template <typename Fn>
bool opt_in_smem_once(int dev, std::atomic<bool> (&done)[64], Fn kernel, size_t bytes) {
    if (done[dev].load(std::memory_order_acquire)) return true;
    if (bytes > 32 * 1024) {
        if (cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(bytes)) !=
            cudaSuccess) {
            cudaGetLastError();
            return false;
        }
    }
    cudaFuncSetAttribute(kernel, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaGetLastError();
    done[dev].store(true, std::memory_order_release);
    return true;
}

template <bool GATE, bool HAS_PFX>
bool launch_prompt_pair_nvfp4_f16pv(const QsaPairNvfp4F16PvArgs& a, int dev, cudaStream_t st) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(Smem3PairNvfp4F16Pv);
    if (!opt_in_smem_once(dev, done, prompt_attn_pair_nvfp4_f16pv_kernel<GATE, HAS_PFX>, bytes)) return false;
    const size_t hq = static_cast<size_t>(a.n_head) * HD;
    // Keep chunk size even so only the very last chunk can have an odd tail row.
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
        prompt_attn_pair_nvfp4_f16pv_kernel<GATE, HAS_PFX>
            <<<dim3(static_cast<unsigned>(pairs), static_cast<unsigned>(a.n_kv)), THREADS, bytes, st>>>(sub);
    }
    checked_launch("prompt_attn_pair_nvfp4_f16pv_kernel");
    return true;
}

}  // namespace

bool q4_qsa_pair_nvfp4_f16pv_enabled() noexcept {
    const int ov = g_qsa_pair_nvfp4_f16pv_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_qsa_pair_nvfp4_f16pv;
}

void q4_qsa_pair_nvfp4_f16pv_override(int mode) noexcept {
    g_qsa_pair_nvfp4_f16pv_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_release);
}

bool q4_qsa_dispatch_pair_nvfp4_f16pv(const QsaPairNvfp4F16PvArgs& a, bool has_pfx, int dev, void* stream) {
    if (dev < 0 || dev >= 64 || a.rows < 2 || a.n_kv <= 0 || a.n_head != a.n_kv * 8 || a.sel_cap <= 0) {
        return false;
    }
    if (q4_qsa_pair_f16pv_sm120_try_launch(a, has_pfx, dev, stream)) return true;
    const cudaStream_t st = cs(stream);
    if (has_pfx) {
        return (a.qg != nullptr) ? launch_prompt_pair_nvfp4_f16pv<true, true>(a, dev, st)
                                 : launch_prompt_pair_nvfp4_f16pv<false, true>(a, dev, st);
    }
    return (a.qg != nullptr) ? launch_prompt_pair_nvfp4_f16pv<true, false>(a, dev, st)
                             : launch_prompt_pair_nvfp4_f16pv<false, false>(a, dev, st);
}

namespace qwen4_preload_detail {
void preload_qwen4_qsa_pair_f16pv_cubins() noexcept {
    const bool had_err = (cudaPeekAtLastError() != cudaSuccess);
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_pair_nvfp4_f16pv_kernel<true, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_pair_nvfp4_f16pv_kernel<false, false>));
    if (!had_err) (void) cudaGetLastError();
    if (q4_qsa_pair_f16pv_sm120_enabled()) q4_qsa_pair_f16pv_sm120_preload();
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#endif  // !STRATA_POLY_NO_SM80_CUDA
