// src/poly/qwen4_qsa_pair_q8_f16pv.cu - 3-CTA/SM FP16-acc PV 2-query paired Q8_0 QSA prompt attention
// (G == 8, HD == 256, lossless FP16 Q*K^T with FP32-acc, FP16-acc P*V with overflow-safe uniform softmax
// re-anchoring, and half-HD 128-dim ping-pong SMEM <= 32 KiB for 3 CTAs/SM on sm_80/sm_89/sm_120a).
#if defined(STRATA_POLY_NO_SM80_CUDA)

#include "qwen4_qsa_pair_q8_f16pv.hpp"

namespace strata::poly {

bool q4_qsa_pair_q8_f16pv_enabled() noexcept { return false; }
void q4_qsa_pair_q8_f16pv_override(int) noexcept {}
bool q4_qsa_dispatch_pair_q8_f16pv(const QsaPairQ8F16PvArgs&, bool, int, void*) { return false; }

namespace qwen4_preload_detail {
void preload_qwen4_qsa_pair_q8_f16pv_cubins() noexcept {}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#else  // !STRATA_POLY_NO_SM80_CUDA

#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_qsa_pair_q8_f16pv.hpp"
#include "cuda_hw_topo.hpp"
#include "prefill_q8_fuse_cuda.cuh"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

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

inline bool a16(const void* p) noexcept { return (reinterpret_cast<uintptr_t>(p) & 15u) == 0u; }

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

std::atomic<int> g_qsa_pair_q8_f16pv_override{-1};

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
constexpr int HALF_KROW = HD / 2;
constexpr int NSC_Q8 = HD / 32;   // 8 FP16 scales per 256-dim head (16 bytes)

struct Smem3PairQ8F16Pv {
    static constexpr int HALF_CODE = TILE * HALF_KROW;               // 16 * 128 = 2048 B
    static constexpr int SC_BYTES = TILE * (NSC_Q8 * 2);             // 16 * 16  = 256 B
    static constexpr int WARP_STAGE = 2 * HALF_CODE + 2 * SC_BYTES;  // 4608 B
    static constexpr int PASSES = 4;
    static constexpr int OSTRIDE = HD / PASSES + 4;                  // 68 floats (272 B, 16B aligned)

    alignas(16) unsigned char q[16 * QROW];                          // 8192 B
    alignas(16) unsigned char stage[NWARP][WARP_STAGE];              // 18432 B
    float qmax[2][NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
};

static_assert(sizeof(Smem3PairQ8F16Pv) <= 32768, "pair q8 f16pv smem fits 3 CTAs/SM (<= 32 KiB)");
static_assert(NWARP * 16 * Smem3PairQ8F16Pv::OSTRIDE * 4 <= NWARP * Smem3PairQ8F16Pv::WARP_STAGE,
              "pair q8 f16pv merge fits stage");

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

// INT8 KV finite-scale guard on read (#1999): non-finite FP16 scales (Inf/NaN) read as 0.0f so 0 * Inf != NaN.
__device__ __forceinline__ uint16_t kv_q8_finite_hbits(uint16_t h) {
    return (h & 0x7c00u) == 0x7c00u ? 0u : h;
}
__device__ __forceinline__ __half kv_q8_finite_half(uint16_t h) {
    return __ushort_as_half(kv_q8_finite_hbits(h));
}
__device__ __forceinline__ __half kv_q8_finite_h(__half h) {
    return kv_q8_finite_half(__half_as_ushort(h));
}
__device__ __forceinline__ float kv_q8_finite_hf(__half h) {
    return __half2float(kv_q8_finite_h(h));
}

__device__ __forceinline__ uint32_t pack_h2(float lo, float hi) {
    const __half2 h = __floats2half2_rn(lo, hi);
    return *reinterpret_cast<const uint32_t*>(&h);
}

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
__device__ __forceinline__ void ldsm_x2(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(r[0]), "=r"(r[1]) : "r"(a));
}
__device__ __forceinline__ void ldsm_x4_t(uint32_t* r, unsigned a) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\n"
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
prompt_attn_pair_q8_f16pv_kernel(QsaPairQ8F16PvArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3PairQ8F16Pv& S = *reinterpret_cast<Smem3PairQ8F16Pv*>(smem_raw);

    const int pair_idx = static_cast<int>(blockIdx.x);
    const int kvh = static_cast<int>(blockIdx.y);
    const int q0 = pair_idx * 2;
    const int q1 = q0 + 1;
    const bool has_q1 = (q1 < a.rows);
    constexpr int G = 8;
    const int n_head = a.n_head;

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

    // Stage q0 into rows 0..7 and q1 (or 0.0f when !has_q1) into rows 8..15 using q_position(d).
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

    unsigned char* const stg = &S.stage[warp][0];
    unsigned char* const buf0 = stg;
    unsigned char* const buf1 = stg + Smem3PairQ8F16Pv::HALF_CODE;
    unsigned char* const sc0_b = stg + 2 * Smem3PairQ8F16Pv::HALF_CODE;
    unsigned char* const sc1_b = sc0_b + Smem3PairQ8F16Pv::SC_BYTES;
    const __half* const ksc = reinterpret_cast<const __half*>(sc0_b);
    const __half* const vsc = reinterpret_cast<const __half*>(sc1_b);

    auto row_of = [&](int cell) -> int {
        if (cell < 0) return -1;
        if constexpr (HAS_PFX) {
            return cell;   // ring == 0 enforced by host dispatcher for 2-segment CoW
        } else {
            return a.ring > 0 ? (cell % a.ring) : cell;
        }
    };

    auto issue_half = [&](int r, const int8_t* codes, const int8_t* pfx_codes, int half_idx, unsigned char* dst) {
        if constexpr (!HAS_PFX) (void) pfx_codes;
        const size_t cs_row = a.q8_cs;
        const int c = lane & 7;
        const size_t col_off = (size_t) kvh * HD + (size_t) half_idx * HALF_KROW + (size_t) c * 16;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = 4 * j + (lane >> 3);
            const int rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            if constexpr (HAS_PFX) {
                const bool in_pfx = !ok || (static_cast<int64_t>(rr) < a.pfx_len);
                const int64_t lr = in_pfx ? static_cast<int64_t>(rr) : (static_cast<int64_t>(rr) - a.pfx_len);
                const int8_t* src = in_pfx ? pfx_codes : codes;
                const size_t off = ok ? (static_cast<size_t>(lr) * cs_row + col_off) : 0u;
                cp_async_zfill<16>(dst + swz16(row, HALF_KROW, c), src + off, ok);
            } else {
                const size_t off = ok ? (static_cast<size_t>(rr) * cs_row + col_off) : 0u;
                cp_async_zfill<16>(dst + swz16(row, HALF_KROW, c), codes + off, ok);
            }
        }
    };

    auto issue_sc = [&](int r, const uint16_t* scales, const uint16_t* pfx_scales, unsigned char* dst_sc) {
        if constexpr (!HAS_PFX) (void) pfx_scales;
        if (lane < 16) {
            const bool ok = r >= 0;
            if constexpr (HAS_PFX) {
                const bool in_pfx = !ok || (static_cast<int64_t>(r) < a.pfx_len);
                const int64_t lr = in_pfx ? static_cast<int64_t>(r) : (static_cast<int64_t>(r) - a.pfx_len);
                const uint16_t* ssrc = in_pfx ? pfx_scales : scales;
                const size_t soff = ok ? (static_cast<size_t>(lr) * a.q8_ss + (size_t) kvh * NSC_Q8) : 0u;
                cp_async_zfill<16>(dst_sc + lane * 16, ssrc + soff, ok);
            } else {
                const size_t soff = ok ? (static_cast<size_t>(r) * a.q8_ss + (size_t) kvh * NSC_Q8) : 0u;
                cp_async_zfill<16>(dst_sc + lane * 16, scales + soff, ok);
            }
        }
    };

    // 64 FP16x2 accumulator regs (half of FP32-acc 128 regs) -> REG:168, STACK:0, LOCAL:0 -> 3 CTAs/SM.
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

    int r_cur = has_cur ? row_of(cur_cell) : -1;
    int r_next = has_next ? row_of(next_cell) : -1;

    if (has_cur) {
        issue_half(r_cur, a.k_qs, a.pfx_k_qs, 0, buf0);
        issue_sc(r_cur, a.k_sc, a.pfx_k_sc, sc0_b);
    }
    cp_async_commit();
    if (has_cur) {
        issue_half(r_cur, a.k_qs, a.pfx_k_qs, 1, buf1);
    }
    cp_async_commit();

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_mat2 = lane >> 4;
    const float NEG = neg_inf();

    while (has_cur) {
        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;

        // K half 0 (dims 0..127, scale groups g = 0..3)
        cp_async_wait<1>();
        __syncwarp();
#pragma unroll
        for (int g = 0; g < 4; ++g) {
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int kb = g * 2 + kk;
                uint32_t qa[4], rb[2], b[2];
                ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x2(rb, smem_addr(buf0 + swz16(lane & 15, HALF_KROW, kb)));
                widen_codes(rb[0], b[0], b[1]);
                mma16816_f32(acc[0], qa, b);
                widen_codes(rb[1], b[0], b[1]);
                mma16816_f32(acc[1], qa, b);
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
        __syncwarp();
        issue_half(r_cur, a.v_qs, a.pfx_v_qs, 0, buf0);
        issue_sc(r_cur, a.v_sc, a.pfx_v_sc, sc1_b);
        cp_async_commit();

        // K half 1 (dims 128..255, scale groups g = 4..7)
        cp_async_wait<1>();
        __syncwarp();
#pragma unroll
        for (int g = 4; g < 8; ++g) {
            float acc[2][4];
#pragma unroll
            for (int nt = 0; nt < 2; ++nt) acc[nt][0] = acc[nt][1] = acc[nt][2] = acc[nt][3] = 0.0f;
#pragma unroll
            for (int kk = 0; kk < 2; ++kk) {
                const int kb = g * 2 + kk;
                uint32_t qa[4], rb[2], b[2];
                ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x2(rb, smem_addr(buf1 + swz16(lane & 15, HALF_KROW, kb - 8)));
                widen_codes(rb[0], b[0], b[1]);
                mma16816_f32(acc[0], qa, b);
                widen_codes(rb[1], b[0], b[1]);
                mma16816_f32(acc[1], qa, b);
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
        __syncwarp();
        issue_half(r_cur, a.v_qs, a.pfx_v_qs, 1, buf1);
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

        // Overflow-safe uniform re-anchoring (#1615): l > 128 triggers nm += 4 (dividing l by 16), keeping
        // per-warp row sum l <= 144 across all 4 lid lanes (+16 max per tile) so FP16 accumulator oh
        // stays below 65504 without extra accumulator registers.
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

        // V half 0 (dims 0..127) + V scales scan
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
#pragma unroll
        for (int db = 0; db < 8; db += 2) {
            uint32_t r[4];
            ldsm_x4_t(r, smem_addr(buf0 + swz16(v_row, HALF_KROW, db + v_mat2)));
            const int g = db >> 1;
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
                mma16816_f16(oh[db + h][0], pa, be);
                mma16816_f16(oh[db + h][1], pa, bo);
            }
        }
        __syncwarp();
        if (has_next) {
            issue_half(r_next, a.k_qs, a.pfx_k_qs, 0, buf0);
            issue_sc(r_next, a.k_sc, a.pfx_k_sc, sc0_b);
        }
        cp_async_commit();

        // V half 1 (dims 128..255)
        cp_async_wait<1>();
        __syncwarp();
#pragma unroll
        for (int db = 8; db < 16; db += 2) {
            uint32_t r[4];
            ldsm_x4_t(r, smem_addr(buf1 + swz16(v_row, HALF_KROW, (db - 8) + v_mat2)));
            const int g = db >> 1;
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
                mma16816_f16(oh[db + h][0], pa, be);
                mma16816_f16(oh[db + h][1], pa, bo);
            }
        }
        __syncwarp();
        if (has_next) {
            issue_half(r_next, a.k_qs, a.pfx_k_qs, 1, buf1);
        }
        cp_async_commit();

        has_cur = has_next;
        r_cur = r_next;
        cur_m0 = next_m0;
        cur_m1 = next_m1;
        if (has_cur) {
            has_next = pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, next_cell, next_m0, next_m1);
            r_next = has_next ? row_of(next_cell) : -1;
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

    float* const mrg = reinterpret_cast<float*>(&S.stage[0][0]);
    constexpr int PASSES = Smem3PairQ8F16Pv::PASSES;
    constexpr int OSTRIDE = Smem3PairQ8F16Pv::OSTRIDE;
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
            const float2 e0_f = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][0][0]));
            const float2 o0_f = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][1][0]));
            float* const r0 = mrg + ((size_t) warp * 16 + gid) * OSTRIDE;
            *reinterpret_cast<float4*>(r0 + dl) = make_float4(e0_f.x * f0, o0_f.x * f0, e0_f.y * f0, o0_f.y * f0);
            if (has_q1) {
                const float2 e1_f = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][0][1]));
                const float2 o1_f = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][1][1]));
                float* const r1 = mrg + ((size_t) warp * 16 + gid + 8) * OSTRIDE;
                *reinterpret_cast<float4*>(r1 + dl) = make_float4(e1_f.x * f1, o1_f.x * f1, e1_f.y * f1, o1_f.y * f1);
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
                const float4 g_v = load_qg4(qf, (size_t) h * (2 * HD) + d, a.qg_bf16);
                out_v = make_float4(gate_fast(out_v.x, g_v.x), gate_fast(out_v.y, g_v.y),
                                    gate_fast(out_v.z, g_v.z), gate_fast(out_v.w, g_v.w));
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
bool launch_prompt_pair_q8_f16pv(const QsaPairQ8F16PvArgs& a, int dev, cudaStream_t st) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(Smem3PairQ8F16Pv);
    if (!opt_in_smem_once(dev, done, prompt_attn_pair_q8_f16pv_kernel<GATE, HAS_PFX>, bytes)) return false;
    const size_t hq = static_cast<size_t>(a.n_head) * HD;
    // Keep chunk size even so only the very last chunk can have an odd tail row.
    constexpr int kMaxChunkRows = 65535 * 2;
    for (int q0 = 0; q0 < a.rows; q0 += kMaxChunkRows) {
        const int nb = std::min(a.rows - q0, kMaxChunkRows);
        const int pairs = (nb + 1) >> 1;
        QsaPairQ8F16PvArgs sub = a;
        sub.q = a.q + static_cast<size_t>(q0) * hq;
        if (a.out) sub.out = a.out + static_cast<size_t>(q0) * hq;
        if (a.qg) sub.qg = qg_ptr_offset(a.qg, static_cast<size_t>(q0) * (2 * hq), a.qg_bf16);
        if (a.q8_out) sub.q8_out = reinterpret_cast<QB*>(a.q8_out) + static_cast<size_t>(q0) * (hq / 32);
        sub.sel_ids = a.sel_ids + static_cast<size_t>(q0) * a.sel_cap;
        sub.sel_count = a.sel_count + q0;
        sub.rows = nb;
        sub.q8p_row_off = a.q8p_row_off + q0;
        prompt_attn_pair_q8_f16pv_kernel<GATE, HAS_PFX>
            <<<dim3(static_cast<unsigned>(pairs), static_cast<unsigned>(a.n_kv)), THREADS, bytes, st>>>(sub);
    }
    checked_launch("prompt_attn_pair_q8_f16pv_kernel");
    return true;
}

}  // namespace

bool q4_qsa_pair_q8_f16pv_enabled() noexcept {
    const int ov = g_qsa_pair_q8_f16pv_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return cuda_detail::active_cuda_tier_defaults().cuda_qsa_pair_q8_f16pv;
}

void q4_qsa_pair_q8_f16pv_override(int mode) noexcept {
    g_qsa_pair_q8_f16pv_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_release);
}

bool q4_qsa_dispatch_pair_q8_f16pv(const QsaPairQ8F16PvArgs& a, bool has_pfx, int dev, void* stream) {
    if (dev < 0 || dev >= 64 || a.rows < 32 || a.n_kv <= 0 || a.n_head <= 0 || a.n_head != a.n_kv * 8 ||
        a.sel_cap <= 0 || a.ring < 0) {
        return false;
    }
    if (!a.q || !a16(a.q) || !a.sel_ids || !a.sel_count) return false;
    if (!a.k_qs || !a.k_sc || !a.v_qs || !a.v_sc) return false;
    if (!a16(a.k_qs) || !a16(a.k_sc) || !a16(a.v_qs) || !a16(a.v_sc)) return false;
    if (a.q8_cs < static_cast<size_t>(a.n_kv) * HD || (a.q8_cs & 31u) != 0u ||
        a.q8_ss != (a.q8_cs >> 5) || (a.q8_ss & 7u) != 0u) {
        return false;
    }
    if (a.out && !a16(a.out)) return false;
    if (a.qg && !a16(a.qg)) return false;
    if (a.q8_out && !a.qg) return false;
    if (a.q8p_codes || a.q8p_scales) {
        if (!a.qg || a.q8_out != nullptr) return false;
        if (!a.q8p_codes || !a.q8p_scales || !a16(a.q8p_codes) ||
            (reinterpret_cast<uintptr_t>(a.q8p_scales) & 3u) != 0u) {
            return false;
        }
        if (a.q8p_row_off < 0 ||
            a.q8p_sc_ld < static_cast<int64_t>(a.q8p_row_off) + static_cast<int64_t>(a.rows)) {
            return false;
        }
    }
    if (has_pfx) {
        if (a.ring != 0 || a.pfx_len <= 0) return false;
        if (!a.pfx_k_qs || !a.pfx_k_sc || !a.pfx_v_qs || !a.pfx_v_sc) return false;
        if (!a16(a.pfx_k_qs) || !a16(a.pfx_k_sc) || !a16(a.pfx_v_qs) || !a16(a.pfx_v_sc)) return false;
    }
    const cudaStream_t st = cs(stream);
    if (has_pfx) {
        return (a.qg != nullptr) ? launch_prompt_pair_q8_f16pv<true, true>(a, dev, st)
                                 : launch_prompt_pair_q8_f16pv<false, true>(a, dev, st);
    }
    return (a.qg != nullptr) ? launch_prompt_pair_q8_f16pv<true, false>(a, dev, st)
                             : launch_prompt_pair_q8_f16pv<false, false>(a, dev, st);
}

namespace qwen4_preload_detail {
void preload_qwen4_qsa_pair_q8_f16pv_cubins() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_pair_q8_f16pv_kernel<true, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_pair_q8_f16pv_kernel<false, false>));
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#endif  // !STRATA_POLY_NO_SM80_CUDA
