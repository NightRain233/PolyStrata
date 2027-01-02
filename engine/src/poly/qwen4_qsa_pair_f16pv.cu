// src/poly/qwen4_qsa_pair_f16pv.cu - 3-CTA/SM FP16-acc PV 2-query paired NVFP4 QSA prompt attention
// (G == 8, HD == 256, Q*K^T FP32-acc, P*V FP16-acc with overflow-safe uniform softmax re-anchoring).
// Compiled in strata_poly_qsa_tc_obj for SM80+: uses 0-bank-conflict ldmatrix.x4 / ldmatrix.x4.trans
// on K/V NVFP4 tiles and exact FP16-exponent E2M1 unpacking with folded 2^7 scale bias.
#if defined(STRATA_POLY_NO_SM80_CUDA)

#include "qwen4_qsa_pair_f16pv.hpp"

namespace strata::poly {

bool q4_qsa_pair_nvfp4_f16pv_enabled() noexcept { return false; }
void q4_qsa_pair_nvfp4_f16pv_override(int) noexcept {}
bool q4_qsa_dispatch_pair_nvfp4_f16pv(const QsaPairNvfp4F16PvArgs&, bool, int, void*) { return false; }
bool q4_qsa_pair_fp16_f16pv_enabled() noexcept { return false; }
void q4_qsa_pair_fp16_f16pv_override(int) noexcept {}
bool q4_qsa_dispatch_pair_fp16_f16pv(const QsaPairFp16F16PvArgs&, int, void*) { return false; }

namespace qwen4_preload_detail {
void preload_qwen4_qsa_pair_f16pv_cubins() noexcept {}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#else  // !STRATA_POLY_NO_SM80_CUDA

#define STRATA_Q81_FASTMATH_DIV 1
#include "qwen4_qsa_pair_f16pv.hpp"
#include "qwen4_qsa_pair_f16pv_sm120.hpp"
#include "cuda_tier_query.hpp"
#include "prefill_q8_fuse_cuda.cuh"
#include "strata/kernels/q8_1_finite.hpp"

#include <cuda_fp16.h>
#include <cuda_fp8.h>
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

void checked_launch(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
    }
}

std::atomic<int> g_qsa_pair_nvfp4_f16pv_override{-1};
std::atomic<int> g_qsa_pair_fp16_f16pv_override{-1};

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

constexpr int F16_CHUNK_D = 64;
constexpr int F16_CROW = F16_CHUNK_D * 2;                     // 128 B (8 16B chunks/row)
constexpr int F16_SLOT_BYTES = TILE * F16_CROW;               // 2048 B per 16x64 FP16 chunk

struct Smem3PairFp16F16Pv {
    static constexpr int SLOTS = 3;
    static constexpr int PASSES = 4;
    static constexpr int OSTRIDE = HD / PASSES + 4;           // 68 floats (272 B, 16B aligned)

    alignas(16) unsigned char q[16 * QROW];                   // 8192 B
    alignas(16) unsigned char stage[NWARP][SLOTS][F16_SLOT_BYTES];   // 24576 B
    float qmax[2][NWARP];
    float mw[NWARP][16];
    float lw[NWARP][16];
};

static_assert(sizeof(Smem3PairFp16F16Pv) <= 33 * 1024, "pair fp16 f16pv smem fits 3 CTAs/SM (99 KiB <= 100 KiB)");
static_assert(NWARP * 16 * Smem3PairFp16F16Pv::OSTRIDE * 4 <= sizeof(Smem3PairFp16F16Pv::stage),
              "pair fp16 f16pv merge fits stage");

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
    // Fold 2^7 into qdown (remaining 2^7 lives in decode_nvfp4_scales) to undo the 2^-14 raw E2M1 bias.
    const float qup0 = ldexpf(1.0f, 14 - qe0);
    const float qdown0 = ldexpf(a.scale_log2, qe0 - 7);
    const float qup1 = ldexpf(1.0f, 14 - qe1);
    const float qdown1 = ldexpf(a.scale_log2, qe1 - 7);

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

    // 64 FP16x2 accumulator regs (8 32-dim chunks x 4 nibble offsets x 2 query halves) -> 3 CTAs/SM.
    uint32_t oh[8][4][2];
#pragma unroll
    for (int c = 0; c < 8; ++c)
#pragma unroll
        for (int j = 0; j < 4; ++j) oh[c][j][0] = oh[c][j][1] = 0u;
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
    const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_sub = (lane >> 4) << 4;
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
                    mma16816_f32(score[0], qa, b0);
                    mma16816_f32(score[1], qa, b1);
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
                    mma16816_f32(score_odd[0], qa, b0);
                    mma16816_f32(score_odd[1], qa, b1);
                }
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
            for (int c = 0; c < 8; ++c)
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    const __half2 t0 = __hmul2(*reinterpret_cast<const __half2*>(&oh[c][j][0]), h_al0);
                    const __half2 t1 = __hmul2(*reinterpret_cast<const __half2*>(&oh[c][j][1]), h_al1);
                    oh[c][j][0] = *reinterpret_cast<const uint32_t*>(&t0);
                    oh[c][j][1] = *reinterpret_cast<const uint32_t*>(&t1);
                }
        }

        cp_async_wait<1>();
        __syncwarp();
        decode_nvfp4_scales(stg + VOFF);
        // Fold remaining 2^7 into P (2^7 already in vsc, 2^-14 in raw E2M1) so oh keeps exact scale.
        uint32_t pa[4];
        pa[0] = pack_h2(pr[0][0] * 128.0f, pr[0][1] * 128.0f);
        pa[1] = pack_h2(pr[0][2] * 128.0f, pr[0][3] * 128.0f);
        pa[2] = pack_h2(pr[1][0] * 128.0f, pr[1][1] * 128.0f);
        pa[3] = pack_h2(pr[1][2] * 128.0f, pr[1][3] * 128.0f);
        const int key = 2 * lid;
#pragma unroll
        for (int q = 0; q < 4; ++q) {
            uint32_t vr[4];
            ldsm_x4_t(vr, smem_addr(v_s + NV4_RAW_OFF + v_row * NV4_ROWB + q * 32 + v_sub));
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
                    mma16816_f16(oh[c][j], pa, b);
                }
            }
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
    constexpr int PC = 8 / PASSES;    // 2 32-dim chunks/pass
    const int n_rows_out = has_q1 ? 16 : 8;
    const int total_i = n_rows_out * (PD / 4);

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int ci = 0; ci < PC; ++ci) {
            const int c = pass * PC + ci;
            const int dl = 32 * ci + 8 * lid;
            const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[c][0][0]));
            const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[c][1][0]));
            const float2 d2 = __half22float2(*reinterpret_cast<const __half2*>(&oh[c][2][0]));
            const float2 d3 = __half22float2(*reinterpret_cast<const __half2*>(&oh[c][3][0]));
            float* const r0 = mrg + ((size_t) warp * 16 + gid) * OSTRIDE + dl;
            *reinterpret_cast<float4*>(r0) = make_float4(d0.x * f0, d1.x * f0, d2.x * f0, d3.x * f0);
            *reinterpret_cast<float4*>(r0 + 4) = make_float4(d0.y * f0, d1.y * f0, d2.y * f0, d3.y * f0);
            if (has_q1) {
                const float2 e0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[c][0][1]));
                const float2 e1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[c][1][1]));
                const float2 e2 = __half22float2(*reinterpret_cast<const __half2*>(&oh[c][2][1]));
                const float2 e3 = __half22float2(*reinterpret_cast<const __half2*>(&oh[c][3][1]));
                float* const r1 = mrg + ((size_t) warp * 16 + gid + 8) * OSTRIDE + dl;
                *reinterpret_cast<float4*>(r1) = make_float4(e0.x * f1, e1.x * f1, e2.x * f1, e3.x * f1);
                *reinterpret_cast<float4*>(r1 + 4) = make_float4(e0.y * f1, e1.y * f1, e2.y * f1, e3.y * f1);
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

template <bool GATE>
__global__ void __launch_bounds__(THREADS, 3)
prompt_attn_pair_fp16_f16pv_kernel(QsaPairFp16F16PvArgs a) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    extern __shared__ __align__(16) unsigned char smem_raw[];
    Smem3PairFp16F16Pv& S = *reinterpret_cast<Smem3PairFp16F16Pv*>(smem_raw);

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

    auto row_of = [&](int cell) -> long long {
        if (cell < 0) return -1LL;
        return a.ring > 0 ? static_cast<long long>(cell % a.ring) : static_cast<long long>(cell);
    };

    auto issue_f16_chunk = [&](long long r, const uint16_t* pool, int ch, unsigned char* dst) {
        const int col_base = ch * F16_CHUNK_D;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int row = 4 * j + (lane >> 3);
            const int c = lane & 7;
            const long long rr = __shfl_sync(0xffffffffu, r, row);
            const bool ok = rr >= 0;
            const size_t off = ok ? (((size_t) rr * n_kv + kvh) * HD + col_base + c * 8) : 0;
            cp_async_zfill<16>(dst + swz16(row, F16_CROW, c), pool + off, ok);
        }
    };

    uint32_t oh[16][2][2];
#pragma unroll
    for (int b = 0; b < 16; ++b) {
        oh[b][0][0] = oh[b][0][1] = 0u;
        oh[b][1][0] = oh[b][1][1] = 0u;
    }
    float m0 = neg_inf(), m1 = neg_inf(), l0 = 0.0f, l1 = 0.0f;

    int cur_cell = -1, next_cell = -1;
    uint32_t cur_m0 = 0u, cur_m1 = 0u, next_m0 = 0u, next_m1 = 0u;
    bool has_cur = pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, cur_cell, cur_m0, cur_m1);
    bool has_next = has_cur ? pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, next_cell, next_m0, next_m1)
                            : false;

    long long r_cur = has_cur ? row_of(cur_cell) : -1LL;
    long long r_next = has_next ? row_of(next_cell) : -1LL;

    int s0 = 0, s1 = 1, s2 = 2;
    auto adv_slot = [&]() {
        const int tmp = s0;
        s0 = s1;
        s1 = s2;
        s2 = tmp;
    };
    if (has_cur) {
        issue_f16_chunk(r_cur, a.k_f16, 0, stg + s0 * F16_SLOT_BYTES);
        cp_async_commit();
        issue_f16_chunk(r_cur, a.k_f16, 1, stg + s1 * F16_SLOT_BYTES);
        cp_async_commit();
    }

    const int a_mat = lane >> 3, a_row = (lane & 7) + ((a_mat & 1) << 3);
    const int k_row = (lane & 7) + ((lane >> 4) << 3), k_half = (lane >> 3) & 1;
    const int v_row = (lane & 7) + (((lane >> 3) & 1) << 3), v_half = lane >> 4;
    const float NEG = neg_inf();

    while (has_cur) {
        float score[2][4];
#pragma unroll
        for (int nt = 0; nt < 2; ++nt) score[nt][0] = score[nt][1] = score[nt][2] = score[nt][3] = 0.0f;

#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            cp_async_wait<1>();
            __syncwarp();
            if (ch < 2) issue_f16_chunk(r_cur, a.k_f16, ch + 2, stg + s2 * F16_SLOT_BYTES);
            else issue_f16_chunk(r_cur, a.v_f16, ch - 2, stg + s2 * F16_SLOT_BYTES);
            cp_async_commit();

            const unsigned char* const k_slot = stg + s0 * F16_SLOT_BYTES;
#pragma unroll
            for (int kk = 0; kk < 4; ++kk) {
                const int kb = ch * 4 + kk;
                uint32_t qa[4], kb_reg[4];
                ldsm_x4(qa, smem_addr(S.q + swz16(a_row, QROW, 2 * kb + (a_mat >> 1))));
                ldsm_x4(kb_reg, smem_addr(k_slot + swz16(k_row, F16_CROW, 2 * kk + k_half)));
                mma16816_f32(score[0], qa, kb_reg);
                mma16816_f32(score[1], qa, kb_reg + 2);
            }
            __syncwarp();
            adv_slot();
        }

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

        // Uniform re-anchoring (l > 64 -> nm += 4, dividing l by 16 via exact FP16 power-of-two)
        // keeps per-warp l <= 80 so FP16 accumulator oh stays finite up to |V| <= 818 under flat attention.
        float nm0 = fmaxf(m0, bm0);
        float nm1 = fmaxf(m1, bm1);
        if (l0 > 64.0f && nm0 != NEG) nm0 += 4.0f;
        if (l1 > 64.0f && nm1 != NEG) nm1 += 4.0f;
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
                    const __half2 t0 = __hmul2(*reinterpret_cast<const __half2*>(&oh[b][h][0]), h_al0);
                    const __half2 t1 = __hmul2(*reinterpret_cast<const __half2*>(&oh[b][h][1]), h_al1);
                    oh[b][h][0] = *reinterpret_cast<const uint32_t*>(&t0);
                    oh[b][h][1] = *reinterpret_cast<const uint32_t*>(&t1);
                }
        }

        uint32_t pa[4];
        pa[0] = pack_h2(pr[0][0], pr[0][1]);
        pa[1] = pack_h2(pr[0][2], pr[0][3]);
        pa[2] = pack_h2(pr[1][0], pr[1][1]);
        pa[3] = pack_h2(pr[1][2], pr[1][3]);

#pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            cp_async_wait<1>();
            __syncwarp();
            if (ch < 2) {
                issue_f16_chunk(r_cur, a.v_f16, ch + 2, stg + s2 * F16_SLOT_BYTES);
            } else if (has_next) {
                issue_f16_chunk(r_next, a.k_f16, ch - 2, stg + s2 * F16_SLOT_BYTES);
            }
            cp_async_commit();

            const unsigned char* const v_slot = stg + s0 * F16_SLOT_BYTES;
#pragma unroll
            for (int c = 0; c < 8; c += 2) {
                uint32_t vr[4];
                ldsm_x4_t(vr, smem_addr(v_slot + swz16(v_row, F16_CROW, c + v_half)));
                mma16816_f16(oh[ch * 4 + (c >> 1)][0], pa, vr);
                mma16816_f16(oh[ch * 4 + (c >> 1)][1], pa, vr + 2);
            }
            __syncwarp();
            adv_slot();
        }

        r_cur = r_next;
        has_cur = has_next;
        cur_m0 = next_m0;
        cur_m1 = next_m1;
        if (has_cur) {
            has_next = pair_next_merged_tile(ids0, ids1, p0, e0, p1, e1, lane, next_cell, next_m0, next_m1);
            r_next = has_next ? row_of(next_cell) : -1LL;
        }
    }
    cp_async_wait<0>();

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
    constexpr int PASSES = Smem3PairFp16F16Pv::PASSES;
    constexpr int OSTRIDE = Smem3PairFp16F16Pv::OSTRIDE;
    constexpr int PD = HD / PASSES;   // 64 dims/pass
    constexpr int PB = 16 / PASSES;   // 4 16-dim blocks/pass
    const int n_rows_out = has_q1 ? 16 : 8;
    const int total_i = n_rows_out * (PD / 4);

#pragma unroll
    for (int pass = 0; pass < PASSES; ++pass) {
        if (pass > 0) __syncthreads();
#pragma unroll
        for (int bi = 0; bi < PB; ++bi) {
            const int b = pass * PB + bi;
#pragma unroll
            for (int h = 0; h < 2; ++h) {
                const int dl = 16 * bi + 8 * h + 2 * lid;
                const float2 d0 = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][h][0]));
                *reinterpret_cast<float2*>(mrg + ((size_t) warp * 16 + gid) * OSTRIDE + dl) =
                    make_float2(d0.x * f0, d0.y * f0);
                if (has_q1) {
                    const float2 d1 = __half22float2(*reinterpret_cast<const __half2*>(&oh[b][h][1]));
                    *reinterpret_cast<float2*>(mrg + ((size_t) warp * 16 + gid + 8) * OSTRIDE + dl) =
                        make_float2(d1.x * f1, d1.y * f1);
                }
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

template <bool GATE>
bool launch_prompt_pair_fp16_f16pv(const QsaPairFp16F16PvArgs& a, int dev, cudaStream_t st) {
    static std::atomic<bool> done[64];
    constexpr size_t bytes = sizeof(Smem3PairFp16F16Pv);
    if (!opt_in_smem_once(dev, done, prompt_attn_pair_fp16_f16pv_kernel<GATE>, bytes)) return false;
    const size_t hq = static_cast<size_t>(a.n_head) * HD;
    constexpr int kMaxChunkRows = 65535 * 2;
    for (int q0 = 0; q0 < a.rows; q0 += kMaxChunkRows) {
        const int nb = std::min(a.rows - q0, kMaxChunkRows);
        const int pairs = (nb + 1) >> 1;
        QsaPairFp16F16PvArgs sub = a;
        sub.q = a.q + static_cast<size_t>(q0) * hq;
        if (a.out) sub.out = a.out + static_cast<size_t>(q0) * hq;
        if (a.qg) sub.qg = qg_ptr_offset(a.qg, static_cast<size_t>(q0) * (2 * hq), a.qg_bf16);
        if (a.q8_out) sub.q8_out = reinterpret_cast<QB*>(a.q8_out) + static_cast<size_t>(q0) * (hq / 32);
        sub.sel_ids = a.sel_ids + static_cast<size_t>(q0) * a.sel_cap;
        sub.sel_count = a.sel_count + q0;
        sub.rows = nb;
        sub.q8p_row_off = a.q8p_row_off + q0;
        prompt_attn_pair_fp16_f16pv_kernel<GATE>
            <<<dim3(static_cast<unsigned>(pairs), static_cast<unsigned>(a.n_kv)), THREADS, bytes, st>>>(sub);
    }
    checked_launch("prompt_attn_pair_fp16_f16pv_kernel");
    return true;
}

}  // namespace

bool q4_qsa_pair_nvfp4_f16pv_enabled() noexcept {
    const int ov = g_qsa_pair_nvfp4_f16pv_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return STRATA_CUDA_TIER_BOOL("cuda_qsa_pair_nvfp4_f16pv");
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

bool q4_qsa_pair_fp16_f16pv_enabled() noexcept {
    const int ov = g_qsa_pair_fp16_f16pv_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return STRATA_CUDA_TIER_BOOL("cuda_qsa_pair_q8_f16pv");
}

void q4_qsa_pair_fp16_f16pv_override(int mode) noexcept {
    g_qsa_pair_fp16_f16pv_override.store(mode < 0 ? -1 : (mode ? 1 : 0), std::memory_order_release);
}

bool q4_qsa_dispatch_pair_fp16_f16pv(const QsaPairFp16F16PvArgs& a, int dev, void* stream) {
    if (dev < 0 || dev >= 64 || a.rows < 2 || a.n_kv <= 0 || a.n_head != a.n_kv * 8 || a.sel_cap <= 0 ||
        !a.k_f16 || !a.v_f16) {
        return false;
    }
    const cudaStream_t st = cs(stream);
    return (a.qg != nullptr) ? launch_prompt_pair_fp16_f16pv<true>(a, dev, st)
                             : launch_prompt_pair_fp16_f16pv<false>(a, dev, st);
}

namespace qwen4_preload_detail {
void preload_qwen4_qsa_pair_f16pv_cubins() noexcept {
    const bool had_err = (cudaPeekAtLastError() != cudaSuccess);
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_pair_nvfp4_f16pv_kernel<true, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_pair_nvfp4_f16pv_kernel<false, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_pair_fp16_f16pv_kernel<true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(prompt_attn_pair_fp16_f16pv_kernel<false>));
    if (!had_err) (void) cudaGetLastError();
    if (q4_qsa_pair_f16pv_sm120_enabled()) q4_qsa_pair_f16pv_sm120_preload();
}
}  // namespace qwen4_preload_detail

}  // namespace strata::poly

#endif  // !STRATA_POLY_NO_SM80_CUDA
