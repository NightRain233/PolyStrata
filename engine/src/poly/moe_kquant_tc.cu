// src/poly/moe_kquant_tc.cu - Opt-in CUDA SM80+ K-quant/IQ4 (Q4_K/Q5_K/Q6_K/IQ4_XS) fused MoE prefill kernels.
//
// Strictly SM80+ portable PTX (cp.async, ldmatrix.m8n8.{x2,x4}, mma.sync.m16n8k32, mma.sync.m16n8k16),
// static SMEM <= 48 KiB (2 CTA/SM, zero opt-in SMEM), zero host sync, zero hot-path cudaMalloc (CUDA Graph safe):
//   - gu_q4k_tc_64_k<N_SB_FIXED>         (128T, TILE_CN=64,  30,016 B SMEM, exact 0-ULP expf SwiGLU+clamp+Q8_1)
//   - gu_q5k_tc_64_k<N_SB_FIXED>         (128T, TILE_CN=64,  34,112 B SMEM, exact 0-ULP expf SwiGLU+clamp+Q8_1)
//   - gu_iq4xs_tc_64_k<N_SB_FIXED>       (128T, TILE_CN=64,  28,960 B SMEM, exact 0-ULP expf SwiGLU+clamp+Q8_1)
//   - dn_q4k_scatter_64_k<N_SB_FIXED, SCATTER>    (128T, TILE_CN=64,  29,760 B SMEM, used when avg rows/expert <= 64)
//   - dn_q5k_scatter_64_k<N_SB_FIXED, SCATTER>    (128T, TILE_CN=64,  33,856 B SMEM, used when avg rows/expert <= 64)
//   - dn_q6k_scatter_64_k<N_SB_FIXED, SCATTER>    (128T, TILE_CN=64,  40,992 B SMEM, used when avg rows/expert <= 64)
//   - dn_iq4xs_scatter_64_k<N_SB_FIXED, SCATTER>  (128T, TILE_CN=64,  28,704 B SMEM, used when avg rows/expert <= 64)
//   - dn_q4k_scatter_128_k<N_SB_FIXED, SCATTER>   (256T, TILE_CN=128, 44,096 B SMEM, used when avg rows/expert > 64)
//   - dn_q5k_scatter_128_k<N_SB_FIXED, SCATTER>   (256T, TILE_CN=128, 46,144 B SMEM, used when avg rows/expert > 64)
//   - dn_q6k_scatter_128_k<SCATTER>               (256T, TILE_CN=128, 47,136 B SMEM, used when avg rows/expert > 64)
//   - dn_iq4xs_scatter_128_k<N_SB_FIXED, SCATTER> (256T, TILE_CN=128, 40,224 B SMEM, used when avg rows/expert > 64)
// SCATTER=true performs weighted atomicAdd via tok_ids/row_w; SCATTER=false stores deterministically via place_ids.
#include "moe_kquant_tc.hpp"

#if defined(STRATA_POLY_NO_SM80_CUDA)

namespace strata::poly::moe_kquant_tc {

bool enabled() noexcept { return false; }
bool ext_enabled() noexcept { return false; }
void set_override(int) noexcept {}
bool device_supported() noexcept { return false; }
bool gu_ok(const Args&) noexcept { return false; }
bool dn_ok(const Args&) noexcept { return false; }
bool dn_scatter_ok(const Args&) noexcept { return false; }
bool run_gu(const Args&, void*, bool) noexcept { return false; }
bool run_dn(const Args&, void*, bool) noexcept { return false; }
bool run_dn_scatter(const Args&, void*, bool) noexcept { return false; }

}  // namespace strata::poly::moe_kquant_tc

namespace strata::poly::qwen4_preload_detail {
void preload_moe_kquant_tc_cubins() noexcept {}
}  // namespace strata::poly::qwen4_preload_detail

#else  // !STRATA_POLY_NO_SM80_CUDA

#include "cuda_tier_query.hpp"
#include "poly_env.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#define GGML_COMMON_DECL_CUDA
#include "strata/quant/strata-quant-common.h"

#include <atomic>
#include <cctype>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>

namespace strata::poly::moe_kquant_tc {
namespace {

constexpr int kTypeQ4K = 12;
constexpr int kTypeQ5K = 13;
constexpr int kTypeQ6K = 14;
constexpr int kTypeIq4xs = 23;

constexpr int kQ4kSbBytes = 144;
constexpr int kQ5kSbBytes = 176;
constexpr int kQ6kSbBytes = 210;
constexpr int kIq4xsSbBytes = 136;

constexpr uint32_t pack_i8x4(int8_t b0, int8_t b1, int8_t b2, int8_t b3) noexcept {
    return static_cast<uint32_t>(static_cast<uint8_t>(b0)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b1)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b2)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b3)) << 24);
}

// Packed two's-complement kvalues_iq4nl[16] = {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}.
constexpr uint32_t kIq4Lut0 = 0xBFAD9881u;
constexpr uint32_t kIq4Lut1 = 0xF6EADDCFu;
constexpr uint32_t kIq4Lut2 = 0x26190D01u;
constexpr uint32_t kIq4Lut3 = 0x71594535u;
static_assert(kIq4Lut0 == pack_i8x4(-127, -104, -83, -65), "kIq4Lut0 must match kvalues_iq4nl[0..3]");
static_assert(kIq4Lut1 == pack_i8x4(-49, -35, -22, -10), "kIq4Lut1 must match kvalues_iq4nl[4..7]");
static_assert(kIq4Lut2 == pack_i8x4(1, 13, 25, 38), "kIq4Lut2 must match kvalues_iq4nl[8..11]");
static_assert(kIq4Lut3 == pack_i8x4(53, 69, 89, 113), "kIq4Lut3 must match kvalues_iq4nl[12..15]");

constexpr int kMaxDevs = 64;
constexpr int kMaxGridY = 65535;

constexpr int kSbVals = 256;
constexpr int kSubVals = 32;
constexpr int kXSubs = 4;
constexpr int kXLd = kXSubs * 8 + 4;        // 36 uint32_t (144 B/row, bank-conflict free for ldmatrix)

// 64-row tile (4M x 1N, 128T) layout constants
constexpr int kTileCn64 = 64;
constexpr int kXdStr64 = kTileCn64 / 2 + 1; // 33 pairs/sub-block
constexpr int kEpStr64 = 33;                // GU epilogue: float[64][33] = 8,448 B
constexpr int kDnEpStr64 = 65;              // DN scatter epilogue: float[64][65] = 16,640 B
constexpr int kQ4kRawStride = 144;          // 9 * 16 B
constexpr int kQ5kRawStride = 176;          // 11 * 16 B
constexpr int kQ6kRawStride64 = 240;        // 15 * 16 B >= max(s_off+210)=224 B (60 words/row -> 0 bank conflicts)
constexpr int kIq4xsRawStride = 144;        // 9 * 16 B >= max(s_off+136)=144 B (36 words/row -> bank-conflict free)

// 128-row tile (2M x 4N, 256T, TILES_A=2) layout constants
constexpr int kTileCn128 = 128;
constexpr int kWLd = kXSubs * 8 + 4;        // 36 uint32_t (144 B/row -> 9,216 B)
constexpr int kWsmStr = 6;                  // 6 float2/row (48 B, 16B-aligned -> 0 bank conflicts on LDS.64, optimal 2-way on STS.64)
constexpr int kWsStr = 5;                   // 5 float/row (odd stride -> 0 bank conflicts, 1,280 B)
constexpr int kXdStr128 = kTileCn128 / 2 + 1; // 65 pairs/sub-block
constexpr int kDnEpStr128 = 65;             // DN scatter epilogue: float[128][65] = 33,280 B
constexpr int kQ6kRawStride128 = 224;       // 14 * 16 B >= max(s_off+210)=224 B

union DnIq4xsSmem128 {
    struct Main {
        alignas(16) uint32_t s_w[64 * kWLd];              //  9,216 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];      // 18,432 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr128];    //  2,080 B
        alignas(16) float    s_ws[64 * kWsStr];           //  1,280 B
        alignas(16) uint8_t  s_raw[64][kIq4xsRawStride];  //  9,216 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[kTileCn128][kDnEpStr128];  // 33,280 B
    } e;
};

union DnQ4kSmem128 {
    struct Main {
        alignas(16) uint32_t s_w[64 * kWLd];            // 9,216 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];    // 18,432 B
        alignas(16) float4   s_xq[kXSubs * kXdStr128];  // 4,160 B
        alignas(16) float2   s_wsm[64 * kWsmStr];       // 3,072 B
        alignas(16) uint8_t  s_raw[64][kQ4kRawStride];  // 9,216 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[kTileCn128][kDnEpStr128];  // 33,280 B
    } e;
};

union DnQ5kSmem128 {
    struct Main {
        alignas(16) uint32_t s_w[64 * kWLd];            // 9,216 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];    // 18,432 B
        alignas(16) float4   s_xq[kXSubs * kXdStr128];  // 4,160 B
        alignas(16) float2   s_wsm[64 * kWsmStr];       // 3,072 B
        alignas(16) uint8_t  s_raw[64][kQ5kRawStride];  // 11,264 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[kTileCn128][kDnEpStr128];  // 33,280 B
    } e;
};

union DnQ6kSmem128 {
    struct Main {
        alignas(16) uint32_t s_w[64 * kWLd];               // 9,216 B
        alignas(16) uint32_t s_x[kTileCn128 * kXLd];       // 18,432 B
        alignas(16) float2   s_wsm[64 * kWsmStr];          // 3,072 B
        alignas(16) uint8_t  s_raw[64][kQ6kRawStride128];  // 14,336 B
        alignas(8)  float2   s_xd[kXSubs * kXdStr128];     // 2,080 B
    } m;
    struct Ep {
        alignas(16) float    s_ep[kTileCn128][kDnEpStr128];  // 33,280 B
    } e;
};

constexpr size_t kSmemGuQ4k64 = 2u * 64u * kQ4kRawStride + kTileCn64 * kXLd * sizeof(uint32_t) +
                                kXSubs * kXdStr64 * sizeof(float4) + kTileCn64 * sizeof(int);
constexpr size_t kSmemGuQ5k64 = 2u * 64u * kQ5kRawStride + kTileCn64 * kXLd * sizeof(uint32_t) +
                                kXSubs * kXdStr64 * sizeof(float4) + kTileCn64 * sizeof(int);
constexpr size_t kSmemGuIq4xs64 = 2u * 64u * kIq4xsRawStride + kTileCn64 * kXLd * sizeof(uint32_t) +
                                  kXSubs * kXdStr64 * sizeof(float2) + kTileCn64 * sizeof(int);
constexpr size_t kSmemDnQ4k64 = 2u * 64u * kQ4kRawStride + kTileCn64 * kXLd * sizeof(uint32_t) +
                                kXSubs * kXdStr64 * sizeof(float4);
constexpr size_t kSmemDnQ5k64 = 2u * 64u * kQ5kRawStride + kTileCn64 * kXLd * sizeof(uint32_t) +
                                kXSubs * kXdStr64 * sizeof(float4);
constexpr size_t kSmemDnQ6k64 = 2u * 64u * kQ6kRawStride64 + kTileCn64 * kXLd * sizeof(uint32_t) +
                                kXSubs * kXdStr64 * sizeof(float2);
constexpr size_t kSmemDnIq4xs64 = 2u * 64u * kIq4xsRawStride + kTileCn64 * kXLd * sizeof(uint32_t) +
                                  kXSubs * kXdStr64 * sizeof(float2);
constexpr size_t kSmemDnQ4k128 = sizeof(DnQ4kSmem128);
constexpr size_t kSmemDnQ5k128 = sizeof(DnQ5kSmem128);
constexpr size_t kSmemDnQ6k128 = sizeof(DnQ6kSmem128);
constexpr size_t kSmemDnIq4xs128 = sizeof(DnIq4xsSmem128);

static_assert(sizeof(block_q4_K) == kQ4kSbBytes, "block_q4_K must be 144 bytes");
static_assert(sizeof(block_q5_K) == kQ5kSbBytes, "block_q5_K must be 176 bytes");
static_assert(sizeof(block_q6_K) == kQ6kSbBytes, "block_q6_K must be 210 bytes");
static_assert(sizeof(block_iq4_xs) == kIq4xsSbBytes, "block_iq4_xs must be 136 bytes");

static_assert(kSmemGuQ4k64 == 30016u && kSmemGuQ4k64 <= 49152u, "gu_q4k_64 SMEM must be <= 48 KiB");
static_assert(kSmemGuQ5k64 == 34112u && kSmemGuQ5k64 <= 49152u, "gu_q5k_64 SMEM must be <= 48 KiB");
static_assert(kSmemGuIq4xs64 == 28960u && kSmemGuIq4xs64 <= 49152u, "gu_iq4xs_64 SMEM must be <= 48 KiB");
static_assert(kSmemDnQ4k64 == 29760u && kSmemDnQ4k64 <= 49152u, "dn_q4k_64 SMEM must be <= 48 KiB");
static_assert(kSmemDnQ5k64 == 33856u && kSmemDnQ5k64 <= 49152u, "dn_q5k_64 SMEM must be <= 48 KiB");
static_assert(kSmemDnQ6k64 == 40992u && kSmemDnQ6k64 <= 49152u, "dn_q6k_64 SMEM must be <= 48 KiB");
static_assert(kSmemDnIq4xs64 == 28704u && kSmemDnIq4xs64 <= 49152u, "dn_iq4xs_64 SMEM must be <= 48 KiB");
static_assert(kSmemDnQ4k128 == 44096u && kSmemDnQ4k128 <= 49152u, "dn_q4k_128 SMEM must be <= 48 KiB");
static_assert(kSmemDnQ5k128 == 46144u && kSmemDnQ5k128 <= 49152u, "dn_q5k_128 SMEM must be <= 48 KiB");
static_assert(kSmemDnQ6k128 == 47136u && kSmemDnQ6k128 <= 49152u, "dn_q6k_128 SMEM must be <= 48 KiB");
static_assert(kSmemDnIq4xs128 == 40224u && kSmemDnIq4xs128 <= 49152u, "dn_iq4xs_128 SMEM must be <= 48 KiB");

static_assert(kTileCn64 * kEpStr64 * sizeof(float) <= 64u * kQ4kRawStride, "gu_q4k epilogue must fit s_raw[0]");
static_assert(kTileCn64 * kEpStr64 * sizeof(float) <= 64u * kQ5kRawStride, "gu_q5k epilogue must fit s_raw[0]");
static_assert(kTileCn64 * kEpStr64 * sizeof(float) <= 64u * kIq4xsRawStride, "gu_iq4xs epilogue must fit s_raw[0]");
static_assert(kTileCn64 * kDnEpStr64 * sizeof(float) <= 2u * 64u * kQ4kRawStride, "dn_q4k_64 epilogue must fit s_raw");
static_assert(kTileCn64 * kDnEpStr64 * sizeof(float) <= 2u * 64u * kQ5kRawStride, "dn_q5k_64 epilogue must fit s_raw");
static_assert(kTileCn64 * kDnEpStr64 * sizeof(float) <= 2u * 64u * kQ6kRawStride64, "dn_q6k_64 epilogue must fit s_raw");
static_assert(kTileCn64 * kDnEpStr64 * sizeof(float) <= 2u * 64u * kIq4xsRawStride, "dn_iq4xs_64 epilogue must fit s_raw");

std::atomic<int> g_override{-1};
std::atomic<int> g_dev_supported[kMaxDevs]{};  // 0 = unknown, 1 = unsupported, 2 = supported

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

bool parse_env_on(const char* v) noexcept {
    if (!v || !*v) return false;
    if (std::strcmp(v, "1") == 0) return true;
    auto eq_ci = [](const char* a, const char* b) {
        while (*a && *b) {
            if (std::tolower(static_cast<unsigned char>(*a)) != std::tolower(static_cast<unsigned char>(*b))) {
                return false;
            }
            ++a;
            ++b;
        }
        return *a == '\0' && *b == '\0';
    };
    return eq_ci(v, "true") || eq_ci(v, "on");
}

bool tier_or_env_enabled(bool want_ext) noexcept {
    if (const char* v = strata::poly::env::env_nonempty_str("STRATA_POLY_CUDA_MOE_KQUANT_TC")) {
        const bool on = parse_env_on(v);
        if (on) {
            static std::atomic<bool> logged{false};
            if (!logged.exchange(true, std::memory_order_relaxed)) {
                std::fprintf(stderr, "[strata-poly] moe_kquant_tc: enabled (opt-in, SM80+ K-quant/IQ4 TC)\n");
            }
        }
        return on;
    }
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const bool base = STRATA_CUDA_TIER_BOOL("cuda_moe_kquant_tc");
    return want_ext ? (base && STRATA_CUDA_TIER_BOOL("cuda_moe_kquant_tc_ext")) : base;
#else
    (void) want_ext;
    return false;
#endif
}

bool dn_strip_order_enabled() noexcept {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    return cuda_detail::cuda_autotune_enabled() &&
           STRATA_CUDA_TIER_BOOL("cuda_moe_kquant_dn_strip");
#else
    return false;
#endif
}

bool report_cuda_err(const char* where) noexcept {
    const cudaError_t e = cudaGetLastError();
    if (e != cudaSuccess) {
        std::fprintf(stderr, "[strata-poly] moe_kquant_tc: %s failed: %s\n", where, cudaGetErrorString(e));
        return false;
    }
    return true;
}

// ---- GPU plan kernel (1 block x 256 threads, zero host sync, TILE_CN = 64 or 128) ----
template <int TILE_CN>
__global__ void __launch_bounds__(256) plan_groups_k(
    const int32_t* __restrict__ bounds,
    int n_cached,
    int rc,
    GroupDesc* __restrict__ out_groups,
    int max_groups) {
    static_assert(TILE_CN == 64 || TILE_CN == 128, "TILE_CN must be 64 or 128");
    constexpr int kShift = (TILE_CN == 128) ? 7 : 6;
    __shared__ int s_wsum[8];
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;

    int base = 0;
    for (int e0 = 0; e0 < n_cached; e0 += 256) {
        const int g = e0 + tid;
        int start = 0;
        int cnt = 0;
        int n_grp = 0;
        if (g < n_cached) {
            int s = bounds[g];
            int en = bounds[g + 1];
            if (s < 0) s = 0;
            if (en > rc) en = rc;
            if (en > s) {
                start = s;
                cnt = en - s;
                n_grp = (cnt + (TILE_CN - 1)) >> kShift;
            }
        }

        int inc = n_grp;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += up;
        }
        if (lane == 31) s_wsum[warp] = inc;
        __syncthreads();

        if (warp == 0) {
            int wv = (lane < 8) ? s_wsum[lane] : 0;
#pragma unroll
            for (int off = 1; off < 8; off <<= 1) {
                const int up = __shfl_up_sync(0xffffffffu, wv, off);
                if (lane >= off) wv += up;
            }
            if (lane < 8) s_wsum[lane] = wv;
        }
        __syncthreads();

        const int warp_off = (warp > 0) ? s_wsum[warp - 1] : 0;
        const int local_pos = base + warp_off + (inc - n_grp);
        for (int k = 0; k < n_grp; ++k) {
            const int pos = local_pos + k;
            if (pos < max_groups) {
                const int off = k * TILE_CN;
                const int c = (cnt - off > TILE_CN) ? TILE_CN : (cnt - off);
                out_groups[pos] = GroupDesc{g, start + off, c};
            }
        }
        base += s_wsum[7];
        __syncthreads();
    }

    for (int pos = base + tid; pos < max_groups; pos += 256) {
        out_groups[pos] = GroupDesc{0, 0, 0};
    }
}

// ---- GPU token-strip plan kernel for 128-row down scatter (1 block x 256 threads, zero extra global scratch) ----
// Deterministically reorders 128-row down-scatter tiles into 2048-token (16 MiB FP32) strips keyed by
// clamp(tok_ids[group.start] >> 11, 0, 63), preserving (bucket, expert, tile) lexicographic order so
// concurrent SMs scatter into a single L2-resident output strip without extra VRAM or host sync.
constexpr int kDnStripShift = 11;                        // 2048 tokens/strip (16 MiB FP32 at n_embd=2048)
constexpr int kDnStripBucketBits = 6;                    // 64 buckets covering 0..131,071 tokens (clamped outside)
constexpr int kDnStripBuckets = 1 << kDnStripBucketBits;

__device__ __forceinline__ int dn_strip_bucket(int32_t tok) {
    if (tok <= 0) return 0;
    const int b = tok >> kDnStripShift;
    return (b < kDnStripBuckets) ? b : (kDnStripBuckets - 1);
}

__device__ __forceinline__ uint32_t warp_match_strip_bucket(bool active, int b) {
    uint32_t same = __ballot_sync(0xffffffffu, active);
#pragma unroll
    for (int bit = 0; bit < kDnStripBucketBits; ++bit) {
        const bool my_bit = active && (((b >> bit) & 1) != 0);
        const uint32_t m = __ballot_sync(0xffffffffu, my_bit);
        same &= my_bit ? m : ~m;
    }
    return same;
}

template <int TILE_CN>
__global__ void __launch_bounds__(256) plan_groups_dn_strip_k(
    const int32_t* __restrict__ bounds,
    const int32_t* __restrict__ tok_ids,
    int n_cached,
    int rc,
    GroupDesc* __restrict__ out_groups,
    int max_groups) {
    static_assert(TILE_CN == 64 || TILE_CN == 128, "TILE_CN must be 64 or 128");
    constexpr int kShift = (TILE_CN == 128) ? 7 : 6;
    if (!out_groups || max_groups <= 0) return;

    const int tid = threadIdx.x;
    if (!bounds || !tok_ids || n_cached <= 0 || rc <= 0) {
        for (int pos = tid; pos < max_groups; pos += 256) {
            out_groups[pos] = GroupDesc{0, 0, 0};
        }
        return;
    }

    __shared__ int s_bkt_cnt[kDnStripBuckets];
    __shared__ int s_bkt_off[kDnStripBuckets];
    __shared__ int s_warp_bkt[8][kDnStripBuckets];
    __shared__ int s_w0_sum;
    __shared__ int s_total;

    const int warp = tid >> 5;
    const int lane = tid & 31;
    const bool single_chunk = (n_cached <= 256);

    if (tid < kDnStripBuckets) {
        s_bkt_cnt[tid] = 0;
    }
    __syncthreads();

    int start = 0;
    int cnt = 0;
    int n_grp = 0;

    // Pass 1: count tiles per strip bucket (zero atomics via private per-warp SMEM rows).
    for (int e0 = 0; e0 < n_cached; e0 += 256) {
        for (int i = tid; i < 8 * kDnStripBuckets; i += 256) {
            s_warp_bkt[i >> kDnStripBucketBits][i & (kDnStripBuckets - 1)] = 0;
        }
        __syncthreads();

        const int g = e0 + tid;
        start = 0;
        cnt = 0;
        n_grp = 0;
        if (g < n_cached) {
            int s = bounds[g];
            int en = bounds[g + 1];
            if (s < 0) s = 0;
            if (en > rc) en = rc;
            if (en > s) {
                start = s;
                cnt = en - s;
                n_grp = ((cnt - 1) >> kShift) + 1;
            }
        }

        const int rem_e = n_cached - (e0 + warp * 32);
        const int warp_e_cnt = (rem_e <= 0) ? 0 : ((rem_e < 32) ? rem_e : 32);
        for (int src = 0; src < warp_e_cnt; ++src) {
            const int start_s = __shfl_sync(0xffffffffu, start, src);
            const int n_grp_s = __shfl_sync(0xffffffffu, n_grp, src);
            for (int k0 = 0; k0 < n_grp_s; k0 += 32) {
                const int k = k0 + lane;
                const bool active = (k < n_grp_s);
                const int b = active ? dn_strip_bucket(tok_ids[start_s + (k << kShift)]) : -1;
                const uint32_t same = warp_match_strip_bucket(active, b);
                if (active && lane == (__ffs(same) - 1)) {
                    s_warp_bkt[warp][b] += __popc(same);
                }
                __syncwarp();
            }
        }
        __syncthreads();

        if (tid < kDnStripBuckets) {
            int sum = 0;
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                sum += s_warp_bkt[w][tid];
            }
            s_bkt_cnt[tid] += sum;
        }
        __syncthreads();
    }

    // Exclusive prefix sum over kDnStripBuckets (64) buckets using warps 0 and 1.
    if (warp < 2) {
        const int b = warp * 32 + lane;
        const int cnt_b = s_bkt_cnt[b];
        int inc = cnt_b;
#pragma unroll
        for (int off = 1; off < 32; off <<= 1) {
            const int up = __shfl_up_sync(0xffffffffu, inc, off);
            if (lane >= off) inc += up;
        }
        if (warp == 0 && lane == 31) s_w0_sum = inc;
        s_bkt_off[b] = inc - cnt_b;
    }
    __syncthreads();

    if (warp == 1) {
        const int b = 32 + lane;
        const int off_b = s_bkt_off[b] + s_w0_sum;
        s_bkt_off[b] = off_b;
        if (lane == 31) s_total = off_b + s_bkt_cnt[b];
    }
    __syncthreads();

    // Pass 2: emit groups in exact deterministic (bucket, expert, tile) order.
    for (int e0 = 0; e0 < n_cached; e0 += 256) {
        const int rem_e = n_cached - (e0 + warp * 32);
        const int warp_e_cnt = (rem_e <= 0) ? 0 : ((rem_e < 32) ? rem_e : 32);
        if (!single_chunk) {
            for (int i = tid; i < 8 * kDnStripBuckets; i += 256) {
                s_warp_bkt[i >> kDnStripBucketBits][i & (kDnStripBuckets - 1)] = 0;
            }
            __syncthreads();

            const int g = e0 + tid;
            start = 0;
            cnt = 0;
            n_grp = 0;
            if (g < n_cached) {
                int s = bounds[g];
                int en = bounds[g + 1];
                if (s < 0) s = 0;
                if (en > rc) en = rc;
                if (en > s) {
                    start = s;
                    cnt = en - s;
                    n_grp = ((cnt - 1) >> kShift) + 1;
                }
            }

            for (int src = 0; src < warp_e_cnt; ++src) {
                const int start_s = __shfl_sync(0xffffffffu, start, src);
                const int n_grp_s = __shfl_sync(0xffffffffu, n_grp, src);
                for (int k0 = 0; k0 < n_grp_s; k0 += 32) {
                    const int k = k0 + lane;
                    const bool active = (k < n_grp_s);
                    const int b = active ? dn_strip_bucket(tok_ids[start_s + (k << kShift)]) : -1;
                    const uint32_t same = warp_match_strip_bucket(active, b);
                    if (active && lane == (__ffs(same) - 1)) {
                        s_warp_bkt[warp][b] += __popc(same);
                    }
                    __syncwarp();
                }
            }
            __syncthreads();
        }

        if (tid < kDnStripBuckets) {
            const int b = tid;
            int run = s_bkt_off[b];
#pragma unroll
            for (int w = 0; w < 8; ++w) {
                const int wc = s_warp_bkt[w][b];
                s_warp_bkt[w][b] = run;
                run += wc;
            }
            s_bkt_off[b] = run;
        }
        __syncthreads();

        for (int src = 0; src < warp_e_cnt; ++src) {
            const int g_s = e0 + warp * 32 + src;
            const int start_s = __shfl_sync(0xffffffffu, start, src);
            const int cnt_s = __shfl_sync(0xffffffffu, cnt, src);
            const int n_grp_s = __shfl_sync(0xffffffffu, n_grp, src);
            for (int k0 = 0; k0 < n_grp_s; k0 += 32) {
                const int k = k0 + lane;
                const bool active = (k < n_grp_s);
                const int b = active ? dn_strip_bucket(tok_ids[start_s + (k << kShift)]) : -1;
                const uint32_t same = warp_match_strip_bucket(active, b);
                int base_pos = 0;
                if (active) {
                    const int rank = __popc(same & ((1u << lane) - 1u));
                    base_pos = s_warp_bkt[warp][b];
                    const int pos = base_pos + rank;
                    if (pos < max_groups) {
                        const int off = k << kShift;
                        const int c = (cnt_s - off > TILE_CN) ? TILE_CN : (cnt_s - off);
                        out_groups[pos] = GroupDesc{g_s, start_s + off, c};
                    }
                }
                __syncwarp();
                if (active && lane == (__ffs(same) - 1)) {
                    s_warp_bkt[warp][b] = base_pos + __popc(same);
                }
                __syncwarp();
            }
        }
        __syncthreads();
    }

    const int total = s_total;
    for (int pos = total + tid; pos < max_groups; pos += 256) {
        out_groups[pos] = GroupDesc{0, 0, 0};
    }
}

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800

// ---- SM80+ PTX primitives ----
__device__ __forceinline__ void mma_s8_k32_zero(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3,
                                                uint32_t b0, uint32_t b1) {
    asm("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%10,%10,%10};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1), "r"(0));
}

__device__ __forceinline__ void mma_s8_k16_zero(int (&d)[4], uint32_t a0, uint32_t a1, uint32_t b0) {
    asm("mma.sync.aligned.m16n8k16.row.col.s32.s8.s8.s32 "
        "{%0,%1,%2,%3}, {%4,%5}, {%6}, {%7,%7,%7,%7};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a0), "r"(a1), "r"(b0), "r"(0));
}

__device__ __forceinline__ void ldmatrix_x2(uint32_t (&r)[2], const uint32_t* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n"
                 : "=r"(r[0]), "=r"(r[1])
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
}

__device__ __forceinline__ void ldmatrix_x4(uint32_t (&r)[4], const uint32_t* p) {
    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
                 : "=r"(r[0]), "=r"(r[1]), "=r"(r[2]), "=r"(r[3])
                 : "r"(static_cast<uint32_t>(__cvta_generic_to_shared(p))));
}

template <bool USE_CA>
__device__ __forceinline__ void cp_async16_z(void* dst, const void* src, int src_size) {
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(src_size)
                     : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src), "r"(src_size)
                     : "memory");
    }
}

template <bool USE_CA>
__device__ __forceinline__ void cp_async16_full(void* dst, const void* src) {
    if constexpr (USE_CA) {
        asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src)
                     : "memory");
    } else {
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n"
                     :: "r"(static_cast<uint32_t>(__cvta_generic_to_shared(dst))), "l"(src)
                     : "memory");
    }
}

__device__ __forceinline__ void cp_commit() {
    asm volatile("cp.async.commit_group;\n" ::: "memory");
}

template <int N>
__device__ __forceinline__ void cp_wait() {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(N) : "memory");
}

__device__ __forceinline__ uint16_t ld_u16_smem(const uint8_t* p) {
    return *reinterpret_cast<const uint16_t*>(p);
}

__device__ __forceinline__ uint32_t ld_u32_smem(const uint8_t* p) {
    return *reinterpret_cast<const uint32_t*>(p);
}

// Safe 2-byte aligned 32-bit SMEM read for Q6_K (where s_off is even but may be 2 mod 4).
__device__ __forceinline__ uint32_t ld_u32_align2_smem(const uint8_t* p) {
    return static_cast<uint32_t>(ld_u16_smem(p)) | (static_cast<uint32_t>(ld_u16_smem(p + 2)) << 16);
}

// Aligned-word + funnel-shift loader for 4 u32 words at a 2-byte aligned SMEM pointer.
__device__ __forceinline__ void ld_4u32_align2_smem(const uint8_t* p, uint32_t sh, uint32_t (&out)[4]) {
    const uint8_t* const b = p - (sh >> 3);
    const uint32_t w0 = ld_u32_smem(b + 0);
    const uint32_t w1 = ld_u32_smem(b + 4);
    const uint32_t w2 = ld_u32_smem(b + 8);
    const uint32_t w3 = ld_u32_smem(b + 12);
    const uint32_t w4 = sh ? static_cast<uint32_t>(ld_u16_smem(b + 16)) : 0u;
    out[0] = __funnelshift_r(w0, w1, sh);
    out[1] = __funnelshift_r(w1, w2, sh);
    out[2] = __funnelshift_r(w2, w3, sh);
    out[3] = __funnelshift_r(w3, w4, sh);
}

__device__ __forceinline__ float load_f16_smem(const uint8_t* p) {
    return __half2float(__ushort_as_half(ld_u16_smem(p)));
}

// ---- Shared K-quant scale/min & Q6_K helpers ----
struct K4RowPairHdr {
    float d0, dmin0, d1, dmin1;
    uint32_t sc0_0, sc0_1, sc0_2;
    uint32_t sc1_0, sc1_1, sc1_2;
};

__device__ __forceinline__ K4RowPairHdr load_k4_hdr_pair(const uint8_t* p0, const uint8_t* p1) {
    K4RowPairHdr h;
    const uint32_t dm0 = ld_u32_smem(p0);
    const uint32_t dm1 = ld_u32_smem(p1);
    h.d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(dm0 & 0xFFFFu)));
    h.dmin0 = __half2float(__ushort_as_half(static_cast<uint16_t>(dm0 >> 16)));
    h.d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(dm1 & 0xFFFFu)));
    h.dmin1 = __half2float(__ushort_as_half(static_cast<uint16_t>(dm1 >> 16)));
    h.sc0_0 = ld_u32_smem(p0 + 4);
    h.sc0_1 = ld_u32_smem(p0 + 8);
    h.sc0_2 = ld_u32_smem(p0 + 12);
    h.sc1_0 = ld_u32_smem(p1 + 4);
    h.sc1_1 = ld_u32_smem(p1 + 8);
    h.sc1_2 = ld_u32_smem(p1 + 12);
    return h;
}

__device__ __forceinline__ uint32_t k4_sbyte(uint32_t s0, uint32_t s1, uint32_t s2, int j) {
    const int jw = j >> 2;
    return ((jw == 0 ? s0 : (jw == 1 ? s1 : s2)) >> (8 * (j & 3))) & 0xFFu;
}

__device__ __forceinline__ void get_k4_ws_wm(
    float d, float dmin, uint32_t s0, uint32_t s1, uint32_t s2, int ib, float& ws, float& wm) {
    uint32_t sc, m;
    if (ib < 4) {
        sc = k4_sbyte(s0, s1, s2, ib) & 63u;
        m = k4_sbyte(s0, s1, s2, ib + 4) & 63u;
    } else {
        sc = (k4_sbyte(s0, s1, s2, ib + 4) & 15u) | ((k4_sbyte(s0, s1, s2, ib - 4) >> 6) << 4);
        m = (k4_sbyte(s0, s1, s2, ib + 4) >> 4) | ((k4_sbyte(s0, s1, s2, ib) >> 6) << 4);
    }
    ws = d * static_cast<float>(sc);
    wm = -dmin * static_cast<float>(m);
}

__device__ __forceinline__ uint32_t q6k_sub32(uint32_t u6) {
    // Each byte of u6 is in [0, 63]; subtract 32 per byte without cross-byte borrow -> signed int8 in [-32, 31].
    return ((u6 | 0x80808080u) - 0x20202020u) ^ 0x80808080u;
}

// ---- Shared IQ4_XS header & 8-__byte_perm nonlinear codebook lookup ----
struct Iq4xsRowPairHdr {
    float d0, d1;
    uint32_t sh0, sl0;
    uint32_t sh1, sl1;
};

__device__ __forceinline__ Iq4xsRowPairHdr load_iq4xs_hdr_pair(const uint8_t* p0, const uint8_t* p1) {
    Iq4xsRowPairHdr h;
    const uint32_t w0 = ld_u32_smem(p0);
    const uint32_t w1 = ld_u32_smem(p1);
    h.d0 = __half2float(__ushort_as_half(static_cast<uint16_t>(w0 & 0xFFFFu)));
    h.sh0 = w0 >> 16;
    h.sl0 = ld_u32_smem(p0 + 4);
    h.d1 = __half2float(__ushort_as_half(static_cast<uint16_t>(w1 & 0xFFFFu)));
    h.sh1 = w1 >> 16;
    h.sl1 = ld_u32_smem(p1 + 4);
    return h;
}

// Look up 8 4-bit nibbles of `q4` in kvalues_iq4nl[16]: low nibbles (elements 0..3) -> lo4, high nibbles (16..19) -> hi4.
__device__ __forceinline__ void iq4nl_lookup8(uint32_t q4, uint32_t& lo4, uint32_t& hi4) {
    const uint32_t sel = 0x32103210u | ((q4 & 0x88888888u) >> 1);
    const uint32_t l0 = __byte_perm(kIq4Lut0, kIq4Lut1, q4);
    const uint32_t h0 = __byte_perm(kIq4Lut2, kIq4Lut3, q4);
    const uint32_t t0 = __byte_perm(l0, h0, sel);
    const uint32_t q_hi = q4 >> 16;
    const uint32_t l1 = __byte_perm(kIq4Lut0, kIq4Lut1, q_hi);
    const uint32_t h1 = __byte_perm(kIq4Lut2, kIq4Lut3, q_hi);
    const uint32_t t1 = __byte_perm(l1, h1, sel >> 16);
    lo4 = __byte_perm(t0, t1, 0x6420u);
    hi4 = __byte_perm(t0, t1, 0x7531u);
}

// ============================================================================================================
// 64-Row Tile Helpers (128 threads/CTA, 4M x 1N)
// ============================================================================================================

template <int SB_BYTES, int RAW_STRIDE, bool USE_CA>
__device__ __forceinline__ void stage_gu_aligned_sb_64(
    uint8_t (*dst)[RAW_STRIDE],
    const uint8_t* gate_base,
    const uint8_t* up_base,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kChunks = SB_BYTES / 16;  // 9 for Q4_K
    constexpr int kHalfChunks = 32 * kChunks;
    constexpr int kIters = (kHalfChunks + 127) / 128;
    const size_t k_off = static_cast<size_t>(kbx) * SB_BYTES;
    const uint8_t* const g_src0 = gate_base + static_cast<size_t>(r0) * row_bytes + k_off;
    const uint8_t* const u_src0 = up_base + static_cast<size_t>(r0) * row_bytes + k_off;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 128 + tid;
        if (i < kHalfChunks) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            cp_async16_full<USE_CA>(dst[r] + c * 16, g_src0 + static_cast<size_t>(r) * row_bytes + c * 16);
            cp_async16_full<USE_CA>(dst[32 + r] + c * 16, u_src0 + static_cast<size_t>(r) * row_bytes + c * 16);
        }
    }
}

template <bool USE_CA>
__device__ __forceinline__ void stage_gu_iq4xs_sb_64(
    uint8_t (*dst)[kIq4xsRawStride],
    const uint8_t* gate_base,
    const uint8_t* gate_end,
    const uint8_t* up_base,
    const uint8_t* up_end,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kChunks = 9;                        // 9 * 16 = 144 B >= max(s_off + 136) = 144 B
    constexpr int kTotChunks = 64 * kChunks;          // 576 (32 gate rows + 32 up rows)
    constexpr int kIters = (kTotChunks + 127) / 128;  // 5
    const size_t k_off = static_cast<size_t>(kbx) * kIq4xsSbBytes;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 128 + tid;
        if (i < kTotChunks) {
            const int row = i / kChunks;
            const int c = i - row * kChunks;
            const bool is_u = (row >= 32);
            const int r = row & 31;
            const uint8_t* const base = is_u ? up_base : gate_base;
            const uint8_t* const end = is_u ? up_end : gate_end;
            const uint8_t* const src = base + static_cast<size_t>(r0 + r) * static_cast<size_t>(row_bytes) + k_off;
            const uint8_t* const src_aligned =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
            const uint8_t* const cp = src_aligned + static_cast<size_t>(c) * 16u;
            const bool active = (cp < src + kIq4xsSbBytes) && (cp < end);
            int sz = 0;
            if (active) {
                const ptrdiff_t rem = end - cp;
                sz = rem < 16 ? static_cast<int>(rem) : 16;
            }
            cp_async16_z<USE_CA>(dst[row] + c * 16, active ? cp : base, sz);
        }
    }
}

template <int SB_BYTES, int RAW_STRIDE, bool USE_CA>
__device__ __forceinline__ void stage_dn_aligned_sb_64(
    uint8_t (*dst)[RAW_STRIDE],
    const uint8_t* dn_base,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kChunks = SB_BYTES / 16;  // 11 for Q5_K
    constexpr int kTotChunks = 64 * kChunks;
    constexpr int kIters = (kTotChunks + 127) / 128;
    const uint8_t* const src0 = dn_base + static_cast<size_t>(r0) * row_bytes + static_cast<size_t>(kbx) * SB_BYTES;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 128 + tid;
        if (i < kTotChunks) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            cp_async16_full<USE_CA>(dst[r] + c * 16, src0 + static_cast<size_t>(r) * row_bytes + c * 16);
        }
    }
}

template <bool USE_CA>
__device__ __forceinline__ void stage_dn_iq4xs_sb_64(
    uint8_t (*dst)[kIq4xsRawStride],
    const uint8_t* dn_base,
    const uint8_t* dn_end,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kChunks = 9;
    constexpr int kTotChunks = 64 * kChunks;
    constexpr int kIters = (kTotChunks + 127) / 128;
    const size_t k_off = static_cast<size_t>(kbx) * kIq4xsSbBytes;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 128 + tid;
        if (i < kTotChunks) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const uint8_t* const src = dn_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(row_bytes) + k_off;
            const uint8_t* const src_aligned =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
            const uint8_t* const cp = src_aligned + static_cast<size_t>(c) * 16u;
            const bool active = (cp < src + kIq4xsSbBytes) && (cp < dn_end);
            int sz = 0;
            if (active) {
                const ptrdiff_t rem = dn_end - cp;
                sz = rem < 16 ? static_cast<int>(rem) : 16;
            }
            cp_async16_z<USE_CA>(dst[r] + c * 16, active ? cp : dn_base, sz);
        }
    }
}

template <bool USE_CA>
__device__ __forceinline__ void stage_dn_q6k_sb_64(
    uint8_t (*dst)[kQ6kRawStride64],
    const uint8_t* dn_base,
    const uint8_t* dn_end,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kChunks = 14;  // 14 * 16 = 224 B >= max(s_off + 210) = 224 B
#pragma unroll
    for (int it = 0; it < 7; ++it) {
        const int i = it * 128 + tid;
        const int r = i / kChunks;
        const int c = i - r * kChunks;
        const uint8_t* const src = dn_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(row_bytes) +
                                   static_cast<size_t>(kbx) * kQ6kSbBytes;
        const uint8_t* const src_aligned =
            reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
        const uint8_t* const cp = src_aligned + static_cast<size_t>(c) * 16u;
        const bool active = (cp < src + kQ6kSbBytes) && (cp < dn_end);
        int sz = 0;
        if (active) {
            const ptrdiff_t rem = dn_end - cp;
            sz = rem < 16 ? static_cast<int>(rem) : 16;
        }
        cp_async16_z<USE_CA>(dst[r] + c * 16, active ? cp : dn_base, sz);
    }
}

__device__ __forceinline__ void stage_x_and_xd_xds_64(
    uint32_t* __restrict__ s_x,
    float4* __restrict__ s_xq,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    const float* __restrict__ XDS,
    const int* __restrict__ s_tok,  // non-null for GU; null for DN (contiguous from c0)
    int c0, int cn, int k_stride, int xd_cols, int kbx, int xh, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;
    const int x_col_base = kbx * kSbVals + xh * (kXSubs * kSubVals) + c * 16;

    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 16;
        const int row_idx = s_tok ? s_tok[r] : (c0 + (r < cn ? r : (cn - 1)));
        xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row_idx) * k_stride + x_col_base));
    }

    const int kb_l = tid >> 5;
    const int p = tid & 31;
    const int t0 = 2 * p;
    const int t1 = t0 + 1;
    const int row0 = s_tok ? s_tok[t0] : (c0 + (t0 < cn ? t0 : (cn - 1)));
    const int row1 = s_tok ? s_tok[t1] : (c0 + (t1 < cn ? t1 : (cn - 1)));
    const int blk = kbx * 8 + xh * kXSubs + kb_l;
    const size_t idx0 = static_cast<size_t>(row0) * xd_cols + blk;
    const size_t idx1 = static_cast<size_t>(row1) * xd_cols + blk;
    const float d0 = __ldg(XD + idx0);
    const float d1 = __ldg(XD + idx1);
    const float ds0 = __ldg(XDS + idx0);
    const float ds1 = __ldg(XDS + idx1);

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 16;
        *reinterpret_cast<uint4*>(s_x + r * kXLd + c * 4) = xv[it];
    }
    s_xq[kb_l * kXdStr64 + p] = make_float4(d0, d1, ds0, ds1);
}

__device__ __forceinline__ void stage_x_and_xd_64(
    uint32_t* __restrict__ s_x,
    float2* __restrict__ s_xd,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    const int* __restrict__ s_tok,  // non-null for GU; null for DN (contiguous from c0)
    int c0, int cn, int k_stride, int xd_cols, int kbx, int xh, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;
    const int x_col_base = kbx * kSbVals + xh * (kXSubs * kSubVals) + c * 16;

    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 16;
        const int row_idx = s_tok ? s_tok[r] : (c0 + (r < cn ? r : (cn - 1)));
        xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row_idx) * k_stride + x_col_base));
    }

    const int kb_l = tid >> 5;
    const int p = tid & 31;
    const int t0 = 2 * p;
    const int t1 = t0 + 1;
    const int row0 = s_tok ? s_tok[t0] : (c0 + (t0 < cn ? t0 : (cn - 1)));
    const int row1 = s_tok ? s_tok[t1] : (c0 + (t1 < cn ? t1 : (cn - 1)));
    const int blk = kbx * 8 + xh * kXSubs + kb_l;
    const float d0 = __ldg(XD + static_cast<size_t>(row0) * xd_cols + blk);
    const float d1 = __ldg(XD + static_cast<size_t>(row1) * xd_cols + blk);

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        const int r = r_base + it * 16;
        *reinterpret_cast<uint4*>(s_x + r * kXLd + c * 4) = xv[it];
    }
    s_xd[kb_l * kXdStr64 + p] = make_float2(d0, d1);
}

__device__ __forceinline__ void decode_q4k_a_pair(
    const uint8_t* __restrict__ p0,
    const uint8_t* __restrict__ p1,
    const K4RowPairHdr& h,
    int ib, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& ws0, float& wm0, float& ws1, float& wm1) {
    get_k4_ws_wm(h.d0, h.dmin0, h.sc0_0, h.sc0_1, h.sc0_2, ib, ws0, wm0);
    get_k4_ws_wm(h.d1, h.dmin1, h.sc1_0, h.sc1_1, h.sc1_2, ib, ws1, wm1);
    const int qoff = 16 + 32 * (ib >> 1) + 4 * t;
    const int sh = 4 * (ib & 1);
    a0 = (ld_u32_smem(p0 + qoff) >> sh) & 0x0F0F0F0Fu;
    a1 = (ld_u32_smem(p1 + qoff) >> sh) & 0x0F0F0F0Fu;
    a2 = (ld_u32_smem(p0 + qoff + 16) >> sh) & 0x0F0F0F0Fu;
    a3 = (ld_u32_smem(p1 + qoff + 16) >> sh) & 0x0F0F0F0Fu;
}

__device__ __forceinline__ void decode_q5k_a_pair(
    const uint8_t* __restrict__ p0,
    const uint8_t* __restrict__ p1,
    const K4RowPairHdr& h,
    uint32_t qh0_lo, uint32_t qh0_hi,
    uint32_t qh1_lo, uint32_t qh1_hi,
    int ib, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& ws0, float& wm0, float& ws1, float& wm1) {
    get_k4_ws_wm(h.d0, h.dmin0, h.sc0_0, h.sc0_1, h.sc0_2, ib, ws0, wm0);
    get_k4_ws_wm(h.d1, h.dmin1, h.sc1_0, h.sc1_1, h.sc1_2, ib, ws1, wm1);
    const int qoff = 48 + 32 * (ib >> 1) + 4 * t;
    const int sh = 4 * (ib & 1);
    a0 = ((ld_u32_smem(p0 + qoff) >> sh) & 0x0F0F0F0Fu) | (((qh0_lo >> ib) & 0x01010101u) << 4);
    a1 = ((ld_u32_smem(p1 + qoff) >> sh) & 0x0F0F0F0Fu) | (((qh1_lo >> ib) & 0x01010101u) << 4);
    a2 = ((ld_u32_smem(p0 + qoff + 16) >> sh) & 0x0F0F0F0Fu) | (((qh0_hi >> ib) & 0x01010101u) << 4);
    a3 = ((ld_u32_smem(p1 + qoff + 16) >> sh) & 0x0F0F0F0Fu) | (((qh1_hi >> ib) & 0x01010101u) << 4);
}

__device__ __forceinline__ void decode_q6k_a_pair(
    const uint8_t* __restrict__ p0,
    const uint8_t* __restrict__ p1,
    float d0, float d1,
    uint32_t qh0_lo, uint32_t qh0_hi,
    uint32_t qh1_lo, uint32_t qh1_hi,
    int ib, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& ws0_lo, float& ws0_hi, float& ws1_lo, float& ws1_hi) {
    const int h = ib >> 2;
    const int k4 = ib & 3;
    const int ql_off = 64 * h + 32 * (k4 & 1) + 4 * t;
    const int ql_sh = 4 * (k4 >> 1);
    const int qh_sh = 2 * k4;

    const uint32_t l0_lo = (ld_u32_align2_smem(p0 + ql_off) >> ql_sh) & 0x0F0F0F0Fu;
    const uint32_t l1_lo = (ld_u32_align2_smem(p1 + ql_off) >> ql_sh) & 0x0F0F0F0Fu;
    const uint32_t l0_hi = (ld_u32_align2_smem(p0 + ql_off + 16) >> ql_sh) & 0x0F0F0F0Fu;
    const uint32_t l1_hi = (ld_u32_align2_smem(p1 + ql_off + 16) >> ql_sh) & 0x0F0F0F0Fu;

    const uint32_t h0_lo = ((qh0_lo >> qh_sh) & 0x03030303u) << 4;
    const uint32_t h1_lo = ((qh1_lo >> qh_sh) & 0x03030303u) << 4;
    const uint32_t h0_hi = ((qh0_hi >> qh_sh) & 0x03030303u) << 4;
    const uint32_t h1_hi = ((qh1_hi >> qh_sh) & 0x03030303u) << 4;

    a0 = q6k_sub32(l0_lo | h0_lo);
    a1 = q6k_sub32(l1_lo | h1_lo);
    a2 = q6k_sub32(l0_hi | h0_hi);
    a3 = q6k_sub32(l1_hi | h1_hi);

    const uint32_t sc0 = ld_u16_smem(p0 + 192 + 2 * ib);
    const uint32_t sc1 = ld_u16_smem(p1 + 192 + 2 * ib);
    ws0_lo = d0 * static_cast<float>(static_cast<int8_t>(sc0 & 0xFFu));
    ws0_hi = d0 * static_cast<float>(static_cast<int8_t>((sc0 >> 8) & 0xFFu));
    ws1_lo = d1 * static_cast<float>(static_cast<int8_t>(sc1 & 0xFFu));
    ws1_hi = d1 * static_cast<float>(static_cast<int8_t>((sc1 >> 8) & 0xFFu));
}

__device__ __forceinline__ void decode_iq4xs_a_pair(
    const uint8_t* __restrict__ p0,
    const uint8_t* __restrict__ p1,
    const Iq4xsRowPairHdr& h,
    int ib, int t,
    uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3,
    float& ws0, float& ws1) {
    const int ls0 = static_cast<int>(((h.sl0 >> (4 * ib)) & 0xFu) | (((h.sh0 >> (2 * ib)) & 3u) << 4));
    const int ls1 = static_cast<int>(((h.sl1 >> (4 * ib)) & 0xFu) | (((h.sh1 >> (2 * ib)) & 3u) << 4));
    ws0 = h.d0 * static_cast<float>(ls0 - 32);
    ws1 = h.d1 * static_cast<float>(ls1 - 32);
    const int qoff = 8 + 16 * ib + 4 * t;
    iq4nl_lookup8(ld_u32_smem(p0 + qoff), a0, a2);
    iq4nl_lookup8(ld_u32_smem(p1 + qoff), a1, a3);
}

template <int RAW_STRIDE>
__device__ __forceinline__ void gu_epilogue_swiglu_q8_64(
    uint8_t (*s_raw)[64][RAW_STRIDE],
    const float (&acc)[kTileCn64 / 8][4],
    int is_up, int row_local, int warp, int lane, int t,
    int c0, int cn, int r0, int n_ff, int h_xd_cols, float limit,
    uint8_t* __restrict__ hq, float* __restrict__ hd, float* __restrict__ hds) {
    float (*s_ep)[kEpStr64] = reinterpret_cast<float (*)[kEpStr64]>(s_raw[is_up]);
    const int f0 = row_local;
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
#pragma unroll
        for (int l = 0; l < 2; ++l) {
            const int tl = nt * 8 + 2 * t + l;
            if (tl < cn) {
                s_ep[tl][f0] = acc[nt][l];
                s_ep[tl][f0 + 8] = acc[nt][2 + l];
            }
        }
    }
    __syncthreads();

    float (*s_g_ep)[kEpStr64] = reinterpret_cast<float (*)[kEpStr64]>(s_raw[0]);
    float (*s_u_ep)[kEpStr64] = reinterpret_cast<float (*)[kEpStr64]>(s_raw[1]);
    const int q_blk = static_cast<int>(blockIdx.x);
    for (int tl = warp; tl < cn; tl += 4) {
        const float g = fminf(s_g_ep[tl][lane], limit);
        const float u = fminf(fmaxf(s_u_ep[tl][lane], -limit), limit);
        const float v = (g / (1.0f + expf(-g))) * u;
        float am = fabsf(v);
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) am = fmaxf(am, __shfl_xor_sync(0xffffffffu, am, o));
        const float d_inv = 127.0f / am;
        const int code = (am == 0.0f) ? 0 : static_cast<int>(roundf(v * d_inv));
        int sum = code;
#pragma unroll
        for (int o = 16; o > 0; o >>= 1) sum += __shfl_xor_sync(0xffffffffu, sum, o);
        uint32_t w = static_cast<uint32_t>(code & 255) << (8 * (lane & 3));
        w |= __shfl_xor_sync(0xffffffffu, w, 1);
        w |= __shfl_xor_sync(0xffffffffu, w, 2);
        const size_t entry = static_cast<size_t>(c0 + tl);
        if ((lane & 3) == 0) {
            reinterpret_cast<uint32_t*>(hq)[(entry * static_cast<size_t>(n_ff) + r0 + lane) / 4] = w;
        }
        if (lane == 0) {
            const float scale = (am == 0.0f) ? 0.0f : (1.0f / d_inv);
            const size_t idx = entry * static_cast<size_t>(h_xd_cols) + q_blk;
            hd[idx] = scale;
            hds[idx] = scale * static_cast<float>(sum);
        }
    }
}

template <bool SCATTER, int RAW_STRIDE>
__device__ __forceinline__ void dn_epilogue_scatter_64(
    uint8_t (*s_raw)[64][RAW_STRIDE],
    const float (&acc)[kTileCn64 / 8][4],
    int mr0, int mr1, int warp, int lane, int t,
    int c0, int cn, int r0, int n_embd, int acc_rows,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    float* __restrict__ out) {
    __syncthreads();
    float (*s_ep)[kDnEpStr64] = reinterpret_cast<float (*)[kDnEpStr64]>(s_raw);
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
        const int cb = nt * 8;
        if (cb < cn) {
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int tl = cb + 2 * t + l;
                if (tl < cn) {
                    s_ep[tl][mr0] = acc[nt][l];
                    s_ep[tl][mr1] = acc[nt][2 + l];
                }
            }
        }
    }
    __syncthreads();
    for (int tl = warp; tl < cn; tl += 4) {
        const int dst_row = __ldg(dst_ids + c0 + tl);
        if (dst_row < 0 || dst_row >= acc_rows) continue;
        float* const y_row = out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) + r0;
        if constexpr (SCATTER) {
            const float w = __ldg(row_w + c0 + tl);
            atomicAdd(y_row + lane, s_ep[tl][lane] * w);
            atomicAdd(y_row + lane + 32, s_ep[tl][lane + 32] * w);
        } else {
            (void)row_w;
            y_row[lane] = s_ep[tl][lane];
            y_row[lane + 32] = s_ep[tl][lane + 32];
        }
    }
}

// ============================================================================================================
// 128-Row Tile Helpers (256 threads/CTA, 2M x 4N, TILES_A=2, 0-spill register diet)
// ============================================================================================================

template <bool USE_CA>
__device__ __forceinline__ void stage_dn_iq4xs_sb_256(
    uint8_t (*dst)[kIq4xsRawStride],
    const uint8_t* dn_base,
    const uint8_t* dn_end,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kChunks = 9;
    constexpr int kTot = 64 * kChunks;
    constexpr int kIters = (kTot + 255) / 256;
    const size_t k_off = static_cast<size_t>(kbx) * kIq4xsSbBytes;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 256 + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const uint8_t* const src = dn_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(row_bytes) + k_off;
            const uint8_t* const src_aligned =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
            const uint8_t* const cp = src_aligned + static_cast<size_t>(c) * 16u;
            const bool active = (cp < src + kIq4xsSbBytes) && (cp < dn_end);
            int sz = 0;
            if (active) {
                const ptrdiff_t rem = dn_end - cp;
                sz = rem < 16 ? static_cast<int>(rem) : 16;
            }
            cp_async16_z<USE_CA>(dst[r] + c * 16, active ? cp : dn_base, sz);
        }
    }
}

template <int SB_BYTES, int RAW_STRIDE, bool USE_CA>
__device__ __forceinline__ void stage_dn_aligned_sb_256(
    uint8_t (*dst)[RAW_STRIDE],
    const uint8_t* dn_base,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kChunks = SB_BYTES / 16;      // 11 for Q5_K
    constexpr int kTot = 64 * kChunks;          // 704 for Q5_K
    constexpr int kIters = (kTot + 255) / 256;  // 3
    const uint8_t* const src0 = dn_base + static_cast<size_t>(r0) * row_bytes + static_cast<size_t>(kbx) * SB_BYTES;
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 256 + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            cp_async16_full<USE_CA>(dst[r] + c * 16, src0 + static_cast<size_t>(r) * row_bytes + c * 16);
        }
    }
}

template <bool USE_CA>
__device__ __forceinline__ void stage_dn_q6k_sb_256(
    uint8_t (*dst)[kQ6kRawStride128],
    const uint8_t* dn_base,
    const uint8_t* dn_end,
    int r0,
    int row_bytes,
    int kbx,
    int tid) {
    constexpr int kChunks = 14;                 // 14 * 16 = 224 B >= max(s_off + 210) = 224 B
    constexpr int kTot = 64 * kChunks;          // 896
    constexpr int kIters = (kTot + 255) / 256;  // 4
#pragma unroll
    for (int it = 0; it < kIters; ++it) {
        const int i = it * 256 + tid;
        if (i < kTot) {
            const int r = i / kChunks;
            const int c = i - r * kChunks;
            const uint8_t* const src = dn_base + static_cast<size_t>(r0 + r) * static_cast<size_t>(row_bytes) +
                                       static_cast<size_t>(kbx) * kQ6kSbBytes;
            const uint8_t* const src_aligned =
                reinterpret_cast<const uint8_t*>(reinterpret_cast<uintptr_t>(src) & ~static_cast<uintptr_t>(15u));
            const uint8_t* const cp = src_aligned + static_cast<size_t>(c) * 16u;
            const bool active = (cp < src + kQ6kSbBytes) && (cp < dn_end);
            int sz = 0;
            if (active) {
                const ptrdiff_t rem = dn_end - cp;
                sz = rem < 16 ? static_cast<int>(rem) : 16;
            }
            cp_async16_z<USE_CA>(dst[r] + c * 16, active ? cp : dn_base, sz);
        }
    }
}

__device__ __forceinline__ void stage_x_and_xq_128(
    uint32_t* __restrict__ s_x,
    float4* __restrict__ s_xq,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    const float* __restrict__ XDS,
    const int* __restrict__ s_tok,  // non-null for GU; null for DN (contiguous from c0)
    int c0, int cn, int k_stride, int xd_cols, int kbx, int xh, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;  // 0..31
    const int x_col_base = kbx * kSbVals + xh * (kXSubs * kSubVals) + c * 16;

    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 32 < cn) {
            const int r = r_base + it * 32;
            const int row_idx = s_tok ? s_tok[r] : (c0 + (r < cn ? r : (cn - 1)));
            xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row_idx) * k_stride + x_col_base));
        }
    }

    const int kb_l = tid >> 6;  // 0..3
    const int p = tid & 63;     // 0..63
    float4 qv = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
    if (2 * p < cn) {
        const int t0 = 2 * p;
        const int t1 = t0 + 1;
        const int row0 = s_tok ? s_tok[t0] : (c0 + t0);
        const int row1 = s_tok ? s_tok[t1] : (c0 + (t1 < cn ? t1 : (cn - 1)));
        const int blk = kbx * 8 + xh * kXSubs + kb_l;
        const size_t idx0 = static_cast<size_t>(row0) * xd_cols + blk;
        const size_t idx1 = static_cast<size_t>(row1) * xd_cols + blk;
        qv = make_float4(__ldg(XD + idx0), __ldg(XD + idx1), __ldg(XDS + idx0), __ldg(XDS + idx1));
    }

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 32 < cn) {
            const int r = r_base + it * 32;
            *reinterpret_cast<uint4*>(s_x + r * kXLd + c * 4) = xv[it];
        }
    }
    s_xq[kb_l * kXdStr128 + p] = qv;
}

__device__ __forceinline__ void stage_x_and_xd_128(
    uint32_t* __restrict__ s_x,
    float2* __restrict__ s_xd,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    const int* __restrict__ s_tok,  // non-null for GU; null for DN (contiguous from c0)
    int c0, int cn, int k_stride, int xd_cols, int kbx, int xh, int tid) {
    const int c = tid & 7;
    const int r_base = tid >> 3;
    const int x_col_base = kbx * kSbVals + xh * (kXSubs * kSubVals) + c * 16;

    uint4 xv[4];
#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 32 < cn) {
            const int r = r_base + it * 32;
            const int row_idx = s_tok ? s_tok[r] : (c0 + (r < cn ? r : (cn - 1)));
            xv[it] = __ldg(reinterpret_cast<const uint4*>(X + static_cast<size_t>(row_idx) * k_stride + x_col_base));
        }
    }

    const int kb_l = tid >> 6;
    const int p = tid & 63;
    float2 dv = make_float2(0.0f, 0.0f);
    if (2 * p < cn) {
        const int t0 = 2 * p;
        const int t1 = t0 + 1;
        const int row0 = s_tok ? s_tok[t0] : (c0 + t0);
        const int row1 = s_tok ? s_tok[t1] : (c0 + (t1 < cn ? t1 : (cn - 1)));
        const int blk = kbx * 8 + xh * kXSubs + kb_l;
        dv = make_float2(__ldg(XD + static_cast<size_t>(row0) * xd_cols + blk),
                         __ldg(XD + static_cast<size_t>(row1) * xd_cols + blk));
    }

#pragma unroll
    for (int it = 0; it < 4; ++it) {
        if (it * 32 < cn) {
            const int r = r_base + it * 32;
            *reinterpret_cast<uint4*>(s_x + r * kXLd + c * 4) = xv[it];
        }
    }
    s_xd[kb_l * kXdStr128 + p] = dv;
}

__device__ __forceinline__ void decode_q4k_half_sb(
    const uint8_t (*s_raw)[kQ4kRawStride],
    uint32_t* __restrict__ s_w,
    float2* __restrict__ s_wsm,
    int xh,
    int tid) {
    const int row = tid >> 2;
    const int sb = tid & 3;
    const int ib = xh * 4 + sb;
    const uint8_t* const p = s_raw[row];
    const uint4 hdr = *reinterpret_cast<const uint4*>(p);
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16)));
    float ws, wm;
    get_k4_ws_wm(d, dmin, hdr.y, hdr.z, hdr.w, ib, ws, wm);

    const uint8_t* const qsrc = p + 16 + 32 * (ib >> 1);
    const uint4 r0 = *reinterpret_cast<const uint4*>(qsrc);
    const uint4 r1 = *reinterpret_cast<const uint4*>(qsrc + 16);
    const int sh = 4 * (ib & 1);
    uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);
    dst[0] = make_uint4((r0.x >> sh) & 0x0F0F0F0Fu,
                        (r0.y >> sh) & 0x0F0F0F0Fu,
                        (r0.z >> sh) & 0x0F0F0F0Fu,
                        (r0.w >> sh) & 0x0F0F0F0Fu);
    dst[1] = make_uint4((r1.x >> sh) & 0x0F0F0F0Fu,
                        (r1.y >> sh) & 0x0F0F0F0Fu,
                        (r1.z >> sh) & 0x0F0F0F0Fu,
                        (r1.w >> sh) & 0x0F0F0F0Fu);
    s_wsm[row * kWsmStr + sb] = make_float2(ws, wm);
}

__device__ __forceinline__ void decode_q5k_half_sb(
    const uint8_t (*s_raw)[kQ5kRawStride],
    uint32_t* __restrict__ s_w,
    float2* __restrict__ s_wsm,
    int xh,
    int tid) {
    const int row = tid >> 2;
    const int sb = tid & 3;
    const int ib = xh * 4 + sb;
    const uint8_t* const p = s_raw[row];
    const uint4 hdr = *reinterpret_cast<const uint4*>(p);
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x & 0xFFFFu)));
    const float dmin = __half2float(__ushort_as_half(static_cast<uint16_t>(hdr.x >> 16)));
    float ws, wm;
    get_k4_ws_wm(d, dmin, hdr.y, hdr.z, hdr.w, ib, ws, wm);

    const uint4 h0 = *reinterpret_cast<const uint4*>(p + 16);
    const uint4 h1 = *reinterpret_cast<const uint4*>(p + 32);
    const uint8_t* const qsrc = p + 48 + 32 * (ib >> 1);
    const uint4 r0 = *reinterpret_cast<const uint4*>(qsrc);
    const uint4 r1 = *reinterpret_cast<const uint4*>(qsrc + 16);
    const int sh = 4 * (ib & 1);
    uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);
    dst[0] = make_uint4(((r0.x >> sh) & 0x0F0F0F0Fu) | (((h0.x >> ib) & 0x01010101u) << 4),
                        ((r0.y >> sh) & 0x0F0F0F0Fu) | (((h0.y >> ib) & 0x01010101u) << 4),
                        ((r0.z >> sh) & 0x0F0F0F0Fu) | (((h0.z >> ib) & 0x01010101u) << 4),
                        ((r0.w >> sh) & 0x0F0F0F0Fu) | (((h0.w >> ib) & 0x01010101u) << 4));
    dst[1] = make_uint4(((r1.x >> sh) & 0x0F0F0F0Fu) | (((h1.x >> ib) & 0x01010101u) << 4),
                        ((r1.y >> sh) & 0x0F0F0F0Fu) | (((h1.y >> ib) & 0x01010101u) << 4),
                        ((r1.z >> sh) & 0x0F0F0F0Fu) | (((h1.z >> ib) & 0x01010101u) << 4),
                        ((r1.w >> sh) & 0x0F0F0F0Fu) | (((h1.w >> ib) & 0x01010101u) << 4));
    s_wsm[row * kWsmStr + sb] = make_float2(ws, wm);
}

// Register-diet Q6_K cooperative decoder: decodes k=0..3 -> dst[0], then k=4..7 -> dst[1]
// to keep peak register footprint well below 2-CTA/SM limit (zero local-memory spills).
__device__ __forceinline__ void decode_q6k_half_sb(
    const uint8_t (*s_raw)[kQ6kRawStride128],
    uint32_t* __restrict__ s_w,
    float2* __restrict__ s_wsm,
    int r0,
    int rb_mod16,
    int k_off,
    int xh,
    int tid) {
    const int row = tid >> 2;
    const int sb = tid & 3;
    const int ib = xh * 4 + sb;
    const int s_off = ((r0 + row) * rb_mod16 + k_off) & 15;
    const uint8_t* const p = s_raw[row] + s_off;

    const uint32_t align_sh = static_cast<uint32_t>(s_off & 2) << 3;
    const int ql_sh = 4 * (sb >> 1);
    const int qh_sh = 2 * sb;
    const uint8_t* const ql_base = p + 64 * xh + 32 * (sb & 1);
    const uint8_t* const qh_base = p + 128 + 32 * xh;
    uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);

#pragma unroll 1
    for (int half = 0; half < 2; ++half) {
        uint32_t ql[4], qh[4];
        ld_4u32_align2_smem(ql_base + half * 16, align_sh, ql);
        ld_4u32_align2_smem(qh_base + half * 16, align_sh, qh);
        const uint32_t q0 = q6k_sub32(((ql[0] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[0] >> qh_sh) & 0x03030303u) << 4));
        const uint32_t q1 = q6k_sub32(((ql[1] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[1] >> qh_sh) & 0x03030303u) << 4));
        const uint32_t q2 = q6k_sub32(((ql[2] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[2] >> qh_sh) & 0x03030303u) << 4));
        const uint32_t q3 = q6k_sub32(((ql[3] >> ql_sh) & 0x0F0F0F0Fu) | (((qh[3] >> qh_sh) & 0x03030303u) << 4));
        dst[half] = make_uint4(q0, q1, q2, q3);
    }

    const uint32_t sc = ld_u16_smem(p + 192 + 2 * ib);
    const float d = load_f16_smem(p + 208);
    const float ws_lo = d * static_cast<float>(static_cast<int8_t>(sc & 0xFFu));
    const float ws_hi = d * static_cast<float>(static_cast<int8_t>((sc >> 8) & 0xFFu));
    s_wsm[row * kWsmStr + sb] = make_float2(ws_lo, ws_hi);
}

template <bool IS_GU>
__device__ __forceinline__ void decode_iq4xs_half_sb(
    const uint8_t (*s_raw)[kIq4xsRawStride],
    uint32_t* __restrict__ s_w,
    float* __restrict__ s_ws,
    int r0,
    int rb_mod16,
    int k_off_mod16,
    int xh,
    int tid) {
    const int row = tid >> 2;
    const int sb = tid & 3;
    const int ib = xh * 4 + sb;
    const int mat_row = r0 + (IS_GU ? (row & 31) : row);
    const int s_off = (mat_row * rb_mod16 + k_off_mod16) & 15;
    const uint8_t* const p = s_raw[row] + s_off;

    const uint32_t w0 = ld_u32_smem(p);
    const float d = __half2float(__ushort_as_half(static_cast<uint16_t>(w0 & 0xFFFFu)));
    const uint32_t sh = w0 >> 16;
    const uint32_t sl = ld_u32_smem(p + 4);
    const int ls = static_cast<int>(((sl >> (4 * ib)) & 0xFu) | (((sh >> (2 * ib)) & 3u) << 4));
    const float ws = d * static_cast<float>(ls - 32);

    const uint8_t* const qbase = p + 8 + 16 * ib;
    uint32_t lo0, hi0, lo1, hi1, lo2, hi2, lo3, hi3;
    iq4nl_lookup8(ld_u32_smem(qbase + 0), lo0, hi0);
    iq4nl_lookup8(ld_u32_smem(qbase + 4), lo1, hi1);
    iq4nl_lookup8(ld_u32_smem(qbase + 8), lo2, hi2);
    iq4nl_lookup8(ld_u32_smem(qbase + 12), lo3, hi3);
    uint4* const dst = reinterpret_cast<uint4*>(s_w + row * kWLd + sb * 8);
    dst[0] = make_uint4(lo0, lo1, lo2, lo3);
    dst[1] = make_uint4(hi0, hi1, hi2, hi3);
    s_ws[row * kWsStr + sb] = ws;
}

__device__ __forceinline__ void mma_k32_ws_half_sb(
    const uint32_t* __restrict__ s_w,
    const uint32_t* __restrict__ s_x,
    const float* __restrict__ s_ws,
    const float2* __restrict__ s_xd,
    int row_a0, int row_a1, int cb_warp, int cn, int lane, int g, int tg,
    float (&acc0)[4][4], float (&acc1)[4][4]) {
    if (cb_warp >= cn) return;
    const uint32_t* const a0_ptr = s_w + (row_a0 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const a1_ptr = s_w + (row_a1 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const b_ptr = s_x + (cb_warp + (lane & 7)) * kXLd + ((lane >> 3) & 1) * 4;

#pragma unroll 1
    for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
        uint32_t A0[4], A1[4];
        ldmatrix_x4(A0, a0_ptr + kb_l * 8);
        ldmatrix_x4(A1, a1_ptr + kb_l * 8);

        const float w0_t = s_ws[(row_a0 + g) * kWsStr + kb_l];
        const float w0_b = s_ws[(row_a0 + g + 8) * kWsStr + kb_l];
        const float w1_t = s_ws[(row_a1 + g) * kWsStr + kb_l];
        const float w1_b = s_ws[(row_a1 + g + 8) * kWsStr + kb_l];
        const uint32_t* const b_kb = b_ptr + kb_l * 8;
        const float2* const xd_kb = s_xd + kb_l * kXdStr128;

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cb = cb_warp + nt * 8;
            if (cb >= cn) break;
            uint32_t B[2];
            ldmatrix_x2(B, b_kb + nt * 8 * kXLd);
            const float2 x0 = xd_kb[(cb >> 1) + tg];

            int c0[4], c1[4];
            mma_s8_k32_zero(c0, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
            mma_s8_k32_zero(c1, A1[0], A1[1], A1[2], A1[3], B[0], B[1]);
            acc0[nt][0] = fmaf(static_cast<float>(c0[0]), w0_t * x0.x, acc0[nt][0]);
            acc0[nt][1] = fmaf(static_cast<float>(c0[1]), w0_t * x0.y, acc0[nt][1]);
            acc0[nt][2] = fmaf(static_cast<float>(c0[2]), w0_b * x0.x, acc0[nt][2]);
            acc0[nt][3] = fmaf(static_cast<float>(c0[3]), w0_b * x0.y, acc0[nt][3]);
            acc1[nt][0] = fmaf(static_cast<float>(c1[0]), w1_t * x0.x, acc1[nt][0]);
            acc1[nt][1] = fmaf(static_cast<float>(c1[1]), w1_t * x0.y, acc1[nt][1]);
            acc1[nt][2] = fmaf(static_cast<float>(c1[2]), w1_b * x0.x, acc1[nt][2]);
            acc1[nt][3] = fmaf(static_cast<float>(c1[3]), w1_b * x0.y, acc1[nt][3]);
        }
    }
}

// Single-sub-block TILES_A=2 MMA compute for Q5_K (m16n8k32 + min-term, ldmatrix.x2 for B -> 0 spills).
__device__ __forceinline__ void mma_k4_half_sb(
    const uint32_t* __restrict__ s_w,
    const uint32_t* __restrict__ s_x,
    const float2* __restrict__ s_wsm,
    const float4* __restrict__ s_xq,
    int row_a0, int row_a1, int cb_warp, int cn, int lane, int g, int tg,
    float (&acc0)[4][4], float (&acc1)[4][4]) {
    if (cb_warp >= cn) return;
    const uint32_t* const a0_ptr = s_w + (row_a0 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const a1_ptr = s_w + (row_a1 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    // ldmatrix.m8n8.x2 lane address: lanes 0..7 -> rows 0..7 k=0..15; lanes 8..15 -> rows 0..7 k=16..31.
    const uint32_t* const b_ptr = s_x + (cb_warp + (lane & 7)) * kXLd + ((lane >> 3) & 1) * 4;

#pragma unroll 1
    for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
        uint32_t A0[4], A1[4];
        ldmatrix_x4(A0, a0_ptr + kb_l * 8);
        ldmatrix_x4(A1, a1_ptr + kb_l * 8);

        const float2 w0_t = s_wsm[(row_a0 + g) * kWsmStr + kb_l];
        const float2 w0_b = s_wsm[(row_a0 + g + 8) * kWsmStr + kb_l];
        const float2 w1_t = s_wsm[(row_a1 + g) * kWsmStr + kb_l];
        const float2 w1_b = s_wsm[(row_a1 + g + 8) * kWsmStr + kb_l];
        const uint32_t* const b_kb = b_ptr + kb_l * 8;
        const float4* const xq_kb = s_xq + kb_l * kXdStr128;

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cb = cb_warp + nt * 8;
            if (cb >= cn) break;
            uint32_t B[2];
            ldmatrix_x2(B, b_kb + nt * 8 * kXLd);
            const float4 q0 = xq_kb[(cb >> 1) + tg];

            int c0[4], c1[4];
            mma_s8_k32_zero(c0, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
            mma_s8_k32_zero(c1, A1[0], A1[1], A1[2], A1[3], B[0], B[1]);
            acc0[nt][0] = fmaf(static_cast<float>(c0[0]), w0_t.x * q0.x, acc0[nt][0]);
            acc0[nt][1] = fmaf(static_cast<float>(c0[1]), w0_t.x * q0.y, acc0[nt][1]);
            acc0[nt][2] = fmaf(static_cast<float>(c0[2]), w0_b.x * q0.x, acc0[nt][2]);
            acc0[nt][3] = fmaf(static_cast<float>(c0[3]), w0_b.x * q0.y, acc0[nt][3]);
            acc0[nt][0] = fmaf(w0_t.y, q0.z, acc0[nt][0]);
            acc0[nt][1] = fmaf(w0_t.y, q0.w, acc0[nt][1]);
            acc0[nt][2] = fmaf(w0_b.y, q0.z, acc0[nt][2]);
            acc0[nt][3] = fmaf(w0_b.y, q0.w, acc0[nt][3]);

            acc1[nt][0] = fmaf(static_cast<float>(c1[0]), w1_t.x * q0.x, acc1[nt][0]);
            acc1[nt][1] = fmaf(static_cast<float>(c1[1]), w1_t.x * q0.y, acc1[nt][1]);
            acc1[nt][2] = fmaf(static_cast<float>(c1[2]), w1_b.x * q0.x, acc1[nt][2]);
            acc1[nt][3] = fmaf(static_cast<float>(c1[3]), w1_b.x * q0.y, acc1[nt][3]);
            acc1[nt][0] = fmaf(w1_t.y, q0.z, acc1[nt][0]);
            acc1[nt][1] = fmaf(w1_t.y, q0.w, acc1[nt][1]);
            acc1[nt][2] = fmaf(w1_b.y, q0.z, acc1[nt][2]);
            acc1[nt][3] = fmaf(w1_b.y, q0.w, acc1[nt][3]);
        }
    }
}

// Single-sub-block TILES_A=2 MMA compute for Q6_K (native m16n8k16, ldmatrix.x2 for B -> 0 spills).
__device__ __forceinline__ void mma_q6k_half_sb(
    const uint32_t* __restrict__ s_w,
    const uint32_t* __restrict__ s_x,
    const float2* __restrict__ s_wsm,
    const float2* __restrict__ s_xd,
    int row_a0, int row_a1, int cb_warp, int cn, int lane, int g, int tg,
    float (&acc0)[4][4], float (&acc1)[4][4]) {
    if (cb_warp >= cn) return;
    const uint32_t* const a0_ptr = s_w + (row_a0 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const a1_ptr = s_w + (row_a1 + ((lane >> 3) & 1) * 8 + (lane & 7)) * kWLd + (lane >> 4) * 4;
    const uint32_t* const b_ptr = s_x + (cb_warp + (lane & 7)) * kXLd + ((lane >> 3) & 1) * 4;

#pragma unroll 1
    for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
        uint32_t A0[4], A1[4];
        ldmatrix_x4(A0, a0_ptr + kb_l * 8);
        ldmatrix_x4(A1, a1_ptr + kb_l * 8);

        const float2 w0_t = s_wsm[(row_a0 + g) * kWsmStr + kb_l];
        const float2 w0_b = s_wsm[(row_a0 + g + 8) * kWsmStr + kb_l];
        const float2 w1_t = s_wsm[(row_a1 + g) * kWsmStr + kb_l];
        const float2 w1_b = s_wsm[(row_a1 + g + 8) * kWsmStr + kb_l];
        const uint32_t* const b_kb = b_ptr + kb_l * 8;
        const float2* const xd_kb = s_xd + kb_l * kXdStr128;

#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cb = cb_warp + nt * 8;
            if (cb >= cn) break;
            uint32_t B[2];
            ldmatrix_x2(B, b_kb + nt * 8 * kXLd);
            const float2 x0 = xd_kb[(cb >> 1) + tg];

            int c0[4], c1[4];
            // kb_l low-16 (k=0..15)
            mma_s8_k16_zero(c0, A0[0], A0[1], B[0]);
            mma_s8_k16_zero(c1, A1[0], A1[1], B[0]);
            acc0[nt][0] = fmaf(static_cast<float>(c0[0]), w0_t.x * x0.x, acc0[nt][0]);
            acc0[nt][1] = fmaf(static_cast<float>(c0[1]), w0_t.x * x0.y, acc0[nt][1]);
            acc0[nt][2] = fmaf(static_cast<float>(c0[2]), w0_b.x * x0.x, acc0[nt][2]);
            acc0[nt][3] = fmaf(static_cast<float>(c0[3]), w0_b.x * x0.y, acc0[nt][3]);
            acc1[nt][0] = fmaf(static_cast<float>(c1[0]), w1_t.x * x0.x, acc1[nt][0]);
            acc1[nt][1] = fmaf(static_cast<float>(c1[1]), w1_t.x * x0.y, acc1[nt][1]);
            acc1[nt][2] = fmaf(static_cast<float>(c1[2]), w1_b.x * x0.x, acc1[nt][2]);
            acc1[nt][3] = fmaf(static_cast<float>(c1[3]), w1_b.x * x0.y, acc1[nt][3]);

            // kb_l high-16 (k=16..31)
            mma_s8_k16_zero(c0, A0[2], A0[3], B[1]);
            mma_s8_k16_zero(c1, A1[2], A1[3], B[1]);
            acc0[nt][0] = fmaf(static_cast<float>(c0[0]), w0_t.y * x0.x, acc0[nt][0]);
            acc0[nt][1] = fmaf(static_cast<float>(c0[1]), w0_t.y * x0.y, acc0[nt][1]);
            acc0[nt][2] = fmaf(static_cast<float>(c0[2]), w0_b.y * x0.x, acc0[nt][2]);
            acc0[nt][3] = fmaf(static_cast<float>(c0[3]), w0_b.y * x0.y, acc0[nt][3]);
            acc1[nt][0] = fmaf(static_cast<float>(c1[0]), w1_t.y * x0.x, acc1[nt][0]);
            acc1[nt][1] = fmaf(static_cast<float>(c1[1]), w1_t.y * x0.y, acc1[nt][1]);
            acc1[nt][2] = fmaf(static_cast<float>(c1[2]), w1_b.y * x0.x, acc1[nt][2]);
            acc1[nt][3] = fmaf(static_cast<float>(c1[3]), w1_b.y * x0.y, acc1[nt][3]);
        }
    }
}

template <bool SCATTER>
__device__ __forceinline__ void dn_epilogue_scatter_128(
    float (*s_ep)[kDnEpStr128],
    const float (&acc0)[4][4],
    const float (&acc1)[4][4],
    int mw, int cb_warp, int warp, int lane, int g, int tg,
    int c0, int cn, int r0, int n_embd, int acc_rows,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    float* __restrict__ out) {
    __syncthreads();  // protects mainloop SMEM before union reuse
    if (cb_warp < cn) {
        const int mr0 = mw * 32 + g;
        const int mr1 = mr0 + 8;
        const int mr2 = mr0 + 16;
        const int mr3 = mr0 + 24;
#pragma unroll
        for (int nt = 0; nt < 4; ++nt) {
            const int cb = cb_warp + nt * 8;
            if (cb >= cn) break;
#pragma unroll
            for (int l = 0; l < 2; ++l) {
                const int tl = cb + 2 * tg + l;
                if (tl < cn) {
                    s_ep[tl][mr0] = acc0[nt][l];
                    s_ep[tl][mr1] = acc0[nt][2 + l];
                    s_ep[tl][mr2] = acc1[nt][l];
                    s_ep[tl][mr3] = acc1[nt][2 + l];
                }
            }
        }
    }
    __syncthreads();

    for (int tl = warp; tl < cn; tl += 8) {
        const int dst_row = __ldg(dst_ids + c0 + tl);
        if (dst_row < 0 || dst_row >= acc_rows) continue;
        float* const y_row = out + static_cast<size_t>(dst_row) * static_cast<size_t>(n_embd) + r0;
        if constexpr (SCATTER) {
            const float w = __ldg(row_w + c0 + tl);
            atomicAdd(y_row + lane, s_ep[tl][lane] * w);
            atomicAdd(y_row + lane + 32, s_ep[tl][lane + 32] * w);
        } else {
            (void)row_w;
            y_row[lane] = s_ep[tl][lane];
            y_row[lane + 32] = s_ep[tl][lane + 32];
        }
    }
}

#endif  // __CUDA_ARCH__ >= 800

// ============================================================================================================
// Kernel 1: gu_q4k_tc_64_k<N_SB_FIXED> (128T, TILE_CN=64, 30,016 B SMEM, 2 CTA/SM, exact 0-ULP expf)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(128, 2) gu_q4k_tc_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    const float* __restrict__ XDS,
    uint8_t* __restrict__ hq,
    float* __restrict__ hd,
    float* __restrict__ hds,
    int n_embd,
    int n_ff,
    float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kQ4kRawStride];
    __shared__ __align__(16) uint32_t s_x[kTileCn64 * kXLd];
    __shared__ __align__(16) float4 s_xq[kXSubs * kXdStr64];
    __shared__ int s_tok[kTileCn64];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = warp >> 1;
    const int mw = warp & 1;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_embd >> 8);
    const int row_bytes = n_sb * kQ4kSbBytes;
    const int xd_cols = n_embd >> 5;
    const int h_xd_cols = n_ff >> 5;
    const size_t up_off = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const up_base = gate_base + up_off;

    stage_gu_aligned_sb_64<kQ4kSbBytes, kQ4kRawStride, false>(s_raw[0], gate_base, up_base, r0, row_bytes, 0, tid);
    cp_commit();
    if (tid < kTileCn64) s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const int row_local = mw * 16 + r_g;
    const int row_base = is_up * 32 + row_local;

    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if (kbx + 1 < n_sb) {
            stage_gu_aligned_sb_64<kQ4kSbBytes, kQ4kRawStride, false>(
                s_raw[(kbx + 1) & 1], gate_base, up_base, r0, row_bytes, kbx + 1, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const uint8_t* const p0 = s_raw[kbx & 1][row_base];
        const uint8_t* const p1 = s_raw[kbx & 1][row_base + 8];
        const K4RowPairHdr hdr = load_k4_hdr_pair(p0, p1);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_xds_64(s_x, s_xq, X, XD, XDS, s_tok, c0, cn, n_embd, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll
            for (int kb_l = 0; kb_l < kXSubs; kb_l += 2) {
                const int ib0 = xh * kXSubs + kb_l;
                uint32_t A0[4], A1[4];
                float ws0_0, wm0_0, ws1_0, wm1_0;
                float ws0_1, wm0_1, ws1_1, wm1_1;
                decode_q4k_a_pair(p0, p1, hdr, ib0, t, A0[0], A0[1], A0[2], A0[3], ws0_0, wm0_0, ws1_0, wm1_0);
                decode_q4k_a_pair(p0, p1, hdr, ib0 + 1, t, A1[0], A1[1], A1[2], A1[3], ws0_1, wm0_1, ws1_1, wm1_1);
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[4];
                        ldmatrix_x4(B, s_x + cb * kXLd + kb_l * 8 + ld_b_lane_off);
                        const float4 q0 = s_xq[kb_l * kXdStr64 + (cb >> 1) + t];
                        const float4 q1 = s_xq[(kb_l + 1) * kXdStr64 + (cb >> 1) + t];
                        int c0i[4], c1i[4];
                        mma_s8_k32_zero(c0i, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
                        mma_s8_k32_zero(c1i, A1[0], A1[1], A1[2], A1[3], B[2], B[3]);
                        acc[nt][0] = fmaf(static_cast<float>(c0i[0]), ws0_0 * q0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c0i[1]), ws0_0 * q0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c0i[2]), ws1_0 * q0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c0i[3]), ws1_0 * q0.y, acc[nt][3]);
                        acc[nt][0] = fmaf(wm0_0, q0.z, acc[nt][0]);
                        acc[nt][1] = fmaf(wm0_0, q0.w, acc[nt][1]);
                        acc[nt][2] = fmaf(wm1_0, q0.z, acc[nt][2]);
                        acc[nt][3] = fmaf(wm1_0, q0.w, acc[nt][3]);
                        acc[nt][0] = fmaf(static_cast<float>(c1i[0]), ws0_1 * q1.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c1i[1]), ws0_1 * q1.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c1i[2]), ws1_1 * q1.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c1i[3]), ws1_1 * q1.y, acc[nt][3]);
                        acc[nt][0] = fmaf(wm0_1, q1.z, acc[nt][0]);
                        acc[nt][1] = fmaf(wm0_1, q1.w, acc[nt][1]);
                        acc[nt][2] = fmaf(wm1_1, q1.z, acc[nt][2]);
                        acc[nt][3] = fmaf(wm1_1, q1.w, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        __syncthreads();
    }

    gu_epilogue_swiglu_q8_64(s_raw, acc, is_up, row_local, warp, lane, t,
                             c0, cn, r0, n_ff, h_xd_cols, limit, hq, hd, hds);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD; (void)XDS;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 1b: gu_q5k_tc_64_k<N_SB_FIXED> (128T, TILE_CN=64, 34,112 B SMEM, 2 CTA/SM, exact 0-ULP expf)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(128, 2) gu_q5k_tc_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    const float* __restrict__ XDS,
    uint8_t* __restrict__ hq,
    float* __restrict__ hd,
    float* __restrict__ hds,
    int n_embd,
    int n_ff,
    float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kQ5kRawStride];
    __shared__ __align__(16) uint32_t s_x[kTileCn64 * kXLd];
    __shared__ __align__(16) float4 s_xq[kXSubs * kXdStr64];
    __shared__ int s_tok[kTileCn64];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = warp >> 1;
    const int mw = warp & 1;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_embd >> 8);
    const int row_bytes = n_sb * kQ5kSbBytes;
    const int xd_cols = n_embd >> 5;
    const int h_xd_cols = n_ff >> 5;
    const size_t up_off = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const up_base = gate_base + up_off;

    stage_gu_aligned_sb_64<kQ5kSbBytes, kQ5kRawStride, false>(s_raw[0], gate_base, up_base, r0, row_bytes, 0, tid);
    cp_commit();
    if (tid < kTileCn64) s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const int row_local = mw * 16 + r_g;
    const int row_base = is_up * 32 + row_local;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if (kbx + 1 < n_sb) {
            stage_gu_aligned_sb_64<kQ5kSbBytes, kQ5kRawStride, false>(
                s_raw[(kbx + 1) & 1], gate_base, up_base, r0, row_bytes, kbx + 1, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        const uint8_t* const p0 = s_raw[kbx & 1][row_base];
        const uint8_t* const p1 = s_raw[kbx & 1][row_base + 8];
        const K4RowPairHdr hdr = load_k4_hdr_pair(p0, p1);
        const uint32_t qh0_lo = ld_u32_smem(p0 + 16 + 4 * t);
        const uint32_t qh0_hi = ld_u32_smem(p0 + 32 + 4 * t);
        const uint32_t qh1_lo = ld_u32_smem(p1 + 16 + 4 * t);
        const uint32_t qh1_hi = ld_u32_smem(p1 + 32 + 4 * t);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_xds_64(s_x, s_xq, X, XD, XDS, s_tok, c0, cn, n_embd, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll
            for (int kb_l = 0; kb_l < kXSubs; kb_l += 2) {
                const int ib0 = xh * kXSubs + kb_l;
                uint32_t A0[4], A1[4];
                float ws0_0, wm0_0, ws1_0, wm1_0;
                float ws0_1, wm0_1, ws1_1, wm1_1;
                decode_q5k_a_pair(p0, p1, hdr, qh0_lo, qh0_hi, qh1_lo, qh1_hi,
                                  ib0, t, A0[0], A0[1], A0[2], A0[3], ws0_0, wm0_0, ws1_0, wm1_0);
                decode_q5k_a_pair(p0, p1, hdr, qh0_lo, qh0_hi, qh1_lo, qh1_hi,
                                  ib0 + 1, t, A1[0], A1[1], A1[2], A1[3], ws0_1, wm0_1, ws1_1, wm1_1);
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[4];
                        ldmatrix_x4(B, s_x + cb * kXLd + kb_l * 8 + ld_b_lane_off);
                        const float4 q0 = s_xq[kb_l * kXdStr64 + (cb >> 1) + t];
                        const float4 q1 = s_xq[(kb_l + 1) * kXdStr64 + (cb >> 1) + t];
                        int c0i[4], c1i[4];
                        mma_s8_k32_zero(c0i, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
                        mma_s8_k32_zero(c1i, A1[0], A1[1], A1[2], A1[3], B[2], B[3]);
                        acc[nt][0] = fmaf(static_cast<float>(c0i[0]), ws0_0 * q0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c0i[1]), ws0_0 * q0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c0i[2]), ws1_0 * q0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c0i[3]), ws1_0 * q0.y, acc[nt][3]);
                        acc[nt][0] = fmaf(wm0_0, q0.z, acc[nt][0]);
                        acc[nt][1] = fmaf(wm0_0, q0.w, acc[nt][1]);
                        acc[nt][2] = fmaf(wm1_0, q0.z, acc[nt][2]);
                        acc[nt][3] = fmaf(wm1_0, q0.w, acc[nt][3]);
                        acc[nt][0] = fmaf(static_cast<float>(c1i[0]), ws0_1 * q1.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c1i[1]), ws0_1 * q1.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c1i[2]), ws1_1 * q1.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c1i[3]), ws1_1 * q1.y, acc[nt][3]);
                        acc[nt][0] = fmaf(wm0_1, q1.z, acc[nt][0]);
                        acc[nt][1] = fmaf(wm0_1, q1.w, acc[nt][1]);
                        acc[nt][2] = fmaf(wm1_1, q1.z, acc[nt][2]);
                        acc[nt][3] = fmaf(wm1_1, q1.w, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        __syncthreads();
    }

    gu_epilogue_swiglu_q8_64(s_raw, acc, is_up, row_local, warp, lane, t,
                             c0, cn, r0, n_ff, h_xd_cols, limit, hq, hd, hds);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD; (void)XDS;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 1c: gu_iq4xs_tc_64_k<N_SB_FIXED> (128T, TILE_CN=64, 28,960 B SMEM, 2 CTA/SM, exact 0-ULP expf)
// ============================================================================================================
template <int N_SB_FIXED>
__global__ void __launch_bounds__(128, 2) gu_iq4xs_tc_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ tok_ids,
    const uint8_t* __restrict__ X,
    const float* __restrict__ XD,
    uint8_t* __restrict__ hq,
    float* __restrict__ hd,
    float* __restrict__ hds,
    int n_embd,
    int n_ff,
    float limit) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kIq4xsRawStride];
    __shared__ __align__(16) uint32_t s_x[kTileCn64 * kXLd];
    __shared__ __align__(8) float2 s_xd[kXSubs * kXdStr64];
    __shared__ int s_tok[kTileCn64];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 32;
    const int is_up = warp >> 1;
    const int mw = warp & 1;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_embd >> 8);
    const int row_bytes = n_sb * kIq4xsSbBytes;
    const int xd_cols = n_embd >> 5;
    const int h_xd_cols = n_ff >> 5;
    const int rb_mod16 = row_bytes & 15;
    const size_t mat_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(row_bytes);

    const uint8_t* const gate_base = slot0 + static_cast<size_t>(slot_at[e]);
    const uint8_t* const gate_end = gate_base + mat_bytes;
    const uint8_t* const up_base = gate_end;
    const uint8_t* const up_end = up_base + mat_bytes;

    stage_gu_iq4xs_sb_64<false>(s_raw[0], gate_base, gate_end, up_base, up_end, r0, row_bytes, 0, tid);
    cp_commit();
    if (tid < kTileCn64) s_tok[tid] = tok_ids[c0 + (tid < cn ? tid : (cn - 1))];

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const int row_local = mw * 16 + r_g;
    const int row_base = is_up * 32 + row_local;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if (kbx + 1 < n_sb) {
            stage_gu_iq4xs_sb_64<false>(
                s_raw[(kbx + 1) & 1], gate_base, gate_end, up_base, up_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
            cp_wait<1>();
        } else {
            cp_wait<0>();
        }
        __syncthreads();

        // 136 % 16 == 8; gate_base and up_base are 16B-aligned, so s_off is always 0 or 8 (8B-aligned).
        const int k_off_mod16 = (kbx & 1) * 8;
        const int s_off0 = ((r0 + row_local) * rb_mod16 + k_off_mod16) & 15;
        const int s_off1 = ((r0 + row_local + 8) * rb_mod16 + k_off_mod16) & 15;
        const uint8_t* const p0 = s_raw[kbx & 1][row_base] + s_off0;
        const uint8_t* const p1 = s_raw[kbx & 1][row_base + 8] + s_off1;
        const Iq4xsRowPairHdr hdr = load_iq4xs_hdr_pair(p0, p1);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_64(s_x, s_xd, X, XD, s_tok, c0, cn, n_embd, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll
            for (int kb_l = 0; kb_l < kXSubs; kb_l += 2) {
                const int ib0 = xh * kXSubs + kb_l;
                uint32_t A0[4], A1[4];
                float ws0_0, ws1_0, ws0_1, ws1_1;
                decode_iq4xs_a_pair(p0, p1, hdr, ib0, t, A0[0], A0[1], A0[2], A0[3], ws0_0, ws1_0);
                decode_iq4xs_a_pair(p0, p1, hdr, ib0 + 1, t, A1[0], A1[1], A1[2], A1[3], ws0_1, ws1_1);
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[4];
                        ldmatrix_x4(B, s_x + cb * kXLd + kb_l * 8 + ld_b_lane_off);
                        const float2 d0 = s_xd[kb_l * kXdStr64 + (cb >> 1) + t];
                        const float2 d1 = s_xd[(kb_l + 1) * kXdStr64 + (cb >> 1) + t];
                        int c0i[4], c1i[4];
                        mma_s8_k32_zero(c0i, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
                        mma_s8_k32_zero(c1i, A1[0], A1[1], A1[2], A1[3], B[2], B[3]);
                        acc[nt][0] = fmaf(static_cast<float>(c0i[0]), ws0_0 * d0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c0i[1]), ws0_0 * d0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c0i[2]), ws1_0 * d0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c0i[3]), ws1_0 * d0.y, acc[nt][3]);
                        acc[nt][0] = fmaf(static_cast<float>(c1i[0]), ws0_1 * d1.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c1i[1]), ws0_1 * d1.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c1i[2]), ws1_1 * d1.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c1i[3]), ws1_1 * d1.y, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        __syncthreads();
    }

    gu_epilogue_swiglu_q8_64(s_raw, acc, is_up, row_local, warp, lane, t,
                             c0, cn, r0, n_ff, h_xd_cols, limit, hq, hd, hds);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)tok_ids; (void)X; (void)XD;
    (void)hq; (void)hd; (void)hds; (void)n_embd; (void)n_ff; (void)limit;
#endif
}

// ============================================================================================================
// Kernel 2a: dn_q4k_scatter_64_k<N_SB_FIXED> (128T, TILE_CN=64, 29,760 B SMEM, 2 CTA/SM)
// ============================================================================================================
template <int N_SB_FIXED, bool SCATTER = true>
__global__ void __launch_bounds__(128, 2) dn_q4k_scatter_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    const float* __restrict__ HDS,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kQ4kRawStride];
    __shared__ __align__(16) uint32_t s_x[kTileCn64 * kXLd];
    __shared__ __align__(16) float4 s_xq[kXSubs * kXdStr64];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kQ4kSbBytes;
    const int xd_cols = n_ff >> 5;
    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;

    if constexpr (N_SB_FIXED == 2) {
        stage_dn_aligned_sb_64<kQ4kSbBytes, kQ4kRawStride, true>(s_raw[0], dn_base, r0, row_bytes, 0, tid);
        cp_commit();
        stage_dn_aligned_sb_64<kQ4kSbBytes, kQ4kRawStride, true>(s_raw[1], dn_base, r0, row_bytes, 1, tid);
        cp_commit();
    } else {
        stage_dn_aligned_sb_64<kQ4kSbBytes, kQ4kRawStride, true>(s_raw[0], dn_base, r0, row_bytes, 0, tid);
        cp_commit();
    }

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const int mr0 = warp * 16 + r_g;
    const int mr1 = mr0 + 8;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if constexpr (N_SB_FIXED == 2) {
            if (kbx == 0) cp_wait<1>();
            else cp_wait<0>();
        } else {
            if (kbx + 1 < n_sb) {
                stage_dn_aligned_sb_64<kQ4kSbBytes, kQ4kRawStride, true>(
                    s_raw[(kbx + 1) & 1], dn_base, r0, row_bytes, kbx + 1, tid);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const uint8_t* const p0 = s_raw[kbx & 1][mr0];
        const uint8_t* const p1 = s_raw[kbx & 1][mr1];
        const K4RowPairHdr hdr = load_k4_hdr_pair(p0, p1);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_xds_64(s_x, s_xq, HQ, HD, HDS, nullptr, c0, cn, n_ff, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll
            for (int kb_l = 0; kb_l < kXSubs; kb_l += 2) {
                const int ib0 = xh * kXSubs + kb_l;
                uint32_t A0[4], A1[4];
                float ws0_0, wm0_0, ws1_0, wm1_0;
                float ws0_1, wm0_1, ws1_1, wm1_1;
                decode_q4k_a_pair(p0, p1, hdr, ib0, t, A0[0], A0[1], A0[2], A0[3], ws0_0, wm0_0, ws1_0, wm1_0);
                decode_q4k_a_pair(p0, p1, hdr, ib0 + 1, t, A1[0], A1[1], A1[2], A1[3], ws0_1, wm0_1, ws1_1, wm1_1);
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[4];
                        ldmatrix_x4(B, s_x + cb * kXLd + kb_l * 8 + ld_b_lane_off);
                        const float4 q0 = s_xq[kb_l * kXdStr64 + (cb >> 1) + t];
                        const float4 q1 = s_xq[(kb_l + 1) * kXdStr64 + (cb >> 1) + t];
                        int c0i[4], c1i[4];
                        mma_s8_k32_zero(c0i, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
                        mma_s8_k32_zero(c1i, A1[0], A1[1], A1[2], A1[3], B[2], B[3]);
                        acc[nt][0] = fmaf(static_cast<float>(c0i[0]), ws0_0 * q0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c0i[1]), ws0_0 * q0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c0i[2]), ws1_0 * q0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c0i[3]), ws1_0 * q0.y, acc[nt][3]);
                        acc[nt][0] = fmaf(wm0_0, q0.z, acc[nt][0]);
                        acc[nt][1] = fmaf(wm0_0, q0.w, acc[nt][1]);
                        acc[nt][2] = fmaf(wm1_0, q0.z, acc[nt][2]);
                        acc[nt][3] = fmaf(wm1_0, q0.w, acc[nt][3]);
                        acc[nt][0] = fmaf(static_cast<float>(c1i[0]), ws0_1 * q1.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c1i[1]), ws0_1 * q1.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c1i[2]), ws1_1 * q1.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c1i[3]), ws1_1 * q1.y, acc[nt][3]);
                        acc[nt][0] = fmaf(wm0_1, q1.z, acc[nt][0]);
                        acc[nt][1] = fmaf(wm0_1, q1.w, acc[nt][1]);
                        acc[nt][2] = fmaf(wm1_1, q1.z, acc[nt][2]);
                        acc[nt][3] = fmaf(wm1_1, q1.w, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        if (kbx + 1 < n_sb) __syncthreads();
    }

    dn_epilogue_scatter_64<SCATTER>(s_raw, acc, mr0, mr1, warp, lane, t,
                                    c0, cn, r0, n_embd, acc_rows, dst_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)dst_ids; (void)row_w; (void)HQ; (void)HD; (void)HDS;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 2: dn_q5k_scatter_64_k<N_SB_FIXED> (128T, TILE_CN=64, 33,856 B SMEM, 2 CTA/SM)
// ============================================================================================================
template <int N_SB_FIXED, bool SCATTER = true>
__global__ void __launch_bounds__(128, 2) dn_q5k_scatter_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    const float* __restrict__ HDS,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kQ5kRawStride];
    __shared__ __align__(16) uint32_t s_x[kTileCn64 * kXLd];
    __shared__ __align__(16) float4 s_xq[kXSubs * kXdStr64];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kQ5kSbBytes;
    const int xd_cols = n_ff >> 5;
    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;

    if constexpr (N_SB_FIXED == 2) {
        stage_dn_aligned_sb_64<kQ5kSbBytes, kQ5kRawStride, true>(s_raw[0], dn_base, r0, row_bytes, 0, tid);
        cp_commit();
        stage_dn_aligned_sb_64<kQ5kSbBytes, kQ5kRawStride, true>(s_raw[1], dn_base, r0, row_bytes, 1, tid);
        cp_commit();
    } else {
        stage_dn_aligned_sb_64<kQ5kSbBytes, kQ5kRawStride, true>(s_raw[0], dn_base, r0, row_bytes, 0, tid);
        cp_commit();
    }

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const int mr0 = warp * 16 + r_g;
    const int mr1 = mr0 + 8;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if constexpr (N_SB_FIXED == 2) {
            if (kbx == 0) cp_wait<1>();
            else cp_wait<0>();
        } else {
            if (kbx + 1 < n_sb) {
                stage_dn_aligned_sb_64<kQ5kSbBytes, kQ5kRawStride, true>(
                    s_raw[(kbx + 1) & 1], dn_base, r0, row_bytes, kbx + 1, tid);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const uint8_t* const p0 = s_raw[kbx & 1][mr0];
        const uint8_t* const p1 = s_raw[kbx & 1][mr1];
        const K4RowPairHdr hdr = load_k4_hdr_pair(p0, p1);
        const uint32_t qh0_lo = ld_u32_smem(p0 + 16 + 4 * t);
        const uint32_t qh0_hi = ld_u32_smem(p0 + 32 + 4 * t);
        const uint32_t qh1_lo = ld_u32_smem(p1 + 16 + 4 * t);
        const uint32_t qh1_hi = ld_u32_smem(p1 + 32 + 4 * t);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_xds_64(s_x, s_xq, HQ, HD, HDS, nullptr, c0, cn, n_ff, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll
            for (int kb_l = 0; kb_l < kXSubs; kb_l += 2) {
                const int ib0 = xh * kXSubs + kb_l;
                uint32_t A0[4], A1[4];
                float ws0_0, wm0_0, ws1_0, wm1_0;
                float ws0_1, wm0_1, ws1_1, wm1_1;
                decode_q5k_a_pair(p0, p1, hdr, qh0_lo, qh0_hi, qh1_lo, qh1_hi,
                                  ib0, t, A0[0], A0[1], A0[2], A0[3], ws0_0, wm0_0, ws1_0, wm1_0);
                decode_q5k_a_pair(p0, p1, hdr, qh0_lo, qh0_hi, qh1_lo, qh1_hi,
                                  ib0 + 1, t, A1[0], A1[1], A1[2], A1[3], ws0_1, wm0_1, ws1_1, wm1_1);
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[4];
                        ldmatrix_x4(B, s_x + cb * kXLd + kb_l * 8 + ld_b_lane_off);
                        const float4 q0 = s_xq[kb_l * kXdStr64 + (cb >> 1) + t];
                        const float4 q1 = s_xq[(kb_l + 1) * kXdStr64 + (cb >> 1) + t];
                        int c0i[4], c1i[4];
                        mma_s8_k32_zero(c0i, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
                        mma_s8_k32_zero(c1i, A1[0], A1[1], A1[2], A1[3], B[2], B[3]);
                        acc[nt][0] = fmaf(static_cast<float>(c0i[0]), ws0_0 * q0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c0i[1]), ws0_0 * q0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c0i[2]), ws1_0 * q0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c0i[3]), ws1_0 * q0.y, acc[nt][3]);
                        acc[nt][0] = fmaf(wm0_0, q0.z, acc[nt][0]);
                        acc[nt][1] = fmaf(wm0_0, q0.w, acc[nt][1]);
                        acc[nt][2] = fmaf(wm1_0, q0.z, acc[nt][2]);
                        acc[nt][3] = fmaf(wm1_0, q0.w, acc[nt][3]);
                        acc[nt][0] = fmaf(static_cast<float>(c1i[0]), ws0_1 * q1.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c1i[1]), ws0_1 * q1.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c1i[2]), ws1_1 * q1.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c1i[3]), ws1_1 * q1.y, acc[nt][3]);
                        acc[nt][0] = fmaf(wm0_1, q1.z, acc[nt][0]);
                        acc[nt][1] = fmaf(wm0_1, q1.w, acc[nt][1]);
                        acc[nt][2] = fmaf(wm1_1, q1.z, acc[nt][2]);
                        acc[nt][3] = fmaf(wm1_1, q1.w, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        if (kbx + 1 < n_sb) __syncthreads();
    }

    dn_epilogue_scatter_64<SCATTER>(s_raw, acc, mr0, mr1, warp, lane, t,
                                    c0, cn, r0, n_embd, acc_rows, dst_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)dst_ids; (void)row_w; (void)HQ; (void)HD; (void)HDS;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 3: dn_q6k_scatter_64_k<N_SB_FIXED> (128T, TILE_CN=64, 40,992 B SMEM, 2 CTA/SM, native m16n8k16)
// ============================================================================================================
template <int N_SB_FIXED, bool SCATTER = true>
__global__ void __launch_bounds__(128, 2) dn_q6k_scatter_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kQ6kRawStride64];
    __shared__ __align__(16) uint32_t s_x[kTileCn64 * kXLd];
    __shared__ __align__(8) float2 s_xd[kXSubs * kXdStr64];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kQ6kSbBytes;
    const int xd_cols = n_ff >> 5;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    if constexpr (N_SB_FIXED == 2) {
        stage_dn_q6k_sb_64<true>(s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
        stage_dn_q6k_sb_64<true>(s_raw[1], dn_base, dn_end, r0, row_bytes, 1, tid);
        cp_commit();
    } else {
        stage_dn_q6k_sb_64<true>(s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
    }

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    // ldmatrix.m8n8.x2 lane address: lanes 0..7 -> rows 0..7 k=0..15; lanes 8..15 -> rows 0..7 k=16..31.
    const int ld_b_lane_off = (lane & 7) * kXLd + ((lane >> 3) & 1) * 4;
    const int mr0 = warp * 16 + r_g;
    const int mr1 = mr0 + 8;
    const int rb_mod16 = row_bytes & 15;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if constexpr (N_SB_FIXED == 2) {
            if (kbx == 0) cp_wait<1>();
            else cp_wait<0>();
        } else {
            if (kbx + 1 < n_sb) {
                stage_dn_q6k_sb_64<true>(s_raw[(kbx + 1) & 1], dn_base, dn_end, r0, row_bytes, kbx + 1, tid);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        // 210 % 16 == 2; dn_base is 16B-aligned, so s_off is always even (0, 2, ..., 14).
        const int k_off = (kbx & 7) * 2;
        const int s_off0 = ((r0 + mr0) * rb_mod16 + k_off) & 15;
        const int s_off1 = ((r0 + mr1) * rb_mod16 + k_off) & 15;
        const uint8_t* const p0 = s_raw[kbx & 1][mr0] + s_off0;
        const uint8_t* const p1 = s_raw[kbx & 1][mr1] + s_off1;
        const float d0 = load_f16_smem(p0 + 208);
        const float d1 = load_f16_smem(p1 + 208);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_64(s_x, s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, kbx, xh, tid);
            __syncthreads();

            const int qh_off = 128 + 32 * xh + 4 * t;
            const uint32_t qh0_lo = ld_u32_align2_smem(p0 + qh_off);
            const uint32_t qh0_hi = ld_u32_align2_smem(p0 + qh_off + 16);
            const uint32_t qh1_lo = ld_u32_align2_smem(p1 + qh_off);
            const uint32_t qh1_hi = ld_u32_align2_smem(p1 + qh_off + 16);

#pragma unroll 1
            for (int kb_l = 0; kb_l < kXSubs; ++kb_l) {
                const int ib = xh * kXSubs + kb_l;
                uint32_t A[4];
                float w0_l, w0_h, w1_l, w1_h;
                decode_q6k_a_pair(p0, p1, d0, d1, qh0_lo, qh0_hi, qh1_lo, qh1_hi,
                                  ib, t, A[0], A[1], A[2], A[3], w0_l, w0_h, w1_l, w1_h);
                const uint32_t* const b_kb = s_x + kb_l * 8 + ld_b_lane_off;
                const float2* const xd_kb = s_xd + kb_l * kXdStr64;
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[2];
                        ldmatrix_x2(B, b_kb + cb * kXLd);
                        const float2 x0 = xd_kb[(cb >> 1) + t];
                        int ci[4];
                        mma_s8_k16_zero(ci, A[0], A[1], B[0]);
                        acc[nt][0] = fmaf(static_cast<float>(ci[0]), w0_l * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(ci[1]), w0_l * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(ci[2]), w1_l * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(ci[3]), w1_l * x0.y, acc[nt][3]);
                        mma_s8_k16_zero(ci, A[2], A[3], B[1]);
                        acc[nt][0] = fmaf(static_cast<float>(ci[0]), w0_h * x0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(ci[1]), w0_h * x0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(ci[2]), w1_h * x0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(ci[3]), w1_h * x0.y, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        if (kbx + 1 < n_sb) __syncthreads();
    }

    dn_epilogue_scatter_64<SCATTER>(s_raw, acc, mr0, mr1, warp, lane, t,
                                    c0, cn, r0, n_embd, acc_rows, dst_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)dst_ids; (void)row_w; (void)HQ; (void)HD;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 4a: dn_q4k_scatter_128_k<N_SB_FIXED> (256T, TILE_CN=128, 44,096 B SMEM, 2 CTA/SM, 0-spill)
// ============================================================================================================
template <int N_SB_FIXED, bool SCATTER = true>
__global__ void __launch_bounds__(256, 2) dn_q4k_scatter_128_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    const float* __restrict__ HDS,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DnQ4kSmem128 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tg = lane & 3;
    const int mw = warp >> 2;
    const int nw = warp & 3;
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kQ4kSbBytes;
    const int xd_cols = n_ff >> 5;
    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;

    stage_dn_aligned_sb_256<kQ4kSbBytes, kQ4kRawStride, true>(smem.m.s_raw, dn_base, r0, row_bytes, 0, tid);
    cp_commit();

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc0[nt][k] = 0.0f;
            acc1[nt][k] = 0.0f;
        }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        decode_q4k_half_sb(smem.m.s_raw, smem.m.s_w, smem.m.s_wsm, 0, tid);
        stage_x_and_xq_128(smem.m.s_x, smem.m.s_xq, HQ, HD, HDS, nullptr, c0, cn, n_ff, xd_cols, kbx, 0, tid);
        __syncthreads();

        mma_k4_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xq,
                       row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        __syncthreads();

        decode_q4k_half_sb(smem.m.s_raw, smem.m.s_w, smem.m.s_wsm, 1, tid);
        stage_x_and_xq_128(smem.m.s_x, smem.m.s_xq, HQ, HD, HDS, nullptr, c0, cn, n_ff, xd_cols, kbx, 1, tid);
        __syncthreads();

        if (kbx + 1 < n_sb) {
            stage_dn_aligned_sb_256<kQ4kSbBytes, kQ4kRawStride, true>(
                smem.m.s_raw, dn_base, r0, row_bytes, kbx + 1, tid);
            cp_commit();
        }

        mma_k4_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xq,
                       row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);

        if (kbx + 1 < n_sb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    dn_epilogue_scatter_128<SCATTER>(smem.e.s_ep, acc0, acc1, mw, cb_warp, warp, lane, g, tg,
                                     c0, cn, r0, n_embd, acc_rows, dst_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)dst_ids; (void)row_w; (void)HQ; (void)HD; (void)HDS;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 4: dn_q5k_scatter_128_k<N_SB_FIXED> (256T, TILE_CN=128, 46,144 B SMEM, 2 CTA/SM, 0-spill)
// ============================================================================================================
template <int N_SB_FIXED, bool SCATTER = true>
__global__ void __launch_bounds__(256, 2) dn_q5k_scatter_128_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    const float* __restrict__ HDS,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DnQ5kSmem128 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tg = lane & 3;
    const int mw = warp >> 2;
    const int nw = warp & 3;
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kQ5kSbBytes;
    const int xd_cols = n_ff >> 5;
    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;

    stage_dn_aligned_sb_256<kQ5kSbBytes, kQ5kRawStride, true>(smem.m.s_raw, dn_base, r0, row_bytes, 0, tid);
    cp_commit();

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc0[nt][k] = 0.0f;
            acc1[nt][k] = 0.0f;
        }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        decode_q5k_half_sb(smem.m.s_raw, smem.m.s_w, smem.m.s_wsm, 0, tid);
        stage_x_and_xq_128(smem.m.s_x, smem.m.s_xq, HQ, HD, HDS, nullptr, c0, cn, n_ff, xd_cols, kbx, 0, tid);
        __syncthreads();

        mma_k4_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xq,
                       row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        __syncthreads();

        decode_q5k_half_sb(smem.m.s_raw, smem.m.s_w, smem.m.s_wsm, 1, tid);
        stage_x_and_xq_128(smem.m.s_x, smem.m.s_xq, HQ, HD, HDS, nullptr, c0, cn, n_ff, xd_cols, kbx, 1, tid);
        __syncthreads();

        if (kbx + 1 < n_sb) {
            stage_dn_aligned_sb_256<kQ5kSbBytes, kQ5kRawStride, true>(
                smem.m.s_raw, dn_base, r0, row_bytes, kbx + 1, tid);
            cp_commit();
        }

        mma_k4_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xq,
                       row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);

        if (kbx + 1 < n_sb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    dn_epilogue_scatter_128<SCATTER>(smem.e.s_ep, acc0, acc1, mw, cb_warp, warp, lane, g, tg,
                                     c0, cn, r0, n_embd, acc_rows, dst_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)dst_ids; (void)row_w; (void)HQ; (void)HD; (void)HDS;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 5: dn_q6k_scatter_128_k (256T, TILE_CN=128, 47,136 B SMEM, 2 CTA/SM, 0-spill)
// ============================================================================================================
template <bool SCATTER = true>
__global__ void __launch_bounds__(256, 2) dn_q6k_scatter_128_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DnQ6kSmem128 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tg = lane & 3;
    const int mw = warp >> 2;
    const int nw = warp & 3;
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = n_ff >> 8;
    const int row_bytes = n_sb * kQ6kSbBytes;
    const int xd_cols = n_ff >> 5;
    const int rb_mod16 = row_bytes & 15;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    stage_dn_q6k_sb_256<true>(smem.m.s_raw, dn_base, dn_end, r0, row_bytes, 0, tid);
    cp_commit();

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc0[nt][k] = 0.0f;
            acc1[nt][k] = 0.0f;
        }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        const int k_off = (kbx & 7) * 2;  // 210 % 16 == 2

        decode_q6k_half_sb(smem.m.s_raw, smem.m.s_w, smem.m.s_wsm, r0, rb_mod16, k_off, 0, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, kbx, 0, tid);
        __syncthreads();

        mma_q6k_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xd,
                        row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        __syncthreads();

        decode_q6k_half_sb(smem.m.s_raw, smem.m.s_w, smem.m.s_wsm, r0, rb_mod16, k_off, 1, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, kbx, 1, tid);
        __syncthreads();

        if (kbx + 1 < n_sb) {
            stage_dn_q6k_sb_256<true>(smem.m.s_raw, dn_base, dn_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
        }

        mma_q6k_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_wsm, smem.m.s_xd,
                        row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);

        if (kbx + 1 < n_sb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    dn_epilogue_scatter_128<SCATTER>(smem.e.s_ep, acc0, acc1, mw, cb_warp, warp, lane, g, tg,
                                     c0, cn, r0, n_embd, acc_rows, dst_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)dst_ids; (void)row_w; (void)HQ; (void)HD;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 6a: dn_iq4xs_scatter_64_k<N_SB_FIXED> (128T, TILE_CN=64, 28,704 B SMEM, 2 CTA/SM, m16n8k32)
// ============================================================================================================
template <int N_SB_FIXED, bool SCATTER = true>
__global__ void __launch_bounds__(128, 2) dn_iq4xs_scatter_64_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ __align__(16) uint8_t s_raw[2][64][kIq4xsRawStride];
    __shared__ __align__(16) uint32_t s_x[kTileCn64 * kXLd];
    __shared__ __align__(8) float2 s_xd[kXSubs * kXdStr64];

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int r_g = lane >> 2;
    const int t = lane & 3;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kIq4xsSbBytes;
    const int xd_cols = n_ff >> 5;
    const int rb_mod16 = row_bytes & 15;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    if constexpr (N_SB_FIXED == 2) {
        stage_dn_iq4xs_sb_64<true>(s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
        stage_dn_iq4xs_sb_64<true>(s_raw[1], dn_base, dn_end, r0, row_bytes, 1, tid);
        cp_commit();
    } else {
        stage_dn_iq4xs_sb_64<true>(s_raw[0], dn_base, dn_end, r0, row_bytes, 0, tid);
        cp_commit();
    }

    float acc[kTileCn64 / 8][4];
#pragma unroll
    for (int nt = 0; nt < kTileCn64 / 8; ++nt)
#pragma unroll
        for (int k = 0; k < 4; ++k) acc[nt][k] = 0.0f;

    const int ld_b_lane_off = (lane & 7) * kXLd + (lane >> 4) * 8 + ((lane >> 3) & 1) * 4;
    const int mr0 = warp * 16 + r_g;
    const int mr1 = mr0 + 8;

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        if constexpr (N_SB_FIXED == 2) {
            if (kbx == 0) cp_wait<1>();
            else cp_wait<0>();
        } else {
            if (kbx + 1 < n_sb) {
                stage_dn_iq4xs_sb_64<true>(s_raw[(kbx + 1) & 1], dn_base, dn_end, r0, row_bytes, kbx + 1, tid);
                cp_commit();
                cp_wait<1>();
            } else {
                cp_wait<0>();
            }
        }
        __syncthreads();

        const int k_off_mod16 = (kbx & 1) * 8;
        const int s_off0 = ((r0 + mr0) * rb_mod16 + k_off_mod16) & 15;
        const int s_off1 = ((r0 + mr1) * rb_mod16 + k_off_mod16) & 15;
        const uint8_t* const p0 = s_raw[kbx & 1][mr0] + s_off0;
        const uint8_t* const p1 = s_raw[kbx & 1][mr1] + s_off1;
        const Iq4xsRowPairHdr hdr = load_iq4xs_hdr_pair(p0, p1);

#pragma unroll
        for (int xh = 0; xh < 2; ++xh) {
            stage_x_and_xd_64(s_x, s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, kbx, xh, tid);
            __syncthreads();

#pragma unroll
            for (int kb_l = 0; kb_l < kXSubs; kb_l += 2) {
                const int ib0 = xh * kXSubs + kb_l;
                uint32_t A0[4], A1[4];
                float ws0_0, ws1_0, ws0_1, ws1_1;
                decode_iq4xs_a_pair(p0, p1, hdr, ib0, t, A0[0], A0[1], A0[2], A0[3], ws0_0, ws1_0);
                decode_iq4xs_a_pair(p0, p1, hdr, ib0 + 1, t, A1[0], A1[1], A1[2], A1[3], ws0_1, ws1_1);
#pragma unroll
                for (int nt = 0; nt < kTileCn64 / 8; ++nt) {
                    const int cb = nt * 8;
                    if (cb < cn) {
                        uint32_t B[4];
                        ldmatrix_x4(B, s_x + cb * kXLd + kb_l * 8 + ld_b_lane_off);
                        const float2 d0 = s_xd[kb_l * kXdStr64 + (cb >> 1) + t];
                        const float2 d1 = s_xd[(kb_l + 1) * kXdStr64 + (cb >> 1) + t];
                        int c0i[4], c1i[4];
                        mma_s8_k32_zero(c0i, A0[0], A0[1], A0[2], A0[3], B[0], B[1]);
                        mma_s8_k32_zero(c1i, A1[0], A1[1], A1[2], A1[3], B[2], B[3]);
                        acc[nt][0] = fmaf(static_cast<float>(c0i[0]), ws0_0 * d0.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c0i[1]), ws0_0 * d0.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c0i[2]), ws1_0 * d0.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c0i[3]), ws1_0 * d0.y, acc[nt][3]);
                        acc[nt][0] = fmaf(static_cast<float>(c1i[0]), ws0_1 * d1.x, acc[nt][0]);
                        acc[nt][1] = fmaf(static_cast<float>(c1i[1]), ws0_1 * d1.y, acc[nt][1]);
                        acc[nt][2] = fmaf(static_cast<float>(c1i[2]), ws1_1 * d1.x, acc[nt][2]);
                        acc[nt][3] = fmaf(static_cast<float>(c1i[3]), ws1_1 * d1.y, acc[nt][3]);
                    }
                }
            }
            if (xh == 0) __syncthreads();
        }
        if (kbx + 1 < n_sb) __syncthreads();
    }

    dn_epilogue_scatter_64<SCATTER>(s_raw, acc, mr0, mr1, warp, lane, t,
                                    c0, cn, r0, n_embd, acc_rows, dst_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)dst_ids; (void)row_w; (void)HQ; (void)HD;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

// ============================================================================================================
// Kernel 6b: dn_iq4xs_scatter_128_k<N_SB_FIXED> (256T, TILE_CN=128, 40,224 B SMEM, 2 CTA/SM, m16n8k32, 0-spill)
// ============================================================================================================
template <int N_SB_FIXED, bool SCATTER = true>
__global__ void __launch_bounds__(256, 2) dn_iq4xs_scatter_128_k(
    const uint8_t* __restrict__ slot0,
    const int64_t* __restrict__ slot_at,
    const GroupDesc* __restrict__ groups,
    const int32_t* __restrict__ dst_ids,  // tok_ids when SCATTER, place_ids when !SCATTER
    const float* __restrict__ row_w,      // unused (may be nullptr) when !SCATTER
    const uint8_t* __restrict__ HQ,
    const float* __restrict__ HD,
    float* __restrict__ out,
    size_t down_off,
    int n_embd,
    int n_ff,
    int acc_rows) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
    __shared__ DnIq4xsSmem128 smem;

    const GroupDesc gd = groups[blockIdx.y];
    const int cn = gd.count;
    if (cn <= 0) return;

    const int e = gd.g;
    const int c0 = gd.start;
    const int tid = threadIdx.x;
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int g = lane >> 2;
    const int tg = lane & 3;
    const int mw = warp >> 2;
    const int nw = warp & 3;
    const int cb_warp = nw * 32;
    const int r0 = static_cast<int>(blockIdx.x) * 64;

    const int n_sb = (N_SB_FIXED > 0) ? N_SB_FIXED : (n_ff >> 8);
    const int row_bytes = n_sb * kIq4xsSbBytes;
    const int xd_cols = n_ff >> 5;
    const int rb_mod16 = row_bytes & 15;
    const size_t mat_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(row_bytes);

    const uint8_t* const dn_base = slot0 + static_cast<size_t>(slot_at[e]) + down_off;
    const uint8_t* const dn_end = dn_base + mat_bytes;

    stage_dn_iq4xs_sb_256<true>(smem.m.s_raw, dn_base, dn_end, r0, row_bytes, 0, tid);
    cp_commit();

    float acc0[4][4], acc1[4][4];
#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
#pragma unroll
        for (int k = 0; k < 4; ++k) {
            acc0[nt][k] = 0.0f;
            acc1[nt][k] = 0.0f;
        }
    }

    const int row_a0 = mw * 32;
    const int row_a1 = mw * 32 + 16;

    cp_wait<0>();
    __syncthreads();

#pragma unroll 1
    for (int kbx = 0; kbx < n_sb; ++kbx) {
        const int k_off_mod16 = (kbx & 1) * 8;

        decode_iq4xs_half_sb<false>(smem.m.s_raw, smem.m.s_w, smem.m.s_ws, r0, rb_mod16, k_off_mod16, 0, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, kbx, 0, tid);
        __syncthreads();

        mma_k32_ws_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_ws, smem.m.s_xd,
                           row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);
        __syncthreads();

        decode_iq4xs_half_sb<false>(smem.m.s_raw, smem.m.s_w, smem.m.s_ws, r0, rb_mod16, k_off_mod16, 1, tid);
        stage_x_and_xd_128(smem.m.s_x, smem.m.s_xd, HQ, HD, nullptr, c0, cn, n_ff, xd_cols, kbx, 1, tid);
        __syncthreads();

        if (kbx + 1 < n_sb) {
            stage_dn_iq4xs_sb_256<true>(smem.m.s_raw, dn_base, dn_end, r0, row_bytes, kbx + 1, tid);
            cp_commit();
        }

        mma_k32_ws_half_sb(smem.m.s_w, smem.m.s_x, smem.m.s_ws, smem.m.s_xd,
                           row_a0, row_a1, cb_warp, cn, lane, g, tg, acc0, acc1);

        if (kbx + 1 < n_sb) {
            cp_wait<0>();
            __syncthreads();
        }
    }

    dn_epilogue_scatter_128<SCATTER>(smem.e.s_ep, acc0, acc1, mw, cb_warp, warp, lane, g, tg,
                                     c0, cn, r0, n_embd, acc_rows, dst_ids, row_w, out);
#else
    (void)slot0; (void)slot_at; (void)groups; (void)dst_ids; (void)row_w; (void)HQ; (void)HD;
    (void)out; (void)down_off; (void)n_embd; (void)n_ff; (void)acc_rows;
#endif
}

bool check_common(const Args& a) noexcept {
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    if (!enabled() || !device_supported()) return false;
    if (!a.slot0 || !a.slot_at || !a.bounds || !a.hq || !a.scratch) return false;
    if (a.n_cached <= 0 || a.rc <= 0) return false;
    if (a.n_embd <= 0 || a.n_ff <= 0 || (a.n_embd % 256) != 0 || (a.n_ff % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.slot0) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.hq) & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.scratch) & 3u) != 0) return false;
    const size_t max_groups_sz = static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64);
    if (max_groups_sz == 0 || max_groups_sz > static_cast<size_t>(kMaxGridY)) return false;
    if (a.scratch_bytes < required_scratch_bytes(a.n_cached, a.rc)) return false;
    return true;
}

bool dn_common_ok(const Args& a) noexcept {
    if (!check_common(a)) return false;
    if (!a.out) return false;
    const bool is_q4k = (a.d_type == kTypeQ4K && ext_enabled());
    const bool is_q5k = (a.d_type == kTypeQ5K);
    const bool is_q6k = (a.d_type == kTypeQ6K);
    const bool is_iq4xs = (a.d_type == kTypeIq4xs && ext_enabled());
    if (!is_q4k && !is_q5k && !is_q6k && !is_iq4xs) return false;
    const size_t sb_bytes = is_q4k ? kQ4kSbBytes : (is_q5k ? kQ5kSbBytes : (is_q6k ? kQ6kSbBytes : kIq4xsSbBytes));
    const size_t exp_dn = static_cast<size_t>(a.n_embd) * static_cast<size_t>(a.n_ff / 256) * sb_bytes;
    if (a.d_bytes != exp_dn || (a.d_bytes & 15u) != 0 || (a.down_off & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.out) & 3u) != 0) return false;
    return true;
}

template <bool SCATTER>
bool launch_dn(const Args& a, void* stream, bool plan_groups) noexcept {
    if constexpr (SCATTER) {
        if (!dn_scatter_ok(a)) return false;
    } else {
        if (!dn_ok(a)) return false;
    }
    const bool use_128 = uses_128_tile(a.n_cached, a.rc);
    const int max_groups = use_128
                               ? static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 128))
                               : static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64));
    auto* const groups = static_cast<GroupDesc*>(a.scratch);
    const auto* const h_q = static_cast<const uint8_t*>(a.hq);
    const auto* const h_d = reinterpret_cast<const float*>(
        h_q + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff));
    const auto* const h_ds = h_d + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff / 32);
    const int32_t* const dst_ids = SCATTER ? a.tok_ids : a.place_ids;
    const float* const row_w = SCATTER ? a.row_w : nullptr;

    cudaStream_t s = cs(stream);
    if (use_128) {
        if constexpr (SCATTER) {
            if (dn_strip_order_enabled()) {
                plan_groups_dn_strip_k<128><<<1, 256, 0, s>>>(
                    a.bounds, a.tok_ids, a.n_cached, a.rc, groups, max_groups);
                if (!report_cuda_err("run_dn_scatter plan_groups_dn_strip_k<128>")) return false;
            } else {
                plan_groups_k<128><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
                if (!report_cuda_err("run_dn_scatter plan_groups_k<128>")) return false;
            }
        } else {
            plan_groups_k<128><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
            if (!report_cuda_err("run_dn plan_groups_k<128>")) return false;
        }
    } else if (plan_groups) {
        plan_groups_k<64><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
        if (!report_cuda_err(SCATTER ? "run_dn_scatter plan_groups_k<64>" : "run_dn plan_groups_k<64>")) {
            return false;
        }
    }

    const dim3 dn_grid(static_cast<unsigned>(a.n_embd / 64), static_cast<unsigned>(max_groups));
    if (a.d_type == kTypeIq4xs) {
        if (use_128) {
            if (a.n_ff == 512) {
                dn_iq4xs_scatter_128_k<2, SCATTER><<<dn_grid, 256, 0, s>>>(
                    a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d,
                    a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
            } else {
                dn_iq4xs_scatter_128_k<0, SCATTER><<<dn_grid, 256, 0, s>>>(
                    a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d,
                    a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
            }
            return report_cuda_err(SCATTER ? "dn_iq4xs_scatter_128_k" : "dn_iq4xs_128_k");
        }
        if (a.n_ff == 512) {
            dn_iq4xs_scatter_64_k<2, SCATTER><<<dn_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        } else {
            dn_iq4xs_scatter_64_k<0, SCATTER><<<dn_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        }
        return report_cuda_err(SCATTER ? "dn_iq4xs_scatter_64_k" : "dn_iq4xs_64_k");
    }
    if (a.d_type == kTypeQ4K) {
        if (use_128) {
            if (a.n_ff == 512) {
                dn_q4k_scatter_128_k<2, SCATTER><<<dn_grid, 256, 0, s>>>(
                    a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d, h_ds,
                    a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
            } else {
                dn_q4k_scatter_128_k<0, SCATTER><<<dn_grid, 256, 0, s>>>(
                    a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d, h_ds,
                    a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
            }
            return report_cuda_err(SCATTER ? "dn_q4k_scatter_128_k" : "dn_q4k_128_k");
        }
        if (a.n_ff == 512) {
            dn_q4k_scatter_64_k<2, SCATTER><<<dn_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d, h_ds,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        } else {
            dn_q4k_scatter_64_k<0, SCATTER><<<dn_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d, h_ds,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        }
        return report_cuda_err(SCATTER ? "dn_q4k_scatter_64_k" : "dn_q4k_64_k");
    }
    if (a.d_type == kTypeQ5K) {
        if (use_128) {
            if (a.n_ff == 512) {
                dn_q5k_scatter_128_k<2, SCATTER><<<dn_grid, 256, 0, s>>>(
                    a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d, h_ds,
                    a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
            } else {
                dn_q5k_scatter_128_k<0, SCATTER><<<dn_grid, 256, 0, s>>>(
                    a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d, h_ds,
                    a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
            }
            return report_cuda_err(SCATTER ? "dn_q5k_scatter_128_k" : "dn_q5k_128_k");
        }
        if (a.n_ff == 512) {
            dn_q5k_scatter_64_k<2, SCATTER><<<dn_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d, h_ds,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        } else {
            dn_q5k_scatter_64_k<0, SCATTER><<<dn_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d, h_ds,
                a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        }
        return report_cuda_err(SCATTER ? "dn_q5k_scatter_64_k" : "dn_q5k_64_k");
    }

    if (use_128) {
        dn_q6k_scatter_128_k<SCATTER><<<dn_grid, 256, 0, s>>>(
            a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d,
            a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
        return report_cuda_err(SCATTER ? "dn_q6k_scatter_128_k" : "dn_q6k_128_k");
    }
    if (a.n_ff == 512) {
        dn_q6k_scatter_64_k<2, SCATTER><<<dn_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d,
            a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    } else {
        dn_q6k_scatter_64_k<0, SCATTER><<<dn_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, dst_ids, row_w, h_q, h_d,
            a.out, a.down_off, a.n_embd, a.n_ff, a.acc_rows);
    }
    return report_cuda_err(SCATTER ? "dn_q6k_scatter_64_k" : "dn_q6k_64_k");
}

}  // namespace

bool enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return tier_or_env_enabled(false);
}

bool ext_enabled() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return tier_or_env_enabled(true);
}

void set_override(int mode) noexcept {
    g_override.store(mode, std::memory_order_relaxed);
}

bool device_supported() noexcept {
    // Never swallow a pre-existing sticky CUDA error.
    if (cudaPeekAtLastError() != cudaSuccess) return false;
    int dev = 0;
    if (cudaGetDevice(&dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (dev < 0 || dev >= kMaxDevs) return false;
    const int cached = g_dev_supported[dev].load(std::memory_order_acquire);
    if (cached != 0) return cached == 2;
    int major = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, dev) != cudaSuccess) {
        (void)cudaGetLastError();
        return false;
    }
    if (major < 8) {
        g_dev_supported[dev].store(1, std::memory_order_release);
        return false;
    }
    auto check_kernel_sm80 = [&](const void* fn, bool& ok_out) -> bool {
        cudaFuncAttributes fa{};
        const cudaError_t err = cudaFuncGetAttributes(&fa, fn);
        if (err == cudaErrorStreamCaptureUnsupported) {
            // Transient during CUDA Graph capture before first warm-up: do not cache failure.
            (void)cudaGetLastError();
            return false;
        }
        if (err != cudaSuccess) {
            (void)cudaGetLastError();
            if (err == cudaErrorNoKernelImageForDevice || err == cudaErrorInvalidDeviceFunction) {
                g_dev_supported[dev].store(1, std::memory_order_release);
            }
            return false;
        }
        ok_out = ok_out && (fa.ptxVersion >= 80 && fa.binaryVersion >= 80);
        return true;
    };
    bool ok = true;
    if (!check_kernel_sm80(reinterpret_cast<const void*>(gu_q4k_tc_64_k<8>), ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(gu_q5k_tc_64_k<8>), ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(gu_iq4xs_tc_64_k<8>), ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(dn_q4k_scatter_64_k<2>), ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(dn_iq4xs_scatter_64_k<2>), ok) ||
        !check_kernel_sm80(reinterpret_cast<const void*>(dn_iq4xs_scatter_128_k<2>), ok)) {
        return false;
    }
    g_dev_supported[dev].store(ok ? 2 : 1, std::memory_order_release);
    return ok;
}

bool gu_ok(const Args& a) noexcept {
    if (!check_common(a)) return false;
    if (!a.tok_ids || !a.xq || a.q_rows <= 0) return false;
    const bool is_q4k = (a.gu_type == kTypeQ4K && a.u_type == kTypeQ4K);
    const bool is_q5k = (a.gu_type == kTypeQ5K && a.u_type == kTypeQ5K);
    const bool is_iq4xs = (a.gu_type == kTypeIq4xs && a.u_type == kTypeIq4xs && ext_enabled());
    if (!is_q4k && !is_q5k && !is_iq4xs) return false;
    const size_t sb_bytes = is_q4k ? kQ4kSbBytes : (is_q5k ? kQ5kSbBytes : kIq4xsSbBytes);
    const size_t exp_gu = static_cast<size_t>(a.n_ff) * static_cast<size_t>(a.n_embd / 256) * sb_bytes;
    if (a.gu_bytes != exp_gu || (a.gu_bytes & 15u) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(a.xq) & 15u) != 0) return false;
    return true;
}

bool dn_ok(const Args& a) noexcept {
    return dn_common_ok(a) && a.place_ids && (reinterpret_cast<uintptr_t>(a.place_ids) & 3u) == 0 &&
           a.acc_rows >= a.rc;
}

bool dn_scatter_ok(const Args& a) noexcept {
    return dn_common_ok(a) && a.tok_ids && a.row_w && a.acc_rows > 0;
}

bool run_gu(const Args& a, void* stream, bool plan_groups) noexcept {
    if (!gu_ok(a)) return false;
    const int max_groups = static_cast<int>(static_cast<size_t>(a.n_cached) + static_cast<size_t>(a.rc / 64));
    auto* const groups = static_cast<GroupDesc*>(a.scratch);
    const auto* const x_q = static_cast<const uint8_t*>(a.xq);
    const auto* const x_d = reinterpret_cast<const float*>(
        x_q + static_cast<size_t>(a.q_rows) * static_cast<size_t>(a.n_embd));
    const auto* const x_ds = x_d + static_cast<size_t>(a.q_rows) * static_cast<size_t>(a.n_embd / 32);
    auto* const h_q = static_cast<uint8_t*>(a.hq);
    auto* const h_d = reinterpret_cast<float*>(h_q + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff));
    auto* const h_ds = h_d + static_cast<size_t>(a.rc) * static_cast<size_t>(a.n_ff / 32);

    cudaStream_t s = cs(stream);
    if (plan_groups) {
        plan_groups_k<64><<<1, 256, 0, s>>>(a.bounds, a.n_cached, a.rc, groups, max_groups);
        if (!report_cuda_err("run_gu plan_groups_k<64>")) return false;
    }

    const dim3 gu_grid(static_cast<unsigned>(a.n_ff / 32), static_cast<unsigned>(max_groups));
    if (a.gu_type == kTypeIq4xs) {
        if (a.n_embd == 2048) {
            gu_iq4xs_tc_64_k<8><<<gu_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        } else {
            gu_iq4xs_tc_64_k<0><<<gu_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        }
        return report_cuda_err("gu_iq4xs_tc_64_k");
    }
    if (a.gu_type == kTypeQ5K) {
        if (a.n_embd == 2048) {
            gu_q5k_tc_64_k<8><<<gu_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d, x_ds,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        } else {
            gu_q5k_tc_64_k<0><<<gu_grid, 128, 0, s>>>(
                a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d, x_ds,
                h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
        }
        return report_cuda_err("gu_q5k_tc_64_k");
    }
    if (a.n_embd == 2048) {
        gu_q4k_tc_64_k<8><<<gu_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d, x_ds,
            h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    } else {
        gu_q4k_tc_64_k<0><<<gu_grid, 128, 0, s>>>(
            a.slot0, a.slot_at, groups, a.tok_ids, x_q, x_d, x_ds,
            h_q, h_d, h_ds, a.n_embd, a.n_ff, a.clamp_limit);
    }
    return report_cuda_err("gu_q4k_tc_64_k");
}

bool run_dn(const Args& a, void* stream, bool plan_groups) noexcept {
    return launch_dn<false>(a, stream, plan_groups);
}

bool run_dn_scatter(const Args& a, void* stream, bool plan_groups) noexcept {
    return launch_dn<true>(a, stream, plan_groups);
}

void preload_cubins_impl() noexcept {
    cudaFuncAttributes fa{};
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_q4k_tc_64_k<8>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_q5k_tc_64_k<8>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(gu_iq4xs_tc_64_k<8>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q4k_scatter_64_k<2, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q4k_scatter_128_k<2, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q5k_scatter_64_k<2, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q5k_scatter_128_k<2, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q6k_scatter_64_k<2, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q6k_scatter_128_k<true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_iq4xs_scatter_64_k<2, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_iq4xs_scatter_128_k<2, true>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q4k_scatter_64_k<2, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q4k_scatter_128_k<2, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q5k_scatter_64_k<2, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q5k_scatter_128_k<2, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q6k_scatter_64_k<2, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_q6k_scatter_128_k<false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_iq4xs_scatter_64_k<2, false>));
    (void) cudaFuncGetAttributes(&fa, reinterpret_cast<const void*>(dn_iq4xs_scatter_128_k<2, false>));
}

}  // namespace strata::poly::moe_kquant_tc

namespace strata::poly::qwen4_preload_detail {
void preload_moe_kquant_tc_cubins() noexcept { moe_kquant_tc::preload_cubins_impl(); }
}  // namespace strata::poly::qwen4_preload_detail

#endif  // !STRATA_POLY_NO_SM80_CUDA
