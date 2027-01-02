// src/poly/muse_nvfp4_dense.cu - Persistent native ModelOpt QAT NVFP4 dense linear engine
// for Muse-Glimmer-1.5-30B target and wide NVFP4 DFlash-2 drafter on Blackwell sm_120+ (sm_121a GB10 UMA).
//
// Zero duplicate weights, 0 B stack kernels, pre-cached cuBLASLt NVFP4 (sk=1, ws=0B preferred,
// POINTER_MODE_DEVICE) with 100% CUDA Graph capture/replay parity.
// Compiles cleanly as no-op stubs on HIP and CUDA < 12.8.
#include "muse_nvfp4_dense.hpp"
#include "muse_prefill_fuse.hpp"
#include "cuda_tier_query.hpp"
#include "poly_env.hpp"

#include <atomic>
#include <cstdlib>

#ifndef STRATA_MUSE_NVFP4_DENSE_ENABLED
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP) && defined(STRATA_CUBLASLT_MXFP8)

#include <cublasLt.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>

#if defined(CUDART_VERSION) && CUDART_VERSION >= 12080 && \
    defined(CUBLAS_VER_MAJOR) && (CUBLAS_VER_MAJOR >= 13 || (CUBLAS_VER_MAJOR == 12 && CUBLAS_VER_MINOR >= 8))
#  if defined(__has_include)
#    if __has_include(<cuda_fp4.h>)
#      define STRATA_MUSE_NVFP4_DENSE_ENABLED 1
#    endif
#  else
#    define STRATA_MUSE_NVFP4_DENSE_ENABLED 1
#  endif
#endif

#if defined(STRATA_MUSE_NVFP4_DENSE_ENABLED) && STRATA_MUSE_NVFP4_DENSE_ENABLED
#  include <cuda_fp4.h>
#endif

#endif  // !HIP && STRATA_CUBLASLT_MXFP8
#endif  // !STRATA_MUSE_NVFP4_DENSE_ENABLED

#ifndef STRATA_MUSE_NVFP4_DENSE_ENABLED
#  define STRATA_MUSE_NVFP4_DENSE_ENABLED 0
#endif

#if STRATA_MUSE_NVFP4_DENSE_ENABLED
#  include "dense_vmm_elastic.hpp"
#  include "muse_nvfp4_narrow_tc.cuh"
#  if defined(__linux__)
#    include <sys/mman.h>
#    include <unistd.h>
#  endif
#endif

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace strata::poly::muse_nvfp4_dense {
namespace {

std::atomic<int> g_enabled_override{-1};
std::atomic<int> g_head_f32_override{-1};
std::atomic<int> g_sm120_plan_override{-1};
std::atomic<int> g_sm121_l2_prefill_override{-1};

}  // namespace

int override_for_test() noexcept {
    return g_enabled_override.load(std::memory_order_relaxed);
}

void set_enabled_for_test(int mode) noexcept {
    g_enabled_override.store(mode, std::memory_order_relaxed);
}

int env_value() noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    static const int v = strata::poly::env::env_tri("STRATA_CUDA_MUSE_NVFP4_DENSE");
    return v;
#else
    return -1;
#endif
}

bool enabled() noexcept {
    const int ov = g_enabled_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    const int ev = env_value();
    if (ev >= 0) return ev != 0;
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    return STRATA_CUDA_TIER_BOOL("muse_nvfp4_dense");
#else
    return false;
#endif
}

void set_head_f32_for_test(int mode) noexcept {
    g_head_f32_override.store(mode, std::memory_order_relaxed);
}

bool head_f32_enabled() noexcept {
    const int ov = g_head_f32_override.load(std::memory_order_relaxed);
    return ov > 0;
}

void set_sm120_plan_for_test(int mode) noexcept {
    g_sm120_plan_override.store(mode, std::memory_order_relaxed);
}

bool sm120_plan_enabled(int sm_count) noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    const int ov = g_sm120_plan_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = strata::poly::env::env_tri("STRATA_CUDA_MUSE_NVFP4_SM120_PLAN");
    if (env == 0) return false;
    if (env > 0) return true;
    cuda_detail::cuda_tier_query_register_anchor();
    return cuda_detail::cuda_autotune_enabled() && cuda_detail::cuda_tier_muse_nvfp4_high_sm(sm_count);
#else
    (void) sm_count;
    return false;
#endif
}

void set_sm121_l2_prefill_for_test(int mode) noexcept {
    g_sm121_l2_prefill_override.store(mode, std::memory_order_relaxed);
}

bool sm121_l2_prefill_enabled(int sm_count) noexcept {
#if !defined(__HIPCC__) && !defined(STRATA_USE_HIP)
    const int ov = g_sm121_l2_prefill_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    cuda_detail::cuda_tier_query_register_anchor();
    return cuda_detail::cuda_autotune_enabled() && !sm120_plan_enabled(sm_count) &&
           cuda_detail::cuda_tier_is_sm121_gb10_uma();
#else
    (void) sm_count;
    return false;
#endif
}

#if !STRATA_MUSE_NVFP4_DENSE_ENABLED

bool device_supported(int) noexcept { return false; }

void split_qkv_gate(const float*, float*, float*, float*, float*, int, int, int, void*) {}
void split_qkv(const float*, float*, float*, float*, int, int, int, void*) {}
void split_2way(const float*, float*, float*, int, int, int, void*) {}

struct Nvfp4LinearCtx::Impl {};

Nvfp4LinearCtx::Nvfp4LinearCtx() = default;
Nvfp4LinearCtx::~Nvfp4LinearCtx() = default;
Nvfp4LinearCtx::Nvfp4LinearCtx(Nvfp4LinearCtx&&) noexcept = default;
Nvfp4LinearCtx& Nvfp4LinearCtx::operator=(Nvfp4LinearCtx&&) noexcept = default;

void Nvfp4LinearCtx::reset() noexcept {}
void Nvfp4LinearCtx::begin_pass(int, int, bool) {}
void Nvfp4LinearCtx::end_upload(void*) {}
size_t Nvfp4LinearCtx::arena_bytes() const noexcept { return 0; }
size_t Nvfp4LinearCtx::scratch_bytes() const noexcept { return 0; }
size_t Nvfp4LinearCtx::release_scratch() noexcept { return 0; }
bool Nvfp4LinearCtx::restore_scratch(std::string*) noexcept { return true; }
size_t Nvfp4LinearCtx::released_scratch_bytes() const noexcept { return 0; }
size_t Nvfp4LinearCtx::shed_arena_vmm(size_t, void*, const std::function<void()>&) { return 0; }
bool Nvfp4LinearCtx::restore_arena_vmm(void*, std::string*) { return true; }
size_t Nvfp4LinearCtx::arena_shed_bytes() const noexcept { return 0; }
size_t Nvfp4LinearCtx::arena_vmm_mapped_bytes() const noexcept { return 0; }
bool Nvfp4LinearCtx::arena_vmm_active() const noexcept { return false; }
int Nvfp4LinearCtx::sm_count() const noexcept { return 0; }
bool Nvfp4LinearCtx::sm120_plan_active() const noexcept { return false; }
uint64_t Nvfp4LinearCtx::narrow_tc_launches_for_test() const noexcept { return 0; }
bool Nvfp4LinearCtx::replay_narrow_tc_strided_for_test(const Nvfp4Matrix&, float*, int, int, void*, int) {
    return false;
}
size_t Nvfp4LinearCtx::y_pad_cap_for_test(int) const noexcept { return 0; }
size_t Nvfp4LinearCtx::nv4_plan_count_for_test() const noexcept { return 0; }
int Nvfp4LinearCtx::bf16_last_bench_tried_for_test() const noexcept { return 0; }
size_t Nvfp4LinearCtx::bf16_plan_ws_bytes_for_test(int, int, int) const noexcept { return 0; }
bool Nvfp4LinearCtx::sm121_l2_prefill_active() const noexcept { return false; }
bool Nvfp4LinearCtx::sm121_pad16_active() const noexcept { return false; }
uint32_t* Nvfp4LinearCtx::slot_amax_u32(int) const noexcept { return nullptr; }

Nvfp4Matrix Nvfp4LinearCtx::reserve_or_upload_ggml(int, const void*, int, int, float, float, bool, void*) {
    return {};
}
Nvfp4Matrix Nvfp4LinearCtx::reserve_or_upload_ggml_fused(int, const void* const*, const int*, int, int, float, float,
                                                         bool, void*) {
    return {};
}
Nvfp4Matrix Nvfp4LinearCtx::reserve_or_upload_ggml_paired(int, const void*, const void*, int, int, int, float, float,
                                                          bool, void*) {
    return {};
}
Nvfp4Matrix Nvfp4LinearCtx::reserve_or_upload_modelopt(int, const void* const*, const void* const*, const int*, int,
                                                       int, float, void*) {
    return {};
}
void Nvfp4LinearCtx::prewarm(int, int, int, const int*, int, const int*, int, void*, bool, int, bool) {}
void Nvfp4LinearCtx::prewarm_sm121_prefill(int, int, int, int, int, int, const int*, int, void*, bool) {}
void Nvfp4LinearCtx::ensure_bf16_plan(int, int, int, void*, bool) {}
void Nvfp4LinearCtx::matmul(const Nvfp4Matrix&, const float*, float*, int, void*, int, bool) {}
void Nvfp4LinearCtx::matmul_from_bf16(const Nvfp4Matrix&, const void*, bool, void*, bool, int, void*, int) {}
void Nvfp4LinearCtx::swiglu_down(const Nvfp4Matrix&, const float*, float*, float*, int, int, void*, int) {}
void Nvfp4LinearCtx::ffn_paired_l2_prefill(const Nvfp4Matrix&, const Nvfp4Matrix&, const void*, bool, const float*,
                                           float, float*, const float*, float, void*, bool, int, int, void*, int) {}
void Nvfp4LinearCtx::ffn_paired_decode(const Nvfp4Matrix&, const Nvfp4Matrix&, const float*, float*, float*, float*,
                                       int, int, void*, int) {}
bool Nvfp4LinearCtx::bf16_matmul_f32(const void*, const float*, float*, int, int, int, void*, int) { return false; }

#else  // STRATA_MUSE_NVFP4_DENSE_ENABLED

namespace {

constexpr int kMaxDevices = 64;
constexpr size_t kUploadStageBytes = size_t(64) << 20;  // 64 MiB reusable H2D staging (freed in end_upload)
constexpr int kUploadStageSlots = 2;
constexpr size_t kUploadSlotBytes = kUploadStageBytes / kUploadStageSlots;  // 32 MiB per sm121 ping-pong slot
constexpr size_t kMaxLtWorkspaceBytes = size_t(32) << 20;
constexpr int kMaxMChunk = 4096;
constexpr int kStripN = 4096;
constexpr int kNumSlots = 2;

inline size_t align256(size_t n) noexcept { return (n + 255u) & ~size_t(255u); }
inline int pad16(int n) noexcept { return (n + 15) & ~15; }
inline int pad128(int n) noexcept { return (n + 127) & ~127; }
inline int k_sc_pad(int k) noexcept { return (((k / 16) + 3) / 4) * 4; }

inline cudaStream_t as_stream(void* s) noexcept { return static_cast<cudaStream_t>(s); }

inline void ck_cuda(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        throw std::runtime_error(std::string("muse_nvfp4_dense: ") + what + ": " + cudaGetErrorString(e));
    }
}

inline void ck_lt(cublasStatus_t e, const char* what) {
    if (e != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string("muse_nvfp4_dense: ") + what + " (cublasStatus=" +
                                 std::to_string(static_cast<int>(e)) + ")");
    }
}

inline void advise_sequential_read(const void* ptr, size_t bytes) noexcept {
#if defined(__linux__)
    if (!ptr || bytes < (size_t(1) << 20)) return;
    static const long raw_ps = ::sysconf(_SC_PAGESIZE);
    if (raw_ps <= 0) return;
    const uintptr_t ps = static_cast<uintptr_t>(raw_ps);
    if ((ps & (ps - 1u)) != 0u) return;
    const uintptr_t addr = reinterpret_cast<uintptr_t>(ptr);
    const uintptr_t aligned = addr & ~(ps - 1u);
    const size_t prefix = static_cast<size_t>(addr - aligned);
    const size_t mask = static_cast<size_t>(ps - 1u);
    if (bytes > std::numeric_limits<size_t>::max() - prefix - mask) return;
    const size_t len = (bytes + prefix + mask) & ~mask;
    (void) ::madvise(reinterpret_cast<void*>(aligned), len, MADV_SEQUENTIAL);
#else
    (void) ptr;
    (void) bytes;
#endif
}

// ------------------------------------------------------------------ Device Helpers & Kernels (0 B stack)

__device__ __host__ __forceinline__ size_t sf_swizzle_128x4(int r, int k_blk, int k_sc_pad16) noexcept {
    const size_t tile_r = static_cast<size_t>(r) >> 7;
    const size_t tile_k = static_cast<size_t>(k_blk) >> 2;
    const size_t r_mod = static_cast<size_t>(r) & 31u;
    const size_t r_grp = (static_cast<size_t>(r) >> 5) & 3u;
    const size_t k_in = static_cast<size_t>(k_blk) & 3u;
    const size_t tiles_per_row = static_cast<size_t>(k_sc_pad16) >> 2;
    return (tile_r * tiles_per_row + tile_k) * 512u + r_mod * 16u + r_grp * 4u + k_in;
}

__device__ __forceinline__ float dev_ue4m3_to_f32_exact(uint8_t x) {
    const uint8_t ax = x & 0x7Fu;
    if (ax == 0u || ax == 0x7Fu) return 0.0f;
    const uint32_t e = (ax >> 3) & 0x0Fu;
    const uint32_t m = ax & 0x07u;
    if (e == 0u) return static_cast<float>(m) * (1.0f / 512.0f);
    return __uint_as_float(((e + 120u) << 23) | (m << 20));
}

#if !defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ float dev_e2m1_nib_to_f32(uint32_t nib) {
    constexpr float kMag[8] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f};
    const float v = kMag[nib & 7u];
    return (nib & 8u) ? -v : v;
}
#endif

__device__ __forceinline__ float2 dev_e2m1x2_to_f32x2(uint8_t b) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    const __half2_raw h2 = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(b), __NV_E2M1);
    return __half22float2(__half2(h2));
#else
    return make_float2(dev_e2m1_nib_to_f32(b & 0x0Fu), dev_e2m1_nib_to_f32(b >> 4));
#endif
}

__device__ __forceinline__ uint8_t dev_encode_ue4m3(float x, float& decoded) {
    if (!(x > 0.0f)) {
        decoded = 0.0f;
        return 0u;
    }
    const __nv_fp8_e4m3 fp8(fminf(x, 448.0f));
    decoded = static_cast<float>(fp8);
    return fp8.__x;
}

#if !defined(__CUDA_ARCH_FEAT_SM120_ALL) && !defined(__CUDA_ARCH_FEAT_SM121_ALL)
__device__ __forceinline__ uint32_t cvt_f32_to_e2m1_fast(float v) {
    const float f = fabsf(v);
    const uint32_t s = (__float_as_uint(v) >> 28) & 8u;
    const uint32_t m =
        static_cast<uint32_t>(f > 0.25f) +
        static_cast<uint32_t>(f >= 0.75f) +
        static_cast<uint32_t>(f > 1.25f) +
        static_cast<uint32_t>(f >= 1.75f) +
        static_cast<uint32_t>(f > 2.5f) +
        static_cast<uint32_t>(f >= 3.5f) +
        static_cast<uint32_t>(f > 5.0f);
    return s | m;
}
#endif

__device__ __forceinline__ uint8_t dev_pack_e2m1x2(float lo, float hi) {
#if defined(__CUDA_ARCH_FEAT_SM120_ALL) || defined(__CUDA_ARCH_FEAT_SM121_ALL)
    return static_cast<uint8_t>(__nv_cvt_float2_to_fp4x2(make_float2(lo, hi), __NV_E2M1, cudaRoundNearest));
#else
    return static_cast<uint8_t>(cvt_f32_to_e2m1_fast(lo) | (cvt_f32_to_e2m1_fast(hi) << 4));
#endif
}

__device__ __forceinline__ float dev_silu(float x) {
    return x / (1.0f + expf(-x));
}

__device__ __forceinline__ float dev_warp_sum(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}

__device__ __forceinline__ float dev_warp_max(float v) {
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

__device__ __forceinline__ void repack_ggml_nvfp4_block_to_cublaslt(const uint8_t* __restrict__ blk,
                                                                    uint8_t* __restrict__ dst_fp4,
                                                                    uint8_t* __restrict__ dst_sf,
                                                                    int dst_row,
                                                                    int g64,
                                                                    int blocks64_per_row,
                                                                    int k_sc_pad16) {
    const uint32_t s4 = static_cast<uint32_t>(blk[0]) | (static_cast<uint32_t>(blk[1]) << 8) |
                        (static_cast<uint32_t>(blk[2]) << 16) | (static_cast<uint32_t>(blk[3]) << 24);
    *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(dst_row, g64 * 4, k_sc_pad16)) = s4;

    uint8_t* out_row = dst_fp4 + static_cast<size_t>(dst_row) * (static_cast<size_t>(blocks64_per_row) * 32u) +
                       static_cast<size_t>(g64) * 32u;

#pragma unroll
    for (int sb = 0; sb < 4; ++sb) {
        const uint8_t* in = blk + 4u + sb * 8u;
        const uint8_t i0 = in[0], i1 = in[1], i2 = in[2], i3 = in[3];
        const uint8_t i4 = in[4], i5 = in[5], i6 = in[6], i7 = in[7];

        const uint32_t o0 = static_cast<uint32_t>((i0 & 0x0Fu) | ((i1 & 0x0Fu) << 4));
        const uint32_t o1 = static_cast<uint32_t>((i2 & 0x0Fu) | ((i3 & 0x0Fu) << 4));
        const uint32_t o2 = static_cast<uint32_t>((i4 & 0x0Fu) | ((i5 & 0x0Fu) << 4));
        const uint32_t o3 = static_cast<uint32_t>((i6 & 0x0Fu) | ((i7 & 0x0Fu) << 4));

        const uint32_t o4 = static_cast<uint32_t>((i0 >> 4) | (i1 & 0xF0u));
        const uint32_t o5 = static_cast<uint32_t>((i2 >> 4) | (i3 & 0xF0u));
        const uint32_t o6 = static_cast<uint32_t>((i4 >> 4) | (i5 & 0xF0u));
        const uint32_t o7 = static_cast<uint32_t>((i6 >> 4) | (i7 & 0xF0u));

        uint2 w8;
        w8.x = o0 | (o1 << 8) | (o2 << 16) | (o3 << 24);
        w8.y = o4 | (o5 << 8) | (o6 << 16) | (o7 << 24);
        *reinterpret_cast<uint2*>(out_row + sb * 8u) = w8;
    }
}

// Repack ggml block_nvfp4 (36 B / 64 elems, split-half nibbles) -> cuBLASLt adjacent E2M1 + 128x4 swizzled scales.
__global__ void __launch_bounds__(256)
repack_ggml_nvfp4_to_cublaslt_kernel(const uint8_t* __restrict__ src_ggml,
                                     uint8_t* __restrict__ dst_fp4,
                                     uint8_t* __restrict__ dst_sf,
                                     int dst_row0,
                                     int row_count,
                                     int blocks64_per_row,
                                     int k_sc_pad16) {
    const size_t total = static_cast<size_t>(row_count) * static_cast<size_t>(blocks64_per_row);
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const int row_local = static_cast<int>(idx / static_cast<size_t>(blocks64_per_row));
    const int g64 = static_cast<int>(idx - static_cast<size_t>(row_local) * static_cast<size_t>(blocks64_per_row));
    const int row = dst_row0 + row_local;

    repack_ggml_nvfp4_block_to_cublaslt(
        src_ggml + idx * 36u, dst_fp4, dst_sf, row, g64, blocks64_per_row, k_sc_pad16);
}

// Repack contiguous ggml block_nvfp4 rows [src_row0, src_row0 + row_count) of one half (half=0: host_a, half=1: host_b)
// directly into interleaved [a_chunk(ns_p), b_chunk(ns_p)] cuBLASLt paired layout (exact match on partial tail pairs).
__global__ void __launch_bounds__(256)
repack_ggml_nvfp4_to_cublaslt_paired_kernel(const uint8_t* __restrict__ src_ggml,
                                            uint8_t* __restrict__ dst_fp4,
                                            uint8_t* __restrict__ dst_sf,
                                            int src_row0,
                                            int row_count,
                                            int n_half,
                                            int pair_n,
                                            int half,
                                            int blocks64_per_row,
                                            int k_sc_pad16) {
    const size_t total = static_cast<size_t>(row_count) * static_cast<size_t>(blocks64_per_row);
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const int row_local = static_cast<int>(idx / static_cast<size_t>(blocks64_per_row));
    const int g64 = static_cast<int>(idx - static_cast<size_t>(row_local) * static_cast<size_t>(blocks64_per_row));
    const int r = src_row0 + row_local;
    const int pair_idx = r / pair_n;
    const int col0 = pair_idx * pair_n;
    const int ns_p = (n_half - col0 < pair_n) ? (n_half - col0) : pair_n;
    const int dst_row = 2 * col0 + half * ns_p + (r - col0);

    repack_ggml_nvfp4_block_to_cublaslt(
        src_ggml + idx * 36u, dst_fp4, dst_sf, dst_row, g64, blocks64_per_row, k_sc_pad16);
}

// Swizzle linear UE4M3 scales [row_count, blocks64_per_row * 4] -> 128x4 cuBLASLt scale layout.
__global__ void __launch_bounds__(256)
swizzle_sf_linear_to_128x4_kernel(const uint8_t* __restrict__ src_sf,
                                  uint8_t* __restrict__ dst_sf,
                                  int dst_row0,
                                  int row_count,
                                  int blocks64_per_row,
                                  int k_sc_pad16) {
    const size_t total = static_cast<size_t>(row_count) * static_cast<size_t>(blocks64_per_row);
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const int row_local = static_cast<int>(idx / static_cast<size_t>(blocks64_per_row));
    const int g64 = static_cast<int>(idx - static_cast<size_t>(row_local) * static_cast<size_t>(blocks64_per_row));
    const int row = dst_row0 + row_local;

    const uint32_t s4 = *reinterpret_cast<const uint32_t*>(src_sf + idx * 4u);
    *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) = s4;
}

// Zero padding rows [n_out, n_out_pad128) in both d_fp4 and swizzled d_sf.
__global__ void __launch_bounds__(256)
zero_nvfp4_tail_rows_kernel(uint8_t* __restrict__ dst_fp4,
                            uint8_t* __restrict__ dst_sf,
                            int n_out,
                            int n_out_pad128,
                            int blocks64_per_row,
                            int k_sc_pad16) {
    const int pad_rows = n_out_pad128 - n_out;
    if (pad_rows <= 0) return;
    const size_t total = static_cast<size_t>(pad_rows) * static_cast<size_t>(blocks64_per_row);
    const size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (idx >= total) return;

    const int rl = static_cast<int>(idx / static_cast<size_t>(blocks64_per_row));
    const int g64 = static_cast<int>(idx - static_cast<size_t>(rl) * static_cast<size_t>(blocks64_per_row));
    const int row = n_out + rl;

    uint4* fp4_p = reinterpret_cast<uint4*>(
        dst_fp4 + static_cast<size_t>(row) * (static_cast<size_t>(blocks64_per_row) * 32u) +
        static_cast<size_t>(g64) * 32u);
    fp4_p[0] = make_uint4(0u, 0u, 0u, 0u);
    fp4_p[1] = make_uint4(0u, 0u, 0u, 0u);
    *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) = 0u;
}

// Single-block amax -> d_gx & d_alpha (used when n_elems <= 65536; zero atomics, zero reset).
__global__ void __launch_bounds__(256)
amax_single_block_to_gx_alpha_kernel(const float* __restrict__ src,
                                     size_t n_f4,
                                     float* __restrict__ d_gx,
                                     float* __restrict__ d_alpha,
                                     float w_scale) {
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    float mx = 0.0f;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    for (size_t i = static_cast<size_t>(tid); i < n_f4; i += 256u) {
        const float4 v = __ldg(src4 + i);
        const float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        if (isfinite(a)) mx = fmaxf(mx, a);
    }
    mx = dev_warp_max(mx);
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float bmax = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, sm[w]);
        const float gx = fmaxf(bmax * (1.0f / (6.0f * 448.0f)), 1e-12f);
        *d_gx = gx;
        *d_alpha = gx * w_scale;
    }
}

// Multi-block amax reduction into positive-float u32 slot (paired with finalize_gx_alpha_kernel).
__global__ void __launch_bounds__(256)
amax_reduce_u32_kernel(const float* __restrict__ src, size_t n_f4, uint32_t* __restrict__ d_amax_u32) {
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    const float4* src4 = reinterpret_cast<const float4*>(src);
    float mx = 0.0f;
    for (size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(tid); i < n_f4; i += stride) {
        const float4 v = __ldg(src4 + i);
        const float a = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
        if (isfinite(a)) mx = fmaxf(mx, a);
    }
    mx = dev_warp_max(mx);
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float bmax = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, sm[w]);
        if (bmax > 0.0f) atomicMax(d_amax_u32, __float_as_uint(bmax));
    }
}

// Multi-block SwiGLU(gate, up) amax reduction into u32 slot (zero intermediate FP32 buffer).
__global__ void __launch_bounds__(256)
swiglu_amax_reduce_u32_kernel(const float* __restrict__ gate_up, int rows, int n_ff_f4,
                              uint32_t* __restrict__ d_amax_u32) {
    __shared__ float sm[8];
    const int tid = static_cast<int>(threadIdx.x);
    const size_t total_f4 = static_cast<size_t>(rows) * static_cast<size_t>(n_ff_f4);
    const size_t stride = static_cast<size_t>(gridDim.x) * 256u;
    const size_t row_f4_stride = static_cast<size_t>(n_ff_f4) * 2u;
    const float4* base4 = reinterpret_cast<const float4*>(gate_up);
    float mx = 0.0f;
    for (size_t idx = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(tid); idx < total_f4;
         idx += stride) {
        const size_t row = idx / static_cast<size_t>(n_ff_f4);
        const size_t col = idx - row * static_cast<size_t>(n_ff_f4);
        const float4 g = __ldg(base4 + row * row_f4_stride + col);
        const float4 u = __ldg(base4 + row * row_f4_stride + static_cast<size_t>(n_ff_f4) + col);
        const float v0 = fabsf(dev_silu(g.x) * u.x);
        const float v1 = fabsf(dev_silu(g.y) * u.y);
        const float v2 = fabsf(dev_silu(g.z) * u.z);
        const float v3 = fabsf(dev_silu(g.w) * u.w);
        const float a = fmaxf(fmaxf(v0, v1), fmaxf(v2, v3));
        if (isfinite(a)) mx = fmaxf(mx, a);
    }
    mx = dev_warp_max(mx);
    if ((tid & 31) == 0) sm[tid >> 5] = mx;
    __syncthreads();
    if (tid == 0) {
        float bmax = 0.0f;
#pragma unroll
        for (int w = 0; w < 8; ++w) bmax = fmaxf(bmax, sm[w]);
        if (bmax > 0.0f) atomicMax(d_amax_u32, __float_as_uint(bmax));
    }
}

// Finalize d_gx & d_alpha from d_amax_u32 and auto-reset *d_amax_u32 = 0 (CUDA Graph replay safe!).
__global__ void __launch_bounds__(32)
finalize_gx_alpha_kernel(uint32_t* __restrict__ d_amax_u32,
                         float* __restrict__ d_gx,
                         float* __restrict__ d_alpha,
                         float w_scale) {
    if (threadIdx.x == 0) {
        const uint32_t bits = *d_amax_u32;
        *d_amax_u32 = 0u;
        const float amax = __uint_as_float(bits);
        const float gx = fmaxf(amax * (1.0f / (6.0f * 448.0f)), 1e-12f);
        *d_gx = gx;
        *d_alpha = gx * w_scale;
    }
}

// FP32 -> cuBLASLt NVFP4 (adjacent E2M1 + 128x4 swizzled UE4M3 scales).
template <bool DevGx>
__global__ void __launch_bounds__(256)
quant_f32_to_nvfp4_swizzled_kernel(const float* __restrict__ src,
                                   uint8_t* __restrict__ dst_fp4,
                                   uint8_t* __restrict__ dst_sf,
                                   int rows,
                                   int rows_gemm,
                                   int rows_pad128,
                                   int groups64_per_row,
                                   int k_sc_pad16,
                                   float static_gx,
                                   const float* __restrict__ d_gx_ptr) {
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(groups64_per_row);
    const size_t gid = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (gid >= total_g) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane & 15;
    const int t4 = sub & 3;
    const int row = static_cast<int>(gid / static_cast<size_t>(groups64_per_row));
    const int g64 = static_cast<int>(gid - static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row));

    const size_t row_bytes_fp4 = static_cast<size_t>(groups64_per_row) * 32u;
    const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                           static_cast<size_t>(g64) * 32u + static_cast<size_t>(sub >> 1) * 4u;

    if (row >= rows) {
        if (row < rows_gemm && (t4 & 1) == 0) {
            *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = 0u;
        }
        if (sub == 0) {
            *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) = 0u;
        }
        return;
    }

    const float g_x = DevGx ? __ldg(d_gx_ptr) : static_gx;
    const size_t elem_off = static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row) * 64u +
                            static_cast<size_t>(g64) * 64u + static_cast<size_t>(sub) * 4u;
    const float4 v = __ldg(reinterpret_cast<const float4*>(src + elem_off));

    const unsigned hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    float amax16 = fmaxf(fmaxf(fabsf(v.x), fabsf(v.y)), fmaxf(fabsf(v.z), fabsf(v.w)));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 2));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 1));

    const float inv_6_gx = (g_x > 0.0f) ? (1.0f / (6.0f * g_x)) : 0.0f;
    float s_sub = 0.0f;
    const uint8_t s_code = dev_encode_ue4m3(amax16 * inv_6_gx, s_sub);
    const float denom = g_x * s_sub;
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const uint32_t lo8 = dev_pack_e2m1x2(v.x * inv, v.y * inv);
    const uint32_t hi8 = dev_pack_e2m1x2(v.z * inv, v.w * inv);
    const uint32_t p16 = lo8 | (hi8 << 8);
    const uint32_t partner16 = __shfl_xor_sync(hmask, p16, 1);
    if ((t4 & 1) == 0) {
        *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = p16 | (partner16 << 16);
    }

    const int hbase = lane & 16;
    const uint32_t su = static_cast<uint32_t>(s_code);
    const uint32_t s0 = __shfl_sync(hmask, su, hbase + 0);
    const uint32_t s1 = __shfl_sync(hmask, su, hbase + 4);
    const uint32_t s2 = __shfl_sync(hmask, su, hbase + 8);
    const uint32_t s3 = __shfl_sync(hmask, su, hbase + 12);
    if (sub == 0) {
        *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// Fused SwiGLU(gate_up [M, 2*n_ff]) -> cuBLASLt NVFP4 (adjacent E2M1 + 128x4 swizzled UE4M3).
template <bool DevGx>
__global__ void __launch_bounds__(256)
swiglu_gate_up_to_nvfp4_kernel(const float* __restrict__ gate_up,
                               uint8_t* __restrict__ dst_fp4,
                               uint8_t* __restrict__ dst_sf,
                               int rows,
                               int rows_gemm,
                               int rows_pad128,
                               int groups64_per_row,
                               int k_sc_pad16,
                               float static_gx,
                               const float* __restrict__ d_gx_ptr) {
    const size_t total_g = static_cast<size_t>(rows_pad128) * static_cast<size_t>(groups64_per_row);
    const size_t gid = static_cast<size_t>(blockIdx.x) * 16u + static_cast<size_t>(threadIdx.x >> 4);
    if (gid >= total_g) return;

    const int lane = static_cast<int>(threadIdx.x & 31);
    const int sub = lane & 15;
    const int t4 = sub & 3;
    const int row = static_cast<int>(gid / static_cast<size_t>(groups64_per_row));
    const int g64 = static_cast<int>(gid - static_cast<size_t>(row) * static_cast<size_t>(groups64_per_row));

    const size_t row_bytes_fp4 = static_cast<size_t>(groups64_per_row) * 32u;
    const size_t fp4_off = static_cast<size_t>(row) * row_bytes_fp4 +
                           static_cast<size_t>(g64) * 32u + static_cast<size_t>(sub >> 1) * 4u;

    if (row >= rows) {
        if (row < rows_gemm && (t4 & 1) == 0) {
            *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = 0u;
        }
        if (sub == 0) {
            *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) = 0u;
        }
        return;
    }

    const float g_x = DevGx ? __ldg(d_gx_ptr) : static_gx;
    const size_t n_ff = static_cast<size_t>(groups64_per_row) * 64u;
    const size_t row_off = static_cast<size_t>(row) * (2u * n_ff);
    const size_t col_off = static_cast<size_t>(g64) * 64u + static_cast<size_t>(sub) * 4u;
    const float4 g = __ldg(reinterpret_cast<const float4*>(gate_up + row_off + col_off));
    const float4 u = __ldg(reinterpret_cast<const float4*>(gate_up + row_off + n_ff + col_off));

    const float v0 = dev_silu(g.x) * u.x;
    const float v1 = dev_silu(g.y) * u.y;
    const float v2 = dev_silu(g.z) * u.z;
    const float v3 = dev_silu(g.w) * u.w;

    const unsigned hmask = (lane < 16) ? 0x0000ffffu : 0xffff0000u;
    float amax16 = fmaxf(fmaxf(fabsf(v0), fabsf(v1)), fmaxf(fabsf(v2), fabsf(v3)));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 2));
    amax16 = fmaxf(amax16, __shfl_xor_sync(hmask, amax16, 1));

    const float inv_6_gx = (g_x > 0.0f) ? (1.0f / (6.0f * g_x)) : 0.0f;
    float s_sub = 0.0f;
    const uint8_t s_code = dev_encode_ue4m3(amax16 * inv_6_gx, s_sub);
    const float denom = g_x * s_sub;
    const float inv = (denom > 0.0f) ? (1.0f / denom) : 0.0f;

    const uint32_t lo8 = dev_pack_e2m1x2(v0 * inv, v1 * inv);
    const uint32_t hi8 = dev_pack_e2m1x2(v2 * inv, v3 * inv);
    const uint32_t p16 = lo8 | (hi8 << 8);
    const uint32_t partner16 = __shfl_xor_sync(hmask, p16, 1);
    if ((t4 & 1) == 0) {
        *reinterpret_cast<uint32_t*>(dst_fp4 + fp4_off) = p16 | (partner16 << 16);
    }

    const int hbase = lane & 16;
    const uint32_t su = static_cast<uint32_t>(s_code);
    const uint32_t s0 = __shfl_sync(hmask, su, hbase + 0);
    const uint32_t s1 = __shfl_sync(hmask, su, hbase + 4);
    const uint32_t s2 = __shfl_sync(hmask, su, hbase + 8);
    const uint32_t s3 = __shfl_sync(hmask, su, hbase + 12);
    if (sub == 0) {
        *reinterpret_cast<uint32_t*>(dst_sf + sf_swizzle_128x4(row, g64 * 4, k_sc_pad16)) =
            s0 | (s1 << 8) | (s2 << 16) | (s3 << 24);
    }
}

// FP32 SwiGLU for M == 1 W4A32 path: reads [1, 2*n_ff] gate_up, writes [1, n_ff] silu(gate)*up.
__global__ void __launch_bounds__(256)
swiglu_gate_up_m1_f32_kernel(const float* __restrict__ gate_up, float* __restrict__ dst_h, int n_ff_f4) {
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    if (i >= n_ff_f4) return;
    const float4* src4 = reinterpret_cast<const float4*>(gate_up);
    const float4 g = __ldg(src4 + i);
    const float4 u = __ldg(src4 + n_ff_f4 + i);
    reinterpret_cast<float4*>(dst_h)[i] =
        make_float4(dev_silu(g.x) * u.x, dev_silu(g.y) * u.y, dev_silu(g.z) * u.z, dev_silu(g.w) * u.w);
}

// Custom FP32-activation NVFP4 GEMV directly on persistent (d_fp4, d_sf) layout (256T, RPW=2, STACK: 0 B).
// Supports M >= 1 via blockIdx.y (M=1 decode and optional M<=16 W4A32 lm_head).
template <int NT, int RPW>
__global__ void __launch_bounds__(NT, 2)
gemv_256t_m1_swizzled_kernel(const uint8_t* __restrict__ W_fp4,
                             const uint8_t* __restrict__ W_sf,
                             const float* __restrict__ X,
                             float* __restrict__ Y,
                             int N,
                             int K,
                             int k_sc_pad16,
                             float g_w) {
    constexpr int kWarps = NT / 32;
    const int warp = static_cast<int>(threadIdx.x) >> 5;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    const int r_base = static_cast<int>(blockIdx.x) * (kWarps * RPW) + warp * RPW;
    if (r_base >= N) return;

    const int tok = static_cast<int>(blockIdx.y);
    const float* X_tok = X + static_cast<size_t>(tok) * static_cast<size_t>(K);
    float* Y_tok = Y + static_cast<size_t>(tok) * static_cast<size_t>(N);

    const size_t fp4_row = static_cast<size_t>(K >> 1);
    const int n_sb = K >> 4;

    float acc[RPW];
#pragma unroll
    for (int p = 0; p < RPW; ++p) acc[p] = 0.0f;

    for (int sb = lane; sb < n_sb; sb += 32) {
        const float4* x4 = reinterpret_cast<const float4*>(X_tok + sb * 16);
        const float4 a0 = __ldg(x4 + 0);
        const float4 a1 = __ldg(x4 + 1);
        const float4 a2 = __ldg(x4 + 2);
        const float4 a3 = __ldg(x4 + 3);

        uint2 fp4_arr[RPW];
        uint8_t sc_arr[RPW];
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            const int r = r_base + p;
            if (r < N) {
                fp4_arr[p] = __ldg(reinterpret_cast<const uint2*>(
                    W_fp4 + static_cast<size_t>(r) * fp4_row + static_cast<size_t>(sb) * 8u));
                sc_arr[p] = __ldg(W_sf + sf_swizzle_128x4(r, sb, k_sc_pad16));
            } else {
                fp4_arr[p] = make_uint2(0u, 0u);
                sc_arr[p] = 0u;
            }
        }
#pragma unroll
        for (int p = 0; p < RPW; ++p) {
            if (r_base + p < N) {
                const float dw = dev_ue4m3_to_f32_exact(sc_arr[p]);
                const uint32_t u0 = fp4_arr[p].x;
                const uint32_t u1 = fp4_arr[p].y;
                const float2 w0 = dev_e2m1x2_to_f32x2(static_cast<uint8_t>(u0));
                const float2 w1 = dev_e2m1x2_to_f32x2(static_cast<uint8_t>(u0 >> 8));
                const float2 w2 = dev_e2m1x2_to_f32x2(static_cast<uint8_t>(u0 >> 16));
                const float2 w3 = dev_e2m1x2_to_f32x2(static_cast<uint8_t>(u0 >> 24));
                float s = fmaf(w0.x, a0.x, fmaf(w0.y, a0.y, fmaf(w1.x, a0.z, w1.y * a0.w)));
                s = fmaf(w2.x, a1.x, fmaf(w2.y, a1.y, fmaf(w3.x, a1.z, fmaf(w3.y, a1.w, s))));

                const float2 w4 = dev_e2m1x2_to_f32x2(static_cast<uint8_t>(u1));
                const float2 w5 = dev_e2m1x2_to_f32x2(static_cast<uint8_t>(u1 >> 8));
                const float2 w6 = dev_e2m1x2_to_f32x2(static_cast<uint8_t>(u1 >> 16));
                const float2 w7 = dev_e2m1x2_to_f32x2(static_cast<uint8_t>(u1 >> 24));
                s = fmaf(w4.x, a2.x, fmaf(w4.y, a2.y, fmaf(w5.x, a2.z, fmaf(w5.y, a2.w, s))));
                s = fmaf(w6.x, a3.x, fmaf(w6.y, a3.y, fmaf(w7.x, a3.z, fmaf(w7.y, a3.w, s))));
                acc[p] = fmaf(dw, s, acc[p]);
            }
        }
    }
#pragma unroll
    for (int p = 0; p < RPW; ++p) {
        const int r = r_base + p;
        if (r < N) {
            const float v = dev_warp_sum(acc[p]) * g_w;
            if (lane == 0) Y_tok[r] = v;
        }
    }
}

// Copy [rows, cols] from src (stride ld_src) to dst (stride ld_dst).
__global__ void __launch_bounds__(256)
copy_rows_2d_kernel(const float* __restrict__ src, float* __restrict__ dst,
                    int rows, int cols, int ld_src, int ld_dst) {
    const int c4 = cols >> 2;
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    if ((cols & 3) == 0 && (ld_src & 3) == 0 && (ld_dst & 3) == 0) {
        if (i < c4) {
            reinterpret_cast<float4*>(dst + static_cast<size_t>(r) * ld_dst)[i] =
                __ldg(reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * ld_src) + i);
        }
    } else {
        for (int c = i; c < cols; c += static_cast<int>(gridDim.x) * 256) {
            dst[static_cast<size_t>(r) * ld_dst + c] = src[static_cast<size_t>(r) * ld_src + c];
        }
    }
}

// Copy [rows, cols] BF16 from src (stride ld_src) to dst (stride ld_dst).
__global__ void __launch_bounds__(256)
copy_rows_2d_bf16_kernel(const __nv_bfloat16* __restrict__ src, __nv_bfloat16* __restrict__ dst,
                         int rows, int cols, int ld_src, int ld_dst) {
    const int c4 = cols >> 2;
    const int i = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= rows) return;
    if ((cols & 3) == 0 && (ld_src & 3) == 0 && (ld_dst & 3) == 0) {
        if (i < c4) {
            reinterpret_cast<uint2*>(dst + static_cast<size_t>(r) * ld_dst)[i] =
                __ldg(reinterpret_cast<const uint2*>(src + static_cast<size_t>(r) * ld_src) + i);
        }
    } else {
        for (int c = i; c < cols; c += static_cast<int>(gridDim.x) * 256) {
            dst[static_cast<size_t>(r) * ld_dst + c] = src[static_cast<size_t>(r) * ld_src + c];
        }
    }
}

// Fused split of [M, q_dim + 2*kv_dim + q_dim] -> (q, k, v, gate) in a single pass.
__global__ void __launch_bounds__(256)
split_qkv_gate_kernel(const float* __restrict__ src,
                      float* __restrict__ q,
                      float* __restrict__ k,
                      float* __restrict__ v,
                      float* __restrict__ gate,
                      int M,
                      int q_dim,
                      int kv_dim) {
    const int total_w = 2 * q_dim + 2 * kv_dim;
    const int total_f4 = total_w >> 2;
    const int q_f4 = q_dim >> 2;
    const int kv_f4 = kv_dim >> 2;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= M || c >= total_f4) return;

    const float4 val = __ldg(reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * total_w) + c);
    if (c < q_f4) {
        reinterpret_cast<float4*>(q + static_cast<size_t>(r) * q_dim)[c] = val;
    } else if (c < q_f4 + kv_f4) {
        reinterpret_cast<float4*>(k + static_cast<size_t>(r) * kv_dim)[c - q_f4] = val;
    } else if (c < q_f4 + 2 * kv_f4) {
        reinterpret_cast<float4*>(v + static_cast<size_t>(r) * kv_dim)[c - q_f4 - kv_f4] = val;
    } else {
        reinterpret_cast<float4*>(gate + static_cast<size_t>(r) * q_dim)[c - q_f4 - 2 * kv_f4] = val;
    }
}

// Fused split of [M, q_dim + 2*kv_dim] -> (q, k, v) in a single pass.
__global__ void __launch_bounds__(256)
split_qkv_kernel(const float* __restrict__ src,
                 float* __restrict__ q,
                 float* __restrict__ k,
                 float* __restrict__ v,
                 int M,
                 int q_dim,
                 int kv_dim) {
    const int total_w = q_dim + 2 * kv_dim;
    const int total_f4 = total_w >> 2;
    const int q_f4 = q_dim >> 2;
    const int kv_f4 = kv_dim >> 2;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= M || c >= total_f4) return;

    const float4 val = __ldg(reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * total_w) + c);
    if (c < q_f4) {
        reinterpret_cast<float4*>(q + static_cast<size_t>(r) * q_dim)[c] = val;
    } else if (c < q_f4 + kv_f4) {
        reinterpret_cast<float4*>(k + static_cast<size_t>(r) * kv_dim)[c - q_f4] = val;
    } else {
        reinterpret_cast<float4*>(v + static_cast<size_t>(r) * kv_dim)[c - q_f4 - kv_f4] = val;
    }
}

// Fused 2-way split of [M, n_a + n_b] -> (a, b).
__global__ void __launch_bounds__(256)
split_2way_kernel(const float* __restrict__ src,
                  float* __restrict__ a,
                  float* __restrict__ b,
                  int M,
                  int n_a,
                  int n_b) {
    const int total_w = n_a + n_b;
    const int total_f4 = total_w >> 2;
    const int a_f4 = n_a >> 2;
    const int c = static_cast<int>(blockIdx.x) * 256 + static_cast<int>(threadIdx.x);
    const int r = static_cast<int>(blockIdx.y);
    if (r >= M || c >= total_f4) return;

    const float4 val = __ldg(reinterpret_cast<const float4*>(src + static_cast<size_t>(r) * total_w) + c);
    if (c < a_f4) {
        reinterpret_cast<float4*>(a + static_cast<size_t>(r) * n_a)[c] = val;
    } else {
        reinterpret_cast<float4*>(b + static_cast<size_t>(r) * n_b)[c - a_f4] = val;
    }
}

// Fast vectorized FP32 -> BF16 conversion for cuBLASLt BF16 inputs.
__global__ void __launch_bounds__(256)
f32_to_bf16_kernel(const float* __restrict__ src, __nv_bfloat16* __restrict__ dst, size_t n_f4) {
    const size_t i = static_cast<size_t>(blockIdx.x) * 256u + static_cast<size_t>(threadIdx.x);
    if (i >= n_f4) return;
    const float4 v = __ldg(reinterpret_cast<const float4*>(src) + i);
    const __nv_bfloat162 b0 = __floats2bfloat162_rn(v.x, v.y);
    const __nv_bfloat162 b1 = __floats2bfloat162_rn(v.z, v.w);
    uint2 out;
    std::memcpy(&out.x, &b0, 4);
    std::memcpy(&out.y, &b1, 4);
    reinterpret_cast<uint2*>(dst)[i] = out;
}

// ------------------------------------------------------------------ cuBLASLt Key & Plan Caches

struct LtKey {
    int m_gemm;
    int n_out;
    int k_in;
    int ldc;
    bool out_bf16 = false;
    bool operator==(const LtKey& o) const noexcept {
        return m_gemm == o.m_gemm && n_out == o.n_out && k_in == o.k_in && ldc == o.ldc && out_bf16 == o.out_bf16;
    }
};

struct LtKeyHash {
    size_t operator()(const LtKey& k) const noexcept {
        size_t h = static_cast<size_t>(k.m_gemm) * 2654435761u;
        h ^= static_cast<size_t>(k.n_out) * 2246822519u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.k_in) * 3266489917u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.ldc) * 668265263u + 0x9e3779b9u + (h << 6) + (h >> 2);
        h ^= static_cast<size_t>(k.out_bf16 ? 1u : 0u) * 374761393u + 0x9e3779b9u + (h << 6) + (h >> 2);
        return h;
    }
};

struct LtPlan {
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t c_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    size_t ws_bytes = 0;
    bool ok = false;

    void destroy() noexcept {
        if (c_desc) { cublasLtMatrixLayoutDestroy(c_desc); c_desc = nullptr; }
        if (b_desc) { cublasLtMatrixLayoutDestroy(b_desc); b_desc = nullptr; }
        if (a_desc) { cublasLtMatrixLayoutDestroy(a_desc); a_desc = nullptr; }
        ok = false;
    }
};

inline int lt_get_attr_i32(const cublasLtMatmulAlgo_t& algo, cublasLtMatmulAlgoConfigAttributes_t attr) noexcept {
    int32_t v = 0;
    size_t sz = 0;
    if (cublasLtMatmulAlgoConfigGetAttribute(&algo, attr, &v, sizeof(v), &sz) != CUBLAS_STATUS_SUCCESS ||
        sz != sizeof(v)) {
        return -999;
    }
    return static_cast<int>(v);
}

struct ScratchSlot {
    uint8_t* d_x_fp4 = nullptr;
    size_t x_fp4_cap = 0;
    uint8_t* d_x_sf = nullptr;
    size_t x_sf_cap = 0;
    uint8_t* d_x_in_fp4 = nullptr;
    size_t x_in_fp4_cap = 0;
    uint8_t* d_x_in_sf = nullptr;
    size_t x_in_sf_cap = 0;
    __nv_bfloat16* d_gu_bf16_tile = nullptr;
    size_t gu_bf16_tile_cap = 0;  // bytes
    float* d_y_pad = nullptr;
    size_t y_pad_cap = 0;  // bytes
    uint32_t* d_amax_u32 = nullptr;
    float* d_dyn_gx = nullptr;
    float* d_dyn_alpha = nullptr;
    __nv_bfloat16* d_x_bf16 = nullptr;
    size_t x_bf16_cap = 0;  // bytes
    void* d_ws = nullptr;
    size_t ws_cap = 0;
    cublasLtMatmulDesc_t lt_desc_nv4 = nullptr;
    cublasLtMatmulDesc_t lt_desc_bf16 = nullptr;

    void free_all() noexcept {
        if (lt_desc_bf16) { cublasLtMatmulDescDestroy(lt_desc_bf16); lt_desc_bf16 = nullptr; }
        if (lt_desc_nv4) { cublasLtMatmulDescDestroy(lt_desc_nv4); lt_desc_nv4 = nullptr; }
        if (d_ws) { (void) cudaFree(d_ws); d_ws = nullptr; ws_cap = 0; }
        if (d_x_bf16) { (void) cudaFree(d_x_bf16); d_x_bf16 = nullptr; x_bf16_cap = 0; }
        if (d_dyn_alpha) { (void) cudaFree(d_dyn_alpha); d_dyn_alpha = nullptr; }
        if (d_dyn_gx) { (void) cudaFree(d_dyn_gx); d_dyn_gx = nullptr; }
        if (d_amax_u32) { (void) cudaFree(d_amax_u32); d_amax_u32 = nullptr; }
        if (d_y_pad) { (void) cudaFree(d_y_pad); d_y_pad = nullptr; y_pad_cap = 0; }
        if (d_gu_bf16_tile) { (void) cudaFree(d_gu_bf16_tile); d_gu_bf16_tile = nullptr; gu_bf16_tile_cap = 0; }
        if (d_x_in_sf) { (void) cudaFree(d_x_in_sf); d_x_in_sf = nullptr; x_in_sf_cap = 0; }
        if (d_x_in_fp4) { (void) cudaFree(d_x_in_fp4); d_x_in_fp4 = nullptr; x_in_fp4_cap = 0; }
        if (d_x_sf) { (void) cudaFree(d_x_sf); d_x_sf = nullptr; x_sf_cap = 0; }
        if (d_x_fp4) { (void) cudaFree(d_x_fp4); d_x_fp4 = nullptr; x_fp4_cap = 0; }
    }

    size_t total_bytes() const noexcept {
        return x_fp4_cap + x_sf_cap + x_in_fp4_cap + x_in_sf_cap + gu_bf16_tile_cap +
               y_pad_cap + x_bf16_cap + ws_cap + (d_amax_u32 ? 12u : 0u);
    }
};

}  // namespace

bool device_supported(int device) noexcept {
    static std::atomic<int> cache[kMaxDevices];
    static std::once_flag init_once;
    std::call_once(init_once, []() {
        for (int i = 0; i < kMaxDevices; ++i) cache[i].store(-1, std::memory_order_relaxed);
    });
    if (device >= 0 && device < kMaxDevices) {
        const int c = cache[device].load(std::memory_order_acquire);
        if (c >= 0) return c != 0;
    }
    int major = 0, minor = 0;
    if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess ||
        cudaDeviceGetAttribute(&minor, cudaDevAttrComputeCapabilityMinor, device) != cudaSuccess) {
        (void) cudaGetLastError();
        return false;
    }
    const bool ok = (major >= 12);
    if (device >= 0 && device < kMaxDevices) {
        cache[device].store(ok ? 1 : 0, std::memory_order_release);
    }
    return ok;
}

void split_qkv_gate(const float* src, float* q, float* k, float* v, float* gate,
                    int M, int q_dim, int kv_dim, void* stream) {
    if (M <= 0 || q_dim <= 0 || kv_dim <= 0) return;
    const int total_f4 = (2 * q_dim + 2 * kv_dim) >> 2;
    const dim3 grid(static_cast<unsigned>((total_f4 + 255) / 256), static_cast<unsigned>(M));
    split_qkv_gate_kernel<<<grid, 256, 0, as_stream(stream)>>>(src, q, k, v, gate, M, q_dim, kv_dim);
    ck_cuda(cudaGetLastError(), "split_qkv_gate");
}

void split_qkv(const float* src, float* q, float* k, float* v,
               int M, int q_dim, int kv_dim, void* stream) {
    if (M <= 0 || q_dim <= 0 || kv_dim <= 0) return;
    const int total_f4 = (q_dim + 2 * kv_dim) >> 2;
    const dim3 grid(static_cast<unsigned>((total_f4 + 255) / 256), static_cast<unsigned>(M));
    split_qkv_kernel<<<grid, 256, 0, as_stream(stream)>>>(src, q, k, v, M, q_dim, kv_dim);
    ck_cuda(cudaGetLastError(), "split_qkv");
}

void split_2way(const float* src, float* a, float* b, int M, int n_a, int n_b, void* stream) {
    if (M <= 0 || n_a <= 0 || n_b <= 0) return;
    const int total_f4 = (n_a + n_b) >> 2;
    const dim3 grid(static_cast<unsigned>((total_f4 + 255) / 256), static_cast<unsigned>(M));
    split_2way_kernel<<<grid, 256, 0, as_stream(stream)>>>(src, a, b, M, n_a, n_b);
    ck_cuda(cudaGetLastError(), "split_2way");
}

inline int single_pass_pad_cap(int sm_count) noexcept {
    if (sm120_plan_enabled(sm_count)) return 64;
    if (sm121_l2_prefill_enabled(sm_count)) return 256;
    return 16;
}

// Shared M-slice decomposition used identically by prewarm(), prewarm_sm121_prefill(), matmul(),
// swiglu_down(), and ffn_paired_decode() so every sub-slice executed inside CUDA Graph capture
// is guaranteed pre-cached:
//   - mc > 512 && (mc & 511) != 0: emit 512-aligned prefix, leaving tail mc in [1, 511].
//   - pad_cap == 16 (legacy / AUTOTUNE=0): split any mc > 16 && (mc & 15) != 0 into (mc & ~15) + (mc & 15)
//     so d_y_pad stays 16-row and zero extra plans/VRAM are created.
//   - pad_cap == 64 (sm120_plan):
//       * mc <= 64: single-pass (mg = pad16(mc) in {16, 32, 48, 64}) — eliminates 2x weight reads
//         on non-16-aligned decode/batch/tail shapes (M in [17, 63]).
//       * 64 < mc <= 512 && (mc & 15) != 0: single-pass when M > 512 (prefill tail), else split.
//   - pad_cap == 256 (sm121_l2_prefill):
//       * mc <= 256: single-pass (mg = pad16(mc) in {16, 32, ..., 256}) — eliminates 2x weight reads
//         on non-16-aligned batched decode shapes (M in [17, 255]).
template <class Fn>
inline void for_each_m_slice(int M, bool sm120_plan, Fn&& fn, int pad_cap = -1) {
    const bool is_prefill_tail = sm120_plan && (M > 512);
    const int cap = (pad_cap > 0) ? pad_cap : (sm120_plan ? 64 : 16);
    for (int m0 = 0; m0 < M; m0 += kMaxMChunk) {
        int mc = std::min(kMaxMChunk, M - m0);
        int cur = m0;
        if (mc > 512 && (mc & 511) != 0) {
            const int m_hi = mc & ~511;
            fn(cur, m_hi);
            cur += m_hi;
            mc -= m_hi;
        }
        if (mc > cap && (mc & 15) != 0 && !is_prefill_tail) {
            const int m_full = mc & ~15;
            fn(cur, m_full);
            fn(cur + m_full, mc - m_full);
        } else {
            fn(cur, mc);
        }
    }
}

// ------------------------------------------------------------------ Nvfp4LinearCtx::Impl

struct Nvfp4LinearCtx::Impl {
    int device = 0;
    int sm_count = 0;
    int cc_major = 0;
    int narrow_tc_ok = -1;
    uint64_t narrow_tc_launches = 0;
    cublasLtHandle_t lt = nullptr;

    uint8_t* d_arena = nullptr;
    size_t arena_cap = 0;
    size_t arena_at = 0;
    DenseVmmBacking arena_vmm;

    struct SavedSlotCaps {
        size_t x_fp4 = 0;
        size_t x_sf = 0;
        size_t x_in_fp4 = 0;
        size_t x_in_sf = 0;
        size_t gu_bf16_tile = 0;
        size_t y_pad = 0;
        size_t x_bf16 = 0;
        size_t ws = 0;
        bool had_base = false;
    };
    SavedSlotCaps saved_slots[kNumSlots];
    bool scratch_released = false;
    size_t released_scratch_b = 0;

    float* d_static_alphas = nullptr;
    size_t static_alpha_cap = 0;
    size_t static_alpha_at = 0;
    std::vector<float> h_static_alphas;

    float* d_consts = nullptr;  // [0] = 0.0f (beta), [1] = 1.0f (bf16 alpha)

    uint8_t* d_stage = nullptr;
    size_t stage_cap = 0;
    uint8_t* h_stage[kUploadStageSlots] = {nullptr, nullptr};
    cudaEvent_t stage_ev[kUploadStageSlots] = {nullptr, nullptr};
    bool stage_ev_armed[kUploadStageSlots] = {false, false};
    bool pinned_stage_ok = false;
    int stage_slot = 0;

    float* d_bench_y = nullptr;  // temporary reusable output buffer alive only during prewarm()
    size_t bench_y_cap = 0;
    cudaStream_t bench_st = nullptr;
    cudaEvent_t bench_ev0 = nullptr;
    cudaEvent_t bench_ev1 = nullptr;

    int active_slots = 1;
    size_t max_plan_ws_bytes = 0;
    int last_bf16_bench_tried = 0;
    ScratchSlot slots[kNumSlots];

    std::unordered_map<LtKey, LtPlan, LtKeyHash> nv4_plans;
    std::unordered_map<LtKey, LtPlan, LtKeyHash> bf16_plans;

    ~Impl() { reset(); }

    void reset() noexcept {
        if (device >= 0) (void) cudaSetDevice(device);
        for (auto& kv : nv4_plans) kv.second.destroy();
        nv4_plans.clear();
        for (auto& kv : bf16_plans) kv.second.destroy();
        bf16_plans.clear();
        for (int s = 0; s < kNumSlots; ++s) {
            slots[s].free_all();
            saved_slots[s] = {};
        }
        scratch_released = false;
        released_scratch_b = 0;
        active_slots = 1;
        max_plan_ws_bytes = 0;
        last_bf16_bench_tried = 0;
        if (d_bench_y) { (void) cudaFree(d_bench_y); d_bench_y = nullptr; bench_y_cap = 0; }
        bench_st = nullptr;
        bench_ev0 = nullptr;
        bench_ev1 = nullptr;
        free_upload_staging();
        h_static_alphas.clear();
        h_static_alphas.shrink_to_fit();
        if (d_consts) { (void) cudaFree(d_consts); d_consts = nullptr; }
        if (d_static_alphas) { (void) cudaFree(d_static_alphas); d_static_alphas = nullptr; static_alpha_cap = 0; }
        if (arena_vmm.active()) {
            arena_vmm.reset();
            d_arena = nullptr;
            arena_cap = 0;
        } else if (d_arena) {
            (void) cudaFree(d_arena);
            d_arena = nullptr;
            arena_cap = 0;
        }
        arena_at = 0;
        static_alpha_at = 0;
        sm_count = 0;
        cc_major = 0;
        narrow_tc_ok = -1;
        narrow_tc_launches = 0;
        if (lt) { cublasLtDestroy(lt); lt = nullptr; }
    }

    bool upload_pending() const noexcept {
        return !h_static_alphas.empty() || d_stage != nullptr;
    }

    void free_upload_staging() noexcept {
        for (int i = 0; i < kUploadStageSlots; ++i) {
            if (stage_ev_armed[i] && stage_ev[i]) {
                (void) cudaEventSynchronize(stage_ev[i]);
            }
            stage_ev_armed[i] = false;
        }
        if (d_stage) {
            (void) cudaFree(d_stage);
            d_stage = nullptr;
            stage_cap = 0;
        }
        for (int i = 0; i < kUploadStageSlots; ++i) {
            if (stage_ev[i]) {
                (void) cudaEventDestroy(stage_ev[i]);
                stage_ev[i] = nullptr;
            }
            if (h_stage[i]) {
                (void) cudaFreeHost(h_stage[i]);
                h_stage[i] = nullptr;
            }
        }
        pinned_stage_ok = false;
        stage_slot = 0;
    }

    void init_upload_staging() {
        if (!d_stage) {
            ck_cuda(cudaMalloc(&d_stage, kUploadStageBytes), "d_stage");
            stage_cap = kUploadStageBytes;
        }
        ensure_sm_count();
        // Whitelist double-buffered cudaHostAlloc pinned ping-pong staging strictly to
        // sm121-gb10-128g-uma (measured 3.26x faster NVFP4 load). On discrete dual-socket NUMA
        // sm120-96g-linux and other tiers (or STRATA_CUDA_AUTOTUNE=0), skip cudaHostAlloc /
        // cudaEventCreate completely so uploads stay on the spike-free d_stage / direct H2D path
        // while keeping GPU paired repack and batched d_static_alphas.
        if (!sm121_l2_prefill_enabled(sm_count)) {
            if (pinned_stage_ok) {
                for (int i = 0; i < kUploadStageSlots; ++i) {
                    if (stage_ev_armed[i] && stage_ev[i]) {
                        (void) cudaEventSynchronize(stage_ev[i]);
                    }
                    stage_ev_armed[i] = false;
                }
                for (int i = 0; i < kUploadStageSlots; ++i) {
                    if (stage_ev[i]) {
                        (void) cudaEventDestroy(stage_ev[i]);
                        stage_ev[i] = nullptr;
                    }
                    if (h_stage[i]) {
                        (void) cudaFreeHost(h_stage[i]);
                        h_stage[i] = nullptr;
                    }
                }
                pinned_stage_ok = false;
                stage_slot = 0;
            }
            return;
        }
        if (pinned_stage_ok) return;
        bool ok = true;
        for (int i = 0; i < kUploadStageSlots; ++i) {
            stage_ev_armed[i] = false;
            if (cudaHostAlloc(&h_stage[i], kUploadSlotBytes, cudaHostAllocDefault) != cudaSuccess) {
                (void) cudaGetLastError();
                h_stage[i] = nullptr;
                ok = false;
                break;
            }
            if (cudaEventCreateWithFlags(&stage_ev[i], cudaEventDisableTiming) != cudaSuccess) {
                (void) cudaGetLastError();
                stage_ev[i] = nullptr;
                ok = false;
                break;
            }
        }
        if (!ok) {
            for (int i = 0; i < kUploadStageSlots; ++i) {
                if (stage_ev[i]) {
                    (void) cudaEventDestroy(stage_ev[i]);
                    stage_ev[i] = nullptr;
                }
                if (h_stage[i]) {
                    (void) cudaFreeHost(h_stage[i]);
                    h_stage[i] = nullptr;
                }
                stage_ev_armed[i] = false;
            }
            pinned_stage_ok = false;
            stage_slot = 0;
        } else {
            pinned_stage_ok = true;
            stage_slot = 0;
        }
    }

    void drain_stage_events() {
        for (int i = 0; i < kUploadStageSlots; ++i) {
            if (stage_ev_armed[i] && stage_ev[i]) {
                ck_cuda(cudaEventSynchronize(stage_ev[i]), "upload_stage_ev_drain");
                stage_ev_armed[i] = false;
            }
        }
    }

    template <class LaunchFn>
    void stage_rows_and_launch(const uint8_t* src_base,
                               int src_row0,
                               int n_rows,
                               size_t row_bytes,
                               cudaStream_t st,
                               const char* h2d_tag,
                               const char* sync_tag,
                               LaunchFn&& launch_kernel) {
        if (n_rows <= 0 || row_bytes == 0) return;
        if (!d_stage || stage_cap == 0) {
            throw std::runtime_error("muse_nvfp4_dense: upload staging buffer not initialized");
        }
        if (pinned_stage_ok && row_bytes <= kUploadSlotBytes && stage_cap >= kUploadStageBytes) {
            advise_sequential_read(src_base + static_cast<size_t>(src_row0) * row_bytes,
                                   static_cast<size_t>(n_rows) * row_bytes);
            const int chunk_rows = std::max(1, static_cast<int>(kUploadSlotBytes / row_bytes));
            int r0 = 0;
            while (r0 < n_rows) {
                const int rc = std::min(chunk_rows, n_rows - r0);
                const size_t copy_b = static_cast<size_t>(rc) * row_bytes;
                const int slot = stage_slot;
                if (stage_ev_armed[slot]) {
                    ck_cuda(cudaEventSynchronize(stage_ev[slot]), "upload_stage_ev_sync");
                    stage_ev_armed[slot] = false;
                }
                uint8_t* h_slot = h_stage[slot];
                uint8_t* d_slot = d_stage + static_cast<size_t>(slot) * kUploadSlotBytes;
                std::memcpy(h_slot, src_base + static_cast<size_t>(src_row0 + r0) * row_bytes, copy_b);
                ck_cuda(cudaMemcpyAsync(d_slot, h_slot, copy_b, cudaMemcpyHostToDevice, st), h2d_tag);
                try {
                    launch_kernel(d_slot, r0, rc);
                    ck_cuda(cudaEventRecord(stage_ev[slot], st), "upload_stage_ev_rec");
                } catch (...) {
                    // Drain in-flight H2D DMA reading h_slot/d_slot before unwinding (prevents cudaFreeHost UB).
                    (void) cudaStreamSynchronize(st);
                    throw;
                }
                stage_ev_armed[slot] = true;
                stage_slot ^= 1;
                r0 += rc;
            }
            return;
        }
        if (row_bytes > stage_cap) {
            throw std::runtime_error("muse_nvfp4_dense: row exceeds upload staging capacity");
        }
        drain_stage_events();
        const int chunk_rows = std::max(1, static_cast<int>(stage_cap / row_bytes));
        int r0 = 0;
        while (r0 < n_rows) {
            const int rc = std::min(chunk_rows, n_rows - r0);
            const size_t copy_b = static_cast<size_t>(rc) * row_bytes;
            ck_cuda(cudaMemcpyAsync(d_stage, src_base + static_cast<size_t>(src_row0 + r0) * row_bytes,
                                    copy_b, cudaMemcpyHostToDevice, st),
                    h2d_tag);
            try {
                launch_kernel(d_stage, r0, rc);
                ck_cuda(cudaStreamSynchronize(st), sync_tag);
            } catch (...) {
                (void) cudaStreamSynchronize(st);
                throw;
            }
            r0 += rc;
        }
    }

    void stage_bytes_h2d(const uint8_t* src, uint8_t* dst, size_t bytes, cudaStream_t st, const char* h2d_tag) {
        if (bytes == 0) return;
        if (pinned_stage_ok) {
            advise_sequential_read(src, bytes);
            size_t off = 0;
            while (off < bytes) {
                const size_t copy_b = std::min(kUploadSlotBytes, bytes - off);
                const int slot = stage_slot;
                if (stage_ev_armed[slot]) {
                    ck_cuda(cudaEventSynchronize(stage_ev[slot]), "upload_stage_ev_sync");
                    stage_ev_armed[slot] = false;
                }
                uint8_t* h_slot = h_stage[slot];
                std::memcpy(h_slot, src + off, copy_b);
                ck_cuda(cudaMemcpyAsync(dst + off, h_slot, copy_b, cudaMemcpyHostToDevice, st), h2d_tag);
                try {
                    ck_cuda(cudaEventRecord(stage_ev[slot], st), "upload_stage_ev_rec");
                } catch (...) {
                    // Drain in-flight H2D DMA reading h_slot before unwinding (prevents cudaFreeHost UB).
                    (void) cudaStreamSynchronize(st);
                    throw;
                }
                stage_ev_armed[slot] = true;
                stage_slot ^= 1;
                off += copy_b;
            }
            return;
        }
        ck_cuda(cudaMemcpyAsync(dst, src, bytes, cudaMemcpyHostToDevice, st), h2d_tag);
    }

    void ensure_sm_count() noexcept {
        if (sm_count <= 0) {
            int cnt = 0;
            if (cudaDeviceGetAttribute(&cnt, cudaDevAttrMultiProcessorCount, device) == cudaSuccess && cnt > 0) {
                sm_count = cnt;
            } else {
                (void) cudaGetLastError();
            }
        }
        if (cc_major <= 0) {
            int maj = 0;
            if (cudaDeviceGetAttribute(&maj, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess && maj > 0) {
                cc_major = maj;
            } else {
                (void) cudaGetLastError();
            }
        }
        if (narrow_tc_ok < 0 && cc_major > 0) {
            narrow_tc_ok = (cc_major == 12 && muse_nvfp4_narrow_tc::kernels_available()) ? 1 : 0;
        }
    }

    void ensure_lt_and_consts() {
        ensure_sm_count();
        if (!lt) ck_lt(cublasLtCreate(&lt), "cublasLtCreate");
        if (!d_consts) {
            ck_cuda(cudaMalloc(&d_consts, 2 * sizeof(float)), "d_consts");
            const float c[2] = {0.0f, 1.0f};
            ck_cuda(cudaMemcpy(d_consts, c, sizeof(c), cudaMemcpyHostToDevice), "d_consts init");
        }
    }

    void ensure_slot_base(int s) {
        ScratchSlot& sl = slots[s];
        if (!sl.d_amax_u32) {
            ck_cuda(cudaMalloc(&sl.d_amax_u32, sizeof(uint32_t)), "d_amax_u32");
            ck_cuda(cudaMemset(sl.d_amax_u32, 0, sizeof(uint32_t)), "d_amax_u32 zero");
        }
        if (!sl.d_dyn_gx) ck_cuda(cudaMalloc(&sl.d_dyn_gx, sizeof(float)), "d_dyn_gx");
        if (!sl.d_dyn_alpha) ck_cuda(cudaMalloc(&sl.d_dyn_alpha, sizeof(float)), "d_dyn_alpha");
        if (!sl.lt_desc_nv4) {
            ck_lt(cublasLtMatmulDescCreate(&sl.lt_desc_nv4, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc_nv4");
            const cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
            const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
            const int32_t sm = static_cast<int32_t>(CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3);
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)), "ta");
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)), "tb");
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)), "pm");
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &sm, sizeof(sm)), "asm");
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &sm, sizeof(sm)), "bsm");
        }
        if (!sl.lt_desc_bf16) {
            ck_lt(cublasLtMatmulDescCreate(&sl.lt_desc_bf16, CUBLAS_COMPUTE_32F, CUDA_R_32F), "desc_bf16");
            const cublasOperation_t op_t = CUBLAS_OP_T, op_n = CUBLAS_OP_N;
            const cublasLtPointerMode_t pm = CUBLASLT_POINTER_MODE_DEVICE;
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_bf16, CUBLASLT_MATMUL_DESC_TRANSA, &op_t, sizeof(op_t)), "b_ta");
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_bf16, CUBLASLT_MATMUL_DESC_TRANSB, &op_n, sizeof(op_n)), "b_tb");
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_bf16, CUBLASLT_MATMUL_DESC_POINTER_MODE, &pm, sizeof(pm)), "b_pm");
        }
    }

    void ensure_slot_ypad(int s, size_t need_ypad) {
        ScratchSlot& sl = slots[s];
        const size_t alloc_b = align256(need_ypad);
        if (alloc_b > sl.y_pad_cap) {
            if (sl.d_y_pad) (void) cudaFree(sl.d_y_pad);
            ck_cuda(cudaMalloc(&sl.d_y_pad, alloc_b), "d_y_pad");
            sl.y_pad_cap = alloc_b;
        }
    }

    void ensure_slot_ws(int s, size_t ws_bytes) {
        if (ws_bytes == 0) return;
        ScratchSlot& sl = slots[s];
        if (ws_bytes > sl.ws_cap) {
            if (sl.d_ws) (void) cudaFree(sl.d_ws);
            const size_t alloc_b = align256(ws_bytes);
            ck_cuda(cudaMalloc(&sl.d_ws, alloc_b), "d_ws");
            sl.ws_cap = alloc_b;
        }
    }

    void ensure_all_active_slots_ws(size_t ws_bytes) {
        if (ws_bytes > max_plan_ws_bytes) max_plan_ws_bytes = ws_bytes;
        if (max_plan_ws_bytes == 0) return;
        for (int s = 0; s < active_slots; ++s) ensure_slot_ws(s, max_plan_ws_bytes);
    }

    size_t base_ypad_bytes(int max_m, int max_n_pad128, int sm_count_in) const noexcept {
        const int mp16 = pad16(std::min(std::max(max_m, 16), kMaxMChunk));
        if (sm120_plan_enabled(sm_count_in)) {
            const size_t by_full = static_cast<size_t>(std::min(64, mp16)) * static_cast<size_t>(max_n_pad128) * sizeof(float);
            const size_t by_strip = static_cast<size_t>(std::min(512, mp16)) *
                                    static_cast<size_t>(std::min(kStripN, max_n_pad128)) * sizeof(float);
            return std::max(by_full, by_strip);
        }
        if (sm121_l2_prefill_enabled(sm_count_in)) {
            return static_cast<size_t>(std::min(256, mp16)) * static_cast<size_t>(max_n_pad128) * sizeof(float);
        }
        // Legacy / AUTOTUNE=0: 16 padded rows only (0 extra VRAM).
        return static_cast<size_t>(16) * static_cast<size_t>(max_n_pad128) * sizeof(float);
    }

    void ensure_slot_scratch(int s, int max_m, int max_k, int max_n_pad128, bool with_bf16) {
        ensure_sm_count();
        ensure_lt_and_consts();
        ensure_slot_base(s);
        ScratchSlot& sl = slots[s];

        const int mp16 = pad16(std::min(max_m, kMaxMChunk));
        const int mp128 = pad128(std::min(max_m, kMaxMChunk));
        const int ksp = k_sc_pad(max_k);

        const size_t need_fp4 = align256(static_cast<size_t>(mp16) * static_cast<size_t>(max_k >> 1));
        const size_t need_sf = align256(static_cast<size_t>(mp128) * static_cast<size_t>(ksp));
        // Base d_y_pad covers 64 rows (+ 512*kStripN prefill-tail floor) on sm120_plan, 256 rows
        // on sm121_l2_prefill, and strictly 16 rows on legacy tiers (0 extra VRAM).
        const size_t need_ypad = base_ypad_bytes(max_m, max_n_pad128, sm_count);

        if (need_fp4 > sl.x_fp4_cap) {
            if (sl.d_x_fp4) (void) cudaFree(sl.d_x_fp4);
            ck_cuda(cudaMalloc(&sl.d_x_fp4, need_fp4), "d_x_fp4");
            sl.x_fp4_cap = need_fp4;
        }
        if (need_sf > sl.x_sf_cap) {
            if (sl.d_x_sf) (void) cudaFree(sl.d_x_sf);
            ck_cuda(cudaMalloc(&sl.d_x_sf, need_sf), "d_x_sf");
            sl.x_sf_cap = need_sf;
        }
        ensure_slot_ypad(s, need_ypad);
        if (with_bf16) {
            const size_t need_bf16 = align256(static_cast<size_t>(max_m) * static_cast<size_t>(max_k) * sizeof(__nv_bfloat16));
            if (need_bf16 > sl.x_bf16_cap) {
                if (sl.d_x_bf16) (void) cudaFree(sl.d_x_bf16);
                ck_cuda(cudaMalloc(&sl.d_x_bf16, need_bf16), "d_x_bf16");
                sl.x_bf16_cap = need_bf16;
            }
        }
        if (max_plan_ws_bytes > 0) ensure_slot_ws(s, max_plan_ws_bytes);
    }

    void ensure_slot_sm121_scratch(int s, int m_tile, int n_embd, int pair_n, bool need_dyn_gu_bf16) {
        ensure_lt_and_consts();
        ensure_slot_base(s);
        ScratchSlot& sl = slots[s];
        const int mp16 = pad16(std::max(m_tile, 16));
        const int mp128 = pad128(std::max(m_tile, 16));
        const int ksp = k_sc_pad(n_embd);

        const size_t need_in_fp4 = align256(static_cast<size_t>(mp16) * static_cast<size_t>(n_embd >> 1));
        const size_t need_in_sf = align256(static_cast<size_t>(mp128) * static_cast<size_t>(ksp));
        const int tile_cols = std::max(2 * pair_n, need_dyn_gu_bf16 ? n_embd : 0);
        const size_t need_gu_tile =
            align256(static_cast<size_t>(mp16) * static_cast<size_t>(tile_cols) * sizeof(__nv_bfloat16));

        if (need_in_fp4 > sl.x_in_fp4_cap) {
            if (sl.d_x_in_fp4) (void) cudaFree(sl.d_x_in_fp4);
            ck_cuda(cudaMalloc(&sl.d_x_in_fp4, need_in_fp4), "d_x_in_fp4");
            sl.x_in_fp4_cap = need_in_fp4;
        }
        if (need_in_sf > sl.x_in_sf_cap) {
            if (sl.d_x_in_sf) (void) cudaFree(sl.d_x_in_sf);
            ck_cuda(cudaMalloc(&sl.d_x_in_sf, need_in_sf), "d_x_in_sf");
            sl.x_in_sf_cap = need_in_sf;
        }
        if (need_gu_tile > sl.gu_bf16_tile_cap) {
            if (sl.d_gu_bf16_tile) (void) cudaFree(sl.d_gu_bf16_tile);
            ck_cuda(cudaMalloc(&sl.d_gu_bf16_tile, need_gu_tile), "d_gu_bf16_tile");
            sl.gu_bf16_tile_cap = need_gu_tile;
        }
    }

    const LtPlan& get_or_build_nv4_plan(int m_gemm, int n_out, int k_in, int ldc, int slot_hint,
                                        bool allow_bench = false, bool out_bf16 = false) {
        const LtKey key{m_gemm, n_out, k_in, ldc, out_bf16};
        auto it = nv4_plans.find(key);
        if (it != nv4_plans.end()) return it->second;

        ensure_lt_and_consts();
        ensure_slot_base(slot_hint);
        LtPlan plan{};
        const cudaDataType_t c_type = out_bf16 ? CUDA_R_16BF : CUDA_R_32F;
        const bool ok_lay =
            cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_4F_E2M1, k_in, n_out, k_in) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_4F_E2M1, k_in, m_gemm, k_in) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.c_desc, c_type, n_out, m_gemm, ldc) == CUBLAS_STATUS_SUCCESS;
        if (!ok_lay) {
            plan.destroy();
            return nv4_plans.emplace(key, plan).first->second;
        }

        // Bind valid non-null dummy pointers for heuristic query (actual pointers are set per-call).
        const void* dummy_a = d_arena ? static_cast<const void*>(d_arena) : static_cast<const void*>(d_consts);
        const void* dummy_b = slots[slot_hint].d_x_sf ? static_cast<const void*>(slots[slot_hint].d_x_sf)
                                                      : static_cast<const void*>(d_consts);
        (void) cublasLtMatmulDescSetAttribute(slots[slot_hint].lt_desc_nv4, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                              &dummy_a, sizeof(dummy_a));
        (void) cublasLtMatmulDescSetAttribute(slots[slot_hint].lt_desc_nv4, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                              &dummy_b, sizeof(dummy_b));

        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
            plan.destroy();
            return nv4_plans.emplace(key, plan).first->second;
        }
        const size_t max_ws = kMaxLtWorkspaceBytes;
        (void) cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
                                                    sizeof(max_ws));

        constexpr int kMaxCand = 16;
        cublasLtMatmulHeuristicResult_t cand[kMaxCand];
        int returned = 0;
        const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            lt, slots[slot_hint].lt_desc_nv4, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc, pref, kMaxCand, cand,
            &returned);
        cublasLtMatmulPreferenceDestroy(pref);

        if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            plan.destroy();
            return nv4_plans.emplace(key, plan).first->second;
        }

        int pick = -1;
        if (!sm120_plan_enabled(sm_count)) {
            if (!sm121_l2_prefill_enabled(sm_count)) {
                // Legacy 48-SM GB10 path: strictly prefer sk == 1 && ws == 0 (never Stream-K sk < 0!).
                for (int i = 0; i < returned; ++i) {
                    if (cand[i].state != CUBLAS_STATUS_SUCCESS) continue;
                    const int sk = lt_get_attr_i32(cand[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
                    if (sk == 1 && cand[i].workspaceSize == 0u) {
                        pick = i;
                        break;
                    }
                }
                if (pick < 0) {
                    for (int i = 0; i < returned; ++i) {
                        if (cand[i].state != CUBLAS_STATUS_SUCCESS || cand[i].workspaceSize > kMaxLtWorkspaceBytes) continue;
                        const int sk = lt_get_attr_i32(cand[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
                        if (sk >= 0) {
                            pick = i;
                            break;
                        }
                    }
                }
            } else {
                // SM121 GB10 128G UMA L2-paired prefill path: strictly filter to sk >= 0 (NEVER Stream-K sk < 0!)
                // and empirically benchmark up to 8 sk >= 0 candidates when allow_bench == true.
                int valid_idx[kMaxCand];
                int n_valid = 0;
                for (int i = 0; i < returned; ++i) {
                    if (cand[i].state != CUBLAS_STATUS_SUCCESS || cand[i].workspaceSize > kMaxLtWorkspaceBytes) continue;
                    const int sk = lt_get_attr_i32(cand[i].algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM);
                    if (sk >= 0) {
                        valid_idx[n_valid++] = i;
                        if (pick < 0 && sk == 1 && cand[i].workspaceSize == 0u) {
                            pick = i;
                        }
                    }
                }
                if (pick < 0 && n_valid > 0) pick = valid_idx[0];
                if (allow_bench && n_valid > 1) {
                    ensure_slot_ws(slot_hint, kMaxLtWorkspaceBytes);
                    ScratchSlot& sl = slots[slot_hint];
                    const size_t a_fp4_need =
                        align256(static_cast<size_t>(pad128(n_out)) * static_cast<size_t>(k_in >> 1));
                    const size_t a_sf_need =
                        align256(static_cast<size_t>(pad128(n_out)) * static_cast<size_t>(k_sc_pad(k_in)));
                    const size_t b_fp4_need = static_cast<size_t>(m_gemm) * static_cast<size_t>(k_in >> 1);
                    const size_t b_sf_need =
                        static_cast<size_t>(pad128(m_gemm)) * static_cast<size_t>(k_sc_pad(k_in));
                    const size_t elem_b = out_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
                    const size_t c_need = static_cast<size_t>(m_gemm) * static_cast<size_t>(ldc) * elem_b;
                    const bool inputs_ok =
                        bench_st != nullptr && bench_ev0 != nullptr && bench_ev1 != nullptr &&
                        d_arena != nullptr && arena_cap >= a_fp4_need + a_sf_need &&
                        sl.d_x_fp4 != nullptr && sl.x_fp4_cap >= b_fp4_need &&
                        sl.d_x_sf != nullptr && sl.x_sf_cap >= b_sf_need &&
                        d_consts != nullptr && ldc >= n_out;
                    if (inputs_ok) {
                        void* bench_y = nullptr;
                        if (sl.d_y_pad != nullptr && sl.y_pad_cap >= c_need) {
                            bench_y = sl.d_y_pad;
                        } else if (d_bench_y != nullptr && bench_y_cap >= c_need) {
                            bench_y = d_bench_y;
                        } else {
                            const size_t alloc_b = align256(c_need);
                            size_t free_b = 0, total_b = 0;
                            const bool got_mem = (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess);
                            if (got_mem) {
                                cuda_detail::cuda_tier_query_register_anchor();
                                free_b = cuda_detail::cuda_tier_uma_clamp_free(free_b, total_b);
                            }
                            if (got_mem &&
                                free_b + bench_y_cap > alloc_b + (size_t(2) << 30)) {
                                if (d_bench_y) {
                                    (void) cudaStreamSynchronize(bench_st);
                                    (void) cudaFree(d_bench_y);
                                    d_bench_y = nullptr;
                                    bench_y_cap = 0;
                                }
                                if (cudaMalloc(&d_bench_y, alloc_b) == cudaSuccess) {
                                    bench_y_cap = alloc_b;
                                    bench_y = d_bench_y;
                                } else {
                                    (void) cudaGetLastError();
                                }
                            } else {
                                (void) cudaGetLastError();
                            }
                        }

                        if (bench_y != nullptr) {
                            const void* a_sf_p = static_cast<const void*>(d_arena + a_fp4_need);
                            const void* b_sf_p = static_cast<const void*>(sl.d_x_sf);
                            (void) cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4,
                                                                  CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                                  &a_sf_p, sizeof(a_sf_p));
                            (void) cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4,
                                                                  CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                                  &b_sf_p, sizeof(b_sf_p));
                            const int n_try = std::min(n_valid, 8);
                            float best_ms = 1e30f;
                            for (int ci = 0; ci < n_try; ++ci) {
                                const int idx = valid_idx[ci];
                                const size_t ws_sz = cand[idx].workspaceSize;
                                void* ws_p = (ws_sz > 0u) ? sl.d_ws : nullptr;
                                if (ws_sz > sl.ws_cap) continue;
                                bool cand_ok = true;
                                for (int w = 0; w < 2; ++w) {
                                    if (cublasLtMatmul(lt, sl.lt_desc_nv4, d_consts + 1,
                                                       d_arena, plan.a_desc, sl.d_x_fp4, plan.b_desc,
                                                       d_consts, bench_y, plan.c_desc, bench_y, plan.c_desc,
                                                       &cand[idx].algo, ws_p, ws_sz, bench_st) != CUBLAS_STATUS_SUCCESS) {
                                        cand_ok = false;
                                        break;
                                    }
                                }
                                if (!cand_ok) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                if (cudaEventRecord(bench_ev0, bench_st) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                for (int it_r = 0; it_r < 4; ++it_r) {
                                    if (cublasLtMatmul(lt, sl.lt_desc_nv4, d_consts + 1,
                                                       d_arena, plan.a_desc, sl.d_x_fp4, plan.b_desc,
                                                       d_consts, bench_y, plan.c_desc, bench_y, plan.c_desc,
                                                       &cand[idx].algo, ws_p, ws_sz, bench_st) != CUBLAS_STATUS_SUCCESS) {
                                        cand_ok = false;
                                        break;
                                    }
                                }
                                if (!cand_ok) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                if (cudaEventRecord(bench_ev1, bench_st) != cudaSuccess ||
                                    cudaEventSynchronize(bench_ev1) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                float ms = 0.0f;
                                if (cudaEventElapsedTime(&ms, bench_ev0, bench_ev1) == cudaSuccess &&
                                    ms > 0.0f && ms < best_ms) {
                                    best_ms = ms;
                                    pick = idx;
                                }
                            }
                        }
                    }
                }
            }
        } else {
            // High-SM sm_120 path (e.g. 188-SM RTX PRO 6000): allow Stream-K (sk < 0) and Split-K (sk > 1)
            // up to kMaxLtWorkspaceBytes, empirically benchmarking up to 8 candidates during prewarm().
            int valid_idx[kMaxCand];
            int n_valid = 0;
            for (int i = 0; i < returned; ++i) {
                if (cand[i].state == CUBLAS_STATUS_SUCCESS && cand[i].workspaceSize <= kMaxLtWorkspaceBytes) {
                    valid_idx[n_valid++] = i;
                }
            }
            if (n_valid > 0) {
                pick = valid_idx[0];
                if (allow_bench) {
                    ensure_slot_ws(slot_hint, kMaxLtWorkspaceBytes);
                    ScratchSlot& sl = slots[slot_hint];
                    const size_t a_fp4_need =
                        align256(static_cast<size_t>(pad128(n_out)) * static_cast<size_t>(k_in >> 1));
                    const size_t a_sf_need =
                        align256(static_cast<size_t>(pad128(n_out)) * static_cast<size_t>(k_sc_pad(k_in)));
                    const size_t b_fp4_need = static_cast<size_t>(m_gemm) * static_cast<size_t>(k_in >> 1);
                    const size_t b_sf_need =
                        static_cast<size_t>(pad128(m_gemm)) * static_cast<size_t>(k_sc_pad(k_in));
                    const size_t c_need = static_cast<size_t>(m_gemm) * static_cast<size_t>(ldc) * sizeof(float);
                    const bool inputs_ok =
                        n_valid > 1 && bench_st != nullptr && bench_ev0 != nullptr && bench_ev1 != nullptr &&
                        d_arena != nullptr && arena_cap >= a_fp4_need + a_sf_need &&
                        sl.d_x_fp4 != nullptr && sl.x_fp4_cap >= b_fp4_need &&
                        sl.d_x_sf != nullptr && sl.x_sf_cap >= b_sf_need &&
                        d_consts != nullptr && ldc >= n_out;
                    if (inputs_ok) {
                        float* bench_y = nullptr;
                        if (sl.d_y_pad != nullptr && sl.y_pad_cap >= c_need) {
                            bench_y = sl.d_y_pad;
                        } else if (d_bench_y != nullptr && bench_y_cap >= c_need) {
                            bench_y = d_bench_y;
                        } else {
                            const size_t alloc_b = align256(c_need);
                            size_t free_b = 0, total_b = 0;
                            if (cudaMemGetInfo(&free_b, &total_b) == cudaSuccess &&
                                free_b + bench_y_cap > alloc_b + (size_t(2) << 30)) {
                                if (d_bench_y) {
                                    // Ensure no prior candidate matmul on bench_st still references d_bench_y.
                                    (void) cudaStreamSynchronize(bench_st);
                                    (void) cudaFree(d_bench_y);
                                    d_bench_y = nullptr;
                                    bench_y_cap = 0;
                                }
                                if (cudaMalloc(&d_bench_y, alloc_b) == cudaSuccess) {
                                    bench_y_cap = alloc_b;
                                    bench_y = d_bench_y;
                                } else {
                                    (void) cudaGetLastError();
                                }
                            } else {
                                (void) cudaGetLastError();
                            }
                        }

                        if (bench_y != nullptr) {
                            const void* a_sf_p = static_cast<const void*>(d_arena + a_fp4_need);
                            const void* b_sf_p = static_cast<const void*>(sl.d_x_sf);
                            (void) cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4,
                                                                  CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                                  &a_sf_p, sizeof(a_sf_p));
                            (void) cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4,
                                                                  CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                                  &b_sf_p, sizeof(b_sf_p));
                            const int n_try = std::min(n_valid, 8);
                            float best_ms = 1e30f;
                            for (int ci = 0; ci < n_try; ++ci) {
                                const int idx = valid_idx[ci];
                                const size_t ws_sz = cand[idx].workspaceSize;
                                void* ws_p = (ws_sz > 0u) ? sl.d_ws : nullptr;
                                if (ws_sz > sl.ws_cap) continue;
                                bool cand_ok = true;
                                for (int w = 0; w < 2; ++w) {
                                    if (cublasLtMatmul(lt, sl.lt_desc_nv4, d_consts + 1,
                                                       d_arena, plan.a_desc, sl.d_x_fp4, plan.b_desc,
                                                       d_consts, bench_y, plan.c_desc, bench_y, plan.c_desc,
                                                       &cand[idx].algo, ws_p, ws_sz, bench_st) != CUBLAS_STATUS_SUCCESS) {
                                        cand_ok = false;
                                        break;
                                    }
                                }
                                if (!cand_ok) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                if (cudaEventRecord(bench_ev0, bench_st) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                for (int it_r = 0; it_r < 4; ++it_r) {
                                    if (cublasLtMatmul(lt, sl.lt_desc_nv4, d_consts + 1,
                                                       d_arena, plan.a_desc, sl.d_x_fp4, plan.b_desc,
                                                       d_consts, bench_y, plan.c_desc, bench_y, plan.c_desc,
                                                       &cand[idx].algo, ws_p, ws_sz, bench_st) != CUBLAS_STATUS_SUCCESS) {
                                        cand_ok = false;
                                        break;
                                    }
                                }
                                if (!cand_ok) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                if (cudaEventRecord(bench_ev1, bench_st) != cudaSuccess ||
                                    cudaEventSynchronize(bench_ev1) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                float ms = 0.0f;
                                if (cudaEventElapsedTime(&ms, bench_ev0, bench_ev1) == cudaSuccess &&
                                    ms > 0.0f && ms < best_ms) {
                                    best_ms = ms;
                                    pick = idx;
                                }
                            }
                        }
                    }
                }
            }
        }
        if (pick < 0) {
            plan.destroy();
            return nv4_plans.emplace(key, plan).first->second;
        }
        plan.algo = cand[pick].algo;
        plan.ws_bytes = cand[pick].workspaceSize;
        plan.ok = true;
        if (slot_hint + 1 > active_slots) active_slots = std::min(kNumSlots, slot_hint + 1);
        if (plan.ws_bytes > 0) ensure_all_active_slots_ws(plan.ws_bytes);
        return nv4_plans.emplace(key, plan).first->second;
    }

    const LtPlan& get_or_build_bf16_plan(int M, int N, int K, int slot_hint, bool allow_bench = false) {
        const LtKey key{M, N, K, N};
        auto it = bf16_plans.find(key);
        if (it != bf16_plans.end()) return it->second;

        ensure_lt_and_consts();
        ensure_slot_base(slot_hint);
        LtPlan plan{};
        const bool ok_lay =
            cublasLtMatrixLayoutCreate(&plan.a_desc, CUDA_R_16BF, K, N, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.b_desc, CUDA_R_16BF, K, M, K) == CUBLAS_STATUS_SUCCESS &&
            cublasLtMatrixLayoutCreate(&plan.c_desc, CUDA_R_32F, N, M, N) == CUBLAS_STATUS_SUCCESS;
        if (!ok_lay) {
            plan.destroy();
            return bf16_plans.emplace(key, plan).first->second;
        }

        cublasLtMatmulPreference_t pref = nullptr;
        if (cublasLtMatmulPreferenceCreate(&pref) != CUBLAS_STATUS_SUCCESS) {
            plan.destroy();
            return bf16_plans.emplace(key, plan).first->second;
        }
        const size_t max_ws = kMaxLtWorkspaceBytes;
        (void) cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &max_ws,
                                                    sizeof(max_ws));
        const bool use_sm120 = sm120_plan_enabled(sm_count);
        constexpr int kMaxCand = 16;
        const int req_cand = use_sm120 ? kMaxCand : 8;
        cublasLtMatmulHeuristicResult_t cand[kMaxCand];
        int returned = 0;
        const cublasStatus_t hst = cublasLtMatmulAlgoGetHeuristic(
            lt, slots[slot_hint].lt_desc_bf16, plan.a_desc, plan.b_desc, plan.c_desc, plan.c_desc, pref, req_cand, cand,
            &returned);
        cublasLtMatmulPreferenceDestroy(pref);
        if (hst != CUBLAS_STATUS_SUCCESS || returned <= 0) {
            plan.destroy();
            return bf16_plans.emplace(key, plan).first->second;
        }

        cublasLtMatmulAlgo_t picked_algo{};
        size_t picked_ws = 0u;
        bool has_pick = false;

        if (!use_sm120) {
            // Legacy 48-SM GB10 / rollback path: strictly prefer workspaceSize == 0 (sk == 1).
            int pick = -1;
            for (int i = 0; i < returned; ++i) {
                if (cand[i].state == CUBLAS_STATUS_SUCCESS && cand[i].workspaceSize == 0u) {
                    pick = i;
                    break;
                }
            }
            if (pick < 0) {
                for (int i = 0; i < returned; ++i) {
                    if (cand[i].state == CUBLAS_STATUS_SUCCESS && cand[i].workspaceSize <= kMaxLtWorkspaceBytes) {
                        pick = i;
                        break;
                    }
                }
            }
            if (pick >= 0) {
                picked_algo = cand[pick].algo;
                picked_ws = cand[pick].workspaceSize;
                has_pick = true;
            }
        } else {
            // High-SM sm_120 path: allow Split-K / Stream-K candidates up to kMaxLtWorkspaceBytes to
            // overcome 16-CTA under-occupancy on skinny DFlash2 BF16 shapes (N=256/512, K=4096).
            // Fixed stack array avoids heap alloc and an NVCC 13 C++20 EDG ICE in std::vector::destroy
            // on unnamed C typedef struct cublasLtMatmulHeuristicResult_t.
            constexpr int kMaxPool = 24;
            cublasLtMatmulHeuristicResult_t pool[kMaxPool];
            int pool_n = 0;
            for (int i = 0; i < returned && pool_n < kMaxPool; ++i) {
                if (cand[i].state == CUBLAS_STATUS_SUCCESS && cand[i].workspaceSize <= kMaxLtWorkspaceBytes) {
                    pool[pool_n++] = cand[i];
                }
            }
            if (pool_n > 0) {
                picked_algo = pool[0].algo;
                picked_ws = pool[0].workspaceSize;
                has_pick = true;

                if (allow_bench && bench_st != nullptr && bench_ev0 != nullptr && bench_ev1 != nullptr &&
                    d_consts != nullptr) {
                    // Explicitly augment pool with Split-K variants on the first Split-K-capable base algo
                    // in case heuristic enumeration only returned sk=1 tiles for small M/N.
                    if (K >= 1024) {
                        const int base_n = pool_n;
                        for (int bi = 0; bi < base_n; ++bi) {
                            int32_t sk_sup = 0;
                            size_t sz_out = 0;
                            if (cublasLtMatmulAlgoCapGetAttribute(&pool[bi].algo, CUBLASLT_ALGO_CAP_SPLITK_SUPPORT,
                                                                  &sk_sup, sizeof(sk_sup),
                                                                  &sz_out) == CUBLAS_STATUS_SUCCESS &&
                                sk_sup != 0) {
                                const int32_t try_sk[] = {2, 4, 8, 16};
                                for (int32_t sk : try_sk) {
                                    if (pool_n >= kMaxPool) break;
                                    cublasLtMatmulAlgo_t try_algo = pool[bi].algo;
                                    const uint32_t red = static_cast<uint32_t>(CUBLASLT_REDUCTION_SCHEME_COMPUTE_TYPE);
                                    if (cublasLtMatmulAlgoConfigSetAttribute(
                                            &try_algo, CUBLASLT_ALGO_CONFIG_SPLITK_NUM, &sk, sizeof(sk)) !=
                                        CUBLAS_STATUS_SUCCESS) {
                                        continue;
                                    }
                                    (void) cublasLtMatmulAlgoConfigSetAttribute(
                                        &try_algo, CUBLASLT_ALGO_CONFIG_REDUCTION_SCHEME, &red, sizeof(red));
                                    cublasLtMatmulHeuristicResult_t chk{};
                                    if (cublasLtMatmulAlgoCheck(lt, slots[slot_hint].lt_desc_bf16, plan.a_desc,
                                                                plan.b_desc, plan.c_desc, plan.c_desc, &try_algo,
                                                                &chk) == CUBLAS_STATUS_SUCCESS &&
                                        chk.state == CUBLAS_STATUS_SUCCESS &&
                                        chk.workspaceSize <= kMaxLtWorkspaceBytes) {
                                        chk.algo = try_algo;
                                        pool[pool_n++] = chk;
                                    }
                                }
                                break;
                            }
                        }
                    }

                    if (pool_n > 1) {
                        ensure_slot_ws(slot_hint, kMaxLtWorkspaceBytes);
                        ScratchSlot& sl = slots[slot_hint];
                        const size_t a_need =
                            align256(static_cast<size_t>(N) * static_cast<size_t>(K) * sizeof(__nv_bfloat16));
                        const size_t b_need =
                            align256(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__nv_bfloat16));
                        const size_t c_need = static_cast<size_t>(M) * static_cast<size_t>(N) * sizeof(float);

                        const void* a_ptr = nullptr;
                        const void* b_ptr = nullptr;
                        void* tmp_a = nullptr;
                        if (sl.d_x_bf16 != nullptr && sl.x_bf16_cap >= a_need + b_need) {
                            a_ptr = sl.d_x_bf16;
                            b_ptr = reinterpret_cast<const uint8_t*>(sl.d_x_bf16) + a_need;
                        } else if (sl.d_x_bf16 != nullptr && sl.x_bf16_cap >= b_need) {
                            b_ptr = sl.d_x_bf16;
                            if (cudaMalloc(&tmp_a, a_need) == cudaSuccess) {
                                (void) cudaMemsetAsync(tmp_a, 0, a_need, bench_st);
                                a_ptr = tmp_a;
                            } else {
                                (void) cudaGetLastError();
                                if (sl.x_bf16_cap >= a_need) a_ptr = sl.d_x_bf16;
                            }
                        }

                        float* bench_y = nullptr;
                        if (a_ptr != nullptr && b_ptr != nullptr) {
                            if (sl.d_y_pad != nullptr && sl.y_pad_cap >= c_need) {
                                bench_y = sl.d_y_pad;
                            } else if (d_bench_y != nullptr && bench_y_cap >= c_need) {
                                bench_y = d_bench_y;
                            } else {
                                const size_t alloc_b = align256(c_need);
                                if (d_bench_y) {
                                    (void) cudaStreamSynchronize(bench_st);
                                    (void) cudaFree(d_bench_y);
                                    d_bench_y = nullptr;
                                    bench_y_cap = 0;
                                }
                                if (cudaMalloc(&d_bench_y, alloc_b) == cudaSuccess) {
                                    bench_y_cap = alloc_b;
                                    bench_y = d_bench_y;
                                } else {
                                    (void) cudaGetLastError();
                                }
                            }
                        }

                        if (a_ptr != nullptr && b_ptr != nullptr && bench_y != nullptr) {
                            const int n_try = std::min(pool_n, kMaxPool);
                            last_bf16_bench_tried = n_try;
                            float best_ms = 1e30f;
                            bool any_ok = false;
                            for (int ci = 0; ci < n_try; ++ci) {
                                const size_t ws_sz = pool[ci].workspaceSize;
                                void* ws_p = (ws_sz > 0u) ? sl.d_ws : nullptr;
                                if (ws_sz > sl.ws_cap) continue;
                                bool cand_ok = true;
                                for (int w = 0; w < 2; ++w) {
                                    if (cublasLtMatmul(lt, sl.lt_desc_bf16, d_consts + 1,
                                                       a_ptr, plan.a_desc, b_ptr, plan.b_desc,
                                                       d_consts, bench_y, plan.c_desc, bench_y, plan.c_desc,
                                                       &pool[ci].algo, ws_p, ws_sz, bench_st) != CUBLAS_STATUS_SUCCESS) {
                                        cand_ok = false;
                                        break;
                                    }
                                }
                                if (!cand_ok) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                if (cudaEventRecord(bench_ev0, bench_st) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                for (int it_r = 0; it_r < 4; ++it_r) {
                                    if (cublasLtMatmul(lt, sl.lt_desc_bf16, d_consts + 1,
                                                       a_ptr, plan.a_desc, b_ptr, plan.b_desc,
                                                       d_consts, bench_y, plan.c_desc, bench_y, plan.c_desc,
                                                       &pool[ci].algo, ws_p, ws_sz, bench_st) != CUBLAS_STATUS_SUCCESS) {
                                        cand_ok = false;
                                        break;
                                    }
                                }
                                if (!cand_ok) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                if (cudaEventRecord(bench_ev1, bench_st) != cudaSuccess ||
                                    cudaEventSynchronize(bench_ev1) != cudaSuccess) {
                                    (void) cudaGetLastError();
                                    (void) cudaStreamSynchronize(bench_st);
                                    continue;
                                }
                                float ms = 0.0f;
                                if (cudaEventElapsedTime(&ms, bench_ev0, bench_ev1) == cudaSuccess &&
                                    ms >= 0.0f) {
                                    any_ok = true;
                                    if (ms < best_ms) {
                                        best_ms = ms;
                                        picked_algo = pool[ci].algo;
                                        picked_ws = ws_sz;
                                    }
                                }
                            }
                            if (!any_ok) has_pick = false;
                        }
                        if (tmp_a) {
                            (void) cudaStreamSynchronize(bench_st);
                            (void) cudaFree(tmp_a);
                        }
                    }
                }
            }
        }
        if (!has_pick) {
            plan.destroy();
            return bf16_plans.emplace(key, plan).first->second;
        }
        plan.algo = picked_algo;
        plan.ws_bytes = picked_ws;
        plan.ok = true;
        if (slot_hint + 1 > active_slots) active_slots = std::min(kNumSlots, slot_hint + 1);
        if (plan.ws_bytes > 0) ensure_all_active_slots_ws(plan.ws_bytes);
        return bf16_plans.emplace(key, plan).first->second;
    }

    // Dispatch one already-quantized slice: X_fp4/X_sf in slot `s` [m_slice, k_in] -> d_y [m_slice, w.n_out].
    // `m_gemm = pad16(m_slice)`. Uses `strip4096` when `m_gemm >= 1024 && w.n_out > strip_thresh_n`
    // (8192 on 48-SM GB10; 16384 on 188-SM sm_120 so qkvg N=8704 runs full-width while gu N=39936 stays L2-resident).
    void exec_quantized_matmul(const Nvfp4Matrix& w, const float* d_alpha_ptr, float* d_y,
                               int m_slice, int m_gemm, int s, cudaStream_t st) {
        ScratchSlot& sl = slots[s];
        const float* d_beta = d_consts;  // 0.0f

        auto run_one = [&](const Nvfp4Matrix& mat, float* y_dst, int y_ldc) {
            if (sm120_plan_enabled(sm_count) && cc_major == 12 && narrow_tc_ok == 1 &&
                m_slice >= 1 && m_slice <= 16 &&
                muse_nvfp4_narrow_tc::try_launch(mat.d_fp4, mat.d_sf, sl.d_x_fp4, sl.d_x_sf,
                                                 y_dst, d_alpha_ptr, m_slice, mat.n_out, mat.n_in,
                                                 mat.k_sc_pad16, y_ldc, st)) {
                ck_cuda(cudaGetLastError(), "nvfp4_narrow_tc");
                ++narrow_tc_launches;
                return;
            }

            const bool can_direct = (m_slice == m_gemm) && ((y_ldc & 3) == 0);
            if (can_direct) {
                const LtPlan& pl = get_or_build_nv4_plan(m_gemm, mat.n_out, mat.n_in, y_ldc, s);
                if (pl.ok) {
                    const void* a_sf = mat.d_sf;
                    const void* b_sf = sl.d_x_sf;
                    ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                         &a_sf, sizeof(a_sf)), "a_sf");
                    ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                         &b_sf, sizeof(b_sf)), "b_sf");
                    void* ws_p = (pl.ws_bytes > 0u) ? sl.d_ws : nullptr;
                    ck_lt(cublasLtMatmul(lt, sl.lt_desc_nv4, d_alpha_ptr,
                                         mat.d_fp4, pl.a_desc, sl.d_x_fp4, pl.b_desc,
                                         d_beta, y_dst, pl.c_desc, y_dst, pl.c_desc,
                                         &pl.algo, ws_p, pl.ws_bytes, st), "cublasLtMatmul");
                    return;
                }
            }

            // Fallback through sl.d_y_pad (always used for m_slice < 16 or if mat.n_out needs pad128).
            int n_gemm = mat.n_out;
            const LtPlan* pl = &get_or_build_nv4_plan(m_gemm, n_gemm, mat.n_in, n_gemm, s);
            if (!pl->ok && mat.n_out_pad128 != mat.n_out) {
                n_gemm = mat.n_out_pad128;
                pl = &get_or_build_nv4_plan(m_gemm, n_gemm, mat.n_in, n_gemm, s);
            }
            if (!pl->ok) {
                throw std::runtime_error("muse_nvfp4_dense: no cuBLASLt NVFP4 algo for M=" +
                                         std::to_string(m_gemm) + " N=" + std::to_string(mat.n_out) +
                                         " K=" + std::to_string(mat.n_in));
            }
            const size_t need_bytes = static_cast<size_t>(m_gemm) * static_cast<size_t>(n_gemm) * sizeof(float);
            if (need_bytes > sl.y_pad_cap) {
                throw std::runtime_error("muse_nvfp4_dense: d_y_pad too small (need " +
                                         std::to_string(need_bytes) + " B, cap " +
                                         std::to_string(sl.y_pad_cap) + " B); prewarm() missing?");
            }
            const void* a_sf = mat.d_sf;
            const void* b_sf = sl.d_x_sf;
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                 &a_sf, sizeof(a_sf)), "a_sf_pad");
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                 &b_sf, sizeof(b_sf)), "b_sf_pad");
            void* ws_p = (pl->ws_bytes > 0u) ? sl.d_ws : nullptr;
            ck_lt(cublasLtMatmul(lt, sl.lt_desc_nv4, d_alpha_ptr,
                                 mat.d_fp4, pl->a_desc, sl.d_x_fp4, pl->b_desc,
                                 d_beta, sl.d_y_pad, pl->c_desc, sl.d_y_pad, pl->c_desc,
                                 &pl->algo, ws_p, pl->ws_bytes, st), "cublasLtMatmul_pad");
            const int c4 = (mat.n_out + 3) / 4;
            const dim3 grid(static_cast<unsigned>((c4 + 255) / 256), static_cast<unsigned>(m_slice));
            copy_rows_2d_kernel<<<grid, 256, 0, st>>>(sl.d_y_pad, y_dst, m_slice, mat.n_out, n_gemm, y_ldc);
            ck_cuda(cudaGetLastError(), "copy_rows_2d");
        };

        const bool use_sm120 = sm120_plan_enabled(sm_count);
        const bool use_sm121_pad = !use_sm120 && sm121_l2_prefill_enabled(sm_count);
        const int strip_thresh_n = use_sm120 ? 16384 : 8192;
        const bool need_ypad_strip =
            (use_sm120 || use_sm121_pad) && (m_slice != m_gemm) && (w.n_out > kStripN) &&
            (static_cast<size_t>(m_gemm) * static_cast<size_t>(w.n_out_pad128) * sizeof(float) > sl.y_pad_cap);
        if ((m_gemm >= 1024 && w.n_out > strip_thresh_n) || need_ypad_strip) {
            for (int n0 = 0; n0 < w.n_out; n0 += kStripN) {
                const int n_cur = std::min(kStripN, w.n_out - n0);
                const Nvfp4Matrix sub = slice_rows(w, n0, n_cur);
                run_one(sub, d_y + n0, w.n_out);
            }
        } else {
            run_one(w, d_y, w.n_out);
        }
    }

    // Generalized quantized matmul supporting explicit (x_fp4, x_sf) pointers, BF16 or FP32 output,
    // and caller-controlled stripping (unstriped when y_is_bf16 && w.n_out <= 16384).
    void exec_quantized_matmul_ex(const Nvfp4Matrix& w, const float* d_alpha_ptr,
                                  const uint8_t* x_fp4, const uint8_t* x_sf,
                                  void* d_y, bool y_is_bf16,
                                  int m_slice, int m_gemm, int s, cudaStream_t st,
                                  bool allow_strip) {
        ScratchSlot& sl = slots[s];
        const float* d_beta = d_consts;  // 0.0f
        const size_t elem_b = y_is_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
        const int ldc_align_mask = y_is_bf16 ? 7 : 3;

        auto run_one = [&](const Nvfp4Matrix& mat, void* y_dst, int y_ldc) {
            const bool can_direct = (m_slice == m_gemm) && ((y_ldc & ldc_align_mask) == 0);
            if (can_direct) {
                const LtPlan& pl = get_or_build_nv4_plan(m_gemm, mat.n_out, mat.n_in, y_ldc, s, false, y_is_bf16);
                if (pl.ok) {
                    const void* a_sf = mat.d_sf;
                    const void* b_sf = x_sf;
                    ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                         &a_sf, sizeof(a_sf)), "a_sf_ex");
                    ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                         &b_sf, sizeof(b_sf)), "b_sf_ex");
                    void* ws_p = (pl.ws_bytes > 0u) ? sl.d_ws : nullptr;
                    ck_lt(cublasLtMatmul(lt, sl.lt_desc_nv4, d_alpha_ptr,
                                         mat.d_fp4, pl.a_desc, x_fp4, pl.b_desc,
                                         d_beta, y_dst, pl.c_desc, y_dst, pl.c_desc,
                                         &pl.algo, ws_p, pl.ws_bytes, st), "cublasLtMatmul_ex");
                    return;
                }
            }

            int n_gemm = mat.n_out;
            const LtPlan* pl = &get_or_build_nv4_plan(m_gemm, n_gemm, mat.n_in, n_gemm, s, false, y_is_bf16);
            if (!pl->ok && mat.n_out_pad128 != mat.n_out) {
                n_gemm = mat.n_out_pad128;
                pl = &get_or_build_nv4_plan(m_gemm, n_gemm, mat.n_in, n_gemm, s, false, y_is_bf16);
            }
            if (!pl->ok) {
                throw std::runtime_error("muse_nvfp4_dense: no cuBLASLt NVFP4 algo for M=" +
                                         std::to_string(m_gemm) + " N=" + std::to_string(mat.n_out) +
                                         " K=" + std::to_string(mat.n_in) +
                                         (y_is_bf16 ? " (bf16)" : " (f32)"));
            }
            const size_t need_bytes = static_cast<size_t>(m_gemm) * static_cast<size_t>(n_gemm) * elem_b;
            if (need_bytes > sl.y_pad_cap) {
                throw std::runtime_error("muse_nvfp4_dense: d_y_pad too small (need " +
                                         std::to_string(need_bytes) + " B, cap " +
                                         std::to_string(sl.y_pad_cap) + " B); prewarm() missing?");
            }
            const void* a_sf = mat.d_sf;
            const void* b_sf = x_sf;
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
                                                 &a_sf, sizeof(a_sf)), "a_sf_ex_pad");
            ck_lt(cublasLtMatmulDescSetAttribute(sl.lt_desc_nv4, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
                                                 &b_sf, sizeof(b_sf)), "b_sf_ex_pad");
            void* ws_p = (pl->ws_bytes > 0u) ? sl.d_ws : nullptr;
            ck_lt(cublasLtMatmul(lt, sl.lt_desc_nv4, d_alpha_ptr,
                                 mat.d_fp4, pl->a_desc, x_fp4, pl->b_desc,
                                 d_beta, sl.d_y_pad, pl->c_desc, sl.d_y_pad, pl->c_desc,
                                 &pl->algo, ws_p, pl->ws_bytes, st), "cublasLtMatmul_ex_pad");
            const int c4 = (mat.n_out + 3) / 4;
            const dim3 grid(static_cast<unsigned>((c4 + 255) / 256), static_cast<unsigned>(m_slice));
            if (y_is_bf16) {
                copy_rows_2d_bf16_kernel<<<grid, 256, 0, st>>>(
                    reinterpret_cast<const __nv_bfloat16*>(sl.d_y_pad),
                    static_cast<__nv_bfloat16*>(y_dst), m_slice, mat.n_out, n_gemm, y_ldc);
                ck_cuda(cudaGetLastError(), "copy_rows_2d_bf16");
            } else {
                copy_rows_2d_kernel<<<grid, 256, 0, st>>>(
                    sl.d_y_pad, static_cast<float*>(y_dst), m_slice, mat.n_out, n_gemm, y_ldc);
                ck_cuda(cudaGetLastError(), "copy_rows_2d");
            }
        };

        const bool use_sm120 = sm120_plan_enabled(sm_count);
        const bool use_sm121_pad = !use_sm120 && sm121_l2_prefill_enabled(sm_count);
        const int strip_thresh_n = (y_is_bf16 || use_sm120) ? 16384 : 8192;
        const bool need_ypad_strip =
            allow_strip && (use_sm120 || use_sm121_pad) && (m_slice != m_gemm) && (w.n_out > kStripN) &&
            (static_cast<size_t>(m_gemm) * static_cast<size_t>(w.n_out_pad128) * elem_b > sl.y_pad_cap);
        if ((allow_strip && m_gemm >= 1024 && w.n_out > strip_thresh_n) || need_ypad_strip) {
            for (int n0 = 0; n0 < w.n_out; n0 += kStripN) {
                const int n_cur = std::min(kStripN, w.n_out - n0);
                const Nvfp4Matrix sub = slice_rows(w, n0, n_cur);
                run_one(sub, static_cast<uint8_t*>(d_y) + static_cast<size_t>(n0) * elem_b, w.n_out);
            }
        } else {
            run_one(w, d_y, w.n_out);
        }
    }
};

Nvfp4LinearCtx::Nvfp4LinearCtx() : impl_(std::make_unique<Impl>()) {}
Nvfp4LinearCtx::~Nvfp4LinearCtx() = default;
Nvfp4LinearCtx::Nvfp4LinearCtx(Nvfp4LinearCtx&&) noexcept = default;
Nvfp4LinearCtx& Nvfp4LinearCtx::operator=(Nvfp4LinearCtx&&) noexcept = default;

void Nvfp4LinearCtx::reset() noexcept {
    if (impl_) impl_->reset();
}

size_t Nvfp4LinearCtx::arena_bytes() const noexcept {
    return impl_ ? impl_->arena_cap : 0;
}

size_t Nvfp4LinearCtx::scratch_bytes() const noexcept {
    if (!impl_) return 0;
    size_t b = 0;
    for (int s = 0; s < kNumSlots; ++s) b += impl_->slots[s].total_bytes();
    return b;
}

size_t Nvfp4LinearCtx::release_scratch() noexcept {
    if (!impl_) return 0;
    if (impl_->device >= 0) (void) cudaSetDevice(impl_->device);
    size_t freed = 0;
    for (int s = 0; s < kNumSlots; ++s) {
        ScratchSlot& sl = impl_->slots[s];
        const size_t sb = sl.total_bytes();
        const bool had_base = (sl.d_amax_u32 != nullptr || sl.d_dyn_gx != nullptr || sl.d_dyn_alpha != nullptr ||
                               sl.lt_desc_nv4 != nullptr || sl.lt_desc_bf16 != nullptr);
        if (sb > 0 || had_base) {
            auto& sv = impl_->saved_slots[s];
            sv.x_fp4 = std::max(sv.x_fp4, sl.x_fp4_cap);
            sv.x_sf = std::max(sv.x_sf, sl.x_sf_cap);
            sv.x_in_fp4 = std::max(sv.x_in_fp4, sl.x_in_fp4_cap);
            sv.x_in_sf = std::max(sv.x_in_sf, sl.x_in_sf_cap);
            sv.gu_bf16_tile = std::max(sv.gu_bf16_tile, sl.gu_bf16_tile_cap);
            sv.y_pad = std::max(sv.y_pad, sl.y_pad_cap);
            sv.x_bf16 = std::max(sv.x_bf16, sl.x_bf16_cap);
            sv.ws = std::max(sv.ws, sl.ws_cap);
            sv.had_base = sv.had_base || had_base;
            freed += sb;
            sl.free_all();
            impl_->scratch_released = true;
        }
    }
    impl_->released_scratch_b += freed;
    return freed;
}

bool Nvfp4LinearCtx::restore_scratch(std::string* err_out) noexcept {
    if (!impl_ || !impl_->scratch_released) return true;
    try {
        ck_cuda(cudaSetDevice(impl_->device), "restore_scratch cudaSetDevice");
        impl_->ensure_lt_and_consts();
        for (int s = 0; s < kNumSlots; ++s) {
            const auto& sv = impl_->saved_slots[s];
            const bool any = sv.had_base || sv.x_fp4 > 0 || sv.x_sf > 0 || sv.x_in_fp4 > 0 || sv.x_in_sf > 0 ||
                             sv.gu_bf16_tile > 0 || sv.y_pad > 0 || sv.x_bf16 > 0 || sv.ws > 0;
            if (!any) continue;
            impl_->ensure_slot_base(s);
            ScratchSlot& sl = impl_->slots[s];
            auto realloc_buf = [](auto*& ptr, size_t& cap, size_t need, const char* what) {
                if (need > cap) {
                    if (ptr) { (void) cudaFree(ptr); ptr = nullptr; cap = 0; }
                    ck_cuda(cudaMalloc(&ptr, need), what);
                    cap = need;
                }
            };
            realloc_buf(sl.d_x_fp4, sl.x_fp4_cap, sv.x_fp4, "restore d_x_fp4");
            realloc_buf(sl.d_x_sf, sl.x_sf_cap, sv.x_sf, "restore d_x_sf");
            realloc_buf(sl.d_x_in_fp4, sl.x_in_fp4_cap, sv.x_in_fp4, "restore d_x_in_fp4");
            realloc_buf(sl.d_x_in_sf, sl.x_in_sf_cap, sv.x_in_sf, "restore d_x_in_sf");
            realloc_buf(sl.d_gu_bf16_tile, sl.gu_bf16_tile_cap, sv.gu_bf16_tile, "restore d_gu_bf16_tile");
            if (sv.y_pad > 0) impl_->ensure_slot_ypad(s, sv.y_pad);
            realloc_buf(sl.d_x_bf16, sl.x_bf16_cap, sv.x_bf16, "restore d_x_bf16");
            if (sv.ws > 0) impl_->ensure_slot_ws(s, sv.ws);
        }
        for (int s = 0; s < kNumSlots; ++s) impl_->saved_slots[s] = {};
        impl_->scratch_released = false;
        impl_->released_scratch_b = 0;
        return true;
    } catch (const std::exception& e) {
        if (err_out) *err_out = e.what();
        return false;
    } catch (...) {
        if (err_out) *err_out = "muse_nvfp4_dense: restore_scratch failed";
        return false;
    }
}

size_t Nvfp4LinearCtx::released_scratch_bytes() const noexcept {
    if (!impl_ || !impl_->scratch_released) return 0;
    return impl_->released_scratch_b > 0 ? impl_->released_scratch_b : 1u;
}

size_t Nvfp4LinearCtx::shed_arena_vmm(size_t target_bytes, void* stream,
                                      const std::function<void()>& before_unmap_cb) {
    if (!impl_ || !impl_->arena_vmm.active() || target_bytes == 0) return 0;
    return impl_->arena_vmm.shed_tail_bytes(target_bytes, stream, before_unmap_cb);
}

bool Nvfp4LinearCtx::restore_arena_vmm(void* stream, std::string* err_out) {
    if (!impl_ || !impl_->arena_vmm.active() || !impl_->arena_vmm.is_shed()) return true;
    return impl_->arena_vmm.restore_all(stream, nullptr, 0, err_out);
}

size_t Nvfp4LinearCtx::arena_shed_bytes() const noexcept {
    return impl_ ? impl_->arena_vmm.shed_bytes() : 0;
}

size_t Nvfp4LinearCtx::arena_vmm_mapped_bytes() const noexcept {
    return impl_ ? impl_->arena_vmm.mapped_bytes() : 0;
}

bool Nvfp4LinearCtx::arena_vmm_active() const noexcept {
    return impl_ && impl_->arena_vmm.active();
}

int Nvfp4LinearCtx::sm_count() const noexcept {
    return impl_ ? impl_->sm_count : 0;
}

bool Nvfp4LinearCtx::sm120_plan_active() const noexcept {
    return impl_ && sm120_plan_enabled(impl_->sm_count);
}

uint64_t Nvfp4LinearCtx::narrow_tc_launches_for_test() const noexcept {
    return impl_ ? impl_->narrow_tc_launches : 0;
}

bool Nvfp4LinearCtx::replay_narrow_tc_strided_for_test(const Nvfp4Matrix& w, float* d_y, int M, int y_ldc,
                                                       void* stream, int slot) {
    if (!impl_ || !w.valid()) return false;
    impl_->ensure_sm_count();
    if (!sm120_plan_enabled(impl_->sm_count) || impl_->cc_major != 12 || impl_->narrow_tc_ok != 1) return false;
    const int s = (slot == 1) ? 1 : 0;
    ScratchSlot& sl = impl_->slots[s];
    const float* d_alpha_ptr = (w.has_in_scale && w.d_static_alpha) ? w.d_static_alpha : sl.d_dyn_alpha;
    if (!muse_nvfp4_narrow_tc::try_launch(w.d_fp4, w.d_sf, sl.d_x_fp4, sl.d_x_sf,
                                          d_y, d_alpha_ptr, M, w.n_out, w.n_in,
                                          w.k_sc_pad16, y_ldc, as_stream(stream))) {
        return false;
    }
    ck_cuda(cudaGetLastError(), "nvfp4_narrow_tc_strided");
    ++impl_->narrow_tc_launches;
    return true;
}

size_t Nvfp4LinearCtx::y_pad_cap_for_test(int slot) const noexcept {
    if (!impl_ || slot < 0 || slot >= kNumSlots) return 0;
    return impl_->slots[slot].y_pad_cap;
}

size_t Nvfp4LinearCtx::nv4_plan_count_for_test() const noexcept {
    return impl_ ? impl_->nv4_plans.size() : 0;
}

int Nvfp4LinearCtx::bf16_last_bench_tried_for_test() const noexcept {
    return impl_ ? impl_->last_bf16_bench_tried : 0;
}

size_t Nvfp4LinearCtx::bf16_plan_ws_bytes_for_test(int M, int N, int K) const noexcept {
    if (!impl_) return 0;
    const LtKey key{M, N, K, N};
    auto it = impl_->bf16_plans.find(key);
    return (it != impl_->bf16_plans.end() && it->second.ok) ? it->second.ws_bytes : 0;
}

bool Nvfp4LinearCtx::sm121_l2_prefill_active() const noexcept {
    return impl_ && sm121_l2_prefill_enabled(impl_->sm_count);
}

bool Nvfp4LinearCtx::sm121_pad16_active() const noexcept {
    return impl_ && sm121_l2_prefill_enabled(impl_->sm_count);
}

uint32_t* Nvfp4LinearCtx::slot_amax_u32(int slot) const noexcept {
    if (!impl_) return nullptr;
    const int s = (slot == 1) ? 1 : 0;
    return impl_->slots[s].d_amax_u32;
}

void Nvfp4LinearCtx::begin_pass(int pass, int device, bool use_vmm) {
    if (!impl_) impl_ = std::make_unique<Impl>();
    impl_->device = device;
    ck_cuda(cudaSetDevice(device), "cudaSetDevice");
    if (pass == 0) {
        impl_->reset();
        impl_->device = device;
        impl_->ensure_sm_count();
        impl_->arena_at = 0;
        impl_->static_alpha_at = 0;
    } else {
        impl_->ensure_lt_and_consts();
        const size_t need_arena = impl_->arena_at;
        const size_t need_sa = impl_->static_alpha_at;
        impl_->arena_at = 0;
        impl_->static_alpha_at = 0;
        impl_->h_static_alphas.clear();
        if (need_arena > 0) {
            if (use_vmm && impl_->arena_vmm.reserve_and_map(device, need_arena, /*reconstruct_from_host=*/false)) {
                impl_->d_arena = static_cast<uint8_t*>(impl_->arena_vmm.base_ptr());
                impl_->arena_cap = need_arena;
            } else {
                ck_cuda(cudaMalloc(&impl_->d_arena, need_arena), "d_arena");
                impl_->arena_cap = need_arena;
            }
        }
        if (need_sa > 0) {
            ck_cuda(cudaMalloc(&impl_->d_static_alphas, need_sa * sizeof(float)), "d_static_alphas");
            impl_->static_alpha_cap = need_sa;
            impl_->h_static_alphas.reserve(need_sa);
        }
        if (need_arena > 0) {
            impl_->init_upload_staging();
        }
    }
}

void Nvfp4LinearCtx::end_upload(void* stream) {
    if (!impl_) return;
    ck_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
    cudaStream_t st = as_stream(stream);
    if (!impl_->h_static_alphas.empty() && impl_->d_static_alphas != nullptr) {
        ck_cuda(cudaMemcpyAsync(impl_->d_static_alphas,
                                impl_->h_static_alphas.data(),
                                impl_->h_static_alphas.size() * sizeof(float),
                                cudaMemcpyHostToDevice, st),
                "static_alphas_h2d");
    }
    ck_cuda(cudaStreamSynchronize(st), "end_upload sync");
    impl_->h_static_alphas.clear();
    impl_->h_static_alphas.shrink_to_fit();
    impl_->free_upload_staging();
}

Nvfp4Matrix Nvfp4LinearCtx::reserve_or_upload_ggml(int pass, const void* host_ggml, int n_out, int n_in,
                                                   float w_scale, float in_scale, bool has_in_scale, void* stream) {
    const void* parts[1] = {host_ggml};
    const int rows[1] = {n_out};
    return reserve_or_upload_ggml_fused(pass, parts, rows, 1, n_in, w_scale, in_scale, has_in_scale, stream);
}

Nvfp4Matrix Nvfp4LinearCtx::reserve_or_upload_ggml_fused(int pass, const void* const* host_parts, const int* part_rows,
                                                         int n_parts, int n_in, float w_scale, float in_scale,
                                                         bool has_in_scale, void* stream) {
    if (!impl_ || n_parts <= 0 || n_in <= 0 || (n_in & 63) != 0) {
        throw std::invalid_argument("muse_nvfp4_dense: invalid ggml NVFP4 matrix geometry");
    }
    int n_out = 0;
    for (int p = 0; p < n_parts; ++p) n_out += part_rows[p];
    const int n_pad = pad128(n_out);
    const int ksp = k_sc_pad(n_in);
    const size_t fp4_bytes = align256(static_cast<size_t>(n_pad) * static_cast<size_t>(n_in >> 1));
    const size_t sf_bytes = align256(static_cast<size_t>(n_pad) * static_cast<size_t>(ksp));

    Nvfp4Matrix m{};
    m.n_out = n_out;
    m.n_out_pad128 = n_pad;
    m.n_in = n_in;
    m.k_sc_pad16 = ksp;
    m.w_scale = w_scale;
    m.in_scale = has_in_scale ? in_scale : 0.0f;
    m.has_in_scale = has_in_scale;

    if (pass == 0) {
        impl_->arena_at += fp4_bytes + sf_bytes;
        if (has_in_scale) impl_->static_alpha_at += 1;
        return m;
    }

    if (impl_->arena_at + fp4_bytes + sf_bytes > impl_->arena_cap) {
        throw std::runtime_error("muse_nvfp4_dense: arena overflow during ggml upload");
    }
    m.d_fp4 = impl_->d_arena + impl_->arena_at;
    impl_->arena_at += fp4_bytes;
    m.d_sf = impl_->d_arena + impl_->arena_at;
    impl_->arena_at += sf_bytes;

    cudaStream_t st = as_stream(stream);
    if (has_in_scale) {
        if (impl_->static_alpha_at >= impl_->static_alpha_cap) {
            throw std::runtime_error("muse_nvfp4_dense: static alpha table overflow");
        }
        m.d_static_alpha = impl_->d_static_alphas + impl_->static_alpha_at++;
        impl_->h_static_alphas.push_back(in_scale * w_scale);
    }

    const int bpr = n_in / 64;
    const size_t ggml_row_bytes = static_cast<size_t>(bpr) * 36u;

    int dst_row = 0;
    for (int p = 0; p < n_parts; ++p) {
        if (part_rows[p] <= 0) continue;
        if (!host_parts[p]) {
            throw std::invalid_argument("muse_nvfp4_dense: null host pointer in ggml upload");
        }
        const uint8_t* src_base = static_cast<const uint8_t*>(host_parts[p]);
        impl_->stage_rows_and_launch(
            src_base, 0, part_rows[p], ggml_row_bytes, st, "ggml_stage_h2d", "ggml_stage_sync",
            [&](const uint8_t* d_slot, int r0, int rc) {
                const size_t n_blk = static_cast<size_t>(rc) * static_cast<size_t>(bpr);
                const unsigned grid = static_cast<unsigned>((n_blk + 255u) / 256u);
                repack_ggml_nvfp4_to_cublaslt_kernel<<<grid, 256, 0, st>>>(
                    d_slot, m.d_fp4, m.d_sf, dst_row + r0, rc, bpr, ksp);
                ck_cuda(cudaGetLastError(), "repack_ggml_nvfp4_to_cublaslt");
            });
        dst_row += part_rows[p];
    }
    if (n_pad > n_out) {
        const size_t tail_blk = static_cast<size_t>(n_pad - n_out) * static_cast<size_t>(bpr);
        const unsigned grid = static_cast<unsigned>((tail_blk + 255u) / 256u);
        zero_nvfp4_tail_rows_kernel<<<grid, 256, 0, st>>>(m.d_fp4, m.d_sf, n_out, n_pad, bpr, ksp);
        ck_cuda(cudaGetLastError(), "zero_nvfp4_tail_rows");
    }
    return m;
}

Nvfp4Matrix Nvfp4LinearCtx::reserve_or_upload_ggml_paired(int pass, const void* host_a, const void* host_b,
                                                          int n_half, int pair_n, int n_in, float w_scale,
                                                          float in_scale, bool has_in_scale, void* stream) {
    if (!impl_ || n_half <= 0 || (n_half & 127) != 0 || pair_n <= 0 || (pair_n & 127) != 0 ||
        n_in <= 0 || (n_in & 63) != 0) {
        throw std::invalid_argument("muse_nvfp4_dense: invalid paired ggml NVFP4 matrix geometry");
    }
    const int n_out = 2 * n_half;
    const int n_pad = pad128(n_out);
    const int ksp = k_sc_pad(n_in);
    const size_t fp4_bytes = align256(static_cast<size_t>(n_pad) * static_cast<size_t>(n_in >> 1));
    const size_t sf_bytes = align256(static_cast<size_t>(n_pad) * static_cast<size_t>(ksp));

    Nvfp4Matrix m{};
    m.n_out = n_out;
    m.n_out_pad128 = n_pad;
    m.n_in = n_in;
    m.k_sc_pad16 = ksp;
    m.w_scale = w_scale;
    m.in_scale = has_in_scale ? in_scale : 0.0f;
    m.has_in_scale = has_in_scale;
    m.pair_n = pair_n;

    if (pass == 0) {
        impl_->arena_at += fp4_bytes + sf_bytes;
        if (has_in_scale) impl_->static_alpha_at += 1;
        return m;
    }

    if (impl_->arena_at + fp4_bytes + sf_bytes > impl_->arena_cap) {
        throw std::runtime_error("muse_nvfp4_dense: arena overflow during paired ggml upload");
    }
    if (!host_a || !host_b) {
        throw std::invalid_argument("muse_nvfp4_dense: null host pointer in paired ggml upload");
    }
    m.d_fp4 = impl_->d_arena + impl_->arena_at;
    impl_->arena_at += fp4_bytes;
    m.d_sf = impl_->d_arena + impl_->arena_at;
    impl_->arena_at += sf_bytes;

    cudaStream_t st = as_stream(stream);
    if (has_in_scale) {
        if (impl_->static_alpha_at >= impl_->static_alpha_cap) {
            throw std::runtime_error("muse_nvfp4_dense: static alpha table overflow");
        }
        m.d_static_alpha = impl_->d_static_alphas + impl_->static_alpha_at++;
        impl_->h_static_alphas.push_back(in_scale * w_scale);
    }

    const int bpr = n_in / 64;
    const size_t ggml_row_bytes = static_cast<size_t>(bpr) * 36u;
    const uint8_t* halves[2] = {static_cast<const uint8_t*>(host_a), static_cast<const uint8_t*>(host_b)};

    for (int half = 0; half < 2; ++half) {
        impl_->stage_rows_and_launch(
            halves[half], 0, n_half, ggml_row_bytes, st, "ggml_paired_stage_h2d", "ggml_paired_stage_sync",
            [&](const uint8_t* d_slot, int r0, int rc) {
                const size_t n_blk = static_cast<size_t>(rc) * static_cast<size_t>(bpr);
                const unsigned grid = static_cast<unsigned>((n_blk + 255u) / 256u);
                repack_ggml_nvfp4_to_cublaslt_paired_kernel<<<grid, 256, 0, st>>>(
                    d_slot, m.d_fp4, m.d_sf, r0, rc, n_half, pair_n, half, bpr, ksp);
                ck_cuda(cudaGetLastError(), "repack_ggml_nvfp4_paired");
            });
    }
    return m;
}

Nvfp4Matrix Nvfp4LinearCtx::reserve_or_upload_modelopt(int pass, const void* const* host_fp4_parts,
                                                       const void* const* host_sf_parts, const int* part_rows,
                                                       int n_parts, int n_in, float w_scale, void* stream) {
    if (!impl_ || n_parts <= 0 || n_in <= 0 || (n_in & 63) != 0) {
        throw std::invalid_argument("muse_nvfp4_dense: invalid modelopt NVFP4 matrix geometry");
    }
    int n_out = 0;
    for (int p = 0; p < n_parts; ++p) n_out += part_rows[p];
    const int n_pad = pad128(n_out);
    const int ksp = k_sc_pad(n_in);
    const size_t fp4_bytes = align256(static_cast<size_t>(n_pad) * static_cast<size_t>(n_in >> 1));
    const size_t sf_bytes = align256(static_cast<size_t>(n_pad) * static_cast<size_t>(ksp));

    Nvfp4Matrix m{};
    m.n_out = n_out;
    m.n_out_pad128 = n_pad;
    m.n_in = n_in;
    m.k_sc_pad16 = ksp;
    m.w_scale = w_scale;
    m.in_scale = 0.0f;
    m.has_in_scale = false;

    if (pass == 0) {
        impl_->arena_at += fp4_bytes + sf_bytes;
        return m;
    }
    if (impl_->arena_at + fp4_bytes + sf_bytes > impl_->arena_cap) {
        throw std::runtime_error("muse_nvfp4_dense: arena overflow during modelopt upload");
    }
    m.d_fp4 = impl_->d_arena + impl_->arena_at;
    impl_->arena_at += fp4_bytes;
    m.d_sf = impl_->d_arena + impl_->arena_at;
    impl_->arena_at += sf_bytes;

    cudaStream_t st = as_stream(stream);
    const size_t fp4_row_b = static_cast<size_t>(n_in >> 1);
    const int bpr = n_in / 64;
    const size_t sf_row_b = static_cast<size_t>(bpr) * 4u;

    int dst_row = 0;
    for (int p = 0; p < n_parts; ++p) {
        if (part_rows[p] <= 0) continue;
        if (!host_fp4_parts[p] || !host_sf_parts[p]) {
            throw std::invalid_argument("muse_nvfp4_dense: null host pointer in modelopt upload");
        }
        const size_t part_fp4_b = static_cast<size_t>(part_rows[p]) * fp4_row_b;
        impl_->stage_bytes_h2d(static_cast<const uint8_t*>(host_fp4_parts[p]),
                               m.d_fp4 + static_cast<size_t>(dst_row) * fp4_row_b,
                               part_fp4_b, st, "modelopt_fp4_h2d");

        const uint8_t* sf_base = static_cast<const uint8_t*>(host_sf_parts[p]);
        impl_->stage_rows_and_launch(
            sf_base, 0, part_rows[p], sf_row_b, st, "modelopt_sf_h2d", "modelopt_sf_sync",
            [&](const uint8_t* d_slot, int r0, int rc) {
                const size_t n_blk = static_cast<size_t>(rc) * static_cast<size_t>(bpr);
                const unsigned grid = static_cast<unsigned>((n_blk + 255u) / 256u);
                swizzle_sf_linear_to_128x4_kernel<<<grid, 256, 0, st>>>(
                    d_slot, m.d_sf, dst_row + r0, rc, bpr, ksp);
                ck_cuda(cudaGetLastError(), "swizzle_sf_linear_to_128x4");
            });
        dst_row += part_rows[p];
    }
    if (n_pad > n_out) {
        const size_t tail_blk = static_cast<size_t>(n_pad - n_out) * static_cast<size_t>(bpr);
        const unsigned grid = static_cast<unsigned>((tail_blk + 255u) / 256u);
        zero_nvfp4_tail_rows_kernel<<<grid, 256, 0, st>>>(m.d_fp4, m.d_sf, n_out, n_pad, bpr, ksp);
        ck_cuda(cudaGetLastError(), "zero_nvfp4_tail_rows_mo");
    }
    return m;
}

void Nvfp4LinearCtx::prewarm(int max_m, int max_k, int max_n_pad128, const int* nk_pairs, int n_shapes,
                             const int* m_buckets, int n_m_buckets, void* stream, bool with_bf16, int n_slots,
                             bool allow_bench) {
    if (!impl_) return;
    if (impl_->upload_pending()) {
        throw std::logic_error("Nvfp4LinearCtx::prewarm called before end_upload");
    }
    ck_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
    impl_->ensure_sm_count();
    const int ns = std::clamp(n_slots, 1, kNumSlots);
    impl_->active_slots = std::max(impl_->active_slots, ns);
    for (int s = 0; s < impl_->active_slots; ++s) {
        impl_->ensure_slot_scratch(s, std::max(max_m, 16), max_k, max_n_pad128, with_bf16);
    }

    const bool use_sm120 = sm120_plan_enabled(impl_->sm_count);
    const bool use_sm121_pad = !use_sm120 && sm121_l2_prefill_enabled(impl_->sm_count);
    const int pad_cap = single_pass_pad_cap(impl_->sm_count);
    if (use_sm120) {
        // Pre-allocate workspace for all active slots so Stream-K/Split-K never allocates inside CUDA Graph capture.
        impl_->ensure_all_active_slots_ws(kMaxLtWorkspaceBytes);
    }

    // Lazily initialize empirical benchmark resources ONLY on the first nv4_plans cache miss.
    // Steady-state hot-path calls (e.g. DFlash2Drafter::draft_slots() / context_async() when all
    // shapes already hit nv4_plans) perform zero stream/event creation, zero memset, and zero sync.
    struct BenchScope {
        Impl* impl = nullptr;
        cudaStream_t caller_st = nullptr;
        bool may_bench = false;
        bool initialized = false;
        bool ready = false;
        cudaStream_t st = nullptr;
        cudaEvent_t ev0 = nullptr;
        cudaEvent_t ev1 = nullptr;

        bool ensure_ready() {
            if (initialized) return ready;
            initialized = true;
            if (!may_bench || !impl || impl->d_arena == nullptr) return false;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(caller_st, &cap_st) != cudaSuccess ||
                cap_st != cudaStreamCaptureStatusNone) {
                (void) cudaGetLastError();
                return false;
            }
            // Drain caller stream BEFORE touching slots[0] scratch from non-blocking bench stream
            // so concurrent work on caller_st never races with benchmark memset/matmul.
            if (cudaStreamSynchronize(caller_st) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreate(&ev0) == cudaSuccess &&
                cudaEventCreate(&ev1) == cudaSuccess) {
                impl->bench_st = st;
                impl->bench_ev0 = ev0;
                impl->bench_ev1 = ev1;
                if (impl->slots[0].d_x_fp4 && impl->slots[0].x_fp4_cap > 0) {
                    (void) cudaMemsetAsync(impl->slots[0].d_x_fp4, 0, impl->slots[0].x_fp4_cap, st);
                }
                if (impl->slots[0].d_x_sf && impl->slots[0].x_sf_cap > 0) {
                    // 0x38 = 1.0 in UE4M3 so benchmark inputs are finite non-NaN scales.
                    (void) cudaMemsetAsync(impl->slots[0].d_x_sf, 0x38, impl->slots[0].x_sf_cap, st);
                }
                ready = true;
                return true;
            }
            (void) cudaGetLastError();
            if (st) { (void) cudaStreamDestroy(st); st = nullptr; }
            if (ev1) { (void) cudaEventDestroy(ev1); ev1 = nullptr; }
            if (ev0) { (void) cudaEventDestroy(ev0); ev0 = nullptr; }
            return false;
        }

        ~BenchScope() {
            if (st) {
                (void) cudaStreamSynchronize(st);
                (void) cudaStreamDestroy(st);
            }
            if (ev1) (void) cudaEventDestroy(ev1);
            if (ev0) (void) cudaEventDestroy(ev0);
            if (impl) {
                if (impl->d_bench_y) {
                    (void) cudaFree(impl->d_bench_y);
                    impl->d_bench_y = nullptr;
                    impl->bench_y_cap = 0;
                }
                impl->bench_st = nullptr;
                impl->bench_ev0 = nullptr;
                impl->bench_ev1 = nullptr;
            }
        }
    };

    size_t need_ypad = align256(impl_->base_ypad_bytes(max_m, max_n_pad128, impl_->sm_count));
    for (int s = 0; s < impl_->active_slots; ++s) {
        need_ypad = std::max(need_ypad, impl_->slots[s].y_pad_cap);
    }
    {
        BenchScope bs{impl_.get(), as_stream(stream), use_sm120 && allow_bench};

        auto fetch_plan = [&](int mg, int n_cur, int k_in, int ldc) -> const LtPlan& {
            const LtKey key{mg, n_cur, k_in, ldc};
            auto it = impl_->nv4_plans.find(key);
            if (it != impl_->nv4_plans.end()) return it->second;
            const bool bench_now = bs.ensure_ready();
            return impl_->get_or_build_nv4_plan(mg, n_cur, k_in, ldc, 0, bench_now);
        };

        auto prewarm_one = [&](int mg, int m_cur, int n_cur, int k_in, int y_ldc) {
            const bool can_direct = (m_cur == mg) && ((y_ldc & 3) == 0);
            if (can_direct) {
                const LtPlan& pl = fetch_plan(mg, n_cur, k_in, y_ldc);
                if (pl.ok) return;
            }
            int n_gemm = n_cur;
            const LtPlan* pl = &fetch_plan(mg, n_gemm, k_in, n_gemm);
            if (!pl->ok && pad128(n_cur) != n_cur) {
                n_gemm = pad128(n_cur);
                pl = &fetch_plan(mg, n_gemm, k_in, n_gemm);
            }
            if (pl->ok) {
                need_ypad = std::max(need_ypad,
                                     align256(static_cast<size_t>(mg) * static_cast<size_t>(n_gemm) * sizeof(float)));
            }
        };

        const int strip_thresh_n = use_sm120 ? 16384 : 8192;
        auto prewarm_slice = [&](int m_cur, int n_out, int k_in) {
            const int mg = pad16(m_cur);
            const bool ypad_strip =
                (use_sm120 || use_sm121_pad) && (m_cur != mg) && (n_out > kStripN) &&
                (static_cast<size_t>(mg) * static_cast<size_t>(pad128(n_out)) * sizeof(float) > need_ypad);
            if ((mg >= 1024 && n_out > strip_thresh_n) || ypad_strip) {
                const int full_strip = std::min(kStripN, n_out);
                prewarm_one(mg, m_cur, full_strip, k_in, n_out);
                const int rem = n_out % kStripN;
                if (rem > 0) prewarm_one(mg, m_cur, rem, k_in, n_out);
            } else {
                prewarm_one(mg, m_cur, n_out, k_in, n_out);
            }
        };

        // Fixpoint pass: if need_ypad grows during prewarm, shapes that initially took ypad_strip may fit
        // full-width in the grown sl.y_pad_cap at runtime; re-visiting guarantees 0 Graph capture cache misses.
        const int sm121_mg_hi = std::min(256, pad16(std::max(max_m, 16)));
        size_t prev_ypad = 0;
        do {
            prev_ypad = need_ypad;
            for (int si = 0; si < n_shapes; ++si) {
                const int n_out = nk_pairs[2 * si + 0];
                const int k_in = nk_pairs[2 * si + 1];
                for (int mi = 0; mi < n_m_buckets; ++mi) {
                    if (m_buckets[mi] <= 0) continue;
                    for_each_m_slice(
                        m_buckets[mi], use_sm120,
                        [&](int, int m_cur) { prewarm_slice(m_cur, n_out, k_in); },
                        pad_cap);
                }
                if (use_sm121_pad) {
                    for (int mg = 16; mg <= sm121_mg_hi; mg += 16) {
                        prewarm_slice(mg, n_out, k_in);
                        prewarm_slice(mg - 1, n_out, k_in);
                    }
                }
            }
        } while ((use_sm120 || use_sm121_pad) && need_ypad > prev_ypad);
    }

    for (int s = 0; s < impl_->active_slots; ++s) {
        impl_->ensure_slot_ypad(s, need_ypad);
    }
    impl_->ensure_all_active_slots_ws(impl_->max_plan_ws_bytes);
}

void Nvfp4LinearCtx::prewarm_sm121_prefill(int max_m, int n_embd, int q_dim, int qkvg_n, int n_ff, int pair_n,
                                           const int* decode_m_buckets, int n_decode_m, void* stream,
                                           bool need_dyn_gu_bf16) {
    if (!impl_) return;
    if (impl_->upload_pending()) {
        throw std::logic_error("Nvfp4LinearCtx::prewarm_sm121_prefill called before end_upload");
    }
    ck_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
    impl_->ensure_sm_count();
    if (!sm121_l2_prefill_enabled(impl_->sm_count)) return;
    if (max_m <= 0 || n_embd <= 0 || n_ff <= 0 || pair_n <= 0) return;

    const bool prefill_ready = (q_dim > 0 && qkvg_n > 0);
    constexpr int kL2TileM = 2048;
    const int m_tile = std::min(std::max(max_m, 16), kL2TileM);
    const int max_k = std::max({n_embd, q_dim, n_ff});
    const int max_n_pad = std::max({pad128(qkvg_n), pad128(n_embd), pad128(2 * n_ff)});
    for (int s = 0; s < impl_->active_slots; ++s) {
        impl_->ensure_slot_scratch(s, std::max(max_m, 16), max_k, max_n_pad, /*with_bf16=*/false);
        if (prefill_ready) {
            impl_->ensure_slot_sm121_scratch(s, m_tile, n_embd, pair_n, need_dyn_gu_bf16);
        }
    }
    impl_->ensure_all_active_slots_ws(kMaxLtWorkspaceBytes);

    struct Sm121BenchScope {
        Impl* impl = nullptr;
        cudaStream_t caller_st = nullptr;
        bool initialized = false;
        bool ready = false;
        cudaStream_t st = nullptr;
        cudaEvent_t ev0 = nullptr;
        cudaEvent_t ev1 = nullptr;

        bool ensure_ready() {
            if (initialized) return ready;
            initialized = true;
            if (!impl || impl->d_arena == nullptr) return false;
            cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
            if (cudaStreamIsCapturing(caller_st, &cap_st) != cudaSuccess ||
                cap_st != cudaStreamCaptureStatusNone) {
                (void) cudaGetLastError();
                return false;
            }
            if (cudaStreamSynchronize(caller_st) != cudaSuccess) {
                (void) cudaGetLastError();
                return false;
            }
            if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                cudaEventCreate(&ev0) == cudaSuccess &&
                cudaEventCreate(&ev1) == cudaSuccess) {
                impl->bench_st = st;
                impl->bench_ev0 = ev0;
                impl->bench_ev1 = ev1;
                if (impl->slots[0].d_x_fp4 && impl->slots[0].x_fp4_cap > 0) {
                    (void) cudaMemsetAsync(impl->slots[0].d_x_fp4, 0, impl->slots[0].x_fp4_cap, st);
                }
                if (impl->slots[0].d_x_sf && impl->slots[0].x_sf_cap > 0) {
                    (void) cudaMemsetAsync(impl->slots[0].d_x_sf, 0x38, impl->slots[0].x_sf_cap, st);
                }
                ready = true;
                return true;
            }
            (void) cudaGetLastError();
            if (st) { (void) cudaStreamDestroy(st); st = nullptr; }
            if (ev1) { (void) cudaEventDestroy(ev1); ev1 = nullptr; }
            if (ev0) { (void) cudaEventDestroy(ev0); ev0 = nullptr; }
            return false;
        }

        ~Sm121BenchScope() {
            if (st) {
                (void) cudaStreamSynchronize(st);
                (void) cudaStreamDestroy(st);
            }
            if (ev1) (void) cudaEventDestroy(ev1);
            if (ev0) (void) cudaEventDestroy(ev0);
            if (impl) {
                if (impl->d_bench_y) {
                    (void) cudaFree(impl->d_bench_y);
                    impl->d_bench_y = nullptr;
                    impl->bench_y_cap = 0;
                }
                impl->bench_st = nullptr;
                impl->bench_ev0 = nullptr;
                impl->bench_ev1 = nullptr;
            }
        }
    };

    size_t need_ypad = align256(impl_->base_ypad_bytes(max_m, max_n_pad, impl_->sm_count));
    for (int s = 0; s < impl_->active_slots; ++s) {
        need_ypad = std::max(need_ypad, impl_->slots[s].y_pad_cap);
    }
    const int pad_cap = single_pass_pad_cap(impl_->sm_count);
    {
        Sm121BenchScope bs{impl_.get(), as_stream(stream)};

        auto fetch_bf16_plan = [&](int mg, int n_cur, int k_in, int ldc) -> const LtPlan& {
            const LtKey key{mg, n_cur, k_in, ldc, true};
            auto it = impl_->nv4_plans.find(key);
            if (it != impl_->nv4_plans.end()) return it->second;
            const bool bench_now = bs.ensure_ready();
            return impl_->get_or_build_nv4_plan(mg, n_cur, k_in, ldc, 0, bench_now, /*out_bf16=*/true);
        };

        auto prewarm_bf16 = [&](int mg, int m_cur, int n_cur, int k_in, int y_ldc) {
            const bool can_direct = (m_cur == mg) && ((y_ldc & 7) == 0);
            if (can_direct) {
                const LtPlan& pl = fetch_bf16_plan(mg, n_cur, k_in, y_ldc);
                if (pl.ok) return;
            }
            int n_gemm = n_cur;
            const LtPlan* pl = &fetch_bf16_plan(mg, n_gemm, k_in, n_gemm);
            if (!pl->ok && pad128(n_cur) != n_cur) {
                n_gemm = pad128(n_cur);
                pl = &fetch_bf16_plan(mg, n_gemm, k_in, n_gemm);
            }
            if (pl->ok) {
                need_ypad = std::max(
                    need_ypad, align256(static_cast<size_t>(mg) * static_cast<size_t>(n_gemm) * sizeof(__nv_bfloat16)));
            }
        };

        auto prewarm_bf16_slice = [&](int m_cur, int n_out, int k_in) {
            const int mg = pad16(m_cur);
            const bool ypad_strip =
                (m_cur != mg) && (n_out > kStripN) &&
                (static_cast<size_t>(mg) * static_cast<size_t>(pad128(n_out)) * sizeof(__nv_bfloat16) > need_ypad);
            if ((mg >= 1024 && n_out > 16384) || ypad_strip) {
                const int full_strip = std::min(kStripN, n_out);
                prewarm_bf16(mg, m_cur, full_strip, k_in, n_out);
                const int rem = n_out % kStripN;
                if (rem > 0) prewarm_bf16(mg, m_cur, rem, k_in, n_out);
            } else {
                prewarm_bf16(mg, m_cur, n_out, k_in, n_out);
            }
        };

        // 1. Decode paired w_gate_up (2*n_ff, n_embd) BF16 plans across decode_m_buckets (<= 512, Graph safe)
        //    plus all multiples of 16 up to min(256, pad16(max_m)) for both direct and padded ypad paths.
        const int mg_hi = std::min(256, pad16(std::max(max_m, 16)));
        size_t prev_ypad = 0;
        do {
            prev_ypad = need_ypad;
            if (decode_m_buckets != nullptr && n_decode_m > 0) {
                for (int mi = 0; mi < n_decode_m; ++mi) {
                    const int m_b = decode_m_buckets[mi];
                    if (m_b <= 0 || m_b > 512) continue;
                    for_each_m_slice(
                        m_b, /*sm120_plan=*/false,
                        [&](int, int m_cur) { prewarm_bf16_slice(m_cur, 2 * n_ff, n_embd); },
                        pad_cap);
                }
            }
            for (int mg = 16; mg <= mg_hi; mg += 16) {
                prewarm_bf16_slice(mg, 2 * n_ff, n_embd);
                prewarm_bf16_slice(mg - 1, 2 * n_ff, n_embd);
            }
        } while (need_ypad > prev_ypad);

        if (prefill_ready) {
            // 2. Prefill qkvg (qkvg_n, n_embd) & wo (n_embd, q_dim) at M = min(max_m, 4096) and 2048 (unstriped).
            const int pf_ms[2] = {pad16(std::min(max_m, 4096)), pad16(std::min(max_m, 2048))};
            for (int i = 0; i < 2; ++i) {
                const int mp = pf_ms[i];
                if (mp <= 0 || (i == 1 && mp == pf_ms[0])) continue;
                prewarm_bf16(mp, mp, qkvg_n, n_embd, qkvg_n);
                prewarm_bf16(mp, mp, n_embd, q_dim, n_embd);
            }

            // 3. Prefill gate_up pair (2*pair_n, n_embd) + remainder pair (if n_ff % pair_n != 0) & ffn_down at m_tile.
            const int mp_tile = pad16(m_tile);
            prewarm_bf16(mp_tile, mp_tile, 2 * pair_n, n_embd, 2 * pair_n);
            const int rem_ff = n_ff % pair_n;
            if (rem_ff > 0) {
                prewarm_bf16(mp_tile, mp_tile, 2 * rem_ff, n_embd, 2 * rem_ff);
            }
            prewarm_bf16(mp_tile, mp_tile, n_embd, n_ff, n_embd);
        }
    }

    for (int s = 0; s < impl_->active_slots; ++s) {
        impl_->ensure_slot_ypad(s, need_ypad);
    }
    impl_->ensure_all_active_slots_ws(impl_->max_plan_ws_bytes);
}

void Nvfp4LinearCtx::ensure_bf16_plan(int M, int N, int K, void* stream, bool allow_bench) {
    if (!impl_ || M <= 0 || N <= 0 || K <= 0) return;
    ck_cuda(cudaSetDevice(impl_->device), "cudaSetDevice");
    impl_->ensure_sm_count();
    for (int s = 0; s < kNumSlots; ++s) {
        if (impl_->slots[s].d_x_bf16) {
            const size_t need = align256(static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__nv_bfloat16));
            if (need > impl_->slots[s].x_bf16_cap) {
                (void) cudaFree(impl_->slots[s].d_x_bf16);
                ck_cuda(cudaMalloc(&impl_->slots[s].d_x_bf16, need), "d_x_bf16_grow");
                impl_->slots[s].x_bf16_cap = need;
            }
        }
    }
    const LtKey key{M, N, K, N};
    if (impl_->bf16_plans.find(key) != impl_->bf16_plans.end()) return;

    const bool use_sm120 = sm120_plan_enabled(impl_->sm_count);
    if (use_sm120) {
        impl_->ensure_all_active_slots_ws(kMaxLtWorkspaceBytes);
    }
    if (use_sm120 && allow_bench && impl_->slots[0].d_x_bf16 != nullptr) {
        cudaStream_t caller_st = as_stream(stream);
        cudaStreamCaptureStatus cap_st = cudaStreamCaptureStatusNone;
        const bool can_bench =
            cudaStreamIsCapturing(caller_st, &cap_st) == cudaSuccess &&
            cap_st == cudaStreamCaptureStatusNone &&
            cudaStreamSynchronize(caller_st) == cudaSuccess;
        if (can_bench) {
            struct Bf16BenchScope {
                Impl* impl = nullptr;
                cudaStream_t st = nullptr;
                cudaEvent_t ev0 = nullptr;
                cudaEvent_t ev1 = nullptr;
                bool ready = false;
                Bf16BenchScope(Impl* im, int M_in, int N_in, int K_in) : impl(im) {
                    if (cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking) == cudaSuccess &&
                        cudaEventCreate(&ev0) == cudaSuccess &&
                        cudaEventCreate(&ev1) == cudaSuccess) {
                        impl->bench_st = st;
                        impl->bench_ev0 = ev0;
                        impl->bench_ev1 = ev1;
                        if (impl->slots[0].d_x_bf16 && impl->slots[0].x_bf16_cap > 0) {
                            const size_t a_need = align256(static_cast<size_t>(N_in) * static_cast<size_t>(K_in) *
                                                           sizeof(__nv_bfloat16));
                            const size_t b_need = align256(static_cast<size_t>(M_in) * static_cast<size_t>(K_in) *
                                                           sizeof(__nv_bfloat16));
                            const size_t clr = std::min(impl->slots[0].x_bf16_cap, a_need + b_need);
                            (void) cudaMemsetAsync(impl->slots[0].d_x_bf16, 0, clr, st);
                        }
                        ready = true;
                    } else {
                        (void) cudaGetLastError();
                        if (st) { (void) cudaStreamDestroy(st); st = nullptr; }
                        if (ev1) { (void) cudaEventDestroy(ev1); ev1 = nullptr; }
                        if (ev0) { (void) cudaEventDestroy(ev0); ev0 = nullptr; }
                    }
                }
                ~Bf16BenchScope() {
                    if (st) {
                        (void) cudaStreamSynchronize(st);
                        (void) cudaStreamDestroy(st);
                    }
                    if (ev1) (void) cudaEventDestroy(ev1);
                    if (ev0) (void) cudaEventDestroy(ev0);
                    if (impl) {
                        if (impl->d_bench_y) {
                            (void) cudaFree(impl->d_bench_y);
                            impl->d_bench_y = nullptr;
                            impl->bench_y_cap = 0;
                        }
                        impl->bench_st = nullptr;
                        impl->bench_ev0 = nullptr;
                        impl->bench_ev1 = nullptr;
                    }
                }
            } bbs(impl_.get(), M, N, K);
            (void) impl_->get_or_build_bf16_plan(M, N, K, 0, bbs.ready);
            return;
        }
        (void) cudaGetLastError();
    }
    (void) impl_->get_or_build_bf16_plan(M, N, K, 0, /*allow_bench=*/false);
}

void Nvfp4LinearCtx::matmul(const Nvfp4Matrix& w, const float* d_x, float* d_y, int M, void* stream,
                            int slot, bool force_gemv_m1) {
    if (!impl_) return;
    if (impl_->upload_pending()) {
        throw std::logic_error("Nvfp4LinearCtx::matmul called before end_upload");
    }
    if (!w.valid() || M <= 0) return;
    const int s = (slot == 1) ? 1 : 0;
    cudaStream_t st = as_stream(stream);
    impl_->ensure_sm_count();

    // On 188-SM sm_120, cuBLASLt m_gemm=16 Stream-K beats gemv_256t_m1_swizzled_kernel by ~27% at M=1;
    // keep force_gemv_m1 (HEAD_F32) and 48-SM GB10 / rollback on the exact W4A32 GEMV kernel.
    const bool use_m1_gemv = (M == 1 && !sm120_plan_enabled(impl_->sm_count));
    if (use_m1_gemv || (force_gemv_m1 && M <= 16)) {
        constexpr int kNT = 256;
        constexpr int kRPW = 2;
        constexpr int kRowsPerBlk = (kNT / 32) * kRPW;
        const dim3 grid(static_cast<unsigned>((w.n_out + kRowsPerBlk - 1) / kRowsPerBlk),
                        static_cast<unsigned>(M));
        gemv_256t_m1_swizzled_kernel<kNT, kRPW><<<grid, kNT, 0, st>>>(
            w.d_fp4, w.d_sf, d_x, d_y, w.n_out, w.n_in, w.k_sc_pad16, w.w_scale);
        ck_cuda(cudaGetLastError(), "gemv_256t_m1_swizzled");
        return;
    }

    ScratchSlot& sl = impl_->slots[s];
    const int gpr64 = w.n_in / 64;

    auto run_slice = [&](int m0, int m_cur) {
        const float* x_src = d_x + static_cast<size_t>(m0) * static_cast<size_t>(w.n_in);
        float* y_dst = d_y + static_cast<size_t>(m0) * static_cast<size_t>(w.n_out);
        const int mg = pad16(m_cur);
        const int mp128 = pad128(m_cur);
        const size_t need_fp4 = static_cast<size_t>(mg) * static_cast<size_t>(w.n_in >> 1);
        const size_t need_sf = static_cast<size_t>(mp128) * static_cast<size_t>(w.k_sc_pad16);
        if (!impl_->lt || !impl_->d_consts || !sl.lt_desc_nv4 || !sl.d_x_fp4 || need_fp4 > sl.x_fp4_cap ||
            !sl.d_x_sf || need_sf > sl.x_sf_cap) {
            throw std::runtime_error("muse_nvfp4_dense: matmul scratch uninitialized or too small (need fp4=" +
                                     std::to_string(need_fp4) + " B cap=" + std::to_string(sl.x_fp4_cap) +
                                     " B, sf=" + std::to_string(need_sf) + " B cap=" + std::to_string(sl.x_sf_cap) +
                                     " B); prewarm() missing?");
        }
        const size_t total_g = static_cast<size_t>(mp128) * static_cast<size_t>(gpr64);
        const unsigned q_grid = static_cast<unsigned>((total_g + 15u) / 16u);

        const float* d_alpha_ptr = nullptr;
        if (w.has_in_scale && w.d_static_alpha) {
            quant_f32_to_nvfp4_swizzled_kernel<false><<<q_grid, 256, 0, st>>>(
                x_src, sl.d_x_fp4, sl.d_x_sf, m_cur, mg, mp128, gpr64, w.k_sc_pad16, w.in_scale, nullptr);
            ck_cuda(cudaGetLastError(), "quant_nvfp4_static");
            d_alpha_ptr = w.d_static_alpha;
        } else {
            if (!sl.d_dyn_gx || !sl.d_dyn_alpha || !sl.d_amax_u32) {
                throw std::runtime_error(
                    "muse_nvfp4_dense: matmul dynamic scale scratch uninitialized; prewarm() missing?");
            }
            const size_t n_elems = static_cast<size_t>(m_cur) * static_cast<size_t>(w.n_in);
            const size_t n_f4 = n_elems >> 2;
            if (n_elems <= 65536u) {
                amax_single_block_to_gx_alpha_kernel<<<1, 256, 0, st>>>(
                    x_src, n_f4, sl.d_dyn_gx, sl.d_dyn_alpha, w.w_scale);
                ck_cuda(cudaGetLastError(), "amax_single_block");
            } else {
                const unsigned a_grid = static_cast<unsigned>(std::min<size_t>(256u, (n_f4 + 255u) / 256u));
                amax_reduce_u32_kernel<<<a_grid, 256, 0, st>>>(x_src, n_f4, sl.d_amax_u32);
                ck_cuda(cudaGetLastError(), "amax_reduce_u32");
                finalize_gx_alpha_kernel<<<1, 32, 0, st>>>(sl.d_amax_u32, sl.d_dyn_gx, sl.d_dyn_alpha, w.w_scale);
                ck_cuda(cudaGetLastError(), "finalize_gx_alpha");
            }
            quant_f32_to_nvfp4_swizzled_kernel<true><<<q_grid, 256, 0, st>>>(
                x_src, sl.d_x_fp4, sl.d_x_sf, m_cur, mg, mp128, gpr64, w.k_sc_pad16, 0.0f, sl.d_dyn_gx);
            ck_cuda(cudaGetLastError(), "quant_nvfp4_dyn");
            d_alpha_ptr = sl.d_dyn_alpha;
        }
        impl_->exec_quantized_matmul(w, d_alpha_ptr, y_dst, m_cur, mg, s, st);
    };

    for_each_m_slice(M, sm120_plan_enabled(impl_->sm_count), run_slice, single_pass_pad_cap(impl_->sm_count));
}

void Nvfp4LinearCtx::swiglu_down(const Nvfp4Matrix& w_down, const float* d_gate_up, float* d_y, float* d_h_m1,
                                 int M, int n_ff, void* stream, int slot) {
    if (!impl_) return;
    if (impl_->upload_pending()) {
        throw std::logic_error("Nvfp4LinearCtx::swiglu_down called before end_upload");
    }
    if (!w_down.valid() || M <= 0 || n_ff != w_down.n_in) return;
    const int s = (slot == 1) ? 1 : 0;
    ScratchSlot& sl = impl_->slots[s];
    cudaStream_t st = as_stream(stream);
    impl_->ensure_sm_count();

    if (M == 1 && !sm120_plan_enabled(impl_->sm_count)) {
        float* h_buf = d_h_m1 ? d_h_m1 : sl.d_y_pad;
        if (!h_buf || (!d_h_m1 && static_cast<size_t>(n_ff) * sizeof(float) > sl.y_pad_cap)) {
            throw std::runtime_error("muse_nvfp4_dense: swiglu_down M=1 scratch uninitialized or too small");
        }
        const int n_ff_f4 = n_ff >> 2;
        const unsigned grid = static_cast<unsigned>((n_ff_f4 + 255) / 256);
        swiglu_gate_up_m1_f32_kernel<<<grid, 256, 0, st>>>(d_gate_up, h_buf, n_ff_f4);
        ck_cuda(cudaGetLastError(), "swiglu_gate_up_m1_f32");
        matmul(w_down, h_buf, d_y, 1, stream, slot, false);
        return;
    }

    const int gpr64 = n_ff / 64;
    const int n_ff_f4 = n_ff >> 2;

    auto run_slice = [&](int m0, int m_cur) {
        const float* gu_src = d_gate_up + static_cast<size_t>(m0) * static_cast<size_t>(2 * n_ff);
        float* y_dst = d_y + static_cast<size_t>(m0) * static_cast<size_t>(w_down.n_out);
        const int mg = pad16(m_cur);
        const int mp128 = pad128(m_cur);
        const size_t need_fp4 = static_cast<size_t>(mg) * static_cast<size_t>(n_ff >> 1);
        const size_t need_sf = static_cast<size_t>(mp128) * static_cast<size_t>(w_down.k_sc_pad16);
        if (!impl_->lt || !impl_->d_consts || !sl.lt_desc_nv4 || !sl.d_x_fp4 || need_fp4 > sl.x_fp4_cap ||
            !sl.d_x_sf || need_sf > sl.x_sf_cap) {
            throw std::runtime_error("muse_nvfp4_dense: swiglu_down scratch uninitialized or too small (need fp4=" +
                                     std::to_string(need_fp4) + " B cap=" + std::to_string(sl.x_fp4_cap) +
                                     " B, sf=" + std::to_string(need_sf) + " B cap=" + std::to_string(sl.x_sf_cap) +
                                     " B); prewarm() missing?");
        }
        const size_t total_g = static_cast<size_t>(mp128) * static_cast<size_t>(gpr64);
        const unsigned q_grid = static_cast<unsigned>((total_g + 15u) / 16u);

        const float* d_alpha_ptr = nullptr;
        if (w_down.has_in_scale && w_down.d_static_alpha) {
            swiglu_gate_up_to_nvfp4_kernel<false><<<q_grid, 256, 0, st>>>(
                gu_src, sl.d_x_fp4, sl.d_x_sf, m_cur, mg, mp128, gpr64, w_down.k_sc_pad16, w_down.in_scale, nullptr);
            ck_cuda(cudaGetLastError(), "swiglu_nvfp4_static");
            d_alpha_ptr = w_down.d_static_alpha;
        } else {
            if (!sl.d_dyn_gx || !sl.d_dyn_alpha || !sl.d_amax_u32) {
                throw std::runtime_error(
                    "muse_nvfp4_dense: swiglu_down dynamic scale scratch uninitialized; prewarm() missing?");
            }
            const size_t total_f4 = static_cast<size_t>(m_cur) * static_cast<size_t>(n_ff_f4);
            const unsigned a_grid = static_cast<unsigned>(std::min<size_t>(256u, (total_f4 + 255u) / 256u));
            swiglu_amax_reduce_u32_kernel<<<a_grid, 256, 0, st>>>(gu_src, m_cur, n_ff_f4, sl.d_amax_u32);
            ck_cuda(cudaGetLastError(), "swiglu_amax_reduce_u32");
            finalize_gx_alpha_kernel<<<1, 32, 0, st>>>(sl.d_amax_u32, sl.d_dyn_gx, sl.d_dyn_alpha, w_down.w_scale);
            ck_cuda(cudaGetLastError(), "swiglu_finalize_gx_alpha");
            swiglu_gate_up_to_nvfp4_kernel<true><<<q_grid, 256, 0, st>>>(
                gu_src, sl.d_x_fp4, sl.d_x_sf, m_cur, mg, mp128, gpr64, w_down.k_sc_pad16, 0.0f, sl.d_dyn_gx);
            ck_cuda(cudaGetLastError(), "swiglu_nvfp4_dyn");
            d_alpha_ptr = sl.d_dyn_alpha;
        }
        impl_->exec_quantized_matmul(w_down, d_alpha_ptr, y_dst, m_cur, mg, s, st);
    };

    for_each_m_slice(M, sm120_plan_enabled(impl_->sm_count), run_slice, single_pass_pad_cap(impl_->sm_count));
}

void Nvfp4LinearCtx::matmul_from_bf16(const Nvfp4Matrix& w, const void* d_x_bf16, bool amax_already_in_slot,
                                      void* d_y, bool y_is_bf16, int M, void* stream, int slot) {
    if (!impl_) return;
    if (impl_->upload_pending()) {
        throw std::logic_error("Nvfp4LinearCtx::matmul_from_bf16 called before end_upload");
    }
    if (!w.valid() || !d_x_bf16 || !d_y || M <= 0) return;
    const int s = (slot == 1) ? 1 : 0;
    ScratchSlot& sl = impl_->slots[s];
    cudaStream_t st = as_stream(stream);
    impl_->ensure_sm_count();

    const bool use_static = w.has_in_scale && w.d_static_alpha != nullptr;
    const float* d_alpha_ptr = use_static ? w.d_static_alpha : sl.d_dyn_alpha;
    if (!impl_->lt || !impl_->d_consts || !sl.lt_desc_nv4 || !sl.d_x_fp4 || !sl.d_x_sf) {
        throw std::runtime_error("muse_nvfp4_dense: matmul_from_bf16 scratch uninitialized; prewarm() missing?");
    }
    if (!use_static && (!sl.d_dyn_gx || !sl.d_dyn_alpha || !sl.d_amax_u32)) {
        throw std::runtime_error("muse_nvfp4_dense: matmul_from_bf16 dynamic scale scratch uninitialized");
    }

    // If caller accumulated global amax across all M rows into sl.d_amax_u32, finalize ONCE before chunking
    // (also auto-resets *sl.d_amax_u32 = 0u for the next dynamic reduction).
    if (amax_already_in_slot && sl.d_amax_u32 && sl.d_dyn_gx && sl.d_dyn_alpha) {
        finalize_gx_alpha_kernel<<<1, 32, 0, st>>>(sl.d_amax_u32, sl.d_dyn_gx, sl.d_dyn_alpha, w.w_scale);
        ck_cuda(cudaGetLastError(), "matmul_from_bf16_finalize");
    }

    const size_t y_elem_b = y_is_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const bool allow_strip = !(y_is_bf16 && w.n_out <= 16384);

    auto run_sub = [&](int m0, int m_cur) {
        const int mg = pad16(m_cur);
        const int mp128 = pad128(m_cur);
        const size_t need_fp4 = static_cast<size_t>(mg) * static_cast<size_t>(w.n_in >> 1);
        const size_t need_sf = static_cast<size_t>(mp128) * static_cast<size_t>(w.k_sc_pad16);
        if (need_fp4 > sl.x_fp4_cap || need_sf > sl.x_sf_cap) {
            throw std::runtime_error("muse_nvfp4_dense: matmul_from_bf16 scratch too small");
        }
        const void* x_sub =
            static_cast<const uint8_t*>(d_x_bf16) + static_cast<size_t>(m0) * static_cast<size_t>(w.n_in) * sizeof(__nv_bfloat16);
        void* y_sub =
            static_cast<uint8_t*>(d_y) + static_cast<size_t>(m0) * static_cast<size_t>(w.n_out) * y_elem_b;

        if (!use_static && !amax_already_in_slot) {
            const size_t n_elems = static_cast<size_t>(m_cur) * static_cast<size_t>(w.n_in);
            muse_prefill_fuse::amax_bf16_reduce_u32(x_sub, n_elems, sl.d_amax_u32, st);
            finalize_gx_alpha_kernel<<<1, 32, 0, st>>>(sl.d_amax_u32, sl.d_dyn_gx, sl.d_dyn_alpha, w.w_scale);
            ck_cuda(cudaGetLastError(), "matmul_from_bf16_chunk_finalize");
        }

        muse_prefill_fuse::quant_bf16_to_nvfp4_swizzled(
            x_sub, sl.d_x_fp4, sl.d_x_sf, m_cur, mg, mp128, w.n_in, w.k_sc_pad16,
            w.in_scale, use_static ? nullptr : sl.d_dyn_gx, st);
        impl_->exec_quantized_matmul_ex(
            w, d_alpha_ptr, sl.d_x_fp4, sl.d_x_sf, y_sub, y_is_bf16, m_cur, mg, s, st, allow_strip);
    };

    for (int m0 = 0; m0 < M; m0 += kMaxMChunk) {
        const int mc = std::min(kMaxMChunk, M - m0);
        if (mc > 16 && (mc & 15) != 0) {
            const int m_full = mc & ~15;
            run_sub(m0, m_full);
            run_sub(m0 + m_full, mc - m_full);
        } else {
            run_sub(m0, mc);
        }
    }
}

void Nvfp4LinearCtx::ffn_paired_l2_prefill(const Nvfp4Matrix& w_gate_up, const Nvfp4Matrix& w_down,
                                           const void* d_ao, bool ao_is_bf16,
                                           const float* w_post_attn, float post_eps,
                                           float* d_r,
                                           const float* w_ffn_norm, float pre_eps,
                                           void* d_fo, bool fo_is_bf16,
                                           int M, int n_ff, void* stream, int slot) {
    if (!impl_) return;
    if (impl_->upload_pending()) {
        throw std::logic_error("Nvfp4LinearCtx::ffn_paired_l2_prefill called before end_upload");
    }
    if (!w_gate_up.valid() || !w_down.valid() || M <= 0) return;
    if (w_gate_up.pair_n <= 0 || w_gate_up.n_out != 2 * n_ff || w_down.n_in != n_ff ||
        w_down.n_out != w_gate_up.n_in || !w_down.has_in_scale || !w_down.d_static_alpha) {
        throw std::invalid_argument("muse_nvfp4_dense: invalid paired L2 prefill FFN weights");
    }
    const int s = (slot == 1) ? 1 : 0;
    ScratchSlot& sl = impl_->slots[s];
    cudaStream_t st = as_stream(stream);
    impl_->ensure_sm_count();

    const int n_embd = w_gate_up.n_in;
    const int pair_n = w_gate_up.pair_n;
    const size_t ao_elem_b = ao_is_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    const size_t fo_elem_b = fo_is_bf16 ? sizeof(__nv_bfloat16) : sizeof(float);
    constexpr int kL2TileM = 2048;

    auto run_tile = [&](int m0, int m_cur) {
        const int mg = pad16(m_cur);
        const int mp128 = pad128(m_cur);
        const size_t need_in_fp4 = static_cast<size_t>(mg) * static_cast<size_t>(n_embd >> 1);
        const size_t need_in_sf = static_cast<size_t>(mp128) * static_cast<size_t>(w_gate_up.k_sc_pad16);
        const size_t need_h_fp4 = static_cast<size_t>(mg) * static_cast<size_t>(n_ff >> 1);
        const size_t need_h_sf = static_cast<size_t>(mp128) * static_cast<size_t>(w_down.k_sc_pad16);
        const size_t need_tile =
            static_cast<size_t>(mg) * static_cast<size_t>(2 * pair_n) * sizeof(__nv_bfloat16);
        if (!impl_->lt || !impl_->d_consts || !sl.lt_desc_nv4 ||
            !sl.d_x_in_fp4 || need_in_fp4 > sl.x_in_fp4_cap ||
            !sl.d_x_in_sf || need_in_sf > sl.x_in_sf_cap ||
            !sl.d_gu_bf16_tile || need_tile > sl.gu_bf16_tile_cap ||
            !sl.d_x_fp4 || need_h_fp4 > sl.x_fp4_cap ||
            !sl.d_x_sf || need_h_sf > sl.x_sf_cap) {
            throw std::runtime_error("muse_nvfp4_dense: ffn_paired_l2_prefill scratch uninitialized or too small; "
                                     "prewarm_sm121_prefill() missing?");
        }

        const void* ao_slice =
            static_cast<const uint8_t*>(d_ao) + static_cast<size_t>(m0) * static_cast<size_t>(n_embd) * ao_elem_b;
        float* r_slice = d_r + static_cast<size_t>(m0) * static_cast<size_t>(n_embd);
        void* fo_slice =
            static_cast<uint8_t*>(d_fo) + static_cast<size_t>(m0) * static_cast<size_t>(n_embd) * fo_elem_b;

        const float* gu_alpha_ptr = nullptr;
        if (w_gate_up.has_in_scale && w_gate_up.d_static_alpha != nullptr) {
            muse_prefill_fuse::muse_post_add_pre_norm_to_nvfp4_static(
                ao_slice, ao_is_bf16, w_post_attn, post_eps, r_slice, w_ffn_norm, pre_eps,
                sl.d_x_in_fp4, sl.d_x_in_sf, n_embd, m_cur, mg, mp128, w_gate_up.k_sc_pad16, w_gate_up.in_scale, st);
            gu_alpha_ptr = w_gate_up.d_static_alpha;
        } else {
            const size_t need_bf16 = static_cast<size_t>(m_cur) * static_cast<size_t>(n_embd) * sizeof(__nv_bfloat16);
            void* tmp_bf16 = nullptr;
            if (sl.gu_bf16_tile_cap >= need_bf16) tmp_bf16 = sl.d_gu_bf16_tile;
            else if (sl.x_fp4_cap >= need_bf16) tmp_bf16 = sl.d_x_fp4;
            if (!tmp_bf16 || !sl.d_amax_u32 || !sl.d_dyn_gx || !sl.d_dyn_alpha) {
                throw std::runtime_error("muse_nvfp4_dense: ffn_paired_l2_prefill dynamic norm scratch too small");
            }
            muse_prefill_fuse::muse_post_add_pre_norm_amax_bf16(
                ao_slice, ao_is_bf16, w_post_attn, post_eps, r_slice, w_ffn_norm, pre_eps,
                tmp_bf16, sl.d_amax_u32, n_embd, m_cur, st);
            finalize_gx_alpha_kernel<<<1, 32, 0, st>>>(sl.d_amax_u32, sl.d_dyn_gx, sl.d_dyn_alpha, w_gate_up.w_scale);
            ck_cuda(cudaGetLastError(), "ffn_paired_l2_norm_finalize");
            muse_prefill_fuse::quant_bf16_to_nvfp4_swizzled(
                tmp_bf16, sl.d_x_in_fp4, sl.d_x_in_sf, m_cur, mg, mp128, n_embd, w_gate_up.k_sc_pad16,
                0.0f, sl.d_dyn_gx, st);
            gu_alpha_ptr = sl.d_dyn_alpha;
        }

        // 26-pair (or general N-paired) L2-hot gate/up BF16 GEMM + streaming paired-tile SwiGLU -> NVFP4 slice.
        for (int col0 = 0; col0 < n_ff; col0 += pair_n) {
            const int ns_p = std::min(pair_n, n_ff - col0);
            const Nvfp4Matrix w_pair = slice_rows(w_gate_up, col0 * 2, 2 * ns_p);
            impl_->exec_quantized_matmul_ex(
                w_pair, gu_alpha_ptr, sl.d_x_in_fp4, sl.d_x_in_sf,
                sl.d_gu_bf16_tile, /*y_is_bf16=*/true, mg, mg, s, st, /*allow_strip=*/false);
            muse_prefill_fuse::swiglu_pair_bf16_slice_to_nvfp4(
                sl.d_gu_bf16_tile, sl.d_x_fp4, sl.d_x_sf,
                m_cur, mg, mp128, n_ff, col0, ns_p, w_down.k_sc_pad16, w_down.in_scale, st);
        }

        // Full w_down GEMM reading assembled (sl.d_x_fp4, sl.d_x_sf) -> fo_slice.
        impl_->exec_quantized_matmul_ex(
            w_down, w_down.d_static_alpha, sl.d_x_fp4, sl.d_x_sf,
            fo_slice, fo_is_bf16, m_cur, mg, s, st, /*allow_strip=*/false);
    };

    for (int m0 = 0; m0 < M; m0 += kL2TileM) {
        const int mc = std::min(kL2TileM, M - m0);
        if (mc > 16 && (mc & 15) != 0) {
            const int m_full = mc & ~15;
            run_tile(m0, m_full);
            run_tile(m0 + m_full, mc - m_full);
        } else {
            run_tile(m0, mc);
        }
    }
}

void Nvfp4LinearCtx::ffn_paired_decode(const Nvfp4Matrix& w_gate_up, const Nvfp4Matrix& w_down,
                                       const float* d_xn, float* d_gu_buf, float* d_fo, float* d_h_m1,
                                       int M, int n_ff, void* stream, int slot) {
    if (!impl_) return;
    if (impl_->upload_pending()) {
        throw std::logic_error("Nvfp4LinearCtx::ffn_paired_decode called before end_upload");
    }
    if (!w_gate_up.valid() || !w_down.valid() || M <= 0 || n_ff != w_down.n_in) return;
    if (w_gate_up.pair_n <= 0) {
        matmul(w_gate_up, d_xn, d_gu_buf, M, stream, slot, false);
        swiglu_down(w_down, d_gu_buf, d_fo, d_h_m1, M, n_ff, stream, slot);
        return;
    }

    const int s = (slot == 1) ? 1 : 0;
    ScratchSlot& sl = impl_->slots[s];
    cudaStream_t st = as_stream(stream);
    impl_->ensure_sm_count();
    const int pair_n = w_gate_up.pair_n;

    if (M == 1 && !sm120_plan_enabled(impl_->sm_count)) {
        matmul(w_gate_up, d_xn, d_gu_buf, 1, stream, slot, false);
        float* h_buf = d_h_m1 ? d_h_m1 : sl.d_y_pad;
        if (!h_buf || (!d_h_m1 && static_cast<size_t>(n_ff) * sizeof(float) > sl.y_pad_cap)) {
            throw std::runtime_error("muse_nvfp4_dense: ffn_paired_decode M=1 scratch uninitialized or too small");
        }
        muse_prefill_fuse::swiglu_paired_m1_f32(d_gu_buf, h_buf, n_ff, pair_n, st);
        matmul(w_down, h_buf, d_fo, 1, stream, slot, false);
        return;
    }

    const int n_embd = w_gate_up.n_in;
    const int gpr64_in = n_embd / 64;

    auto run_slice = [&](int m0, int m_cur) {
        const float* x_src = d_xn + static_cast<size_t>(m0) * static_cast<size_t>(n_embd);
        float* y_dst = d_fo + static_cast<size_t>(m0) * static_cast<size_t>(w_down.n_out);
        const int mg = pad16(m_cur);
        const int mp128 = pad128(m_cur);
        const size_t need_in_fp4 = static_cast<size_t>(mg) * static_cast<size_t>(n_embd >> 1);
        const size_t need_in_sf = static_cast<size_t>(mp128) * static_cast<size_t>(w_gate_up.k_sc_pad16);
        const size_t need_h_fp4 = static_cast<size_t>(mg) * static_cast<size_t>(n_ff >> 1);
        const size_t need_h_sf = static_cast<size_t>(mp128) * static_cast<size_t>(w_down.k_sc_pad16);
        if (!impl_->lt || !impl_->d_consts || !sl.lt_desc_nv4 || !sl.d_x_fp4 || !sl.d_x_sf ||
            std::max(need_in_fp4, need_h_fp4) > sl.x_fp4_cap ||
            std::max(need_in_sf, need_h_sf) > sl.x_sf_cap) {
            throw std::runtime_error("muse_nvfp4_dense: ffn_paired_decode scratch uninitialized or too small");
        }

        // 1. Quantize FP32 xn -> NVFP4 into (sl.d_x_fp4, sl.d_x_sf).
        const size_t total_g_in = static_cast<size_t>(mp128) * static_cast<size_t>(gpr64_in);
        const unsigned q_grid_in = static_cast<unsigned>((total_g_in + 15u) / 16u);
        const float* gu_alpha_ptr = nullptr;
        if (w_gate_up.has_in_scale && w_gate_up.d_static_alpha) {
            quant_f32_to_nvfp4_swizzled_kernel<false><<<q_grid_in, 256, 0, st>>>(
                x_src, sl.d_x_fp4, sl.d_x_sf, m_cur, mg, mp128, gpr64_in, w_gate_up.k_sc_pad16,
                w_gate_up.in_scale, nullptr);
            ck_cuda(cudaGetLastError(), "ffn_paired_decode_quant_static");
            gu_alpha_ptr = w_gate_up.d_static_alpha;
        } else {
            if (!sl.d_dyn_gx || !sl.d_dyn_alpha || !sl.d_amax_u32) {
                throw std::runtime_error("muse_nvfp4_dense: ffn_paired_decode dynamic scratch uninitialized");
            }
            const size_t n_elems = static_cast<size_t>(m_cur) * static_cast<size_t>(n_embd);
            const size_t n_f4 = n_elems >> 2;
            if (n_elems <= 65536u) {
                amax_single_block_to_gx_alpha_kernel<<<1, 256, 0, st>>>(
                    x_src, n_f4, sl.d_dyn_gx, sl.d_dyn_alpha, w_gate_up.w_scale);
                ck_cuda(cudaGetLastError(), "ffn_paired_decode_amax_1blk");
            } else {
                const unsigned a_grid = static_cast<unsigned>(std::min<size_t>(256u, (n_f4 + 255u) / 256u));
                amax_reduce_u32_kernel<<<a_grid, 256, 0, st>>>(x_src, n_f4, sl.d_amax_u32);
                ck_cuda(cudaGetLastError(), "ffn_paired_decode_amax");
                finalize_gx_alpha_kernel<<<1, 32, 0, st>>>(
                    sl.d_amax_u32, sl.d_dyn_gx, sl.d_dyn_alpha, w_gate_up.w_scale);
                ck_cuda(cudaGetLastError(), "ffn_paired_decode_finalize");
            }
            quant_f32_to_nvfp4_swizzled_kernel<true><<<q_grid_in, 256, 0, st>>>(
                x_src, sl.d_x_fp4, sl.d_x_sf, m_cur, mg, mp128, gpr64_in, w_gate_up.k_sc_pad16,
                0.0f, sl.d_dyn_gx);
            ck_cuda(cudaGetLastError(), "ffn_paired_decode_quant_dyn");
            gu_alpha_ptr = sl.d_dyn_alpha;
        }

        // 2. Full-width paired w_gate_up GEMM -> BF16 in d_gu_buf.
        void* gu_bf16 = static_cast<void*>(d_gu_buf);
        impl_->exec_quantized_matmul_ex(
            w_gate_up, gu_alpha_ptr, sl.d_x_fp4, sl.d_x_sf,
            gu_bf16, /*y_is_bf16=*/true, m_cur, mg, s, st, /*allow_strip=*/true);

        // 3. Fused paired BF16 SwiGLU -> NVFP4 into (sl.d_x_fp4, sl.d_x_sf).
        const float* down_alpha_ptr = nullptr;
        if (w_down.has_in_scale && w_down.d_static_alpha) {
            muse_prefill_fuse::swiglu_paired_bf16_to_nvfp4(
                gu_bf16, sl.d_x_fp4, sl.d_x_sf, m_cur, mg, mp128, n_ff, pair_n, w_down.k_sc_pad16,
                w_down.in_scale, nullptr, st);
            down_alpha_ptr = w_down.d_static_alpha;
        } else {
            if (!sl.d_dyn_gx || !sl.d_dyn_alpha || !sl.d_amax_u32) {
                throw std::runtime_error("muse_nvfp4_dense: ffn_paired_decode down dynamic scratch uninitialized");
            }
            muse_prefill_fuse::swiglu_paired_bf16_amax_reduce_u32(gu_bf16, m_cur, n_ff, pair_n, sl.d_amax_u32, st);
            finalize_gx_alpha_kernel<<<1, 32, 0, st>>>(sl.d_amax_u32, sl.d_dyn_gx, sl.d_dyn_alpha, w_down.w_scale);
            ck_cuda(cudaGetLastError(), "ffn_paired_decode_down_finalize");
            muse_prefill_fuse::swiglu_paired_bf16_to_nvfp4(
                gu_bf16, sl.d_x_fp4, sl.d_x_sf, m_cur, mg, mp128, n_ff, pair_n, w_down.k_sc_pad16,
                0.0f, sl.d_dyn_gx, st);
            down_alpha_ptr = sl.d_dyn_alpha;
        }

        // 4. w_down GEMM -> FP32 fo_slice.
        impl_->exec_quantized_matmul_ex(
            w_down, down_alpha_ptr, sl.d_x_fp4, sl.d_x_sf,
            y_dst, /*y_is_bf16=*/false, m_cur, mg, s, st, /*allow_strip=*/true);
    };

    for_each_m_slice(M, /*sm120_plan=*/false, run_slice, single_pass_pad_cap(impl_->sm_count));
}

bool Nvfp4LinearCtx::bf16_matmul_f32(const void* d_w_bf16, const float* d_x_f32, float* d_y_f32,
                                     int M, int N, int K, void* stream, int slot) {
    if (!impl_ || !d_w_bf16 || !d_x_f32 || !d_y_f32 || M <= 0 || N <= 0 || K <= 0 || (K & 3) != 0) return false;
    const int s = (slot == 1) ? 1 : 0;
    ScratchSlot& sl = impl_->slots[s];
    const size_t need_bf16 = static_cast<size_t>(M) * static_cast<size_t>(K) * sizeof(__nv_bfloat16);
    if (!impl_->lt || !impl_->d_consts || !sl.lt_desc_bf16 || !sl.d_x_bf16 || need_bf16 > sl.x_bf16_cap) return false;

    const LtPlan& pl = impl_->get_or_build_bf16_plan(M, N, K, s);
    if (!pl.ok || pl.ws_bytes > sl.ws_cap) return false;

    cudaStream_t st = as_stream(stream);
    const size_t n_f4 = (static_cast<size_t>(M) * static_cast<size_t>(K)) >> 2;
    const unsigned grid = static_cast<unsigned>((n_f4 + 255u) / 256u);
    f32_to_bf16_kernel<<<grid, 256, 0, st>>>(d_x_f32, sl.d_x_bf16, n_f4);
    if (cudaGetLastError() != cudaSuccess) return false;

    const float* d_one = impl_->d_consts + 1;
    const float* d_zero = impl_->d_consts + 0;
    void* ws_p = (pl.ws_bytes > 0u) ? sl.d_ws : nullptr;
    const cublasStatus_t mst = cublasLtMatmul(
        impl_->lt, sl.lt_desc_bf16, d_one, d_w_bf16, pl.a_desc, sl.d_x_bf16, pl.b_desc,
        d_zero, d_y_f32, pl.c_desc, d_y_f32, pl.c_desc,
        &pl.algo, ws_p, pl.ws_bytes, st);
    return mst == CUBLAS_STATUS_SUCCESS;
}

#endif  // STRATA_MUSE_NVFP4_DENSE_ENABLED

}  // namespace strata::poly::muse_nvfp4_dense
