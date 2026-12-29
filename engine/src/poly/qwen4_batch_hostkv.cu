// src/poly/qwen4_batch_hostkv.cu - Opt-in batched multi-sequence shared host-KV store & translation
// (STRATA_POLY_BATCH_HK_SEG=1, default OFF, 100% lossless bit-exact parity with per-sequence host-KV).
//
// Pure CUDA/HIP C++ (no CUDA-only inline PTX) so CUDA and wave32 HIP build the same sources.
// Every kernel is engineered for zero local-memory spills and zero stack frame usage, and reads all
// per-step sequence/position metadata from device buffers (`at`, optional `d_row_map`, `d_seq_epoch`,
// fixed-address `seq_host_chunks`) so the entire decode step stays CUDA Graph capturable.
#include "hk_chunked_mirror.hpp"
#include "poly_env.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {

namespace {

std::atomic<int> g_batch_hk_seg_override{-1};

inline cudaStream_t cs(void* s) { return static_cast<cudaStream_t>(s); }

void checked(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr int kWays = 32;

__device__ __forceinline__ uint32_t hk_clock(const int32_t* c) {
    return *reinterpret_cast<const volatile uint32_t*>(c + 12);
}

__device__ __forceinline__ uint32_t ent_tag(uint64_t e) { return static_cast<uint32_t>(e); }
__device__ __forceinline__ uint32_t ent_age(uint64_t e) { return static_cast<uint32_t>(e >> 32); }

__device__ __forceinline__ float hk_q8_clamp_scale(float amax) {
    constexpr float kMaxScale = 515.5f;  // floor_fp16(65504.0f / 127.0f)
    if (!(amax > 0.0f)) return 0.0f;
    return fminf(amax / 127.0f, kMaxScale);
}

__device__ __forceinline__ int8_t hk_q8_quant_rint(float v, float id) {
    if (isnan(v)) return 0;
    float q = rintf(v * id);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return static_cast<int8_t>(q);
}

__device__ __forceinline__ uint32_t hk_pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return static_cast<uint32_t>(static_cast<uint8_t>(a)) |
           (static_cast<uint32_t>(static_cast<uint8_t>(b)) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(c)) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(d)) << 24);
}

__device__ __forceinline__ uint8_t hk_k8v4_v_nibble(float val, float id) {
    if (!isfinite(val)) return 8u;
    const float s = fminf(fmaxf(val * id + 8.5f, 0.0f), 15.0f);
    return static_cast<uint8_t>(__float2int_rz(s));
}

__device__ __forceinline__ void copy_vec16(void* dst, const void* src, size_t bytes, int tid, int nthr) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    for (size_t v = static_cast<size_t>(tid); v < bytes / 16u; v += static_cast<size_t>(nthr)) d[v] = s[v];
}

// One warp: claim an evictable LRU way of `set` (or a bypass slot) with pre-encoded 32-bit `want`.
__device__ __forceinline__ int hk_claim_tag(int slots, int bypass, uint32_t clk, uint64_t* ent, int set, uint32_t want,
                                            int32_t* counters, unsigned long long* total_bypass) {
    uint64_t* base = ent + static_cast<size_t>(set) * kWays;
    const int lane = static_cast<int>(threadIdx.x) & 31;
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t e = *reinterpret_cast<const volatile uint64_t*>(&base[lane]);
        const bool evictable = ent_age(e) < clk;
        unsigned long long key =
            evictable ? ((static_cast<unsigned long long>(ent_age(e)) << 5) | static_cast<unsigned>(lane)) : ~0ull;
#pragma unroll
        for (int d = 16; d > 0; d >>= 1) {
            const unsigned long long other = __shfl_down_sync(0xffffffffu, key, d);
            key = other < key ? other : key;
        }
        key = __shfl_sync(0xffffffffu, key, 0);
        if (key == ~0ull) {
            int slot = 0;
            if (lane == 0) {
                const int b = atomicAdd(&counters[1], 1);
                if (b >= bypass) __trap();
                atomicAdd(total_bypass, 1ull);
                slot = slots + b;
            }
            return __shfl_sync(0xffffffffu, slot, 0);
        }
        const int v = static_cast<int>(key & 31u);
        const unsigned long long old = __shfl_sync(0xffffffffu, static_cast<unsigned long long>(e), v);
        int won = 0;
        if (lane == v) {
            won = atomicCAS(reinterpret_cast<unsigned long long*>(&base[v]), old,
                            (static_cast<unsigned long long>(clk) << 32) | want) == old;
        }
        won = __shfl_sync(0xffffffffu, won, v);
        if (won) return set * kWays + v;
    }
    if (lane == 0) __trap();
    return 0;
}

__device__ __forceinline__ void hk_fill_one_plane(const Q4HkBatchPlane& pl, int sid, size_t dr, size_t chunk_idx,
                                                  size_t row_in_chunk, int tid, int nthr) {
    const int rb = pl.row_bytes;
    const uint8_t* chunk_ptr = pl.seq_host_chunks[sid][chunk_idx];
    if (pl.conv == 0) {
        copy_vec16(pl.dev + dr * static_cast<size_t>(rb), chunk_ptr + row_in_chunk * static_cast<size_t>(rb),
                   static_cast<size_t>(4) * static_cast<size_t>(rb), tid, nthr);
        return;
    }
    const int hrb = pl.host_row_bytes;
    if (pl.conv == 1) {
        for (int t = tid; t < 4 * rb; t += nthr) {
            const int row = t / rb;
            const int el = t % rb;
            const int j = el & 31;
            const uint8_t byte =
                chunk_ptr[(row_in_chunk + static_cast<size_t>(row)) * static_cast<size_t>(hrb) +
                          static_cast<size_t>(el >> 5) * 18u + 2u + static_cast<size_t>(j & 15)];
            reinterpret_cast<int8_t*>(pl.dev)[(dr + static_cast<size_t>(row)) * static_cast<size_t>(rb) +
                                              static_cast<size_t>(el)] =
                static_cast<int8_t>(static_cast<int>(j < 16 ? (byte & 0x0Fu) : (byte >> 4)) - 8);
        }
    } else {
        const int nb = rb / 2;
        for (int t = tid; t < 4 * nb; t += nthr) {
            const int row = t / nb;
            const int b = t % nb;
            const uint8_t* blk_p = chunk_ptr + (row_in_chunk + static_cast<size_t>(row)) * static_cast<size_t>(hrb) +
                                   static_cast<size_t>(b) * 18u;
            reinterpret_cast<uint16_t*>(pl.dev)[(dr + static_cast<size_t>(row)) * static_cast<size_t>(nb) +
                                                static_cast<size_t>(b)] =
                static_cast<uint16_t>(blk_p[0] | (static_cast<uint16_t>(blk_p[1]) << 8));
        }
    }
}

// ---- Fused Multi-Sequence Store + Chunked Pinned Mirror Kernels ----

__global__ void hk_store_mirror_seqs_nvfp4_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                                  Q4HkBatchLayer L, QsaSegRowMap row_map,
                                                  const QsaSegRowMap* __restrict__ d_row_map, int row_off,
                                                  const long long* __restrict__ at, int n_kv, int head_dim, int ring) {
    const int r = static_cast<int>(blockIdx.x);
    const int h = static_cast<int>(blockIdx.y);
    const bool is_v = blockIdx.z != 0u;
    const int tid = static_cast<int>(threadIdx.x);

    const int sid = static_cast<int>(d_row_map ? d_row_map->slot[row_off + r] : row_map.at(r));
    const long long cell = at[2 * r];
    if (sid < 0 || sid >= L.n_seq || cell < 0) __trap();
    const size_t ring_row = static_cast<size_t>(sid) * static_cast<size_t>(ring) + static_cast<size_t>(cell % ring);
    const size_t chunk_idx = static_cast<size_t>(cell >> kHkChunkShift);
    const size_t row_in_chunk = static_cast<size_t>(cell & kHkChunkMask);

    const float x =
        (tid < head_dim)
            ? (is_v ? v : k)[(static_cast<size_t>(r) * static_cast<size_t>(n_kv) + static_cast<size_t>(h)) *
                                 static_cast<size_t>(head_dim) +
                             static_cast<size_t>(tid)]
            : 0.0f;
    float amax = fabsf(x);
#pragma unroll
    for (int o = 8; o > 0; o >>= 1) amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, o, 16));
    const uint8_t sc = kv_nvfp4_f32_to_ue4m3(amax * (1.0f / 6.0f));
    const float sf = kv_nvfp4_ue4m3_to_f32(sc);
    const float inv = sf > 0.0f ? 1.0f / sf : 0.0f;
    const uint8_t q = kv_nvfp4_f32_to_e2m1(x * inv);
    const uint8_t q_hi = static_cast<uint8_t>(__shfl_xor_sync(0xffffffffu, static_cast<uint32_t>(q), 1, 16));

    if (tid < head_dim) {
        const size_t packed_bytes = static_cast<size_t>(head_dim >> 1);
        const size_t head_bytes = packed_bytes + static_cast<size_t>(head_dim >> 4);
        uint8_t* const dev_base = is_v ? L.plane[1].dev : L.plane[0].dev;
        uint8_t* const* const* const seq_chunks = is_v ? L.plane[1].seq_host_chunks : L.plane[0].seq_host_chunks;
        uint8_t* dst_dev = dev_base + (ring_row * static_cast<size_t>(n_kv) + static_cast<size_t>(h)) * head_bytes;
        uint8_t* dst_host =
            seq_chunks[sid][chunk_idx] + (row_in_chunk * static_cast<size_t>(n_kv) + static_cast<size_t>(h)) * head_bytes;
        if ((tid & 1) == 0) {
            const uint8_t packed = static_cast<uint8_t>(q | (q_hi << 4));
            dst_dev[tid >> 1] = packed;
            dst_host[tid >> 1] = packed;
        }
        if ((tid & 15) == 0) {
            dst_dev[packed_bytes + (tid >> 4)] = sc;
            dst_host[packed_bytes + (tid >> 4)] = sc;
        }
    }
}

__global__ void __launch_bounds__(256)
hk_store_mirror_seqs_fp16_kernel(const float* __restrict__ k, const float* __restrict__ v, Q4HkBatchLayer L,
                                 QsaSegRowMap row_map, const QsaSegRowMap* __restrict__ d_row_map, int row_off,
                                 const long long* __restrict__ at, int kv_dim, int ring) {
    const int i = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (i >= kv_dim) return;
    const int r = static_cast<int>(blockIdx.y);
    const bool is_v = blockIdx.z != 0u;

    const int sid = static_cast<int>(d_row_map ? d_row_map->slot[row_off + r] : row_map.at(r));
    const long long cell = at[2 * r];
    if (sid < 0 || sid >= L.n_seq || cell < 0) __trap();
    const size_t ring_row = static_cast<size_t>(sid) * static_cast<size_t>(ring) + static_cast<size_t>(cell % ring);
    const size_t chunk_idx = static_cast<size_t>(cell >> kHkChunkShift);
    const size_t row_in_chunk = static_cast<size_t>(cell & kHkChunkMask);

    const float val = (is_v ? v : k)[static_cast<size_t>(r) * static_cast<size_t>(kv_dim) + static_cast<size_t>(i)];
    const uint16_t bits = __half_as_ushort(__float2half(val));

    uint16_t* const dev_base = reinterpret_cast<uint16_t*>(is_v ? L.plane[1].dev : L.plane[0].dev);
    uint8_t* const* const* const seq_chunks = is_v ? L.plane[1].seq_host_chunks : L.plane[0].seq_host_chunks;
    uint16_t* const host_base = reinterpret_cast<uint16_t*>(seq_chunks[sid][chunk_idx]);
    dev_base[ring_row * static_cast<size_t>(kv_dim) + static_cast<size_t>(i)] = bits;
    host_base[row_in_chunk * static_cast<size_t>(kv_dim) + static_cast<size_t>(i)] = bits;
}

__global__ void __launch_bounds__(64)
hk_store_mirror_seqs_q8_kernel(const float* __restrict__ k, const float* __restrict__ v, Q4HkBatchLayer L,
                               QsaSegRowMap row_map, const QsaSegRowMap* __restrict__ d_row_map, int row_off,
                               const long long* __restrict__ at, int kv_dim, int nb, int ring) {
    const int blk = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (blk >= nb) return;
    const int r = static_cast<int>(blockIdx.y);
    const bool is_v = blockIdx.z != 0u;

    const int sid = static_cast<int>(d_row_map ? d_row_map->slot[row_off + r] : row_map.at(r));
    const long long cell = at[2 * r];
    if (sid < 0 || sid >= L.n_seq || cell < 0) __trap();
    const size_t ring_row = static_cast<size_t>(sid) * static_cast<size_t>(ring) + static_cast<size_t>(cell % ring);
    const size_t chunk_idx = static_cast<size_t>(cell >> kHkChunkShift);
    const size_t row_in_chunk = static_cast<size_t>(cell & kHkChunkMask);

    const float* xr = (is_v ? v : k) + static_cast<size_t>(r) * static_cast<size_t>(kv_dim) +
                      static_cast<size_t>(blk) * 32u;
    float amax = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
    const float d = hk_q8_clamp_scale(amax);
    const float id = d > 0.0f ? 1.0f / d : 0.0f;
    const uint16_t d_bits = __half_as_ushort(__float2half(d));

    int8_t* const dev_codes = reinterpret_cast<int8_t*>(is_v ? L.plane[1].dev : L.plane[0].dev);
    uint16_t* const dev_scales = reinterpret_cast<uint16_t*>(is_v ? L.plane[3].dev : L.plane[2].dev);
    uint8_t* const* const* const code_chunks = is_v ? L.plane[1].seq_host_chunks : L.plane[0].seq_host_chunks;
    uint8_t* const* const* const scale_chunks = is_v ? L.plane[3].seq_host_chunks : L.plane[2].seq_host_chunks;

    dev_scales[ring_row * static_cast<size_t>(nb) + static_cast<size_t>(blk)] = d_bits;
    reinterpret_cast<uint16_t*>(scale_chunks[sid][chunk_idx])[row_in_chunk * static_cast<size_t>(nb) +
                                                              static_cast<size_t>(blk)] = d_bits;

    uint32_t* const dc4 =
        reinterpret_cast<uint32_t*>(dev_codes + ring_row * static_cast<size_t>(kv_dim) + static_cast<size_t>(blk) * 32u);
    uint32_t* const hc4 = reinterpret_cast<uint32_t*>(
        code_chunks[sid][chunk_idx] + row_in_chunk * static_cast<size_t>(kv_dim) + static_cast<size_t>(blk) * 32u);
#pragma unroll
    for (int g = 0; g < 8; ++g) {
        const uint32_t w = hk_pack_i8x4(hk_q8_quant_rint(xr[g * 4 + 0], id), hk_q8_quant_rint(xr[g * 4 + 1], id),
                                        hk_q8_quant_rint(xr[g * 4 + 2], id), hk_q8_quant_rint(xr[g * 4 + 3], id));
        dc4[g] = w;
        hc4[g] = w;
    }
}

__global__ void __launch_bounds__(64)
hk_store_mirror_seqs_q4_kernel(const float* __restrict__ k, const float* __restrict__ v, Q4HkBatchLayer L,
                               QsaSegRowMap row_map, const QsaSegRowMap* __restrict__ d_row_map, int row_off,
                               const long long* __restrict__ at, int kv_dim, int nb, int ring) {
    const int blk = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (blk >= nb) return;
    const int r = static_cast<int>(blockIdx.y);
    const bool is_v = blockIdx.z != 0u;

    const int sid = static_cast<int>(d_row_map ? d_row_map->slot[row_off + r] : row_map.at(r));
    const long long cell = at[2 * r];
    if (sid < 0 || sid >= L.n_seq || cell < 0) __trap();
    const size_t ring_row = static_cast<size_t>(sid) * static_cast<size_t>(ring) + static_cast<size_t>(cell % ring);
    const size_t chunk_idx = static_cast<size_t>(cell >> kHkChunkShift);
    const size_t row_in_chunk = static_cast<size_t>(cell & kHkChunkMask);

    const float* xr = (is_v ? v : k) + static_cast<size_t>(r) * static_cast<size_t>(kv_dim) +
                      static_cast<size_t>(blk) * 32u;
    float amax = 0.0f;
    float mval = 0.0f;
#pragma unroll
    for (int j = 0; j < 32; ++j) {
        const float val = xr[j];
        const float a = fabsf(val);
        if (a > amax || (a == amax && val > mval)) {
            amax = a;
            mval = val;
        }
    }
    const float d = mval / -8.0f;
    const float id = d != 0.0f ? 1.0f / d : 0.0f;
    const uint16_t d_bits = __half_as_ushort(__float2half(d));

    int8_t* const dev_codes =
        reinterpret_cast<int8_t*>(is_v ? L.plane[1].dev : L.plane[0].dev) + ring_row * static_cast<size_t>(kv_dim) +
        static_cast<size_t>(blk) * 32u;
    uint16_t* const dev_scales = reinterpret_cast<uint16_t*>(is_v ? L.plane[3].dev : L.plane[2].dev);
    uint8_t* const* const* const q4_chunks = is_v ? L.plane[1].seq_host_chunks : L.plane[0].seq_host_chunks;
    const size_t q4_row_bytes = static_cast<size_t>(nb) * sizeof(block_q4_0);
    uint8_t* const h_blk =
        q4_chunks[sid][chunk_idx] + row_in_chunk * q4_row_bytes + static_cast<size_t>(blk) * sizeof(block_q4_0);

    dev_scales[ring_row * static_cast<size_t>(nb) + static_cast<size_t>(blk)] = d_bits;
    *reinterpret_cast<uint16_t*>(h_blk) = d_bits;
#pragma unroll
    for (int j = 0; j < 16; ++j) {
        const int q0 = __float2int_rz(xr[j] * id + 8.5f);
        const int q1 = __float2int_rz(xr[j + 16] * id + 8.5f);
        const uint8_t c0 = static_cast<uint8_t>(q0 < 0 ? 0 : (q0 > 15 ? 15 : q0));
        const uint8_t c1 = static_cast<uint8_t>(q1 < 0 ? 0 : (q1 > 15 ? 15 : q1));
        h_blk[2 + j] = static_cast<uint8_t>(c0 | (c1 << 4));
        dev_codes[j] = static_cast<int8_t>(static_cast<int>(c0) - 8);
        dev_codes[j + 16] = static_cast<int8_t>(static_cast<int>(c1) - 8);
    }
}

__global__ void __launch_bounds__(64)
hk_store_mirror_seqs_k8v4_kernel(const float* __restrict__ k, const float* __restrict__ v, Q4HkBatchLayer L,
                                 QsaSegRowMap row_map, const QsaSegRowMap* __restrict__ d_row_map, int row_off,
                                 const long long* __restrict__ at, int kv_dim, int nb, int ring) {
    const int blk = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (blk >= nb) return;
    const int r = static_cast<int>(blockIdx.y);
    const bool is_v = blockIdx.z != 0u;

    const int sid = static_cast<int>(d_row_map ? d_row_map->slot[row_off + r] : row_map.at(r));
    const long long cell = at[2 * r];
    if (sid < 0 || sid >= L.n_seq || cell < 0) __trap();
    const size_t ring_row = static_cast<size_t>(sid) * static_cast<size_t>(ring) + static_cast<size_t>(cell % ring);
    const size_t chunk_idx = static_cast<size_t>(cell >> kHkChunkShift);
    const size_t row_in_chunk = static_cast<size_t>(cell & kHkChunkMask);

    const float* xr = (is_v ? v : k) + static_cast<size_t>(r) * static_cast<size_t>(kv_dim) +
                      static_cast<size_t>(blk) * 32u;
    if (!is_v) {
        float amax = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
        const float d = hk_q8_clamp_scale(amax);
        const float id = d > 0.0f ? 1.0f / d : 0.0f;
        const uint16_t d_bits = __half_as_ushort(__float2half(d));

        reinterpret_cast<uint16_t*>(L.plane[2].dev)[ring_row * static_cast<size_t>(nb) + static_cast<size_t>(blk)] =
            d_bits;
        reinterpret_cast<uint16_t*>(L.plane[2].seq_host_chunks[sid][chunk_idx])
            [row_in_chunk * static_cast<size_t>(nb) + static_cast<size_t>(blk)] = d_bits;

        uint32_t* const dc4 = reinterpret_cast<uint32_t*>(L.plane[0].dev + ring_row * static_cast<size_t>(kv_dim) +
                                                          static_cast<size_t>(blk) * 32u);
        uint32_t* const hc4 = reinterpret_cast<uint32_t*>(
            L.plane[0].seq_host_chunks[sid][chunk_idx] + row_in_chunk * static_cast<size_t>(kv_dim) +
            static_cast<size_t>(blk) * 32u);
#pragma unroll
        for (int g = 0; g < 8; ++g) {
            const uint32_t w = hk_pack_i8x4(hk_q8_quant_rint(xr[g * 4 + 0], id), hk_q8_quant_rint(xr[g * 4 + 1], id),
                                            hk_q8_quant_rint(xr[g * 4 + 2], id), hk_q8_quant_rint(xr[g * 4 + 3], id));
            dc4[g] = w;
            hc4[g] = w;
        }
    } else {
        float amax = 0.0f;
        float mval = 0.0f;
#pragma unroll
        for (int j = 0; j < 32; ++j) {
            const float val = xr[j];
            if (!isfinite(val)) continue;
            const float a = fabsf(val);
            if (a > amax || (a == amax && val > mval)) {
                amax = a;
                mval = val;
            }
        }
        float d = mval / -8.0f;
        float id = 0.0f;
        if (!isfinite(d)) {
            d = 0.0f;
        } else {
            if (fabsf(d) > 65504.0f) d = d > 0.0f ? 65504.0f : -65504.0f;
            if (d != 0.0f) {
                const float inv = 1.0f / d;
                if (isfinite(inv)) id = inv;
                else d = 0.0f;
            }
        }
        const uint16_t d_bits = __half_as_ushort(__float2half(d));
        reinterpret_cast<uint16_t*>(L.plane[3].dev)[ring_row * static_cast<size_t>(nb) + static_cast<size_t>(blk)] =
            d_bits;
        int8_t* const dev_codes = reinterpret_cast<int8_t*>(L.plane[1].dev) + ring_row * static_cast<size_t>(kv_dim) +
                                  static_cast<size_t>(blk) * 32u;
        const size_t q4_row_bytes = static_cast<size_t>(nb) * sizeof(block_q4_0);
        uint8_t* const h_blk = L.plane[1].seq_host_chunks[sid][chunk_idx] + row_in_chunk * q4_row_bytes +
                               static_cast<size_t>(blk) * sizeof(block_q4_0);
        *reinterpret_cast<uint16_t*>(h_blk) = d_bits;
#pragma unroll
        for (int j = 0; j < 16; ++j) {
            const uint8_t c0 = hk_k8v4_v_nibble(xr[j], id);
            const uint8_t c1 = hk_k8v4_v_nibble(xr[j + 16], id);
            h_blk[2 + j] = static_cast<uint8_t>(c0 | (c1 << 4));
            dev_codes[j] = static_cast<int8_t>(static_cast<int>(c0) - 8);
            dev_codes[j + 16] = static_cast<int8_t>(static_cast<int>(c1) - 8);
        }
    }
}

// ---- Batched Multi-Sequence Shared Block-Cache Translate Kernels ----

__global__ void __launch_bounds__(256)
hk_probe_shared_seqs_kernel(const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                            int32_t* __restrict__ out_ids, const long long* __restrict__ at, int max_m_per_seq,
                            int slack, int ring, int cache_base, int sets, const uint32_t* __restrict__ d_seq_epoch,
                            QsaSegRowMap row_map, const QsaSegRowMap* __restrict__ d_row_map, int row_off,
                            uint64_t* __restrict__ ent, int n_seq, Q4HkBatchScratch S) {
    const uint32_t clk = hk_clock(S.counters);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) S.counters[13] = static_cast<int32_t>(clk);
    int32_t* counters = S.counters + 4 * (clk & 1u);
    unsigned long long* total_miss = reinterpret_cast<unsigned long long*>(S.counters + 8);

    const int r = static_cast<int>(blockIdx.y);
    const int n = sel_count[r];
    const int j = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (j >= n) return;

    const int cell = sel_ids[static_cast<size_t>(r) * static_cast<size_t>(sel_cap) + static_cast<size_t>(j)];
    int32_t* o = out_ids + static_cast<size_t>(r) * static_cast<size_t>(sel_cap) + static_cast<size_t>(j);
    if (cell < 0) {
        *o = -1;
        return;
    }

    const int sid = static_cast<int>(d_row_map ? d_row_map->slot[row_off + r] : row_map.at(r));
    if (sid < 0 || sid >= n_seq) __trap();
    const long long ring_lo =
        max(0LL, at[2 * r] + static_cast<long long>(max_m_per_seq) - static_cast<long long>(ring) +
                     static_cast<long long>(slack));
    if (static_cast<long long>(cell) >= ring_lo) {
        *o = sid * ring + (cell % ring);
        return;
    }

    const int blk = cell >> 2;
    if (static_cast<uint32_t>(blk) >= kHkBlkMask || static_cast<size_t>(blk) >= S.mark_stride) __trap();
    const uint32_t ep = d_seq_epoch[sid];
    const uint32_t want = hk_pack_shared_tag(ep, static_cast<uint32_t>(blk));
    const int set = hk_shared_set(static_cast<uint32_t>(blk), ep, sets);
    uint64_t* base = ent + static_cast<size_t>(set) * kWays;
    for (int w = 0; w < kWays; ++w) {
        const uint64_t e = base[w];
        if (ent_tag(e) == want) {
            atomicMax(reinterpret_cast<unsigned long long*>(&base[w]),
                      (static_cast<unsigned long long>(clk) << 32) | want);
            *o = cache_base + (set * kWays + w) * 4 + (cell & 3);
            return;
        }
    }

    *o = -2;
    int32_t* mptr = &S.mark[static_cast<size_t>(sid) * S.mark_stride + static_cast<size_t>(blk)];
    if (atomicCAS(mptr, 0, -1) == 0) {
        const int i = atomicAdd(&counters[0], 1);
        atomicAdd(total_miss, 1ull);
        if (i >= S.miss_cap) __trap();
        S.miss_blk[i] = blk;
        S.miss_seq[i] = static_cast<uint8_t>(sid);
        *mptr = i + 1;
    }
}

__global__ void __launch_bounds__(128)
hk_insert_fill_shared_seqs_kernel(int slots, int sets, int bypass, int cache_base,
                                  const uint32_t* __restrict__ d_seq_epoch, Q4HkBatchLayer L, Q4HkBatchScratch S) {
    __shared__ int s_slot;
    const uint32_t clk = hk_clock(S.counters);
    int32_t* counters = S.counters + 4 * (clk & 1u);
    unsigned long long* total_bypass = reinterpret_cast<unsigned long long*>(S.counters + 10);
    const int n_miss = counters[0];

    for (int i = static_cast<int>(blockIdx.x); i < n_miss; i += static_cast<int>(gridDim.x)) {
        const int blk = S.miss_blk[i];
        const int sid = static_cast<int>(S.miss_seq[i]);
        if (threadIdx.x < 32) {
            const uint32_t ep = d_seq_epoch[sid];
            const uint32_t want = hk_pack_shared_tag(ep, static_cast<uint32_t>(blk));
            const int set = hk_shared_set(static_cast<uint32_t>(blk), ep, sets);
            const int slot = hk_claim_tag(slots, bypass, clk, L.ent, set, want, counters, total_bypass);
            if (threadIdx.x == 0) {
                S.miss_slot[i] = slot;
                s_slot = slot;
            }
        }
        __syncthreads();
        const size_t dr = static_cast<size_t>(cache_base) + static_cast<size_t>(s_slot) * 4u;
        const size_t sr = static_cast<size_t>(blk) * 4u;
        const size_t chunk_idx = sr >> kHkChunkShift;
        const size_t row_in_chunk = sr & static_cast<size_t>(kHkChunkMask);
        if (L.n_planes > 0) {
            hk_fill_one_plane(L.plane[0], sid, dr, chunk_idx, row_in_chunk, static_cast<int>(threadIdx.x),
                              static_cast<int>(blockDim.x));
        }
        if (L.n_planes > 1) {
            hk_fill_one_plane(L.plane[1], sid, dr, chunk_idx, row_in_chunk, static_cast<int>(threadIdx.x),
                              static_cast<int>(blockDim.x));
        }
        if (L.n_planes > 2) {
            hk_fill_one_plane(L.plane[2], sid, dr, chunk_idx, row_in_chunk, static_cast<int>(threadIdx.x),
                              static_cast<int>(blockDim.x));
        }
        if (L.n_planes > 3) {
            hk_fill_one_plane(L.plane[3], sid, dr, chunk_idx, row_in_chunk, static_cast<int>(threadIdx.x),
                              static_cast<int>(blockDim.x));
        }
        __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
hk_resolve_shared_seqs_kernel(const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                              int32_t* __restrict__ out_ids, int cache_base, QsaSegRowMap row_map,
                              const QsaSegRowMap* __restrict__ d_row_map, int row_off, Q4HkBatchScratch S) {
    const int r = static_cast<int>(blockIdx.y);
    const int j = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    if (j >= sel_count[r]) return;
    int32_t* o = out_ids + static_cast<size_t>(r) * static_cast<size_t>(sel_cap) + static_cast<size_t>(j);
    if (*o != -2) return;
    const int cell = sel_ids[static_cast<size_t>(r) * static_cast<size_t>(sel_cap) + static_cast<size_t>(j)];
    if (cell < 0) {
        *o = -1;
        return;
    }
    const int sid = static_cast<int>(d_row_map ? d_row_map->slot[row_off + r] : row_map.at(r));
    const int idx = S.mark[static_cast<size_t>(sid) * S.mark_stride + static_cast<size_t>(cell >> 2)] - 1;
    *o = cache_base + S.miss_slot[idx] * 4 + (cell & 3);
}

__global__ void __launch_bounds__(256)
hk_unmark_seqs_kernel(Q4HkBatchScratch S, int rows) {
    const uint32_t clk = static_cast<uint32_t>(S.counters[13]);
    const int32_t* counters = S.counters + 4 * (clk & 1u);
    const int n_miss = counters[0];
    if (blockIdx.x == 0) {
        if (threadIdx.x < 4) S.counters[4 * ((clk & 1u) ^ 1u) + threadIdx.x] = 0;
        if (threadIdx.x == 0) {
            S.counters[12] = static_cast<int32_t>(clk + 1u);
            *reinterpret_cast<unsigned long long*>(S.counters + 14) += static_cast<unsigned long long>(rows);
        }
    }
    const int tid = static_cast<int>(blockIdx.x) * static_cast<int>(blockDim.x) + static_cast<int>(threadIdx.x);
    const int stride = static_cast<int>(gridDim.x) * static_cast<int>(blockDim.x);
    for (int i = tid; i < n_miss; i += stride) {
        const size_t sid = static_cast<size_t>(S.miss_seq[i]);
        const size_t blk = static_cast<size_t>(S.miss_blk[i]);
        S.mark[sid * S.mark_stride + blk] = 0;
    }
}

}  // namespace

bool q4_batch_hk_seg_enabled() noexcept {
    const int ov = g_batch_hk_seg_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov > 0;
    static const bool env_on = (env::env_tri("STRATA_POLY_BATCH_HK_SEG") == 1);
    return env_on;
}

void q4_batch_hk_seg_override(int mode) noexcept {
    g_batch_hk_seg_override.store(mode, std::memory_order_relaxed);
}

void q4_hk_store_mirror_seqs(const float* k, const float* v, const Q4HkBatchLayer& L, QsaSegRowMap row_map,
                             const long long* at, int kv_mode, int n_kv, int head_dim, int ring, int rows,
                             void* stream, const QsaSegRowMap* d_row_map, int row_off) {
    if (rows <= 0) return;
    if (rows > kQsaSegMaxRows || !k || !v || !at || n_kv <= 0 || head_dim <= 0 || ring <= 0 || L.n_seq <= 0 ||
        (d_row_map && (row_off < 0 || row_off + rows > kQsaSegMaxRows))) {
        throw std::invalid_argument("q4_hk_store_mirror_seqs: invalid geometry or null pointers");
    }
    const int kv_dim = n_kv * head_dim;
    cudaStream_t st = cs(stream);
    if (kv_mode == kQsaSegNvfp4) {
        if ((head_dim & 15) != 0 || head_dim > 1024 || L.n_planes < 2 || !L.plane[0].dev || !L.plane[1].dev ||
            !L.plane[0].seq_host_chunks || !L.plane[1].seq_host_chunks) {
            throw std::invalid_argument("q4_hk_store_mirror_seqs(nvfp4): invalid head_dim or planes");
        }
        const int bdim = ((head_dim + 31) / 32) * 32;
        hk_store_mirror_seqs_nvfp4_kernel<<<dim3(static_cast<unsigned>(rows), static_cast<unsigned>(n_kv), 2u), bdim, 0,
                                            st>>>(k, v, L, row_map, d_row_map, row_off, at, n_kv, head_dim, ring);
        checked("hk_store_mirror_seqs_nvfp4");
    } else if (kv_mode == kQsaSegFp16) {
        if (L.n_planes < 2 || !L.plane[0].dev || !L.plane[1].dev || !L.plane[0].seq_host_chunks ||
            !L.plane[1].seq_host_chunks) {
            throw std::invalid_argument("q4_hk_store_mirror_seqs(fp16): invalid planes");
        }
        const dim3 grid(static_cast<unsigned>((kv_dim + 255) / 256), static_cast<unsigned>(rows), 2u);
        hk_store_mirror_seqs_fp16_kernel<<<grid, 256, 0, st>>>(k, v, L, row_map, d_row_map, row_off, at, kv_dim, ring);
        checked("hk_store_mirror_seqs_fp16");
    } else if (kv_mode == kQsaSegQ8_0) {
        if ((kv_dim & 31) != 0 || L.n_planes < 4 || !L.plane[0].dev || !L.plane[1].dev || !L.plane[2].dev ||
            !L.plane[3].dev || !L.plane[0].seq_host_chunks || !L.plane[1].seq_host_chunks ||
            !L.plane[2].seq_host_chunks || !L.plane[3].seq_host_chunks) {
            throw std::invalid_argument("q4_hk_store_mirror_seqs(q8_0): invalid kv_dim or planes");
        }
        const int nb = kv_dim >> 5;
        const dim3 grid(static_cast<unsigned>((nb + 63) / 64), static_cast<unsigned>(rows), 2u);
        hk_store_mirror_seqs_q8_kernel<<<grid, 64, 0, st>>>(k, v, L, row_map, d_row_map, row_off, at, kv_dim, nb, ring);
        checked("hk_store_mirror_seqs_q8");
    } else if (kv_mode == kQsaSegQ4_0) {
        if ((kv_dim & 31) != 0 || L.n_planes < 4 || !L.plane[0].dev || !L.plane[1].dev || !L.plane[2].dev ||
            !L.plane[3].dev || !L.plane[0].seq_host_chunks || !L.plane[1].seq_host_chunks) {
            throw std::invalid_argument("q4_hk_store_mirror_seqs(q4_0): invalid kv_dim or planes");
        }
        const int nb = kv_dim >> 5;
        const dim3 grid(static_cast<unsigned>((nb + 63) / 64), static_cast<unsigned>(rows), 2u);
        hk_store_mirror_seqs_q4_kernel<<<grid, 64, 0, st>>>(k, v, L, row_map, d_row_map, row_off, at, kv_dim, nb, ring);
        checked("hk_store_mirror_seqs_q4");
    } else if (kv_mode == kQsaSegK8V4) {
        if ((kv_dim & 31) != 0 || L.n_planes < 4 || !L.plane[0].dev || !L.plane[1].dev || !L.plane[2].dev ||
            !L.plane[3].dev || !L.plane[0].seq_host_chunks || !L.plane[1].seq_host_chunks ||
            !L.plane[2].seq_host_chunks) {
            throw std::invalid_argument("q4_hk_store_mirror_seqs(k8v4): invalid kv_dim or planes");
        }
        const int nb = kv_dim >> 5;
        const dim3 grid(static_cast<unsigned>((nb + 63) / 64), static_cast<unsigned>(rows), 2u);
        hk_store_mirror_seqs_k8v4_kernel<<<grid, 64, 0, st>>>(k, v, L, row_map, d_row_map, row_off, at, kv_dim, nb,
                                                              ring);
        checked("hk_store_mirror_seqs_k8v4");
    } else {
        throw std::invalid_argument("q4_hk_store_mirror_seqs: unknown kv_mode");
    }
}

void q4_hk_translate_shared_seqs(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows,
                                 int32_t* out_ids, const long long* at, int max_m_per_seq, int slack, int ring,
                                 int cache_base, int slots, int bypass, const uint32_t* d_seq_epoch,
                                 QsaSegRowMap row_map, const QsaSegRowMap* d_row_map, int row_off,
                                 const Q4HkBatchLayer& L, const Q4HkBatchScratch& S, void* stream) {
    if (rows <= 0) return;
    bool ok = rows <= kQsaSegMaxRows && sel_ids != nullptr && sel_count != nullptr && out_ids != nullptr &&
              at != nullptr && sel_cap > 0 && max_m_per_seq >= 1 && slack >= 0 &&
              ring >= 2 * slack + max_m_per_seq && ring > 0 &&
              cache_base >= L.n_seq * ring && L.n_seq > 0 && L.n_seq <= 255 && slots >= kWays &&
              (slots % kWays) == 0 && bypass >= 0 && d_seq_epoch != nullptr && L.ent != nullptr && L.n_planes >= 1 &&
              L.n_planes <= 4 && S.mark != nullptr && S.miss_blk != nullptr && S.miss_seq != nullptr &&
              S.miss_slot != nullptr && S.counters != nullptr && S.mark_stride > 0 &&
              (!d_row_map || (row_off >= 0 && row_off + rows <= kQsaSegMaxRows));
    for (int p = 0; ok && p < L.n_planes; ++p) {
        ok = L.plane[p].dev != nullptr && L.plane[p].seq_host_chunks != nullptr && L.plane[p].row_bytes > 0 &&
             (L.plane[p].conv != 0 || (L.plane[p].row_bytes % 16) == 0);
    }
    if (!ok) {
        throw std::invalid_argument("q4_hk_translate_shared_seqs: invalid geometry, alignment, or null pointers");
    }
    const int sets = slots / kWays;
    const int max_miss = rows * (sel_cap / 4 + 2);
    if (max_miss > S.miss_cap) {
        throw std::invalid_argument("q4_hk_translate_shared_seqs: max_miss exceeds scratch miss_cap");
    }

    cudaStream_t st = cs(stream);
    const dim3 grid_probe(static_cast<unsigned>((sel_cap + 255) / 256), static_cast<unsigned>(rows));
    hk_probe_shared_seqs_kernel<<<grid_probe, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, at, max_m_per_seq,
                                                            slack, ring, cache_base, sets, d_seq_epoch, row_map,
                                                            d_row_map, row_off, L.ent, L.n_seq, S);
    checked("hk_probe_shared_seqs");

    const int grid_fill = std::max(1, std::min(max_miss, 1024));
    hk_insert_fill_shared_seqs_kernel<<<static_cast<unsigned>(grid_fill), 128, 0, st>>>(
        slots, sets, bypass, cache_base, d_seq_epoch, L, S);
    checked("hk_insert_fill_shared_seqs");

    hk_resolve_shared_seqs_kernel<<<grid_probe, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, cache_base, row_map,
                                                              d_row_map, row_off, S);
    checked("hk_resolve_shared_seqs");

    const int grid_unmark = std::max(1, std::min((max_miss + 255) / 256, 256));
    hk_unmark_seqs_kernel<<<static_cast<unsigned>(grid_unmark), 256, 0, st>>>(S, rows);
    checked("hk_unmark_seqs");
}

}  // namespace strata::poly

#endif
