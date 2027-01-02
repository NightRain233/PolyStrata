// src/poly/qwen4_hostkv.cu - Opt-in Qwen4 host-resident attention K/V with a VRAM block cache (--kv-block-cache N).
//
// With --kv-resident N the attention caches keep only the last N cells in VRAM and every cell in pinned RAM.  QSA's decode
// reads at most 2,051 selected cells a layer, and consecutive steps select mostly the same blocks, so a small VRAM cache of
// 4-cell blocks serves almost every read.  This file keeps that cache on the device: no host gather, no stream sync.
//
// q4_hk_translate() takes the selected cell ids QSA's top-k wrote and rewrites each into a row of the layer's VRAM arrays:
//   a cell in the resident ring           -> cell % ring
//   a cell of a block in the cache        -> ring + 4 * slot + cell % 4
//   a cell of a block that is not (a miss) -> the block is first copied from the pinned mirror into a slot (the least
//                                             recently used way of its 32-way set that this call has not used; if all 32 are
//                                             in use, a bypass slot that is refilled every call), then as above.
// The attend kernels run unchanged on the translated ids (same cells, same order, same bytes: the same output bits).
//
// Entries are one 64-bit word each, (age << 32) | (block + 1), so a claim is one atomicCAS with no window between the tag and
// the age.  CUDA and HIP.  SYCL builds get stubs that throw; Metal builds do not compile this file (the engine does not call it there).
#include "hk_chunked_mirror.hpp"
#include "qwen4_kernels.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
#include <cuda_fp16.h>
#endif
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
namespace {

inline cudaStream_t cs(void* s) { return (cudaStream_t) s; }

void checked(const char* what) {
    if (const cudaError_t e = cudaGetLastError(); e != cudaSuccess)
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(e));
}

constexpr int kWays = 32;

// The scratch's `counters` (16 ints): [0..3] and [4..7] two sets of per-call counters (misses, bypass slots used), the set of the
// clock's parity in use and the other zeroed by the call for the next one; [8..9] misses and [10..11] bypass slots of the whole
// run (64 bits); [12] the clock, kept on the card so that a recorded graph's replays tick it; [13] the clock the running call
// read; [14..15] calls of the whole run (64 bits).
__device__ __forceinline__ uint32_t hk_clock(const int32_t* c) { return *reinterpret_cast<const volatile uint32_t*>(c + 12); }

__device__ __forceinline__ uint32_t ent_tag(uint64_t e) { return (uint32_t) e; }
__device__ __forceinline__ uint32_t ent_age(uint64_t e) { return (uint32_t) (e >> 32); }

// One thread a selected cell.  Ring cells and cache hits are translated here; a miss is recorded once a block.
__global__ void hk_probe_kernel(const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                                int32_t* __restrict__ out_ids, long long ring_lo_host, const long long* at, int n_call, int slack,
                                int ring, int sets, uint64_t* ent, int32_t* mark, int32_t* miss_blk, int32_t* counters_base,
                                int miss_cap) {
    const uint32_t clk = hk_clock(counters_base);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) counters_base[13] = (int32_t) clk;
    int32_t* counters = counters_base + 4 * (clk & 1u);
    unsigned long long* total_miss = reinterpret_cast<unsigned long long*>(counters_base + 8);
    // the newest cells are in the ring: from the device's position when the call is recorded, else the host's
    const long long ring_lo = at ? max(0LL, *at + n_call - ring + slack) : ring_lo_host;
    const int row = blockIdx.y;
    const int n = sel_count[row];
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const int cell = sel_ids[(size_t) row * sel_cap + j];
    int32_t* o = out_ids + (size_t) row * sel_cap + j;
    if (cell < 0) {
        *o = cell;
        return;
    }
    if ((long long) cell >= ring_lo) {
        *o = cell % ring;
        return;
    }
    const int blk = cell >> 2;
    const uint32_t want = (uint32_t) blk + 1u;
    const int set = blk % sets;
    uint64_t* base = ent + (size_t) set * kWays;
    for (int w = 0; w < kWays; ++w) {
        const uint64_t e = base[w];
        if (ent_tag(e) == want) {
            // used by this call: the insert kernel will not take it
            atomicMax((unsigned long long*) &base[w], ((unsigned long long) clk << 32) | want);
            *o = ring + (set * kWays + w) * 4 + (cell & 3);
            return;
        }
    }
    *o = -2;
    if (atomicCAS(&mark[blk], 0, -1) == 0) {
        const int i = atomicAdd(&counters[0], 1);
        atomicAdd(total_miss, 1ull);
        if (i >= miss_cap) __trap();   // more distinct blocks than the scratch holds: stop, never write past it
        miss_blk[i] = blk;
        mark[blk] = i + 1;
    }
}

// One warp: claim a way of `set` (or a bypass slot) with pre-encoded 32-bit `want`. Returns the slot in every lane.
__device__ __forceinline__ int hk_claim_tag(int slots, int bypass, uint32_t clk, uint64_t* ent, int set, uint32_t want,
                                            int32_t* counters, unsigned long long* total_bypass) {
    uint64_t* base = ent + (size_t) set * kWays;
    const int lane = threadIdx.x & 31;
    for (int attempt = 0; attempt < 64; ++attempt) {
        const uint64_t e = base[lane];
        const bool evictable = ent_age(e) < clk;   // empty entries have age 0 and clk >= 1
        unsigned long long key = evictable ? (((unsigned long long) ent_age(e) << 5) | (unsigned) lane) : ~0ull;
        for (int d = 16; d > 0; d >>= 1) {
            const unsigned long long other = __shfl_down_sync(0xffffffffu, key, d);
            key = other < key ? other : key;
        }
        key = __shfl_sync(0xffffffffu, key, 0);
        if (key == ~0ull) {
            int slot = 0;
            if (lane == 0) {
                const int b = atomicAdd(&counters[1], 1);
                if (b >= bypass) __trap();   // no slot left for this call: stop (a wrong K/V row must never be attended to)
                atomicAdd(total_bypass, 1ull);
                slot = slots + b;
            }
            return __shfl_sync(0xffffffffu, slot, 0);
        }
        const int v = (int) (key & 31);
        const unsigned long long old = __shfl_sync(0xffffffffu, (unsigned long long) e, v);
        int won = 0;
        if (lane == v)
            won = atomicCAS((unsigned long long*) &base[v], old, ((unsigned long long) clk << 32) | want) == old;
        won = __shfl_sync(0xffffffffu, won, v);
        if (won) return set * kWays + v;
    }
    if (lane == 0) __trap();   // 64 lost claims in a row: not reachable with a sane cache; stop rather than guess
    return 0;
}

// One warp: claim a way of the block's set (or a bypass slot).  Returns the slot (the same in every lane).
__device__ __forceinline__ int hk_claim(int slots, int sets, int bypass, uint32_t clk, uint64_t* ent, int blk, int32_t* counters,
                                        unsigned long long* total_bypass) {
    return hk_claim_tag(slots, bypass, clk, ent, blk % sets, (uint32_t) blk + 1u, counters, total_bypass);
}

__device__ __forceinline__ void copy_vec16(void* dst, const void* src, size_t bytes, int tid, int nthr) {
    uint4* d = reinterpret_cast<uint4*>(dst);
    const uint4* s = reinterpret_cast<const uint4*>(src);
    for (size_t v = (size_t) tid; v < bytes / 16; v += (size_t) nthr) d[v] = s[v];
}

// One CTA a missing block: its first warp claims a slot, then all of its threads copy the block's 4 cells' K and V codes and
// scales from the pinned mirror into the slot's rows.
__global__ void hk_insert_fill_kernel(int slots, int sets, int bypass, uint64_t* ent, const int32_t* miss_blk,
                                      int32_t* miss_slot, int32_t* counters_base, int ring, Q4HkLayer L) {
    __shared__ int s_slot;
    const uint32_t clk = hk_clock(counters_base);
    int32_t* counters = counters_base + 4 * (clk & 1u);
    unsigned long long* total_bypass = reinterpret_cast<unsigned long long*>(counters_base + 10);
    const int i = blockIdx.x;
    if (i >= counters[0]) return;   // uniform over the block
    if (threadIdx.x < 32) {
        const int slot = hk_claim(slots, sets, bypass, clk, ent, miss_blk[i], counters, total_bypass);
        if (threadIdx.x == 0) {
            miss_slot[i] = slot;
            s_slot = slot;
        }
    }
    __syncthreads();
    const size_t dr = (size_t) ring + (size_t) s_slot * 4, sr = (size_t) miss_blk[i] * 4;
    for (int p = 0; p < L.n_planes; ++p) {
        const int rb = L.plane[p].row_bytes;
        if (L.plane[p].conv == 0) {
            copy_vec16(L.plane[p].dev + dr * rb, L.plane[p].host + sr * rb, (size_t) 4 * rb, threadIdx.x, blockDim.x);
            continue;
        }
        // Q4_0 rows (18 bytes a block: fp16 scale, 16 bytes of nibbles, element j in the low nibble of byte j, j + 16 in the high one)
        // to the ring's Q8_0 rows: as dequant_q4_to_q8() does
        const int hrb = L.plane[p].host_row_bytes;
        if (L.plane[p].conv == 1) {   // codes: rb = kvw
            for (int i = threadIdx.x; i < 4 * rb; i += blockDim.x) {
                const int row = i / rb, el = i % rb, j = el & 31;
                const uint8_t byte = L.plane[p].host[(sr + row) * hrb + (size_t) (el >> 5) * 18 + 2 + (j & 15)];
                reinterpret_cast<int8_t*>(L.plane[p].dev)[(dr + row) * rb + el] = (int8_t) ((int) (j < 16 ? (byte & 0x0F) : (byte >> 4)) - 8);
            }
        } else {   // scales: rb = nb * 2
            const int nb = rb / 2;
            for (int i = threadIdx.x; i < 4 * nb; i += blockDim.x) {
                const int row = i / nb, b = i % nb;
                const uint8_t* blk = L.plane[p].host + (sr + row) * hrb + (size_t) b * 18;
                reinterpret_cast<uint16_t*>(L.plane[p].dev)[(dr + row) * nb + b] = (uint16_t) (blk[0] | (blk[1] << 8));
            }
        }
    }
}

// The cells that missed: their blocks have slots now.
__global__ void hk_resolve_kernel(const int32_t* __restrict__ sel_ids, int sel_cap, const int32_t* __restrict__ sel_count,
                                  int32_t* __restrict__ out_ids, int ring, const int32_t* __restrict__ mark,
                                  const int32_t* __restrict__ miss_slot) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= sel_count[row]) return;
    int32_t* o = out_ids + (size_t) row * sel_cap + j;
    if (*o != -2) return;
    const int cell = sel_ids[(size_t) row * sel_cap + j];
    *o = ring + miss_slot[mark[cell >> 2] - 1] * 4 + (cell & 3);
}

// The call's marks cleared; the counters of the next call (the other set) zeroed; the clock ticked.
__global__ void hk_unmark_kernel(int32_t* mark, const int32_t* miss_blk, int32_t* counters_base) {
    const uint32_t clk = (uint32_t) counters_base[13];   // what the call's probe kernel read
    const int32_t* counters = counters_base + 4 * (clk & 1u);
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.x == 0) {
        if (threadIdx.x < 4) counters_base[4 * ((clk & 1u) ^ 1u) + threadIdx.x] = 0;
        if (threadIdx.x == 0) {
            counters_base[12] = (int32_t) (clk + 1u);
            *reinterpret_cast<unsigned long long*>(counters_base + 14) += 1ull;
        }
    }
    if (i < counters[0]) mark[miss_blk[i]] = 0;
}

// out = *at + off: the device's position of a later piece of a call that the cache takes in pieces (a recorded graph cannot add on the host).
__global__ void hk_at_add_kernel(const long long* at, int off, long long* out) { *out = *at + off; }

// Sets the scratch for the first call (the totals stay): empty counters, the clock 1.
__global__ void hk_reset_kernel(int32_t* counters_base) {
    const int t = threadIdx.x;
    if (t < 8 || t == 13) counters_base[t] = 0;
    if (t == 12) counters_base[12] = 1;
}

// The newest rows of a recorded step go to the pinned mirror, from the ring where the store put them: a kernel, not a copy, for the
// copy's host address would be fixed in the recording.  One CTA a row.
__global__ void hk_mirror_kernel(const long long* at, long long pos_host, int ring, Q4HkLayer L) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) (cell % ring);
    for (int p = 0; p < L.n_planes; ++p) {
        const int rb = L.plane[p].row_bytes;
        copy_vec16(const_cast<uint8_t*>(L.plane[p].host) + (size_t) cell * rb, L.plane[p].dev + r * rb, (size_t) rb, threadIdx.x,
                   blockDim.x);   // (the mirror is written here; the fill reads it)
    }
}

// A recorded Q4_0 step.  One CTA a row: the Q4_0 row goes to the pinned mirror at its cell, and as Q8_0 into the ring.
__global__ void hk_q4_store_kernel(const block_q4_0* __restrict__ stage_k, const block_q4_0* __restrict__ stage_v, const long long* at,
                                   long long pos_host, int ring, int kvw, int8_t* k_codes, uint16_t* k_scales, int8_t* v_codes,
                                   uint16_t* v_scales, uint8_t* h_k_q4, uint8_t* h_v_q4) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) (cell % ring);
    const int nb = kvw / 32;
    const size_t q4row = (size_t) nb * sizeof(block_q4_0);
    for (int w = 0; w < 2; ++w) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(w == 0 ? stage_k : stage_v) + (size_t) blockIdx.x * q4row;
        uint8_t* host = (w == 0 ? h_k_q4 : h_v_q4) + (size_t) cell * q4row;
        int8_t* codes = (w == 0 ? k_codes : v_codes) + r * kvw;
        uint16_t* scales = (w == 0 ? k_scales : v_scales) + r * nb;
        for (int i = threadIdx.x; i < (int) q4row; i += blockDim.x) host[i] = src[i];
        for (int i = threadIdx.x; i < kvw; i += blockDim.x) {
            const int j = i & 31;
            const uint8_t byte = src[(size_t) (i >> 5) * 18 + 2 + (j & 15)];
            codes[i] = (int8_t) ((int) (j < 16 ? (byte & 0x0F) : (byte >> 4)) - 8);
        }
        for (int b = threadIdx.x; b < nb; b += blockDim.x) scales[b] = (uint16_t) (src[(size_t) b * 18] | (src[(size_t) b * 18 + 1] << 8));
    }
}

// Multi-sequence shared block-cache probe: epoch read from device-side `d_epoch` for graph-safe reuse.
__global__ void hk_probe_shared_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                       const int32_t* __restrict__ sel_count, int32_t* __restrict__ out_ids,
                                       long long ring_lo_host, const long long* at, int n_call, int slack,
                                       int ring, int ring_base, int cache_base, int sets, const uint32_t* d_epoch,
                                       uint64_t* ent, int32_t* mark, int32_t* miss_blk, int32_t* counters_base,
                                       int miss_cap) {
    const uint32_t clk = hk_clock(counters_base);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) counters_base[13] = (int32_t) clk;
    int32_t* counters = counters_base + 4 * (clk & 1u);
    unsigned long long* total_miss = reinterpret_cast<unsigned long long*>(counters_base + 8);
    const long long ring_lo = at ? max(0LL, *at + n_call - ring + slack) : ring_lo_host;
    const int row = blockIdx.y;
    const int n = sel_count[row];
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const int cell = sel_ids[(size_t) row * sel_cap + j];
    int32_t* o = out_ids + (size_t) row * sel_cap + j;
    if (cell < 0) {
        *o = cell;
        return;
    }
    if ((long long) cell >= ring_lo) {
        *o = ring_base + (cell % ring);
        return;
    }
    const int blk = cell >> 2;
    if ((uint32_t) blk >= kHkBlkMask) __trap();
    const uint32_t ep = *d_epoch;
    const uint32_t want = hk_pack_shared_tag(ep, (uint32_t) blk);
    const int set = hk_shared_set((uint32_t) blk, ep, sets);
    uint64_t* base = ent + (size_t) set * kWays;
    for (int w = 0; w < kWays; ++w) {
        const uint64_t e = base[w];
        if (ent_tag(e) == want) {
            atomicMax((unsigned long long*) &base[w], ((unsigned long long) clk << 32) | want);
            *o = cache_base + (set * kWays + w) * 4 + (cell & 3);
            return;
        }
    }
    *o = -2;
    if (atomicCAS(&mark[blk], 0, -1) == 0) {
        const int i = atomicAdd(&counters[0], 1);
        atomicAdd(total_miss, 1ull);
        if (i >= miss_cap) __trap();
        miss_blk[i] = blk;
        mark[blk] = i + 1;
    }
}

// Multi-sequence shared block-cache insert & fill from 8192-row chunked pinned host mirror.
__global__ void hk_insert_fill_shared_kernel(int slots, int sets, int bypass, uint64_t* ent, const int32_t* miss_blk,
                                             int32_t* miss_slot, int32_t* counters_base, int cache_base,
                                             const uint32_t* d_epoch, Q4HkSharedLayer L) {
    __shared__ int s_slot;
    const uint32_t clk = hk_clock(counters_base);
    int32_t* counters = counters_base + 4 * (clk & 1u);
    unsigned long long* total_bypass = reinterpret_cast<unsigned long long*>(counters_base + 10);
    const int i = blockIdx.x;
    if (i >= counters[0]) return;   // uniform over the block
    const int blk = miss_blk[i];
    if (threadIdx.x < 32) {
        const uint32_t ep = *d_epoch;
        const uint32_t want = hk_pack_shared_tag(ep, (uint32_t) blk);
        const int set = hk_shared_set((uint32_t) blk, ep, sets);
        const int slot = hk_claim_tag(slots, bypass, clk, ent, set, want, counters, total_bypass);
        if (threadIdx.x == 0) {
            miss_slot[i] = slot;
            s_slot = slot;
        }
    }
    __syncthreads();
    const size_t dr = (size_t) cache_base + (size_t) s_slot * 4;
    const size_t sr = (size_t) blk * 4;
    const size_t chunk_idx = sr >> kHkChunkShift;
    const size_t row_in_chunk = sr & (size_t) (kHkChunkRows - 1);
    for (int p = 0; p < L.n_planes; ++p) {
        const int rb = L.plane[p].row_bytes;
        const uint8_t* chunk_ptr = L.plane[p].host_chunks[chunk_idx];
        if (L.plane[p].conv == 0) {
            copy_vec16(L.plane[p].dev + dr * rb, chunk_ptr + row_in_chunk * rb, (size_t) 4 * rb, threadIdx.x,
                       blockDim.x);
            continue;
        }
        const int hrb = L.plane[p].host_row_bytes;
        if (L.plane[p].conv == 1) {   // codes: rb = kvw
            for (int t = threadIdx.x; t < 4 * rb; t += blockDim.x) {
                const int row = t / rb, el = t % rb, j = el & 31;
                const uint8_t byte = chunk_ptr[(row_in_chunk + row) * hrb + (size_t) (el >> 5) * 18 + 2 + (j & 15)];
                reinterpret_cast<int8_t*>(L.plane[p].dev)[(dr + row) * rb + el] =
                    (int8_t) ((int) (j < 16 ? (byte & 0x0F) : (byte >> 4)) - 8);
            }
        } else {   // scales: rb = nb * 2
            const int nb = rb / 2;
            for (int t = threadIdx.x; t < 4 * nb; t += blockDim.x) {
                const int row = t / nb, b = t % nb;
                const uint8_t* blk_p = chunk_ptr + (row_in_chunk + row) * hrb + (size_t) b * 18;
                reinterpret_cast<uint16_t*>(L.plane[p].dev)[(dr + row) * nb + b] =
                    (uint16_t) (blk_p[0] | (blk_p[1] << 8));
            }
        }
    }
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
// Overflow-safe variant of hk_claim_tag: sets counters[2] = 1 and returns -1 on bypass exhaustion or 64 lost retries.
__device__ __forceinline__ int hk_claim_tag_try(int slots, int bypass, uint32_t clk, uint64_t* ent, int set,
                                                uint32_t want, int32_t* counters, unsigned long long* total_bypass) {
    uint64_t* base = ent + (size_t) set * kWays;
    const int lane = threadIdx.x & 31;
    for (int attempt = 0; attempt < 64; ++attempt) {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 350
        const uint64_t e = static_cast<uint64_t>(__ldcg(reinterpret_cast<const unsigned long long*>(&base[lane])));
#else
        const uint64_t e = *reinterpret_cast<const volatile uint64_t*>(&base[lane]);
#endif
        const bool evictable = ent_age(e) < clk;
        unsigned long long key = evictable ? (((unsigned long long) ent_age(e) << 5) | (unsigned) lane) : ~0ull;
        for (int d = 16; d > 0; d >>= 1) {
            const unsigned long long other = __shfl_down_sync(0xffffffffu, key, d);
            key = other < key ? other : key;
        }
        key = __shfl_sync(0xffffffffu, key, 0);
        if (key == ~0ull) {
            int slot = -1;
            if (lane == 0) {
                const int b = atomicAdd(&counters[1], 1);
                if (b >= bypass) {
                    atomicExch(&counters[2], 1);
                    slot = -1;
                } else {
                    atomicAdd(total_bypass, 1ull);
                    slot = slots + b;
                }
            }
            return __shfl_sync(0xffffffffu, slot, 0);
        }
        const int v = (int) (key & 31);
        const unsigned long long old = __shfl_sync(0xffffffffu, (unsigned long long) e, v);
        int won = 0;
        if (lane == v)
            won = atomicCAS((unsigned long long*) &base[v], old, ((unsigned long long) clk << 32) | want) == old;
        won = __shfl_sync(0xffffffffu, won, v);
        if (won) return set * kWays + v;
    }
    if (lane == 0) atomicExch(&counters[2], 1);
    return -1;
}

// Overflow-safe shared block-cache probe: never calls __trap() and leaves no dangling mark[blk] == -1 on miss_cap overflow.
__global__ void hk_probe_shared_try_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                           const int32_t* __restrict__ sel_count, int32_t* __restrict__ out_ids,
                                           long long ring_lo_host, int ring, int ring_base, int cache_base, int sets,
                                           const uint32_t* d_epoch, uint64_t* ent, int32_t* mark, int32_t* miss_blk,
                                           int32_t* counters_base, int miss_cap) {
    const uint32_t clk = hk_clock(counters_base);
    if (blockIdx.x == 0 && blockIdx.y == 0 && threadIdx.x == 0) counters_base[13] = (int32_t) clk;
    int32_t* counters = counters_base + 4 * (clk & 1u);
    unsigned long long* total_miss = reinterpret_cast<unsigned long long*>(counters_base + 8);
    const int row = blockIdx.y;
    const int n = sel_count[row];
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    const int cell = sel_ids[(size_t) row * sel_cap + j];
    int32_t* o = out_ids + (size_t) row * sel_cap + j;
    if (cell < 0) {
        *o = cell;
        return;
    }
    if ((long long) cell >= ring_lo_host) {
        *o = ring_base + (cell % ring);
        return;
    }
    const int blk = cell >> 2;
    if ((uint32_t) blk >= kHkBlkMask) {
        atomicExch(&counters[2], 1);
        return;
    }
    const uint32_t ep = *d_epoch;
    const uint32_t want = hk_pack_shared_tag(ep, (uint32_t) blk);
    const int set = hk_shared_set((uint32_t) blk, ep, sets);
    uint64_t* base = ent + (size_t) set * kWays;
    for (int w = 0; w < kWays; ++w) {
        const uint64_t e = base[w];
        if (ent_tag(e) == want) {
            atomicMax((unsigned long long*) &base[w], ((unsigned long long) clk << 32) | want);
            *o = cache_base + (set * kWays + w) * 4 + (cell & 3);
            return;
        }
    }
    *o = -2;
    if (atomicAdd(&counters[0], 0) >= miss_cap || atomicAdd(&counters[2], 0) != 0) {
        atomicExch(&counters[2], 1);
        return;
    }
    if (atomicCAS(&mark[blk], 0, -1) == 0) {
        const int i = atomicAdd(&counters[0], 1);
        if (i >= miss_cap) {
            atomicExch(&counters[2], 1);
            atomicExch(&mark[blk], 0);
            return;
        }
        atomicAdd(total_miss, 1ull);
        miss_blk[i] = blk;
        mark[blk] = i + 1;
    }
}

// Overflow-safe bounded grid-stride shared block-cache insert & fill.
__global__ void hk_insert_fill_shared_try_kernel(int slots, int sets, int bypass, uint64_t* ent,
                                                 const int32_t* miss_blk, int32_t* miss_slot, int32_t* counters_base,
                                                 int cache_base, const uint32_t* d_epoch, Q4HkSharedLayer L,
                                                 int miss_cap) {
    __shared__ int s_slot;
    __shared__ int s_abort;
    const uint32_t clk = hk_clock(counters_base);
    int32_t* counters = counters_base + 4 * (clk & 1u);
    if (threadIdx.x == 0) s_abort = *reinterpret_cast<const volatile int32_t*>(counters + 2);
    __syncthreads();
    if (s_abort != 0) return;   // CTA-uniform
    unsigned long long* total_bypass = reinterpret_cast<unsigned long long*>(counters_base + 10);
    const int n_miss = min(counters[0], miss_cap);
    for (int i = blockIdx.x; i < n_miss; i += gridDim.x) {
        const int blk = miss_blk[i];
        if (threadIdx.x < 32) {
            int slot = -1;
            int abort = 0;
            if (threadIdx.x == 0) abort = *reinterpret_cast<const volatile int32_t*>(counters + 2);
            abort = __shfl_sync(0xffffffffu, abort, 0);
            if (abort == 0) {
                const uint32_t ep = *d_epoch;
                const uint32_t want = hk_pack_shared_tag(ep, (uint32_t) blk);
                const int set = hk_shared_set((uint32_t) blk, ep, sets);
                slot = hk_claim_tag_try(slots, bypass, clk, ent, set, want, counters, total_bypass);
            }
            if (threadIdx.x == 0) {
                miss_slot[i] = slot;
                s_slot = slot;
            }
        }
        __syncthreads();
        if (s_slot >= 0) {
            const size_t dr = (size_t) cache_base + (size_t) s_slot * 4;
            const size_t sr = (size_t) blk * 4;
            const size_t chunk_idx = sr >> kHkChunkShift;
            const size_t row_in_chunk = sr & (size_t) (kHkChunkRows - 1);
            for (int p = 0; p < L.n_planes; ++p) {
                const int rb = L.plane[p].row_bytes;
                const uint8_t* chunk_ptr = L.plane[p].host_chunks[chunk_idx];
                if (L.plane[p].conv == 0) {
                    copy_vec16(L.plane[p].dev + dr * rb, chunk_ptr + row_in_chunk * rb, (size_t) 4 * rb, threadIdx.x,
                               blockDim.x);
                    continue;
                }
                const int hrb = L.plane[p].host_row_bytes;
                if (L.plane[p].conv == 1) {   // codes: rb = kvw
                    for (int t = threadIdx.x; t < 4 * rb; t += blockDim.x) {
                        const int row = t / rb, el = t % rb, j = el & 31;
                        const uint8_t byte =
                            chunk_ptr[(row_in_chunk + row) * hrb + (size_t) (el >> 5) * 18 + 2 + (j & 15)];
                        reinterpret_cast<int8_t*>(L.plane[p].dev)[(dr + row) * rb + el] =
                            (int8_t) ((int) (j < 16 ? (byte & 0x0F) : (byte >> 4)) - 8);
                    }
                } else {   // scales: rb = nb * 2
                    const int nb = rb / 2;
                    for (int t = threadIdx.x; t < 4 * nb; t += blockDim.x) {
                        const int row = t / nb, b = t % nb;
                        const uint8_t* blk_p = chunk_ptr + (row_in_chunk + row) * hrb + (size_t) b * 18;
                        reinterpret_cast<uint16_t*>(L.plane[p].dev)[(dr + row) * nb + b] =
                            (uint16_t) (blk_p[0] | (blk_p[1] << 8));
                    }
                }
            }
        }
        __syncthreads();
    }
}

// Clamped grid-stride unmark that clears marks[0..min(counters[0], miss_cap)-1], zeros the next parity set, and ticks clk.
__global__ void hk_unmark_try_kernel(int32_t* mark, const int32_t* miss_blk, int32_t* counters_base,
                                     int miss_cap, int count_call) {
    const uint32_t clk = (uint32_t) counters_base[13];
    const int32_t* counters = counters_base + 4 * (clk & 1u);
    const int n_miss = min(counters[0], miss_cap);
    if (blockIdx.x == 0) {
        if (threadIdx.x < 4) counters_base[4 * ((clk & 1u) ^ 1u) + threadIdx.x] = 0;
        if (threadIdx.x == 0) {
            counters_base[12] = (int32_t) (clk + 1u);
            if (count_call) *reinterpret_cast<unsigned long long*>(counters_base + 14) += 1ull;
        }
    }
    const int tid = (int) blockIdx.x * (int) blockDim.x + (int) threadIdx.x;
    const int stride = (int) gridDim.x * (int) blockDim.x;
    for (int i = tid; i < n_miss; i += stride) mark[miss_blk[i]] = 0;
}
#endif

__global__ void hk_resolve_shared_kernel(const int32_t* __restrict__ sel_ids, int sel_cap,
                                         const int32_t* __restrict__ sel_count, int32_t* __restrict__ out_ids,
                                         int cache_base, const int32_t* __restrict__ mark,
                                         const int32_t* __restrict__ miss_slot) {
    const int row = blockIdx.y;
    const int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= sel_count[row]) return;
    int32_t* o = out_ids + (size_t) row * sel_cap + j;
    if (*o != -2) return;
    const int cell = sel_ids[(size_t) row * sel_cap + j];
    *o = cache_base + miss_slot[mark[cell >> 2] - 1] * 4 + (cell & 3);
}

__global__ void hk_mirror_chunked_kernel(const long long* at, long long pos_host, int ring, int ring_base,
                                         Q4HkSharedLayer L) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) ring_base + (size_t) (cell % ring);
    const size_t chunk_idx = (size_t) (cell >> kHkChunkShift);
    const size_t row_in_chunk = (size_t) (cell & (kHkChunkRows - 1));
    for (int p = 0; p < L.n_planes; ++p) {
        const int rb = L.plane[p].row_bytes;
        uint8_t* dst = L.plane[p].host_chunks[chunk_idx] + row_in_chunk * rb;
        copy_vec16(dst, L.plane[p].dev + r * rb, (size_t) rb, threadIdx.x, blockDim.x);
    }
}

__global__ void hk_q4_store_chunked_kernel(const block_q4_0* __restrict__ stage_k,
                                           const block_q4_0* __restrict__ stage_v, const long long* at,
                                           long long pos_host, int ring, int ring_base, int kvw, int8_t* k_codes,
                                           uint16_t* k_scales, int8_t* v_codes, uint16_t* v_scales,
                                           uint8_t* const* h_k_q4_chunks, uint8_t* const* h_v_q4_chunks) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) ring_base + (size_t) (cell % ring);
    const size_t chunk_idx = (size_t) (cell >> kHkChunkShift);
    const size_t row_in_chunk = (size_t) (cell & (kHkChunkRows - 1));
    const int nb = kvw / 32;
    const size_t q4row = (size_t) nb * sizeof(block_q4_0);
    for (int w = 0; w < 2; ++w) {
        const uint8_t* src = reinterpret_cast<const uint8_t*>(w == 0 ? stage_k : stage_v) + (size_t) blockIdx.x * q4row;
        uint8_t* host = (w == 0 ? h_k_q4_chunks : h_v_q4_chunks)[chunk_idx] + row_in_chunk * q4row;
        int8_t* codes = (w == 0 ? k_codes : v_codes) + r * kvw;
        uint16_t* scales = (w == 0 ? k_scales : v_scales) + r * nb;
        for (int i = threadIdx.x; i < (int) q4row; i += blockDim.x) host[i] = src[i];
        for (int i = threadIdx.x; i < kvw; i += blockDim.x) {
            const int j = i & 31;
            const uint8_t byte = src[(size_t) (i >> 5) * 18 + 2 + (j & 15)];
            codes[i] = (int8_t) ((int) (j < 16 ? (byte & 0x0F) : (byte >> 4)) - 8);
        }
        for (int b = threadIdx.x; b < nb; b += blockDim.x)
            scales[b] = (uint16_t) (src[(size_t) b * 18] | (src[(size_t) b * 18 + 1] << 8));
    }
}

// Exact Q8_0 finite-scale guard matching kernels.cu (kv_q8_clamp_scale / kv_q8_quant_rint).
__device__ __forceinline__ float hk_q8_clamp_scale(float amax) {
    constexpr float kMaxScale = 515.5f;  // floor_fp16(65504.0f / 127.0f)
    if (!(amax > 0.0f)) return 0.0f;
    return fminf(amax / 127.0f, kMaxScale);
}

__device__ __forceinline__ int8_t hk_q8_quant_rint(float v, float id) {
    if (isnan(v)) return 0;
    float q = rintf(v * id);
    q = fminf(fmaxf(q, -127.0f), 127.0f);
    return (int8_t) q;
}

__device__ __forceinline__ uint32_t hk_pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (uint32_t) (uint8_t) a | ((uint32_t) (uint8_t) b << 8) |
           ((uint32_t) (uint8_t) c << 16) | ((uint32_t) (uint8_t) d << 24);
}

__device__ __forceinline__ uint8_t hk_k8v4_v_nibble(float val, float id) {
    if (!isfinite(val)) return 8u;
    const float s = fminf(fmaxf(val * id + 8.5f, 0.0f), 15.0f);
    return (uint8_t) __float2int_rz(s);
}

__device__ __forceinline__ void hk_k8v4_quant_row(const float* k_row, const float* v_row, int nb,
                                                  int8_t* k_codes_row, uint16_t* k_scales_row,
                                                  int8_t* v_codes_row, uint16_t* v_scales_row,
                                                  int8_t* hk_codes_row, uint16_t* hk_scales_row,
                                                  uint8_t* hv_q4_row) {
    // kvw is a multiple of 32 and all VRAM / pinned-host base pointers are >= 256-byte aligned, so every
    // 32-byte code block (row * kvw + blk * 32) is 32-byte aligned (safe for 16-byte uint4 stores) and
    // every 18-byte block_q4_0 is 2-byte aligned (safe for uint16_t stores).
    for (int idx = (int) threadIdx.x; idx < 2 * nb; idx += (int) blockDim.x) {
        if (idx < nb) {
            const int blk = idx;
            const float* xr = k_row + (size_t) blk * 32;
            float amax = 0.0f;
#pragma unroll
            for (int j = 0; j < 32; ++j) amax = fmaxf(amax, fabsf(xr[j]));
            const float d = hk_q8_clamp_scale(amax);
            const float id = d > 0.0f ? 1.0f / d : 0.0f;
            const uint16_t d_bits = __half_as_ushort(__float2half(d));
            k_scales_row[blk] = d_bits;
            if (hk_scales_row) hk_scales_row[blk] = d_bits;
            int8_t q[32];
#pragma unroll
            for (int j = 0; j < 32; ++j) q[j] = hk_q8_quant_rint(xr[j], id);
            const uint4 v0 = make_uint4(hk_pack_i8x4(q[0], q[1], q[2], q[3]),
                                        hk_pack_i8x4(q[4], q[5], q[6], q[7]),
                                        hk_pack_i8x4(q[8], q[9], q[10], q[11]),
                                        hk_pack_i8x4(q[12], q[13], q[14], q[15]));
            const uint4 v1 = make_uint4(hk_pack_i8x4(q[16], q[17], q[18], q[19]),
                                        hk_pack_i8x4(q[20], q[21], q[22], q[23]),
                                        hk_pack_i8x4(q[24], q[25], q[26], q[27]),
                                        hk_pack_i8x4(q[28], q[29], q[30], q[31]));
            uint4* cr4 = reinterpret_cast<uint4*>(k_codes_row + (size_t) blk * 32);
            cr4[0] = v0;
            cr4[1] = v1;
            if (hk_codes_row) {
                uint4* hcr4 = reinterpret_cast<uint4*>(hk_codes_row + (size_t) blk * 32);
                hcr4[0] = v0;
                hcr4[1] = v1;
            }
        } else {
            const int blk = idx - nb;
            const float* xr = v_row + (size_t) blk * 32;
            float amax = 0.0f, mval = 0.0f;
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
            v_scales_row[blk] = d_bits;
            int8_t vc[32];
            uint8_t nib[16];
#pragma unroll
            for (int j = 0; j < 16; ++j) {
                const uint8_t c0 = hk_k8v4_v_nibble(xr[j], id);
                const uint8_t c1 = hk_k8v4_v_nibble(xr[j + 16], id);
                vc[j] = (int8_t) ((int) c0 - 8);
                vc[j + 16] = (int8_t) ((int) c1 - 8);
                nib[j] = (uint8_t) (c0 | (c1 << 4));
            }
            uint4* cr4 = reinterpret_cast<uint4*>(v_codes_row + (size_t) blk * 32);
            cr4[0] = make_uint4(hk_pack_i8x4(vc[0], vc[1], vc[2], vc[3]),
                                hk_pack_i8x4(vc[4], vc[5], vc[6], vc[7]),
                                hk_pack_i8x4(vc[8], vc[9], vc[10], vc[11]),
                                hk_pack_i8x4(vc[12], vc[13], vc[14], vc[15]));
            cr4[1] = make_uint4(hk_pack_i8x4(vc[16], vc[17], vc[18], vc[19]),
                                hk_pack_i8x4(vc[20], vc[21], vc[22], vc[23]),
                                hk_pack_i8x4(vc[24], vc[25], vc[26], vc[27]),
                                hk_pack_i8x4(vc[28], vc[29], vc[30], vc[31]));
            if (hv_q4_row) {
                uint16_t* hb16 = reinterpret_cast<uint16_t*>(hv_q4_row + (size_t) blk * sizeof(block_q4_0));
                hb16[0] = d_bits;
#pragma unroll
                for (int j = 0; j < 8; ++j) {
                    hb16[1 + j] = (uint16_t) nib[2 * j] | ((uint16_t) nib[2 * j + 1] << 8);
                }
            }
        }
    }
}

__global__ void hk_k8v4_store_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                     const long long* __restrict__ at, long long pos_host, int ring, int kvw,
                                     int8_t* __restrict__ k_codes, uint16_t* __restrict__ k_scales,
                                     int8_t* __restrict__ v_codes, uint16_t* __restrict__ v_scales,
                                     uint8_t* __restrict__ h_k_codes, uint8_t* __restrict__ h_k_scales,
                                     uint8_t* __restrict__ h_v_q4) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) (cell % ring);
    const int nb = kvw >> 5;
    const size_t srow = (size_t) nb * sizeof(uint16_t);
    const size_t q4row = (size_t) nb * sizeof(block_q4_0);
    hk_k8v4_quant_row(k + (size_t) blockIdx.x * (size_t) kvw, v + (size_t) blockIdx.x * (size_t) kvw, nb,
                      k_codes + r * (size_t) kvw, k_scales + r * (size_t) nb,
                      v_codes + r * (size_t) kvw, v_scales + r * (size_t) nb,
                      h_k_codes ? reinterpret_cast<int8_t*>(h_k_codes + (size_t) cell * (size_t) kvw) : nullptr,
                      h_k_scales ? reinterpret_cast<uint16_t*>(h_k_scales + (size_t) cell * srow) : nullptr,
                      h_v_q4 ? (h_v_q4 + (size_t) cell * q4row) : nullptr);
}

__global__ void hk_k8v4_store_chunked_kernel(const float* __restrict__ k, const float* __restrict__ v,
                                             const long long* __restrict__ at, long long pos_host, int ring,
                                             int ring_base, int kvw, int8_t* __restrict__ k_codes,
                                             uint16_t* __restrict__ k_scales, int8_t* __restrict__ v_codes,
                                             uint16_t* __restrict__ v_scales,
                                             uint8_t* const* __restrict__ h_k_codes_chunks,
                                             uint8_t* const* __restrict__ h_k_scales_chunks,
                                             uint8_t* const* __restrict__ h_v_q4_chunks) {
    const long long cell = (at ? *at : pos_host) + blockIdx.x;
    const size_t r = (size_t) ring_base + (size_t) (cell % ring);
    const size_t chunk_idx = (size_t) (cell >> kHkChunkShift);
    const size_t row_in_chunk = (size_t) (cell & (kHkChunkRows - 1));
    const int nb = kvw >> 5;
    const size_t srow = (size_t) nb * sizeof(uint16_t);
    const size_t q4row = (size_t) nb * sizeof(block_q4_0);
    uint8_t* hkc = h_k_codes_chunks ? h_k_codes_chunks[chunk_idx] : nullptr;
    uint8_t* hks = h_k_scales_chunks ? h_k_scales_chunks[chunk_idx] : nullptr;
    uint8_t* hvq = h_v_q4_chunks ? h_v_q4_chunks[chunk_idx] : nullptr;
    hk_k8v4_quant_row(k + (size_t) blockIdx.x * (size_t) kvw, v + (size_t) blockIdx.x * (size_t) kvw, nb,
                      k_codes + r * (size_t) kvw, k_scales + r * (size_t) nb,
                      v_codes + r * (size_t) kvw, v_scales + r * (size_t) nb,
                      hkc ? reinterpret_cast<int8_t*>(hkc + row_in_chunk * (size_t) kvw) : nullptr,
                      hks ? reinterpret_cast<uint16_t*>(hks + row_in_chunk * srow) : nullptr,
                      hvq ? (hvq + row_in_chunk * q4row) : nullptr);
}

__global__ void hk_set_epoch_kernel(uint32_t* d_epoch, uint32_t val) { *d_epoch = val; }

}  // namespace

void q4_hk_q4_store(const block_q4_0* stage_k, const block_q4_0* stage_v, const long long* at, long long pos, int rows, int ring,
                    int kvw, int8_t* k_codes, uint16_t* k_scales, int8_t* v_codes, uint16_t* v_scales, uint8_t* h_k_q4,
                    uint8_t* h_v_q4, void* stream) {
    if (rows <= 0) return;
    hk_q4_store_kernel<<<rows, 128, 0, cs(stream)>>>(stage_k, stage_v, at, pos, ring, kvw, k_codes, k_scales, v_codes, v_scales, h_k_q4,
                                                     h_v_q4);
    checked("hk_q4_store");
}

void q4_hk_k8v4_store(const float* k, const float* v, const long long* at, long long pos, int rows, int ring,
                      int kvw, int8_t* k_codes, uint16_t* k_scales, int8_t* v_codes, uint16_t* v_scales,
                      uint8_t* h_k_codes, uint8_t* h_k_scales, uint8_t* h_v_q4, void* stream) {
    if (rows <= 0) return;
    if (kvw <= 0 || (kvw & 31) != 0 || ring <= 0)
        throw std::invalid_argument("q4_hk_k8v4_store: invalid kvw (must be multiple of 32) or ring");
    const int nb = kvw >> 5;
    const int threads = (2 * nb <= 32) ? 32 : ((2 * nb <= 64) ? 64 : 128);
    hk_k8v4_store_kernel<<<rows, threads, 0, cs(stream)>>>(k, v, at, pos, ring, kvw, k_codes, k_scales, v_codes,
                                                           v_scales, h_k_codes, h_k_scales, h_v_q4);
    checked("hk_k8v4_store");
}

void q4_hk_translate(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                     long long ring_lo, const long long* at, int n_call, int slack, int ring, int slots, int bypass,
                     const Q4HkLayer& L, const Q4HkScratch& S, void* stream) {
    if (rows <= 0) return;
    bool aligned = L.n_planes >= 1 && L.n_planes <= 4;
    for (int p = 0; aligned && p < L.n_planes; ++p) aligned = L.plane[p].row_bytes > 0 && (L.plane[p].conv != 0 || L.plane[p].row_bytes % 16 == 0);
    if (slots < kWays || slots % kWays != 0 || !aligned)
        throw std::invalid_argument("q4_hk_translate: slots must be a multiple of 32, 1 to 4 planes with rows of a multiple of 16 bytes");
    const int sets = slots / kWays;
    const int max_miss = rows * (sel_cap / 4 + 2);
    if (max_miss > S.miss_cap) throw std::invalid_argument("q4_hk_translate: more rows than the scratch holds");
    cudaStream_t st = cs(stream);
    const dim3 grid((unsigned) ((sel_cap + 255) / 256), (unsigned) rows);
    hk_probe_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, ring_lo, at, n_call, slack, ring, sets, L.ent, S.mark,
                                          S.miss_blk, S.counters, S.miss_cap);
    checked("hk_probe");
    hk_insert_fill_kernel<<<max_miss, 128, 0, st>>>(slots, sets, bypass, L.ent, S.miss_blk, S.miss_slot, S.counters, ring, L);
    checked("hk_insert_fill");
    hk_resolve_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, ring, S.mark, S.miss_slot);
    checked("hk_resolve");
    hk_unmark_kernel<<<(max_miss + 255) / 256, 256, 0, st>>>(S.mark, S.miss_blk, S.counters);
    checked("hk_unmark");
}

void q4_hk_mirror(const Q4HkLayer& L, const long long* at, long long pos, int rows, int ring, void* stream) {
    if (rows <= 0) return;
    hk_mirror_kernel<<<rows, 128, 0, cs(stream)>>>(at, pos, ring, L);
    checked("hk_mirror");
}

void q4_hk_at_add(const long long* at, int off, long long* out, void* stream) {
    hk_at_add_kernel<<<1, 1, 0, cs(stream)>>>(at, off, out);
    checked("hk_at_add");
}

void q4_hk_reset_counters(const Q4HkScratch& S, void* stream) {
    hk_reset_kernel<<<1, 16, 0, cs(stream)>>>(S.counters);
    checked("hk_reset");
}

void q4_hk_totals(const Q4HkScratch& S, unsigned long long* misses, unsigned long long* bypassed, unsigned long long* calls) {
    int32_t c[16] = {};
    if (cudaMemcpy(c, S.counters, sizeof(c), cudaMemcpyDeviceToHost) != cudaSuccess) checked("hk totals");
    *misses = *reinterpret_cast<unsigned long long*>(c + 8);
    *bypassed = *reinterpret_cast<unsigned long long*>(c + 10);
    *calls = *reinterpret_cast<unsigned long long*>(c + 14);
}

void q4_hk_clear(uint64_t* ent, int slots, void* stream) {
    if (cudaMemsetAsync(ent, 0, (size_t) slots * sizeof(uint64_t), cs(stream)) != cudaSuccess) checked("hk clear");
}

void q4_hk_translate_shared(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows, int32_t* out_ids,
                            long long ring_lo, const long long* at, int n_call, int slack, int ring, int ring_base,
                            int cache_base, int slots, int bypass, const uint32_t* d_epoch, const Q4HkSharedLayer& L,
                            const Q4HkScratch& S, void* stream) {
    if (rows <= 0) return;
    bool ok = ring > 0 && ring_base >= 0 && cache_base >= ring_base + ring && slots >= kWays && slots % kWays == 0 &&
              bypass >= 0 && d_epoch != nullptr && L.ent != nullptr && L.n_planes >= 1 && L.n_planes <= 4;
    for (int p = 0; ok && p < L.n_planes; ++p)
        ok = L.plane[p].dev != nullptr && L.plane[p].host_chunks != nullptr && L.plane[p].row_bytes > 0 &&
             (L.plane[p].conv != 0 || L.plane[p].row_bytes % 16 == 0);
    if (!ok)
        throw std::invalid_argument(
            "q4_hk_translate_shared: invalid ring/cache geometry, slots (multiple of 32), or unaligned planes");
    const int sets = slots / kWays;
    const int max_miss = rows * (sel_cap / 4 + 2);
    if (max_miss > S.miss_cap) throw std::invalid_argument("q4_hk_translate_shared: more rows than the scratch holds");
    cudaStream_t st = cs(stream);
    const dim3 grid((unsigned) ((sel_cap + 255) / 256), (unsigned) rows);
    hk_probe_shared_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, ring_lo, at, n_call, slack, ring,
                                                 ring_base, cache_base, sets, d_epoch, L.ent, S.mark, S.miss_blk,
                                                 S.counters, S.miss_cap);
    checked("hk_probe_shared");
    hk_insert_fill_shared_kernel<<<max_miss, 128, 0, st>>>(slots, sets, bypass, L.ent, S.miss_blk, S.miss_slot,
                                                           S.counters, cache_base, d_epoch, L);
    checked("hk_insert_fill_shared");
    hk_resolve_shared_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, cache_base, S.mark,
                                                   S.miss_slot);
    checked("hk_resolve_shared");
    hk_unmark_kernel<<<(max_miss + 255) / 256, 256, 0, st>>>(S.mark, S.miss_blk, S.counters);
    checked("hk_unmark");
}

#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
bool q4_hk_translate_shared_try(const int32_t* sel_ids, int sel_cap, const int32_t* sel_count, int rows,
                                int32_t* out_ids, long long ring_lo, const long long* at, int n_call, int slack,
                                int ring, int ring_base, int cache_base, int slots, int bypass,
                                const uint32_t* d_epoch, const Q4HkSharedLayer& L, const Q4HkScratch& S,
                                int32_t* h_counters, int* out_used_bypass, void* stream) {
    (void) n_call;
    (void) slack;
    if (rows <= 0) {
        if (out_used_bypass) *out_used_bypass = 0;
        return true;
    }
    bool ok = at == nullptr && sel_ids != nullptr && sel_cap > 0 && sel_count != nullptr && out_ids != nullptr &&
              ring > 0 && ring_base >= 0 && cache_base >= ring_base + ring && slots >= kWays && slots % kWays == 0 &&
              bypass >= 0 && d_epoch != nullptr && L.ent != nullptr && L.n_planes >= 1 && L.n_planes <= 4 &&
              S.mark != nullptr && S.miss_blk != nullptr && S.miss_slot != nullptr && S.counters != nullptr &&
              S.miss_cap > 0 && h_counters != nullptr;
    for (int p = 0; ok && p < L.n_planes; ++p)
        ok = L.plane[p].dev != nullptr && L.plane[p].host_chunks != nullptr && L.plane[p].row_bytes > 0 &&
             (L.plane[p].conv != 0 || L.plane[p].row_bytes % 16 == 0);
    if (!ok)
        throw std::invalid_argument(
            "q4_hk_translate_shared_try: invalid geometry, graph `at`, null counters, or unaligned planes");
    const int sets = slots / kWays;
    const int max_miss = rows * (sel_cap / 4 + 2);
    const int eff_miss = std::min(max_miss, S.miss_cap);
    cudaStream_t st = cs(stream);
    const dim3 grid((unsigned) ((sel_cap + 255) / 256), (unsigned) rows);
    hk_probe_shared_try_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, ring_lo, ring, ring_base,
                                                     cache_base, sets, d_epoch, L.ent, S.mark, S.miss_blk, S.counters,
                                                     S.miss_cap);
    checked("hk_probe_shared_try");
    const int grid_fill = std::max(1, std::min(eff_miss, 1024));
    hk_insert_fill_shared_try_kernel<<<grid_fill, 128, 0, st>>>(slots, sets, bypass, L.ent, S.miss_blk, S.miss_slot,
                                                               S.counters, cache_base, d_epoch, L, S.miss_cap);
    checked("hk_insert_fill_shared_try");
    if (cudaMemcpyAsync(h_counters, S.counters, 16 * sizeof(int32_t), cudaMemcpyDeviceToHost, st) != cudaSuccess)
        checked("hk_translate_shared_try memcpy");
    if (cudaStreamSynchronize(st) != cudaSuccess)
        checked("hk_translate_shared_try sync");
    const uint32_t clk = (uint32_t) h_counters[13];
    const int32_t* c_cur = h_counters + 4 * (clk & 1u);
    const int grid_unmark = std::max(1, std::min((eff_miss + 255) / 256, 256));
    if (c_cur[2] != 0) {
        hk_unmark_try_kernel<<<grid_unmark, 256, 0, st>>>(S.mark, S.miss_blk, S.counters, S.miss_cap, /*count_call=*/0);
        checked("hk_unmark_try_ovf");
        if (out_used_bypass) *out_used_bypass = 0;
        return false;
    }
    hk_resolve_shared_kernel<<<grid, 256, 0, st>>>(sel_ids, sel_cap, sel_count, out_ids, cache_base, S.mark,
                                                   S.miss_slot);
    checked("hk_resolve_shared");
    hk_unmark_try_kernel<<<grid_unmark, 256, 0, st>>>(S.mark, S.miss_blk, S.counters, S.miss_cap, /*count_call=*/1);
    checked("hk_unmark_try");
    if (out_used_bypass) *out_used_bypass = c_cur[1];
    return true;
}
#endif

void q4_hk_mirror_chunked(const Q4HkSharedLayer& L, const long long* at, long long pos, int rows, int ring,
                          int ring_base, void* stream) {
    if (rows <= 0) return;
    bool ok = ring > 0 && ring_base >= 0 && L.n_planes >= 1 && L.n_planes <= 4;
    for (int p = 0; ok && p < L.n_planes; ++p)
        ok = L.plane[p].dev != nullptr && L.plane[p].host_chunks != nullptr && L.plane[p].row_bytes > 0 &&
             L.plane[p].row_bytes % 16 == 0;
    if (!ok) throw std::invalid_argument("q4_hk_mirror_chunked: invalid ring or plane alignment");
    hk_mirror_chunked_kernel<<<rows, 128, 0, cs(stream)>>>(at, pos, ring, ring_base, L);
    checked("hk_mirror_chunked");
}

void q4_hk_q4_store_chunked(const block_q4_0* stage_k, const block_q4_0* stage_v, const long long* at, long long pos,
                            int rows, int ring, int ring_base, int kvw, int8_t* k_codes, uint16_t* k_scales,
                            int8_t* v_codes, uint16_t* v_scales, uint8_t* const* h_k_q4_chunks,
                            uint8_t* const* h_v_q4_chunks, void* stream) {
    if (rows <= 0) return;
    hk_q4_store_chunked_kernel<<<rows, 128, 0, cs(stream)>>>(stage_k, stage_v, at, pos, ring, ring_base, kvw, k_codes,
                                                             k_scales, v_codes, v_scales, h_k_q4_chunks, h_v_q4_chunks);
    checked("hk_q4_store_chunked");
}

void q4_hk_k8v4_store_chunked(const float* k, const float* v, const long long* at, long long pos, int rows,
                              int ring, int ring_base, int kvw, int8_t* k_codes, uint16_t* k_scales,
                              int8_t* v_codes, uint16_t* v_scales, uint8_t* const* h_k_codes_chunks,
                              uint8_t* const* h_k_scales_chunks, uint8_t* const* h_v_q4_chunks, void* stream) {
    if (rows <= 0) return;
    if (kvw <= 0 || (kvw & 31) != 0 || ring <= 0 || ring_base < 0)
        throw std::invalid_argument("q4_hk_k8v4_store_chunked: invalid kvw (must be multiple of 32), ring or ring_base");
    const int nb = kvw >> 5;
    const int threads = (2 * nb <= 32) ? 32 : ((2 * nb <= 64) ? 64 : 128);
    hk_k8v4_store_chunked_kernel<<<rows, threads, 0, cs(stream)>>>(k, v, at, pos, ring, ring_base, kvw, k_codes,
                                                                   k_scales, v_codes, v_scales, h_k_codes_chunks,
                                                                   h_k_scales_chunks, h_v_q4_chunks);
    checked("hk_k8v4_store_chunked");
}

void q4_hk_set_epoch(uint32_t* d_epoch, uint32_t val, void* stream) {
    hk_set_epoch_kernel<<<1, 1, 0, cs(stream)>>>(d_epoch, val);
    checked("hk_set_epoch");
}

bool q4_hk_supported() { return true; }

#else

void q4_hk_translate(const int32_t*, int, const int32_t*, int, int32_t*, long long, const long long*, int, int, int, int, int,
                     const Q4HkLayer&, const Q4HkScratch&, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_mirror(const Q4HkLayer&, const long long*, long long, int, int, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_at_add(const long long*, int, long long*, void*) { throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only"); }
void q4_hk_reset_counters(const Q4HkScratch&, void*) { throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only"); }
void q4_hk_totals(const Q4HkScratch&, unsigned long long*, unsigned long long*, unsigned long long*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_clear(uint64_t*, int, void*) { throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only"); }
void q4_hk_q4_store(const block_q4_0*, const block_q4_0*, const long long*, long long, int, int, int, int8_t*, uint16_t*, int8_t*,
                    uint16_t*, uint8_t*, uint8_t*, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_k8v4_store(const float*, const float*, const long long*, long long, int, int, int, int8_t*, uint16_t*,
                      int8_t*, uint16_t*, uint8_t*, uint8_t*, uint8_t*, void*) {
    throw std::runtime_error("--kv k8v4 host-KV store is supported on CUDA and HIP builds only");
}
void q4_hk_translate_shared(const int32_t*, int, const int32_t*, int, int32_t*, long long, const long long*, int, int,
                            int, int, int, int, int, const uint32_t*, const Q4HkSharedLayer&, const Q4HkScratch&,
                            void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_mirror_chunked(const Q4HkSharedLayer&, const long long*, long long, int, int, int, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_q4_store_chunked(const block_q4_0*, const block_q4_0*, const long long*, long long, int, int, int, int,
                            int8_t*, uint16_t*, int8_t*, uint16_t*, uint8_t* const*, uint8_t* const*, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
void q4_hk_k8v4_store_chunked(const float*, const float*, const long long*, long long, int, int, int, int,
                              int8_t*, uint16_t*, int8_t*, uint16_t*, uint8_t* const*, uint8_t* const*,
                              uint8_t* const*, void*) {
    throw std::runtime_error("--kv k8v4 host-KV store is supported on CUDA and HIP builds only");
}
void q4_hk_set_epoch(uint32_t*, uint32_t, void*) {
    throw std::runtime_error("--kv-block-cache is supported on CUDA and HIP builds only");
}
bool q4_hk_supported() { return false; }

#endif

}  // namespace strata::poly
