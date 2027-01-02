// src/poly/qwen4_batch_hostkv_test.cu - Target-silicon L1 unit, parity & CUDA/HIP Graph tests for
// opt-in batched multi-sequence shared host-KV (STRATA_POLY_BATCH_HK_SEG=1; qwen4_batch_hostkv.cu).
//
// Verifies:
//  1) Env/override/tier-default lifecycle (q4_batch_hk_seg_enabled / q4_batch_hk_seg_override / cuda_batch_hk_seg).
//  2) Bit-exact parity of q4_hk_store_mirror_seqs() vs per-sequence store + chunked mirror across ALL 5 KV
//     formats (nvfp4, fp16, q8_0, q4_0, k8v4), chunk-8192 boundaries, ring wraparound, 32 & 64 sequences,
//     and direct vs indirect d_row_map + row_off.
//  3) Bit-exact translated KV byte parity + 0-ULP attention output parity (q4_hk_translate_shared_seqs +
//     q4_seg_attend vs serial q4_hk_translate_shared + q4_seg_attend / q4_qsa_attend*) across:
//     - all 5 KV formats (nvfp4, q8_0, fp16, q4_0, k8v4),
//     - mixed lengths (17, 1500, 16384, 131072) in the same batch,
//     - 32 & 64 concurrent sequences,
//     - BMTP m=2 & m=4 intra-sequence deduplication & ring_lo boundary safety,
//     - small cache (slots=1024, bypass=256) multi-chunk stepping & bypass eviction stress + mark cleanup,
//     - single-sequence epoch invalidation (q4_hk_set_epoch) preserving other sequences' cache hits,
//     - direct & d_row_map indirect CUDA/HIP Graph capture + multi-step replay with changing d_row_map,
//       changing `at`, and lazy 8192-row chunk growth between replays.
#include "cuda_hw_topo.hpp"
#include "hk_chunked_mirror.hpp"
#include "poly_env.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using namespace strata::poly;

#define CK(call)                                                                                           \
    do {                                                                                                   \
        cudaError_t _e = (call);                                                                           \
        if (_e != cudaSuccess) {                                                                           \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(_e)); \
            std::exit(1);                                                                                  \
        }                                                                                                  \
    } while (0)

#define REQUIRE(cond, msg)                                                           \
    do {                                                                             \
        if (!(cond)) {                                                               \
            std::fprintf(stderr, "FAIL at %s:%d: %s\n", __FILE__, __LINE__, (msg)); \
            std::exit(1);                                                            \
        }                                                                            \
    } while (0)

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    void reset() {
        if (ptr) cudaFree(ptr);
        ptr = nullptr;
        count = 0;
    }
    void alloc(size_t n) {
        reset();
        if (n > 0) {
            CK(cudaMalloc(&ptr, n * sizeof(T)));
            CK(cudaMemset(ptr, 0, n * sizeof(T)));
            count = n;
        }
    }
    void zero(cudaStream_t st = nullptr) {
        if (ptr && count > 0) CK(cudaMemsetAsync(ptr, 0, count * sizeof(T), st));
    }
    void upload(const std::vector<T>& h, cudaStream_t st = nullptr) {
        if (h.size() > count) alloc(h.size());
        if (!h.empty()) CK(cudaMemcpyAsync(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice, st));
    }
    std::vector<T> download(size_t n, cudaStream_t st = nullptr) const {
        std::vector<T> out(n);
        if (n > 0) {
            CK(cudaMemcpyAsync(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost, st));
            CK(cudaStreamSynchronize(st));
        }
        return out;
    }
};

const char* kv_mode_name(int m) {
    switch (m) {
    case kQsaSegFp16:  return "fp16";
    case kQsaSegQ8_0:  return "q8_0";
    case kQsaSegNvfp4: return "nvfp4";
    case kQsaSegQ4_0:  return "q4_0";
    case kQsaSegK8V4:  return "k8v4";
    default:           return "unknown";
    }
}

HkChunkOps make_test_chunk_ops(cudaStream_t st) {
    HkChunkOps ops;
    ops.alloc_chunk = [](size_t bytes) -> HkChunkHandle {
        void* hp = nullptr;
        const size_t alloc_b = std::max<size_t>(bytes, 256);
#if defined(STRATA_USE_HIP) || defined(__HIPCC__)
        const cudaError_t e = hipHostMalloc(&hp, alloc_b,
                                            hipHostMallocPortable | hipHostMallocMapped | hipHostMallocCoherent);
#else
        const cudaError_t e = cudaHostAlloc(&hp, alloc_b, cudaHostAllocPortable | cudaHostAllocMapped);
#endif
        if (e != cudaSuccess || !hp) {
            (void) cudaGetLastError();
            return {nullptr, nullptr};
        }
        std::memset(hp, 0, alloc_b);
        void* dp = nullptr;
        if (cudaHostGetDevicePointer(&dp, hp, 0) != cudaSuccess || !dp) {
            (void) cudaGetLastError();
            (void) cudaFreeHost(hp);
            return {nullptr, nullptr};
        }
        return {static_cast<uint8_t*>(hp), static_cast<uint8_t*>(dp)};
    };
    ops.free_chunk = [](HkChunkHandle h) {
        if (h.host) (void) cudaFreeHost(h.host);
    };
    ops.alloc_table = [](size_t max_chunks) -> uint8_t** {
        void* p = nullptr;
        if (cudaMalloc(&p, max_chunks * sizeof(uint8_t*)) != cudaSuccess || !p) {
            (void) cudaGetLastError();
            return nullptr;
        }
        return static_cast<uint8_t**>(p);
    };
    ops.free_table = [](uint8_t** tbl) {
        if (tbl) (void) cudaFree(tbl);
    };
    ops.upload_table = [st](uint8_t** dst, uint8_t* const* src, size_t count) {
        if (count == 0) return;
        CK(cudaMemcpyAsync(dst, src, count * sizeof(uint8_t*), cudaMemcpyHostToDevice, st));
    };
    ops.sync_tables = [st]() { CK(cudaStreamSynchronize(st)); };
    return ops;
}

struct SharedKvArena {
    int kv_mode = kQsaSegNvfp4;
    int n_seq = 0;
    int n_kv = 2;
    int head_dim = 256;
    int ring = 1024;
    int slots = 1024;
    int bypass = 256;
    int max_context = 131072;
    int cache_base = 0;
    int total_rows = 0;

    DevBuf<uint8_t>  k_nv4, v_nv4;
    DevBuf<uint16_t> k_f16, v_f16;
    DevBuf<int8_t>   k_codes, v_codes;
    DevBuf<uint16_t> k_scales, v_scales;
    DevBuf<uint64_t> ent;
    DevBuf<uint32_t> d_seq_epoch;
    DevBuf<uint8_t* const*> d_seq_chunks;
    DevBuf<QsaSegSlot> d_seg_slots;
    HkChunkedMirror mirror;
    HkEpochTable epochs;

    // Single-seq scratch (for reference q4_hk_translate_shared)
    DevBuf<int32_t> ref_mark, ref_miss_blk, ref_miss_slot, ref_counters;
    Q4HkScratch ref_scratch{};

    // Batched scratch (for q4_hk_translate_shared_seqs)
    DevBuf<int32_t> bat_mark, bat_miss_blk, bat_miss_slot, bat_counters;
    DevBuf<uint8_t> bat_miss_seq;
    Q4HkBatchScratch bat_scratch{};

    // Q4 staging for reference store_q4 + q4_hk_q4_store_chunked
    DevBuf<block_q4_0> q4_stage_k, q4_stage_v;

    void init(int mode, int nseq, int nkv, int hd, int rng, int sl, int byp, int max_ctx, int sel_cap,
              int max_batch_rows, cudaStream_t st) {
        kv_mode = mode;
        n_seq = nseq;
        n_kv = nkv;
        head_dim = hd;
        ring = rng;
        slots = sl;
        bypass = byp;
        max_context = max_ctx;
        cache_base = n_seq * ring;
        total_rows = cache_base + 4 * (slots + bypass);

        const size_t kv_stride = (size_t) n_kv * (size_t) head_dim;
        const size_t nb = kv_stride / 32;
        const size_t srow = nb * sizeof(uint16_t);
        const size_t q4row = nb * sizeof(block_q4_0);
        const size_t nv4row = kv_nvfp4_bytes_per_row(n_kv, head_dim);
        const size_t f16row = kv_stride * sizeof(uint16_t);

        std::vector<size_t> host_rb;
        if (kv_mode == kQsaSegNvfp4) {
            k_nv4.alloc((size_t) total_rows * nv4row);
            v_nv4.alloc((size_t) total_rows * nv4row);
            host_rb = {nv4row, nv4row};
        } else if (kv_mode == kQsaSegFp16) {
            k_f16.alloc((size_t) total_rows * kv_stride);
            v_f16.alloc((size_t) total_rows * kv_stride);
            host_rb = {f16row, f16row};
        } else if (kv_mode == kQsaSegQ8_0) {
            k_codes.alloc((size_t) total_rows * kv_stride);
            v_codes.alloc((size_t) total_rows * kv_stride);
            k_scales.alloc((size_t) total_rows * nb);
            v_scales.alloc((size_t) total_rows * nb);
            host_rb = {kv_stride, kv_stride, srow, srow};
        } else if (kv_mode == kQsaSegQ4_0) {
            k_codes.alloc((size_t) total_rows * kv_stride);
            v_codes.alloc((size_t) total_rows * kv_stride);
            k_scales.alloc((size_t) total_rows * nb);
            v_scales.alloc((size_t) total_rows * nb);
            q4_stage_k.alloc((size_t) kQsaSegMaxRows * nb);
            q4_stage_v.alloc((size_t) kQsaSegMaxRows * nb);
            host_rb = {q4row, q4row};
        } else {
            k_codes.alloc((size_t) total_rows * kv_stride);
            v_codes.alloc((size_t) total_rows * kv_stride);
            k_scales.alloc((size_t) total_rows * nb);
            v_scales.alloc((size_t) total_rows * nb);
            host_rb = {kv_stride, srow, q4row};
        }

        ent.alloc((size_t) slots);
        epochs.init(n_seq);
        d_seq_epoch.upload(epochs.all(), st);

        mirror.init(n_seq, 1, host_rb, max_context, make_test_chunk_ops(st));

        // Upload fixed-address seq_chunks table [4 * n_seq]
        std::vector<uint8_t* const*> h_sc((size_t) 4 * (size_t) n_seq, nullptr);
        for (int p = 0; p < mirror.n_planes(); ++p) {
            for (int s = 0; s < n_seq; ++s) {
                h_sc[(size_t) p * (size_t) n_seq + (size_t) s] = mirror.device_chunk_table(s, 0, p);
            }
        }
        d_seq_chunks.upload(h_sc, st);

        // Upload QsaSegSlot table [n_seq] pointing to shared VRAM buffers
        std::vector<QsaSegSlot> h_slots((size_t) n_seq);
        for (int s = 0; s < n_seq; ++s) {
            if (kv_mode == kQsaSegNvfp4) {
                h_slots[(size_t) s].k_primary = k_nv4.ptr;
                h_slots[(size_t) s].v_primary = v_nv4.ptr;
            } else if (kv_mode == kQsaSegFp16) {
                h_slots[(size_t) s].k_primary = k_f16.ptr;
                h_slots[(size_t) s].v_primary = v_f16.ptr;
            } else {
                h_slots[(size_t) s].k_primary = k_codes.ptr;
                h_slots[(size_t) s].v_primary = v_codes.ptr;
                h_slots[(size_t) s].k_aux = k_scales.ptr;
                h_slots[(size_t) s].v_aux = v_scales.ptr;
            }
        }
        d_seg_slots.upload(h_slots, st);

        const size_t mark_stride = (size_t) (max_context + 3) / 4 + 8;
        const int ref_cap = std::max(4, max_batch_rows) * (sel_cap / 4 + 2);
        ref_mark.alloc(mark_stride);
        ref_miss_blk.alloc((size_t) ref_cap);
        ref_miss_slot.alloc((size_t) ref_cap);
        ref_counters.alloc(16);
        ref_scratch = {ref_mark.ptr, ref_miss_blk.ptr, ref_miss_slot.ptr, ref_counters.ptr, ref_cap};
        q4_hk_reset_counters(ref_scratch, st);

        const int bat_cap = std::max(4, max_batch_rows) * (sel_cap / 4 + 2);
        bat_mark.alloc((size_t) n_seq * mark_stride);
        bat_miss_blk.alloc((size_t) bat_cap);
        bat_miss_seq.alloc((size_t) bat_cap);
        bat_miss_slot.alloc((size_t) bat_cap);
        bat_counters.alloc(16);
        bat_scratch = {bat_mark.ptr, bat_miss_blk.ptr, bat_miss_seq.ptr, bat_miss_slot.ptr,
                       bat_counters.ptr, mark_stride, bat_cap};
        Q4HkScratch tmp_ctr{nullptr, nullptr, nullptr, bat_counters.ptr, 0};
        q4_hk_reset_counters(tmp_ctr, st);
        CK(cudaStreamSynchronize(st));
    }

    Q4HkSharedLayer shared_layer(int seq) const {
        Q4HkSharedLayer L{};
        L.ent = ent.ptr;
        const size_t kv_stride = (size_t) n_kv * (size_t) head_dim;
        const size_t nb = kv_stride / 32;
        const size_t srow = nb * sizeof(uint16_t);
        const size_t q4row = nb * sizeof(block_q4_0);
        if (kv_mode == kQsaSegNvfp4) {
            const int rb = (int) kv_nvfp4_bytes_per_row(n_kv, head_dim);
            L.n_planes = 2;
            L.plane[0] = {k_nv4.ptr, mirror.device_chunk_table(seq, 0, 0), rb, rb, 0};
            L.plane[1] = {v_nv4.ptr, mirror.device_chunk_table(seq, 0, 1), rb, rb, 0};
        } else if (kv_mode == kQsaSegFp16) {
            const int rb = (int) (kv_stride * sizeof(uint16_t));
            L.n_planes = 2;
            L.plane[0] = {reinterpret_cast<uint8_t*>(k_f16.ptr), mirror.device_chunk_table(seq, 0, 0), rb, rb, 0};
            L.plane[1] = {reinterpret_cast<uint8_t*>(v_f16.ptr), mirror.device_chunk_table(seq, 0, 1), rb, rb, 0};
        } else if (kv_mode == kQsaSegQ8_0) {
            L.n_planes = 4;
            L.plane[0] = {reinterpret_cast<uint8_t*>(k_codes.ptr), mirror.device_chunk_table(seq, 0, 0),
                          (int) kv_stride, (int) kv_stride, 0};
            L.plane[1] = {reinterpret_cast<uint8_t*>(v_codes.ptr), mirror.device_chunk_table(seq, 0, 1),
                          (int) kv_stride, (int) kv_stride, 0};
            L.plane[2] = {reinterpret_cast<uint8_t*>(k_scales.ptr), mirror.device_chunk_table(seq, 0, 2),
                          (int) srow, (int) srow, 0};
            L.plane[3] = {reinterpret_cast<uint8_t*>(v_scales.ptr), mirror.device_chunk_table(seq, 0, 3),
                          (int) srow, (int) srow, 0};
        } else if (kv_mode == kQsaSegQ4_0) {
            L.n_planes = 4;
            L.plane[0] = {reinterpret_cast<uint8_t*>(k_codes.ptr), mirror.device_chunk_table(seq, 0, 0),
                          (int) kv_stride, (int) q4row, 1};
            L.plane[1] = {reinterpret_cast<uint8_t*>(v_codes.ptr), mirror.device_chunk_table(seq, 0, 1),
                          (int) kv_stride, (int) q4row, 1};
            L.plane[2] = {reinterpret_cast<uint8_t*>(k_scales.ptr), mirror.device_chunk_table(seq, 0, 0),
                          (int) srow, (int) q4row, 2};
            L.plane[3] = {reinterpret_cast<uint8_t*>(v_scales.ptr), mirror.device_chunk_table(seq, 0, 1),
                          (int) srow, (int) q4row, 2};
        } else {
            L.n_planes = 4;
            L.plane[0] = {reinterpret_cast<uint8_t*>(k_codes.ptr), mirror.device_chunk_table(seq, 0, 0),
                          (int) kv_stride, (int) kv_stride, 0};
            L.plane[1] = {reinterpret_cast<uint8_t*>(v_codes.ptr), mirror.device_chunk_table(seq, 0, 2),
                          (int) kv_stride, (int) q4row, 1};
            L.plane[2] = {reinterpret_cast<uint8_t*>(k_scales.ptr), mirror.device_chunk_table(seq, 0, 1),
                          (int) srow, (int) srow, 0};
            L.plane[3] = {reinterpret_cast<uint8_t*>(v_scales.ptr), mirror.device_chunk_table(seq, 0, 2),
                          (int) srow, (int) q4row, 2};
        }
        return L;
    }

    Q4HkBatchLayer batch_layer() const {
        Q4HkBatchLayer L{};
        L.ent = ent.ptr;
        L.n_seq = n_seq;
        auto tbl = [&](int mp) -> uint8_t* const* const* {
            return d_seq_chunks.ptr + (size_t) mp * (size_t) n_seq;
        };
        const size_t kv_stride = (size_t) n_kv * (size_t) head_dim;
        const size_t nb = kv_stride / 32;
        const size_t srow = nb * sizeof(uint16_t);
        const size_t q4row = nb * sizeof(block_q4_0);
        if (kv_mode == kQsaSegNvfp4) {
            const int rb = (int) kv_nvfp4_bytes_per_row(n_kv, head_dim);
            L.n_planes = 2;
            L.plane[0] = {k_nv4.ptr, tbl(0), rb, rb, 0, 0};
            L.plane[1] = {v_nv4.ptr, tbl(1), rb, rb, 0, 0};
        } else if (kv_mode == kQsaSegFp16) {
            const int rb = (int) (kv_stride * sizeof(uint16_t));
            L.n_planes = 2;
            L.plane[0] = {reinterpret_cast<uint8_t*>(k_f16.ptr), tbl(0), rb, rb, 0, 0};
            L.plane[1] = {reinterpret_cast<uint8_t*>(v_f16.ptr), tbl(1), rb, rb, 0, 0};
        } else if (kv_mode == kQsaSegQ8_0) {
            L.n_planes = 4;
            L.plane[0] = {reinterpret_cast<uint8_t*>(k_codes.ptr), tbl(0), (int) kv_stride, (int) kv_stride, 0, 0};
            L.plane[1] = {reinterpret_cast<uint8_t*>(v_codes.ptr), tbl(1), (int) kv_stride, (int) kv_stride, 0, 0};
            L.plane[2] = {reinterpret_cast<uint8_t*>(k_scales.ptr), tbl(2), (int) srow, (int) srow, 0, 0};
            L.plane[3] = {reinterpret_cast<uint8_t*>(v_scales.ptr), tbl(3), (int) srow, (int) srow, 0, 0};
        } else if (kv_mode == kQsaSegQ4_0) {
            L.n_planes = 4;
            L.plane[0] = {reinterpret_cast<uint8_t*>(k_codes.ptr), tbl(0), (int) kv_stride, (int) q4row, 1, 0};
            L.plane[1] = {reinterpret_cast<uint8_t*>(v_codes.ptr), tbl(1), (int) kv_stride, (int) q4row, 1, 0};
            L.plane[2] = {reinterpret_cast<uint8_t*>(k_scales.ptr), tbl(0), (int) srow, (int) q4row, 2, 0};
            L.plane[3] = {reinterpret_cast<uint8_t*>(v_scales.ptr), tbl(1), (int) srow, (int) q4row, 2, 0};
        } else {
            L.n_planes = 4;
            L.plane[0] = {reinterpret_cast<uint8_t*>(k_codes.ptr), tbl(0), (int) kv_stride, (int) kv_stride, 0, 0};
            L.plane[1] = {reinterpret_cast<uint8_t*>(v_codes.ptr), tbl(2), (int) kv_stride, (int) q4row, 1, 0};
            L.plane[2] = {reinterpret_cast<uint8_t*>(k_scales.ptr), tbl(1), (int) srow, (int) srow, 0, 0};
            L.plane[3] = {reinterpret_cast<uint8_t*>(v_scales.ptr), tbl(2), (int) srow, (int) q4row, 2, 0};
        }
        return L;
    }

    int attend_kv_mode() const {
        return (kv_mode == kQsaSegQ4_0 || kv_mode == kQsaSegK8V4) ? kQsaSegQ8_0 : kv_mode;
    }

    // Seed deterministic non-trivial KV bytes in host chunks & ring for every sequence up to `seq_len[s]`
    // (populates only cells referenced by `active_cells[s]` plus ring tail to keep test runtime fast!).
    void seed_cells(int seq, const std::vector<int>& cells, uint32_t seed_salt, cudaStream_t st) {
        const size_t kv_stride = (size_t) n_kv * (size_t) head_dim;
        const size_t nb = kv_stride / 32;
        const size_t srow = nb * sizeof(uint16_t);
        const size_t q4row = nb * sizeof(block_q4_0);
        const size_t nv4row = kv_nvfp4_bytes_per_row(n_kv, head_dim);
        const size_t f16row = kv_stride * sizeof(uint16_t);

        std::vector<float> hk(kv_stride), hv(kv_stride);
        DevBuf<float> dk(kv_stride), dv(kv_stride);
        DevBuf<long long> dat(2);
        for (int c : cells) {
            std::mt19937 rng(seed_salt ^ ((uint32_t) seq * 2654435761u) ^ ((uint32_t) c * 40503u));
            std::uniform_real_distribution<float> dist(-2.0f, 2.0f);
            for (size_t i = 0; i < kv_stride; ++i) {
                hk[i] = dist(rng);
                hv[i] = dist(rng);
            }
            dk.upload(hk, st);
            dv.upload(hv, st);
            std::vector<long long> at_h = {(long long) c, (long long) c};
            dat.upload(at_h, st);
            store_single_seq_ref(seq, dk.ptr, dv.ptr, dat.ptr, 1, st);
        }
        CK(cudaStreamSynchronize(st));
        (void) srow; (void) q4row; (void) nv4row; (void) f16row;
    }

    void store_single_seq_ref(int seq, const float* dk, const float* dv, const long long* dat, int m,
                              cudaStream_t st) {
        const int kv_stride = n_kv * head_dim;
        const int nb = kv_stride / 32;
        const int ring_base = seq * ring;
        Q4HkSharedLayer L = shared_layer(seq);
        if (kv_mode == kQsaSegNvfp4) {
            const size_t rb = kv_nvfp4_bytes_per_row(n_kv, head_dim);
            q4_kv_store_nvfp4_at(dk, dv, L.plane[0].dev + (size_t) ring_base * rb,
                                 L.plane[1].dev + (size_t) ring_base * rb, n_kv, head_dim, dat, m, ring, st);
            q4_hk_mirror_chunked(L, dat, 0, m, ring, ring_base, st);
        } else if (kv_mode == kQsaSegFp16) {
            store_f16_at(dk, reinterpret_cast<uint16_t*>(L.plane[0].dev) + (size_t) ring_base * kv_stride, kv_stride,
                         dat, m, ring, st);
            store_f16_at(dv, reinterpret_cast<uint16_t*>(L.plane[1].dev) + (size_t) ring_base * kv_stride, kv_stride,
                         dat, m, ring, st);
            q4_hk_mirror_chunked(L, dat, 0, m, ring, ring_base, st);
        } else if (kv_mode == kQsaSegQ8_0) {
            store_q8_at(dk, reinterpret_cast<int8_t*>(L.plane[0].dev) + (size_t) ring_base * kv_stride,
                        reinterpret_cast<uint16_t*>(L.plane[2].dev) + (size_t) ring_base * nb, kv_stride, dat, m, ring,
                        st, 0);
            store_q8_at(dv, reinterpret_cast<int8_t*>(L.plane[1].dev) + (size_t) ring_base * kv_stride,
                        reinterpret_cast<uint16_t*>(L.plane[3].dev) + (size_t) ring_base * nb, kv_stride, dat, m, ring,
                        st, 0);
            q4_hk_mirror_chunked(L, dat, 0, m, ring, ring_base, st);
        } else if (kv_mode == kQsaSegQ4_0) {
            store_q4(dk, q4_stage_k.ptr, kv_stride, 0, m, st);
            store_q4(dv, q4_stage_v.ptr, kv_stride, 0, m, st);
            q4_hk_q4_store_chunked(q4_stage_k.ptr, q4_stage_v.ptr, dat, 0, m, ring, ring_base, kv_stride,
                                   reinterpret_cast<int8_t*>(L.plane[0].dev),
                                   reinterpret_cast<uint16_t*>(L.plane[2].dev),
                                   reinterpret_cast<int8_t*>(L.plane[1].dev),
                                   reinterpret_cast<uint16_t*>(L.plane[3].dev), L.plane[0].host_chunks,
                                   L.plane[1].host_chunks, st);
        } else {
            q4_hk_k8v4_store_chunked(dk, dv, dat, 0, m, ring, ring_base, kv_stride,
                                     reinterpret_cast<int8_t*>(L.plane[0].dev),
                                     reinterpret_cast<uint16_t*>(L.plane[2].dev),
                                     reinterpret_cast<int8_t*>(L.plane[1].dev),
                                     reinterpret_cast<uint16_t*>(L.plane[3].dev), L.plane[0].host_chunks,
                                     L.plane[2].host_chunks, L.plane[1].host_chunks, st);
        }
    }

    // Download raw VRAM bytes of physical row `phys_row` across all VRAM planes for bit-exact verification.
    std::vector<uint8_t> read_vram_row(int phys_row, cudaStream_t st) const {
        const size_t kv_stride = (size_t) n_kv * (size_t) head_dim;
        const size_t nb = kv_stride / 32;
        const size_t srow = nb * sizeof(uint16_t);
        const size_t nv4row = kv_nvfp4_bytes_per_row(n_kv, head_dim);
        const size_t f16row = kv_stride * sizeof(uint16_t);
        std::vector<uint8_t> out;
        auto append_dev = [&](const void* base, size_t row_b) {
            const size_t old = out.size();
            out.resize(old + row_b);
            CK(cudaMemcpyAsync(out.data() + old,
                               static_cast<const uint8_t*>(base) + (size_t) phys_row * row_b,
                               row_b, cudaMemcpyDeviceToHost, st));
        };
        if (kv_mode == kQsaSegNvfp4) {
            append_dev(k_nv4.ptr, nv4row);
            append_dev(v_nv4.ptr, nv4row);
        } else if (kv_mode == kQsaSegFp16) {
            append_dev(k_f16.ptr, f16row);
            append_dev(v_f16.ptr, f16row);
        } else {
            append_dev(k_codes.ptr, kv_stride);
            append_dev(v_codes.ptr, kv_stride);
            append_dev(k_scales.ptr, srow);
            append_dev(v_scales.ptr, srow);
        }
        CK(cudaStreamSynchronize(st));
        return out;
    }

    // Copy per-sequence VRAM rings [0, cache_base) and host chunks from `src` and clear `ent` so
    // `this` starts with identical KV state without corrupting its own cache tag table.
    void copy_state_from(const SharedKvArena& src, const std::vector<int>& seq_alloc_rows, cudaStream_t st) {
        for (int s = 0; s < n_seq; ++s) {
            if (seq_alloc_rows[(size_t) s] > 0) mirror.ensure_rows(s, seq_alloc_rows[(size_t) s]);
        }
        for (int s = 0; s < n_seq; ++s) {
            const int nc = src.mirror.allocated_chunks(s);
            for (int p = 0; p < mirror.n_planes(); ++p) {
                const size_t cb = mirror.plane_chunk_bytes(p);
                for (int c = 0; c < nc; ++c) {
                    std::memcpy(mirror.host_chunk(s, 0, p, c), src.mirror.host_chunk(s, 0, p, c), cb);
                }
            }
        }
        const size_t kv_stride = (size_t) n_kv * (size_t) head_dim;
        const size_t nb = kv_stride / 32;
        const size_t ring_rows = (size_t) cache_base;
        if (kv_mode == kQsaSegNvfp4) {
            const size_t bytes = ring_rows * kv_nvfp4_bytes_per_row(n_kv, head_dim);
            CK(cudaMemcpyAsync(k_nv4.ptr, src.k_nv4.ptr, bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(v_nv4.ptr, src.v_nv4.ptr, bytes, cudaMemcpyDeviceToDevice, st));
        } else if (kv_mode == kQsaSegFp16) {
            const size_t bytes = ring_rows * kv_stride * sizeof(uint16_t);
            CK(cudaMemcpyAsync(k_f16.ptr, src.k_f16.ptr, bytes, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(v_f16.ptr, src.v_f16.ptr, bytes, cudaMemcpyDeviceToDevice, st));
        } else {
            CK(cudaMemcpyAsync(k_codes.ptr, src.k_codes.ptr, ring_rows * kv_stride, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(v_codes.ptr, src.v_codes.ptr, ring_rows * kv_stride, cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(k_scales.ptr, src.k_scales.ptr, ring_rows * nb * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, st));
            CK(cudaMemcpyAsync(v_scales.ptr, src.v_scales.ptr, ring_rows * nb * sizeof(uint16_t),
                               cudaMemcpyDeviceToDevice, st));
        }
        q4_hk_clear(ent.ptr, slots, st);
        CK(cudaStreamSynchronize(st));
    }
};

void test_env_override_lifecycle() {
    q4_batch_hk_seg_override(-1);
    const int env_v = env::env_tri("STRATA_POLY_BATCH_HK_SEG");
    const bool expect_env = (env_v == 1);
    REQUIRE(q4_batch_hk_seg_enabled() == expect_env, "env default check failed");
    q4_batch_hk_seg_override(1);
    REQUIRE(q4_batch_hk_seg_enabled(), "override(1) must enable");
    q4_batch_hk_seg_override(0);
    REQUIRE(!q4_batch_hk_seg_enabled(), "override(0) must disable");
    q4_batch_hk_seg_override(-1);
    REQUIRE(q4_batch_hk_seg_enabled() == expect_env, "override(-1) must restore env");
#if !defined(STRATA_USE_HIP) && !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__)
    cuda_detail::reset_active_cuda_tier_defaults();
    REQUIRE(q4_batch_hk_seg_enabled() == expect_env, "baseline tier default mismatch");
    cuda_detail::CudaTierDefaults d{};
    d.cuda_batch_hk_seg = true;
    cuda_detail::set_active_cuda_tier_defaults(d);
    const bool expect_with_tier = (env_v >= 0) ? (env_v != 0) : true;
    REQUIRE(q4_batch_hk_seg_enabled() == expect_with_tier, "tier default activation / env precedence mismatch");
    q4_batch_hk_seg_override(0);
    REQUIRE(!q4_batch_hk_seg_enabled(), "override(0) must disable even when tier default is ON");
    q4_batch_hk_seg_override(-1);
    REQUIRE(q4_batch_hk_seg_enabled() == expect_with_tier, "override(-1) must restore tier/env state");
    cuda_detail::reset_active_cuda_tier_defaults();
    REQUIRE(q4_batch_hk_seg_enabled() == expect_env, "reset_active_cuda_tier_defaults() must restore baseline");
#endif
    std::printf("[PASS] env, override & tier-default lifecycle\n");
}

void test_store_mirror_all_formats(cudaStream_t st) {
    const int formats[5] = {kQsaSegNvfp4, kQsaSegFp16, kQsaSegQ8_0, kQsaSegQ4_0, kQsaSegK8V4};
    constexpr int n_seq = 64;
    constexpr int n_kv = 2;
    constexpr int head_dim = 256;
    constexpr int ring = 1024;
    constexpr int max_ctx = 131072;
    constexpr int kv_stride = n_kv * head_dim;

    // Positions hitting chunk-0, chunk-8192 boundary (8190..8193), mid-context, and 131071 wraparound.
    const long long sample_pos[8] = {0, 17, 1023, 8190, 8191, 8192, 16383, 131071};

    for (int fidx = 0; fidx < 5; ++fidx) {
        const int mode = formats[fidx];
        for (int n_rows : {32, 64}) {
            for (bool indirect : {false, true}) {
                SharedKvArena ref, bat;
                ref.init(mode, n_seq, n_kv, head_dim, ring, 1024, 256, max_ctx, 256, n_rows, st);
                bat.init(mode, n_seq, n_kv, head_dim, ring, 1024, 256, max_ctx, 256, n_rows, st);

                QsaSegRowMap rm{};
                std::vector<long long> h_at((size_t) n_rows * 2, 0);
                for (int r = 0; r < n_rows; ++r) {
                    const int s = (r * 7 + 3) % n_seq;
                    rm.slot[r] = (uint8_t) s;
                    // Distinct sequences hit chunk boundaries & 131071; avoid overwriting same (seq, cell)
                    const long long cell = sample_pos[r % 8] + (r / 8) * 17;
                    const long long clamped = std::min<long long>(cell, max_ctx - 1);
                    h_at[(size_t) (2 * r)] = clamped;
                    h_at[(size_t) (2 * r + 1)] = clamped;
                    ref.mirror.ensure_rows(s, clamped + 1);
                    bat.mirror.ensure_rows(s, clamped + 1);
                }

                std::mt19937 rng(1337u + (uint32_t) mode * 101u + (uint32_t) n_rows);
                std::uniform_real_distribution<float> dist(-3.0f, 3.0f);
                std::vector<float> hk((size_t) n_rows * kv_stride), hv((size_t) n_rows * kv_stride);
                for (size_t i = 0; i < hk.size(); ++i) {
                    hk[i] = dist(rng);
                    hv[i] = dist(rng);
                }
                DevBuf<float> dk, dv;
                dk.upload(hk, st);
                dv.upload(hv, st);
                DevBuf<long long> dat;
                dat.upload(h_at, st);

                // Reference: per-row single-seq store
                for (int r = 0; r < n_rows; ++r) {
                    const int s = (int) rm.slot[r];
                    ref.store_single_seq_ref(s, dk.ptr + (size_t) r * kv_stride, dv.ptr + (size_t) r * kv_stride,
                                             dat.ptr + 2 * r, 1, st);
                }

                // Batched single-launch store + mirror
                DevBuf<QsaSegRowMap> d_rm(1);
                QsaSegRowMap zero_rm{};
                if (indirect) {
                    QsaSegRowMap shifted{};
                    const int off = (n_rows <= 32) ? 16 : 0;
                    for (int r = 0; r < n_rows; ++r) shifted.slot[off + r] = rm.slot[r];
                    CK(cudaMemcpyAsync(d_rm.ptr, &shifted, sizeof(QsaSegRowMap), cudaMemcpyHostToDevice, st));
                    q4_hk_store_mirror_seqs(dk.ptr, dv.ptr, bat.batch_layer(), zero_rm, dat.ptr, mode, n_kv, head_dim,
                                            ring, n_rows, st, d_rm.ptr, off);
                } else {
                    q4_hk_store_mirror_seqs(dk.ptr, dv.ptr, bat.batch_layer(), rm, dat.ptr, mode, n_kv, head_dim, ring,
                                            n_rows, st, nullptr, 0);
                }
                CK(cudaStreamSynchronize(st));

                // Bit-exact check: VRAM ring rows AND host chunk rows for every written (seq, cell)
                for (int r = 0; r < n_rows; ++r) {
                    const int s = (int) rm.slot[r];
                    const long long cell = h_at[(size_t) (2 * r)];
                    const int phys = s * ring + (int) (cell % ring);
                    const auto ref_vram = ref.read_vram_row(phys, st);
                    const auto bat_vram = bat.read_vram_row(phys, st);
                    REQUIRE(ref_vram == bat_vram,
                            ("VRAM ring mismatch for " + std::string(kv_mode_name(mode))).c_str());

                    const int cidx = hk_chunk_index(cell);
                    const int coff = hk_chunk_offset(cell);
                    for (int p = 0; p < ref.mirror.n_planes(); ++p) {
                        const size_t rb = ref.mirror.plane_row_bytes(p);
                        const uint8_t* rp = ref.mirror.host_chunk(s, 0, p, cidx) + (size_t) coff * rb;
                        const uint8_t* bp = bat.mirror.host_chunk(s, 0, p, cidx) + (size_t) coff * rb;
                        REQUIRE(std::memcmp(rp, bp, rb) == 0,
                                ("Host chunk mirror mismatch for " + std::string(kv_mode_name(mode))).c_str());
                    }
                }
            }
        }
        std::printf("[PASS] q4_hk_store_mirror_seqs bit-exact parity (%s, 32 & 64 seqs, direct & indirect, 8192-chunk boundary)\n",
                    kv_mode_name(mode));
    }
}

void verify_translate_and_attend(int kv_mode, int n_seq, int rows, int max_m_per_seq, int slots, int bypass,
                                 const std::vector<int>& row_seq, const std::vector<long long>& row_pos,
                                 int sel_cap, bool test_epoch_bump, bool test_graph_replay, cudaStream_t st) {
    constexpr int n_head = 16;
    constexpr int n_kv = 2;
    constexpr int head_dim = 256;
    constexpr int ring = 1024;
    constexpr int slack = 64;
    constexpr int max_ctx = 131072;
    const float scale = 1.0f / std::sqrt((float) head_dim);

    SharedKvArena ref, bat;
    ref.init(kv_mode, n_seq, n_kv, head_dim, ring, slots, bypass, max_ctx, sel_cap, rows, st);
    bat.init(kv_mode, n_seq, n_kv, head_dim, ring, slots, bypass, max_ctx, sel_cap, rows, st);

    // Determine max pos per seq and allocate chunks lazily
    std::vector<int> seq_max_rows((size_t) n_seq, 0);
    for (int r = 0; r < rows; ++r) {
        const int s = row_seq[(size_t) r];
        seq_max_rows[(size_t) s] = std::max(seq_max_rows[(size_t) s], std::min(max_ctx, (int) row_pos[(size_t) r] + 4));
    }
    for (int s = 0; s < n_seq; ++s) {
        if (seq_max_rows[(size_t) s] > 0) ref.mirror.ensure_rows(s, seq_max_rows[(size_t) s]);
    }

    // Build deterministic sel_ids/sel_count per row (mixing cold blocks + ring cells + negative pad).
    std::vector<int32_t> h_sel_ids((size_t) rows * (size_t) sel_cap, -1);
    std::vector<int32_t> h_sel_cnt((size_t) rows, 0);
    std::vector<std::vector<int>> seq_cells_to_seed((size_t) n_seq);
    std::mt19937 rng(424242u + (uint32_t) kv_mode * 97u + (uint32_t) rows * 13u + (uint32_t) slots);

    for (int r = 0; r < rows; ++r) {
        const int s = row_seq[(size_t) r];
        const int p = (int) row_pos[(size_t) r];
        const int n_kv_cells = p + 1;
        std::vector<int32_t> chosen;
        if (n_kv_cells <= sel_cap) {
            for (int c = 0; c < n_kv_cells; ++c) chosen.push_back(c);
        } else {
            // Select blocks: sink blocks [0..3], strided cold blocks across [4 .. p/4 - 260],
            // plus ring-boundary blocks around p - ring + slack, plus recent tail cells.
            const int n_blocks_target = std::min((sel_cap - 4) / 4, p / 4);
            std::vector<int> blks;
            blks.push_back(0);
            blks.push_back(1);
            const int boundary_blk = std::max(2, (p - ring + slack) / 4);
            for (int b = std::max(2, boundary_blk - 3); b <= std::min(p / 4 - 1, boundary_blk + 3); ++b) {
                blks.push_back(b);
            }
            // Add spread blocks (shared across same-seq BMTP rows to test intra-seq dedup!)
            std::mt19937 seq_rng(99991u + (uint32_t) s * 7919u);
            const int max_blk = std::max(3, (p - 3) / 4);
            while ((int) blks.size() < n_blocks_target) {
                const int b = (int) (seq_rng() % (uint32_t) max_blk);
                blks.push_back(b);
            }
            // Slight row-specific variation on last 2 blocks
            if (blks.size() >= 4) blks[blks.size() - 1] = std::min(max_blk - 1, (int) (rng() % (uint32_t) max_blk));
            std::sort(blks.begin(), blks.end());
            blks.erase(std::unique(blks.begin(), blks.end()), blks.end());
            for (int b : blks) {
                for (int c = 0; c < 4 && (int) chosen.size() < sel_cap - 4; ++c) chosen.push_back(b * 4 + c);
            }
            for (int c = std::max(0, p - 2); c <= p && (int) chosen.size() < sel_cap; ++c) {
                if (std::find(chosen.begin(), chosen.end(), c) == chosen.end()) chosen.push_back(c);
            }
            std::sort(chosen.begin(), chosen.end());
        }
        h_sel_cnt[(size_t) r] = (int32_t) chosen.size();
        for (size_t j = 0; j < chosen.size(); ++j) {
            h_sel_ids[(size_t) r * (size_t) sel_cap + j] = chosen[j];
            const int b = chosen[j] >> 2;
            for (int k = 0; k < 4 && b * 4 + k <= p; ++k) {
                seq_cells_to_seed[(size_t) s].push_back(b * 4 + k);
            }
        }
    }

    // Deduplicate and seed cells in ascending order so ring holds the newest written cells,
    // and then explicitly overwrite ring slots of older cells if BMTP m > 1 wrote newer cells modulo ring!
    for (int s = 0; s < n_seq; ++s) {
        auto& vec = seq_cells_to_seed[(size_t) s];
        if (vec.empty()) continue;
        std::sort(vec.begin(), vec.end());
        vec.erase(std::unique(vec.begin(), vec.end()), vec.end());
        ref.seed_cells(s, vec, 0x1234567u, st);
    }
    // Mirror exact initial VRAM + host state into `bat`
    bat.copy_state_from(ref, seq_max_rows, st);

    // Build `at`, `row_map`, `Q`, `qg`
    std::vector<long long> h_at((size_t) rows * 2, 0);
    QsaSegRowMap rm{};
    for (int r = 0; r < rows; ++r) {
        rm.slot[r] = (uint8_t) row_seq[(size_t) r];
        h_at[(size_t) (2 * r)] = row_pos[(size_t) r];
        h_at[(size_t) (2 * r + 1)] = row_pos[(size_t) r];
    }

    const size_t hq = (size_t) n_head * (size_t) head_dim;
    std::vector<float> hq_buf((size_t) rows * hq), hqg_buf((size_t) rows * 2 * hq);
    std::uniform_real_distribution<float> qdist(-1.0f, 1.0f);
    for (float& x : hq_buf) x = qdist(rng);
    for (float& x : hqg_buf) x = qdist(rng);

    DevBuf<float> dq, dqg, dout_ref((size_t) rows * hq), dout_bat((size_t) rows * hq);
    dq.upload(hq_buf, st);
    dqg.upload(hqg_buf, st);
    DevBuf<int32_t> d_sel_ids, d_sel_cnt;
    d_sel_ids.upload(h_sel_ids, st);
    d_sel_cnt.upload(h_sel_cnt, st);
    DevBuf<long long> d_at;
    d_at.upload(h_at, st);
    DevBuf<int32_t> d_out_ref((size_t) rows * (size_t) sel_cap), d_out_bat((size_t) rows * (size_t) sel_cap);
    const size_t part_floats = size_t(16) << 20;
    DevBuf<float> d_part(part_floats);

    // ---- Reference serial per-sequence translate + attend ----
    for (int i = 0, m; i < rows; i += m) {
        const int s = row_seq[(size_t) i];
        m = 1;
        while (i + m < rows && row_seq[(size_t) (i + m)] == s) ++m;
        const long long p0 = row_pos[(size_t) i];
        Q4HkSharedLayer L = ref.shared_layer(s);
        // Step through `m` rows in chunks respecting ref cache capacity
        const int ref_step = std::max(1, (slots / 2 + bypass) / (sel_cap / 4 + 2));
        for (int off = 0; off < m; off += ref_step) {
            const int mc = std::min(ref_step, m - off);
            q4_hk_translate_shared(d_sel_ids.ptr + (size_t) (i + off) * (size_t) sel_cap, sel_cap,
                                   d_sel_cnt.ptr + i + off, mc,
                                   d_out_ref.ptr + (size_t) (i + off) * (size_t) sel_cap,
                                   std::max<long long>(0LL, p0 + m - ring + slack),
                                   nullptr, m, slack, ring, s * ring, ref.cache_base, slots, bypass,
                                   ref.d_seq_epoch.ptr + s, L, ref.ref_scratch, st);
            const QsaSegRowMap zero_rm{};
            REQUIRE(q4_seg_attend(dq.ptr + (size_t) (i + off) * hq, ref.d_seg_slots.ptr, zero_rm,
                                  d_at.ptr + 2 * (i + off),
                                  d_out_ref.ptr + (size_t) (i + off) * (size_t) sel_cap, sel_cap,
                                  d_sel_cnt.ptr + i + off, dout_ref.ptr + (size_t) (i + off) * hq,
                                  d_part.ptr, part_floats, ref.attend_kv_mode(), /*sparse=*/true, sel_cap,
                                  head_dim, n_head, n_kv, 0, mc, scale, st,
                                  dqg.ptr + (size_t) (i + off) * (2 * hq), nullptr, nullptr, false,
                                  /*sel_sorted=*/false),
                    "ref q4_seg_attend failed");
        }
    }

    // ---- Batched multi-sequence translate + attend (multi-chunk if small cache!) ----
    const int bat_step = std::max(1, std::min(rows, (slots / 2 + bypass) / (sel_cap / 4 + 2)));
    const Q4HkBatchLayer bL = bat.batch_layer();
    for (int off = 0; off < rows; off += bat_step) {
        const int mc = std::min(bat_step, rows - off);
        QsaSegRowMap sub_rm{};
        for (int r = 0; r < mc; ++r) sub_rm.slot[r] = rm.slot[off + r];
        q4_hk_translate_shared_seqs(d_sel_ids.ptr + (size_t) off * (size_t) sel_cap, sel_cap,
                                    d_sel_cnt.ptr + off, mc,
                                    d_out_bat.ptr + (size_t) off * (size_t) sel_cap,
                                    d_at.ptr + 2 * off, max_m_per_seq, slack, ring, bat.cache_base,
                                    slots, bypass, bat.d_seq_epoch.ptr, sub_rm, nullptr, 0,
                                    bL, bat.bat_scratch, st);
        const QsaSegRowMap zero_rm{};
        REQUIRE(q4_seg_attend(dq.ptr + (size_t) off * hq, bat.d_seg_slots.ptr, zero_rm, d_at.ptr + 2 * off,
                              d_out_bat.ptr + (size_t) off * (size_t) sel_cap, sel_cap, d_sel_cnt.ptr + off,
                              dout_bat.ptr + (size_t) off * hq, d_part.ptr, part_floats, bat.attend_kv_mode(),
                              /*sparse=*/true, sel_cap, head_dim, n_head, n_kv, 0, mc, scale, st,
                              dqg.ptr + (size_t) off * (2 * hq), nullptr, nullptr, false, /*sel_sorted=*/false),
                "bat q4_seg_attend failed");
    }
    CK(cudaStreamSynchronize(st));

    // 1. Verify 0-ULP bit-exact attention output parity!
    const auto h_out_ref = dout_ref.download((size_t) rows * hq, st);
    const auto h_out_bat = dout_bat.download((size_t) rows * hq, st);
    REQUIRE(std::memcmp(h_out_ref.data(), h_out_bat.data(), h_out_ref.size() * sizeof(float)) == 0,
            ("Non-zero ULP diff in attention output for " + std::string(kv_mode_name(kv_mode))).c_str());

    // 2. Verify bat.bat_mark is 100% zeroed after translate!
    const auto h_mark = bat.bat_mark.download(bat.bat_mark.count, st);
    for (int32_t v : h_mark) {
        REQUIRE(v == 0, "bat_scratch.mark not cleanly zeroed after translate");
    }

    // 3. Verify total_calls == rows
    unsigned long long b_miss = 0, b_byp = 0, b_calls = 0;
    Q4HkScratch b_ctr{nullptr, nullptr, nullptr, bat.bat_counters.ptr, 0};
    q4_hk_totals(b_ctr, &b_miss, &b_byp, &b_calls);
    REQUIRE(b_calls == (unsigned long long) rows, "total_calls mismatch");

    // 4. Optional single-sequence epoch bump test: invalidate seq 0, verify seq 0 misses while others hit!
    if (test_epoch_bump && rows >= 4 && bat_step >= rows) {
        // Second identical call should have 0 misses (everything warm in cache)
        const unsigned long long miss_before_warm = b_miss;
        q4_hk_translate_shared_seqs(d_sel_ids.ptr, sel_cap, d_sel_cnt.ptr, rows, d_out_bat.ptr,
                                    d_at.ptr, max_m_per_seq, slack, ring, bat.cache_base, slots, bypass,
                                    bat.d_seq_epoch.ptr, rm, nullptr, 0, bL, bat.bat_scratch, st);
        q4_hk_totals(b_ctr, &b_miss, &b_byp, &b_calls);
        const unsigned long long warm_misses = b_miss - miss_before_warm;
        REQUIRE(warm_misses == 0, "expected 0 misses on warm repeat call");

        // Bump epoch of first sequence that has cold blocks
        int target_r = -1;
        for (int r = 0; r < rows; ++r) {
            if (row_pos[(size_t) r] > ring) { target_r = r; break; }
        }
        if (target_r >= 0) {
            const int target_s = row_seq[(size_t) target_r];
            const auto bres = bat.epochs.bump(target_s);
            REQUIRE(!bres.wrapped, "unexpected epoch wrap");
            q4_hk_set_epoch(bat.d_seq_epoch.ptr + target_s, bres.new_epoch, st);
            const unsigned long long miss_before_bump = b_miss;
            q4_hk_translate_shared_seqs(d_sel_ids.ptr, sel_cap, d_sel_cnt.ptr, rows, d_out_bat.ptr,
                                        d_at.ptr, max_m_per_seq, slack, ring, bat.cache_base, slots, bypass,
                                        bat.d_seq_epoch.ptr, rm, nullptr, 0, bL, bat.bat_scratch, st);
            const QsaSegRowMap zero_rm{};
            REQUIRE(q4_seg_attend(dq.ptr, bat.d_seg_slots.ptr, zero_rm, d_at.ptr, d_out_bat.ptr, sel_cap,
                                  d_sel_cnt.ptr, dout_bat.ptr, d_part.ptr, part_floats, bat.attend_kv_mode(),
                                  true, sel_cap, head_dim, n_head, n_kv, 0, rows, scale, st, dqg.ptr,
                                  nullptr, nullptr, false, /*sel_sorted=*/false),
                    "epoch-bumped q4_seg_attend failed");
            q4_hk_totals(b_ctr, &b_miss, &b_byp, &b_calls);
            const unsigned long long bump_misses = b_miss - miss_before_bump;
            REQUIRE(bump_misses > 0, "bumping target_s epoch must invalidate target_s cached blocks");
            // Other sequences must stay cached (misses <= target_s selected blocks <= sel_cap/4 + 2)
            REQUIRE(bump_misses <= (unsigned long long) (sel_cap / 4 + 2),
                    "bumping one sequence epoch invalidated other sequences' cache entries");
            const auto h_out_after = dout_bat.download((size_t) rows * hq, st);
            REQUIRE(std::memcmp(h_out_ref.data(), h_out_after.data(), h_out_ref.size() * sizeof(float)) == 0,
                    "attention output changed after epoch bump");
        }
    }

    // 5. Optional Direct & Indirect d_row_map CUDA Graph capture + multi-step replay + lazy chunk growth!
    if (test_graph_replay && bat_step >= rows) {
        q4_seg_attn_warmup(0);
        DevBuf<QsaSegRowMap> d_rm(1);
        CK(cudaMemcpyAsync(d_rm.ptr, &rm, sizeof(QsaSegRowMap), cudaMemcpyHostToDevice, st));
        CK(cudaStreamSynchronize(st));

        // Capture indirect graph: store_mirror_seqs -> translate_shared_seqs -> seg_attend
        const size_t kv_stride = (size_t) n_kv * (size_t) head_dim;
        std::vector<float> hk_step((size_t) rows * kv_stride), hv_step((size_t) rows * kv_stride);
        for (size_t i = 0; i < hk_step.size(); ++i) {
            hk_step[i] = qdist(rng);
            hv_step[i] = qdist(rng);
        }
        DevBuf<float> dk_step, dv_step;
        dk_step.upload(hk_step, st);
        dv_step.upload(hv_step, st);
        DevBuf<float> dout_graph((size_t) rows * hq);
        DevBuf<int32_t> d_out_graph((size_t) rows * (size_t) sel_cap);

        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;
        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        const QsaSegRowMap zero_rm{};
        q4_hk_store_mirror_seqs(dk_step.ptr, dv_step.ptr, bL, zero_rm, d_at.ptr, kv_mode, n_kv, head_dim, ring, rows,
                                st, d_rm.ptr, 0);
        q4_hk_translate_shared_seqs(d_sel_ids.ptr, sel_cap, d_sel_cnt.ptr, rows, d_out_graph.ptr, d_at.ptr,
                                    max_m_per_seq, slack, ring, bat.cache_base, slots, bypass, bat.d_seq_epoch.ptr,
                                    zero_rm, d_rm.ptr, 0, bL, bat.bat_scratch, st);
        REQUIRE(q4_seg_attend(dq.ptr, bat.d_seg_slots.ptr, zero_rm, d_at.ptr, d_out_graph.ptr, sel_cap, d_sel_cnt.ptr,
                              dout_graph.ptr, d_part.ptr, part_floats, bat.attend_kv_mode(), true, sel_cap, head_dim,
                              n_head, n_kv, 0, rows, scale, st, dqg.ptr, nullptr, nullptr, false,
                              /*sel_sorted=*/false),
                "graph capture q4_seg_attend failed");
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay 1: permute `d_rm` (reverse order of rows) + advance `at` across an 8192-row chunk boundary via lazy ensure_rows!
        QsaSegRowMap rm_rev{};
        std::vector<long long> h_at2((size_t) rows * 2, 0);
        std::vector<int32_t> h_sel_ids2((size_t) rows * (size_t) sel_cap, -1);
        std::vector<int32_t> h_sel_cnt2((size_t) rows, 0);
        for (int r = 0; r < rows; ++r) {
            const int src_r = rows - 1 - r;
            const int s = row_seq[(size_t) src_r];
            rm_rev.slot[r] = (uint8_t) s;
            // Advance a sequence near chunk boundary across 8192 to exercise lazy chunk growth inside captured graph!
            long long new_p = row_pos[(size_t) src_r] + 1;
            if (r == 0 && new_p < 8192) new_p = 8193;
            new_p = std::min<long long>(new_p, max_ctx - 1);
            h_at2[(size_t) (2 * r)] = new_p;
            h_at2[(size_t) (2 * r + 1)] = new_p;
            bat.mirror.ensure_rows(s, new_p + 1);
            ref.mirror.ensure_rows(s, new_p + 1);
            // Copy src_r's sel_ids and replace last entry with new_p so the newly stored row is attended to!
            const int cnt = h_sel_cnt[(size_t) src_r];
            h_sel_cnt2[(size_t) r] = cnt;
            for (int j = 0; j < cnt; ++j) {
                h_sel_ids2[(size_t) r * (size_t) sel_cap + j] = h_sel_ids[(size_t) src_r * (size_t) sel_cap + j];
            }
            if (cnt > 0) h_sel_ids2[(size_t) r * (size_t) sel_cap + (cnt - 1)] = (int32_t) new_p;
        }
        // Sync ref state with bat before replay so both start identical
        std::vector<int> grow_rows((size_t) n_seq, 0);
        for (int s = 0; s < n_seq; ++s) grow_rows[(size_t) s] = bat.mirror.allocated_chunks(s) * kHkChunkRows;
        ref.copy_state_from(bat, grow_rows, st);

        CK(cudaMemcpyAsync(d_rm.ptr, &rm_rev, sizeof(QsaSegRowMap), cudaMemcpyHostToDevice, st));
        d_at.upload(h_at2, st);
        d_sel_ids.upload(h_sel_ids2, st);
        d_sel_cnt.upload(h_sel_cnt2, st);
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));

        // Eager reference on `ref` for the exact same permuted & grown step
        for (int r = 0; r < rows; ++r) {
            const int s = (int) rm_rev.slot[r];
            ref.store_single_seq_ref(s, dk_step.ptr + (size_t) r * kv_stride, dv_step.ptr + (size_t) r * kv_stride,
                                     d_at.ptr + 2 * r, 1, st);
            Q4HkSharedLayer L = ref.shared_layer(s);
            q4_hk_translate_shared(d_sel_ids.ptr + (size_t) r * (size_t) sel_cap, sel_cap, d_sel_cnt.ptr + r, 1,
                                   d_out_ref.ptr + (size_t) r * (size_t) sel_cap,
                                   std::max<long long>(0LL, h_at2[(size_t) (2 * r)] + 1 - ring + slack),
                                   nullptr, 1, slack, ring, s * ring, ref.cache_base, slots, bypass,
                                   ref.d_seq_epoch.ptr + s, L, ref.ref_scratch, st);
            REQUIRE(q4_seg_attend(dq.ptr + (size_t) r * hq, ref.d_seg_slots.ptr, zero_rm, d_at.ptr + 2 * r,
                                  d_out_ref.ptr + (size_t) r * (size_t) sel_cap, sel_cap, d_sel_cnt.ptr + r,
                                  dout_ref.ptr + (size_t) r * hq, d_part.ptr, part_floats, ref.attend_kv_mode(),
                                  true, sel_cap, head_dim, n_head, n_kv, 0, 1, scale, st,
                                  dqg.ptr + (size_t) r * (2 * hq), nullptr, nullptr, false, /*sel_sorted=*/false),
                    "ref post-graph q4_seg_attend failed");
        }
        CK(cudaStreamSynchronize(st));

        const auto h_ref2 = dout_ref.download((size_t) rows * hq, st);
        const auto h_grp2 = dout_graph.download((size_t) rows * hq, st);
        REQUIRE(std::memcmp(h_ref2.data(), h_grp2.data(), h_ref2.size() * sizeof(float)) == 0,
                "indirect CUDA Graph replay + lazy chunk growth diverged from eager reference");

        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }
}

void test_translate_matrix(cudaStream_t st) {
    // 1. All 5 KV formats on mixed lengths (17, 1500, 16384, 131072), 32 sequences + epoch bump + indirect graph
    const int formats[5] = {kQsaSegNvfp4, kQsaSegQ8_0, kQsaSegFp16, kQsaSegQ4_0, kQsaSegK8V4};
    {
        const int n_seq = 32;
        std::vector<int> rseq(32);
        std::vector<long long> rpos(32);
        const long long lens[4] = {17, 1500, 16384, 131071};
        for (int r = 0; r < 32; ++r) {
            rseq[(size_t) r] = r;
            rpos[(size_t) r] = lens[r % 4] + (r % 3);
            if (rpos[(size_t) r] > 131071) rpos[(size_t) r] = 131071;
        }
        for (int mode : formats) {
            verify_translate_and_attend(mode, n_seq, 32, 1, 4096, 256, rseq, rpos, 256,
                                        /*test_epoch_bump=*/true, /*test_graph_replay=*/true, st);
            std::printf("[PASS] translate+attend+epoch+indirect_graph (%s, 32 seqs, mixed 17/1500/16384/131072, 0-ULP)\n",
                        kv_mode_name(mode));
        }
    }

    // 2. 64 concurrent sequences with full 2051 sel_cap (NVFP4) + 64K cache (single-pass 64-seq) + indirect graph
    {
        const int n_seq = 65;
        std::vector<int> rseq(64);
        std::vector<long long> rpos(64);
        for (int r = 0; r < 64; ++r) {
            rseq[(size_t) r] = r;
            if (r < 4)       rpos[(size_t) r] = 131060 + r;
            else if (r < 16) rpos[(size_t) r] = 16384 + r * 31;
            else if (r < 40) rpos[(size_t) r] = 1500 + r * 19;
            else             rpos[(size_t) r] = 17 + r * 3;
        }
        verify_translate_and_attend(kQsaSegNvfp4, n_seq, 64, 1, 65536, 256, rseq, rpos, 2051,
                                    /*test_epoch_bump=*/true, /*test_graph_replay=*/true, st);
        std::printf("[PASS] 64-seq full sel_cap=2051 single-pass + indirect graph (nvfp4, 0-ULP)\n");
    }

    // 3. BMTP m=2 and m=4 intra-sequence block deduplication + ring_lo boundary safety
    for (int m_bmtp : {2, 4}) {
        const int n_seq = 16;
        const int n_active_seqs = 8;
        const int rows = n_active_seqs * m_bmtp;
        std::vector<int> rseq((size_t) rows);
        std::vector<long long> rpos((size_t) rows);
        const long long base_lens[4] = {20, 1520, 16400, 131000};
        for (int si = 0; si < n_active_seqs; ++si) {
            const long long p0 = base_lens[si % 4];
            for (int k = 0; k < m_bmtp; ++k) {
                const int r = si * m_bmtp + k;
                rseq[(size_t) r] = si;
                rpos[(size_t) r] = p0 + k;
            }
        }
        verify_translate_and_attend(kQsaSegNvfp4, n_seq, rows, m_bmtp, 4096, 256, rseq, rpos, 512,
                                    /*test_epoch_bump=*/false, /*test_graph_replay=*/false, st);
        std::printf("[PASS] BMTP m=%d intra-seq dedup & ring_lo boundary (nvfp4, 0-ULP)\n", m_bmtp);
    }

    // 4. Small cache (slots=1024, bypass=256) multi-chunk stepping & bypass eviction stress
    {
        const int n_seq = 32;
        std::vector<int> rseq(32);
        std::vector<long long> rpos(32);
        for (int r = 0; r < 32; ++r) {
            rseq[(size_t) r] = r;
            rpos[(size_t) r] = 16384 + (long long) r * 64;
        }
        verify_translate_and_attend(kQsaSegNvfp4, n_seq, 32, 1, 1024, 256, rseq, rpos, 2051,
                                    /*test_epoch_bump=*/false, /*test_graph_replay=*/false, st);
        std::printf("[PASS] small cache (slots=1024, bypass=256) multi-chunk & bypass stress (0-ULP)\n");
    }

    // 5. Adversarial `cell == -2` sentinel defense + tightened ring >= 2*slack + max_m_per_seq guard
    {
        const int n_seq = 4, n_kv = 2, head_dim = 256, ring = 1024, slots = 1024, bypass = 64, max_ctx = 4096;
        const int sel_cap = 16, slack = 64;
        SharedKvArena fx;
        fx.init(kQsaSegNvfp4, n_seq, n_kv, head_dim, ring, slots, bypass, max_ctx, sel_cap, 2, st);
        fx.mirror.ensure_rows(0, 2048);
        fx.mirror.ensure_rows(1, 2048);
        std::vector<int32_t> h_sel((size_t) 2 * sel_cap, -1);
        // Mix adversarial -2 sentinel, -1 pad, cold block cells, and hot ring cells
        h_sel[0] = -2;
        h_sel[1] = 4;
        h_sel[2] = -1;
        h_sel[3] = 1500;
        h_sel[sel_cap + 0] = 8;
        h_sel[sel_cap + 1] = -2;
        h_sel[sel_cap + 2] = 1600;
        std::vector<int32_t> h_cnt = {4, 3};
        std::vector<long long> h_at = {1500, 1500, 1600, 1600};
        DevBuf<int32_t> d_sel, d_cnt, d_out((size_t) 2 * sel_cap);
        DevBuf<long long> d_at;
        d_sel.upload(h_sel, st);
        d_cnt.upload(h_cnt, st);
        d_at.upload(h_at, st);
        QsaSegRowMap rm{};
        rm.slot[0] = 0;
        rm.slot[1] = 1;
        const Q4HkBatchLayer bL = fx.batch_layer();
        q4_hk_translate_shared_seqs(d_sel.ptr, sel_cap, d_cnt.ptr, 2, d_out.ptr, d_at.ptr, 1, slack, ring,
                                    fx.cache_base, slots, bypass, fx.d_seq_epoch.ptr, rm, nullptr, 0, bL,
                                    fx.bat_scratch, st);
        CK(cudaStreamSynchronize(st));
        const auto h_out = d_out.download((size_t) 2 * sel_cap, st);
        REQUIRE(h_out[0] == -1, "adversarial cell == -2 must normalize to -1 in row 0");
        REQUIRE(h_out[2] == -1, "cell == -1 must stay -1 in row 0");
        REQUIRE(h_out[1] >= fx.cache_base, "cold cell 4 must translate into cache");
        REQUIRE(h_out[3] == 0 * ring + (1500 % ring), "hot ring cell 1500 mismatch");
        REQUIRE(h_out[sel_cap + 0] >= fx.cache_base, "cold cell 8 must translate into cache");
        REQUIRE(h_out[sel_cap + 1] == -1, "adversarial cell == -2 must normalize to -1 in row 1");
        REQUIRE(h_out[sel_cap + 2] == 1 * ring + (1600 % ring), "hot ring cell 1600 mismatch");
        const auto h_mark = fx.bat_mark.download(fx.bat_mark.count, st);
        for (int32_t v : h_mark) REQUIRE(v == 0, "mark not zeroed after adversarial -2 translate");

        // Tightened ring guard: ring == 2 * slack (< 2 * slack + max_m_per_seq) must throw std::invalid_argument
        bool threw = false;
        try {
            q4_hk_translate_shared_seqs(d_sel.ptr, sel_cap, d_cnt.ptr, 2, d_out.ptr, d_at.ptr,
                                        /*max_m_per_seq=*/2, /*slack=*/64, /*ring=*/129,
                                        fx.cache_base, slots, bypass, fx.d_seq_epoch.ptr, rm, nullptr, 0, bL,
                                        fx.bat_scratch, st);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw, "ring < 2*slack + max_m_per_seq must throw std::invalid_argument");
        std::printf("[PASS] adversarial cell==-2 sentinel defense & ring >= 2*slack+max_m guard\n");
    }
}

void test_translate_shared_try(cudaStream_t st) {
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL) && !defined(STRATA_USE_HIP) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    const int n_seq = 2, n_kv = 2, head_dim = 256, ring = 1024, slots = 1024, bypass = 256, max_ctx = 8192;
    const int sel_cap = 256, slack = 64, max_rows = 32;
    const size_t rb = kv_nvfp4_bytes_per_row(n_kv, head_dim);
    SharedKvArena fx;
    fx.init(kQsaSegNvfp4, n_seq, n_kv, head_dim, ring, slots, bypass, max_ctx, sel_cap, max_rows, st);
    fx.mirror.ensure_rows(0, 8192);

    // Populate deterministic NVFP4 rows in ring and mirror [0..8191] via q4_hk_mirror_chunked.
    const int cache_base = fx.cache_base;
    const int total_rows = n_seq * ring + (slots + bypass) * 4;
    const Q4HkSharedLayer L = fx.shared_layer(0);
    for (int chunk_base = 0; chunk_base < 8192; chunk_base += ring) {
        std::vector<uint8_t> k_blk((size_t) ring * rb), v_blk((size_t) ring * rb);
        for (int r = 0; r < ring; ++r) {
            const int cell = chunk_base + r;
            for (size_t b = 0; b < rb; ++b) {
                k_blk[(size_t) r * rb + b] = static_cast<uint8_t>((cell * 29u + b * 7u + 0x11u) & 0xFFu);
                v_blk[(size_t) r * rb + b] = static_cast<uint8_t>((cell * 53u + b * 11u + 0xA3u) & 0xFFu);
            }
        }
        CK(cudaMemcpyAsync(fx.k_nv4.ptr, k_blk.data(), k_blk.size(), cudaMemcpyHostToDevice, st));
        CK(cudaMemcpyAsync(fx.v_nv4.ptr, v_blk.data(), v_blk.size(), cudaMemcpyHostToDevice, st));
        q4_hk_mirror_chunked(L, nullptr, chunk_base, ring, ring, 0, st);
    }
    // Keep newest ring rows coherent for ring cells [7168..8191] (ring_lo = 8192 - 1024 + 64 = 7232).
    const long long ring_lo = 8192 - ring + slack;
    int32_t* h_counters = nullptr;
    CK(cudaHostAlloc(&h_counters, 16 * sizeof(int32_t), cudaHostAllocPortable));
    std::memset(h_counters, 0, 16 * sizeof(int32_t));

    // (a) Bit-exact parity vs legacy q4_hk_translate_shared on rows=32 shared-block prefill.
    {
        std::vector<int32_t> h_sel((size_t) max_rows * sel_cap, -1);
        std::vector<int32_t> h_cnt(max_rows, sel_cap);
        for (int r = 0; r < max_rows; ++r) {
            for (int j = 0; j < sel_cap; ++j) {
                h_sel[(size_t) r * sel_cap + j] = (j < 192) ? ((j + (r & 3)) % 512) * 4 + (j & 3)
                                                            : 7240 + ((j + r) % 900);
            }
        }
        DevBuf<int32_t> d_sel, d_cnt, d_out_ref((size_t) max_rows * sel_cap), d_out_try((size_t) max_rows * sel_cap);
        d_sel.upload(h_sel, st);
        d_cnt.upload(h_cnt, st);

        // Legacy run
        q4_hk_clear(fx.ent.ptr, slots, st);
        fx.ref_mark.zero(st);
        q4_hk_reset_counters(fx.ref_scratch, st);
        q4_hk_translate_shared(d_sel.ptr, sel_cap, d_cnt.ptr, max_rows, d_out_ref.ptr, ring_lo, nullptr, max_rows,
                               slack, ring, 0, cache_base, slots, bypass, fx.d_seq_epoch.ptr, L, fx.ref_scratch, st);
        const auto ref_ids = d_out_ref.download((size_t) max_rows * sel_cap, st);
        const auto ref_k = fx.k_nv4.download((size_t) total_rows * rb, st);
        const auto ref_v = fx.v_nv4.download((size_t) total_rows * rb, st);

        // Try run
        q4_hk_clear(fx.ent.ptr, slots, st);
        fx.ref_mark.zero(st);
        q4_hk_reset_counters(fx.ref_scratch, st);
        unsigned long long m0 = 0, b0 = 0, c0 = 0, m1 = 0, b1 = 0, c1 = 0;
        q4_hk_totals(fx.ref_scratch, &m0, &b0, &c0);
        int used_bypass = -1;
        const bool ok = q4_hk_translate_shared_try(d_sel.ptr, sel_cap, d_cnt.ptr, max_rows, d_out_try.ptr, ring_lo,
                                                   nullptr, max_rows, slack, ring, 0, cache_base, slots, bypass,
                                                   fx.d_seq_epoch.ptr, L, fx.ref_scratch, h_counters, &used_bypass,
                                                   st);
        REQUIRE(ok, "shared-block rows=32 try must succeed");
        REQUIRE(used_bypass == 0, "shared-block rows=32 try must use 0 bypass slots");
        const auto try_ids = d_out_try.download((size_t) max_rows * sel_cap, st);
        const auto try_k = fx.k_nv4.download((size_t) total_rows * rb, st);
        const auto try_v = fx.v_nv4.download((size_t) total_rows * rb, st);
        for (size_t i = 0; i < ref_ids.size(); ++i) {
            const int32_t ir = ref_ids[i], it = try_ids[i];
            REQUIRE(ir >= 0 && it >= 0, "translated row id must be non-negative");
            if (h_sel[i] >= ring_lo) REQUIRE(ir == it, "ring cell translation mismatch");
            REQUIRE(std::memcmp(ref_k.data() + (size_t) ir * rb, try_k.data() + (size_t) it * rb, rb) == 0,
                    "translated K row bytes mismatch vs legacy");
            REQUIRE(std::memcmp(ref_v.data() + (size_t) ir * rb, try_v.data() + (size_t) it * rb, rb) == 0,
                    "translated V row bytes mismatch vs legacy");
        }
        q4_hk_totals(fx.ref_scratch, &m1, &b1, &c1);
        REQUIRE(c1 == c0 + 1ull, "calls must increment by 1 on try success");
        const auto h_mark = fx.ref_mark.download(fx.ref_mark.count, st);
        for (int32_t v : h_mark) REQUIRE(v == 0, "mark not zeroed after rows=32 try success");
    }

    // (b) Hostile miss_cap overflow: no __trap(), all marks cleared, calls unchanged, subsequent rows=4 retry succeeds.
    {
        q4_hk_clear(fx.ent.ptr, slots, st);
        fx.ref_mark.zero(st);
        q4_hk_reset_counters(fx.ref_scratch, st);
        unsigned long long m0 = 0, b0 = 0, c0 = 0, m1 = 0, b1 = 0, c1 = 0;
        q4_hk_totals(fx.ref_scratch, &m0, &b0, &c0);

        std::vector<int32_t> h_sel((size_t) max_rows * sel_cap, -1);
        std::vector<int32_t> h_cnt(max_rows, 64);
        for (int r = 0; r < max_rows; ++r) {
            for (int j = 0; j < 64; ++j) h_sel[(size_t) r * sel_cap + j] = ((r * 2 + j) % 256) * 4 + (j & 3);
        }
        DevBuf<int32_t> d_sel, d_cnt, d_out((size_t) max_rows * sel_cap);
        d_sel.upload(h_sel, st);
        d_cnt.upload(h_cnt, st);

        Q4HkScratch small_s = fx.ref_scratch;
        small_s.miss_cap = 4;
        int used_bypass = 99;
        const bool ok_ov = q4_hk_translate_shared_try(d_sel.ptr, sel_cap, d_cnt.ptr, max_rows, d_out.ptr, ring_lo,
                                                      nullptr, max_rows, slack, ring, 0, cache_base, slots, bypass,
                                                      fx.d_seq_epoch.ptr, L, small_s, h_counters, &used_bypass, st);
        REQUIRE(!ok_ov, "miss_cap=4 overflow must return false");
        REQUIRE(used_bypass == 0, "miss_cap overflow must report used_bypass=0");
        q4_hk_totals(fx.ref_scratch, &m1, &b1, &c1);
        REQUIRE(c1 == c0, "calls must not increment on miss_cap overflow");
        const auto h_mark = fx.ref_mark.download(fx.ref_mark.count, st);
        for (int32_t v : h_mark) REQUIRE(v == 0, "dangling mark left after miss_cap overflow");

        // Subsequent valid rows=4 retry on full scratch must succeed cleanly.
        const bool ok_retry = q4_hk_translate_shared_try(d_sel.ptr, sel_cap, d_cnt.ptr, 4, d_out.ptr, ring_lo,
                                                         nullptr, 4, slack, ring, 0, cache_base, slots, bypass,
                                                         fx.d_seq_epoch.ptr, L, fx.ref_scratch, h_counters,
                                                         &used_bypass, st);
        REQUIRE(ok_retry, "rows=4 retry after miss_cap overflow must succeed");
        const auto h_mark2 = fx.ref_mark.download(fx.ref_mark.count, st);
        for (int32_t v : h_mark2) REQUIRE(v == 0, "mark not zeroed after miss_cap retry");
    }

    // (c) Hostile bypass overflow (slots=32 -> 1 set, bypass=1, 40 distinct cold blocks): no __trap(), clean unmark, valid rows=4 retry.
    {
        constexpr int kTinySlots = 32;
        constexpr int kTinyBypass = 1;
        q4_hk_clear(fx.ent.ptr, kTinySlots, st);
        fx.ref_mark.zero(st);
        q4_hk_reset_counters(fx.ref_scratch, st);
        unsigned long long m0 = 0, b0 = 0, c0 = 0, m1 = 0, b1 = 0, c1 = 0;
        q4_hk_totals(fx.ref_scratch, &m0, &b0, &c0);

        std::vector<int32_t> h_sel((size_t) max_rows * sel_cap, -1);
        std::vector<int32_t> h_cnt(max_rows, 0);
        for (int r = 0; r < max_rows; ++r) {
            h_cnt[r] = 40;
            for (int j = 0; j < 40; ++j) h_sel[(size_t) r * sel_cap + j] = (r + j) * 4;
        }
        DevBuf<int32_t> d_sel, d_cnt, d_out((size_t) max_rows * sel_cap);
        d_sel.upload(h_sel, st);
        d_cnt.upload(h_cnt, st);

        int used_bypass = 99;
        const bool ok_bp = q4_hk_translate_shared_try(d_sel.ptr, sel_cap, d_cnt.ptr, max_rows, d_out.ptr, ring_lo,
                                                      nullptr, max_rows, slack, ring, 0, cache_base, kTinySlots,
                                                      kTinyBypass, fx.d_seq_epoch.ptr, L, fx.ref_scratch, h_counters,
                                                      &used_bypass, st);
        REQUIRE(!ok_bp, "bypass=1 overflow with 40+ disjoint blocks must return false");
        REQUIRE(used_bypass == 0, "bypass overflow must report used_bypass=0");
        q4_hk_totals(fx.ref_scratch, &m1, &b1, &c1);
        REQUIRE(c1 == c0, "calls must not increment on bypass overflow");
        const auto h_mark = fx.ref_mark.download(fx.ref_mark.count, st);
        for (int32_t v : h_mark) REQUIRE(v == 0, "dangling mark left after bypass overflow");

        // Valid rows=4 retry with <= 33 distinct blocks (8 blocks per row, shared across rows -> 11 distinct) must succeed.
        std::vector<int32_t> h_cnt4(4, 8);
        d_cnt.upload(h_cnt4, st);
        const bool ok_retry = q4_hk_translate_shared_try(d_sel.ptr, sel_cap, d_cnt.ptr, 4, d_out.ptr, ring_lo,
                                                         nullptr, 4, slack, ring, 0, cache_base, kTinySlots,
                                                         kTinyBypass, fx.d_seq_epoch.ptr, L, fx.ref_scratch, h_counters,
                                                         &used_bypass, st);
        REQUIRE(ok_retry, "rows=4 retry after bypass overflow must succeed");
        const auto ids4 = d_out.download((size_t) 4 * sel_cap, st);
        const auto k4 = fx.k_nv4.download((size_t) total_rows * rb, st);
        for (int r = 0; r < 4; ++r) {
            for (int j = 0; j < 8; ++j) {
                const int cell = h_sel[(size_t) r * sel_cap + j];
                const int32_t row_id = ids4[(size_t) r * sel_cap + j];
                REQUIRE(row_id >= cache_base, "retry cold cell must translate into cache");
                for (size_t b = 0; b < rb; ++b) {
                    const uint8_t want = static_cast<uint8_t>((cell * 29u + b * 7u + 0x11u) & 0xFFu);
                    REQUIRE(k4[(size_t) row_id * rb + b] == want, "retry K byte mismatch vs mirror");
                }
            }
        }
        const auto h_mark2 = fx.ref_mark.download(fx.ref_mark.count, st);
        for (int32_t v : h_mark2) REQUIRE(v == 0, "mark not zeroed after bypass retry");

        // Multi-CTA bypass-overflow concurrency stress loop: 200 rounds of rows=32, slots=32 (1 set), bypass=1
        // with shifting disjoint blocks so concurrent CTAs race on counters[2] abort without deadlock or UB.
        for (int iter = 0; iter < 200; ++iter) {
            const int blk_base = (iter * 7) % 1000;
            for (int r = 0; r < max_rows; ++r) {
                h_cnt[r] = 40;
                for (int j = 0; j < 40; ++j) h_sel[(size_t) r * sel_cap + j] = (blk_base + r + j) * 4;
            }
            d_sel.upload(h_sel, st);
            d_cnt.upload(h_cnt, st);
            int stress_bp = -1;
            const bool ok_s = q4_hk_translate_shared_try(d_sel.ptr, sel_cap, d_cnt.ptr, max_rows, d_out.ptr, ring_lo,
                                                         nullptr, max_rows, slack, ring, 0, cache_base, kTinySlots,
                                                         kTinyBypass, fx.d_seq_epoch.ptr, L, fx.ref_scratch,
                                                         h_counters, &stress_bp, st);
            REQUIRE(!ok_s, "stress bypass=1 with 71 disjoint blocks must overflow and return false");
            REQUIRE(stress_bp == 0, "stress bypass overflow must report used_bypass=0");
            const auto mk_s = fx.ref_mark.download(fx.ref_mark.count, st);
            for (int32_t v : mk_s) REQUIRE(v == 0, "dangling mark left during bypass overflow stress loop");
        }

        // Post-stress valid rows=4 call must still produce exact mirror K/V bytes.
        for (int r = 0; r < 4; ++r) {
            h_cnt4[r] = 8;
            for (int j = 0; j < 8; ++j) h_sel[(size_t) r * sel_cap + j] = (r + j) * 4;
        }
        d_sel.upload(h_sel, st);
        d_cnt.upload(h_cnt4, st);
        int post_bp = -1;
        const bool ok_post = q4_hk_translate_shared_try(d_sel.ptr, sel_cap, d_cnt.ptr, 4, d_out.ptr, ring_lo,
                                                        nullptr, 4, slack, ring, 0, cache_base, kTinySlots,
                                                        kTinyBypass, fx.d_seq_epoch.ptr, L, fx.ref_scratch,
                                                        h_counters, &post_bp, st);
        REQUIRE(ok_post, "post-stress rows=4 call must succeed");
        const auto ids_post = d_out.download((size_t) 4 * sel_cap, st);
        const auto k_post = fx.k_nv4.download((size_t) total_rows * rb, st);
        const auto v_post = fx.v_nv4.download((size_t) total_rows * rb, st);
        for (int r = 0; r < 4; ++r) {
            for (int j = 0; j < 8; ++j) {
                const int cell = h_sel[(size_t) r * sel_cap + j];
                const int32_t row_id = ids_post[(size_t) r * sel_cap + j];
                REQUIRE(row_id >= cache_base, "post-stress cold cell must translate into cache");
                for (size_t b = 0; b < rb; ++b) {
                    const uint8_t want_k = static_cast<uint8_t>((cell * 29u + b * 7u + 0x11u) & 0xFFu);
                    const uint8_t want_v = static_cast<uint8_t>((cell * 53u + b * 11u + 0xA3u) & 0xFFu);
                    REQUIRE(k_post[(size_t) row_id * rb + b] == want_k, "post-stress K byte mismatch vs mirror");
                    REQUIRE(v_post[(size_t) row_id * rb + b] == want_v, "post-stress V byte mismatch vs mirror");
                }
            }
        }
        const auto mk_post = fx.ref_mark.download(fx.ref_mark.count, st);
        for (int32_t v : mk_post) REQUIRE(v == 0, "mark not zeroed after post-stress rows=4 call");
    }

    // (d) Reject graph `at != nullptr` with invalid_argument.
    {
        DevBuf<long long> d_at(1);
        DevBuf<int32_t> d_sel(sel_cap), d_cnt(1), d_out(sel_cap);
        bool threw = false;
        try {
            (void) q4_hk_translate_shared_try(d_sel.ptr, sel_cap, d_cnt.ptr, 1, d_out.ptr, ring_lo, d_at.ptr, 1,
                                              slack, ring, 0, cache_base, slots, bypass, fx.d_seq_epoch.ptr, L,
                                              fx.ref_scratch, h_counters, nullptr, st);
        } catch (const std::invalid_argument&) {
            threw = true;
        }
        REQUIRE(threw, "q4_hk_translate_shared_try must reject non-null `at`");
    }

    CK(cudaFreeHost(h_counters));
    std::printf("[PASS] q4_hk_translate_shared_try (rows=32 parity, miss_cap & bypass overflow, rows=4 retry)\n");
#else
    (void) st;
#endif
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no GPU device available\n");
        return 77;
    }
    CK(cudaSetDevice(0));
    cudaStream_t st = nullptr;
    CK(cudaStreamCreate(&st));

    test_env_override_lifecycle();
    test_store_mirror_all_formats(st);
    test_translate_matrix(st);
    test_translate_shared_try(st);

    CK(cudaStreamDestroy(st));
    std::printf("ALL poly_batch_hostkv_test CHECKS PASSED\n");
    return 0;
}
