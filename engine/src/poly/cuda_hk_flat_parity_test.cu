// src/poly/cuda_hk_flat_parity_test.cu - Target-silicon CUDA L1 parity tests for:
//  1) Ephemeral shared flat-KV NVFP4 prefill (CudaHkFlatStore + make_cuda_hk_chunk_ops backed by HkSlabPool &
//     race-free async table staging) across multi-seq BYIELD interleaving, chunk-8192 growth without sync,
//     ring wraparound, non-zero prefix resume, lower-bound n=16 verify_attn, and Wave-2 short-resume refusal:
//     - 0-byte diff on permanent per-sequence NVFP4 kv_ring
//     - 0-byte diff on pinned HkChunkedMirror host bytes across all rows and chunk boundaries
//     - q4_qsa_attend_v3 (ungated & fused sigmoid gate) vs q4_hk_translate_shared + q4_qsa_attend_nvfp4
//       (+ mul_sigmoid) output parity (max_abs_err <= 1e-4)
//  2) q4_qsa_score_f16 Tensor Core vs tiled scorer parity on max_blocks=4096, rows=64.
#include "cuda_hk_flat_prefill.hpp"
#include "cuda_hw_topo.hpp"
#include "hk_chunked_mirror.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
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

// Reference baseline store_hk_seq for NVFP4 (chunked by `ring`, writes ring + mirrors to pinned host chunks).
void ref_store_nvfp4(const float* d_k, const float* d_v, uint8_t* k_ring_dev, uint8_t* v_ring_dev,
                     const HkChunkedMirror& mirror, int seq, int slot, int64_t pos, int n,
                     int ring, int n_kv, int head_dim, cudaStream_t st) {
    const size_t rb = kv_nvfp4_bytes_per_row(n_kv, head_dim);
    const size_t kv_stride = static_cast<size_t>(n_kv) * static_cast<size_t>(head_dim);
    const int ring_base = seq * ring;
    Q4HkSharedLayer L{};
    L.ent = nullptr;
    L.n_planes = 2;
    L.plane[0] = {k_ring_dev, mirror.device_chunk_table(seq, slot, 0), static_cast<int>(rb), static_cast<int>(rb), 0};
    L.plane[1] = {v_ring_dev, mirror.device_chunk_table(seq, slot, 1), static_cast<int>(rb), static_cast<int>(rb), 0};
    for (int s0 = 0, step = 0; s0 < n; s0 += step) {
        step = std::min(ring, n - s0);
        const int64_t r0 = pos + s0;
        q4_kv_store_nvfp4(d_k + static_cast<size_t>(s0) * kv_stride,
                          d_v + static_cast<size_t>(s0) * kv_stride,
                          k_ring_dev + static_cast<size_t>(ring_base) * rb,
                          v_ring_dev + static_cast<size_t>(ring_base) * rb,
                          n_kv, head_dim, r0, step, st, ring);
        q4_hk_mirror_chunked(L, nullptr, r0, step, ring, ring_base, st);
    }
}

void generate_kv(std::vector<float>& k, std::vector<float>& v, int n, int kv_stride, uint32_t seed) {
    k.resize(static_cast<size_t>(n) * static_cast<size_t>(kv_stride));
    v.resize(static_cast<size_t>(n) * static_cast<size_t>(kv_stride));
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
    for (size_t i = 0; i < k.size(); ++i) {
        k[i] = dist(rng);
        v[i] = dist(rng);
    }
}

void verify_ring_and_mirror_bit_exact(const DevBuf<uint8_t>& ref_k_ring, const DevBuf<uint8_t>& ref_v_ring,
                                      const DevBuf<uint8_t>& flat_k_ring, const DevBuf<uint8_t>& flat_v_ring,
                                      const HkChunkedMirror& ref_m, const HkChunkedMirror& flat_m,
                                      int seq, int slot, int64_t valid_rows, int ring, size_t rb,
                                      cudaStream_t st, const char* tag) {
    CK(cudaStreamSynchronize(st));
    const size_t ring_bytes = static_cast<size_t>(ring) * rb;
    const size_t ring_off = static_cast<size_t>(seq) * ring_bytes;
    std::vector<uint8_t> rk(ring_bytes), rv(ring_bytes), fk(ring_bytes), fv(ring_bytes);
    CK(cudaMemcpy(rk.data(), ref_k_ring.ptr + ring_off, ring_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(rv.data(), ref_v_ring.ptr + ring_off, ring_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fk.data(), flat_k_ring.ptr + ring_off, ring_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(fv.data(), flat_v_ring.ptr + ring_off, ring_bytes, cudaMemcpyDeviceToHost));
    REQUIRE(rk == fk, (std::string(tag) + ": permanent K kv_ring byte mismatch").c_str());
    REQUIRE(rv == fv, (std::string(tag) + ": permanent V kv_ring byte mismatch").c_str());

    if (valid_rows > 0) {
        const size_t all_bytes = static_cast<size_t>(valid_rows) * rb;
        std::vector<uint8_t> mk_ref(all_bytes), mv_ref(all_bytes), mk_flat(all_bytes), mv_flat(all_bytes);
        ref_m.copy_from_host_chunks(seq, slot, 0, 0, valid_rows, mk_ref.data());
        ref_m.copy_from_host_chunks(seq, slot, 1, 0, valid_rows, mv_ref.data());
        flat_m.copy_from_host_chunks(seq, slot, 0, 0, valid_rows, mk_flat.data());
        flat_m.copy_from_host_chunks(seq, slot, 1, 0, valid_rows, mv_flat.data());
        REQUIRE(mk_ref == mk_flat, (std::string(tag) + ": pinned host mirror K byte mismatch").c_str());
        REQUIRE(mv_ref == mv_flat, (std::string(tag) + ": pinned host mirror V byte mismatch").c_str());
    }
}

void verify_attend_parity(const CudaHkFlatStore& flat_store, const DevBuf<uint8_t>& ref_k_pool,
                          const DevBuf<uint8_t>& ref_v_pool, const HkChunkedMirror& ref_m,
                          DevBuf<uint64_t>& ref_ent, const DevBuf<uint32_t>& d_seq_epoch,
                          Q4HkScratch& ref_scratch, int seq, int slot, int64_t q_pos, int64_t store_end,
                          int n_attend, int ring, int cache_base, int slots, int bypass,
                          int n_head, int n_kv, int head_dim, cudaStream_t st, const char* tag) {
    constexpr int kSelCap = 128;  // 32 blocks x 4 cells/block (strictly ascending)
    constexpr int kHkSlack = 64;
    const size_t rb = kv_nvfp4_bytes_per_row(n_kv, head_dim);
    const size_t hq = static_cast<size_t>(n_head) * static_cast<size_t>(head_dim);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(head_dim));
    const int64_t total_kv = store_end;
    const int n_blocks_avail = static_cast<int>(total_kv / 4);

    // Build deterministic strictly-ascending selected cell lists spanning early cold chunks + hot ring.
    std::mt19937 rng(0x51A7u ^ static_cast<uint32_t>(seq * 977 + q_pos));
    std::vector<int32_t> h_sel_ids(static_cast<size_t>(n_attend) * kSelCap, 0);
    std::vector<int32_t> h_sel_count(static_cast<size_t>(n_attend), 0);
    for (int r = 0; r < n_attend; ++r) {
        const int64_t cur_end = q_pos + r + 1;
        const int max_b = std::min(n_blocks_avail, static_cast<int>(cur_end / 4));
        std::vector<int> chosen_blocks;
        // Include sink blocks 0, 1, newest block (hot ring when q_pos is near store_end), and random mid blocks.
        if (max_b > 0) chosen_blocks.push_back(0);
        if (max_b > 1) chosen_blocks.push_back(1);
        if (max_b > 2) chosen_blocks.push_back(max_b - 1);
        const int target_b = std::min(kSelCap / 4, max_b);
        std::uniform_int_distribution<int> bdist(0, std::max(0, max_b - 1));
        while (static_cast<int>(chosen_blocks.size()) < target_b) {
            chosen_blocks.push_back(bdist(rng));
        }
        std::sort(chosen_blocks.begin(), chosen_blocks.end());
        chosen_blocks.erase(std::unique(chosen_blocks.begin(), chosen_blocks.end()), chosen_blocks.end());
        int cnt = 0;
        for (int b : chosen_blocks) {
            for (int c = 0; c < 4 && cnt < kSelCap; ++c) {
                h_sel_ids[static_cast<size_t>(r) * kSelCap + cnt++] = b * 4 + c;
            }
        }
        h_sel_count[static_cast<size_t>(r)] = cnt;
    }

    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::vector<float> h_q(static_cast<size_t>(n_attend) * hq);
    std::vector<float> h_qg(static_cast<size_t>(n_attend) * 2 * hq);
    for (float& x : h_q) x = fdist(rng);
    for (float& x : h_qg) x = fdist(rng);

    DevBuf<float> d_q(h_q.size()), d_qg(h_qg.size());
    DevBuf<int32_t> d_sel_ids(h_sel_ids.size()), d_sel_count(h_sel_count.size());
    DevBuf<int32_t> d_hk_ids(static_cast<size_t>(n_attend) * kSelCap);
    DevBuf<float> d_ref_out(h_q.size()), d_flat_ungated(h_q.size()), d_flat_gated(h_q.size());
    const size_t score_floats = size_t(4) << 20;
    DevBuf<float> d_score(score_floats);

    d_q.upload(h_q, st);
    d_qg.upload(h_qg, st);
    d_sel_ids.upload(h_sel_ids, st);
    d_sel_count.upload(h_sel_count, st);

    // Reference path: q4_hk_translate_shared (in <= 32-row chunks) + q4_qsa_attend_nvfp4(sel_sorted=false).
    CK(cudaMemsetAsync(ref_ent.ptr, 0, ref_ent.count * sizeof(uint64_t), st));
    Q4HkSharedLayer L_ref{};
    L_ref.ent = ref_ent.ptr;
    L_ref.n_planes = 2;
    L_ref.plane[0] = {ref_k_pool.ptr, ref_m.device_chunk_table(seq, slot, 0), static_cast<int>(rb), static_cast<int>(rb), 0};
    L_ref.plane[1] = {ref_v_pool.ptr, ref_m.device_chunk_table(seq, slot, 1), static_cast<int>(rb), static_cast<int>(rb), 0};

    constexpr int kRefStep = 32;
    const int64_t ring_lo = std::max<int64_t>(0, total_kv - ring + kHkSlack);
    for (int sub = 0; sub < n_attend; sub += kRefStep) {
        const int sm = std::min(kRefStep, n_attend - sub);
        q4_hk_translate_shared(d_sel_ids.ptr + static_cast<size_t>(sub) * kSelCap, kSelCap,
                               d_sel_count.ptr + sub, sm, d_hk_ids.ptr, ring_lo, nullptr, n_attend,
                               kHkSlack, ring, seq * ring, cache_base, slots, bypass,
                               d_seq_epoch.ptr + seq, L_ref, ref_scratch, st);
        q4_qsa_attend_nvfp4(d_q.ptr + static_cast<size_t>(sub) * hq, ref_k_pool.ptr, ref_v_pool.ptr,
                            d_hk_ids.ptr, kSelCap, d_sel_count.ptr + sub,
                            d_ref_out.ptr + static_cast<size_t>(sub) * hq,
                            d_score.ptr, score_floats, head_dim, n_head, n_kv, sm, attn_scale, 0, st
#if defined(STRATA_POLY_HAS_KV_COW)
                            , nullptr
#endif
                            , /*sel_sorted=*/false);
    }

    // Flat path (ungated): single-launch attend_nvfp4(qg=nullptr).
    bool gated_done_u = true;
    flat_store.attend_nvfp4(slot, d_q.ptr, d_flat_ungated.ptr, d_sel_ids.ptr, kSelCap, d_sel_count.ptr,
                            d_score.ptr, score_floats, head_dim, n_head, n_kv, n_attend, attn_scale,
                            static_cast<int>(total_kv), st, nullptr, nullptr, &gated_done_u);
    REQUIRE(!gated_done_u, (std::string(tag) + ": ungated attend must report gated_done=false").c_str());

    // Flat path (fused sigmoid gate -> FP32 output): single-launch attend_nvfp4(qg=d_qg, q8_out=nullptr).
    bool gated_done_g = false;
    flat_store.attend_nvfp4(slot, d_q.ptr, d_flat_gated.ptr, d_sel_ids.ptr, kSelCap, d_sel_count.ptr,
                            d_score.ptr, score_floats, head_dim, n_head, n_kv, n_attend, attn_scale,
                            static_cast<int>(total_kv), st, d_qg.ptr, nullptr, &gated_done_g);

    std::vector<float> ref_u = d_ref_out.download(h_q.size(), st);
    std::vector<float> got_u = d_flat_ungated.download(h_q.size(), st);
    float max_err_u = 0.0f;
    for (size_t i = 0; i < ref_u.size(); ++i) {
        REQUIRE(std::isfinite(got_u[i]), (std::string(tag) + ": non-finite ungated output").c_str());
        max_err_u = std::max(max_err_u, std::fabs(ref_u[i] - got_u[i]));
    }
    std::printf("  [%s] ungated max_abs_err = %.3e\n", tag, max_err_u);
    REQUIRE(max_err_u <= 1e-4f, (std::string(tag) + ": ungated max_abs_err > 1e-4").c_str());

    // Compare fused gated output against reference ungated + mul_sigmoid.
    if (gated_done_g) {
        mul_sigmoid(d_ref_out.ptr, d_qg.ptr + head_dim, head_dim, n_attend * n_head, 2 * head_dim, false, st);
        std::vector<float> ref_g = d_ref_out.download(h_q.size(), st);
        std::vector<float> got_g = d_flat_gated.download(h_q.size(), st);
        float max_err_g = 0.0f;
        for (size_t i = 0; i < ref_g.size(); ++i) {
            REQUIRE(std::isfinite(got_g[i]), (std::string(tag) + ": non-finite gated output").c_str());
            max_err_g = std::max(max_err_g, std::fabs(ref_g[i] - got_g[i]));
        }
        std::printf("  [%s] fused-gate max_abs_err = %.3e\n", tag, max_err_g);
        REQUIRE(max_err_g <= 1e-4f, (std::string(tag) + ": fused-gate max_abs_err > 1e-4").c_str());
    }
}

void test_flat_byield_refill_and_slab_parity(cudaStream_t st) {
    std::printf("--- Test 1: CudaHkFlatStore + HkSlabPool + Async Table Upload Parity ---\n");
    constexpr int kNSeq = 2;
    constexpr int kNSlots = 1;
    constexpr int kNHead = 16;
    constexpr int kNKv = 2;
    constexpr int kHeadDim = 256;
    constexpr int kRing = 1024;
    constexpr int kSlots = 1024;
    constexpr int kBypass = 256;
    constexpr int64_t kMaxCtx = 16384;  // 2 chunks (chunk 0: [0..8192), chunk 1: [8192..16384))
    const size_t rb = kv_nvfp4_bytes_per_row(kNKv, kHeadDim);
    const int kv_stride = kNKv * kHeadDim;
    const int cache_base = kNSeq * kRing;
    const int total_pool_rows = cache_base + 4 * (kSlots + kBypass);

    // Enable CudaHkFlatStore via test override (tests CUDA path on both sm_89 and sm_120).
    set_cuda_hk_flat_prefill_override_for_test(1);

    DevBuf<uint8_t> ref_k_pool(static_cast<size_t>(total_pool_rows) * rb);
    DevBuf<uint8_t> ref_v_pool(static_cast<size_t>(total_pool_rows) * rb);
    DevBuf<uint8_t> flat_k_pool(static_cast<size_t>(total_pool_rows) * rb);
    DevBuf<uint8_t> flat_v_pool(static_cast<size_t>(total_pool_rows) * rb);
    DevBuf<uint64_t> ref_ent(kSlots);
    HkEpochTable epochs;
    epochs.init(kNSeq);
    DevBuf<uint32_t> d_seq_epoch(kNSeq);
    d_seq_epoch.upload(epochs.all(), st);

    const size_t mark_len = static_cast<size_t>((kMaxCtx + 3) / 4 + 8);
    const int miss_cap = 32 * (128 / 4 + 2);
    DevBuf<int32_t> ref_mark(mark_len), ref_miss_blk(miss_cap), ref_miss_slot(miss_cap), ref_counters(16);
    Q4HkScratch ref_scratch{ref_mark.ptr, ref_miss_blk.ptr, ref_miss_slot.ptr, ref_counters.ptr, miss_cap};
    q4_hk_reset_counters(ref_scratch, st);

    // Both mirrors use make_cuda_hk_chunk_ops (HkSlabPool + pinned async staging table, sync_on_grow=false);
    // verify reference mirror with sync_on_grow=true vs flat mirror with sync_on_grow=false!
    void* st_void = static_cast<void*>(st);
    const size_t max_chunks = static_cast<size_t>((kMaxCtx + kHkChunkRows - 1) / kHkChunkRows);
    const size_t total_tables = static_cast<size_t>(kNSeq) * kNSlots * 2;
    auto sync_cb = [st](const char*) { CK(cudaStreamSynchronize(st)); };

    // Verify non-whitelisted / AUTOTUNE=0 baseline gate: when disabled, make_cuda_hk_chunk_ops returns
    // byte-identical synchronous single-chunk ops (sync_on_grow == true, no slab pool / async stage).
    set_cuda_hk_flat_prefill_override_for_test(0);
    {
        HkChunkOps base_ops = make_cuda_hk_chunk_ops(0, false, &st_void, sync_cb, total_tables, max_chunks, 4, 2);
        REQUIRE(base_ops.sync_on_grow, "make_cuda_hk_chunk_ops must keep sync_on_grow=true when flat prefill is off");
    }
    set_cuda_hk_flat_prefill_override_for_test(1);

    // Reference mirror forces sync_on_grow=true; flat mirror exercises zero-sync async grow (sync_on_grow=false).
    HkChunkOps ref_ops = make_cuda_hk_chunk_ops(0, false, &st_void, sync_cb, total_tables, max_chunks, 4, 2);
    ref_ops.sync_on_grow = true;
    HkChunkOps flat_ops = make_cuda_hk_chunk_ops(0, false, &st_void, sync_cb, total_tables, max_chunks, 4, 2);
    REQUIRE(!flat_ops.sync_on_grow, "make_cuda_hk_chunk_ops must enable zero-sync async grow when pinned stage succeeds");

    HkChunkedMirror ref_mirror, flat_mirror;
    ref_mirror.init(kNSeq, kNSlots, {rb, rb}, kMaxCtx, std::move(ref_ops));
    flat_mirror.init(kNSeq, kNSlots, {rb, rb}, kMaxCtx, std::move(flat_ops));

    CudaHkFlatStore flat_store;
    flat_store.configure(/*device=*/0, /*split=*/false, /*n_qsa_layers=*/1, kMaxCtx, rb, /*slot_map=*/{0});

    DevBuf<float> d_k, d_v;
    std::vector<float> h_k, h_v;

    auto run_step = [&](int seq, int64_t pos, int n, uint32_t seed, bool via_flat, const char* step_tag) {
        ref_mirror.ensure_rows(seq, pos + n);
        flat_mirror.ensure_rows(seq, pos + n);
        generate_kv(h_k, h_v, n, kv_stride, seed);
        d_k.upload(h_k, st);
        d_v.upload(h_v, st);
        ref_store_nvfp4(d_k.ptr, d_v.ptr, ref_k_pool.ptr, ref_v_pool.ptr, ref_mirror,
                        seq, 0, pos, n, kRing, kNKv, kHeadDim, st);
        if (via_flat) {
            const bool handled = flat_store.store_nvfp4(
                /*is_qsa=*/true, /*nvfp4_kv=*/true, /*recording=*/false, /*has_at=*/false,
                /*hk_mirror_slot=*/0, seq, pos, n, kRing, kNKv, kHeadDim,
                d_k.ptr, d_v.ptr, flat_k_pool.ptr, flat_v_pool.ptr, flat_mirror, st_void);
            REQUIRE(handled, (std::string(step_tag) + ": flat_store.store_nvfp4 returned false").c_str());
            REQUIRE(flat_store.can_attend(0, seq, pos + n, n, 4096),
                    (std::string(step_tag) + ": flat_store.can_attend returned false").c_str());
        } else {
            flat_store.invalidate_seq(seq);
            ref_store_nvfp4(d_k.ptr, d_v.ptr, flat_k_pool.ptr, flat_v_pool.ptr, flat_mirror,
                            seq, 0, pos, n, kRing, kNKv, kHeadDim, st);
        }
        verify_ring_and_mirror_bit_exact(ref_k_pool, ref_v_pool, flat_k_pool, flat_v_pool,
                                         ref_mirror, flat_mirror, seq, 0, pos + n, kRing, rb, st, step_tag);
    };

    // Step 1: seq 0 cold start pos=0..4096 (kResetAtZero).
    run_step(/*seq=*/0, /*pos=*/0, /*n=*/4096, 0x1001u, /*via_flat=*/true, "seq0[0..4096]");
    REQUIRE(flat_store.state().owner_seq() == 0 && flat_store.state().layer_valid_end(0) == 4096,
            "seq 0 owns flat buffer up to 4096");

    // Step 2: BYIELD switch to seq 1 pos=0..2048 (switches owner, kResetAtZero).
    run_step(/*seq=*/1, /*pos=*/0, /*n=*/2048, 0x2001u, /*via_flat=*/true, "seq1[0..2048]");
    REQUIRE(flat_store.state().owner_seq() == 1 && flat_store.state().layer_valid_end(0) == 2048,
            "seq 1 owns flat buffer up to 2048");

    // Step 3: BYIELD switch back to seq 0 pos=4096..6144 (MUST trigger kRefillPrefix from HkChunkedMirror!).
    run_step(/*seq=*/0, /*pos=*/4096, /*n=*/2048, 0x1002u, /*via_flat=*/true, "seq0[4096..6144]_refill");
    REQUIRE(flat_store.state().owner_seq() == 0 && flat_store.state().layer_valid_end(0) == 6144,
            "seq 0 refilled and committed to 6144");
    verify_attend_parity(flat_store, ref_k_pool, ref_v_pool, ref_mirror, ref_ent, d_seq_epoch, ref_scratch,
                         /*seq=*/0, /*slot=*/0, /*q_pos=*/4096, /*store_end=*/6144, /*n_attend=*/64,
                         kRing, cache_base, kSlots, kBypass, kNHead, kNKv, kHeadDim, st,
                         "seq0_after_BYIELD_refill_head");
    verify_attend_parity(flat_store, ref_k_pool, ref_v_pool, ref_mirror, ref_ent, d_seq_epoch, ref_scratch,
                         /*seq=*/0, /*slot=*/0, /*q_pos=*/6080, /*store_end=*/6144, /*n_attend=*/64,
                         kRing, cache_base, kSlots, kBypass, kNHead, kNKv, kHeadDim, st,
                         "seq0_after_BYIELD_refill_tail");

    // Step 4: seq 0 sequential continuation pos=6144..9216 (kUseDirect 0-DMA, crosses 8192-row chunk boundary
    //         via zero-sync async chunk-table upload!).
    run_step(/*seq=*/0, /*pos=*/6144, /*n=*/3072, 0x1003u, /*via_flat=*/true, "seq0[6144..9216]_chunk1_grow");
    REQUIRE(flat_mirror.allocated_chunks(0) == 2, "seq 0 grew lazily to 2 chunks across 8192 boundary");
    verify_attend_parity(flat_store, ref_k_pool, ref_v_pool, ref_mirror, ref_ent, d_seq_epoch, ref_scratch,
                         /*seq=*/0, /*slot=*/0, /*q_pos=*/9152, /*store_end=*/9216, /*n_attend=*/64,
                         kRing, cache_base, kSlots, kBypass, kNHead, kNKv, kHeadDim, st,
                         "seq0_cross_chunk8192_direct");

    // Step 5: Non-zero prefix start on seq 1: reset seq 1, seed [0..1024) through non-flat baseline path,
    //         then resume pos=1024..3072 on CudaHkFlatStore (kRefillPrefix) and verify attend parity!
    flat_store.invalidate_seq(1);
    ref_mirror.release_excess(1, 1);
    flat_mirror.release_excess(1, 1);
    run_step(/*seq=*/1, /*pos=*/0, /*n=*/1024, 0x3001u, /*via_flat=*/false, "seq1_seed_prefix[0..1024]");
    run_step(/*seq=*/1, /*pos=*/1024, /*n=*/2048, 0x3002u, /*via_flat=*/true, "seq1_nonzero_resume[1024..3072]");
    verify_attend_parity(flat_store, ref_k_pool, ref_v_pool, ref_mirror, ref_ent, d_seq_epoch, ref_scratch,
                         /*seq=*/1, /*slot=*/0, /*q_pos=*/3008, /*store_end=*/3072, /*n_attend=*/64,
                         kRing, cache_base, kSlots, kBypass, kNHead, kNKv, kHeadDim, st,
                         "seq1_nonzero_prefix_resume");

    // Step 6: Lower-bound boundary n = kCudaHkFlatMinRows (16) on active owner seq 1 (kUseDirect) ->
    //         exercises q4_qsa_attend_v3 verify_attn path (rows <= 16) for both ungated and fused-gate outputs,
    //         plus 0-byte ring & mirror parity!
    run_step(/*seq=*/1, /*pos=*/3072, /*n=*/kCudaHkFlatMinRows, 0x3003u, /*via_flat=*/true,
             "seq1_min_rows_n16[3072..3088]");
    REQUIRE(flat_store.can_attend(0, /*seq=*/1, /*expected_end=*/3088, kCudaHkFlatMinRows, 4096),
            "flat_store.can_attend must accept exact lower bound n=16");
    verify_attend_parity(flat_store, ref_k_pool, ref_v_pool, ref_mirror, ref_ent, d_seq_epoch, ref_scratch,
                         /*seq=*/1, /*slot=*/0, /*q_pos=*/3072, /*store_end=*/3088, /*n_attend=*/kCudaHkFlatMinRows,
                         kRing, cache_base, kSlots, kBypass, kNHead, kNKv, kHeadDim, st,
                         "seq1_min_rows_n16_verify_attn");

    // Step 7: Wave-2 short warm-resume guard (n=47 on non-owner seq 0 at pos=9216 while seq 1 owns flat buffer):
    //         store_nvfp4 MUST refuse the non-amortized PCIe refill AND leave seq 1 ownership intact!
    REQUIRE(!cuda_hk_flat_refill_worthwhile(250000, 47), "250K pos with n=47 must refuse refill");
    REQUIRE(cuda_hk_flat_refill_worthwhile(250000, 512), "250K pos with n=512 must allow refill");
    {
        generate_kv(h_k, h_v, 47, kv_stride, 0x4001u);
        d_k.upload(h_k, st);
        d_v.upload(h_v, st);
        const bool handled = flat_store.store_nvfp4(
            /*is_qsa=*/true, /*nvfp4_kv=*/true, /*recording=*/false, /*has_at=*/false,
            /*hk_mirror_slot=*/0, /*seq=*/0, /*pos=*/9216, /*n=*/47, kRing, kNKv, kHeadDim,
            d_k.ptr, d_v.ptr, flat_k_pool.ptr, flat_v_pool.ptr, flat_mirror, st_void);
        REQUIRE(!handled, "Wave-2 short warm-resume (n=47 < 256) on non-owner seq 0 must decline refill");
        REQUIRE(flat_store.state().owner_seq() == 1 && flat_store.state().layer_valid_end(0) == 3088,
                "declined short warm-resume must preserve active owner seq 1 intact");
    }

    flat_store.clear(0, false);
    ref_mirror.clear();
    flat_mirror.clear();
    set_cuda_hk_flat_prefill_override_for_test(-1);
    std::printf("  Test 1 PASS (0-byte ring & mirror diff, attend <= 1e-4 across BYIELD/refill/chunk-grow)\n");
}

void test_idx_pool_fp16_tc_vs_tiled_parity(cudaStream_t st) {
    std::printf("--- Test 2: q4_qsa_score_f16 Tensor Core vs Tiled Parity (max_blocks=4096, rows=64) ---\n");
    constexpr int kMaxBlocks = 4096;
    constexpr int kRows = 64;
    constexpr int kIdxHeads = 4;
    constexpr int kIdxDim = 128;
    constexpr int kIdxBlock = 4;
    const int64_t pos = static_cast<int64_t>(kMaxBlocks) * kIdxBlock - kRows;  // 16320 -> covers all 4096 blocks

    std::mt19937 rng(0xF167Cu);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<uint16_t> h_pool(static_cast<size_t>(kMaxBlocks) * kIdxDim);
    for (uint16_t& h : h_pool) {
        const __half hv = __float2half_rn(dist(rng));
        std::memcpy(&h, &hv, sizeof(uint16_t));
    }
    std::vector<float> h_q_f32(static_cast<size_t>(kRows) * kIdxHeads * kIdxDim);
    std::vector<float> h_q_f16_exact(h_q_f32.size());
    for (size_t i = 0; i < h_q_f32.size(); ++i) {
        h_q_f32[i] = dist(rng);
        h_q_f16_exact[i] = __half2float(__float2half_rn(h_q_f32[i]));
    }

    DevBuf<uint16_t> d_pool(h_pool.size());
    DevBuf<float> d_q(h_q_f32.size());
    DevBuf<float> d_sc_tiled(static_cast<size_t>(kRows) * kMaxBlocks);
    DevBuf<float> d_sc_tc(static_cast<size_t>(kRows) * kMaxBlocks);
    d_pool.upload(h_pool, st);

    auto run_pair = [&](const std::vector<float>& hq, float max_tol, const char* label) {
        d_q.upload(hq, st);
        q4_qsa_score_f16_tc_override(0);
        q4_qsa_score_f16(d_q.ptr, d_pool.ptr, d_sc_tiled.ptr, kMaxBlocks, kMaxBlocks,
                         kIdxHeads, kIdxDim, kIdxBlock, pos, kRows, st);
        q4_qsa_score_f16_tc_override(1);
        q4_qsa_score_f16(d_q.ptr, d_pool.ptr, d_sc_tc.ptr, kMaxBlocks, kMaxBlocks,
                         kIdxHeads, kIdxDim, kIdxBlock, pos, kRows, st);
        q4_qsa_score_f16_tc_override(-1);

        const std::vector<float> ref = d_sc_tiled.download(d_sc_tiled.count, st);
        const std::vector<float> got = d_sc_tc.download(d_sc_tc.count, st);
        float max_abs = 0.0f;
        for (size_t i = 0; i < ref.size(); ++i) {
            if (!std::isfinite(ref[i])) {
                REQUIRE(ref[i] == got[i] || (std::isinf(ref[i]) && std::isinf(got[i]) && (ref[i] < 0) == (got[i] < 0)),
                        "causal mask -inf mismatch between tiled and TC");
                continue;
            }
            REQUIRE(std::isfinite(got[i]), "non-finite TC score");
            max_abs = std::max(max_abs, std::fabs(ref[i] - got[i]));
        }
        std::printf("  [%s] max_abs_err = %.3e (tol = %.3e)\n", label, max_abs, max_tol);
        REQUIRE(max_abs <= max_tol, "q4_qsa_score_f16 TC vs tiled exceeded tolerance");
    };

    run_pair(h_q_f16_exact, 1e-4f, "f16_exact_q");
    run_pair(h_q_f32, 5e-3f, "arbitrary_f32_q");
    std::printf("  Test 2 PASS\n");
}

void test_flat_bf16_qg_and_q8p_act_parity(cudaStream_t st) {
    std::printf("--- Test 3: CudaHkFlatStore::attend_nvfp4 BF16 qg + Direct q8p_act Parity (n=128) ---\n");
    constexpr int kNSeq = 1;
    constexpr int kNSlots = 1;
    constexpr int kNHead = 16;
    constexpr int kNKv = 2;
    constexpr int kHeadDim = 256;
    constexpr int kRing = 1024;
    constexpr int kMaxCtx = 4096;
    constexpr int kRows = 128;
    constexpr int kSelCap = 128;
    const size_t rb = kv_nvfp4_bytes_per_row(kNKv, kHeadDim);
    const int kv_stride = kNKv * kHeadDim;
    const size_t hq = static_cast<size_t>(kNHead) * static_cast<size_t>(kHeadDim);
    const float attn_scale = 1.0f / std::sqrt(static_cast<float>(kHeadDim));

    set_cuda_hk_flat_prefill_override_for_test(1);
    void* st_void = static_cast<void*>(st);
    auto sync_cb = [st](const char*) { CK(cudaStreamSynchronize(st)); };
    HkChunkOps ops = make_cuda_hk_chunk_ops(0, false, &st_void, sync_cb, /*total_tables=*/2, /*max_chunks=*/1, 2, 1);
    HkChunkedMirror mirror;
    mirror.init(kNSeq, kNSlots, {rb, rb}, kMaxCtx, std::move(ops));
    mirror.ensure_rows(0, kMaxCtx);

    CudaHkFlatStore flat_store;
    flat_store.configure(/*device=*/0, /*split=*/false, /*n_qsa_layers=*/1, kMaxCtx, rb, /*slot_map=*/{0});

    DevBuf<uint8_t> k_ring(static_cast<size_t>(kRing) * rb);
    DevBuf<uint8_t> v_ring(static_cast<size_t>(kRing) * rb);
    std::vector<float> h_k, h_v;
    generate_kv(h_k, h_v, kMaxCtx, kv_stride, 0xBF16u);
    DevBuf<float> d_k(h_k.size()), d_v(h_v.size());
    d_k.upload(h_k, st);
    d_v.upload(h_v, st);
    const bool stored = flat_store.store_nvfp4(
        /*is_qsa=*/true, /*nvfp4_kv=*/true, /*recording=*/false, /*has_at=*/false,
        /*hk_mirror_slot=*/0, /*seq=*/0, /*pos=*/0, /*n=*/kMaxCtx, kRing, kNKv, kHeadDim,
        d_k.ptr, d_v.ptr, k_ring.ptr, v_ring.ptr, mirror, st_void);
    REQUIRE(stored && flat_store.can_attend(0, 0, kMaxCtx, kRows, kMaxCtx),
            "Test 3: flat_store store/can_attend setup failed");

    std::mt19937 rng(0xB16A8u);
    std::uniform_real_distribution<float> fdist(-0.5f, 0.5f);
    std::vector<float> h_q(static_cast<size_t>(kRows) * hq);
    std::vector<uint16_t> h_qg_bf16(static_cast<size_t>(kRows) * 2 * hq);
    for (float& x : h_q) x = fdist(rng);
    for (uint16_t& u : h_qg_bf16) {
        const __nv_bfloat16 b = __float2bfloat16_rn(fdist(rng));
        std::memcpy(&u, &b, sizeof(uint16_t));
    }

    std::vector<int32_t> h_sel_ids(static_cast<size_t>(kRows) * kSelCap, 0);
    std::vector<int32_t> h_sel_count(kRows, kSelCap);
    const int n_blocks = kMaxCtx / 4;
    std::uniform_int_distribution<int> bdist(0, n_blocks - 1);
    for (int r = 0; r < kRows; ++r) {
        std::vector<int> chosen = {0, 1, n_blocks - 1};
        while (static_cast<int>(chosen.size()) < kSelCap / 4) chosen.push_back(bdist(rng));
        std::sort(chosen.begin(), chosen.end());
        chosen.erase(std::unique(chosen.begin(), chosen.end()), chosen.end());
        int cnt = 0;
        for (int b : chosen) {
            for (int c = 0; c < 4 && cnt < kSelCap; ++c) {
                h_sel_ids[static_cast<size_t>(r) * kSelCap + cnt++] = b * 4 + c;
            }
        }
        h_sel_count[r] = cnt;
    }

    DevBuf<float> d_q(h_q.size()), d_ref_out(h_q.size()), d_bf16_out(h_q.size()), d_fb_out(h_q.size());
    DevBuf<uint16_t> d_qg_bf16(h_qg_bf16.size());
    DevBuf<int32_t> d_sel_ids(h_sel_ids.size()), d_sel_count(h_sel_count.size());
    const size_t score_floats = size_t(4) << 20;
    DevBuf<float> d_score(score_floats);
    d_q.upload(h_q, st);
    d_qg_bf16.upload(h_qg_bf16, st);
    d_sel_ids.upload(h_sel_ids, st);
    d_sel_count.upload(h_sel_count, st);

    const float* const d_qg_as_f32 = reinterpret_cast<const float*>(d_qg_bf16.ptr);

    // Reference: ungated attend_nvfp4 + q4_mul_sigmoid_bf16_gate.
    bool ref_gated = true, ref_q8p = true;
    flat_store.attend_nvfp4(0, d_q.ptr, d_ref_out.ptr, d_sel_ids.ptr, kSelCap, d_sel_count.ptr,
                            d_score.ptr, score_floats, kHeadDim, kNHead, kNKv, kRows, attn_scale,
                            kMaxCtx, st_void, nullptr, nullptr, &ref_gated, nullptr, 0, 0, false, &ref_q8p);
    REQUIRE(!ref_gated && !ref_q8p, "Test 3: ungated reference must report gated_done=false, q8p_done=false");
    q4_mul_sigmoid_bf16_gate(d_ref_out.ptr, d_qg_bf16.ptr + kHeadDim, kHeadDim, kRows * kNHead, 2 * kHeadDim, st_void);
    const std::vector<float> h_ref = d_ref_out.download(h_q.size(), st);

    // Case A: qg_bf16=true -> FP32 output (q8p_act=nullptr).
    bool a_gated = false, a_q8p = true;
    flat_store.attend_nvfp4(0, d_q.ptr, d_bf16_out.ptr, d_sel_ids.ptr, kSelCap, d_sel_count.ptr,
                            d_score.ptr, score_floats, kHeadDim, kNHead, kNKv, kRows, attn_scale,
                            kMaxCtx, st_void, d_qg_as_f32, nullptr, &a_gated, nullptr, 0, 0, /*qg_bf16=*/true, &a_q8p);
    REQUIRE(a_gated && !a_q8p, "Test 3A: qg_bf16 FP32 output must set gated_done=true, q8p_done=false");
    const std::vector<float> h_bf16 = d_bf16_out.download(h_q.size(), st);
    float max_err_a = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        REQUIRE(std::isfinite(h_bf16[i]), "Test 3A: non-finite output");
        max_err_a = std::max(max_err_a, std::fabs(h_ref[i] - h_bf16[i]));
    }
    std::printf("  [qg_bf16 -> f32] max_abs_err = %.3e\n", max_err_a);
    REQUIRE(max_err_a <= 1e-4f, "Test 3A: qg_bf16 FP32 output exceeded 1e-4 tolerance");

    // Case B: qg_bf16=true -> direct prefill_q8 q8p_act output (paired NVFP4).
    const size_t q8p_bytes = prefill_q8::act_bytes(kRows, static_cast<int64_t>(hq));
    DevBuf<uint8_t> d_q8p_got(q8p_bytes), d_q8p_ref(q8p_bytes);
    q4_qsa_pair_nvfp4_override(1);
    bool b_gated = false, b_q8p = false;
    flat_store.attend_nvfp4(0, d_q.ptr, nullptr, d_sel_ids.ptr, kSelCap, d_sel_count.ptr,
                            d_score.ptr, score_floats, kHeadDim, kNHead, kNKv, kRows, attn_scale,
                            kMaxCtx, st_void, d_qg_as_f32, nullptr, &b_gated,
                            d_q8p_got.ptr, kRows, 0, /*qg_bf16=*/true, &b_q8p);
    REQUIRE(b_gated && b_q8p, "Test 3B: direct q8p_act attend must set gated_done=true, q8p_done=true");
    prefill_q8::zero_act_scale_tail(d_q8p_got.ptr, kRows, static_cast<int64_t>(hq), st_void);

    // Quantize FP32 reference through prefill_q8::quantize_f32_slice and compare dequantized planes.
    prefill_q8::quantize_f32_slice(d_ref_out.ptr, kRows, 0, kRows, static_cast<int64_t>(hq),
                                   static_cast<int64_t>(hq), d_q8p_ref.ptr, st_void);
    prefill_q8::zero_act_scale_tail(d_q8p_ref.ptr, kRows, static_cast<int64_t>(hq), st_void);

    const std::vector<uint8_t> h_q8p_got = d_q8p_got.download(q8p_bytes, st);
    const std::vector<uint8_t> h_q8p_ref = d_q8p_ref.download(q8p_bytes, st);
    const int8_t* codes_got = reinterpret_cast<const int8_t*>(h_q8p_got.data());
    const int8_t* codes_ref = reinterpret_cast<const int8_t*>(h_q8p_ref.data());
    const size_t sc_off = static_cast<size_t>(
        reinterpret_cast<const uint8_t*>(prefill_q8::act_scales(d_q8p_got.ptr, kRows, static_cast<int64_t>(hq))) -
        d_q8p_got.ptr);
    const float* scales_got = reinterpret_cast<const float*>(h_q8p_got.data() + sc_off);
    const float* scales_ref = reinterpret_cast<const float*>(h_q8p_ref.data() + sc_off);
    const int64_t sc_ld = prefill_q8::act_scale_ld(kRows);
    float max_deq_vs_f32 = 0.0f;
    float max_deq_vs_qref = 0.0f;
    for (int r = 0; r < kRows; ++r) {
        for (size_t c = 0; c < hq; ++c) {
            const size_t grp = c >> 5;
            const float sc_g = scales_got[grp * static_cast<size_t>(sc_ld) + static_cast<size_t>(r)];
            const float sc_r = scales_ref[grp * static_cast<size_t>(sc_ld) + static_cast<size_t>(r)];
            const float v_got = static_cast<float>(codes_got[static_cast<size_t>(r) * hq + c]) * sc_g;
            const float v_qref = static_cast<float>(codes_ref[static_cast<size_t>(r) * hq + c]) * sc_r;
            const float v_f32 = h_ref[static_cast<size_t>(r) * hq + c];
            REQUIRE(std::isfinite(v_got), "Test 3B: non-finite dequantized q8p_act");
            max_deq_vs_f32 = std::max(max_deq_vs_f32, std::fabs(v_got - v_f32));
            max_deq_vs_qref = std::max(max_deq_vs_qref, std::fabs(v_got - v_qref));
        }
    }
    std::printf("  [qg_bf16 -> q8p_act] max_abs_err vs f32 = %.3e, vs quantize_f32 = %.3e\n",
                max_deq_vs_f32, max_deq_vs_qref);
    REQUIRE(max_deq_vs_f32 <= 1e-2f, "Test 3B: q8p_act dequantized error vs f32 exceeded 1e-2");
    REQUIRE(max_deq_vs_qref <= 1e-2f, "Test 3B: q8p_act dequantized error vs quantize_f32 exceeded 1e-2");

    // Case C: q8p_act fallback when paired NVFP4 is disabled -> falls back cleanly to step 2 (FP32 out, q8p_done=false).
    q4_qsa_pair_nvfp4_override(0);
    bool c_gated = false, c_q8p = true;
    flat_store.attend_nvfp4(0, d_q.ptr, d_fb_out.ptr, d_sel_ids.ptr, kSelCap, d_sel_count.ptr,
                            d_score.ptr, score_floats, kHeadDim, kNHead, kNKv, kRows, attn_scale,
                            kMaxCtx, st_void, d_qg_as_f32, nullptr, &c_gated,
                            d_q8p_got.ptr, kRows, 0, /*qg_bf16=*/true, &c_q8p);
    q4_qsa_pair_nvfp4_override(-1);
    REQUIRE(c_gated && !c_q8p, "Test 3C: q8p_act fallback must set gated_done=true, q8p_done=false");
    const std::vector<float> h_fb = d_fb_out.download(h_q.size(), st);
    float max_err_c = 0.0f;
    for (size_t i = 0; i < h_ref.size(); ++i) {
        max_err_c = std::max(max_err_c, std::fabs(h_ref[i] - h_fb[i]));
    }
    std::printf("  [qg_bf16 q8p fallback -> f32] max_abs_err = %.3e\n", max_err_c);
    REQUIRE(max_err_c <= 1e-4f, "Test 3C: q8p_act fallback output exceeded 1e-4 tolerance");

    // Case D: q8p_act rejected with out == nullptr && q8_out == nullptr -> must fail closed via std::invalid_argument.
    q4_qsa_pair_nvfp4_override(0);
    bool d_threw = false;
    bool d_gated = true, d_q8p = true;
    try {
        flat_store.attend_nvfp4(0, d_q.ptr, nullptr, d_sel_ids.ptr, kSelCap, d_sel_count.ptr,
                                d_score.ptr, score_floats, kHeadDim, kNHead, kNKv, kRows, attn_scale,
                                kMaxCtx, st_void, d_qg_as_f32, nullptr, &d_gated,
                                d_q8p_got.ptr, kRows, 0, /*qg_bf16=*/true, &d_q8p);
    } catch (const std::invalid_argument&) {
        d_threw = true;
    }
    q4_qsa_pair_nvfp4_override(-1);
    REQUIRE(d_threw && !d_gated && !d_q8p,
            "Test 3D: out==nullptr on q8p fallback must throw std::invalid_argument with gated_done=q8p_done=false");
    std::printf("  [qg_bf16 q8p fallback out==nullptr] fail-closed std::invalid_argument PASS\n");

    flat_store.clear(0, false);
    mirror.clear();
    set_cuda_hk_flat_prefill_override_for_test(-1);
    std::printf("  Test 3 PASS\n");
}

__global__ void regslab_pattern_kernel(uint32_t* dev_ptr, int n, uint32_t seed) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        dev_ptr[i] = seed ^ static_cast<uint32_t>(i * 2654435761u);
    }
}

void test_regslab_ops_and_rollback(cudaStream_t st) {
    std::printf("--- Test 4: Registered NUMA-Interleaved Host-KV Slab Ops & AUTOTUNE=0 Rollback ---\n");
    using namespace strata::poly::cuda_detail;
    void* st_void = static_cast<void*>(st);
    auto sync_cb = [st](const char*) { CK(cudaStreamSynchronize(st)); };

    // 1. STRATA_CUDA_AUTOTUNE=0 rollback keeps cuda_hk_regslab_ple_mlock_enabled() strictly OFF.
    {
        CudaTierDefaults d_on{};
        d_on.cuda_hk_regslab_ple_mlock = true;
        set_active_cuda_tier_defaults(d_on);
        set_cuda_hk_regslab_ple_mlock_override_for_test(-1);
        set_cuda_autotune_override_for_test(0);
        REQUIRE(!cuda_hk_regslab_ple_mlock_enabled(),
                "STRATA_CUDA_AUTOTUNE=0 must disable cuda_hk_regslab_ple_mlock_enabled()");
        set_cuda_autotune_override_for_test(1);
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        REQUIRE(cuda_hk_regslab_ple_mlock_enabled(),
                "Linux CUDA with active tier flag & autotune=1 must enable cuda_hk_regslab_ple_mlock_enabled()");
#endif
        reset_active_cuda_tier_defaults();
        set_cuda_autotune_override_for_test(-1);
    }

    auto verify_gpu_roundtrip = [&](HkChunkOps& ops, size_t n_chunks, uint32_t seed_base, const char* tag) {
        constexpr size_t kChunkBytes = 64 * 1024;  // 64 KiB
        constexpr int kWords = static_cast<int>(kChunkBytes / sizeof(uint32_t));
        std::vector<HkChunkHandle> chunks;
        chunks.reserve(n_chunks);
        for (size_t c = 0; c < n_chunks; ++c) {
            HkChunkHandle h = ops.alloc_chunk(kChunkBytes);
            REQUIRE(h.host != nullptr && h.dev != nullptr,
                    (std::string(tag) + ": alloc_chunk returned null").c_str());
            chunks.push_back(h);
            const uint32_t seed = seed_base + static_cast<uint32_t>(c * 17u);
            regslab_pattern_kernel<<<(kWords + 255) / 256, 256, 0, st>>>(
                reinterpret_cast<uint32_t*>(h.dev), kWords, seed);
            CK(cudaGetLastError());
        }
        CK(cudaStreamSynchronize(st));
        for (size_t c = 0; c < n_chunks; ++c) {
            const uint32_t seed = seed_base + static_cast<uint32_t>(c * 17u);
            const auto* host_u32 = reinterpret_cast<const uint32_t*>(chunks[c].host);
            for (int i : {0, 1, 7, 1023, kWords / 2, kWords - 1}) {
                const uint32_t want = seed ^ static_cast<uint32_t>(i * 2654435761u);
                REQUIRE(host_u32[i] == want,
                        (std::string(tag) + ": GPU->host mapped visibility mismatch").c_str());
            }
            ops.free_chunk(chunks[c]);
        }
    };

    const size_t base_allocs = cuda_hk_regslab_alloc_total_for_test();
    const size_t base_live = cuda_hk_regslab_live_count_for_test();

    // 2. Disabled regslab (override=0): uses legacy cudaHostAlloc (0 registered allocs).
    set_cuda_hk_flat_prefill_override_for_test(1);
    set_cuda_hk_regslab_ple_mlock_override_for_test(0);
    {
        HkChunkOps ops = make_cuda_hk_chunk_ops(0, false, &st_void, sync_cb, 4, 2, /*chunks_per_slab=*/4, 2);
        verify_gpu_roundtrip(ops, 6, 0xA100u, "regslab_off");
    }
    REQUIRE(cuda_hk_regslab_alloc_total_for_test() == base_allocs,
            "regslab disabled must not perform cudaHostRegister allocations");
    REQUIRE(cuda_hk_regslab_live_count_for_test() == base_live,
            "regslab disabled must leave live count unchanged");

    // 3. Enabled regslab (override=1) with slab pool (chunks_per_slab=4): exercises posix_memalign + mbind +
    //    cudaHostRegister, GPU mapped pointer visibility across multiple slabs, and leak-free cudaHostUnregister+free!
    set_cuda_hk_regslab_ple_mlock_override_for_test(1);
    {
        HkChunkOps ops = make_cuda_hk_chunk_ops(0, false, &st_void, sync_cb, 4, 2, /*chunks_per_slab=*/4, 1);
        verify_gpu_roundtrip(ops, 6, 0xB200u, "regslab_on_slab");
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        REQUIRE(cuda_hk_regslab_alloc_total_for_test() > base_allocs,
                "regslab enabled must allocate via cudaHostRegister on Linux CUDA");
#endif
    }
    REQUIRE(cuda_hk_regslab_live_count_for_test() == base_live,
            "destroying regslab HkChunkOps must unregister and free all registered slabs");

    // 4. Direct non-slab regslab path (flat=0, regslab=1) also pairs cudaHostRegister / cudaHostUnregister cleanly.
    const size_t before_direct = cuda_hk_regslab_alloc_total_for_test();
    set_cuda_hk_flat_prefill_override_for_test(0);
    set_cuda_hk_regslab_ple_mlock_override_for_test(1);
    {
        HkChunkOps ops = make_cuda_hk_chunk_ops(0, false, &st_void, sync_cb, 4, 2, /*chunks_per_slab=*/4, 1);
        verify_gpu_roundtrip(ops, 2, 0xC300u, "regslab_on_direct");
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        REQUIRE(cuda_hk_regslab_alloc_total_for_test() >= before_direct + 2,
                "direct regslab path must register each chunk");
#endif
    }
    REQUIRE(cuda_hk_regslab_live_count_for_test() == base_live,
            "direct regslab free must drop live registered count back to baseline");

    // 5. Live tier downgrade on real CUDA pointers: alloc #1 via cudaHostRegister (early=true),
    //    flip override -> 0 (final=baseline), alloc #2 falls back to cudaHostAlloc (0 new cudaHostRegister),
    //    and both free cleanly with zero UB!
    {
        set_cuda_hk_flat_prefill_override_for_test(0);
        set_cuda_hk_regslab_ple_mlock_override_for_test(1);
        HkChunkOps ops = make_cuda_hk_chunk_ops(0, false, &st_void, sync_cb, 4, 2, /*chunks_per_slab=*/4, 1);
        constexpr size_t kChunkBytes = 64 * 1024;
        constexpr int kWords = static_cast<int>(kChunkBytes / sizeof(uint32_t));
        const size_t before_reg = cuda_hk_regslab_alloc_total_for_test();
        HkChunkHandle h_reg = ops.alloc_chunk(kChunkBytes);
        REQUIRE(h_reg.host != nullptr && h_reg.dev != nullptr, "live downgrade: early regslab alloc failed");
#if defined(__linux__) && !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        REQUIRE(cuda_hk_regslab_alloc_total_for_test() == before_reg + 1,
                "live downgrade: early alloc must use cudaHostRegister");
#endif
        set_cuda_hk_regslab_ple_mlock_override_for_test(0);
        const size_t after_flip = cuda_hk_regslab_alloc_total_for_test();
        HkChunkHandle h_fb = ops.alloc_chunk(kChunkBytes);
        REQUIRE(h_fb.host != nullptr && h_fb.dev != nullptr, "live downgrade: post-flip cudaHostAlloc failed");
        REQUIRE(cuda_hk_regslab_alloc_total_for_test() == after_flip,
                "live downgrade: post-flip alloc must fall back to cudaHostAlloc (0 new cudaHostRegister)");

        regslab_pattern_kernel<<<(kWords + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<uint32_t*>(h_reg.dev), kWords, 0xD401u);
        regslab_pattern_kernel<<<(kWords + 255) / 256, 256, 0, st>>>(
            reinterpret_cast<uint32_t*>(h_fb.dev), kWords, 0xD402u);
        CK(cudaStreamSynchronize(st));
        REQUIRE(reinterpret_cast<const uint32_t*>(h_reg.host)[0] == 0xD401u,
                "live downgrade: registered chunk GPU->host visibility mismatch");
        REQUIRE(reinterpret_cast<const uint32_t*>(h_fb.host)[0] == 0xD402u,
                "live downgrade: fallback cudaHostAlloc chunk GPU->host visibility mismatch");
        ops.free_chunk(h_reg);
        ops.free_chunk(h_fb);
    }
    REQUIRE(cuda_hk_regslab_live_count_for_test() == base_live,
            "live downgrade: freeing mixed registered + cudaHostAlloc chunks leaked registered count");

    set_cuda_hk_flat_prefill_override_for_test(-1);
    set_cuda_hk_regslab_ple_mlock_override_for_test(-1);
    std::printf("  Test 4 PASS (regslab GPU visibility, live downgrade, clean unregister/free, and AUTOTUNE=0 rollback)\n");
}

}  // namespace

int main() {
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("poly_cuda_hk_flat_parity_test: no CUDA device, skipping (77)\n");
        return 77;
    }
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("poly_cuda_hk_flat_parity_test: device=%s sm_%d%d\n", prop.name, prop.major, prop.minor);
    if (prop.major < 8) {
        std::printf("poly_cuda_hk_flat_parity_test: requires sm_80+, skipping (77)\n");
        return 77;
    }

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));
    test_flat_byield_refill_and_slab_parity(st);
    test_idx_pool_fp16_tc_vs_tiled_parity(st);
    test_flat_bf16_qg_and_q8p_act_parity(st);
    test_regslab_ops_and_rollback(st);
    CK(cudaStreamDestroy(st));
    std::printf("poly_cuda_hk_flat_parity_test: ALL PASSED\n");
    return 0;
}
