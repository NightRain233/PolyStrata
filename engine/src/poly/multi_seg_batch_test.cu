// src/poly/multi_seg_batch_test.cu - Exhaustive unit & CUDA Graph parity tests for W2-C Deliverable 1:
// Multi-Segment Single-Launch Concurrent Batch Windows (QsaSegSlot, ALL 4 KV formats: fp16, q8_0, q4_0, nvfp4)
// + fused multi-sequence GDN decode (q4_gdn_decode_fused_seqs).
//
// Verifies:
//  1) Bit-exact KV scatter store parity (`q4_kv_store_seg` vs per-slot `store_f16_at`/`store_q8_at`/
//     `store_q4_at`+`dequant_q4_to_q8`/`q4_kv_store_nvfp4_at`) for all 4 KV formats.
//  2) Bit-exact QSA indexer pool/score/top-k parity (`q4_idx_store_pool_seg`, `q4_qsa_score_seg`, `q4_qsa_topk_seg`)
//     across mixed dense + sparse heterogeneous slots (pos = 64, 512, 2048, 8192).
//  3) Multi-segment single-launch attention parity (`q4_seg_attend` <= 1e-5 max abs diff vs per-slot reference)
//     across ALL 4 KV formats, heterogeneous lengths (64, 512, 2048, 8192), n_slots = {1, 2, 4, 8, 16},
//     and mixed 1..4 tokens/slot windows, both unfused and with fused sigmoid gate + Q8_1 quantization.
//  4) CUDA Graph == eager non-graph BIT-EXACT parity (0 bytes diff) across all 4 KV formats, including
//     runtime `at_` advancement without re-capturing the graph (and Blackwell sm_120 >32 KiB SMEM warmup).
//  5) Fused multi-sequence GDN decode (`q4_gdn_decode_fused_seqs`) parity vs per-slot `q4_gdn_decode_fused`
//     including mixed 1- and 2-row segments with recurrent state snapshots.
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(STRATA_POLY_HAS_KV_COW)
#include "prefill_q8_gemm.hpp"
#endif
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

template <typename T>
struct DevBuf {
    T* ptr = nullptr;
    size_t count = 0;
    explicit DevBuf(size_t n = 0) { alloc(n); }
    ~DevBuf() { reset(); }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr(o.ptr), count(o.count) { o.ptr = nullptr; o.count = 0; }
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) { reset(); ptr = o.ptr; count = o.count; o.ptr = nullptr; o.count = 0; }
        return *this;
    }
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
            CK(cudaStreamSynchronize(0));
            count = n;
        }
    }
    void upload(const std::vector<T>& h) {
        if (h.size() > count) alloc(h.size());
        if (!h.empty()) {
            CK(cudaMemcpy(ptr, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice));
            CK(cudaStreamSynchronize(0));
        }
    }
    std::vector<T> download(size_t n) const {
        std::vector<T> out(n);
        if (n > 0) CK(cudaMemcpy(out.data(), ptr, n * sizeof(T), cudaMemcpyDeviceToHost));
        return out;
    }
};

const char* kv_mode_name(int mode) {
    switch (mode) {
    case kQsaSegFp16:  return "fp16";
    case kQsaSegQ8_0:  return "q8_0";
    case kQsaSegNvfp4: return "nvfp4";
    case kQsaSegQ4_0:  return "q4_0";
    default:           return "unknown";
    }
}

struct SlotPools {
    DevBuf<uint16_t> k_f16, v_f16;
    DevBuf<int8_t>   k_q8, v_q8;
    DevBuf<uint16_t> k_sc, v_sc;
    DevBuf<block_q4_0> k_q4, v_q4;
    DevBuf<uint8_t>  k_nv4, v_nv4;
    DevBuf<float>    idx_pool;
    DevBuf<float>    idx_raw_ring;
};

struct RowSpec {
    int slot;
    long long pos;
};

float max_abs_diff(const std::vector<float>& a, const std::vector<float>& b) {
    if (a.size() != b.size()) return 1e9f;
    float mx = 0.0f;
    for (size_t i = 0; i < a.size(); ++i) {
        if (std::isnan(a[i]) || std::isnan(b[i]) || std::isinf(a[i]) || std::isinf(b[i])) return 1e9f;
        mx = std::max(mx, std::fabs(a[i] - b[i]));
    }
    return mx;
}

// Reference sigmoid matching gate_fast / q4_mul_sigmoid_q8_1 within 1e-6.
void host_apply_sigmoid_gate(std::vector<float>& out, const std::vector<float>& qg, int rows, int n_head, int hd) {
    for (int r = 0; r < rows; ++r) {
        for (int h = 0; h < n_head; ++h) {
            const size_t ob = ((size_t) r * n_head + h) * hd;
            const size_t gb = ((size_t) r * n_head + h) * (2 * hd) + hd;
            for (int d = 0; d < hd; ++d) {
                const float g = qg[gb + d];
                out[ob + d] *= 1.0f / (1.0f + std::exp(-g));
            }
        }
    }
}

void run_kv_and_attn_case(cudaStream_t st, int kv_mode, int n_slots, const std::vector<long long>& slot_pos,
                          const std::vector<int>& slot_win, bool sparse_case, bool test_graph,
                          int n_head, int n_kv, int hd, int idx_heads, int idx_dim, int idx_block, int top_blocks,
                          bool use_tc = false) {
    const int kv_dim = n_kv * hd;
    const int nb_kv = kv_dim / 32;
    const size_t nv4_row_b = kv_nvfp4_bytes_per_row(n_kv, hd);
    const float scale = 1.0f / std::sqrt((float) hd);

    std::vector<RowSpec> rows;
    long long max_len = 0;
    for (int s = 0; s < n_slots; ++s) {
        for (int w = 0; w < slot_win[(size_t) s]; ++w) {
            rows.push_back({s, slot_pos[(size_t) s] + w});
            max_len = std::max(max_len, slot_pos[(size_t) s] + w + 1);
        }
    }
    const int n_rows = (int) rows.size();
    const int cap_cells = (int) max_len + 8;
    const int max_blocks = (cap_cells + idx_block - 1) / idx_block;
    const int sel_cap = top_blocks * idx_block + idx_block;

    std::mt19937 rng(1337u + (unsigned) kv_mode * 100u + (unsigned) n_slots * 13u + (sparse_case ? 7u : 0u));
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // Allocate two identical sets of per-slot KV pools: `ref_pools` (filled via stock per-slot kernels)
    // and `seg_pools` (filled via single-launch `q4_kv_store_seg`).
    std::vector<SlotPools> ref_pools((size_t) n_slots);
    std::vector<SlotPools> seg_pools((size_t) n_slots);
    std::vector<QsaSegSlot> h_seg_slots((size_t) n_slots);

    // Populate prefix history [0, slot_pos[s]) in BOTH ref_pools and seg_pools identically via stock store kernels.
    DevBuf<float> d_hist_k, d_hist_v;
    for (int s = 0; s < n_slots; ++s) {
        const int plen = (int) slot_pos[(size_t) s];
        const int s_cap = plen + slot_win[(size_t) s] + 8;
        auto init_one = [&](SlotPools& p) {
            if (kv_mode == kQsaSegFp16) {
                p.k_f16.alloc((size_t) s_cap * kv_dim);
                p.v_f16.alloc((size_t) s_cap * kv_dim);
            } else if (kv_mode == kQsaSegQ8_0) {
                p.k_q8.alloc((size_t) s_cap * kv_dim);
                p.v_q8.alloc((size_t) s_cap * kv_dim);
                p.k_sc.alloc((size_t) s_cap * nb_kv);
                p.v_sc.alloc((size_t) s_cap * nb_kv);
            } else if (kv_mode == kQsaSegQ4_0) {
                p.k_q4.alloc((size_t) s_cap * nb_kv);
                p.v_q4.alloc((size_t) s_cap * nb_kv);
                p.k_q8.alloc((size_t) s_cap * kv_dim);
                p.v_q8.alloc((size_t) s_cap * kv_dim);
                p.k_sc.alloc((size_t) s_cap * nb_kv);
                p.v_sc.alloc((size_t) s_cap * nb_kv);
            } else {
                p.k_nv4.alloc((size_t) s_cap * nv4_row_b);
                p.v_nv4.alloc((size_t) s_cap * nv4_row_b);
            }
            if (sparse_case) {
                const int s_blks = (s_cap + idx_block - 1) / idx_block;
                p.idx_pool.alloc((size_t) s_blks * idx_dim);
                p.idx_raw_ring.alloc((size_t) 32 * idx_dim);
            }
        };
        init_one(ref_pools[(size_t) s]);
        init_one(seg_pools[(size_t) s]);

        if (plen > 0) {
            std::vector<float> hk((size_t) plen * kv_dim), hv((size_t) plen * kv_dim);
            for (float& x : hk) x = dist(rng);
            for (float& x : hv) x = dist(rng);
            d_hist_k.upload(hk);
            d_hist_v.upload(hv);
            auto fill_hist = [&](SlotPools& p) {
                if (kv_mode == kQsaSegFp16) {
                    store_f16(d_hist_k.ptr, p.k_f16.ptr, kv_dim, 0, plen, st);
                    store_f16(d_hist_v.ptr, p.v_f16.ptr, kv_dim, 0, plen, st);
                } else if (kv_mode == kQsaSegQ8_0) {
                    store_q8(d_hist_k.ptr, p.k_q8.ptr, p.k_sc.ptr, kv_dim, 0, plen, st, 0);
                    store_q8(d_hist_v.ptr, p.v_q8.ptr, p.v_sc.ptr, kv_dim, 0, plen, st, 0);
                } else if (kv_mode == kQsaSegQ4_0) {
                    store_q4(d_hist_k.ptr, p.k_q4.ptr, kv_dim, 0, plen, st);
                    store_q4(d_hist_v.ptr, p.v_q4.ptr, kv_dim, 0, plen, st);
                    dequant_q4_to_q8(p.k_q4.ptr, p.k_q8.ptr, p.k_sc.ptr, kv_dim, plen, st);
                    dequant_q4_to_q8(p.v_q4.ptr, p.v_q8.ptr, p.v_sc.ptr, kv_dim, plen, st);
                } else {
                    q4_kv_store_nvfp4(d_hist_k.ptr, d_hist_v.ptr, p.k_nv4.ptr, p.v_nv4.ptr, n_kv, hd, 0, plen, st, 0);
                }
            };
            fill_hist(ref_pools[(size_t) s]);
            fill_hist(seg_pools[(size_t) s]);
            CK(cudaStreamSynchronize(st));
        }

        if (sparse_case) {
            const int s_blks = (plen + slot_win[(size_t) s] + idx_block - 1) / idx_block;
            std::vector<float> hpool((size_t) s_blks * idx_dim);
            for (float& x : hpool) x = dist(rng);
            ref_pools[(size_t) s].idx_pool.upload(hpool);
            seg_pools[(size_t) s].idx_pool.upload(hpool);
            std::vector<float> hring((size_t) 32 * idx_dim);
            for (float& x : hring) x = dist(rng);
            ref_pools[(size_t) s].idx_raw_ring.upload(hring);
            seg_pools[(size_t) s].idx_raw_ring.upload(hring);
        }

        QsaSegSlot& sl = h_seg_slots[(size_t) s];
        const SlotPools& sp = seg_pools[(size_t) s];
        if (kv_mode == kQsaSegFp16) {
            sl.k_primary = sp.k_f16.ptr;
            sl.v_primary = sp.v_f16.ptr;
        } else if (kv_mode == kQsaSegQ8_0) {
            sl.k_primary = sp.k_q8.ptr;
            sl.v_primary = sp.v_q8.ptr;
            sl.k_aux = sp.k_sc.ptr;
            sl.v_aux = sp.v_sc.ptr;
        } else if (kv_mode == kQsaSegQ4_0) {
            sl.k_primary = sp.k_q4.ptr;
            sl.v_primary = sp.v_q4.ptr;
            sl.k_aux = sp.k_sc.ptr;
            sl.v_aux = sp.v_sc.ptr;
            sl.k_q8_shadow = sp.k_q8.ptr;
            sl.v_q8_shadow = sp.v_q8.ptr;
        } else {
            sl.k_primary = sp.k_nv4.ptr;
            sl.v_primary = sp.v_nv4.ptr;
        }
        sl.idx_pool = sp.idx_pool.ptr;
        sl.idx_raw_ring = sp.idx_raw_ring.ptr;
    }

    DevBuf<QsaSegSlot> d_slots((size_t) n_slots);
    d_slots.upload(h_seg_slots);

    // Prepare batch query, new K, new V, QG gate, idx_q, idx_kraw, and device `at` pairs {pos, turn}.
    std::vector<float> h_q((size_t) n_rows * n_head * hd);
    std::vector<float> h_qg((size_t) n_rows * n_head * 2 * hd);
    std::vector<float> h_k((size_t) n_rows * kv_dim);
    std::vector<float> h_v((size_t) n_rows * kv_dim);
    std::vector<float> h_idx_q((size_t) n_rows * idx_heads * idx_dim);
    std::vector<float> h_idx_kraw((size_t) n_rows * idx_dim);
    std::vector<float> h_idx_knorm((size_t) idx_dim, 1.0f);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_qg) x = dist(rng);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);
    for (float& x : h_idx_q) x = dist(rng);
    for (float& x : h_idx_kraw) x = dist(rng);

    std::vector<long long> h_at((size_t) 2 * n_rows);
    QsaSegRowMap row_map{};
    for (int r = 0; r < n_rows; ++r) {
        row_map.slot[r] = (uint8_t) rows[(size_t) r].slot;
        h_at[(size_t) (2 * r)] = rows[(size_t) r].pos;
        h_at[(size_t) (2 * r + 1)] = rows[(size_t) r].pos;
    }

    DevBuf<float> d_q, d_qg, d_k, d_v, d_idx_q, d_idx_kraw, d_idx_knorm;
    d_q.upload(h_q);
    d_qg.upload(h_qg);
    d_k.upload(h_k);
    d_v.upload(h_v);
    d_idx_q.upload(h_idx_q);
    d_idx_kraw.upload(h_idx_kraw);
    d_idx_knorm.upload(h_idx_knorm);
    DevBuf<long long> d_at;
    d_at.upload(h_at);

    const size_t part_floats = std::max<size_t>(
        (size_t) n_rows * (size_t) max_blocks,
        (size_t) std::max(n_rows, 16) * (size_t) n_head * (size_t) ((cap_cells + 63) / 64) * (size_t) (hd + 2));
    DevBuf<float> d_scratch(part_floats);
    DevBuf<float> d_out_ref((size_t) n_rows * n_head * hd);
    DevBuf<float> d_out_seg((size_t) n_rows * n_head * hd);
    DevBuf<float> d_out_seg_gated((size_t) n_rows * n_head * hd);
    const size_t q8_bytes = (size_t) n_rows * ((size_t) n_head * hd / 32) * 36;
    DevBuf<uint8_t> d_q8_ref(q8_bytes), d_q8_seg(q8_bytes);
    DevBuf<int32_t> d_sel_ids_ref((size_t) n_rows * sel_cap), d_sel_ids_seg((size_t) n_rows * sel_cap);
    DevBuf<int32_t> d_sel_cnt_ref((size_t) n_rows), d_sel_cnt_seg((size_t) n_rows);

    // 1. Run STOCK per-slot loop into `ref_pools` and `d_out_ref`.
    int row_i = 0;
    for (int s = 0; s < n_slots; ++s) {
        const int m = slot_win[(size_t) s];
        const long long p0 = slot_pos[(size_t) s];
        const long long* ai = d_at.ptr + 2 * row_i;
        SlotPools& rp = ref_pools[(size_t) s];

        if (sparse_case) {
            q4_idx_store_pool(d_idx_kraw.ptr + (size_t) row_i * idx_dim, d_idx_knorm.ptr,
                              rp.idx_raw_ring.ptr, rp.idx_pool.ptr, idx_dim, idx_block, 64, 0.99f, 1,
                              0, 0, m, 1e-6f, st, ai, nullptr);
        }

        const float* ks = d_k.ptr + (size_t) row_i * kv_dim;
        const float* vs = d_v.ptr + (size_t) row_i * kv_dim;
        Kvq8 kq{}, vq{};
        if (kv_mode == kQsaSegFp16) {
            store_f16_at(ks, rp.k_f16.ptr, kv_dim, ai, m, 0, st);
            store_f16_at(vs, rp.v_f16.ptr, kv_dim, ai, m, 0, st);
        } else if (kv_mode == kQsaSegQ8_0) {
            store_q8_at(ks, rp.k_q8.ptr, rp.k_sc.ptr, kv_dim, ai, m, 0, st, 0);
            store_q8_at(vs, rp.v_q8.ptr, rp.v_sc.ptr, kv_dim, ai, m, 0, st, 0);
            kq = {rp.k_q8.ptr, rp.k_sc.ptr, 0};
            vq = {rp.v_q8.ptr, rp.v_sc.ptr, 0};
        } else if (kv_mode == kQsaSegQ4_0) {
            store_q4_at(ks, rp.k_q4.ptr, kv_dim, ai, m, 0, st);
            store_q4_at(vs, rp.v_q4.ptr, kv_dim, ai, m, 0, st);
            dequant_q4_to_q8(rp.k_q4.ptr, rp.k_q8.ptr, rp.k_sc.ptr, kv_dim, m, st, ai);
            dequant_q4_to_q8(rp.v_q4.ptr, rp.v_q8.ptr, rp.v_sc.ptr, kv_dim, m, st, ai);
            kq = {rp.k_q8.ptr, rp.k_sc.ptr, 0};
            vq = {rp.v_q8.ptr, rp.v_sc.ptr, 0};
        } else {
            q4_kv_store_nvfp4_at(ks, vs, rp.k_nv4.ptr, rp.v_nv4.ptr, n_kv, hd, ai, m, 0, st);
        }

        const float* qi = d_q.ptr + (size_t) row_i * n_head * hd;
        float* oi = d_out_ref.ptr + (size_t) row_i * n_head * hd;
        const int sized = (int) (p0 + m);
        if (sparse_case) {
            const int mb = std::max(1, (sized + idx_block - 1) / idx_block);
            q4_qsa_score(d_idx_q.ptr + (size_t) row_i * idx_heads * idx_dim, rp.idx_pool.ptr, d_scratch.ptr,
                         mb, mb, idx_heads, idx_dim, idx_block, p0, m, st, ai);
            q4_qsa_topk(d_scratch.ptr, mb, d_sel_ids_ref.ptr + (size_t) row_i * sel_cap, sel_cap,
                        d_sel_cnt_ref.ptr + row_i, top_blocks, idx_block, p0, m, st, ai);
            // Match ref precision to `use_tc`: exact FP32 (v3=0, nvfp4_tc=false) vs FP16 TC verify_attn (v3=1).
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(use_tc ? 1 : 0);
#endif
            q4_qsa_attend_nvfp4_tc(use_tc);
            if (kv_mode == kQsaSegNvfp4) {
                q4_qsa_attend_nvfp4(qi, rp.k_nv4.ptr, rp.v_nv4.ptr,
                                    d_sel_ids_ref.ptr + (size_t) row_i * sel_cap, sel_cap, d_sel_cnt_ref.ptr + row_i,
                                    oi, d_scratch.ptr, part_floats, hd, n_head, n_kv, m, scale, 0, st);
            } else {
                q4_qsa_attend(qi, kv_mode == kQsaSegFp16 ? rp.k_f16.ptr : nullptr,
                              kv_mode == kQsaSegFp16 ? rp.v_f16.ptr : nullptr, kq, vq,
                              d_sel_ids_ref.ptr + (size_t) row_i * sel_cap, sel_cap, d_sel_cnt_ref.ptr + row_i,
                              oi, d_scratch.ptr, part_floats, hd, n_head, n_kv, m, scale, 0, st);
            }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(use_tc ? 1 : 2);
#endif
        } else if (kv_mode == kQsaSegNvfp4) {
            q4_attend_nvfp4(qi, rp.k_nv4.ptr, rp.v_nv4.ptr, p0, m, oi, d_scratch.ptr, part_floats,
                            hd, n_head, n_kv, scale, st, false, ai, sized, 0, nullptr);
        } else {
            attend(qi, kv_mode == kQsaSegFp16 ? rp.k_f16.ptr : nullptr,
                   kv_mode == kQsaSegFp16 ? rp.v_f16.ptr : nullptr, p0, m, d_scratch.ptr, m, oi,
                   hd, n_head, n_kv, scale, st, 0, 0, false, ai, sized, 0, kq, vq);
        }
        row_i += m;
    }
    q4_mul_sigmoid_q8_1(d_out_ref.ptr, d_qg.ptr, d_q8_ref.ptr, hd, n_head, n_rows, st);

    // 2. Run SINGLE-LAUNCH multi-segment path into `seg_pools` and `d_out_seg` / `d_out_seg_gated`.
    if (sparse_case) {
        q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, d_slots.ptr, row_map, d_at.ptr,
                              idx_dim, idx_block, 64, 0.99f, 1, n_rows, 1e-6f, st);
    }
    q4_kv_store_seg(d_k.ptr, d_v.ptr, d_slots.ptr, row_map, d_at.ptr, kv_mode, n_kv, hd, 0, n_rows, st);
    if (sparse_case) {
        q4_qsa_score_seg(d_idx_q.ptr, d_slots.ptr, row_map, d_at.ptr, d_scratch.ptr,
                         max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, n_rows, st);
        q4_qsa_topk_seg(d_scratch.ptr, max_blocks, d_sel_ids_seg.ptr, sel_cap, d_sel_cnt_seg.ptr,
                        top_blocks, idx_block, d_at.ptr, n_rows, st);
    }
    const int max_kv_cells = sparse_case ? sel_cap : (int) max_len;
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    q4_qsa_v3_override(use_tc ? 1 : 2);
#endif
    const bool ok1 = q4_seg_attend(d_q.ptr, d_slots.ptr, row_map, d_at.ptr,
                                   sparse_case ? d_sel_ids_seg.ptr : nullptr, sel_cap,
                                   sparse_case ? d_sel_cnt_seg.ptr : nullptr,
                                   d_out_seg.ptr, d_scratch.ptr, part_floats,
                                   kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                                   nullptr, nullptr);
    const bool ok2 = q4_seg_attend(d_q.ptr, d_slots.ptr, row_map, d_at.ptr,
                                   sparse_case ? d_sel_ids_seg.ptr : nullptr, sel_cap,
                                   sparse_case ? d_sel_cnt_seg.ptr : nullptr,
                                   d_out_seg_gated.ptr, d_scratch.ptr, part_floats,
                                   kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                                   d_qg.ptr, d_q8_seg.ptr);
    CK(cudaStreamSynchronize(st));
    if (!ok1 || !ok2) {
        std::fprintf(stderr, "FAIL: q4_seg_attend returned false for kv=%s n_slots=%d sparse=%d\n",
                     kv_mode_name(kv_mode), n_slots, (int) sparse_case);
        std::exit(1);
    }

    // Check BIT-EXACT KV store parity across every slot!
    for (int s = 0; s < n_slots; ++s) {
        const SlotPools& rp = ref_pools[(size_t) s];
        const SlotPools& sp = seg_pools[(size_t) s];
        auto check_eq = [&](const auto& a, const auto& b, const char* what) {
            if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) != 0) {
                size_t first_i = 0;
                for (; first_i < std::min(a.size(), b.size()); ++first_i) {
                    if (std::memcmp(&a[first_i], &b[first_i], sizeof(a[0])) != 0) break;
                }
                uint64_t va = 0, vb = 0;
                std::memcpy(&va, &a[first_i], std::min(sizeof(va), sizeof(a[0])));
                std::memcpy(&vb, &b[first_i], std::min(sizeof(vb), sizeof(b[0])));
                std::fprintf(stderr,
                             "FAIL: %s mismatch on kv=%s slot=%d n_slots=%d idx=%zu/%zu (ref=0x%llx seg=0x%llx)\n",
                             what, kv_mode_name(kv_mode), s, n_slots, first_i, a.size(),
                             (unsigned long long) va, (unsigned long long) vb);
                std::exit(1);
            }
        };
        if (kv_mode == kQsaSegFp16) {
            check_eq(rp.k_f16.download(rp.k_f16.count), sp.k_f16.download(sp.k_f16.count), "k_f16");
            check_eq(rp.v_f16.download(rp.v_f16.count), sp.v_f16.download(sp.v_f16.count), "v_f16");
        } else if (kv_mode == kQsaSegQ8_0) {
            check_eq(rp.k_q8.download(rp.k_q8.count), sp.k_q8.download(sp.k_q8.count), "k_q8");
            check_eq(rp.v_q8.download(rp.v_q8.count), sp.v_q8.download(sp.v_q8.count), "v_q8");
            check_eq(rp.k_sc.download(rp.k_sc.count), sp.k_sc.download(sp.k_sc.count), "k_sc");
            check_eq(rp.v_sc.download(rp.v_sc.count), sp.v_sc.download(sp.v_sc.count), "v_sc");
        } else if (kv_mode == kQsaSegQ4_0) {
            check_eq(rp.k_q4.download(rp.k_q4.count), sp.k_q4.download(sp.k_q4.count), "k_q4");
            check_eq(rp.v_q4.download(rp.v_q4.count), sp.v_q4.download(sp.v_q4.count), "v_q4");
            check_eq(rp.k_q8.download(rp.k_q8.count), sp.k_q8.download(sp.k_q8.count), "k_q8_shadow");
            check_eq(rp.v_q8.download(rp.v_q8.count), sp.v_q8.download(sp.v_q8.count), "v_q8_shadow");
            check_eq(rp.k_sc.download(rp.k_sc.count), sp.k_sc.download(sp.k_sc.count), "k_sc_shadow");
            check_eq(rp.v_sc.download(rp.v_sc.count), sp.v_sc.download(sp.v_sc.count), "v_sc_shadow");
        } else {
            check_eq(rp.k_nv4.download(rp.k_nv4.count), sp.k_nv4.download(sp.k_nv4.count), "k_nv4");
            check_eq(rp.v_nv4.download(rp.v_nv4.count), sp.v_nv4.download(sp.v_nv4.count), "v_nv4");
        }
        if (sparse_case) {
            check_eq(rp.idx_pool.download(rp.idx_pool.count), sp.idx_pool.download(sp.idx_pool.count), "idx_pool");
            check_eq(rp.idx_raw_ring.download(rp.idx_raw_ring.count), sp.idx_raw_ring.download(sp.idx_raw_ring.count),
                     "idx_raw_ring");
        }
    }

    if (sparse_case) {
        const auto cnt_ref = d_sel_cnt_ref.download((size_t) n_rows);
        const auto cnt_seg = d_sel_cnt_seg.download((size_t) n_rows);
        const auto ids_ref = d_sel_ids_ref.download((size_t) n_rows * sel_cap);
        const auto ids_seg = d_sel_ids_seg.download((size_t) n_rows * sel_cap);
        for (int r = 0; r < n_rows; ++r) {
            if (cnt_ref[(size_t) r] != cnt_seg[(size_t) r]) {
                std::fprintf(stderr, "FAIL: sel_count mismatch row %d: ref=%d seg=%d\n",
                             r, cnt_ref[(size_t) r], cnt_seg[(size_t) r]);
                std::exit(1);
            }
            for (int j = 0; j < cnt_ref[(size_t) r]; ++j) {
                if (ids_ref[(size_t) r * sel_cap + j] != ids_seg[(size_t) r * sel_cap + j]) {
                    std::fprintf(stderr, "FAIL: sel_ids mismatch row %d idx %d: ref=%d seg=%d\n",
                                 r, j, ids_ref[(size_t) r * sel_cap + j], ids_seg[(size_t) r * sel_cap + j]);
                    std::exit(1);
                }
            }
        }
    }

    // Check attention parity (<= 1e-5 max abs diff against stock per-slot reference).
    auto out_ref = d_out_ref.download((size_t) n_rows * n_head * hd);
    const auto out_seg = d_out_seg.download((size_t) n_rows * n_head * hd);
    const float diff_raw = max_abs_diff(out_ref, out_seg);
    host_apply_sigmoid_gate(out_ref, h_qg, n_rows, n_head, hd);
    const auto out_seg_g = d_out_seg_gated.download((size_t) n_rows * n_head * hd);
    const float diff_gated = max_abs_diff(out_ref, out_seg_g);
    if (diff_raw > 1e-5f || diff_gated > 1e-5f) {
        std::fprintf(stderr, "FAIL: kv=%s n_slots=%d n_rows=%d sparse=%d diff_raw=%.3e diff_gated=%.3e\n",
                     kv_mode_name(kv_mode), n_slots, n_rows, (int) sparse_case, diff_raw, diff_gated);
        std::exit(1);
    }

    // 3. CUDA Graph == eager non-graph BIT-EXACT parity (including runtime `at_` advancement without re-capture!).
    if (test_graph) {
        DevBuf<float> d_out_g((size_t) n_rows * n_head * hd);
        DevBuf<uint8_t> d_q8_g(q8_bytes);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;

        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        if (sparse_case) {
            q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, d_slots.ptr, row_map, d_at.ptr,
                                  idx_dim, idx_block, 64, 0.99f, 1, n_rows, 1e-6f, st);
        }
        q4_kv_store_seg(d_k.ptr, d_v.ptr, d_slots.ptr, row_map, d_at.ptr, kv_mode, n_kv, hd, 0, n_rows, st);
        if (sparse_case) {
            q4_qsa_score_seg(d_idx_q.ptr, d_slots.ptr, row_map, d_at.ptr, d_scratch.ptr,
                             max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, n_rows, st);
            q4_qsa_topk_seg(d_scratch.ptr, max_blocks, d_sel_ids_seg.ptr, sel_cap, d_sel_cnt_seg.ptr,
                            top_blocks, idx_block, d_at.ptr, n_rows, st);
        }
        const bool ok_g = q4_seg_attend(d_q.ptr, d_slots.ptr, row_map, d_at.ptr,
                                        sparse_case ? d_sel_ids_seg.ptr : nullptr, sel_cap,
                                        sparse_case ? d_sel_cnt_seg.ptr : nullptr,
                                        d_out_g.ptr, d_scratch.ptr, part_floats,
                                        kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                                        d_qg.ptr, d_q8_g.ptr);
        CK(cudaStreamEndCapture(st, &graph));
        if (!ok_g) {
            std::fprintf(stderr, "FAIL: graph capture q4_seg_attend returned false\n");
            std::exit(1);
        }
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay 1: identical positions -> must match eager `d_out_seg_gated` and `d_q8_seg` BIT-FOR-BIT!
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        const auto og1 = d_out_g.download((size_t) n_rows * n_head * hd);
        const auto q8_e = d_q8_seg.download(q8_bytes);
        const auto q8_g = d_q8_g.download(q8_bytes);
        if (std::memcmp(out_seg_g.data(), og1.data(), og1.size() * sizeof(float)) != 0 ||
            std::memcmp(q8_e.data(), q8_g.data(), q8_bytes) != 0) {
            std::fprintf(stderr, "FAIL: CUDA Graph replay 1 != eager bit-exact on kv=%s sparse=%d\n",
                         kv_mode_name(kv_mode), (int) sparse_case);
            std::exit(1);
        }

        // Replay 2: advance `at_` by +1 (still within allocated pool & max_kv_cells) without re-capturing!
        for (int r = 0; r < n_rows; ++r) {
            h_at[(size_t) (2 * r)] += 1;
            h_at[(size_t) (2 * r + 1)] += 1;
        }
        d_at.upload(h_at);
        // Eager at +1
        if (sparse_case) {
            q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, d_slots.ptr, row_map, d_at.ptr,
                                  idx_dim, idx_block, 64, 0.99f, 1, n_rows, 1e-6f, st);
        }
        q4_kv_store_seg(d_k.ptr, d_v.ptr, d_slots.ptr, row_map, d_at.ptr, kv_mode, n_kv, hd, 0, n_rows, st);
        if (sparse_case) {
            q4_qsa_score_seg(d_idx_q.ptr, d_slots.ptr, row_map, d_at.ptr, d_scratch.ptr,
                             max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, n_rows, st);
            q4_qsa_topk_seg(d_scratch.ptr, max_blocks, d_sel_ids_seg.ptr, sel_cap, d_sel_cnt_seg.ptr,
                            top_blocks, idx_block, d_at.ptr, n_rows, st);
        }
        (void) q4_seg_attend(d_q.ptr, d_slots.ptr, row_map, d_at.ptr,
                             sparse_case ? d_sel_ids_seg.ptr : nullptr, sel_cap,
                             sparse_case ? d_sel_cnt_seg.ptr : nullptr,
                             d_out_seg_gated.ptr, d_scratch.ptr, part_floats,
                             kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                             d_qg.ptr, d_q8_seg.ptr);
        CK(cudaStreamSynchronize(st));
        const auto oe2 = d_out_seg_gated.download((size_t) n_rows * n_head * hd);
        const auto q8_e2 = d_q8_seg.download(q8_bytes);

        // Graph replay at +1 (no re-capture!)
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        const auto og2 = d_out_g.download((size_t) n_rows * n_head * hd);
        const auto q8_g2 = d_q8_g.download(q8_bytes);
        if (std::memcmp(oe2.data(), og2.data(), og2.size() * sizeof(float)) != 0 ||
            std::memcmp(q8_e2.data(), q8_g2.data(), q8_bytes) != 0) {
            std::fprintf(stderr, "FAIL: CUDA Graph replay 2 (+1 pos) != eager bit-exact on kv=%s sparse=%d\n",
                         kv_mode_name(kv_mode), (int) sparse_case);
            std::exit(1);
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }

    std::printf("  PASS kv=%-5s slots=%2d rows=%2d sparse=%d tc=%d graph=%d  max_diff=%.2e gated_diff=%.2e\n",
                kv_mode_name(kv_mode), n_slots, n_rows, (int) sparse_case, (int) use_tc, (int) test_graph,
                diff_raw, diff_gated);
    q4_qsa_attend_nvfp4_tc(true);
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    q4_qsa_v3_override(-1);
#endif
}

void run_gdn_seqs_test(cudaStream_t st) {
    const int s_dim = 128, k_heads = 16, v_heads = 32;
    const int conv_dim = (2 * k_heads + v_heads) * s_dim;
    const int d_inner = v_heads * s_dim;
    const int n_segs = 8;
    const int win[n_segs] = {1, 2, 1, 2, 2, 1, 2, 1};
    int total_rows = 0;
    for (int s = 0; s < n_segs; ++s) total_rows += win[s];

    std::mt19937 rng(4242u);
    std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

    std::vector<float> h_qg((size_t) total_rows * (conv_dim + d_inner));
    std::vector<float> h_ba((size_t) total_rows * 2 * v_heads);
    std::vector<float> h_cw((size_t) conv_dim * 4);
    std::vector<float> h_dt((size_t) v_heads), h_a((size_t) v_heads), h_on((size_t) s_dim);
    for (float& x : h_qg) x = dist(rng);
    for (float& x : h_ba) x = dist(rng);
    for (float& x : h_cw) x = dist(rng);
    for (float& x : h_dt) x = dist(rng);
    for (float& x : h_a) x = -std::fabs(dist(rng)) - 0.1f;
    for (float& x : h_on) x = 1.0f + dist(rng);

    DevBuf<float> d_qg, d_ba, d_cw, d_dt, d_a, d_on;
    d_qg.upload(h_qg); d_ba.upload(h_ba); d_cw.upload(h_cw);
    d_dt.upload(h_dt); d_a.upload(h_a); d_on.upload(h_on);

    const size_t past_n = (size_t) 3 * conv_dim;
    const size_t st_n = (size_t) v_heads * s_dim * s_dim;
    std::vector<DevBuf<float>> rp((size_t) n_segs), rs((size_t) n_segs), rsp((size_t) n_segs), rss((size_t) n_segs);
    std::vector<DevBuf<float>> sp((size_t) n_segs), ss((size_t) n_segs), ssp((size_t) n_segs), sss((size_t) n_segs);
    Q4GdnSegs segs{};
    segs.n_segs = n_segs;
    int off = 0;
    for (int s = 0; s < n_segs; ++s) {
        std::vector<float> hp(past_n), hs(st_n);
        for (float& x : hp) x = dist(rng);
        for (float& x : hs) x = dist(rng);
        rp[(size_t) s].upload(hp); sp[(size_t) s].upload(hp);
        rs[(size_t) s].upload(hs); ss[(size_t) s].upload(hs);
        rsp[(size_t) s].alloc(past_n); ssp[(size_t) s].alloc(past_n);
        rss[(size_t) s].alloc(st_n);   sss[(size_t) s].alloc(st_n);
        segs.first[s] = off;
        segs.rows[s] = win[s];
        segs.past[s] = sp[(size_t) s].ptr;
        segs.state[s] = ss[(size_t) s].ptr;
        segs.snap_past[s] = win[s] == 2 ? ssp[(size_t) s].ptr : nullptr;
        segs.snap_state[s] = win[s] == 2 ? sss[(size_t) s].ptr : nullptr;
        off += win[s];
    }

    DevBuf<float> d_qkv_tmp((size_t) total_rows * conv_dim);
    DevBuf<float> d_a_tmp((size_t) total_rows * v_heads);
    DevBuf<float> d_b_tmp((size_t) total_rows * v_heads);
    DevBuf<float> d_out_ref((size_t) total_rows * d_inner), d_out_seg((size_t) total_rows * d_inner);
    const size_t q8_b = (size_t) total_rows * (d_inner / 32) * 36;
    DevBuf<uint8_t> d_q8_ref(q8_b), d_q8_seg(q8_b);

    // Reference per-slot loop
    off = 0;
    for (int s = 0; s < n_segs; ++s) {
        const int m = win[s];
        q4_gdn_decode_fused(d_qg.ptr + (size_t) off * (conv_dim + d_inner),
                            d_ba.ptr + (size_t) off * 2 * v_heads,
                            d_cw.ptr, rp[(size_t) s].ptr, d_qkv_tmp.ptr, d_a_tmp.ptr, d_b_tmp.ptr,
                            d_dt.ptr, d_a.ptr, rs[(size_t) s].ptr, d_on.ptr,
                            d_out_ref.ptr + (size_t) off * d_inner,
                            d_q8_ref.ptr + (size_t) off * (d_inner / 32) * 36,
                            s_dim, v_heads, k_heads, m, 1e-6f, st,
                            m == 2 ? rsp[(size_t) s].ptr : nullptr,
                            m == 2 ? rss[(size_t) s].ptr : nullptr,
                            0, m == 2 ? 1u : 0u);
        off += m;
    }

    // Single-launch fused multi-seq GDN
    q4_gdn_decode_fused_seqs(d_qg.ptr, d_ba.ptr, d_cw.ptr, segs, d_qkv_tmp.ptr, d_a_tmp.ptr, d_b_tmp.ptr,
                             d_dt.ptr, d_a.ptr, d_on.ptr, d_out_seg.ptr, d_q8_seg.ptr,
                             s_dim, v_heads, k_heads, total_rows, 1e-6f, st);
    CK(cudaStreamSynchronize(st));

    const auto oref = d_out_ref.download(d_out_ref.count);
    const auto oseg = d_out_seg.download(d_out_seg.count);
    const auto qref = d_q8_ref.download(q8_b);
    const auto qseg = d_q8_seg.download(q8_b);
    const float odiff = max_abs_diff(oref, oseg);
    if (odiff > 1e-6f || std::memcmp(qref.data(), qseg.data(), q8_b) != 0) {
        std::fprintf(stderr, "FAIL: q4_gdn_decode_fused_seqs mismatch odiff=%.3e\n", odiff);
        std::exit(1);
    }
    for (int s = 0; s < n_segs; ++s) {
        if (max_abs_diff(rp[(size_t) s].download(past_n), sp[(size_t) s].download(past_n)) > 1e-6f ||
            max_abs_diff(rs[(size_t) s].download(st_n), ss[(size_t) s].download(st_n)) > 1e-6f) {
            std::fprintf(stderr, "FAIL: q4_gdn_decode_fused_seqs state mismatch slot %d\n", s);
            std::exit(1);
        }
        if (win[s] == 2) {
            if (max_abs_diff(rsp[(size_t) s].download(past_n), ssp[(size_t) s].download(past_n)) > 1e-6f ||
                max_abs_diff(rss[(size_t) s].download(st_n), sss[(size_t) s].download(st_n)) > 1e-6f) {
                std::fprintf(stderr, "FAIL: q4_gdn_decode_fused_seqs snap mismatch slot %d\n", s);
                std::exit(1);
            }
        }
    }
    std::printf("  PASS q4_gdn_decode_fused_seqs (8 segs, 12 rows, mixed m=1/2 + snaps) max_diff=%.2e\n", odiff);
}

// ============================================================================
// 2-Segment Zero-Copy KV CoW Parity & Latency Benchmark
// ============================================================================

void alloc_slot_pool(SlotPools& p, int kv_mode, int cap_rows, int n_kv, int hd,
                     bool with_idx, int idx_dim, int idx_blks) {
    const int kv_dim = n_kv * hd;
    const int nb_kv = kv_dim / 32;
    const size_t nv4_row_b = kv_nvfp4_bytes_per_row(n_kv, hd);
    if (kv_mode == kQsaSegFp16) {
        p.k_f16.alloc((size_t) cap_rows * kv_dim);
        p.v_f16.alloc((size_t) cap_rows * kv_dim);
    } else if (kv_mode == kQsaSegQ8_0) {
        p.k_q8.alloc((size_t) cap_rows * kv_dim);
        p.v_q8.alloc((size_t) cap_rows * kv_dim);
        p.k_sc.alloc((size_t) cap_rows * nb_kv);
        p.v_sc.alloc((size_t) cap_rows * nb_kv);
    } else if (kv_mode == kQsaSegQ4_0) {
        p.k_q4.alloc((size_t) cap_rows * nb_kv);
        p.v_q4.alloc((size_t) cap_rows * nb_kv);
        p.k_q8.alloc((size_t) cap_rows * kv_dim);
        p.v_q8.alloc((size_t) cap_rows * kv_dim);
        p.k_sc.alloc((size_t) cap_rows * nb_kv);
        p.v_sc.alloc((size_t) cap_rows * nb_kv);
    } else {
        p.k_nv4.alloc((size_t) cap_rows * nv4_row_b);
        p.v_nv4.alloc((size_t) cap_rows * nv4_row_b);
    }
    if (with_idx) {
        p.idx_pool.alloc((size_t) idx_blks * idx_dim);
        p.idx_raw_ring.alloc((size_t) 32 * idx_dim);
    }
}

void fill_pool_rows(SlotPools& p, int kv_mode, const float* d_k, const float* d_v,
                    int dst_row, int n_rows, int n_kv, int hd, cudaStream_t st) {
    if (n_rows <= 0) return;
    const int kv_dim = n_kv * hd;
    if (kv_mode == kQsaSegFp16) {
        store_f16(d_k, p.k_f16.ptr, kv_dim, dst_row, n_rows, st);
        store_f16(d_v, p.v_f16.ptr, kv_dim, dst_row, n_rows, st);
    } else if (kv_mode == kQsaSegQ8_0) {
        store_q8(d_k, p.k_q8.ptr, p.k_sc.ptr, kv_dim, dst_row, n_rows, st, 0);
        store_q8(d_v, p.v_q8.ptr, p.v_sc.ptr, kv_dim, dst_row, n_rows, st, 0);
    } else if (kv_mode == kQsaSegQ4_0) {
        store_q4(d_k, p.k_q4.ptr, kv_dim, dst_row, n_rows, st);
        store_q4(d_v, p.v_q4.ptr, kv_dim, dst_row, n_rows, st);
        dequant_q4_to_q8(p.k_q4.ptr + (size_t) dst_row * (kv_dim / 32),
                         p.k_q8.ptr + (size_t) dst_row * kv_dim,
                         p.k_sc.ptr + (size_t) dst_row * (kv_dim / 32), kv_dim, n_rows, st);
        dequant_q4_to_q8(p.v_q4.ptr + (size_t) dst_row * (kv_dim / 32),
                         p.v_q8.ptr + (size_t) dst_row * kv_dim,
                         p.v_sc.ptr + (size_t) dst_row * (kv_dim / 32), kv_dim, n_rows, st);
    } else {
        q4_kv_store_nvfp4(d_k, d_v, p.k_nv4.ptr, p.v_nv4.ptr, n_kv, hd, dst_row, n_rows, st, 0);
    }
}

void copy_pool_rows_d2d(SlotPools& dst, int dst_row, const SlotPools& src, int src_row, int n_rows,
                        int kv_mode, int n_kv, int hd, cudaStream_t st) {
    if (n_rows <= 0) return;
    const int kv_dim = n_kv * hd;
    const int nb_kv = kv_dim / 32;
    const size_t nv4_row_b = kv_nvfp4_bytes_per_row(n_kv, hd);
    if (kv_mode == kQsaSegFp16) {
        const size_t b = (size_t) n_rows * kv_dim * sizeof(uint16_t);
        CK(cudaMemcpyAsync(dst.k_f16.ptr + (size_t) dst_row * kv_dim,
                           src.k_f16.ptr + (size_t) src_row * kv_dim, b, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.v_f16.ptr + (size_t) dst_row * kv_dim,
                           src.v_f16.ptr + (size_t) src_row * kv_dim, b, cudaMemcpyDeviceToDevice, st));
    } else if (kv_mode == kQsaSegQ8_0) {
        const size_t bc = (size_t) n_rows * kv_dim * sizeof(int8_t);
        const size_t bs = (size_t) n_rows * nb_kv * sizeof(uint16_t);
        CK(cudaMemcpyAsync(dst.k_q8.ptr + (size_t) dst_row * kv_dim,
                           src.k_q8.ptr + (size_t) src_row * kv_dim, bc, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.v_q8.ptr + (size_t) dst_row * kv_dim,
                           src.v_q8.ptr + (size_t) src_row * kv_dim, bc, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.k_sc.ptr + (size_t) dst_row * nb_kv,
                           src.k_sc.ptr + (size_t) src_row * nb_kv, bs, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.v_sc.ptr + (size_t) dst_row * nb_kv,
                           src.v_sc.ptr + (size_t) src_row * nb_kv, bs, cudaMemcpyDeviceToDevice, st));
    } else if (kv_mode == kQsaSegQ4_0) {
        const size_t bq = (size_t) n_rows * nb_kv * sizeof(block_q4_0);
        const size_t bc = (size_t) n_rows * kv_dim * sizeof(int8_t);
        const size_t bs = (size_t) n_rows * nb_kv * sizeof(uint16_t);
        CK(cudaMemcpyAsync(dst.k_q4.ptr + (size_t) dst_row * nb_kv,
                           src.k_q4.ptr + (size_t) src_row * nb_kv, bq, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.v_q4.ptr + (size_t) dst_row * nb_kv,
                           src.v_q4.ptr + (size_t) src_row * nb_kv, bq, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.k_q8.ptr + (size_t) dst_row * kv_dim,
                           src.k_q8.ptr + (size_t) src_row * kv_dim, bc, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.v_q8.ptr + (size_t) dst_row * kv_dim,
                           src.v_q8.ptr + (size_t) src_row * kv_dim, bc, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.k_sc.ptr + (size_t) dst_row * nb_kv,
                           src.k_sc.ptr + (size_t) src_row * nb_kv, bs, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.v_sc.ptr + (size_t) dst_row * nb_kv,
                           src.v_sc.ptr + (size_t) src_row * nb_kv, bs, cudaMemcpyDeviceToDevice, st));
    } else {
        const size_t bn = (size_t) n_rows * nv4_row_b;
        CK(cudaMemcpyAsync(dst.k_nv4.ptr + (size_t) dst_row * nv4_row_b,
                           src.k_nv4.ptr + (size_t) src_row * nv4_row_b, bn, cudaMemcpyDeviceToDevice, st));
        CK(cudaMemcpyAsync(dst.v_nv4.ptr + (size_t) dst_row * nv4_row_b,
                           src.v_nv4.ptr + (size_t) src_row * nv4_row_b, bn, cudaMemcpyDeviceToDevice, st));
    }
}

void bind_seg_slot(QsaSegSlot& sl, const SlotPools& tail, const SlotPools* pfx,
                   int kv_mode, int64_t pfx_len, int32_t pfx_blocks) {
    sl = QsaSegSlot{};
    if (kv_mode == kQsaSegFp16) {
        sl.k_primary = tail.k_f16.ptr;
        sl.v_primary = tail.v_f16.ptr;
    } else if (kv_mode == kQsaSegQ8_0) {
        sl.k_primary = tail.k_q8.ptr;
        sl.v_primary = tail.v_q8.ptr;
        sl.k_aux = tail.k_sc.ptr;
        sl.v_aux = tail.v_sc.ptr;
    } else if (kv_mode == kQsaSegQ4_0) {
        sl.k_primary = tail.k_q4.ptr;
        sl.v_primary = tail.v_q4.ptr;
        sl.k_aux = tail.k_sc.ptr;
        sl.v_aux = tail.v_sc.ptr;
        sl.k_q8_shadow = tail.k_q8.ptr;
        sl.v_q8_shadow = tail.v_q8.ptr;
    } else {
        sl.k_primary = tail.k_nv4.ptr;
        sl.v_primary = tail.v_nv4.ptr;
    }
    sl.idx_pool = tail.idx_pool.ptr;
    sl.idx_raw_ring = tail.idx_raw_ring.ptr;

    if (pfx && pfx_len > 0) {
        if (kv_mode == kQsaSegFp16) {
            sl.pfx_k_primary = pfx->k_f16.ptr;
            sl.pfx_v_primary = pfx->v_f16.ptr;
        } else if (kv_mode == kQsaSegQ8_0) {
            sl.pfx_k_primary = pfx->k_q8.ptr;
            sl.pfx_v_primary = pfx->v_q8.ptr;
            sl.pfx_k_aux = pfx->k_sc.ptr;
            sl.pfx_v_aux = pfx->v_sc.ptr;
        } else if (kv_mode == kQsaSegQ4_0) {
            sl.pfx_k_primary = pfx->k_q4.ptr;
            sl.pfx_v_primary = pfx->v_q4.ptr;
            sl.pfx_k_aux = pfx->k_sc.ptr;
            sl.pfx_v_aux = pfx->v_sc.ptr;
        } else {
            sl.pfx_k_primary = pfx->k_nv4.ptr;
            sl.pfx_v_primary = pfx->v_nv4.ptr;
        }
        sl.pfx_idx_pool = pfx->idx_pool.ptr;
        sl.pfx_len = pfx_len;
        sl.pfx_blocks = pfx_blocks;
    }
}

struct PoolSnapshot {
    std::vector<uint16_t> k_f16, v_f16;
    std::vector<int8_t>   k_q8, v_q8;
    std::vector<uint16_t> k_sc, v_sc;
    std::vector<uint8_t>  k_nv4, v_nv4;
    std::vector<float>    idx_pool;
};

PoolSnapshot snap_pool(const SlotPools& p, int kv_mode, bool with_idx) {
    PoolSnapshot s;
    if (kv_mode == kQsaSegFp16) {
        s.k_f16 = p.k_f16.download(p.k_f16.count);
        s.v_f16 = p.v_f16.download(p.v_f16.count);
    } else if (kv_mode == kQsaSegQ8_0) {
        s.k_q8 = p.k_q8.download(p.k_q8.count);
        s.v_q8 = p.v_q8.download(p.v_q8.count);
        s.k_sc = p.k_sc.download(p.k_sc.count);
        s.v_sc = p.v_sc.download(p.v_sc.count);
    } else if (kv_mode == kQsaSegNvfp4) {
        s.k_nv4 = p.k_nv4.download(p.k_nv4.count);
        s.v_nv4 = p.v_nv4.download(p.v_nv4.count);
    }
    if (with_idx) s.idx_pool = p.idx_pool.download(p.idx_pool.count);
    return s;
}

void assert_pool_unchanged(const SlotPools& p, const PoolSnapshot& ref, int kv_mode, bool with_idx,
                           const char* label) {
    const PoolSnapshot cur = snap_pool(p, kv_mode, with_idx);
    auto eq = [&](const auto& a, const auto& b, const char* what) {
        if (a.size() != b.size() || std::memcmp(a.data(), b.data(), a.size() * sizeof(a[0])) != 0) {
            std::fprintf(stderr, "FAIL: immutable prefix %s mutated in %s (kv=%s)\n",
                         what, label, kv_mode_name(kv_mode));
            std::exit(1);
        }
    };
    if (kv_mode == kQsaSegFp16) {
        eq(ref.k_f16, cur.k_f16, "k_f16");
        eq(ref.v_f16, cur.v_f16, "v_f16");
    } else if (kv_mode == kQsaSegQ8_0) {
        eq(ref.k_q8, cur.k_q8, "k_q8");
        eq(ref.v_q8, cur.v_q8, "v_q8");
        eq(ref.k_sc, cur.k_sc, "k_sc");
        eq(ref.v_sc, cur.v_sc, "v_sc");
    } else if (kv_mode == kQsaSegNvfp4) {
        eq(ref.k_nv4, cur.k_nv4, "k_nv4");
        eq(ref.v_nv4, cur.v_nv4, "v_nv4");
    }
    if (with_idx) eq(ref.idx_pool, cur.idx_pool, "idx_pool");
}

void run_cow_2seg_case(cudaStream_t st, const char* label, int kv_mode,
                       const std::vector<int>& slot_pfx, const std::vector<int>& slot_tail,
                       const std::vector<int>& slot_win, bool sparse_case, bool test_graph,
                       int n_head, int n_kv, int hd, int idx_heads, int idx_dim, int idx_block, int top_blocks,
                       bool use_tc) {
    const int n_slots = (int) slot_pfx.size();
    const int kv_dim = n_kv * hd;
    const int nb_kv = kv_dim / 32;
    const size_t nv4_row_b = kv_nvfp4_bytes_per_row(n_kv, hd);
    const float scale = 1.0f / std::sqrt((float) hd);

    int shared_pfx_len = 0;
    for (int pl : slot_pfx) {
        if (pl > 0) {
            if (shared_pfx_len == 0) shared_pfx_len = pl;
            if (pl != shared_pfx_len || (pl % idx_block) != 0) {
                std::fprintf(stderr, "FAIL: invalid test prefix geometry in %s\n", label);
                std::exit(1);
            }
        }
    }
    const int shared_pfx_blocks = shared_pfx_len / idx_block;

    std::vector<RowSpec> rows;
    long long max_len = 0;
    for (int s = 0; s < n_slots; ++s) {
        const long long pos0 = (long long) slot_pfx[(size_t) s] + (long long) slot_tail[(size_t) s];
        for (int w = 0; w < slot_win[(size_t) s]; ++w) {
            rows.push_back({s, pos0 + w});
            max_len = std::max(max_len, pos0 + w + 1);
        }
    }
    const int n_rows = (int) rows.size();
    const int cap_extra = 8;
    const int max_blocks = ((int) max_len + cap_extra + idx_block - 1) / idx_block;
    const int sel_cap = top_blocks * idx_block + idx_block;

    std::mt19937 rng(7077u + (unsigned) kv_mode * 211u + (unsigned) n_slots * 17u +
                     (sparse_case ? 31u : 0u) + (use_tc ? 59u : 0u));
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    // 1. Build ONE shared immutable prefix buffer [0, shared_pfx_len) shared by all CoW slots.
    SlotPools shared_pfx;
    DevBuf<float> d_tmp_k, d_tmp_v;
    if (shared_pfx_len > 0) {
        alloc_slot_pool(shared_pfx, kv_mode, shared_pfx_len, n_kv, hd, sparse_case, idx_dim, shared_pfx_blocks);
        std::vector<float> hk((size_t) shared_pfx_len * kv_dim), hv((size_t) shared_pfx_len * kv_dim);
        for (float& x : hk) x = dist(rng);
        for (float& x : hv) x = dist(rng);
        d_tmp_k.upload(hk);
        d_tmp_v.upload(hv);
        fill_pool_rows(shared_pfx, kv_mode, d_tmp_k.ptr, d_tmp_v.ptr, 0, shared_pfx_len, n_kv, hd, st);
        if (sparse_case && shared_pfx_blocks > 0) {
            std::vector<float> hpool((size_t) shared_pfx_blocks * idx_dim);
            for (float& x : hpool) x = dist(rng);
            shared_pfx.idx_pool.upload(hpool);
        }
        CK(cudaStreamSynchronize(st));
    }
    const PoolSnapshot pfx_snap = shared_pfx_len > 0 ? snap_pool(shared_pfx, kv_mode, sparse_case) : PoolSnapshot{};

    // 2. Build contiguous reference pools (`ref_pools`) and tail-only CoW pools (`cow_tail_pools`).
    std::vector<SlotPools> ref_pools((size_t) n_slots);
    std::vector<SlotPools> cow_tail_pools((size_t) n_slots);
    std::vector<QsaSegSlot> h_ref_slots((size_t) n_slots);
    std::vector<QsaSegSlot> h_cow_slots((size_t) n_slots);
    std::vector<int> tail_blks_caps((size_t) n_slots, 0);

    for (int s = 0; s < n_slots; ++s) {
        const int plen = slot_pfx[(size_t) s];
        const int pblks = plen / idx_block;
        const int tlen = slot_tail[(size_t) s];
        const int tcap = tlen + slot_win[(size_t) s] + cap_extra;
        const int rcap = plen + tcap;
        const int tblks_cap = (tcap + idx_block - 1) / idx_block;
        const int rblks_cap = pblks + tblks_cap;
        tail_blks_caps[(size_t) s] = tblks_cap;

        alloc_slot_pool(ref_pools[(size_t) s], kv_mode, rcap, n_kv, hd, sparse_case, idx_dim, rblks_cap);
        alloc_slot_pool(cow_tail_pools[(size_t) s], kv_mode, tcap, n_kv, hd, sparse_case, idx_dim, tblks_cap);

        if (plen > 0) {
            copy_pool_rows_d2d(ref_pools[(size_t) s], 0, shared_pfx, 0, plen, kv_mode, n_kv, hd, st);
            if (sparse_case && pblks > 0) {
                CK(cudaMemcpyAsync(ref_pools[(size_t) s].idx_pool.ptr, shared_pfx.idx_pool.ptr,
                                   (size_t) pblks * idx_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
            }
        }
        if (tlen > 0) {
            std::vector<float> hk((size_t) tlen * kv_dim), hv((size_t) tlen * kv_dim);
            for (float& x : hk) x = dist(rng);
            for (float& x : hv) x = dist(rng);
            d_tmp_k.upload(hk);
            d_tmp_v.upload(hv);
            fill_pool_rows(ref_pools[(size_t) s], kv_mode, d_tmp_k.ptr, d_tmp_v.ptr, plen, tlen, n_kv, hd, st);
            fill_pool_rows(cow_tail_pools[(size_t) s], kv_mode, d_tmp_k.ptr, d_tmp_v.ptr, 0, tlen, n_kv, hd, st);
        }
        if (sparse_case) {
            const int tblks_init = tlen / idx_block;
            if (tblks_init > 0) {
                std::vector<float> htpool((size_t) tblks_init * idx_dim);
                for (float& x : htpool) x = dist(rng);
                DevBuf<float> d_tp;
                d_tp.upload(htpool);
                const size_t bytes = (size_t) tblks_init * idx_dim * sizeof(float);
                CK(cudaMemcpyAsync(ref_pools[(size_t) s].idx_pool.ptr + (size_t) pblks * idx_dim,
                                   d_tp.ptr, bytes, cudaMemcpyDeviceToDevice, st));
                CK(cudaMemcpyAsync(cow_tail_pools[(size_t) s].idx_pool.ptr,
                                   d_tp.ptr, bytes, cudaMemcpyDeviceToDevice, st));
                CK(cudaStreamSynchronize(st));
            }
            std::vector<float> hring((size_t) 32 * idx_dim);
            for (float& x : hring) x = dist(rng);
            ref_pools[(size_t) s].idx_raw_ring.upload(hring);
            cow_tail_pools[(size_t) s].idx_raw_ring.upload(hring);
        }
        CK(cudaStreamSynchronize(st));

        bind_seg_slot(h_ref_slots[(size_t) s], ref_pools[(size_t) s], nullptr, kv_mode, 0, 0);
        bind_seg_slot(h_cow_slots[(size_t) s], cow_tail_pools[(size_t) s],
                      plen > 0 ? &shared_pfx : nullptr, kv_mode, plen, pblks);
    }

    DevBuf<QsaSegSlot> d_ref_slots((size_t) n_slots), d_cow_slots((size_t) n_slots);
    d_ref_slots.upload(h_ref_slots);
    d_cow_slots.upload(h_cow_slots);

    // 3. Prepare batch inputs.
    std::vector<float> h_q((size_t) n_rows * n_head * hd);
    std::vector<float> h_qg((size_t) n_rows * n_head * 2 * hd);
    std::vector<float> h_k((size_t) n_rows * kv_dim);
    std::vector<float> h_v((size_t) n_rows * kv_dim);
    std::vector<float> h_idx_q((size_t) n_rows * idx_heads * idx_dim);
    std::vector<float> h_idx_kraw((size_t) n_rows * idx_dim);
    std::vector<float> h_idx_knorm((size_t) idx_dim, 1.0f);
    for (float& x : h_q) x = dist(rng);
    for (float& x : h_qg) x = dist(rng);
    for (float& x : h_k) x = dist(rng);
    for (float& x : h_v) x = dist(rng);
    for (float& x : h_idx_q) x = dist(rng);
    for (float& x : h_idx_kraw) x = dist(rng);

    std::vector<long long> h_at((size_t) 2 * n_rows);
    QsaSegRowMap row_map{};
    for (int r = 0; r < n_rows; ++r) {
        row_map.slot[r] = (uint8_t) rows[(size_t) r].slot;
        h_at[(size_t) (2 * r)] = rows[(size_t) r].pos;
        h_at[(size_t) (2 * r + 1)] = rows[(size_t) r].pos;
    }

    DevBuf<float> d_q, d_qg, d_k, d_v, d_idx_q, d_idx_kraw, d_idx_knorm;
    d_q.upload(h_q); d_qg.upload(h_qg); d_k.upload(h_k); d_v.upload(h_v);
    d_idx_q.upload(h_idx_q); d_idx_kraw.upload(h_idx_kraw); d_idx_knorm.upload(h_idx_knorm);
    DevBuf<long long> d_at;
    d_at.upload(h_at);

    const int max_kv_cells = sparse_case ? sel_cap : ((int) max_len + 2);
    const size_t part_floats = std::max<size_t>(
        (size_t) n_rows * (size_t) max_blocks,
        (size_t) std::max(n_rows, 16) * (size_t) n_head *
            (size_t) ((max_kv_cells + 63) / 64) * (size_t) (hd + 2));
    DevBuf<float> d_scratch(part_floats);
    DevBuf<float> d_score_ref((size_t) n_rows * (size_t) max_blocks);
    DevBuf<float> d_score_cow((size_t) n_rows * (size_t) max_blocks);
    DevBuf<int32_t> d_sel_ids_ref((size_t) n_rows * sel_cap), d_sel_ids_cow((size_t) n_rows * sel_cap);
    DevBuf<int32_t> d_sel_cnt_ref((size_t) n_rows), d_sel_cnt_cow((size_t) n_rows);
    DevBuf<float> d_out_ref((size_t) n_rows * n_head * hd), d_out_ref_g((size_t) n_rows * n_head * hd);
    DevBuf<float> d_out_cow((size_t) n_rows * n_head * hd), d_out_cow_g((size_t) n_rows * n_head * hd);
    const size_t q8_bytes = (size_t) n_rows * ((size_t) n_head * hd / 32) * 36;
    DevBuf<uint8_t> d_q8_ref(q8_bytes), d_q8_cow(q8_bytes);

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    q4_qsa_v3_override(use_tc ? 1 : 2);
#endif

    auto run_pipeline = [&](const QsaSegSlot* slots_ptr, bool any_cow,
                            float* score_ptr, int32_t* sel_ids_ptr, int32_t* sel_cnt_ptr,
                            float* out_raw, float* out_gated, uint8_t* q8_ptr) {
        if (sparse_case) {
            q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, slots_ptr, row_map, d_at.ptr,
                                  idx_dim, idx_block, 64, 0.99f, 1, n_rows, 1e-6f, st);
        }
        q4_kv_store_seg(d_k.ptr, d_v.ptr, slots_ptr, row_map, d_at.ptr, kv_mode, n_kv, hd, 0, n_rows, st);
        if (sparse_case) {
            q4_qsa_score_seg(d_idx_q.ptr, slots_ptr, row_map, d_at.ptr, score_ptr,
                             max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, n_rows, st);
            q4_qsa_topk_seg(score_ptr, max_blocks, sel_ids_ptr, sel_cap, sel_cnt_ptr,
                            top_blocks, idx_block, d_at.ptr, n_rows, st);
        }
        bool ok = true;
        if (out_raw) {
            ok = ok && q4_seg_attend(d_q.ptr, slots_ptr, row_map, d_at.ptr,
                                     sparse_case ? sel_ids_ptr : nullptr, sel_cap,
                                     sparse_case ? sel_cnt_ptr : nullptr,
                                     out_raw, d_scratch.ptr, part_floats,
                                     kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                                     nullptr, nullptr, nullptr, any_cow);
        }
        if (out_gated) {
            ok = ok && q4_seg_attend(d_q.ptr, slots_ptr, row_map, d_at.ptr,
                                     sparse_case ? sel_ids_ptr : nullptr, sel_cap,
                                     sparse_case ? sel_cnt_ptr : nullptr,
                                     out_gated, d_scratch.ptr, part_floats,
                                     kv_mode, sparse_case, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                                     d_qg.ptr, q8_ptr, nullptr, any_cow);
        }
        if (!ok) {
            std::fprintf(stderr, "FAIL: q4_seg_attend returned false in %s kv=%s any_cow=%d\n",
                         label, kv_mode_name(kv_mode), (int) any_cow);
            std::exit(1);
        }
    };

    // 4. Eager Contiguous (`any_cow=false`) vs 2-Segment CoW (`any_cow=true`).
    CK(cudaMemsetAsync(d_score_ref.ptr, 0, d_score_ref.count * sizeof(float), st));
    CK(cudaMemsetAsync(d_score_cow.ptr, 0, d_score_cow.count * sizeof(float), st));
    run_pipeline(d_ref_slots.ptr, false, d_score_ref.ptr, d_sel_ids_ref.ptr, d_sel_cnt_ref.ptr,
                 d_out_ref.ptr, d_out_ref_g.ptr, d_q8_ref.ptr);
    run_pipeline(d_cow_slots.ptr, true, d_score_cow.ptr, d_sel_ids_cow.ptr, d_sel_cnt_cow.ptr,
                 d_out_cow.ptr, d_out_cow_g.ptr, d_q8_cow.ptr);
    CK(cudaStreamSynchronize(st));

    // 5. Bit-exact tail KV store & indexer pool/ring parity against contiguous slices!
    for (int s = 0; s < n_slots; ++s) {
        const int plen = slot_pfx[(size_t) s];
        const int pblks = plen / idx_block;
        const int tail_end = slot_tail[(size_t) s] + slot_win[(size_t) s];
        const SlotPools& rp = ref_pools[(size_t) s];
        const SlotPools& cp = cow_tail_pools[(size_t) s];
        auto check_slice = [&](const auto& ref_v, size_t ref_off, const auto& cow_v, size_t n_elem, const char* what) {
            if (ref_off + n_elem > ref_v.size() || n_elem > cow_v.size() ||
                std::memcmp(ref_v.data() + ref_off, cow_v.data(), n_elem * sizeof(ref_v[0])) != 0) {
                std::fprintf(stderr, "FAIL: CoW %s store mismatch in %s kv=%s slot=%d (plen=%d tail_end=%d)\n",
                             what, label, kv_mode_name(kv_mode), s, plen, tail_end);
                std::exit(1);
            }
        };
        if (kv_mode == kQsaSegFp16) {
            check_slice(rp.k_f16.download(rp.k_f16.count), (size_t) plen * kv_dim,
                        cp.k_f16.download(cp.k_f16.count), (size_t) tail_end * kv_dim, "k_f16");
            check_slice(rp.v_f16.download(rp.v_f16.count), (size_t) plen * kv_dim,
                        cp.v_f16.download(cp.v_f16.count), (size_t) tail_end * kv_dim, "v_f16");
        } else if (kv_mode == kQsaSegQ8_0) {
            check_slice(rp.k_q8.download(rp.k_q8.count), (size_t) plen * kv_dim,
                        cp.k_q8.download(cp.k_q8.count), (size_t) tail_end * kv_dim, "k_q8");
            check_slice(rp.v_q8.download(rp.v_q8.count), (size_t) plen * kv_dim,
                        cp.v_q8.download(cp.v_q8.count), (size_t) tail_end * kv_dim, "v_q8");
            check_slice(rp.k_sc.download(rp.k_sc.count), (size_t) plen * nb_kv,
                        cp.k_sc.download(cp.k_sc.count), (size_t) tail_end * nb_kv, "k_sc");
            check_slice(rp.v_sc.download(rp.v_sc.count), (size_t) plen * nb_kv,
                        cp.v_sc.download(cp.v_sc.count), (size_t) tail_end * nb_kv, "v_sc");
        } else if (kv_mode == kQsaSegNvfp4) {
            check_slice(rp.k_nv4.download(rp.k_nv4.count), (size_t) plen * nv4_row_b,
                        cp.k_nv4.download(cp.k_nv4.count), (size_t) tail_end * nv4_row_b, "k_nv4");
            check_slice(rp.v_nv4.download(rp.v_nv4.count), (size_t) plen * nv4_row_b,
                        cp.v_nv4.download(cp.v_nv4.count), (size_t) tail_end * nv4_row_b, "v_nv4");
        }
        if (sparse_case) {
            check_slice(rp.idx_pool.download(rp.idx_pool.count), (size_t) pblks * idx_dim,
                        cp.idx_pool.download(cp.idx_pool.count), (size_t) tail_blks_caps[(size_t) s] * idx_dim,
                        "idx_pool");
            check_slice(rp.idx_raw_ring.download(rp.idx_raw_ring.count), 0,
                        cp.idx_raw_ring.download(cp.idx_raw_ring.count), cp.idx_raw_ring.count, "idx_raw_ring");
        }
    }

    // 6. Bit-exact QSA score & top-K parity.
    if (sparse_case) {
        const auto sc_ref = d_score_ref.download(d_score_ref.count);
        const auto sc_cow = d_score_cow.download(d_score_cow.count);
        if (std::memcmp(sc_ref.data(), sc_cow.data(), sc_ref.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: CoW q4_qsa_score_seg not bit-exact in %s kv=%s\n",
                         label, kv_mode_name(kv_mode));
            std::exit(1);
        }
        const auto cnt_ref = d_sel_cnt_ref.download((size_t) n_rows);
        const auto cnt_cow = d_sel_cnt_cow.download((size_t) n_rows);
        const auto ids_ref = d_sel_ids_ref.download((size_t) n_rows * sel_cap);
        const auto ids_cow = d_sel_ids_cow.download((size_t) n_rows * sel_cap);
        for (int r = 0; r < n_rows; ++r) {
            if (cnt_ref[(size_t) r] != cnt_cow[(size_t) r]) {
                std::fprintf(stderr, "FAIL: CoW sel_count mismatch row %d in %s: ref=%d cow=%d\n",
                             r, label, cnt_ref[(size_t) r], cnt_cow[(size_t) r]);
                std::exit(1);
            }
            for (int j = 0; j < cnt_ref[(size_t) r]; ++j) {
                if (ids_ref[(size_t) r * sel_cap + j] != ids_cow[(size_t) r * sel_cap + j]) {
                    std::fprintf(stderr, "FAIL: CoW sel_ids mismatch row %d idx %d in %s: ref=%d cow=%d\n",
                                 r, j, label, ids_ref[(size_t) r * sel_cap + j], ids_cow[(size_t) r * sel_cap + j]);
                    std::exit(1);
                }
            }
        }
    }

    // 7. Attention parity (<= 1e-5 max abs diff; unfused, gated, and Q8_1).
    const auto out_ref = d_out_ref.download(d_out_ref.count);
    const auto out_cow = d_out_cow.download(d_out_cow.count);
    const auto out_ref_g = d_out_ref_g.download(d_out_ref_g.count);
    const auto out_cow_g = d_out_cow_g.download(d_out_cow_g.count);
    const auto q8_ref = d_q8_ref.download(q8_bytes);
    const auto q8_cow = d_q8_cow.download(q8_bytes);
    const float diff_raw = max_abs_diff(out_ref, out_cow);
    const float diff_gated = max_abs_diff(out_ref_g, out_cow_g);
    if (diff_raw > 1e-5f || diff_gated > 1e-5f ||
        (diff_gated == 0.0f && std::memcmp(q8_ref.data(), q8_cow.data(), q8_bytes) != 0)) {
        std::fprintf(stderr, "FAIL: CoW attend parity in %s kv=%s tc=%d diff_raw=%.3e diff_gated=%.3e\n",
                     label, kv_mode_name(kv_mode), (int) use_tc, diff_raw, diff_gated);
        std::exit(1);
    }

    // 8. CUDA Graph capture + Replay 1 (identical at) + Replay 2 (+1 advance without re-capture).
    if (test_graph) {
        DevBuf<float> d_out_g((size_t) n_rows * n_head * hd);
        DevBuf<uint8_t> d_q8_g(q8_bytes);
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t exec = nullptr;

        CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
        run_pipeline(d_cow_slots.ptr, true, d_score_cow.ptr, d_sel_ids_cow.ptr, d_sel_cnt_cow.ptr,
                     nullptr, d_out_g.ptr, d_q8_g.ptr);
        CK(cudaStreamEndCapture(st, &graph));
        CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

        // Replay 1: identical positions -> BIT-EXACT with eager CoW.
        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        const auto og1 = d_out_g.download(d_out_g.count);
        const auto q8_g1 = d_q8_g.download(q8_bytes);
        if (std::memcmp(out_cow_g.data(), og1.data(), og1.size() * sizeof(float)) != 0 ||
            std::memcmp(q8_cow.data(), q8_g1.data(), q8_bytes) != 0) {
            std::fprintf(stderr, "FAIL: CoW CUDA Graph replay 1 != eager in %s kv=%s tc=%d\n",
                         label, kv_mode_name(kv_mode), (int) use_tc);
            std::exit(1);
        }

        // Replay 2: advance `at` by +1 without re-capturing graph!
        for (int r = 0; r < n_rows; ++r) {
            h_at[(size_t) (2 * r)] += 1;
            h_at[(size_t) (2 * r + 1)] += 1;
        }
        d_at.upload(h_at);
        CK(cudaMemsetAsync(d_score_ref.ptr, 0, d_score_ref.count * sizeof(float), st));
        CK(cudaMemsetAsync(d_score_cow.ptr, 0, d_score_cow.count * sizeof(float), st));
        run_pipeline(d_ref_slots.ptr, false, d_score_ref.ptr, d_sel_ids_ref.ptr, d_sel_cnt_ref.ptr,
                     nullptr, d_out_ref_g.ptr, d_q8_ref.ptr);
        run_pipeline(d_cow_slots.ptr, true, d_score_cow.ptr, d_sel_ids_cow.ptr, d_sel_cnt_cow.ptr,
                     nullptr, d_out_cow_g.ptr, d_q8_cow.ptr);
        CK(cudaStreamSynchronize(st));
        const auto ore2 = d_out_ref_g.download(d_out_ref_g.count);
        const auto oce2 = d_out_cow_g.download(d_out_cow_g.count);
        const auto q8_e2 = d_q8_cow.download(q8_bytes);
        if (max_abs_diff(ore2, oce2) > 1e-5f) {
            std::fprintf(stderr, "FAIL: CoW eager +1 != contiguous ref in %s kv=%s tc=%d diff=%.3e\n",
                         label, kv_mode_name(kv_mode), (int) use_tc, max_abs_diff(ore2, oce2));
            std::exit(1);
        }

        CK(cudaGraphLaunch(exec, st));
        CK(cudaStreamSynchronize(st));
        const auto og2 = d_out_g.download(d_out_g.count);
        const auto q8_g2 = d_q8_g.download(q8_bytes);
        if (std::memcmp(oce2.data(), og2.data(), og2.size() * sizeof(float)) != 0 ||
            std::memcmp(q8_e2.data(), q8_g2.data(), q8_bytes) != 0) {
            std::fprintf(stderr, "FAIL: CoW CUDA Graph replay 2 (+1) != eager in %s kv=%s tc=%d\n",
                         label, kv_mode_name(kv_mode), (int) use_tc);
            std::exit(1);
        }
        CK(cudaGraphExecDestroy(exec));
        CK(cudaGraphDestroy(graph));
    }

    // 9. Verify shared prefix stayed 100% immutable!
    if (shared_pfx_len > 0) {
        assert_pool_unchanged(shared_pfx, pfx_snap, kv_mode, sparse_case, label);
    }

    std::printf("  PASS CoW-2seg %-12s kv=%-5s slots=%d rows=%2d sparse=%d tc=%d graph=%d  raw=%.2e gated=%.2e\n",
                label, kv_mode_name(kv_mode), n_slots, n_rows, (int) sparse_case, (int) use_tc, (int) test_graph,
                diff_raw, diff_gated);
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    q4_qsa_v3_override(-1);
#endif
}

void run_cow_prefix_guard_test(cudaStream_t st) {
    const int n_kv = 2, hd = 256, kv_dim = n_kv * hd;
    const int idx_dim = 128, idx_block = 4;
    const int pfx_len = 64, pfx_blocks = pfx_len / idx_block;
    const int tail_cap = 16, tail_blks = tail_cap / idx_block;

    for (int kv_mode : {kQsaSegFp16, kQsaSegQ8_0, kQsaSegNvfp4}) {
        SlotPools pfx;
        alloc_slot_pool(pfx, kv_mode, pfx_len, n_kv, hd, true, idx_dim, pfx_blocks);
        auto fill_byte = [](auto& buf, int val) {
            if (buf.ptr && buf.count) CK(cudaMemset(buf.ptr, val, buf.count * sizeof(buf.ptr[0])));
        };
        auto fill_pool_byte = [&](SlotPools& p, int val) {
            fill_byte(p.k_f16, val); fill_byte(p.v_f16, val);
            fill_byte(p.k_q8, val);  fill_byte(p.v_q8, val);
            fill_byte(p.k_sc, val);  fill_byte(p.v_sc, val);
            fill_byte(p.k_nv4, val); fill_byte(p.v_nv4, val);
            fill_byte(p.idx_pool, val); fill_byte(p.idx_raw_ring, val);
        };
        fill_pool_byte(pfx, 0x5A);
        const PoolSnapshot pfx_snap = snap_pool(pfx, kv_mode, true);

        // Slot 0: valid suffix pos=67 (completes tail block 0); Slot 1: invalid pos=63 (<pfx_len, block boundary);
        // Slot 2: invalid pos=62 (<pfx_len, mid-block).
        std::vector<SlotPools> tails(3);
        std::vector<QsaSegSlot> h_slots(3);
        for (int s = 0; s < 3; ++s) {
            alloc_slot_pool(tails[(size_t) s], kv_mode, tail_cap, n_kv, hd, true, idx_dim, tail_blks);
            fill_pool_byte(tails[(size_t) s], 0xA5);
            bind_seg_slot(h_slots[(size_t) s], tails[(size_t) s], &pfx, kv_mode, pfx_len, pfx_blocks);
        }
        const PoolSnapshot guard1_snap = snap_pool(tails[1], kv_mode, true);
        const PoolSnapshot guard2_snap = snap_pool(tails[2], kv_mode, true);
        const auto ring1_snap = tails[1].idx_raw_ring.download(tails[1].idx_raw_ring.count);
        const auto ring2_snap = tails[2].idx_raw_ring.download(tails[2].idx_raw_ring.count);

        DevBuf<QsaSegSlot> d_slots(3);
        d_slots.upload(h_slots);
        DevBuf<float> d_k, d_v, d_idx_kraw, d_idx_knorm;
        d_k.upload(std::vector<float>((size_t) 3 * kv_dim, 0.75f));
        d_v.upload(std::vector<float>((size_t) 3 * kv_dim, -0.5f));
        d_idx_kraw.upload(std::vector<float>((size_t) 3 * idx_dim, 0.25f));
        d_idx_knorm.upload(std::vector<float>((size_t) idx_dim, 1.0f));
        DevBuf<long long> d_at;
        d_at.upload(std::vector<long long>{67, 67, 63, 63, 62, 62});
        QsaSegRowMap row_map{};
        row_map.slot[0] = 0; row_map.slot[1] = 1; row_map.slot[2] = 2;

        q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, d_slots.ptr, row_map, d_at.ptr,
                              idx_dim, idx_block, 64, 0.99f, 1, 3, 1e-6f, st);
        q4_kv_store_seg(d_k.ptr, d_v.ptr, d_slots.ptr, row_map, d_at.ptr, kv_mode, n_kv, hd, 0, 3, st);
        CK(cudaStreamSynchronize(st));

        assert_pool_unchanged(pfx, pfx_snap, kv_mode, true, "guard-pfx");
        assert_pool_unchanged(tails[1], guard1_snap, kv_mode, true, "guard-slot1-blk-end");
        assert_pool_unchanged(tails[2], guard2_snap, kv_mode, true, "guard-slot2-mid-blk");
        const auto ring1_cur = tails[1].idx_raw_ring.download(tails[1].idx_raw_ring.count);
        const auto ring2_cur = tails[2].idx_raw_ring.download(tails[2].idx_raw_ring.count);
        if (std::memcmp(ring1_snap.data(), ring1_cur.data(), ring1_snap.size() * sizeof(float)) != 0 ||
            std::memcmp(ring2_snap.data(), ring2_cur.data(), ring2_snap.size() * sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL: CoW guard mutated idx_raw_ring for pos < pfx_len (kv=%s)\n",
                         kv_mode_name(kv_mode));
            std::exit(1);
        }
        // Verify valid slot 0 (pos=67 -> lpos=3, lb=0) actually wrote non-sentinel data into tail block 0.
        const auto slot0_pool = tails[0].idx_pool.download((size_t) idx_dim);
        uint32_t sent_bits = 0xA5A5A5A5u;
        bool wrote_blk0 = false;
        for (float v : slot0_pool) {
            uint32_t b = 0;
            std::memcpy(&b, &v, 4);
            if (b != sent_bits) { wrote_blk0 = true; break; }
        }
        if (!wrote_blk0) {
            std::fprintf(stderr, "FAIL: CoW guard erroneously blocked valid slot 0 tail block 0 write (kv=%s)\n",
                         kv_mode_name(kv_mode));
            std::exit(1);
        }
    }
    std::printf("  PASS CoW-2seg prefix-write guard (pos < pfx_len blocked cleanly for fp16/q8_0/nvfp4)\n");
}

void run_cow_2seg_bench(cudaStream_t st) {
    // 2-segment CoW Latency Microbenchmark: exact Qwen4-35B-A3B shape (n_head=16, n_kv=2, hd=256, G=8)
    // C=8 slots, n_rows=8 (1 tok/slot) & 16 (2 tok/slot MTP=2), q8_0 & nvfp4,
    // Dense (pos=2048, pfx=1536, tail=512) and Sparse QSA (pos=8704, pfx=8192, tail=512, idx_block=4, top_blocks=512).
    const int n_slots = 8;
    const int n_head = 16, n_kv = 2, hd = 256;
    const int kv_dim = n_kv * hd;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 512;
    const float scale = 1.0f / std::sqrt((float) hd);
    const int warmup_iters = 20, timed_iters = 200;

    struct BenchCase {
        const char* name;
        bool sparse;
        int total_pos;
        int pfx_len;
    };
    const BenchCase cases[] = {
        {"dense-2k",   false, 2048, 1536},
        {"qsa-8k+512", true,  8704, 8192},
    };

    std::printf("\n=== 2-Segment CoW Microbenchmark (C=%d, n_head=%d, n_kv=%d, hd=%d, %d warmup + %d iters) ===\n",
                n_slots, n_head, n_kv, hd, warmup_iters, timed_iters);
    std::printf("  %-10s %-5s rows tc | contig_us  cow2seg_us (overhead_pct) | cow_iso_us (iso_ovh_pct)\n",
                "case", "kv");

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CK(cudaEventCreate(&ev_start));
    CK(cudaEventCreate(&ev_stop));

    std::mt19937 rng(9901u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    for (const BenchCase& bc : cases) {
        const int tail_len = bc.total_pos - bc.pfx_len;
        const int pfx_blocks = bc.pfx_len / idx_block;
        const int total_blocks = (bc.total_pos + idx_block - 1) / idx_block;
        const int tail_blocks = (tail_len + idx_block - 1) / idx_block;
        const int sel_cap = top_blocks * idx_block + idx_block;
        const int max_kv_cells = bc.sparse ? sel_cap : bc.total_pos;

        for (int kv_mode : {kQsaSegQ8_0, kQsaSegNvfp4}) {
            // Allocate shared prefix, 8 isolated prefixes (same footprint as contiguous), 8 contiguous pools, 8 tails.
            SlotPools shared_pfx;
            alloc_slot_pool(shared_pfx, kv_mode, bc.pfx_len, n_kv, hd, bc.sparse, idx_dim, pfx_blocks);
            {
                std::vector<float> hk((size_t) bc.pfx_len * kv_dim), hv((size_t) bc.pfx_len * kv_dim);
                for (float& x : hk) x = dist(rng);
                for (float& x : hv) x = dist(rng);
                DevBuf<float> dk, dv;
                dk.upload(hk); dv.upload(hv);
                fill_pool_rows(shared_pfx, kv_mode, dk.ptr, dv.ptr, 0, bc.pfx_len, n_kv, hd, st);
                if (bc.sparse) {
                    std::vector<float> hp((size_t) pfx_blocks * idx_dim);
                    for (float& x : hp) x = dist(rng);
                    shared_pfx.idx_pool.upload(hp);
                }
                CK(cudaStreamSynchronize(st));
            }

            std::vector<SlotPools> contig_pools((size_t) n_slots);
            std::vector<SlotPools> iso_pfx_pools((size_t) n_slots);
            std::vector<SlotPools> tail_pools((size_t) n_slots);
            std::vector<QsaSegSlot> h_contig((size_t) n_slots);
            std::vector<QsaSegSlot> h_shared((size_t) n_slots);
            std::vector<QsaSegSlot> h_iso((size_t) n_slots);

            for (int s = 0; s < n_slots; ++s) {
                alloc_slot_pool(contig_pools[(size_t) s], kv_mode, bc.total_pos, n_kv, hd, bc.sparse, idx_dim, total_blocks);
                alloc_slot_pool(iso_pfx_pools[(size_t) s], kv_mode, bc.pfx_len, n_kv, hd, bc.sparse, idx_dim, pfx_blocks);
                alloc_slot_pool(tail_pools[(size_t) s], kv_mode, tail_len, n_kv, hd, bc.sparse, idx_dim, tail_blocks);

                copy_pool_rows_d2d(contig_pools[(size_t) s], 0, shared_pfx, 0, bc.pfx_len, kv_mode, n_kv, hd, st);
                copy_pool_rows_d2d(iso_pfx_pools[(size_t) s], 0, shared_pfx, 0, bc.pfx_len, kv_mode, n_kv, hd, st);
                {
                    std::vector<float> hk((size_t) tail_len * kv_dim), hv((size_t) tail_len * kv_dim);
                    for (float& x : hk) x = dist(rng);
                    for (float& x : hv) x = dist(rng);
                    DevBuf<float> dk, dv;
                    dk.upload(hk); dv.upload(hv);
                    fill_pool_rows(contig_pools[(size_t) s], kv_mode, dk.ptr, dv.ptr, bc.pfx_len, tail_len, n_kv, hd, st);
                    fill_pool_rows(tail_pools[(size_t) s], kv_mode, dk.ptr, dv.ptr, 0, tail_len, n_kv, hd, st);
                    CK(cudaStreamSynchronize(st));
                }
                if (bc.sparse) {
                    CK(cudaMemcpyAsync(contig_pools[(size_t) s].idx_pool.ptr, shared_pfx.idx_pool.ptr,
                                       (size_t) pfx_blocks * idx_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(iso_pfx_pools[(size_t) s].idx_pool.ptr, shared_pfx.idx_pool.ptr,
                                       (size_t) pfx_blocks * idx_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
                    std::vector<float> htp((size_t) tail_blocks * idx_dim);
                    for (float& x : htp) x = dist(rng);
                    DevBuf<float> dtp;
                    dtp.upload(htp);
                    CK(cudaMemcpyAsync(contig_pools[(size_t) s].idx_pool.ptr + (size_t) pfx_blocks * idx_dim,
                                       dtp.ptr, (size_t) tail_blocks * idx_dim * sizeof(float),
                                       cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(tail_pools[(size_t) s].idx_pool.ptr, dtp.ptr,
                                       (size_t) tail_blocks * idx_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
                    CK(cudaStreamSynchronize(st));
                }
                CK(cudaStreamSynchronize(st));

                bind_seg_slot(h_contig[(size_t) s], contig_pools[(size_t) s], nullptr, kv_mode, 0, 0);
                bind_seg_slot(h_shared[(size_t) s], tail_pools[(size_t) s], &shared_pfx, kv_mode, bc.pfx_len, pfx_blocks);
                bind_seg_slot(h_iso[(size_t) s], tail_pools[(size_t) s], &iso_pfx_pools[(size_t) s],
                              kv_mode, bc.pfx_len, pfx_blocks);
            }

            DevBuf<QsaSegSlot> d_contig((size_t) n_slots), d_shared((size_t) n_slots), d_iso((size_t) n_slots);
            d_contig.upload(h_contig); d_shared.upload(h_shared); d_iso.upload(h_iso);

            for (int n_rows : {8, 16}) {
                const int tok_per_slot = n_rows / n_slots;
                QsaSegRowMap row_map{};
                std::vector<long long> h_at((size_t) 2 * n_rows);
                for (int s = 0; s < n_slots; ++s) {
                    for (int w = 0; w < tok_per_slot; ++w) {
                        const int r = s * tok_per_slot + w;
                        const long long pos = (long long) bc.total_pos - tok_per_slot + w;
                        row_map.slot[r] = (uint8_t) s;
                        h_at[(size_t) (2 * r)] = pos;
                        h_at[(size_t) (2 * r + 1)] = pos;
                    }
                }
                DevBuf<long long> d_at;
                d_at.upload(h_at);

                std::vector<float> h_q((size_t) n_rows * n_head * hd);
                std::vector<float> h_qg((size_t) n_rows * n_head * 2 * hd);
                std::vector<float> h_idx_q((size_t) n_rows * idx_heads * idx_dim);
                for (float& x : h_q) x = dist(rng);
                for (float& x : h_qg) x = dist(rng);
                for (float& x : h_idx_q) x = dist(rng);
                DevBuf<float> d_q, d_qg, d_idx_q;
                d_q.upload(h_q); d_qg.upload(h_qg); d_idx_q.upload(h_idx_q);

                const size_t part_floats = std::max<size_t>(
                    (size_t) n_rows * (size_t) total_blocks,
                    (size_t) n_rows * (size_t) n_head * (size_t) ((max_kv_cells + 63) / 64) * (size_t) (hd + 2));
                DevBuf<float> d_scratch(part_floats);
                DevBuf<int32_t> d_sel_ids((size_t) n_rows * sel_cap);
                DevBuf<int32_t> d_sel_cnt((size_t) n_rows);
                DevBuf<float> d_out_c((size_t) n_rows * n_head * hd);
                DevBuf<float> d_out_s((size_t) n_rows * n_head * hd);
                DevBuf<float> d_out_i((size_t) n_rows * n_head * hd);
                const size_t q8_bytes = (size_t) n_rows * ((size_t) n_head * hd / 32) * 36;
                DevBuf<uint8_t> d_q8(q8_bytes);

                if (bc.sparse) {
                    q4_qsa_score_seg(d_idx_q.ptr, d_shared.ptr, row_map, d_at.ptr, d_scratch.ptr,
                                     total_blocks, total_blocks, top_blocks, idx_heads, idx_dim, idx_block, n_rows, st);
                    q4_qsa_topk_seg(d_scratch.ptr, total_blocks, d_sel_ids.ptr, sel_cap, d_sel_cnt.ptr,
                                    top_blocks, idx_block, d_at.ptr, n_rows, st);
                    CK(cudaStreamSynchronize(st));
                }

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
                for (bool use_tc : {true, false}) {
                    q4_qsa_v3_override(use_tc ? 1 : 2);
#else
                for (bool use_tc : {false}) {
#endif
                    auto run_one = [&](const QsaSegSlot* slots_ptr, float* out_ptr, bool any_cow) {
                        const bool ok = q4_seg_attend(
                            d_q.ptr, slots_ptr, row_map, d_at.ptr,
                            bc.sparse ? d_sel_ids.ptr : nullptr, sel_cap,
                            bc.sparse ? d_sel_cnt.ptr : nullptr,
                            out_ptr, d_scratch.ptr, part_floats,
                            kv_mode, bc.sparse, max_kv_cells, hd, n_head, n_kv, 0, n_rows, scale, st,
                            d_qg.ptr, d_q8.ptr, nullptr, any_cow);
                        if (!ok) {
                            std::fprintf(stderr, "FAIL: bench q4_seg_attend returned false\n");
                            std::exit(1);
                        }
                    };

                    // Sanity-check parity before timing!
                    run_one(d_contig.ptr, d_out_c.ptr, false);
                    run_one(d_shared.ptr, d_out_s.ptr, true);
                    run_one(d_iso.ptr, d_out_i.ptr, true);
                    CK(cudaStreamSynchronize(st));
                    const auto oc = d_out_c.download(d_out_c.count);
                    const auto os = d_out_s.download(d_out_s.count);
                    const auto oi = d_out_i.download(d_out_i.count);
                    if (max_abs_diff(oc, os) > 1e-5f || max_abs_diff(oc, oi) > 1e-5f) {
                        std::fprintf(stderr, "FAIL: bench parity mismatch case=%s kv=%s rows=%d tc=%d\n",
                                     bc.name, kv_mode_name(kv_mode), n_rows, (int) use_tc);
                        std::exit(1);
                    }

                    auto time_us = [&](const QsaSegSlot* slots_ptr, float* out_ptr, bool any_cow) -> double {
                        for (int it = 0; it < warmup_iters; ++it) run_one(slots_ptr, out_ptr, any_cow);
                        CK(cudaStreamSynchronize(st));
                        CK(cudaEventRecord(ev_start, st));
                        for (int it = 0; it < timed_iters; ++it) run_one(slots_ptr, out_ptr, any_cow);
                        CK(cudaEventRecord(ev_stop, st));
                        CK(cudaEventSynchronize(ev_stop));
                        float ms = 0.0f;
                        CK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
                        return (double) ms * 1000.0 / (double) timed_iters;
                    };

                    const double contig_us = time_us(d_contig.ptr, d_out_c.ptr, false);
                    const double shared_us = time_us(d_shared.ptr, d_out_s.ptr, true);
                    const double iso_us    = time_us(d_iso.ptr, d_out_i.ptr, true);
                    const double shared_ovh = (shared_us - contig_us) / contig_us * 100.0;
                    const double iso_ovh    = (iso_us - contig_us) / contig_us * 100.0;

                    std::printf("  %-10s %-5s %4d  %d | %9.2f  %10.2f (%+11.2f%%) | %10.2f (%+10.2f%%)\n",
                                bc.name, kv_mode_name(kv_mode), n_rows, (int) use_tc,
                                contig_us, shared_us, shared_ovh, iso_us, iso_ovh);
                }
            }
        }
    }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    q4_qsa_v3_override(-1);
#endif
    CK(cudaEventDestroy(ev_start));
    CK(cudaEventDestroy(ev_stop));
}

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(STRATA_POLY_HAS_KV_COW)
void run_cow_v3_prefill_tests(cudaStream_t st) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 8) {
        std::printf("  SKIP CoW-2seg V3 prefill tests (requires sm_80+, got sm_%d%d)\n", prop.major, prop.minor);
        return;
    }

    struct ScopedV3Guards {
        ScopedV3Guards() {
            q4_qsa_v3_override(1);
            // Force union mode ON to verify 2-seg CoW safely bypasses union_tiles.
            q4_qsa_union_override(1);
        }
        ~ScopedV3Guards() {
            q4_qsa_union_override(-1);
            q4_qsa_v3_override(-1);
        }
    } v3_guards;

    const int hd = 256;
    const float scale = 1.0f / std::sqrt((float) hd);
    std::mt19937 rng(42420u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    struct V3Case {
        int n_head;
        int n_kv;
        int n_rows;
        int pfx_len;
        int tail_len;
        int sel_cap;
    };
    const V3Case cases[] = {
        {16, 2,  32, 512, 512, 320},
        {16, 2, 128, 512, 512, 320},
        {16, 2, 512, 512, 512, 320},
        {32, 2,  32, 256, 256, 192},  // G == 16 template path
    };

    std::printf("\n--- 2-Segment KV CoW q4_qsa_attend_v3 Prefill Parity ---\n");
    for (int kv_mode : {kQsaSegQ8_0, kQsaSegNvfp4}) {
        for (const V3Case& tc : cases) {
            const int total_len = tc.pfx_len + tc.tail_len;
            const int kv_dim = tc.n_kv * hd;

            SlotPools contig, pfx_pool, tail_pool;
            alloc_slot_pool(contig, kv_mode, total_len, tc.n_kv, hd, false, 0, 0);
            alloc_slot_pool(pfx_pool, kv_mode, tc.pfx_len, tc.n_kv, hd, false, 0, 0);
            alloc_slot_pool(tail_pool, kv_mode, tc.tail_len, tc.n_kv, hd, false, 0, 0);

            {
                std::vector<float> hk((size_t) total_len * kv_dim), hv((size_t) total_len * kv_dim);
                for (float& x : hk) x = dist(rng);
                for (float& x : hv) x = dist(rng);
                DevBuf<float> dk, dv;
                dk.upload(hk);
                dv.upload(hv);
                fill_pool_rows(contig, kv_mode, dk.ptr, dv.ptr, 0, total_len, tc.n_kv, hd, st);
                copy_pool_rows_d2d(pfx_pool, 0, contig, 0, tc.pfx_len, kv_mode, tc.n_kv, hd, st);
                copy_pool_rows_d2d(tail_pool, 0, contig, tc.pfx_len, tc.tail_len, kv_mode, tc.n_kv, hd, st);
                CK(cudaStreamSynchronize(st));
            }
            const PoolSnapshot pfx_snap = snap_pool(pfx_pool, kv_mode, false);

            std::vector<float> h_q((size_t) tc.n_rows * tc.n_head * hd);
            std::vector<float> h_qg((size_t) tc.n_rows * tc.n_head * 2 * hd);
            for (float& x : h_q) x = dist(rng);
            for (float& x : h_qg) x = dist(rng);
            DevBuf<float> d_q, d_qg;
            d_q.upload(h_q);
            d_qg.upload(h_qg);

            // Build diverse sel_ids crossing [0, pfx_len) and [pfx_len, total_len), including prefix-only,
            // suffix-only, exact boundary (pfx_len-1, pfx_len), and non-multiple-of-16 counts.
            std::vector<int32_t> h_sel_ids((size_t) tc.n_rows * tc.sel_cap, -1);
            std::vector<int32_t> h_sel_cnt((size_t) tc.n_rows, 0);
            for (int r = 0; r < tc.n_rows; ++r) {
                const int cnt = 37 + ((r * 29) % (tc.sel_cap - 37 + 1));
                h_sel_cnt[(size_t) r] = cnt;
                int32_t* dst = h_sel_ids.data() + (size_t) r * tc.sel_cap;
                if (r == 0) {
                    // Prefix-only row (touches pfx_len - 1).
                    for (int j = 0; j < cnt; ++j) dst[j] = (j == 0) ? (tc.pfx_len - 1) : ((j * 7) % tc.pfx_len);
                } else if (r == 1) {
                    // Suffix-only row (touches pfx_len).
                    for (int j = 0; j < cnt; ++j)
                        dst[j] = tc.pfx_len + ((j == 0) ? 0 : ((j * 5) % tc.tail_len));
                } else {
                    const int n_pfx = std::max(1, (cnt * (1 + (r % 3))) / 4);
                    for (int j = 0; j < n_pfx; ++j) {
                        dst[j] = (j == n_pfx - 1) ? (tc.pfx_len - 1) : ((r * 13 + j * 3) % tc.pfx_len);
                    }
                    for (int j = n_pfx; j < cnt; ++j) {
                        dst[j] = tc.pfx_len + ((j == n_pfx) ? 0 : ((r * 11 + j * 5) % tc.tail_len));
                    }
                }
            }
            DevBuf<int32_t> d_sel_ids, d_sel_cnt;
            d_sel_ids.upload(h_sel_ids);
            d_sel_cnt.upload(h_sel_cnt);

            // Large part_buf so union_tiles would activate if not cleanly bypassed by has_pfx!
            const size_t part_floats = 1024u * 1024u;
            DevBuf<float> d_part(part_floats);
            const size_t out_n = (size_t) tc.n_rows * tc.n_head * hd;
            const size_t q8_bytes = (size_t) tc.n_rows * ((size_t) tc.n_head * hd / 32) * 36;
            DevBuf<float> d_out_ref(out_n), d_out_cow(out_n);
            DevBuf<float> d_out_ref_g(out_n), d_out_cow_g(out_n);
            DevBuf<uint8_t> d_q8_ref(q8_bytes), d_q8_cow(q8_bytes), d_q8_only(q8_bytes);

            QsaKv2Seg pfx{};
            pfx.pfx_len = tc.pfx_len;
            Kvq8 kq_ref{}, vq_ref{}, kq_tail{}, vq_tail{};
            const uint8_t* k4_ref = nullptr;
            const uint8_t* v4_ref = nullptr;
            const uint8_t* k4_tail = nullptr;
            const uint8_t* v4_tail = nullptr;
            if (kv_mode == kQsaSegQ8_0) {
                kq_ref = {contig.k_q8.ptr, contig.k_sc.ptr, 0};
                vq_ref = {contig.v_q8.ptr, contig.v_sc.ptr, 0};
                kq_tail = {tail_pool.k_q8.ptr, tail_pool.k_sc.ptr, 0};
                vq_tail = {tail_pool.v_q8.ptr, tail_pool.v_sc.ptr, 0};
                pfx.k = {pfx_pool.k_q8.ptr, pfx_pool.k_sc.ptr};
                pfx.v = {pfx_pool.v_q8.ptr, pfx_pool.v_sc.ptr};
            } else {
                k4_ref = contig.k_nv4.ptr;
                v4_ref = contig.v_nv4.ptr;
                k4_tail = tail_pool.k_nv4.ptr;
                v4_tail = tail_pool.v_nv4.ptr;
                pfx.k_nvfp4 = pfx_pool.k_nv4.ptr;
                pfx.v_nvfp4 = pfx_pool.v_nv4.ptr;
            }

            // 1) Unfused: contiguous V3 (union OFF for deterministic prompt_attn_warp ref) vs 2-seg CoW V3 (union ON).
            q4_qsa_union_override(0);
            const bool ok_ref_u = q4_qsa_attend_v3(
                d_q.ptr, nullptr, nullptr, kq_ref, vq_ref, k4_ref, v4_ref,
                d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_out_ref.ptr, d_part.ptr, part_floats,
                hd, tc.n_head, tc.n_kv, tc.n_rows, scale, 0, st, nullptr, nullptr, total_len, nullptr);
            const bool ok_ref_g = q4_qsa_attend_v3(
                d_q.ptr, nullptr, nullptr, kq_ref, vq_ref, k4_ref, v4_ref,
                d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_out_ref_g.ptr, d_part.ptr, part_floats,
                hd, tc.n_head, tc.n_kv, tc.n_rows, scale, 0, st, d_qg.ptr, d_q8_ref.ptr, total_len, nullptr);

            q4_qsa_union_override(1);
            const bool ok_cow_u = q4_qsa_attend_v3(
                d_q.ptr, nullptr, nullptr, kq_tail, vq_tail, k4_tail, v4_tail,
                d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_out_cow.ptr, d_part.ptr, part_floats,
                hd, tc.n_head, tc.n_kv, tc.n_rows, scale, 0, st, nullptr, nullptr, total_len, &pfx);
            const bool ok_cow_g = q4_qsa_attend_v3(
                d_q.ptr, nullptr, nullptr, kq_tail, vq_tail, k4_tail, v4_tail,
                d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_out_cow_g.ptr, d_part.ptr, part_floats,
                hd, tc.n_head, tc.n_kv, tc.n_rows, scale, 0, st, d_qg.ptr, d_q8_cow.ptr, total_len, &pfx);
            const bool ok_cow_q8 = q4_qsa_attend_v3(
                d_q.ptr, nullptr, nullptr, kq_tail, vq_tail, k4_tail, v4_tail,
                d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, nullptr, d_part.ptr, part_floats,
                hd, tc.n_head, tc.n_kv, tc.n_rows, scale, 0, st, d_qg.ptr, d_q8_only.ptr, total_len, &pfx);
            CK(cudaStreamSynchronize(st));

            if (!ok_ref_u || !ok_ref_g || !ok_cow_u || !ok_cow_g || !ok_cow_q8) {
                std::fprintf(stderr, "FAIL: q4_qsa_attend_v3 2-seg returned false kv=%s G=%d rows=%d\n",
                             kv_mode_name(kv_mode), tc.n_head / tc.n_kv, tc.n_rows);
                std::exit(1);
            }

            const float diff_u = max_abs_diff(d_out_ref.download(out_n), d_out_cow.download(out_n));
            const float diff_g = max_abs_diff(d_out_ref_g.download(out_n), d_out_cow_g.download(out_n));
            const auto q8_ref = d_q8_ref.download(q8_bytes);
            const auto q8_cow = d_q8_cow.download(q8_bytes);
            const auto q8_only = d_q8_only.download(q8_bytes);
            const bool q8_eq = (std::memcmp(q8_ref.data(), q8_cow.data(), q8_bytes) == 0) &&
                               (std::memcmp(q8_ref.data(), q8_only.data(), q8_bytes) == 0);
            if (diff_u >= 1e-4f || diff_g >= 1e-4f || (diff_g == 0.0f && !q8_eq)) {
                std::fprintf(stderr,
                             "FAIL: q4_qsa_attend_v3 2-seg parity kv=%s G=%d rows=%d raw=%.3e gated=%.3e q8_eq=%d\n",
                             kv_mode_name(kv_mode), tc.n_head / tc.n_kv, tc.n_rows, diff_u, diff_g, (int) q8_eq);
                std::exit(1);
            }

            // 2) Verify q4_qsa_attend / q4_qsa_attend_nvfp4 wrapper dispatch into V3 2-seg on rows=32.
            if (tc.n_rows == 32 && tc.n_head == 16) {
                DevBuf<float> d_out_wrap(out_n);
                if (kv_mode == kQsaSegQ8_0) {
                    q4_qsa_attend(d_q.ptr, nullptr, nullptr, kq_tail, vq_tail,
                                  d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_out_wrap.ptr, d_part.ptr, part_floats,
                                  hd, tc.n_head, tc.n_kv, tc.n_rows, scale, 0, st, &pfx);
                } else {
                    q4_qsa_attend_nvfp4(d_q.ptr, k4_tail, v4_tail,
                                        d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_out_wrap.ptr, d_part.ptr, part_floats,
                                        hd, tc.n_head, tc.n_kv, tc.n_rows, scale, 0, st, &pfx);
                }
                CK(cudaStreamSynchronize(st));
                const float diff_w = max_abs_diff(d_out_ref.download(out_n), d_out_wrap.download(out_n));
                if (diff_w >= 1e-4f) {
                    std::fprintf(stderr, "FAIL: wrapper->V3 2-seg parity kv=%s diff=%.3e\n",
                                 kv_mode_name(kv_mode), diff_w);
                    std::exit(1);
                }
            }

            assert_pool_unchanged(pfx_pool, pfx_snap, kv_mode, false, "v3-prefill");
            std::printf("  PASS CoW-2seg V3 prefill kv=%-5s G=%2d rows=%3d  raw=%.2e gated=%.2e q8_exact=%d\n",
                        kv_mode_name(kv_mode), tc.n_head / tc.n_kv, tc.n_rows, diff_u, diff_g, (int) q8_eq);
        }
    }

    // Dense causal NVFP4 q4_fattn_nvfp4_v3 2-seg parity (aligned & TILE=16-straddling pfx_len, G=8 & G=16,
    // unfused + fused out/q8 + q8_out-only).
    struct DenseV3Case {
        int n_head;
        int n_kv;
        int n_rows;
        int pfx_len;
    };
    const DenseV3Case dense_cases[] = {
        {16, 2,  32, 128},
        {16, 2, 128, 135},  // unaligned pfx_len straddling TILE=16
        {32, 2,  32, 135},  // G == 16 + unaligned pfx_len straddling TILE=16
    };
    for (const DenseV3Case& dc : dense_cases) {
        const int n_head = dc.n_head, n_kv = dc.n_kv, n_rows = dc.n_rows, pfx_len = dc.pfx_len;
        const int kv_dim = n_kv * hd;
        const int tail_len = n_rows, total_len = pfx_len + tail_len;
        SlotPools contig, pfx_pool, tail_pool;
        alloc_slot_pool(contig, kQsaSegNvfp4, total_len, n_kv, hd, false, 0, 0);
        alloc_slot_pool(pfx_pool, kQsaSegNvfp4, pfx_len, n_kv, hd, false, 0, 0);
        alloc_slot_pool(tail_pool, kQsaSegNvfp4, tail_len, n_kv, hd, false, 0, 0);
        {
            std::vector<float> hk((size_t) total_len * kv_dim), hv((size_t) total_len * kv_dim);
            for (float& x : hk) x = dist(rng);
            for (float& x : hv) x = dist(rng);
            DevBuf<float> dk, dv;
            dk.upload(hk);
            dv.upload(hv);
            fill_pool_rows(contig, kQsaSegNvfp4, dk.ptr, dv.ptr, 0, total_len, n_kv, hd, st);
            copy_pool_rows_d2d(pfx_pool, 0, contig, 0, pfx_len, kQsaSegNvfp4, n_kv, hd, st);
            copy_pool_rows_d2d(tail_pool, 0, contig, pfx_len, tail_len, kQsaSegNvfp4, n_kv, hd, st);
            CK(cudaStreamSynchronize(st));
        }
        const PoolSnapshot pfx_snap = snap_pool(pfx_pool, kQsaSegNvfp4, false);
        std::vector<float> h_q((size_t) n_rows * n_head * hd), h_qg((size_t) n_rows * n_head * 2 * hd);
        for (float& x : h_q) x = dist(rng);
        for (float& x : h_qg) x = dist(rng);
        DevBuf<float> d_q, d_qg;
        d_q.upload(h_q);
        d_qg.upload(h_qg);
        const size_t out_n = (size_t) n_rows * n_head * hd;
        const size_t q8_bytes = (size_t) n_rows * ((size_t) n_head * hd / 32) * 36;
        DevBuf<float> d_ref(out_n), d_cow(out_n), d_ref_g(out_n), d_cow_g(out_n);
        DevBuf<uint8_t> d_q8_ref(q8_bytes), d_q8_cow(q8_bytes), d_q8_only(q8_bytes);

        QsaKv2Seg pfx{};
        pfx.k_nvfp4 = pfx_pool.k_nv4.ptr;
        pfx.v_nvfp4 = pfx_pool.v_nv4.ptr;
        pfx.pfx_len = pfx_len;

        const bool ok_ru = q4_fattn_nvfp4_v3(d_q.ptr, contig.k_nv4.ptr, contig.v_nv4.ptr, pfx_len, n_rows,
                                             d_ref.ptr, hd, n_head, n_kv, scale, st, nullptr, nullptr, nullptr);
        const bool ok_cu = q4_fattn_nvfp4_v3(d_q.ptr, tail_pool.k_nv4.ptr, tail_pool.v_nv4.ptr, pfx_len, n_rows,
                                             d_cow.ptr, hd, n_head, n_kv, scale, st, nullptr, nullptr, &pfx);
        const bool ok_rg = q4_fattn_nvfp4_v3(d_q.ptr, contig.k_nv4.ptr, contig.v_nv4.ptr, pfx_len, n_rows,
                                             d_ref_g.ptr, hd, n_head, n_kv, scale, st, d_qg.ptr, d_q8_ref.ptr, nullptr);
        const bool ok_cg = q4_fattn_nvfp4_v3(d_q.ptr, tail_pool.k_nv4.ptr, tail_pool.v_nv4.ptr, pfx_len, n_rows,
                                             d_cow_g.ptr, hd, n_head, n_kv, scale, st, d_qg.ptr, d_q8_cow.ptr, &pfx);
        const bool ok_cq = q4_fattn_nvfp4_v3(d_q.ptr, tail_pool.k_nv4.ptr, tail_pool.v_nv4.ptr, pfx_len, n_rows,
                                             nullptr, hd, n_head, n_kv, scale, st, d_qg.ptr, d_q8_only.ptr, &pfx);
        CK(cudaStreamSynchronize(st));
        if (!ok_ru || !ok_cu || !ok_rg || !ok_cg || !ok_cq) {
            std::fprintf(stderr, "FAIL: q4_fattn_nvfp4_v3 2-seg returned false G=%d rows=%d pfx=%d\n",
                         n_head / n_kv, n_rows, pfx_len);
            std::exit(1);
        }
        const float du = max_abs_diff(d_ref.download(out_n), d_cow.download(out_n));
        const float dg = max_abs_diff(d_ref_g.download(out_n), d_cow_g.download(out_n));
        const auto qr = d_q8_ref.download(q8_bytes);
        const auto qc = d_q8_cow.download(q8_bytes);
        const auto qo = d_q8_only.download(q8_bytes);
        const bool q8_eq = (std::memcmp(qr.data(), qc.data(), q8_bytes) == 0) &&
                           (std::memcmp(qr.data(), qo.data(), q8_bytes) == 0);
        if (du >= 1e-4f || dg >= 1e-4f || (dg == 0.0f && !q8_eq)) {
            std::fprintf(stderr,
                         "FAIL: q4_fattn_nvfp4_v3 2-seg parity G=%d rows=%d pfx=%d raw=%.3e gated=%.3e q8_eq=%d\n",
                         n_head / n_kv, n_rows, pfx_len, du, dg, (int) q8_eq);
            std::exit(1);
        }
        assert_pool_unchanged(pfx_pool, pfx_snap, kQsaSegNvfp4, false, "v3-dense");
        std::printf("  PASS CoW-2seg V3 dense nvfp4 G=%2d rows=%3d pfx=%3d  raw=%.2e gated=%.2e q8_exact=%d\n",
                    n_head / n_kv, n_rows, pfx_len, du, dg, (int) q8_eq);
    }

    // Fail-closed contract checks for q4_qsa_attend_v3 with active 2-seg CoW pfx.
    {
        const int n_head = 16, n_kv = 2, n_rows = 32, sel_cap = 64;
        SlotPools fp16_p, q8_p, nv4_p;
        alloc_slot_pool(fp16_p, kQsaSegFp16, 64, n_kv, hd, false, 0, 0);
        alloc_slot_pool(q8_p, kQsaSegQ8_0, 64, n_kv, hd, false, 0, 0);
        alloc_slot_pool(nv4_p, kQsaSegNvfp4, 64, n_kv, hd, false, 0, 0);
        DevBuf<float> d_q((size_t) n_rows * n_head * hd);
        DevBuf<float> d_out((size_t) n_rows * n_head * hd);
        DevBuf<float> d_part(65536);
        DevBuf<int32_t> d_ids((size_t) n_rows * sel_cap);
        DevBuf<int32_t> d_cnt(n_rows);

        QsaKv2Seg pfx_nv4{};
        pfx_nv4.k_nvfp4 = nv4_p.k_nv4.ptr;
        pfx_nv4.v_nvfp4 = nv4_p.v_nv4.ptr;
        pfx_nv4.pfx_len = 32;

        QsaKv2Seg pfx_q8{};
        pfx_q8.k = {q8_p.k_q8.ptr, q8_p.k_sc.ptr};
        pfx_q8.v = {q8_p.v_q8.ptr, q8_p.v_sc.ptr};
        pfx_q8.pfx_len = 32;

        QsaKv2Seg pfx_null{};
        pfx_null.pfx_len = 32;

        QsaKv2Seg pfx_null_k{};
        pfx_null_k.k_nvfp4 = nullptr;
        pfx_null_k.v_nvfp4 = nv4_p.v_nv4.ptr;
        pfx_null_k.pfx_len = 32;

        const Kvq8 kq_ok{q8_p.k_q8.ptr, q8_p.k_sc.ptr, 0};
        const Kvq8 vq_ok{q8_p.v_q8.ptr, q8_p.v_sc.ptr, 0};
        const Kvq8 kq_rs_mis{q8_p.k_q8.ptr, q8_p.k_sc.ptr, (size_t) n_kv * hd * 2};
        const Kvq8 vq_rs_mis{q8_p.v_q8.ptr, q8_p.v_sc.ptr, 0};
        const Kvq8 kq_rs_bad{q8_p.k_q8.ptr, q8_p.k_sc.ptr, (size_t) n_kv * hd + 64u};
        const Kvq8 vq_rs_bad{q8_p.v_q8.ptr, q8_p.v_sc.ptr, (size_t) n_kv * hd + 64u};

        const bool fp16_rej = !q4_qsa_attend_v3(
            d_q.ptr, fp16_p.k_f16.ptr, fp16_p.v_f16.ptr, Kvq8{}, Kvq8{}, nullptr, nullptr,
            d_ids.ptr, sel_cap, d_cnt.ptr, d_out.ptr, d_part.ptr, d_part.count,
            hd, n_head, n_kv, n_rows, scale, 0, st, nullptr, nullptr, 64, &pfx_nv4);
        const bool ring_rej = !q4_qsa_attend_v3(
            d_q.ptr, nullptr, nullptr, Kvq8{}, Kvq8{}, nv4_p.k_nv4.ptr, nv4_p.v_nv4.ptr,
            d_ids.ptr, sel_cap, d_cnt.ptr, d_out.ptr, d_part.ptr, d_part.count,
            hd, n_head, n_kv, n_rows, scale, /*ring=*/64, st, nullptr, nullptr, 64, &pfx_nv4);
        const bool rs_mis_rej = !q4_qsa_attend_v3(
            d_q.ptr, nullptr, nullptr, kq_rs_mis, vq_rs_mis, nullptr, nullptr,
            d_ids.ptr, sel_cap, d_cnt.ptr, d_out.ptr, d_part.ptr, d_part.count,
            hd, n_head, n_kv, n_rows, scale, 0, st, nullptr, nullptr, 64, &pfx_q8);
        const bool rs_bad_rej = !q4_qsa_attend_v3(
            d_q.ptr, nullptr, nullptr, kq_rs_bad, vq_rs_bad, nullptr, nullptr,
            d_ids.ptr, sel_cap, d_cnt.ptr, d_out.ptr, d_part.ptr, d_part.count,
            hd, n_head, n_kv, n_rows, scale, 0, st, nullptr, nullptr, 64, &pfx_q8);
        const bool small1_rej = !q4_qsa_attend_v3(
            d_q.ptr, nullptr, nullptr, Kvq8{}, Kvq8{}, nv4_p.k_nv4.ptr, nv4_p.v_nv4.ptr,
            d_ids.ptr, sel_cap, d_cnt.ptr, d_out.ptr, d_part.ptr, d_part.count,
            hd, n_head, n_kv, /*rows=*/1, scale, 0, st, nullptr, nullptr, 64, &pfx_nv4);
        const bool small8_rej = !q4_qsa_attend_v3(
            d_q.ptr, nullptr, nullptr, kq_ok, vq_ok, nullptr, nullptr,
            d_ids.ptr, sel_cap, d_cnt.ptr, d_out.ptr, d_part.ptr, d_part.count,
            hd, n_head, n_kv, /*rows=*/8, scale, 0, st, nullptr, nullptr, 64, &pfx_q8);
        const bool null_rej = !q4_qsa_attend_v3(
            d_q.ptr, nullptr, nullptr, Kvq8{}, Kvq8{}, nv4_p.k_nv4.ptr, nv4_p.v_nv4.ptr,
            d_ids.ptr, sel_cap, d_cnt.ptr, d_out.ptr, d_part.ptr, d_part.count,
            hd, n_head, n_kv, n_rows, scale, 0, st, nullptr, nullptr, 64, &pfx_null);
        const bool fattn_null_rej = !q4_fattn_nvfp4_v3(
            d_q.ptr, nv4_p.k_nv4.ptr, nv4_p.v_nv4.ptr, 32, n_rows, d_out.ptr,
            hd, n_head, n_kv, scale, st, nullptr, nullptr, &pfx_null_k);
        CK(cudaGetLastError());
        if (!fp16_rej || !ring_rej || !rs_mis_rej || !rs_bad_rej || !small1_rej || !small8_rej || !null_rej ||
            !fattn_null_rej) {
            std::fprintf(stderr,
                         "FAIL: q4_qsa_attend_v3/fattn 2-seg fail-closed checks: fp16=%d ring=%d rs_mis=%d rs_bad=%d "
                         "r1=%d r8=%d null=%d fattn_null=%d\n",
                         (int) fp16_rej, (int) ring_rej, (int) rs_mis_rej, (int) rs_bad_rej, (int) small1_rej,
                         (int) small8_rej, (int) null_rej, (int) fattn_null_rej);
            std::exit(1);
        }
        std::printf("  PASS CoW-2seg V3 fail-closed guards (fp16/ring/rs_mis/rs_unalign/rows<=16/null_pfx/fattn_null_k)\n");
    }
}

void run_cow_v3_prefill_bench(cudaStream_t st) {
    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    if (prop.major < 8) return;

    // Exact Qwen4-35B-A3B 8K prefix + 3K suffix prefill shape (Anomaly C cure microbenchmark):
    // n_head=16, n_kv=2 (G=8), hd=256, sel_cap=2048, GATE=true (q8_out only).
    const int n_head = 16, n_kv = 2, hd = 256, kv_dim = n_kv * hd;
    const int pfx_len = 8192, tail_len = 3072, total_len = pfx_len + tail_len;
    const int sel_cap = 2048;
    const float scale = 1.0f / std::sqrt((float) hd);
    const int warmup_iters = 10, timed_iters = 50;

    std::printf("\n=== 2-Segment KV CoW V3 Prefill Microbenchmark (pfx=%d, tail=%d, sel=%d, G=8, hd=256, %d+%d iters) ===\n",
                pfx_len, tail_len, sel_cap, warmup_iters, timed_iters);
    std::printf("  %-5s rows | v3_contig_us  v3_cow2seg_us (ovh_pct) | simt_cow_us (v3_speedup)\n", "kv");

    cudaEvent_t ev_start = nullptr, ev_stop = nullptr;
    CK(cudaEventCreate(&ev_start));
    CK(cudaEventCreate(&ev_stop));
    std::mt19937 rng(42429u);
    std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

    for (int kv_mode : {kQsaSegQ8_0, kQsaSegNvfp4}) {
        SlotPools contig, pfx_pool, tail_pool;
        alloc_slot_pool(contig, kv_mode, total_len, n_kv, hd, false, 0, 0);
        alloc_slot_pool(pfx_pool, kv_mode, pfx_len, n_kv, hd, false, 0, 0);
        alloc_slot_pool(tail_pool, kv_mode, tail_len, n_kv, hd, false, 0, 0);
        {
            std::vector<float> hk((size_t) total_len * kv_dim), hv((size_t) total_len * kv_dim);
            for (float& x : hk) x = dist(rng);
            for (float& x : hv) x = dist(rng);
            DevBuf<float> dk, dv;
            dk.upload(hk);
            dv.upload(hv);
            fill_pool_rows(contig, kv_mode, dk.ptr, dv.ptr, 0, total_len, n_kv, hd, st);
            copy_pool_rows_d2d(pfx_pool, 0, contig, 0, pfx_len, kv_mode, n_kv, hd, st);
            copy_pool_rows_d2d(tail_pool, 0, contig, pfx_len, tail_len, kv_mode, n_kv, hd, st);
            CK(cudaStreamSynchronize(st));
        }

        QsaKv2Seg pfx{};
        pfx.pfx_len = pfx_len;
        Kvq8 kq_ref{}, vq_ref{}, kq_tail{}, vq_tail{};
        const uint8_t* k4_ref = nullptr;
        const uint8_t* v4_ref = nullptr;
        const uint8_t* k4_tail = nullptr;
        const uint8_t* v4_tail = nullptr;
        if (kv_mode == kQsaSegQ8_0) {
            kq_ref = {contig.k_q8.ptr, contig.k_sc.ptr, 0};
            vq_ref = {contig.v_q8.ptr, contig.v_sc.ptr, 0};
            kq_tail = {tail_pool.k_q8.ptr, tail_pool.k_sc.ptr, 0};
            vq_tail = {tail_pool.v_q8.ptr, tail_pool.v_sc.ptr, 0};
            pfx.k = {pfx_pool.k_q8.ptr, pfx_pool.k_sc.ptr};
            pfx.v = {pfx_pool.v_q8.ptr, pfx_pool.v_sc.ptr};
        } else {
            k4_ref = contig.k_nv4.ptr;
            v4_ref = contig.v_nv4.ptr;
            k4_tail = tail_pool.k_nv4.ptr;
            v4_tail = tail_pool.v_nv4.ptr;
            pfx.k_nvfp4 = pfx_pool.k_nv4.ptr;
            pfx.v_nvfp4 = pfx_pool.v_nv4.ptr;
        }

        for (int n_rows : {32, 128, 512}) {
            std::vector<float> h_q((size_t) n_rows * n_head * hd);
            std::vector<float> h_qg((size_t) n_rows * n_head * 2 * hd);
            for (float& x : h_q) x = dist(rng);
            for (float& x : h_qg) x = dist(rng);
            std::vector<int32_t> h_sel_ids((size_t) n_rows * sel_cap);
            std::vector<int32_t> h_sel_cnt((size_t) n_rows, sel_cap);
            const int n_pfx_sel = (sel_cap * 3) / 4;
            for (int r = 0; r < n_rows; ++r) {
                int32_t* dst = h_sel_ids.data() + (size_t) r * sel_cap;
                for (int j = 0; j < n_pfx_sel; ++j) dst[j] = (r * 17 + j * 5) % pfx_len;
                for (int j = n_pfx_sel; j < sel_cap; ++j) dst[j] = pfx_len + ((r * 13 + j * 3) % tail_len);
            }
            DevBuf<float> d_q, d_qg;
            d_q.upload(h_q);
            d_qg.upload(h_qg);
            DevBuf<int32_t> d_sel_ids, d_sel_cnt;
            d_sel_ids.upload(h_sel_ids);
            d_sel_cnt.upload(h_sel_cnt);
            DevBuf<float> d_att((size_t) n_rows * n_head * hd);
            const size_t q8_bytes = (size_t) n_rows * ((size_t) n_head * hd / 32) * 36;
            DevBuf<uint8_t> d_q8_ref(q8_bytes), d_q8_cow(q8_bytes), d_q8_simt(q8_bytes);

            q4_qsa_union_override(0);
            q4_qsa_v3_override(1);
            auto run_v3_contig = [&]() {
                if (!q4_qsa_attend_v3(d_q.ptr, nullptr, nullptr, kq_ref, vq_ref, k4_ref, v4_ref,
                                      d_sel_ids.ptr, sel_cap, d_sel_cnt.ptr, nullptr, nullptr, 0,
                                      hd, n_head, n_kv, n_rows, scale, 0, st, d_qg.ptr, d_q8_ref.ptr, total_len, nullptr)) {
                    std::fprintf(stderr, "FAIL: bench v3 contig returned false\n");
                    std::exit(1);
                }
            };
            auto run_v3_cow = [&]() {
                if (!q4_qsa_attend_v3(d_q.ptr, nullptr, nullptr, kq_tail, vq_tail, k4_tail, v4_tail,
                                      d_sel_ids.ptr, sel_cap, d_sel_cnt.ptr, nullptr, nullptr, 0,
                                      hd, n_head, n_kv, n_rows, scale, 0, st, d_qg.ptr, d_q8_cow.ptr, total_len, &pfx)) {
                    std::fprintf(stderr, "FAIL: bench v3 cow returned false\n");
                    std::exit(1);
                }
            };
            auto run_simt_cow = [&]() {
                if (kv_mode == kQsaSegQ8_0) {
                    q4_qsa_attend(d_q.ptr, nullptr, nullptr, kq_tail, vq_tail,
                                  d_sel_ids.ptr, sel_cap, d_sel_cnt.ptr, d_att.ptr, nullptr, 0,
                                  hd, n_head, n_kv, n_rows, scale, 0, st, &pfx);
                } else {
                    q4_qsa_attend_nvfp4(d_q.ptr, k4_tail, v4_tail,
                                        d_sel_ids.ptr, sel_cap, d_sel_cnt.ptr, d_att.ptr, nullptr, 0,
                                        hd, n_head, n_kv, n_rows, scale, 0, st, &pfx);
                }
                q4_mul_sigmoid_q8_1(d_att.ptr, d_qg.ptr, d_q8_simt.ptr, hd, n_head, n_rows, st);
            };

            run_v3_contig();
            run_v3_cow();
            CK(cudaStreamSynchronize(st));
            const auto qr = d_q8_ref.download(q8_bytes);
            const auto qc = d_q8_cow.download(q8_bytes);
            if (std::memcmp(qr.data(), qc.data(), q8_bytes) != 0) {
                std::fprintf(stderr, "FAIL: bench v3 prefill q8 parity mismatch kv=%s rows=%d\n",
                             kv_mode_name(kv_mode), n_rows);
                std::exit(1);
            }

            auto time_us = [&](auto&& fn) -> double {
                for (int it = 0; it < warmup_iters; ++it) fn();
                CK(cudaStreamSynchronize(st));
                CK(cudaEventRecord(ev_start, st));
                for (int it = 0; it < timed_iters; ++it) fn();
                CK(cudaEventRecord(ev_stop, st));
                CK(cudaEventSynchronize(ev_stop));
                float ms = 0.0f;
                CK(cudaEventElapsedTime(&ms, ev_start, ev_stop));
                return (double) ms * 1000.0 / (double) timed_iters;
            };

            const double contig_us = time_us(run_v3_contig);
            const double cow_us = time_us(run_v3_cow);
            q4_qsa_v3_override(0);
            const double simt_us = time_us(run_simt_cow);
            q4_qsa_v3_override(1);

            const double ovh_pct = (cow_us - contig_us) / contig_us * 100.0;
            const double speedup = simt_us / cow_us;
            std::printf("  %-5s %4d | %12.2f  %13.2f (%+7.2f%%) | %11.2f (%9.2fx)\n",
                        kv_mode_name(kv_mode), n_rows, contig_us, cow_us, ovh_pct, simt_us, speedup);
        }
    }
    q4_qsa_union_override(-1);
    q4_qsa_v3_override(-1);
    CK(cudaEventDestroy(ev_start));
    CK(cudaEventDestroy(ev_stop));
}
#endif

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
// Verifies CUDA Graph capture + replay with `any_cow=true` (`TWO_SEG=true`) + `d_row_map != nullptr`
// (indirect row map), where `d_slots`, `d_row_map`, and `d_at` are updated in-place between replays
// (swapping prefix/suffix bindings, attaching a prefix to a previously contiguous slot, and changing `pfx_len`)
// WITHOUT recapturing the graph, across both `q8_0` and `nvfp4` (both FP32 split-K and TC verify paths).
void run_cow_indirect_graph_test(cudaStream_t st) {
    const int n_head = 16, n_kv = 2, hd = 256;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 128;
    const int kv_dim = n_kv * hd;
    const float scale = 1.0f / std::sqrt((float) hd);
    const int n_slots = 4;
    const int n_rows = 6;
    const int pfx_a_len = 2048, pfx_a_blks = pfx_a_len / idx_block;
    const int pfx_b_len = 1024, pfx_b_blks = pfx_b_len / idx_block;
    const int max_blocks = (pfx_a_len + 512 + idx_block - 1) / idx_block;
    const int sel_cap = top_blocks * idx_block + idx_block;
    const size_t part_floats =
        std::max<size_t>((size_t) n_rows * (size_t) max_blocks,
                         (size_t) 16 * (size_t) n_head * (size_t) ((sel_cap + 63) / 64) * (size_t) (hd + 2));
    const size_t q8_bytes = (size_t) n_rows * ((size_t) n_head * hd / 32) * 36;

    std::printf("\n--- 2-Segment KV CoW + Indirect Graph (d_row_map + in-place d_slots update) Parity ---\n");

    for (bool use_tc : {false, true}) {
        for (int kv_mode : {kQsaSegQ8_0, kQsaSegNvfp4}) {
            std::mt19937 rng(91337u + (unsigned) kv_mode * 131u + (use_tc ? 53u : 0u));
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

            // Build two distinct immutable prefix slabs: pfx_a (2048 rows) and pfx_b (1024 rows).
            SlotPools pfx_a, pfx_b;
            auto init_pfx = [&](SlotPools& p, int plen, int pblks) {
                alloc_slot_pool(p, kv_mode, plen, n_kv, hd, true, idx_dim, pblks);
                std::vector<float> hk((size_t) plen * kv_dim), hv((size_t) plen * kv_dim);
                for (float& x : hk) x = dist(rng);
                for (float& x : hv) x = dist(rng);
                DevBuf<float> dk, dv;
                dk.upload(hk);
                dv.upload(hv);
                fill_pool_rows(p, kv_mode, dk.ptr, dv.ptr, 0, plen, n_kv, hd, st);
                std::vector<float> hpool((size_t) pblks * idx_dim);
                for (float& x : hpool) x = dist(rng);
                p.idx_pool.upload(hpool);
                CK(cudaStreamSynchronize(st));
            };
            init_pfx(pfx_a, pfx_a_len, pfx_a_blks);
            init_pfx(pfx_b, pfx_b_len, pfx_b_blks);
            const PoolSnapshot pfx_a_snap = snap_pool(pfx_a, kv_mode, true);
            const PoolSnapshot pfx_b_snap = snap_pool(pfx_b, kv_mode, true);

            struct SlotCfg {
                const SlotPools* pfx;
                int pfx_len;
                int tail_len;
            };
            struct StagePools {
                std::vector<SlotPools> ref_pools;
                std::vector<SlotPools> cow_tails;
                std::vector<QsaSegSlot> h_ref_slots;
                std::vector<QsaSegSlot> h_cow_slots;
                DevBuf<QsaSegSlot> d_ref_slots;
                QsaSegRowMap rm{};
                std::vector<long long> h_at;
            };

            auto build_stage = [&](const std::vector<SlotCfg>& cfgs,
                                   const std::vector<RowSpec>& rows) -> StagePools {
                StagePools sp;
                sp.ref_pools.resize((size_t) n_slots);
                sp.cow_tails.resize((size_t) n_slots);
                sp.h_ref_slots.resize((size_t) n_slots);
                sp.h_cow_slots.resize((size_t) n_slots);
                DevBuf<float> dk, dv;
                for (int s = 0; s < n_slots; ++s) {
                    const SlotCfg& c = cfgs[(size_t) s];
                    const int pblks = c.pfx_len / idx_block;
                    const int tcap = c.tail_len + 16;
                    const int rcap = c.pfx_len + tcap;
                    const int tblks_cap = (tcap + idx_block - 1) / idx_block;
                    const int rblks_cap = pblks + tblks_cap;
                    alloc_slot_pool(sp.ref_pools[(size_t) s], kv_mode, rcap, n_kv, hd, true, idx_dim, rblks_cap);
                    alloc_slot_pool(sp.cow_tails[(size_t) s], kv_mode, tcap, n_kv, hd, true, idx_dim, tblks_cap);
                    if (c.pfx && c.pfx_len > 0) {
                        copy_pool_rows_d2d(sp.ref_pools[(size_t) s], 0, *c.pfx, 0, c.pfx_len, kv_mode, n_kv, hd, st);
                        CK(cudaMemcpyAsync(sp.ref_pools[(size_t) s].idx_pool.ptr, c.pfx->idx_pool.ptr,
                                           (size_t) pblks * idx_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
                    }
                    if (c.tail_len > 0) {
                        std::vector<float> hk((size_t) c.tail_len * kv_dim), hv((size_t) c.tail_len * kv_dim);
                        for (float& x : hk) x = dist(rng);
                        for (float& x : hv) x = dist(rng);
                        dk.upload(hk);
                        dv.upload(hv);
                        fill_pool_rows(sp.ref_pools[(size_t) s], kv_mode, dk.ptr, dv.ptr, c.pfx_len, c.tail_len, n_kv,
                                       hd, st);
                        fill_pool_rows(sp.cow_tails[(size_t) s], kv_mode, dk.ptr, dv.ptr, 0, c.tail_len, n_kv, hd, st);
                    }
                    const int tblks_init = c.tail_len / idx_block;
                    if (tblks_init > 0) {
                        std::vector<float> htp((size_t) tblks_init * idx_dim);
                        for (float& x : htp) x = dist(rng);
                        DevBuf<float> dtp;
                        dtp.upload(htp);
                        const size_t bytes = (size_t) tblks_init * idx_dim * sizeof(float);
                        CK(cudaMemcpyAsync(sp.ref_pools[(size_t) s].idx_pool.ptr + (size_t) pblks * idx_dim,
                                           dtp.ptr, bytes, cudaMemcpyDeviceToDevice, st));
                        CK(cudaMemcpyAsync(sp.cow_tails[(size_t) s].idx_pool.ptr,
                                           dtp.ptr, bytes, cudaMemcpyDeviceToDevice, st));
                        CK(cudaStreamSynchronize(st));
                    }
                    std::vector<float> hring((size_t) 32 * idx_dim);
                    for (float& x : hring) x = dist(rng);
                    sp.ref_pools[(size_t) s].idx_raw_ring.upload(hring);
                    sp.cow_tails[(size_t) s].idx_raw_ring.upload(hring);
                    CK(cudaStreamSynchronize(st));

                    bind_seg_slot(sp.h_ref_slots[(size_t) s], sp.ref_pools[(size_t) s], nullptr, kv_mode, 0, 0);
                    bind_seg_slot(sp.h_cow_slots[(size_t) s], sp.cow_tails[(size_t) s],
                                  c.pfx_len > 0 ? c.pfx : nullptr, kv_mode, c.pfx_len, pblks);
                }
                sp.d_ref_slots.upload(sp.h_ref_slots);
                sp.h_at.resize((size_t) (2 * n_rows));
                for (int r = 0; r < n_rows; ++r) {
                    sp.rm.slot[r] = (uint8_t) rows[(size_t) r].slot;
                    sp.h_at[(size_t) (2 * r)] = rows[(size_t) r].pos;
                    sp.h_at[(size_t) (2 * r + 1)] = rows[(size_t) r].pos;
                }
                return sp;
            };

            // Stage 1 (Capture + Replay 1): mixed pfx_a(2048), contiguous(0), pfx_b(1024), pfx_a(2048).
            const StagePools stage1 = build_stage(
                {{&pfx_a, pfx_a_len, 63}, {nullptr, 0, 256}, {&pfx_b, pfx_b_len, 127}, {&pfx_a, pfx_a_len, 192}},
                {{0, 2048 + 63}, {0, 2048 + 64}, {1, 256}, {2, 1024 + 127}, {2, 1024 + 128}, {3, 2048 + 192}});

            // Stage 2 (Replay 2 WITHOUT recapturing graph!):
            //  - Slot 0 and Slot 2 swap prefix slabs (pfx_b <-> pfx_a) + suffix pools
            //  - Slot 1 transitions from contiguous (pfx_len=0) -> pfx_b (pfx_len=1024)
            //  - Slot 3 shrinks pfx_len from 2048 -> sub-prefix 1024 of pfx_a
            //  - Row map is permuted in place: [2, 2, 3, 0, 0, 1]
            const StagePools stage2 = build_stage(
                {{&pfx_b, pfx_b_len, 127}, {&pfx_b, pfx_b_len, 95}, {&pfx_a, pfx_a_len, 63}, {&pfx_a, 1024, 159}},
                {{2, 2048 + 63}, {2, 2048 + 64}, {3, 1024 + 159}, {0, 1024 + 127}, {0, 1024 + 128}, {1, 1024 + 95}});

            std::vector<float> h_q((size_t) n_rows * n_head * hd);
            std::vector<float> h_qg((size_t) n_rows * n_head * 2 * hd);
            std::vector<float> h_k((size_t) n_rows * kv_dim);
            std::vector<float> h_v((size_t) n_rows * kv_dim);
            std::vector<float> h_idx_q((size_t) n_rows * idx_heads * idx_dim);
            std::vector<float> h_idx_kraw((size_t) n_rows * idx_dim);
            std::vector<float> h_idx_knorm((size_t) idx_dim, 1.0f);
            for (float& x : h_q) x = dist(rng);
            for (float& x : h_qg) x = dist(rng);
            for (float& x : h_k) x = dist(rng);
            for (float& x : h_v) x = dist(rng);
            for (float& x : h_idx_q) x = dist(rng);
            for (float& x : h_idx_kraw) x = dist(rng);

            DevBuf<float> d_q, d_qg, d_k, d_v, d_idx_q, d_idx_kraw, d_idx_knorm;
            d_q.upload(h_q); d_qg.upload(h_qg); d_k.upload(h_k); d_v.upload(h_v);
            d_idx_q.upload(h_idx_q); d_idx_kraw.upload(h_idx_kraw); d_idx_knorm.upload(h_idx_knorm);

            DevBuf<QsaSegSlot> d_slots((size_t) n_slots);
            DevBuf<QsaSegRowMap> d_rm(1);
            DevBuf<long long> d_at((size_t) (2 * n_rows));
            DevBuf<float> d_scratch(part_floats);
            DevBuf<float> d_score_ref((size_t) n_rows * (size_t) max_blocks);
            DevBuf<float> d_score_cow((size_t) n_rows * (size_t) max_blocks);
            DevBuf<int32_t> d_sel_ids_ref((size_t) n_rows * sel_cap), d_sel_ids_cow((size_t) n_rows * sel_cap);
            DevBuf<int32_t> d_sel_cnt_ref((size_t) n_rows), d_sel_cnt_cow((size_t) n_rows);
            DevBuf<float> d_out_ref((size_t) n_rows * n_head * hd);
            DevBuf<float> d_out_eager((size_t) n_rows * n_head * hd);
            DevBuf<float> d_out_graph((size_t) n_rows * n_head * hd);
            DevBuf<uint8_t> d_q8_ref(q8_bytes), d_q8_eager(q8_bytes), d_q8_graph(q8_bytes);

            // Poison host row_map so any accidental fallback from d_row_map to host row_map fails immediately.
            QsaSegRowMap poison_rm{};
            for (int r = 0; r < n_rows; ++r) poison_rm.slot[r] = 3u;

            q4_qsa_v3_override(use_tc ? 1 : 2);

            auto launch_pipeline = [&](const QsaSegSlot* slots_ptr, QsaSegRowMap host_rm,
                                       const QsaSegRowMap* dev_rm, bool any_cow,
                                       float* score_ptr, int32_t* sel_ids_ptr, int32_t* sel_cnt_ptr,
                                       float* out_ptr, uint8_t* q8_ptr) {
                q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, slots_ptr, host_rm, d_at.ptr,
                                      idx_dim, idx_block, 64, 0.99f, 1, n_rows, 1e-6f, st, dev_rm);
                q4_kv_store_seg(d_k.ptr, d_v.ptr, slots_ptr, host_rm, d_at.ptr,
                                kv_mode, n_kv, hd, 0, n_rows, st, dev_rm);
                q4_qsa_score_seg(d_idx_q.ptr, slots_ptr, host_rm, d_at.ptr, score_ptr,
                                 max_blocks, max_blocks, top_blocks, idx_heads, idx_dim, idx_block, n_rows, st,
                                 dev_rm, 0);
                q4_qsa_topk_seg(score_ptr, max_blocks, sel_ids_ptr, sel_cap, sel_cnt_ptr,
                                top_blocks, idx_block, d_at.ptr, n_rows, st);
                const bool ok = q4_seg_attend(d_q.ptr, slots_ptr, host_rm, d_at.ptr,
                                              sel_ids_ptr, sel_cap, sel_cnt_ptr,
                                              out_ptr, d_scratch.ptr, part_floats,
                                              kv_mode, true, sel_cap, hd, n_head, n_kv, 0, n_rows, scale, st,
                                              d_qg.ptr, q8_ptr, dev_rm, any_cow);
                if (!ok) {
                    std::fprintf(stderr, "FAIL: q4_seg_attend returned false in indirect CoW test (kv=%s tc=%d)\n",
                                 kv_mode_name(kv_mode), (int) use_tc);
                    std::exit(1);
                }
            };

            // Upload Stage 1 metadata and capture ONE indirect 2-segment CUDA Graph.
            d_slots.upload(stage1.h_cow_slots);
            d_rm.upload({stage1.rm});
            d_at.upload(stage1.h_at);

            cudaGraph_t graph = nullptr;
            cudaGraphExec_t exec = nullptr;
            CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
            launch_pipeline(d_slots.ptr, poison_rm, d_rm.ptr, true,
                            d_score_cow.ptr, d_sel_ids_cow.ptr, d_sel_cnt_cow.ptr,
                            d_out_graph.ptr, d_q8_graph.ptr);
            CK(cudaStreamEndCapture(st, &graph));
            CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

            auto verify_stage = [&](const char* tag, const StagePools& sp) {
                d_slots.upload(sp.h_cow_slots);
                d_rm.upload({sp.rm});
                d_at.upload(sp.h_at);
                CK(cudaMemsetAsync(d_score_ref.ptr, 0, d_score_ref.count * sizeof(float), st));
                CK(cudaMemsetAsync(d_score_cow.ptr, 0, d_score_cow.count * sizeof(float), st));
                launch_pipeline(sp.d_ref_slots.ptr, sp.rm, nullptr, false,
                                d_score_ref.ptr, d_sel_ids_ref.ptr, d_sel_cnt_ref.ptr,
                                d_out_ref.ptr, d_q8_ref.ptr);
                launch_pipeline(d_slots.ptr, poison_rm, d_rm.ptr, true,
                                d_score_cow.ptr, d_sel_ids_cow.ptr, d_sel_cnt_cow.ptr,
                                d_out_eager.ptr, d_q8_eager.ptr);
                CK(cudaStreamSynchronize(st));
                const auto oref = d_out_ref.download(d_out_ref.count);
                const auto oeag = d_out_eager.download(d_out_eager.count);
                const auto q8_eag = d_q8_eager.download(q8_bytes);

                // Replay the SAME captured graph (no recapture!).
                CK(cudaMemsetAsync(d_score_cow.ptr, 0, d_score_cow.count * sizeof(float), st));
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                const auto ogrp = d_out_graph.download(d_out_graph.count);
                const auto q8_grp = d_q8_graph.download(q8_bytes);

                const float diff_ref = max_abs_diff(oref, ogrp);
                const bool exact_eager =
                    (std::memcmp(oeag.data(), ogrp.data(), ogrp.size() * sizeof(float)) == 0) &&
                    (std::memcmp(q8_eag.data(), q8_grp.data(), q8_bytes) == 0);
                if (diff_ref > 1e-5f || !exact_eager) {
                    std::fprintf(stderr,
                                 "FAIL: CoW indirect graph %s mismatch kv=%s tc=%d diff_ref=%.3e exact_eager=%d\n",
                                 tag, kv_mode_name(kv_mode), (int) use_tc, diff_ref, (int) exact_eager);
                    std::exit(1);
                }
                std::printf("  PASS CoW-indirect-graph %-8s kv=%-5s tc=%d  diff_ref=%.2e graph==eager=bit-exact\n",
                            tag, kv_mode_name(kv_mode), (int) use_tc, diff_ref);
            };

            verify_stage("replay-1", stage1);
            verify_stage("replay-2", stage2);

            CK(cudaGraphExecDestroy(exec));
            CK(cudaGraphDestroy(graph));

            assert_pool_unchanged(pfx_a, pfx_a_snap, kv_mode, true, "cow-indirect-graph-pfx-a");
            assert_pool_unchanged(pfx_b, pfx_b_snap, kv_mode, true, "cow-indirect-graph-pfx-b");
            q4_qsa_v3_override(-1);
        }
    }
}
#endif

void run_cow_2seg_tests(cudaStream_t st, bool run_bench) {
    // Qwen4-35B-A3B exact shape: n_head=16, n_kv=2 (G=8), hd=256, idx_heads=4, idx_dim=128, idx_block=4, top_blocks=512
    // (Note: kIdxRawRing == 32 in qwen4.cu, so idx_block=4, top_blocks=512 gives 2048 selected cells per row.)
    const int n_head = 16, n_kv = 2, hd = 256;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 512;

    std::printf("\n--- 2-Segment Zero-Copy KV CoW Parity ---\n");
    run_cow_prefix_guard_test(st);

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    for (bool use_tc : {false, true}) {
#else
    for (bool use_tc : {false}) {
#endif
        for (int kv_mode : {kQsaSegQ8_0, kQsaSegNvfp4, kQsaSegFp16}) {
            // 1. Dense: pfx_len=512, n_slots=8, heterogeneous tails 64..256, mixed 1..3 tokens/slot + Graph
            run_cow_2seg_case(st, "dense-8x", kv_mode,
                              {512, 512, 512, 512, 512, 512, 512, 512},
                              {64, 96, 128, 160, 192, 208, 224, 256},
                              {1, 2, 3, 1, 2, 3, 2, 1},
                              false, true, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks, use_tc);

            // 2. Sparse QSA: pfx_len=8192, n_slots=8, heterogeneous tails 63..512 (hits block boundaries), mixed 1..3 + Graph
            run_cow_2seg_case(st, "sparse-8x", kv_mode,
                              {8192, 8192, 8192, 8192, 8192, 8192, 8192, 8192},
                              {63, 96, 127, 192, 255, 320, 383, 512},
                              {1, 2, 3, 1, 2, 3, 2, 1},
                              true, true, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks, use_tc);

            // 3. Mixed batch: 4 CoW slots sharing 1 immutable prefix (pfx_len=8192, including tail=3 -> lb=0 completion)
            //    + 4 contiguous slots (pfx_len=0, pfx_*=nullptr, both short dense and long QSA) in ONE launch!
            run_cow_2seg_case(st, "mixed-4+4", kv_mode,
                              {8192, 0, 8192, 0, 8192, 0, 8192, 0},
                              {3, 63, 63, 512, 192, 2047, 511, 8400},
                              {2, 1, 3, 2, 1, 3, 2, 1},
                              true, true, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks, use_tc);
        }
    }

    // 4. Generic fallback (`q4_seg_attend_generic`, hd=128) mixed CoW + contiguous sparse parity.
    for (int kv_mode : {kQsaSegQ8_0, kQsaSegNvfp4, kQsaSegFp16}) {
        run_cow_2seg_case(st, "generic-128", kv_mode,
                          {128, 0, 128, 0},
                          {3, 31, 95, 256},
                          {2, 1, 3, 2},
                          true, false, 16, 2, 128, 2, 64, 4, 32, false);
    }

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    // 4b. CoW + indirect row map (`d_row_map != nullptr`) CUDA Graph capture & replay across in-place
    //     `d_slots` / `pfx_len` / `d_row_map` mutations without recapturing the graph.
    run_cow_indirect_graph_test(st);
#endif

    // 5. Coalesced 2-slab strided Q8_0 (attn_n=11, layer_idx=7, q8_rs = 11 * 2 * n_kv * hd) 2-seg CoW parity:
    //    covers q4_kv_store_seg + q4_seg_attend (TC + chunk + Graph), q4_seg_attend_generic (hd=128),
    //    and q4_qsa_attend_v3 / q4_qsa_attend prefill (m > 16) + SIMT split/batch fallback.
    {
        std::printf("\n--- 2-Segment KV CoW Strided 2-Slab Q8_0 (attn_n=11, q8_rs > 0) Parity ---\n");
        const int attn_n = 11;
        const int layer_idx = 7;

        auto run_strided_seg_case = [&](const char* label, int c_n_head, int c_n_kv, int c_hd,
                                        int c_idx_heads, int c_idx_dim, int c_idx_block, int c_top_blocks,
                                        const std::vector<int>& slot_pfx, const std::vector<int>& slot_tail,
                                        const std::vector<int>& slot_win, bool use_tc, bool test_graph) {
            const int n_slots = (int) slot_pfx.size();
            const int kv_dim = c_n_kv * c_hd;
            const int nb_kv = kv_dim / 32;
            const size_t q8_rs = (size_t) attn_n * 2u * (size_t) kv_dim;
            const size_t q8_ss = q8_rs >> 5;
            const size_t codes_off = (size_t) layer_idx * 2u * (size_t) kv_dim;
            const size_t scales_off = (size_t) layer_idx * 2u * (size_t) nb_kv;
            const float scale = 1.0f / std::sqrt((float) c_hd);

            int shared_pfx_len = 0;
            for (int pl : slot_pfx)
                if (pl > 0) shared_pfx_len = pl;
            const int shared_pfx_blocks = shared_pfx_len / c_idx_block;

            std::vector<RowSpec> rows;
            long long max_len = 0;
            for (int s = 0; s < n_slots; ++s) {
                const long long pos0 = (long long) slot_pfx[(size_t) s] + (long long) slot_tail[(size_t) s];
                for (int w = 0; w < slot_win[(size_t) s]; ++w) {
                    rows.push_back({s, pos0 + w});
                    max_len = std::max(max_len, pos0 + w + 1);
                }
            }
            const int n_rows = (int) rows.size();
            const int cap_extra = 8;
            const int max_blocks = ((int) max_len + cap_extra + c_idx_block - 1) / c_idx_block;
            const int sel_cap = c_top_blocks * c_idx_block + c_idx_block;

            std::mt19937 rng(88123u + (unsigned) c_hd * 13u + (use_tc ? 97u : 0u));
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

            // Shared prefix: tight reference pool + strided 2-slab (11 layers, sentinel 0x5A outside layer_idx).
            SlotPools pfx_tight;
            DevBuf<int8_t> pfx_c_slab((size_t) shared_pfx_len * q8_rs);
            DevBuf<uint16_t> pfx_s_slab((size_t) shared_pfx_len * q8_ss);
            CK(cudaMemset(pfx_c_slab.ptr, 0x5A, pfx_c_slab.count * sizeof(int8_t)));
            CK(cudaMemset(pfx_s_slab.ptr, 0x5A, pfx_s_slab.count * sizeof(uint16_t)));
            alloc_slot_pool(pfx_tight, kQsaSegQ8_0, shared_pfx_len, c_n_kv, c_hd, true, c_idx_dim, shared_pfx_blocks);
            {
                std::vector<float> hk((size_t) shared_pfx_len * kv_dim), hv((size_t) shared_pfx_len * kv_dim);
                for (float& x : hk) x = dist(rng);
                for (float& x : hv) x = dist(rng);
                DevBuf<float> dk, dv;
                dk.upload(hk);
                dv.upload(hv);
                fill_pool_rows(pfx_tight, kQsaSegQ8_0, dk.ptr, dv.ptr, 0, shared_pfx_len, c_n_kv, c_hd, st);
                store_q8(dk.ptr, pfx_c_slab.ptr + codes_off, pfx_s_slab.ptr + scales_off,
                         kv_dim, 0, shared_pfx_len, st, q8_rs);
                store_q8(dv.ptr, pfx_c_slab.ptr + codes_off + kv_dim, pfx_s_slab.ptr + scales_off + nb_kv,
                         kv_dim, 0, shared_pfx_len, st, q8_rs);
                std::vector<float> hpool((size_t) shared_pfx_blocks * c_idx_dim);
                for (float& x : hpool) x = dist(rng);
                pfx_tight.idx_pool.upload(hpool);
                CK(cudaStreamSynchronize(st));
            }
            const auto pfx_c_snap = pfx_c_slab.download(pfx_c_slab.count);
            const auto pfx_s_snap = pfx_s_slab.download(pfx_s_slab.count);
            const auto pfx_idx_snap = pfx_tight.idx_pool.download(pfx_tight.idx_pool.count);

            std::vector<SlotPools> ref_pools((size_t) n_slots);
            std::vector<DevBuf<int8_t>> tail_c_slabs((size_t) n_slots);
            std::vector<DevBuf<uint16_t>> tail_s_slabs((size_t) n_slots);
            std::vector<DevBuf<float>> tail_idx_pools((size_t) n_slots);
            std::vector<DevBuf<float>> tail_idx_rings((size_t) n_slots);
            std::vector<int> tail_caps((size_t) n_slots, 0);
            std::vector<QsaSegSlot> h_ref_slots((size_t) n_slots), h_cow_slots((size_t) n_slots);

            for (int s = 0; s < n_slots; ++s) {
                const int plen = slot_pfx[(size_t) s];
                const int pblks = plen / c_idx_block;
                const int tlen = slot_tail[(size_t) s];
                const int tcap = tlen + slot_win[(size_t) s] + cap_extra;
                const int rcap = plen + tcap;
                const int tblks_cap = (tcap + c_idx_block - 1) / c_idx_block;
                const int rblks_cap = pblks + tblks_cap;
                tail_caps[(size_t) s] = tcap;

                alloc_slot_pool(ref_pools[(size_t) s], kQsaSegQ8_0, rcap, c_n_kv, c_hd, true, c_idx_dim, rblks_cap);
                tail_c_slabs[(size_t) s].alloc((size_t) tcap * q8_rs);
                tail_s_slabs[(size_t) s].alloc((size_t) tcap * q8_ss);
                CK(cudaMemset(tail_c_slabs[(size_t) s].ptr, 0xA5, tail_c_slabs[(size_t) s].count * sizeof(int8_t)));
                CK(cudaMemset(tail_s_slabs[(size_t) s].ptr, 0xA5, tail_s_slabs[(size_t) s].count * sizeof(uint16_t)));
                tail_idx_pools[(size_t) s].alloc((size_t) tblks_cap * c_idx_dim);
                tail_idx_rings[(size_t) s].alloc((size_t) 32 * c_idx_dim);

                if (plen > 0) {
                    copy_pool_rows_d2d(ref_pools[(size_t) s], 0, pfx_tight, 0, plen, kQsaSegQ8_0, c_n_kv, c_hd, st);
                    CK(cudaMemcpyAsync(ref_pools[(size_t) s].idx_pool.ptr, pfx_tight.idx_pool.ptr,
                                       (size_t) pblks * c_idx_dim * sizeof(float), cudaMemcpyDeviceToDevice, st));
                }
                if (tlen > 0) {
                    std::vector<float> hk((size_t) tlen * kv_dim), hv((size_t) tlen * kv_dim);
                    for (float& x : hk) x = dist(rng);
                    for (float& x : hv) x = dist(rng);
                    DevBuf<float> dk, dv;
                    dk.upload(hk);
                    dv.upload(hv);
                    fill_pool_rows(ref_pools[(size_t) s], kQsaSegQ8_0, dk.ptr, dv.ptr, plen, tlen, c_n_kv, c_hd, st);
                    store_q8(dk.ptr, tail_c_slabs[(size_t) s].ptr + codes_off,
                             tail_s_slabs[(size_t) s].ptr + scales_off, kv_dim, 0, tlen, st, q8_rs);
                    store_q8(dv.ptr, tail_c_slabs[(size_t) s].ptr + codes_off + kv_dim,
                             tail_s_slabs[(size_t) s].ptr + scales_off + nb_kv, kv_dim, 0, tlen, st, q8_rs);
                }
                const int tblks_init = tlen / c_idx_block;
                if (tblks_init > 0) {
                    std::vector<float> htp((size_t) tblks_init * c_idx_dim);
                    for (float& x : htp) x = dist(rng);
                    DevBuf<float> dtp;
                    dtp.upload(htp);
                    const size_t bytes = (size_t) tblks_init * c_idx_dim * sizeof(float);
                    CK(cudaMemcpyAsync(ref_pools[(size_t) s].idx_pool.ptr + (size_t) pblks * c_idx_dim,
                                       dtp.ptr, bytes, cudaMemcpyDeviceToDevice, st));
                    CK(cudaMemcpyAsync(tail_idx_pools[(size_t) s].ptr, dtp.ptr, bytes, cudaMemcpyDeviceToDevice, st));
                }
                std::vector<float> hring((size_t) 32 * c_idx_dim);
                for (float& x : hring) x = dist(rng);
                ref_pools[(size_t) s].idx_raw_ring.upload(hring);
                tail_idx_rings[(size_t) s].upload(hring);
                CK(cudaStreamSynchronize(st));

                bind_seg_slot(h_ref_slots[(size_t) s], ref_pools[(size_t) s], nullptr, kQsaSegQ8_0, 0, 0);
                QsaSegSlot sl{};
                sl.k_primary = tail_c_slabs[(size_t) s].ptr + codes_off;
                sl.v_primary = tail_c_slabs[(size_t) s].ptr + codes_off + kv_dim;
                sl.k_aux = tail_s_slabs[(size_t) s].ptr + scales_off;
                sl.v_aux = tail_s_slabs[(size_t) s].ptr + scales_off + nb_kv;
                sl.idx_pool = tail_idx_pools[(size_t) s].ptr;
                sl.idx_raw_ring = tail_idx_rings[(size_t) s].ptr;
                if (plen > 0) {
                    sl.pfx_k_primary = pfx_c_slab.ptr + codes_off;
                    sl.pfx_v_primary = pfx_c_slab.ptr + codes_off + kv_dim;
                    sl.pfx_k_aux = pfx_s_slab.ptr + scales_off;
                    sl.pfx_v_aux = pfx_s_slab.ptr + scales_off + nb_kv;
                    sl.pfx_idx_pool = pfx_tight.idx_pool.ptr;
                    sl.pfx_len = plen;
                    sl.pfx_blocks = pblks;
                }
                h_cow_slots[(size_t) s] = sl;
            }

            DevBuf<QsaSegSlot> d_ref_slots((size_t) n_slots), d_cow_slots((size_t) n_slots);
            d_ref_slots.upload(h_ref_slots);
            d_cow_slots.upload(h_cow_slots);

            std::vector<float> h_q((size_t) n_rows * c_n_head * c_hd);
            std::vector<float> h_qg((size_t) n_rows * c_n_head * 2 * c_hd);
            std::vector<float> h_k((size_t) n_rows * kv_dim), h_v((size_t) n_rows * kv_dim);
            std::vector<float> h_idx_q((size_t) n_rows * c_idx_heads * c_idx_dim);
            std::vector<float> h_idx_kraw((size_t) n_rows * c_idx_dim);
            std::vector<float> h_idx_knorm((size_t) c_idx_dim, 1.0f);
            for (float& x : h_q) x = dist(rng);
            for (float& x : h_qg) x = dist(rng);
            for (float& x : h_k) x = dist(rng);
            for (float& x : h_v) x = dist(rng);
            for (float& x : h_idx_q) x = dist(rng);
            for (float& x : h_idx_kraw) x = dist(rng);

            std::vector<long long> h_at((size_t) 2 * n_rows);
            QsaSegRowMap row_map{};
            for (int r = 0; r < n_rows; ++r) {
                row_map.slot[r] = (uint8_t) rows[(size_t) r].slot;
                h_at[(size_t) (2 * r)] = rows[(size_t) r].pos;
                h_at[(size_t) (2 * r + 1)] = rows[(size_t) r].pos;
            }
            DevBuf<float> d_q, d_qg, d_k, d_v, d_idx_q, d_idx_kraw, d_idx_knorm;
            d_q.upload(h_q); d_qg.upload(h_qg); d_k.upload(h_k); d_v.upload(h_v);
            d_idx_q.upload(h_idx_q); d_idx_kraw.upload(h_idx_kraw); d_idx_knorm.upload(h_idx_knorm);
            DevBuf<long long> d_at;
            d_at.upload(h_at);

            const size_t part_floats = std::max<size_t>(
                (size_t) n_rows * (size_t) max_blocks,
                (size_t) std::max(n_rows, 16) * (size_t) c_n_head *
                    (size_t) ((sel_cap + 63) / 64) * (size_t) (c_hd + 2));
            DevBuf<float> d_scratch(part_floats);
            DevBuf<float> d_score_ref((size_t) n_rows * max_blocks), d_score_cow((size_t) n_rows * max_blocks);
            DevBuf<int32_t> d_sel_ids_ref((size_t) n_rows * sel_cap), d_sel_ids_cow((size_t) n_rows * sel_cap);
            DevBuf<int32_t> d_sel_cnt_ref((size_t) n_rows), d_sel_cnt_cow((size_t) n_rows);
            DevBuf<float> d_out_ref((size_t) n_rows * c_n_head * c_hd), d_out_ref_g((size_t) n_rows * c_n_head * c_hd);
            DevBuf<float> d_out_cow((size_t) n_rows * c_n_head * c_hd), d_out_cow_g((size_t) n_rows * c_n_head * c_hd);
            const size_t q8_bytes = (size_t) n_rows * ((size_t) c_n_head * c_hd / 32) * 36;
            DevBuf<uint8_t> d_q8_ref(q8_bytes), d_q8_cow(q8_bytes);

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(use_tc ? 1 : 2);
#endif
            auto run_pipe = [&](const QsaSegSlot* slots_ptr, size_t rs_arg, bool any_cow,
                                float* sc_p, int32_t* ids_p, int32_t* cnt_p,
                                float* out_raw, float* out_g, uint8_t* q8_p) {
                q4_idx_store_pool_seg(d_idx_kraw.ptr, d_idx_knorm.ptr, slots_ptr, row_map, d_at.ptr,
                                      c_idx_dim, c_idx_block, 64, 0.99f, 1, n_rows, 1e-6f, st);
                q4_kv_store_seg(d_k.ptr, d_v.ptr, slots_ptr, row_map, d_at.ptr, kQsaSegQ8_0, c_n_kv, c_hd,
                                rs_arg, n_rows, st);
                q4_qsa_score_seg(d_idx_q.ptr, slots_ptr, row_map, d_at.ptr, sc_p,
                                 max_blocks, max_blocks, c_top_blocks, c_idx_heads, c_idx_dim, c_idx_block, n_rows, st);
                q4_qsa_topk_seg(sc_p, max_blocks, ids_p, sel_cap, cnt_p, c_top_blocks, c_idx_block, d_at.ptr, n_rows, st);
                bool ok = true;
                if (out_raw) {
                    ok = ok && q4_seg_attend(d_q.ptr, slots_ptr, row_map, d_at.ptr, ids_p, sel_cap, cnt_p,
                                             out_raw, d_scratch.ptr, part_floats, kQsaSegQ8_0, true, sel_cap,
                                             c_hd, c_n_head, c_n_kv, rs_arg, n_rows, scale, st, nullptr, nullptr,
                                             nullptr, any_cow);
                }
                if (out_g) {
                    ok = ok && q4_seg_attend(d_q.ptr, slots_ptr, row_map, d_at.ptr, ids_p, sel_cap, cnt_p,
                                             out_g, d_scratch.ptr, part_floats, kQsaSegQ8_0, true, sel_cap,
                                             c_hd, c_n_head, c_n_kv, rs_arg, n_rows, scale, st, d_qg.ptr, q8_p,
                                             nullptr, any_cow);
                }
                if (!ok) {
                    std::fprintf(stderr, "FAIL: strided q4_seg_attend returned false in %s\n", label);
                    std::exit(1);
                }
            };

            CK(cudaMemsetAsync(d_score_ref.ptr, 0, d_score_ref.count * sizeof(float), st));
            CK(cudaMemsetAsync(d_score_cow.ptr, 0, d_score_cow.count * sizeof(float), st));
            run_pipe(d_ref_slots.ptr, 0, false, d_score_ref.ptr, d_sel_ids_ref.ptr, d_sel_cnt_ref.ptr,
                     d_out_ref.ptr, d_out_ref_g.ptr, d_q8_ref.ptr);
            run_pipe(d_cow_slots.ptr, q8_rs, true, d_score_cow.ptr, d_sel_ids_cow.ptr, d_sel_cnt_cow.ptr,
                     d_out_cow.ptr, d_out_cow_g.ptr, d_q8_cow.ptr);
            CK(cudaStreamSynchronize(st));

            const float diff_raw = max_abs_diff(d_out_ref.download(d_out_ref.count), d_out_cow.download(d_out_cow.count));
            const auto out_cow_g = d_out_cow_g.download(d_out_cow_g.count);
            const float diff_gated = max_abs_diff(d_out_ref_g.download(d_out_ref_g.count), out_cow_g);
            const auto q8_ref = d_q8_ref.download(q8_bytes);
            const auto q8_cow = d_q8_cow.download(q8_bytes);
            if (diff_raw > 1e-5f || diff_gated > 1e-5f ||
                (diff_gated == 0.0f && std::memcmp(q8_ref.data(), q8_cow.data(), q8_bytes) != 0)) {
                std::fprintf(stderr, "FAIL: strided CoW-2seg %s tc=%d diff_raw=%.3e diff_gated=%.3e\n",
                             label, (int) use_tc, diff_raw, diff_gated);
                std::exit(1);
            }

            // Verify neighboring layers in suffix slabs remain untouched sentinel 0xA5, and prefix slab is immutable.
            for (int s = 0; s < n_slots; ++s) {
                const auto tc_host = tail_c_slabs[(size_t) s].download(tail_c_slabs[(size_t) s].count);
                const auto ts_host = tail_s_slabs[(size_t) s].download(tail_s_slabs[(size_t) s].count);
                for (int row = 0; row < tail_caps[(size_t) s]; ++row) {
                    const uint8_t* cr = reinterpret_cast<const uint8_t*>(tc_host.data() + (size_t) row * q8_rs);
                    for (size_t c = 0; c < q8_rs; ++c) {
                        if (c >= codes_off && c < codes_off + 2u * (size_t) kv_dim) continue;
                        if (cr[c] != 0xA5u) {
                            std::fprintf(stderr, "FAIL: strided suffix codes neighbor layer corrupted in %s slot=%d\n",
                                         label, s);
                            std::exit(1);
                        }
                    }
                    const uint16_t* sr = ts_host.data() + (size_t) row * q8_ss;
                    for (size_t c = 0; c < q8_ss; ++c) {
                        if (c >= scales_off && c < scales_off + 2u * (size_t) nb_kv) continue;
                        if (sr[c] != 0xA5A5u) {
                            std::fprintf(stderr, "FAIL: strided suffix scales neighbor layer corrupted in %s slot=%d\n",
                                         label, s);
                            std::exit(1);
                        }
                    }
                }
            }
            const auto pfx_c_cur = pfx_c_slab.download(pfx_c_slab.count);
            const auto pfx_s_cur = pfx_s_slab.download(pfx_s_slab.count);
            const auto pfx_idx_cur = pfx_tight.idx_pool.download(pfx_tight.idx_pool.count);
            if (std::memcmp(pfx_c_snap.data(), pfx_c_cur.data(), pfx_c_snap.size()) != 0 ||
                std::memcmp(pfx_s_snap.data(), pfx_s_cur.data(), pfx_s_snap.size() * sizeof(uint16_t)) != 0 ||
                std::memcmp(pfx_idx_snap.data(), pfx_idx_cur.data(), pfx_idx_snap.size() * sizeof(float)) != 0) {
                std::fprintf(stderr, "FAIL: strided CoW-2seg prefix slab mutated in %s\n", label);
                std::exit(1);
            }

            if (test_graph) {
                DevBuf<float> d_out_g((size_t) n_rows * c_n_head * c_hd);
                DevBuf<uint8_t> d_q8_g(q8_bytes);
                cudaGraph_t graph = nullptr;
                cudaGraphExec_t exec = nullptr;
                CK(cudaStreamBeginCapture(st, cudaStreamCaptureModeThreadLocal));
                run_pipe(d_cow_slots.ptr, q8_rs, true, d_score_cow.ptr, d_sel_ids_cow.ptr, d_sel_cnt_cow.ptr,
                         nullptr, d_out_g.ptr, d_q8_g.ptr);
                CK(cudaStreamEndCapture(st, &graph));
                CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                const auto og1 = d_out_g.download(d_out_g.count);
                if (std::memcmp(out_cow_g.data(), og1.data(), og1.size() * sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL: strided CoW-2seg Graph replay 1 != eager in %s\n", label);
                    std::exit(1);
                }
                for (int r = 0; r < n_rows; ++r) {
                    h_at[(size_t) (2 * r)] += 1;
                    h_at[(size_t) (2 * r + 1)] += 1;
                }
                d_at.upload(h_at);
                run_pipe(d_ref_slots.ptr, 0, false, d_score_ref.ptr, d_sel_ids_ref.ptr, d_sel_cnt_ref.ptr,
                         nullptr, d_out_ref_g.ptr, d_q8_ref.ptr);
                CK(cudaGraphLaunch(exec, st));
                CK(cudaStreamSynchronize(st));
                if (max_abs_diff(d_out_ref_g.download(d_out_ref_g.count), d_out_g.download(d_out_g.count)) > 1e-5f) {
                    std::fprintf(stderr, "FAIL: strided CoW-2seg Graph replay 2 (+1) mismatch in %s\n", label);
                    std::exit(1);
                }
                CK(cudaGraphExecDestroy(exec));
                CK(cudaGraphDestroy(graph));
            }
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
            q4_qsa_v3_override(-1);
#endif
            std::printf("  PASS CoW-2seg strided %-12s q8_rs=%zu tc=%d graph=%d  raw=%.2e gated=%.2e\n",
                        label, q8_rs, (int) use_tc, (int) test_graph, diff_raw, diff_gated);
        };

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
        for (bool use_tc : {false, true}) {
#else
        for (bool use_tc : {false}) {
#endif
            run_strided_seg_case("seg-hd256", 16, 2, 256, 4, 128, 4, 512,
                                 {1024, 0, 1024, 0}, {3, 63, 192, 512}, {2, 1, 3, 2}, use_tc, true);
        }
        run_strided_seg_case("generic-128", 16, 2, 128, 2, 64, 4, 32,
                             {128, 0, 128, 0}, {3, 31, 95, 256}, {2, 1, 3, 2}, false, false);

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(STRATA_POLY_HAS_KV_COW)
        int dev = 0;
        CK(cudaGetDevice(&dev));
        cudaDeviceProp prop{};
        CK(cudaGetDeviceProperties(&prop, dev));
        if (prop.major >= 8) {
            struct ScopedStridedV3 {
                ScopedStridedV3() { q4_qsa_v3_override(1); q4_qsa_union_override(1); }
                ~ScopedStridedV3() { q4_qsa_union_override(-1); q4_qsa_v3_override(-1); }
            } v3_guard;

            const int p_hd = 256;
            const float p_scale = 1.0f / std::sqrt((float) p_hd);
            std::mt19937 rng(99123u);
            std::uniform_real_distribution<float> dist(-1.5f, 1.5f);

            struct StridedV3Case { int n_head, n_kv, n_rows, pfx_len, tail_len, sel_cap; };
            const StridedV3Case scases[] = {
                {16, 2,  32, 512, 512, 320},
                {16, 2, 128, 512, 512, 320},
                {32, 2,  32, 256, 256, 192},
            };
            for (const StridedV3Case& tc : scases) {
                const int total_len = tc.pfx_len + tc.tail_len;
                const int kv_dim = tc.n_kv * p_hd;
                const int nb_kv = kv_dim / 32;
                const size_t q8_rs = (size_t) attn_n * 2u * (size_t) kv_dim;
                const size_t q8_ss = q8_rs >> 5;
                const size_t codes_off = (size_t) layer_idx * 2u * (size_t) kv_dim;
                const size_t scales_off = (size_t) layer_idx * 2u * (size_t) nb_kv;

                SlotPools contig;
                alloc_slot_pool(contig, kQsaSegQ8_0, total_len, tc.n_kv, p_hd, false, 0, 0);
                DevBuf<int8_t> pfx_c((size_t) tc.pfx_len * q8_rs), tail_c((size_t) tc.tail_len * q8_rs);
                DevBuf<uint16_t> pfx_s((size_t) tc.pfx_len * q8_ss), tail_s((size_t) tc.tail_len * q8_ss);
                CK(cudaMemset(pfx_c.ptr, 0x5A, pfx_c.count * sizeof(int8_t)));
                CK(cudaMemset(pfx_s.ptr, 0x5A, pfx_s.count * sizeof(uint16_t)));
                CK(cudaMemset(tail_c.ptr, 0xA5, tail_c.count * sizeof(int8_t)));
                CK(cudaMemset(tail_s.ptr, 0xA5, tail_s.count * sizeof(uint16_t)));
                {
                    std::vector<float> hk((size_t) total_len * kv_dim), hv((size_t) total_len * kv_dim);
                    for (float& x : hk) x = dist(rng);
                    for (float& x : hv) x = dist(rng);
                    DevBuf<float> dk, dv;
                    dk.upload(hk);
                    dv.upload(hv);
                    fill_pool_rows(contig, kQsaSegQ8_0, dk.ptr, dv.ptr, 0, total_len, tc.n_kv, p_hd, st);
                    store_q8(dk.ptr, pfx_c.ptr + codes_off, pfx_s.ptr + scales_off, kv_dim, 0, tc.pfx_len, st, q8_rs);
                    store_q8(dv.ptr, pfx_c.ptr + codes_off + kv_dim, pfx_s.ptr + scales_off + nb_kv,
                             kv_dim, 0, tc.pfx_len, st, q8_rs);
                    store_q8(dk.ptr + (size_t) tc.pfx_len * kv_dim, tail_c.ptr + codes_off, tail_s.ptr + scales_off,
                             kv_dim, 0, tc.tail_len, st, q8_rs);
                    store_q8(dv.ptr + (size_t) tc.pfx_len * kv_dim, tail_c.ptr + codes_off + kv_dim,
                             tail_s.ptr + scales_off + nb_kv, kv_dim, 0, tc.tail_len, st, q8_rs);
                    CK(cudaStreamSynchronize(st));
                }
                const auto pfx_c_snap = pfx_c.download(pfx_c.count);
                const auto pfx_s_snap = pfx_s.download(pfx_s.count);

                std::vector<float> h_q((size_t) tc.n_rows * tc.n_head * p_hd);
                std::vector<float> h_qg((size_t) tc.n_rows * tc.n_head * 2 * p_hd);
                for (float& x : h_q) x = dist(rng);
                for (float& x : h_qg) x = dist(rng);
                DevBuf<float> d_q, d_qg;
                d_q.upload(h_q);
                d_qg.upload(h_qg);

                std::vector<int32_t> h_sel_ids((size_t) tc.n_rows * tc.sel_cap, -1);
                std::vector<int32_t> h_sel_cnt((size_t) tc.n_rows, 0);
                for (int r = 0; r < tc.n_rows; ++r) {
                    const int cnt = 37 + ((r * 29) % (tc.sel_cap - 37 + 1));
                    h_sel_cnt[(size_t) r] = cnt;
                    int32_t* dst = h_sel_ids.data() + (size_t) r * tc.sel_cap;
                    const int n_pfx = std::max(1, (cnt * (1 + (r % 3))) / 4);
                    for (int j = 0; j < n_pfx; ++j)
                        dst[j] = (j == n_pfx - 1) ? (tc.pfx_len - 1) : ((r * 13 + j * 3) % tc.pfx_len);
                    for (int j = n_pfx; j < cnt; ++j)
                        dst[j] = tc.pfx_len + ((j == n_pfx) ? 0 : ((r * 11 + j * 5) % tc.tail_len));
                }
                DevBuf<int32_t> d_sel_ids, d_sel_cnt;
                d_sel_ids.upload(h_sel_ids);
                d_sel_cnt.upload(h_sel_cnt);

                const size_t part_floats = 1024u * 1024u;
                DevBuf<float> d_part(part_floats);
                const size_t out_n = (size_t) tc.n_rows * tc.n_head * p_hd;
                const size_t q8_bytes = (size_t) tc.n_rows * ((size_t) tc.n_head * p_hd / 32) * 36;
                DevBuf<float> d_ref(out_n), d_cow(out_n), d_ref_g(out_n), d_cow_g(out_n), d_simt(out_n);
                DevBuf<uint8_t> d_q8_ref(q8_bytes), d_q8_cow(q8_bytes), d_q8_only(q8_bytes);

                const Kvq8 kq_ref{contig.k_q8.ptr, contig.k_sc.ptr, 0};
                const Kvq8 vq_ref{contig.v_q8.ptr, contig.v_sc.ptr, 0};
                const Kvq8 kq_tail{tail_c.ptr + codes_off, tail_s.ptr + scales_off, q8_rs};
                const Kvq8 vq_tail{tail_c.ptr + codes_off + kv_dim, tail_s.ptr + scales_off + nb_kv, q8_rs};
                QsaKv2Seg pfx{};
                pfx.pfx_len = tc.pfx_len;
                pfx.k = {pfx_c.ptr + codes_off, pfx_s.ptr + scales_off};
                pfx.v = {pfx_c.ptr + codes_off + kv_dim, pfx_s.ptr + scales_off + nb_kv};

                q4_qsa_union_override(0);
                const bool ok_ru = q4_qsa_attend_v3(
                    d_q.ptr, nullptr, nullptr, kq_ref, vq_ref, nullptr, nullptr,
                    d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_ref.ptr, d_part.ptr, part_floats,
                    p_hd, tc.n_head, tc.n_kv, tc.n_rows, p_scale, 0, st, nullptr, nullptr, total_len, nullptr);
                const bool ok_rg = q4_qsa_attend_v3(
                    d_q.ptr, nullptr, nullptr, kq_ref, vq_ref, nullptr, nullptr,
                    d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_ref_g.ptr, d_part.ptr, part_floats,
                    p_hd, tc.n_head, tc.n_kv, tc.n_rows, p_scale, 0, st, d_qg.ptr, d_q8_ref.ptr, total_len, nullptr);

                q4_qsa_union_override(1);
                const bool ok_cu = q4_qsa_attend_v3(
                    d_q.ptr, nullptr, nullptr, kq_tail, vq_tail, nullptr, nullptr,
                    d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_cow.ptr, d_part.ptr, part_floats,
                    p_hd, tc.n_head, tc.n_kv, tc.n_rows, p_scale, 0, st, nullptr, nullptr, total_len, &pfx);
                const bool ok_cg = q4_qsa_attend_v3(
                    d_q.ptr, nullptr, nullptr, kq_tail, vq_tail, nullptr, nullptr,
                    d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_cow_g.ptr, d_part.ptr, part_floats,
                    p_hd, tc.n_head, tc.n_kv, tc.n_rows, p_scale, 0, st, d_qg.ptr, d_q8_cow.ptr, total_len, &pfx);
                const bool ok_cq = q4_qsa_attend_v3(
                    d_q.ptr, nullptr, nullptr, kq_tail, vq_tail, nullptr, nullptr,
                    d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, nullptr, d_part.ptr, part_floats,
                    p_hd, tc.n_head, tc.n_kv, tc.n_rows, p_scale, 0, st, d_qg.ptr, d_q8_only.ptr, total_len, &pfx);
                CK(cudaStreamSynchronize(st));

                if (!ok_ru || !ok_rg || !ok_cu || !ok_cg || !ok_cq) {
                    std::fprintf(stderr, "FAIL: strided q4_qsa_attend_v3 2-seg returned false G=%d rows=%d\n",
                                 tc.n_head / tc.n_kv, tc.n_rows);
                    std::exit(1);
                }
                const auto ref_u = d_ref.download(out_n);
                const float du = max_abs_diff(ref_u, d_cow.download(out_n));
                const float dg = max_abs_diff(d_ref_g.download(out_n), d_cow_g.download(out_n));
                const auto qr = d_q8_ref.download(q8_bytes);
                const auto qc = d_q8_cow.download(q8_bytes);
                const auto qo = d_q8_only.download(q8_bytes);
                const bool q8_eq = (std::memcmp(qr.data(), qc.data(), q8_bytes) == 0) &&
                                   (std::memcmp(qr.data(), qo.data(), q8_bytes) == 0);
                if (du >= 1e-4f || dg >= 1e-4f || (dg == 0.0f && !q8_eq)) {
                    std::fprintf(stderr,
                                 "FAIL: strided q4_qsa_attend_v3 2-seg parity G=%d rows=%d raw=%.3e gated=%.3e q8=%d\n",
                                 tc.n_head / tc.n_kv, tc.n_rows, du, dg, (int) q8_eq);
                    std::exit(1);
                }

                // Also verify SIMT q4_qsa_attend 2-seg batch (m=32) & split-K (m=8) with strided q8_rs
                // against tight contiguous SIMT q4_qsa_attend (same FP32 arithmetic -> <= 1e-5f).
                if (tc.n_rows == 32 && tc.n_head == 16) {
                    q4_qsa_v3_override(0);
                    DevBuf<float> d_simt_ref(out_n);
                    q4_qsa_attend(d_q.ptr, nullptr, nullptr, kq_ref, vq_ref,
                                  d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_simt_ref.ptr, d_part.ptr, part_floats,
                                  p_hd, tc.n_head, tc.n_kv, tc.n_rows, p_scale, 0, st, nullptr);
                    q4_qsa_attend(d_q.ptr, nullptr, nullptr, kq_tail, vq_tail,
                                  d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_simt.ptr, d_part.ptr, part_floats,
                                  p_hd, tc.n_head, tc.n_kv, tc.n_rows, p_scale, 0, st, &pfx);
                    CK(cudaStreamSynchronize(st));
                    const float ds_batch = max_abs_diff(d_simt_ref.download(out_n), d_simt.download(out_n));

                    const size_t out8 = (size_t) 8 * tc.n_head * p_hd;
                    DevBuf<float> d_simt8_ref(out8), d_simt8(out8);
                    q4_qsa_attend(d_q.ptr, nullptr, nullptr, kq_ref, vq_ref,
                                  d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_simt8_ref.ptr, d_part.ptr, part_floats,
                                  p_hd, tc.n_head, tc.n_kv, 8, p_scale, 0, st, nullptr);
                    q4_qsa_attend(d_q.ptr, nullptr, nullptr, kq_tail, vq_tail,
                                  d_sel_ids.ptr, tc.sel_cap, d_sel_cnt.ptr, d_simt8.ptr, d_part.ptr, part_floats,
                                  p_hd, tc.n_head, tc.n_kv, 8, p_scale, 0, st, &pfx);
                    CK(cudaStreamSynchronize(st));
                    const float ds_split = max_abs_diff(d_simt8_ref.download(out8), d_simt8.download(out8));
                    q4_qsa_v3_override(1);
                    if (ds_batch > 1e-5f || ds_split > 1e-5f) {
                        std::fprintf(stderr, "FAIL: strided SIMT q4_qsa_attend 2-seg batch=%.3e split=%.3e\n",
                                     ds_batch, ds_split);
                        std::exit(1);
                    }
                }

                const auto pfx_c_cur = pfx_c.download(pfx_c.count);
                const auto pfx_s_cur = pfx_s.download(pfx_s.count);
                if (std::memcmp(pfx_c_snap.data(), pfx_c_cur.data(), pfx_c_snap.size()) != 0 ||
                    std::memcmp(pfx_s_snap.data(), pfx_s_cur.data(), pfx_s_snap.size() * sizeof(uint16_t)) != 0) {
                    std::fprintf(stderr, "FAIL: strided V3 prefill mutated prefix slab\n");
                    std::exit(1);
                }
                std::printf("  PASS CoW-2seg strided V3 prefill q8_rs=%zu G=%2d rows=%3d  raw=%.2e gated=%.2e q8=%d\n",
                            q8_rs, tc.n_head / tc.n_kv, tc.n_rows, du, dg, (int) q8_eq);
            }
        }
#endif
    }

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(STRATA_POLY_HAS_KV_COW)
    run_cow_v3_prefill_tests(st);
#endif

    if (run_bench) {
        run_cow_2seg_bench(st);
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(STRATA_POLY_HAS_KV_COW)
        run_cow_v3_prefill_bench(st);
#endif
    }
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = false;
    bool bench_only = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--bench") == 0) run_bench = true;
        else if (std::strcmp(argv[i], "--bench-only") == 0) { run_bench = true; bench_only = true; }
    }

    int dev = 0;
    CK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, dev));
    std::printf("multi_seg_batch_test on GPU %d: %s (sm_%d%d)\n", dev, prop.name, prop.major, prop.minor);

    // Blackwell sm_120 SMEM rule: pre-warm BEFORE any CUDA Graph capture!
    q4_seg_attn_warmup(dev);
    q4_multi_seg_attn_override(1);

    cudaStream_t st = nullptr;
    CK(cudaStreamCreateWithFlags(&st, cudaStreamNonBlocking));

    if (bench_only) {
        run_cow_2seg_bench(st);
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__) && defined(STRATA_POLY_HAS_KV_COW)
        run_cow_v3_prefill_bench(st);
#endif
        CK(cudaStreamDestroy(st));
        q4_multi_seg_attn_override(-1);
        return 0;
    }

    // Real Qwen4-35B-A3B geometry: n_head=32, n_kv=4 (G=8), hd=256, idx_heads=4, idx_dim=128, idx_block=4, top_blocks=512.
    const int n_head = 32, n_kv = 4, hd = 256;
    const int idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 512;

    // 1. All 4 KV formats across heterogeneous lengths {64, 512, 2048, 8192} + mixed 1..4 token windows + CUDA Graph.
    // Test FP32 attn_chunk_v2_seg path (<= 1e-5 parity vs exact FP32 stock reference) AND TC verify_attn_seg path!
#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    q4_qsa_v3_override(2);
#endif
    for (int mode : {kQsaSegFp16, kQsaSegQ8_0, kQsaSegQ4_0, kQsaSegNvfp4}) {
        // Dense single-slot & 4-slot heterogeneous (64, 512, 1024, 1920) with mixed 1..4 tokens/slot + Graph
        run_kv_and_attn_case(st, mode, 1, {64}, {1}, false, false, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);
        run_kv_and_attn_case(st, mode, 2, {64, 512}, {2, 3}, false, false, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);
        run_kv_and_attn_case(st, mode, 4, {64, 512, 1024, 1920}, {1, 2, 3, 4}, false, true, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);

        // Sparse/mixed heterogeneous {64, 512, 2048, 8192} (both short dense AND long QSA in ONE launch!) + Graph
        run_kv_and_attn_case(st, mode, 4, {64, 512, 2048, 8192}, {1, 2, 3, 4}, true, true, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);

        // 8-slot (--batch 8 --batch-mtp: 16 rows) and 16-slot (--batch 16: 16 rows) sparse heterogeneous
        run_kv_and_attn_case(st, mode, 8, {64, 256, 512, 1024, 2048, 3072, 4096, 8192},
                             {2, 2, 2, 2, 2, 2, 2, 2}, true, false, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);
        run_kv_and_attn_case(st, mode, 16,
                             {64, 128, 256, 384, 512, 768, 1024, 1536, 2048, 2560, 3072, 4096, 5120, 6144, 7168, 8192},
                             {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                             true, false, n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks);
    }

#if !defined(STRATA_USE_HIP) && !defined(__HIPCC__)
    // 1b. Tensor Core verify_attn_seg (STRATA_QSA_V3=1, G == 8) + CUDA Graph bit-exactness across all 4 KV formats.
    for (int mode : {kQsaSegFp16, kQsaSegQ8_0, kQsaSegQ4_0, kQsaSegNvfp4}) {
        run_kv_and_attn_case(st, mode, 4, {64, 512, 2048, 8192}, {1, 2, 3, 4}, true, true,
                             n_head, n_kv, hd, idx_heads, idx_dim, idx_block, top_blocks, true);
    }
#endif

    // 2. Non-256 head_dim generic fallback parity (hd=128, all 4 KV formats).
    for (int mode : {kQsaSegFp16, kQsaSegQ8_0, kQsaSegQ4_0, kQsaSegNvfp4}) {
        run_kv_and_attn_case(st, mode, 4, {32, 96, 160, 320}, {1, 2, 1, 2}, true, false,
                             16, 2, 128, 2, 64, 4, 32);
    }

    // 3. Fused multi-sequence GDN decode parity.
    run_gdn_seqs_test(st);

    // 4. 2-Segment Zero-Copy KV CoW parity (+ optional --bench microbenchmark).
    run_cow_2seg_tests(st, run_bench);

    CK(cudaStreamDestroy(st));
    q4_multi_seg_attn_override(-1);
    std::printf("ALL multi_seg_batch_test CHECKS PASSED\n");
    return 0;
}
