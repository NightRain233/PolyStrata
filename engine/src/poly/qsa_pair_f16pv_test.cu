// src/poly/qsa_pair_f16pv_test.cu - Target-silicon CUDA SM80+/SM120 L1 parity & guard suite for
// 3-CTA/SM FP16-acc PV paired NVFP4 QSA prompt attention (prompt_attn_pair_nvfp4_f16pv_kernel)
// vs stock FP32-acc prompt_attn_pair_nvfp4_kernel.
//
// Validates:
//   - q_scale in {0.001f, 0.05f, 1.0f, 3.0f} with 10x V outliers and flat softmax l ~ 2000
//   - All 4 <GATE, HAS_PFX> combinations (GATE=0/1, HAS_PFX=0/1)
//   - All output modes: FP32 out, fused GATE + q8_out (FP32 & BF16 qg), fused GATE + q8p_act (FP32 & BF16 qg)
//   - Odd rows (33, 65), rows=31 (stays on FP32 path 0-ULP), empty selections (n0=0 / n1=0 / both=0),
//     modular ring wrap (ring=1024), and override(0) / tier-default rollback.
#include "cuda_hw_topo.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "qwen4_qsa_pair_f16pv.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <vector>

using namespace strata::poly;

namespace {

void ck(cudaError_t e, const char* what) {
    if (e != cudaSuccess) {
        std::fprintf(stderr, "CUDA error (%s): %s\n", what, cudaGetErrorString(e));
        std::exit(1);
    }
}

void fail(const char* msg) {
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

inline uint16_t f32_to_bf16_host(float v) {
    uint32_t u = 0;
    std::memcpy(&u, &v, 4);
    if ((u & 0x7f800000u) == 0x7f800000u && (u & 0x007fffffu) != 0u) {
        return static_cast<uint16_t>((u >> 16) | 0x0040u);
    }
    return static_cast<uint16_t>((u + 0x00007fffu + ((u >> 16) & 1u)) >> 16);
}

template <typename T>
T* d_alloc(size_t count) {
    T* p = nullptr;
    ck(cudaMalloc(&p, std::max<size_t>(1, count) * sizeof(T)), "cudaMalloc");
    return p;
}

template <typename T>
T* d_upload(const std::vector<T>& h) {
    T* p = d_alloc<T>(h.size());
    if (!h.empty()) ck(cudaMemcpy(p, h.data(), h.size() * sizeof(T), cudaMemcpyHostToDevice), "H2D");
    return p;
}

template <typename T>
std::vector<T> d_download(const T* d, size_t n) {
    std::vector<T> h(n);
    if (n) ck(cudaMemcpy(h.data(), d, n * sizeof(T), cudaMemcpyDeviceToHost), "D2H");
    return h;
}

struct DiffStats {
    float max_abs = 0.0f;
    double rel_l2 = 0.0;
    double cos_sim = 1.0;
    int nans = 0;
};

DiffStats compare_vec(const std::vector<float>& got, const std::vector<float>& ref) {
    DiffStats s{};
    if (got.size() != ref.size()) fail("size mismatch in compare_vec");
    double diff_sq = 0.0, ref_sq = 0.0, got_sq = 0.0, dot = 0.0;
    for (size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i]) || !std::isfinite(ref[i])) {
            ++s.nans;
            continue;
        }
        const double g = static_cast<double>(got[i]);
        const double r = static_cast<double>(ref[i]);
        const double d = g - r;
        const float ad = static_cast<float>(std::fabs(d));
        if (ad > s.max_abs) s.max_abs = ad;
        diff_sq += d * d;
        ref_sq += r * r;
        got_sq += g * g;
        dot += g * r;
    }
    s.rel_l2 = (ref_sq > 0.0) ? std::sqrt(diff_sq / ref_sq) : std::sqrt(diff_sq);
    const double denom = std::sqrt(ref_sq * got_sq);
    s.cos_sim = (denom > 0.0) ? (dot / denom) : ((diff_sq == 0.0) ? 1.0 : 0.0);
    return s;
}

std::vector<float> dequant_q8_1_bytes(const std::vector<uint8_t>& bytes, size_t n_elems) {
    if (n_elems % 32 != 0) fail("dequant_q8_1_bytes: n_elems % 32 != 0");
    const size_t nb = n_elems / 32;
    if (bytes.size() < nb * 36) fail("dequant_q8_1_bytes: short buffer");
    std::vector<float> out(n_elems, 0.0f);
    for (size_t b = 0; b < nb; ++b) {
        const uint8_t* p = bytes.data() + b * 36;
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, p, 2);
        const float d = __half2float(__ushort_as_half(d_bits));
        const int8_t* qs = reinterpret_cast<const int8_t*>(p + 4);
        for (int j = 0; j < 32; ++j) out[b * 32 + j] = d * static_cast<float>(qs[j]);
    }
    return out;
}

std::vector<float> dequant_q8p_act_bytes(const std::vector<uint8_t>& buf, int rows, int cols) {
    const size_t code_bytes = (static_cast<size_t>(rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
    const int64_t sc_ld = prefill_q8::act_scale_ld(rows);
    const int nb = cols / 32;
    const int8_t* codes = reinterpret_cast<const int8_t*>(buf.data());
    const float* scales = reinterpret_cast<const float*>(buf.data() + code_bytes);
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        for (int b = 0; b < nb; ++b) {
            const float d = scales[static_cast<size_t>(b) * static_cast<size_t>(sc_ld) + static_cast<size_t>(r)];
            for (int j = 0; j < 32; ++j) {
                const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b * 32 + j);
                out[idx] = static_cast<float>(codes[idx]) * d;
            }
        }
    }
    return out;
}

struct Nvfp4Pool {
    int kv_rows = 0;
    int n_kv = 0;
    int dim = 0;
    uint8_t* d_k = nullptr;
    uint8_t* d_v = nullptr;
};

Nvfp4Pool make_nvfp4_pool_with_outliers(int kv_rows, int n_kv, int dim, std::mt19937& rng, cudaStream_t st) {
    Nvfp4Pool pool{kv_rows, n_kv, dim, nullptr, nullptr};
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    pool.d_k = d_alloc<uint8_t>(static_cast<size_t>(kv_rows) * row_b);
    pool.d_v = d_alloc<uint8_t>(static_cast<size_t>(kv_rows) * row_b);

    std::normal_distribution<float> nd(0.0f, 0.8f);
    constexpr int kChunk = 2048;
    const size_t chunk_f = static_cast<size_t>(kChunk) * static_cast<size_t>(n_kv) * static_cast<size_t>(dim);
    float* d_kf = d_alloc<float>(chunk_f);
    float* d_vf = d_alloc<float>(chunk_f);
    for (int r0 = 0; r0 < kv_rows; r0 += kChunk) {
        const int nr = std::min(kChunk, kv_rows - r0);
        const size_t nf = static_cast<size_t>(nr) * static_cast<size_t>(n_kv) * static_cast<size_t>(dim);
        std::vector<float> hk(nf), hv(nf);
        for (size_t i = 0; i < nf; ++i) {
            hk[i] = nd(rng);
            hv[i] = nd(rng) * ((i % 257u == 0u) ? 10.0f : 1.0f);  // 10x V outliers
        }
        ck(cudaMemcpyAsync(d_kf, hk.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D kf");
        ck(cudaMemcpyAsync(d_vf, hv.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D vf");
        q4_kv_store_nvfp4(d_kf, d_vf, pool.d_k, pool.d_v, n_kv, dim, r0, nr, st, 0);
        ck(cudaStreamSynchronize(st), "sync nvfp4 store");
    }
    cudaFree(d_kf);
    cudaFree(d_vf);
    return pool;
}

void build_sel(int rows, int sel_cap, int cell_limit, std::mt19937& rng,
               std::vector<int32_t>& h_ids, std::vector<int32_t>& h_cnt, bool with_empty_edges = false) {
    h_ids.assign(static_cast<size_t>(rows) * static_cast<size_t>(sel_cap), 0);
    h_cnt.assign(static_cast<size_t>(rows), 0);
    std::vector<int32_t> perm(static_cast<size_t>(cell_limit));
    std::iota(perm.begin(), perm.end(), 0);

    for (int pair = 0; pair < (rows + 1) / 2; ++pair) {
        const int q0 = pair * 2;
        const int q1 = q0 + 1;
        if (with_empty_edges && pair == 0) {
            // n0 == 0, n1 > 0
            h_cnt[q0] = 0;
            if (q1 < rows) {
                const int c1 = std::min(sel_cap, 129);
                h_cnt[q1] = c1;
                for (int i = 0; i < c1; ++i) h_ids[static_cast<size_t>(q1) * sel_cap + i] = i * 3;
            }
            continue;
        }
        if (with_empty_edges && pair == 1) {
            // n0 > 0, n1 == 0
            const int c0 = std::min(sel_cap, 137);
            h_cnt[q0] = c0;
            for (int i = 0; i < c0; ++i) h_ids[static_cast<size_t>(q0) * sel_cap + i] = 10 + i * 3;
            if (q1 < rows) h_cnt[q1] = 0;
            continue;
        }
        if (with_empty_edges && pair == 2) {
            // both 0
            h_cnt[q0] = 0;
            if (q1 < rows) h_cnt[q1] = 0;
            continue;
        }
        const int c0 = std::min(cell_limit, std::max(1, sel_cap - (pair % 4)));
        const int c1 = (q1 < rows) ? std::min(cell_limit, std::max(1, sel_cap - ((pair + 1) % 4))) : 0;
        const int need_max = std::min(cell_limit, c0 + c1);
        for (int i = 0; i < need_max; ++i) {
            const int j = i + static_cast<int>(rng() % static_cast<unsigned>(cell_limit - i));
            std::swap(perm[i], perm[j]);
        }
        std::vector<int32_t> s0(perm.begin(), perm.begin() + c0);
        std::sort(s0.begin(), s0.end());
        h_cnt[q0] = c0;
        std::memcpy(h_ids.data() + static_cast<size_t>(q0) * sel_cap, s0.data(), static_cast<size_t>(c0) * sizeof(int32_t));
        if (q1 < rows) {
            const int shared = std::min(std::min(c0, c1), (c0 * 4) / 5);
            const int take_uniq = std::min(c1 - shared, cell_limit - c0);
            const int take_shared = c1 - take_uniq;
            std::vector<int32_t> s1;
            s1.reserve(static_cast<size_t>(c1));
            s1.insert(s1.end(), perm.begin(), perm.begin() + take_shared);
            s1.insert(s1.end(), perm.begin() + c0, perm.begin() + c0 + take_uniq);
            std::sort(s1.begin(), s1.end());
            h_cnt[q1] = static_cast<int32_t>(s1.size());
            std::memcpy(h_ids.data() + static_cast<size_t>(q1) * sel_cap, s1.data(), s1.size() * sizeof(int32_t));
        }
    }
}

void test_enable_override_and_rollback() {
    cuda_detail::reset_active_cuda_tier_defaults();
    q4_qsa_pair_nvfp4_f16pv_override(-1);
    if (q4_qsa_pair_nvfp4_f16pv_enabled()) fail("default baseline must be OFF");

    cuda_detail::CudaTierDefaults d{};
    d.cuda_qsa_pair_nvfp4_f16pv = true;
    cuda_detail::set_active_cuda_tier_defaults(d);
    if (!q4_qsa_pair_nvfp4_f16pv_enabled()) fail("tier default ON failed");

    q4_qsa_pair_nvfp4_f16pv_override(0);
    if (q4_qsa_pair_nvfp4_f16pv_enabled()) fail("override(0) failed");

    cuda_detail::reset_active_cuda_tier_defaults();
    q4_qsa_pair_nvfp4_f16pv_override(1);
    if (!q4_qsa_pair_nvfp4_f16pv_enabled()) fail("override(1) failed");

    q4_qsa_pair_nvfp4_f16pv_override(-1);
    if (q4_qsa_pair_nvfp4_f16pv_enabled()) fail("reset to baseline failed");
    std::printf("[PASS] default-off, tier gate, and override contract\n");
}

void run_parity_matrix(const Nvfp4Pool& pool, int n_head, std::mt19937& rng, cudaStream_t st) {
    const int n_kv = pool.n_kv;
    const int dim = pool.dim;
    const int hq = n_head * dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, dim);

    // Split pool into 2-segment CoW prefix + suffix (pfx_len = 1536, sfx_len = kv_rows - 1536).
    const int pfx_len = 1536;
    const int sfx_len = pool.kv_rows - pfx_len;
    uint8_t* d_pk = d_alloc<uint8_t>(static_cast<size_t>(pfx_len) * row_b);
    uint8_t* d_pv = d_alloc<uint8_t>(static_cast<size_t>(pfx_len) * row_b);
    uint8_t* d_sk = d_alloc<uint8_t>(static_cast<size_t>(sfx_len) * row_b);
    uint8_t* d_sv = d_alloc<uint8_t>(static_cast<size_t>(sfx_len) * row_b);
    ck(cudaMemcpyAsync(d_pk, pool.d_k, static_cast<size_t>(pfx_len) * row_b, cudaMemcpyDeviceToDevice, st), "pk");
    ck(cudaMemcpyAsync(d_pv, pool.d_v, static_cast<size_t>(pfx_len) * row_b, cudaMemcpyDeviceToDevice, st), "pv");
    ck(cudaMemcpyAsync(d_sk, pool.d_k + static_cast<size_t>(pfx_len) * row_b, static_cast<size_t>(sfx_len) * row_b,
                       cudaMemcpyDeviceToDevice, st), "sk");
    ck(cudaMemcpyAsync(d_sv, pool.d_v + static_cast<size_t>(pfx_len) * row_b, static_cast<size_t>(sfx_len) * row_b,
                       cudaMemcpyDeviceToDevice, st), "sv");
    ck(cudaStreamSynchronize(st), "sync cow split");

#if defined(STRATA_POLY_HAS_KV_COW)
    QsaKv2Seg pfx{};
    pfx.k_nvfp4 = d_pk;
    pfx.v_nvfp4 = d_pv;
    pfx.pfx_len = pfx_len;
#endif

    q4_qsa_v3_override(1);
    q4_qsa_union_override(0);
    q4_qsa_pair_nvfp4_override(1);

    std::normal_distribution<float> nd(0.0f, 0.8f);

    auto run_case = [&](const char* tag, int rows, int sel_cap, float q_scale, bool has_pfx, int ring,
                        bool with_empty_edges, bool expect_exact_fp32) {
        const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        const size_t q8_b = static_cast<size_t>(rows) * strata::kernels::native_q8_1_bytes(hq);
        const size_t act_b = prefill_q8::act_bytes(rows, hq);

        std::vector<float> h_q(n_out), h_qg(n_out * 2u);
        std::vector<uint16_t> h_qg_bf16(n_out * 2u);
        for (float& x : h_q) x = nd(rng) * q_scale;
        for (size_t i = 0; i < h_qg.size(); ++i) {
            h_qg[i] = nd(rng);
            h_qg_bf16[i] = f32_to_bf16_host(h_qg[i]);
        }

        std::vector<int32_t> h_ids, h_cnt;
        build_sel(rows, sel_cap, pool.kv_rows, rng, h_ids, h_cnt, with_empty_edges);

        float* d_q = d_upload(h_q);
        float* d_qg_f32 = d_upload(h_qg);
        uint16_t* d_qg_bf16 = d_upload(h_qg_bf16);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_out_ref = d_alloc<float>(n_out);
        float* d_out_got = d_alloc<float>(n_out);
        uint8_t* d_q8_ref = d_alloc<uint8_t>(q8_b);
        uint8_t* d_q8_got = d_alloc<uint8_t>(q8_b);
        uint8_t* d_act_ref = d_alloc<uint8_t>(act_b);
        uint8_t* d_act_got = d_alloc<uint8_t>(act_b);

        const uint8_t* k_ptr = has_pfx ? d_sk : pool.d_k;
        const uint8_t* v_ptr = has_pfx ? d_sv : pool.d_v;
#if defined(STRATA_POLY_HAS_KV_COW)
        const QsaKv2Seg* pfx_p = has_pfx ? &pfx : nullptr;
#endif

        // Epilogue modes:
        //   0: GATE=0, FP32 out
        //   1: GATE=1 (FP32 qg), FP32 out + q8_out
        //   2: GATE=1 (BF16 qg), FP32 out + q8_out
        //   3: GATE=1 (FP32 qg), q8p_act (prefill_q8)
        //   4: GATE=1 (BF16 qg), q8p_act (prefill_q8)
        for (int mode = 0; mode < 5; ++mode) {
            const bool gate = (mode > 0);
            const bool qg_bf16 = (mode == 2 || mode == 4);
            const bool use_q8 = (mode == 1 || mode == 2);
            const bool use_q8p = (mode == 3 || mode == 4);
            const float* qg_ptr = !gate ? nullptr
                                : (qg_bf16 ? reinterpret_cast<const float*>(d_qg_bf16) : d_qg_f32);
            float* out_ref_p = use_q8p ? nullptr : d_out_ref;
            float* out_got_p = use_q8p ? nullptr : d_out_got;
            void* q8_ref_p = use_q8 ? static_cast<void*>(d_q8_ref) : nullptr;
            void* q8_got_p = use_q8 ? static_cast<void*>(d_q8_got) : nullptr;
            void* act_ref_p = use_q8p ? static_cast<void*>(d_act_ref) : nullptr;
            void* act_got_p = use_q8p ? static_cast<void*>(d_act_got) : nullptr;

            if (out_ref_p) {
                ck(cudaMemsetAsync(d_out_ref, 0x5a, n_out * sizeof(float), st), "z out_ref");
                ck(cudaMemsetAsync(d_out_got, 0x5a, n_out * sizeof(float), st), "z out_got");
            }
            if (q8_ref_p) {
                ck(cudaMemsetAsync(d_q8_ref, 0x5a, q8_b, st), "z q8_ref");
                ck(cudaMemsetAsync(d_q8_got, 0x5a, q8_b, st), "z q8_got");
            }
            if (act_ref_p) {
                ck(cudaMemsetAsync(d_act_ref, 0x5a, act_b, st), "z act_ref");
                ck(cudaMemsetAsync(d_act_got, 0x5a, act_b, st), "z act_got");
            }

            q4_qsa_pair_nvfp4_f16pv_override(0);
            const bool ok_ref = q4_qsa_attend_v3(
                d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, k_ptr, v_ptr, d_ids, sel_cap, d_cnt,
                out_ref_p, nullptr, 0, dim, n_head, n_kv, rows, scale, ring, st, qg_ptr, q8_ref_p, 0
#if defined(STRATA_POLY_HAS_KV_COW)
                , pfx_p
#endif
                , true, act_ref_p, use_q8p ? rows : 0, 0, qg_bf16);
            if (!ok_ref) fail("FP32-acc ref q4_qsa_attend_v3 returned false");

            q4_qsa_pair_nvfp4_f16pv_override(1);
            const bool ok_got = q4_qsa_attend_v3(
                d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, k_ptr, v_ptr, d_ids, sel_cap, d_cnt,
                out_got_p, nullptr, 0, dim, n_head, n_kv, rows, scale, ring, st, qg_ptr, q8_got_p, 0
#if defined(STRATA_POLY_HAS_KV_COW)
                , pfx_p
#endif
                , true, act_got_p, use_q8p ? rows : 0, 0, qg_bf16);
            if (!ok_got) fail("FP16-acc PV q4_qsa_attend_v3 returned false");

            if (use_q8p) {
                prefill_q8::zero_act_scale_tail(d_act_ref, rows, hq, st);
                prefill_q8::zero_act_scale_tail(d_act_got, rows, hq, st);
            }
            ck(cudaStreamSynchronize(st), "sync case");

            if (out_ref_p) {
                const auto rh = d_download(d_out_ref, n_out);
                const auto gh = d_download(d_out_got, n_out);
                if (expect_exact_fp32) {
                    if (std::memcmp(rh.data(), gh.data(), n_out * sizeof(float)) != 0) {
                        std::fprintf(stderr, "FAIL exact-fp32 [%s mode=%d]: mismatch\n", tag, mode);
                        std::exit(1);
                    }
                } else {
                    const auto ds = compare_vec(gh, rh);
                    if (ds.nans > 0 || ds.cos_sim < 0.9999 || ds.rel_l2 > 5e-3) {
                        std::fprintf(stderr,
                                     "FAIL out [%s mode=%d]: nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                                     tag, mode, ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
                        std::exit(1);
                    }
                }
            }
            if (q8_ref_p) {
                const auto rb = d_download(d_q8_ref, q8_b);
                const auto gb = d_download(d_q8_got, q8_b);
                if (expect_exact_fp32) {
                    if (std::memcmp(rb.data(), gb.data(), q8_b) != 0) {
                        std::fprintf(stderr, "FAIL exact-fp32 q8 [%s mode=%d]: mismatch\n", tag, mode);
                        std::exit(1);
                    }
                } else {
                    const auto ds = compare_vec(dequant_q8_1_bytes(gb, n_out), dequant_q8_1_bytes(rb, n_out));
                    if (ds.nans > 0 || ds.cos_sim < 0.9999 || ds.rel_l2 > 5e-3) {
                        std::fprintf(stderr,
                                     "FAIL q8_out [%s mode=%d]: nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                                     tag, mode, ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
                        std::exit(1);
                    }
                }
            }
            if (act_ref_p) {
                const auto rb = d_download(d_act_ref, act_b);
                const auto gb = d_download(d_act_got, act_b);
                if (expect_exact_fp32) {
                    if (std::memcmp(rb.data(), gb.data(), act_b) != 0) {
                        std::fprintf(stderr, "FAIL exact-fp32 q8p [%s mode=%d]: mismatch\n", tag, mode);
                        std::exit(1);
                    }
                } else {
                    const auto ds = compare_vec(dequant_q8p_act_bytes(gb, rows, hq), dequant_q8p_act_bytes(rb, rows, hq));
                    if (ds.nans > 0 || ds.cos_sim < 0.9999 || ds.rel_l2 > 5e-3) {
                        std::fprintf(stderr,
                                     "FAIL q8p_act [%s mode=%d]: nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                                     tag, mode, ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
                        std::exit(1);
                    }
                }
            }
        }

        cudaFree(d_q);
        cudaFree(d_qg_f32);
        cudaFree(d_qg_bf16);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_out_ref);
        cudaFree(d_out_got);
        cudaFree(d_q8_ref);
        cudaFree(d_q8_got);
        cudaFree(d_act_ref);
        cudaFree(d_act_got);
    };

    // 1. Stress q_scale across {0.001, 0.05, 1.0, 3.0} with 10x V outliers and flat l ~ 2000 (sel_cap=2051),
    //    covering both single-seg (HAS_PFX=0) and 2-seg CoW (HAS_PFX=1), odd rows=33 & 65, and empty selection edges.
    for (float qs : {0.001f, 0.05f, 1.0f, 3.0f}) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "qs%.3f_r33_1seg", qs);
        run_case(tag, 33, 2051, qs, false, 0, true, false);
#if defined(STRATA_POLY_HAS_KV_COW)
        std::snprintf(tag, sizeof(tag), "qs%.3f_r65_2seg", qs);
        run_case(tag, 65, 2051, qs, true, 0, true, false);
#endif
    }
    std::printf("[PASS] q_scale={0.001,0.05,1.0,3.0} x 10x V outliers x 1seg/2seg x odd rows={33,65} x 5 epilogues\n");

    // 2. Modular ring wrap (ring=1024, HAS_PFX=0, rows=48)
    run_case("ring1024_r48", 48, 2051, 1.0f, false, 1024, true, false);
    std::printf("[PASS] modular ring wrap (ring=1024, rows=48, 5 epilogues)\n");

    // 3. rows=31 MUST stay on FP32-acc path (0-ULP bit-exact match!)
    run_case("rows31_stays_fp32", 31, 2051, 0.001f, false, 0, false, true);
#if defined(STRATA_POLY_HAS_KV_COW)
    run_case("rows31_2seg_stays_fp32", 31, 2051, 0.001f, true, 0, false, true);
#endif
    std::printf("[PASS] rows=31 stays strictly on FP32-acc path (0-ULP)\n");

    // 4. Explicit override(0) GPU rollback even when tier default is ON (0-ULP vs baseline OFF)
    {
        constexpr int rows = 48;
        constexpr int sel_cap = 2051;
        const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        std::vector<float> h_q(n_out);
        for (float& x : h_q) x = nd(rng) * 0.001f;
        std::vector<int32_t> h_ids, h_cnt;
        build_sel(rows, sel_cap, pool.kv_rows, rng, h_ids, h_cnt, false);
        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_base = d_alloc<float>(n_out);
        float* d_rb = d_alloc<float>(n_out);

        cuda_detail::reset_active_cuda_tier_defaults();
        q4_qsa_pair_nvfp4_f16pv_override(-1);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v, d_ids, sel_cap, d_cnt,
                              d_base, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st))
            fail("rollback baseline ref returned false");

        cuda_detail::CudaTierDefaults d_on{};
        d_on.cuda_qsa_pair_nvfp4_f16pv = true;
        cuda_detail::set_active_cuda_tier_defaults(d_on);
        q4_qsa_pair_nvfp4_f16pv_override(0);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, pool.d_k, pool.d_v, d_ids, sel_cap, d_cnt,
                              d_rb, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st))
            fail("rollback override(0) returned false");
        ck(cudaStreamSynchronize(st), "sync rollback");
        const auto hb = d_download(d_base, n_out);
        const auto hr = d_download(d_rb, n_out);
        if (std::memcmp(hb.data(), hr.data(), n_out * sizeof(float)) != 0)
            fail("override(0) rollback did not stay 0-ULP identical to FP32-acc baseline");
        cuda_detail::reset_active_cuda_tier_defaults();
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_base);
        cudaFree(d_rb);
    }
    std::printf("[PASS] override(0) GPU rollback stays 0-ULP identical to FP32-acc baseline\n");

    // 5. Slow-rising monotone score ramp across 32 tiles/warp (al ~ 0.9993..0.9936, right at FP16
    //    rounding boundary) verifying numerator oh and denominator l stay locked with zero drift.
    {
        constexpr int rows = 32;
        constexpr int ramp_kv = 2048;
        const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        const size_t n_kv_f = static_cast<size_t>(ramp_kv) * static_cast<size_t>(n_kv) * static_cast<size_t>(dim);
        std::vector<float> hk(n_kv_f, 0.0f), hv(n_kv_f, 0.0f);
        for (int r = 0; r < ramp_kv; ++r) {
            const float kval = 0.05f + 0.0004f * static_cast<float>(r);
            for (int h = 0; h < n_kv; ++h) {
                const size_t base = (static_cast<size_t>(r) * n_kv + h) * dim;
                for (int d = 0; d < 16; ++d) hk[base + d] = kval;
                for (int d = 0; d < dim; ++d) {
                    hv[base + d] = 0.6f + 0.3f * std::sin(0.01f * static_cast<float>(r) + 0.1f * static_cast<float>(d));
                }
            }
        }
        uint8_t* d_rk = d_alloc<uint8_t>(static_cast<size_t>(ramp_kv) * row_b);
        uint8_t* d_rv = d_alloc<uint8_t>(static_cast<size_t>(ramp_kv) * row_b);
        float* d_kf = d_upload(hk);
        float* d_vf = d_upload(hv);
        q4_kv_store_nvfp4(d_kf, d_vf, d_rk, d_rv, n_kv, dim, 0, ramp_kv, st, 0);
        cudaFree(d_kf);
        cudaFree(d_vf);

        std::vector<float> h_q(n_out, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const float qv = (r < 16) ? 0.1f : 1.0f;  // al ~ 0.99936 (FP16 cliff) and ~ 0.9936
            for (int h = 0; h < n_head; ++h) {
                const size_t base = (static_cast<size_t>(r) * n_head + h) * dim;
                for (int d = 0; d < 16; ++d) h_q[base + d] = qv;
            }
        }
        std::vector<int32_t> h_ids(static_cast<size_t>(rows) * ramp_kv);
        std::vector<int32_t> h_cnt(rows, ramp_kv);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < ramp_kv; ++i) h_ids[static_cast<size_t>(r) * ramp_kv + i] = i;
        }
        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_ref = d_alloc<float>(n_out);
        float* d_got = d_alloc<float>(n_out);

        q4_qsa_pair_nvfp4_f16pv_override(0);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_rk, d_rv, d_ids, ramp_kv, d_cnt,
                              d_ref, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st))
            fail("slow-rising ramp ref returned false");
        q4_qsa_pair_nvfp4_f16pv_override(1);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_rk, d_rv, d_ids, ramp_kv, d_cnt,
                              d_got, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st))
            fail("slow-rising ramp f16pv returned false");
        ck(cudaStreamSynchronize(st), "sync slow-rising ramp");
        const auto ds = compare_vec(d_download(d_got, n_out), d_download(d_ref, n_out));
        if (ds.nans > 0 || ds.cos_sim < 0.9999 || ds.rel_l2 > 5e-3) {
            std::fprintf(stderr, "FAIL slow-rising ramp: nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                         ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
            std::exit(1);
        }
        cudaFree(d_rk);
        cudaFree(d_rv);
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_ref);
        cudaFree(d_got);
    }
    std::printf("[PASS] slow-rising score ramp (32 tiles/warp, unified FP16 rescale factor)\n");

    q4_qsa_pair_nvfp4_f16pv_override(-1);
    q4_qsa_pair_nvfp4_override(-1);
    q4_qsa_union_override(-1);
    q4_qsa_v3_override(-1);

    cudaFree(d_pk);
    cudaFree(d_pv);
    cudaFree(d_sk);
    cudaFree(d_sv);
}

// Standalone software NVFP4-G16 dequant (pure 16-entry E2M1 LUT + software UE4M3) directly from
// device-stored bytes, independent of GPU PTX / CUDA headers, to catch silent codegen corruption.
float ref_ue4m3_to_f32(uint8_t c) {
    if (c == 0u || c >= 0x7Fu) return 0.0f;
    if (c < 8u) return static_cast<float>(c) * (1.0f / 512.0f);
    return std::ldexp(1.0f + static_cast<float>(c & 7u) * 0.125f, static_cast<int>(c >> 3) - 7);
}

void ref_dequant_nvfp4_pool(const std::vector<uint8_t>& raw, int kv_rows, int n_kv, int dim,
                            std::vector<float>& out) {
    static constexpr float kE2M1Lut[16] = {
         0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
        -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
    };
    const size_t head_b = kv_nvfp4_bytes_per_head(dim);
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    const int packed_b = dim / 2;
    out.resize(static_cast<size_t>(kv_rows) * static_cast<size_t>(n_kv) * static_cast<size_t>(dim));
    for (int c = 0; c < kv_rows; ++c) {
        for (int h = 0; h < n_kv; ++h) {
            const uint8_t* src = raw.data() + static_cast<size_t>(c) * row_b + static_cast<size_t>(h) * head_b;
            float* dst = out.data() + (static_cast<size_t>(c) * n_kv + h) * dim;
            for (int d = 0; d < dim; ++d) {
                const uint8_t byte = src[d >> 1];
                const uint8_t nib = (d & 1) ? static_cast<uint8_t>(byte >> 4) : static_cast<uint8_t>(byte & 0xFu);
                const float sf = ref_ue4m3_to_f32(src[packed_b + (d >> 4)]);
                dst[d] = kE2M1Lut[nib] * sf;
            }
        }
    }
}

std::vector<float> cpu_ref_qsa_attention(const std::vector<float>& q, const std::vector<float>& k_deq,
                                         const std::vector<float>& v_deq, const std::vector<int32_t>& sel_ids,
                                         const std::vector<int32_t>& sel_cnt, int rows, int sel_cap,
                                         int n_head, int n_kv, int dim, float scale) {
    const int G = n_head / n_kv;
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(dim), 0.0f);
    std::vector<double> scores;
    std::vector<double> acc(static_cast<size_t>(dim), 0.0);
    for (int r = 0; r < rows; ++r) {
        const int cnt = sel_cnt[r];
        if (cnt <= 0) continue;
        const int32_t* ids = sel_ids.data() + static_cast<size_t>(r) * sel_cap;
        scores.resize(static_cast<size_t>(cnt));
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / G;
            const float* qp = q.data() + (static_cast<size_t>(r) * n_head + h) * dim;
            double m = -1e300;
            for (int i = 0; i < cnt; ++i) {
                const float* kp = k_deq.data() + (static_cast<size_t>(ids[i]) * n_kv + kvh) * dim;
                double dot = 0.0;
                for (int d = 0; d < dim; ++d) dot += static_cast<double>(qp[d]) * static_cast<double>(kp[d]);
                const double s = dot * static_cast<double>(scale);
                scores[i] = s;
                if (s > m) m = s;
            }
            std::fill(acc.begin(), acc.end(), 0.0);
            double l = 0.0;
            for (int i = 0; i < cnt; ++i) {
                const double w = std::exp(scores[i] - m);
                l += w;
                const float* vp = v_deq.data() + (static_cast<size_t>(ids[i]) * n_kv + kvh) * dim;
                for (int d = 0; d < dim; ++d) acc[d] += w * static_cast<double>(vp[d]);
            }
            const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
            float* op = out.data() + (static_cast<size_t>(r) * n_head + h) * dim;
            for (int d = 0; d < dim; ++d) op[d] = static_cast<float>(acc[d] * inv_l);
        }
    }
    return out;
}

void run_cpu_fp32_reference_checks(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int G = 8;
    constexpr int n_head = n_kv * G;
    constexpr int rows = 32;
    constexpr int kv_rows = 256;
    constexpr int sel_cap = 128;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const size_t row_b = kv_nvfp4_bytes_per_row(n_kv, dim);
    const size_t pool_b = static_cast<size_t>(kv_rows) * row_b;
    const size_t n_kv_f = static_cast<size_t>(kv_rows) * static_cast<size_t>(n_kv) * static_cast<size_t>(dim);
    const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(dim);

    auto verify_case = [&](const char* name, const std::vector<float>& h_q, const std::vector<float>& hk,
                           const std::vector<float>& hv, const std::vector<int32_t>& h_ids,
                           const std::vector<int32_t>& h_cnt) {
        uint8_t* d_k = d_alloc<uint8_t>(pool_b);
        uint8_t* d_v = d_alloc<uint8_t>(pool_b);
        float* d_kf = d_upload(hk);
        float* d_vf = d_upload(hv);
        q4_kv_store_nvfp4(d_kf, d_vf, d_k, d_v, n_kv, dim, 0, kv_rows, st, 0);
        ck(cudaStreamSynchronize(st), "sync cpu_ref nvfp4 store");
        cudaFree(d_kf);
        cudaFree(d_vf);

        // Dequantize the actual device-stored bytes on CPU with the pure software LUT.
        std::vector<float> k_deq, v_deq;
        ref_dequant_nvfp4_pool(d_download(d_k, pool_b), kv_rows, n_kv, dim, k_deq);
        ref_dequant_nvfp4_pool(d_download(d_v, pool_b), kv_rows, n_kv, dim, v_deq);
        const auto cpu_ref = cpu_ref_qsa_attention(h_q, k_deq, v_deq, h_ids, h_cnt,
                                                   rows, sel_cap, n_head, n_kv, dim, scale);

        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_out = d_alloc<float>(n_out);

        struct PathSpec {
            const char* label;
            int pair_ov;
            int f16pv_ov;
        };
        const PathSpec paths[] = {
            {"prompt_attn_warp", 0, 0},
            {"pair_nvfp4", 1, 0},
            {"pair_f16pv", 1, 1},
        };

        q4_qsa_v3_override(1);
        q4_qsa_union_override(0);
        for (const auto& p : paths) {
            ck(cudaMemsetAsync(d_out, 0x5a, n_out * sizeof(float), st), "z cpu_ref out");
            q4_qsa_pair_nvfp4_override(p.pair_ov);
            q4_qsa_pair_nvfp4_f16pv_override(p.f16pv_ov);
            if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_k, d_v, d_ids, sel_cap, d_cnt,
                                  d_out, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st)) {
                std::fprintf(stderr, "FAIL cpu_ref [%s/%s]: dispatch returned false\n", name, p.label);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync cpu_ref kernel");
            const auto ds = compare_vec(d_download(d_out, n_out), cpu_ref);
            if (ds.nans > 0 || ds.rel_l2 >= 2e-3 || ds.cos_sim <= 0.9999) {
                std::fprintf(stderr,
                             "FAIL cpu_ref [%s/%s]: nans=%d rel_l2=%.6e cos=%.8f max_abs=%.6e\n",
                             name, p.label, ds.nans, ds.rel_l2, ds.cos_sim, ds.max_abs);
                std::exit(1);
            }
            std::printf("  [OK] cpu_ref %-12s %-18s rel_l2=%.3e cos=%.7f max_abs=%.3e\n",
                        name, p.label, ds.rel_l2, ds.cos_sim, ds.max_abs);
        }

        q4_qsa_pair_nvfp4_f16pv_override(-1);
        q4_qsa_pair_nvfp4_override(-1);
        q4_qsa_union_override(-1);
        q4_qsa_v3_override(-1);
        cudaFree(d_k);
        cudaFree(d_v);
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_out);
    };

    // Case 1: Random Gaussian Q/K/V.
    {
        std::normal_distribution<float> nd(0.0f, 0.8f);
        std::vector<float> hk(n_kv_f), hv(n_kv_f), h_q(n_out);
        for (float& x : hk) x = nd(rng);
        for (float& x : hv) x = nd(rng);
        for (float& x : h_q) x = nd(rng);
        std::vector<int32_t> h_ids, h_cnt;
        build_sel(rows, sel_cap, kv_rows, rng, h_ids, h_cnt, false);
        verify_case("gaussian", h_q, hk, hv, h_ids, h_cnt);
    }

    // Case 2: Sharp-needle stress case (1 needle key with > +10 logit gap over 127 distractors).
    {
        std::normal_distribution<float> nd_dist(0.0f, 0.25f);
        std::normal_distribution<float> nd_val(0.0f, 1.0f);
        std::vector<float> hk(n_kv_f), hv(n_kv_f), h_q(n_out, 0.0f);
        for (float& x : hk) x = nd_dist(rng);
        for (float& x : hv) x = nd_val(rng);
        for (int r = 0; r < rows; ++r) {
            const int needle_c = 2 * r + 1;  // distinct needle cell in [1, 63]
            for (int kvh = 0; kvh < n_kv; ++kvh) {
                float* kp = hk.data() + (static_cast<size_t>(needle_c) * n_kv + kvh) * dim;
                double norm2 = 0.0;
                for (int d = 0; d < dim; ++d) {
                    kp[d] = nd_val(rng);
                    norm2 += static_cast<double>(kp[d]) * static_cast<double>(kp[d]);
                }
                // Target needle logit = +14.0 (distractor max < +3.0 => > +10 logit gap).
                const float q_gain = static_cast<float>((14.0 / static_cast<double>(scale)) / std::max(norm2, 1.0));
                for (int gh = 0; gh < G; ++gh) {
                    float* qp = h_q.data() + (static_cast<size_t>(r) * n_head + kvh * G + gh) * dim;
                    for (int d = 0; d < dim; ++d) qp[d] = kp[d] * q_gain;
                }
            }
        }
        std::vector<int32_t> h_ids(static_cast<size_t>(rows) * sel_cap);
        std::vector<int32_t> h_cnt(rows, sel_cap);
        for (int r = 0; r < rows; ++r) {
            for (int i = 0; i < sel_cap; ++i) h_ids[static_cast<size_t>(r) * sel_cap + i] = i;
        }
        verify_case("sharp_needle", h_q, hk, hv, h_ids, h_cnt);
    }

    // Case 3: Raw NVFP4 boundary stress covering all 16 E2M1 nibbles with subnormal UE4M3 scales
    // (0x01..0x07, down to 2^-9), max finite UE4M3 scales (0x7D..0x7E = 416..448, verifying folded
    // 2^7 scale bias 448*128 = 57344 <= 65504 does not overflow), and NaN sentinel 0x7F -> 0.
    {
        auto verify_raw_nvfp4 = [&](const char* name, int raw_sel, const uint8_t* sc_table, int sc_len,
                                    float q_gain) {
            constexpr int raw_kv = 32;
            const size_t raw_pool_b = static_cast<size_t>(raw_kv) * row_b;
            const size_t head_b = kv_nvfp4_bytes_per_head(dim);
            std::vector<uint8_t> h_k_raw(raw_pool_b, 0), h_v_raw(raw_pool_b, 0);
            for (int c = 0; c < raw_kv; ++c) {
                for (int h = 0; h < n_kv; ++h) {
                    uint8_t* kp = h_k_raw.data() + static_cast<size_t>(c) * row_b + static_cast<size_t>(h) * head_b;
                    uint8_t* vp = h_v_raw.data() + static_cast<size_t>(c) * row_b + static_cast<size_t>(h) * head_b;
                    for (int b = 0; b < dim / 2; ++b) {
                        const uint8_t n0 = static_cast<uint8_t>((c + h + 2 * b) & 15);
                        const uint8_t n1 = static_cast<uint8_t>((c * 3 + h + 2 * b + 1) & 15);
                        kp[b] = static_cast<uint8_t>(n0 | (n1 << 4));
                        vp[b] = static_cast<uint8_t>(((n0 ^ 5u) & 15u) | (((n1 ^ 9u) & 15u) << 4));
                    }
                    for (int sg = 0; sg < dim / 16; ++sg) {
                        kp[dim / 2 + sg] = sc_table[(c + h + sg) % sc_len];
                        vp[dim / 2 + sg] = sc_table[(c * 3 + h + sg + 1) % sc_len];
                    }
                }
            }
            std::vector<float> k_deq, v_deq;
            ref_dequant_nvfp4_pool(h_k_raw, raw_kv, n_kv, dim, k_deq);
            ref_dequant_nvfp4_pool(h_v_raw, raw_kv, n_kv, dim, v_deq);
            std::normal_distribution<float> nd(0.0f, q_gain);
            std::vector<float> h_q(n_out);
            for (float& x : h_q) x = nd(rng);
            std::vector<int32_t> h_ids(static_cast<size_t>(rows) * raw_sel);
            std::vector<int32_t> h_cnt(rows, raw_sel);
            for (int r = 0; r < rows; ++r) {
                for (int i = 0; i < raw_sel; ++i) h_ids[static_cast<size_t>(r) * raw_sel + i] = i;
            }
            const auto cpu_ref = cpu_ref_qsa_attention(h_q, k_deq, v_deq, h_ids, h_cnt,
                                                       rows, raw_sel, n_head, n_kv, dim, scale);
            uint8_t* d_k = d_upload(h_k_raw);
            uint8_t* d_v = d_upload(h_v_raw);
            float* d_q = d_upload(h_q);
            int32_t* d_ids = d_upload(h_ids);
            int32_t* d_cnt = d_upload(h_cnt);
            float* d_out = d_alloc<float>(n_out);
            q4_qsa_v3_override(1);
            q4_qsa_union_override(0);
            q4_qsa_pair_nvfp4_override(1);
            q4_qsa_pair_nvfp4_f16pv_override(1);
            if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{}, Kvq8{}, d_k, d_v, d_ids, raw_sel, d_cnt,
                                  d_out, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st)) {
                std::fprintf(stderr, "FAIL cpu_ref [%s]: dispatch returned false\n", name);
                std::exit(1);
            }
            ck(cudaStreamSynchronize(st), "sync raw nvfp4 boundary");
            const auto ds = compare_vec(d_download(d_out, n_out), cpu_ref);
            if (ds.nans > 0 || ds.rel_l2 >= 2e-3 || ds.cos_sim <= 0.9999) {
                std::fprintf(stderr, "FAIL cpu_ref [%s]: nans=%d rel_l2=%.6e cos=%.8f max_abs=%.6e\n",
                             name, ds.nans, ds.rel_l2, ds.cos_sim, ds.max_abs);
                std::exit(1);
            }
            std::printf("  [OK] cpu_ref %-12s %-18s rel_l2=%.3e cos=%.7f max_abs=%.3e\n",
                        name, "pair_f16pv", ds.rel_l2, ds.cos_sim, ds.max_abs);
            q4_qsa_pair_nvfp4_f16pv_override(-1);
            q4_qsa_pair_nvfp4_override(-1);
            q4_qsa_union_override(-1);
            q4_qsa_v3_override(-1);
            cudaFree(d_k);
            cudaFree(d_v);
            cudaFree(d_q);
            cudaFree(d_ids);
            cudaFree(d_cnt);
            cudaFree(d_out);
        };
        static constexpr uint8_t kSubScales[] = {0x01, 0x02, 0x03, 0x04, 0x05, 0x06, 0x07, 0x00, 0x7F};
        static constexpr uint8_t kMaxScales[] = {0x7E, 0x7D, 0x7C, 0x7E, 0x00, 0x7F};
        verify_raw_nvfp4("ue4m3_subnrm", 32, kSubScales, 9, 4.0f);
        verify_raw_nvfp4("ue4m3_max448", 16, kMaxScales, 6, 0.002f);
    }

    std::printf("[PASS] independent CPU FP32 reference parity (gaussian + sharp-needle + ue4m3 boundaries, rel_l2 < 2e-3, cos > 0.9999)\n");
}

void run_fp16_pair_checks(std::mt19937& rng, cudaStream_t st) {
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int n_head = n_kv * 8;
    constexpr int kv_rows = 2048;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));

    std::normal_distribution<float> nd(0.0f, 0.8f);
    const size_t n_kv_elems = static_cast<size_t>(kv_rows) * n_kv * dim;
    std::vector<uint16_t> h_k16(n_kv_elems), h_v16(n_kv_elems);
    std::vector<float> h_kf(n_kv_elems), h_vf(n_kv_elems);
    for (size_t i = 0; i < n_kv_elems; ++i) {
        const float kv = nd(rng);
        float vv = nd(rng);
        if ((i % 997u) == 0u) vv *= 10.0f;   // 10x V outliers
        const __half kh = __float2half_rn(kv);
        const __half vh = __float2half_rn(vv);
        h_k16[i] = __half_as_ushort(kh);
        h_v16[i] = __half_as_ushort(vh);
        h_kf[i] = __half2float(kh);
        h_vf[i] = __half2float(vh);
    }
    // Inject sharp-needle cell at index 37
    constexpr int kNeedle = 37;
    for (int h = 0; h < n_kv; ++h) {
        for (int d = 0; d < dim; ++d) {
            const float kv = ((d & 1) == 0 ? 1.5f : -1.5f);
            const float vv = 0.01f * static_cast<float>(d + 1) * ((h & 1) ? -1.0f : 1.0f);
            const __half kh = __float2half_rn(kv);
            const __half vh = __float2half_rn(vv);
            const size_t idx = ((size_t) kNeedle * n_kv + h) * dim + d;
            h_k16[idx] = __half_as_ushort(kh);
            h_v16[idx] = __half_as_ushort(vh);
            h_kf[idx] = __half2float(kh);
            h_vf[idx] = __half2float(vh);
        }
    }
    uint16_t* d_k = d_upload(h_k16);
    uint16_t* d_v = d_upload(h_v16);

    auto run_case = [&](const char* name, int rows, int sel_cap, int ring, float q_gain, bool sharp, int epilogue) {
        const size_t n_out = static_cast<size_t>(rows) * n_head * dim;
        std::normal_distribution<float> qd(0.0f, q_gain);
        std::vector<float> h_q(n_out);
        for (size_t i = 0; i < n_out; ++i) h_q[i] = qd(rng);
        if (sharp) {
            for (int r = 0; r < rows; ++r)
                for (int h = 0; h < n_head; ++h)
                    for (int d = 0; d < dim; ++d)
                        h_q[((size_t) r * n_head + h) * dim + d] = ((d & 1) == 0 ? 1.2f : -1.2f);
        }
        std::vector<int32_t> h_ids(static_cast<size_t>(rows) * sel_cap, 0);
        std::vector<int32_t> h_cnt(rows, 0);
        for (int r = 0; r < rows; ++r) {
            int cnt = sel_cap;
            if (r == 0 && rows >= 33) cnt = 0;
            else if (r == 1 && rows >= 33) cnt = 1;
            else if (r == 2 && rows >= 33) cnt = 0;
            else if (r == 3 && rows >= 33) cnt = 0;
            h_cnt[r] = cnt;
            const int base = (r / 2) * 3;
            for (int i = 0; i < cnt; ++i) {
                int cell = (ring > 0) ? (base + i * 2) : ((base + i) % kv_rows);
                if (sharp && i == 0) cell = kNeedle;
                h_ids[(size_t) r * sel_cap + i] = cell;
            }
            std::sort(h_ids.begin() + (size_t) r * sel_cap, h_ids.begin() + (size_t) r * sel_cap + cnt);
            int uniq = static_cast<int>(std::unique(h_ids.begin() + (size_t) r * sel_cap,
                                                    h_ids.begin() + (size_t) r * sel_cap + cnt) -
                                        (h_ids.begin() + (size_t) r * sel_cap));
            h_cnt[r] = uniq;
        }

        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_ref = d_alloc<float>(n_out);
        float* d_got = d_alloc<float>(n_out);

        std::vector<float> h_qg_f32;
        std::vector<uint16_t> h_qg_bf16;
        float* d_qg = nullptr;
        uint8_t* d_q8_ref = nullptr;
        uint8_t* d_q8_got = nullptr;
        uint8_t* d_q8p = nullptr;
        const bool use_gate = (epilogue > 0);
        const bool bf16_qg = (epilogue == 2 || epilogue == 4);
        const bool use_q8_out = (epilogue == 1 || epilogue == 2);
        const bool use_q8p = (epilogue == 3 || epilogue == 4);
        const size_t q8_bytes = (n_out / 32) * 36;
        const size_t q8p_bytes = prefill_q8::act_bytes(rows, n_head * dim);
        if (use_gate) {
            std::normal_distribution<float> gd(0.0f, 1.0f);
            h_qg_f32.resize(2 * n_out);
            for (float& x : h_qg_f32) x = gd(rng);
            if (bf16_qg) {
                h_qg_bf16.resize(2 * n_out);
                for (size_t i = 0; i < 2 * n_out; ++i) h_qg_bf16[i] = f32_to_bf16_host(h_qg_f32[i]);
                d_qg = reinterpret_cast<float*>(d_upload(h_qg_bf16));
            } else {
                d_qg = d_upload(h_qg_f32);
            }
            if (use_q8_out) {
                d_q8_ref = d_alloc<uint8_t>(q8_bytes);
                d_q8_got = d_alloc<uint8_t>(q8_bytes);
            }
            if (use_q8p) d_q8p = d_alloc<uint8_t>(q8p_bytes);
        }

        q4_qsa_v3_override(1);
        q4_qsa_union_override(0);
        // Reference: legacy prompt_attn_warp_kernel<KV3_FP16> (FP32-acc)
        q4_qsa_pair_fp16_f16pv_override(0);
        if (!q4_qsa_attend_v3(d_q, d_k, d_v, Kvq8{}, Kvq8{}, nullptr, nullptr, d_ids, sel_cap, d_cnt,
                              d_ref, nullptr, 0, dim, n_head, n_kv, rows, scale, ring, st,
                              d_qg, d_q8_ref, 32768
#if defined(STRATA_POLY_HAS_KV_COW)
                              , nullptr
#endif
                              , true, nullptr, 0, 0, bf16_qg)) {
            std::fprintf(stderr, "FAIL fp16 ref [%s]\n", name);
            std::exit(1);
        }
        // Candidate: new 3-CTA/SM 3-slot ring prompt_attn_pair_fp16_f16pv_kernel
        q4_qsa_pair_fp16_f16pv_override(1);
        if (!q4_qsa_attend_v3(d_q, d_k, d_v, Kvq8{}, Kvq8{}, nullptr, nullptr, d_ids, sel_cap, d_cnt,
                              d_got, nullptr, 0, dim, n_head, n_kv, rows, scale, ring, st,
                              d_qg, d_q8_got, 32768
#if defined(STRATA_POLY_HAS_KV_COW)
                              , nullptr
#endif
                              , true, d_q8p, use_q8p ? rows : 0, 0, bf16_qg)) {
            std::fprintf(stderr, "FAIL fp16 got [%s]\n", name);
            std::exit(1);
        }
        if (use_q8p) prefill_q8::zero_act_scale_tail(d_q8p, rows, n_head * dim, st);
        ck(cudaStreamSynchronize(st), "sync fp16 pair");

        const auto v_ref = d_download(d_ref, n_out);
        const auto v_got = d_download(d_got, n_out);
        const auto ds = compare_vec(v_got, v_ref);
        const double max_rel = (rows < 32) ? 0.0 : 2e-3;
        if (ds.nans > 0 || ds.rel_l2 > max_rel || ds.cos_sim < 0.9999) {
            std::fprintf(stderr, "FAIL fp16 pair [%s]: nans=%d rel_l2=%.6e cos=%.8f max_abs=%.6e\n",
                         name, ds.nans, ds.rel_l2, ds.cos_sim, ds.max_abs);
            std::exit(1);
        }
        if (ring == 0 && !use_gate && rows <= 64 && sel_cap <= 256) {
            const auto cpu_ref = cpu_ref_qsa_attention(h_q, h_kf, h_vf, h_ids, h_cnt,
                                                       rows, sel_cap, n_head, n_kv, dim, scale);
            const auto dc = compare_vec(v_got, cpu_ref);
            if (dc.nans > 0 || dc.rel_l2 >= 2e-3 || dc.cos_sim <= 0.9999) {
                std::fprintf(stderr, "FAIL fp16 cpu_ref [%s]: rel_l2=%.6e cos=%.8f\n",
                             name, dc.rel_l2, dc.cos_sim);
                std::exit(1);
            }
        }
        if (use_q8_out) {
            const auto dq_ref = dequant_q8_1_bytes(d_download(d_q8_ref, q8_bytes), n_out);
            const auto dq_got = dequant_q8_1_bytes(d_download(d_q8_got, q8_bytes), n_out);
            const auto dq = compare_vec(dq_got, dq_ref);
            if (dq.nans > 0 || dq.rel_l2 >= 8e-3 || dq.cos_sim <= 0.9998) {
                std::fprintf(stderr, "FAIL fp16 q8_out [%s]: rel_l2=%.6e cos=%.8f\n",
                             name, dq.rel_l2, dq.cos_sim);
                std::exit(1);
            }
        }
        if (use_q8p) {
            const auto dq_p = dequant_q8p_act_bytes(d_download(d_q8p, q8p_bytes), rows, n_head * dim);
            const auto dq = compare_vec(dq_p, v_ref);
            if (dq.nans > 0 || dq.rel_l2 >= 1.5e-2 || dq.cos_sim <= 0.9995) {
                std::fprintf(stderr, "FAIL fp16 q8p_act [%s]: rel_l2=%.6e cos=%.8f\n",
                             name, dq.rel_l2, dq.cos_sim);
                std::exit(1);
            }
        }
        std::printf("  [OK] fp16_pair %-18s rel_l2=%.3e cos=%.7f max_abs=%.3e\n",
                    name, ds.rel_l2, ds.cos_sim, ds.max_abs);

        q4_qsa_pair_fp16_f16pv_override(-1);
        q4_qsa_union_override(-1);
        q4_qsa_v3_override(-1);
        cudaFree(d_q);
        cudaFree(d_ids);
        cudaFree(d_cnt);
        cudaFree(d_ref);
        cudaFree(d_got);
        if (d_qg) cudaFree(d_qg);
        if (d_q8_ref) cudaFree(d_q8_ref);
        if (d_q8_got) cudaFree(d_q8_got);
        if (d_q8p) cudaFree(d_q8p);
    };

    run_case("cpu_ref_gauss", 34, 128, 0, 0.8f, false, 0);
    run_case("cpu_ref_needle", 34, 128, 0, 1.0f, true, 0);
    run_case("flat_2000_outl", 33, 2000, 0, 0.001f, false, 0);
    run_case("odd65_q8_f32", 65, 256, 0, 1.0f, false, 1);
    run_case("odd33_q8_bf16", 33, 256, 0, 1.0f, false, 2);
    run_case("odd35_q8p_f32", 35, 256, 0, 1.0f, false, 3);
    run_case("odd35_q8p_bf16", 35, 256, 0, 1.0f, false, 4);
    run_case("ring1024_r48", 48, 256, 1024, 1.0f, false, 3);
    run_case("rows31_legacy", 31, 128, 0, 1.0f, false, 0);

    cudaFree(d_k);
    cudaFree(d_v);
    std::printf("[PASS] 3-CTA/SM 3-slot ring paired FP16 QSA (cpu_ref + sharp-needle + 2000 flat + 5 epilogues + ring + rows=31 rollback)\n");
}

}  // namespace

int main() {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        std::printf("SKIP: no CUDA GPU available\n");
        return 77;
    }
    int dev = 0;
    ck(cudaGetDevice(&dev), "cudaGetDevice");
    cudaDeviceProp prop{};
    ck(cudaGetDeviceProperties(&prop, dev), "cudaGetDeviceProperties");
    std::printf("poly_qsa_pair_f16pv_test on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 8) {
        std::printf("SKIP: requires SM80+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }

    test_enable_override_and_rollback();

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    std::mt19937 rng(20261230u);

    run_cpu_fp32_reference_checks(rng, st);
    run_fp16_pair_checks(rng, st);

    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int n_head = n_kv * 8;
    constexpr int kv_rows = 4096;
    Nvfp4Pool pool = make_nvfp4_pool_with_outliers(kv_rows, n_kv, dim, rng, st);

    run_parity_matrix(pool, n_head, rng, st);

    cudaFree(pool.d_k);
    cudaFree(pool.d_v);
    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("poly_qsa_pair_f16pv_test: ALL PASS\n");
    return 0;
}
