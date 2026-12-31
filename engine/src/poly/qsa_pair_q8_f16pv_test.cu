// src/poly/qsa_pair_q8_f16pv_test.cu - Target-silicon CUDA SM80+/SM89/SM120 L1 parity & guard suite
// for 3-CTA/SM half-HD FP16-acc PV paired Q8_0 QSA prompt attention (prompt_attn_pair_q8_f16pv_kernel)
// vs stock FP32-acc prompt_attn_pair_q8_kernel.
//
// Validates:
//   - Default-off, tier gate, override(0/1/-1), and 0-ULP GPU rollback
//   - Direct dispatcher fail-closed checks (rows<32, bad dims, unaligned/null ptrs, bad strides/q8p/pfx)
//   - Parity across rows={32, 33, 64, 128}, sel_count edges (0, 1, 2048), HAS_PFX={false, true} straddling
//     pfx_len, modular ring wrap (ring=1024), strided Kvq8::rs, and all 5 epilogue modes
//     (GATE=false, GATE FP32/BF16 + q8_out, GATE FP32/BF16 + q8p_act with non-zero q8p_row_off)
//   - All 6 adversarial stress regimes (Normal, Flat/ReAnchor, Sharp+15x QOutlier, VerySharp,
//     Slow-Rising Monotone Ramp at FP16 cliff, Non-Finite FP16 Scales + Large V Scales shift>0)
//     strictly verifying rel_l2 < 2e-3 and 0 NaNs.
#include "cuda_hw_topo.hpp"
#include "prefill_q8_gemm.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_qsa_pair_q8_f16pv.hpp"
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

inline uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, sizeof(bits));
    return bits;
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

std::vector<float> dequant_q8p_act_rows(const std::vector<uint8_t>& buf, int total_rows, int row_off, int rows,
                                        int cols) {
    const size_t code_bytes = (static_cast<size_t>(total_rows) * static_cast<size_t>(cols) + 15u) & ~size_t(15u);
    const int64_t sc_ld = prefill_q8::act_scale_ld(total_rows);
    const int nb = cols / 32;
    const int8_t* codes = reinterpret_cast<const int8_t*>(buf.data());
    const float* scales = reinterpret_cast<const float*>(buf.data() + code_bytes);
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(cols), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const int gr = row_off + r;
        for (int b = 0; b < nb; ++b) {
            const float d = scales[static_cast<size_t>(b) * static_cast<size_t>(sc_ld) + static_cast<size_t>(gr)];
            for (int j = 0; j < 32; ++j) {
                const size_t src_idx = static_cast<size_t>(gr) * static_cast<size_t>(cols) + static_cast<size_t>(b * 32 + j);
                const size_t dst_idx = static_cast<size_t>(r) * static_cast<size_t>(cols) + static_cast<size_t>(b * 32 + j);
                out[dst_idx] = static_cast<float>(codes[src_idx]) * d;
            }
        }
    }
    return out;
}

struct Q8Pool {
    int kv_rows = 0;
    int n_kv = 0;
    int dim = 0;
    size_t rs = 0;
    int8_t* d_kc = nullptr;
    uint16_t* d_ks = nullptr;
    int8_t* d_vc = nullptr;
    uint16_t* d_vs = nullptr;

    Kvq8 kq8() const { return Kvq8{d_kc, d_ks, rs}; }
    Kvq8 vq8() const { return Kvq8{d_vc, d_vs, rs}; }
};

Q8Pool make_q8_pool(int kv_rows, int n_kv, int dim, std::mt19937& rng, cudaStream_t st,
                    bool v_outliers = true, size_t rs = 0) {
    Q8Pool pool{kv_rows, n_kv, dim, rs, nullptr, nullptr, nullptr, nullptr};
    const size_t cs = rs ? rs : static_cast<size_t>(n_kv) * static_cast<size_t>(dim);
    const size_t ss = cs >> 5;
    pool.d_kc = d_alloc<int8_t>(static_cast<size_t>(kv_rows) * cs);
    pool.d_ks = d_alloc<uint16_t>(static_cast<size_t>(kv_rows) * ss);
    pool.d_vc = d_alloc<int8_t>(static_cast<size_t>(kv_rows) * cs);
    pool.d_vs = d_alloc<uint16_t>(static_cast<size_t>(kv_rows) * ss);
    ck(cudaMemsetAsync(pool.d_kc, 0, static_cast<size_t>(kv_rows) * cs, st), "z kc");
    ck(cudaMemsetAsync(pool.d_ks, 0, static_cast<size_t>(kv_rows) * ss * 2, st), "z ks");
    ck(cudaMemsetAsync(pool.d_vc, 0, static_cast<size_t>(kv_rows) * cs, st), "z vc");
    ck(cudaMemsetAsync(pool.d_vs, 0, static_cast<size_t>(kv_rows) * ss * 2, st), "z vs");

    std::normal_distribution<float> nd(0.0f, 0.7f);
    constexpr int kChunk = 2048;
    const int kvw = n_kv * dim;
    const size_t chunk_f = static_cast<size_t>(kChunk) * static_cast<size_t>(kvw);
    float* d_kf = d_alloc<float>(chunk_f);
    float* d_vf = d_alloc<float>(chunk_f);
    for (int r0 = 0; r0 < kv_rows; r0 += kChunk) {
        const int nr = std::min(kChunk, kv_rows - r0);
        const size_t nf = static_cast<size_t>(nr) * static_cast<size_t>(kvw);
        std::vector<float> hk(nf), hv(nf);
        for (size_t i = 0; i < nf; ++i) {
            hk[i] = nd(rng);
            hv[i] = nd(rng) * ((v_outliers && (i % 257u == 0u)) ? 10.0f : 1.0f);
        }
        ck(cudaMemcpyAsync(d_kf, hk.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D kf");
        ck(cudaMemcpyAsync(d_vf, hv.data(), nf * sizeof(float), cudaMemcpyHostToDevice, st), "H2D vf");
        store_q8(d_kf, pool.d_kc, pool.d_ks, kvw, r0, nr, st, rs);
        store_q8(d_vf, pool.d_vc, pool.d_vs, kvw, r0, nr, st, rs);
        ck(cudaStreamSynchronize(st), "sync q8 store");
    }
    cudaFree(d_kf);
    cudaFree(d_vf);
    return pool;
}

void free_q8_pool(Q8Pool& p) {
    cudaFree(p.d_kc);
    cudaFree(p.d_ks);
    cudaFree(p.d_vc);
    cudaFree(p.d_vs);
    p.d_kc = p.d_vc = nullptr;
    p.d_ks = p.d_vs = nullptr;
}

void build_sel(int rows, int sel_cap, int cell_limit, std::mt19937& rng,
               std::vector<int32_t>& h_ids, std::vector<int32_t>& h_cnt, bool with_edges = false) {
    h_ids.assign(static_cast<size_t>(rows) * static_cast<size_t>(sel_cap), 0);
    h_cnt.assign(static_cast<size_t>(rows), 0);
    std::vector<int32_t> perm(static_cast<size_t>(cell_limit));
    std::iota(perm.begin(), perm.end(), 0);

    for (int pair = 0; pair < (rows + 1) / 2; ++pair) {
        const int q0 = pair * 2;
        const int q1 = q0 + 1;
        if (with_edges && pair == 0) {
            // sel_count = 0 vs > 0
            h_cnt[q0] = 0;
            if (q1 < rows) {
                const int c1 = std::min(sel_cap, 129);
                h_cnt[q1] = c1;
                for (int i = 0; i < c1; ++i) h_ids[static_cast<size_t>(q1) * sel_cap + i] = i * 3;
            }
            continue;
        }
        if (with_edges && pair == 1) {
            // > 0 vs sel_count = 0
            const int c0 = std::min(sel_cap, 137);
            h_cnt[q0] = c0;
            for (int i = 0; i < c0; ++i) h_ids[static_cast<size_t>(q0) * sel_cap + i] = 10 + i * 3;
            if (q1 < rows) h_cnt[q1] = 0;
            continue;
        }
        if (with_edges && pair == 2) {
            // both 0
            h_cnt[q0] = 0;
            if (q1 < rows) h_cnt[q1] = 0;
            continue;
        }
        if (with_edges && pair == 3) {
            // sel_count = 1 vs sel_count = 1 (crossing prefix boundary when pfx_len=1536)
            h_cnt[q0] = 1;
            h_ids[static_cast<size_t>(q0) * sel_cap] = std::min(cell_limit - 1, 1535);
            if (q1 < rows) {
                h_cnt[q1] = 1;
                h_ids[static_cast<size_t>(q1) * sel_cap] = std::min(cell_limit - 1, 1536);
            }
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
        std::memcpy(h_ids.data() + static_cast<size_t>(q0) * sel_cap, s0.data(), static_cast<size_t>(c0) * 4);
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
            std::memcpy(h_ids.data() + static_cast<size_t>(q1) * sel_cap, s1.data(), s1.size() * 4);
        }
    }
}

void test_enable_override_and_rollback() {
    cuda_detail::reset_active_cuda_tier_defaults();
    q4_qsa_pair_q8_f16pv_override(-1);
    if (q4_qsa_pair_q8_f16pv_enabled()) fail("default baseline must be OFF");

    cuda_detail::CudaTierDefaults d{};
    d.cuda_qsa_pair_q8_f16pv = true;
    cuda_detail::set_active_cuda_tier_defaults(d);
    if (!q4_qsa_pair_q8_f16pv_enabled()) fail("tier default ON failed");

    q4_qsa_pair_q8_f16pv_override(0);
    if (q4_qsa_pair_q8_f16pv_enabled()) fail("override(0) failed");

    cuda_detail::reset_active_cuda_tier_defaults();
    q4_qsa_pair_q8_f16pv_override(1);
    if (!q4_qsa_pair_q8_f16pv_enabled()) fail("override(1) failed");

    q4_qsa_pair_q8_f16pv_override(-1);
    if (q4_qsa_pair_q8_f16pv_enabled()) fail("reset to baseline failed");
    std::printf("[PASS] default-off, tier gate, and override contract\n");
}

void test_fail_closed_dispatch(int dev, cudaStream_t st) {
    alignas(16) float f_buf[16] = {};
    alignas(16) int8_t i8_buf[64] = {};
    alignas(16) uint16_t u16_buf[32] = {};
    alignas(16) int32_t i32_buf[16] = {};

    QsaPairQ8F16PvArgs base{};
    base.q = f_buf;
    base.k_qs = i8_buf;
    base.k_sc = u16_buf;
    base.v_qs = i8_buf;
    base.v_sc = u16_buf;
    base.q8_cs = 512;
    base.q8_ss = 16;
    base.sel_ids = i32_buf;
    base.sel_count = i32_buf;
    base.sel_cap = 16;
    base.rows = 32;
    base.n_head = 16;
    base.n_kv = 2;
    base.ring = 0;
    base.scale_log2 = 0.09f;
    base.out = f_buf;

    auto expect_false = [&](const QsaPairQ8F16PvArgs& a, bool has_pfx, int d_idx, const char* what) {
        if (q4_qsa_dispatch_pair_q8_f16pv(a, has_pfx, d_idx, st)) {
            std::fprintf(stderr, "FAIL fail-closed (%s): expected false\n", what);
            std::exit(1);
        }
        if (cudaGetLastError() != cudaSuccess) fail("unexpected CUDA error after fail-closed return");
    };

    expect_false(base, false, -1, "dev<0");
    expect_false(base, false, 64, "dev>=64");

    { auto a = base; a.rows = 31; expect_false(a, false, dev, "rows<32"); }
    { auto a = base; a.n_kv = 0; expect_false(a, false, dev, "n_kv<=0"); }
    { auto a = base; a.n_head = 0; expect_false(a, false, dev, "n_head<=0"); }
    { auto a = base; a.n_head = 12; expect_false(a, false, dev, "n_head!=8*n_kv"); }
    { auto a = base; a.sel_cap = 0; expect_false(a, false, dev, "sel_cap<=0"); }
    { auto a = base; a.ring = -1; expect_false(a, false, dev, "ring<0"); }
    { auto a = base; a.q = nullptr; expect_false(a, false, dev, "null q"); }
    { auto a = base; a.q = f_buf + 1; expect_false(a, false, dev, "unaligned q"); }
    { auto a = base; a.sel_ids = nullptr; expect_false(a, false, dev, "null sel_ids"); }
    { auto a = base; a.sel_count = nullptr; expect_false(a, false, dev, "null sel_count"); }
    { auto a = base; a.k_qs = nullptr; expect_false(a, false, dev, "null k_qs"); }
    { auto a = base; a.k_qs = i8_buf + 1; expect_false(a, false, dev, "unaligned k_qs"); }
    { auto a = base; a.k_sc = u16_buf + 1; expect_false(a, false, dev, "unaligned k_sc"); }
    { auto a = base; a.v_qs = i8_buf + 1; expect_false(a, false, dev, "unaligned v_qs"); }
    { auto a = base; a.v_sc = u16_buf + 1; expect_false(a, false, dev, "unaligned v_sc"); }
    { auto a = base; a.q8_cs = 256; a.q8_ss = 8; expect_false(a, false, dev, "q8_cs<n_kv*256"); }
    { auto a = base; a.q8_cs = 512; a.q8_ss = 15; expect_false(a, false, dev, "q8_ss!=q8_cs>>5"); }
    { auto a = base; a.q8_cs = 544; a.q8_ss = 17; expect_false(a, false, dev, "q8_ss%8!=0"); }
    { auto a = base; a.out = f_buf + 1; expect_false(a, false, dev, "unaligned out"); }
    { auto a = base; a.qg = f_buf + 1; expect_false(a, false, dev, "unaligned qg"); }
    { auto a = base; a.q8_out = i8_buf; expect_false(a, false, dev, "q8_out without qg"); }
    { auto a = base; a.q8p_codes = i8_buf; a.q8p_scales = f_buf; a.q8p_sc_ld = 128; expect_false(a, false, dev, "q8p without qg"); }
    { auto a = base; a.qg = f_buf; a.q8_out = i8_buf; a.q8p_codes = i8_buf; a.q8p_scales = f_buf; a.q8p_sc_ld = 128; expect_false(a, false, dev, "q8p + q8_out"); }
    { auto a = base; a.qg = f_buf; a.q8p_codes = i8_buf + 1; a.q8p_scales = f_buf; a.q8p_sc_ld = 128; expect_false(a, false, dev, "unaligned q8p_codes"); }
    { auto a = base; a.qg = f_buf; a.q8p_codes = i8_buf; a.q8p_scales = f_buf; a.q8p_sc_ld = 31; expect_false(a, false, dev, "q8p_sc_ld<rows"); }
    { auto a = base; a.qg = f_buf; a.q8p_codes = i8_buf; a.q8p_scales = f_buf; a.q8p_row_off = -1; a.q8p_sc_ld = 128; expect_false(a, false, dev, "q8p_row_off<0"); }
    { auto a = base; a.pfx_len = 0; a.pfx_k_qs = i8_buf; a.pfx_k_sc = u16_buf; a.pfx_v_qs = i8_buf; a.pfx_v_sc = u16_buf; expect_false(a, true, dev, "pfx_len<=0"); }
    { auto a = base; a.pfx_len = 64; a.ring = 1024; a.pfx_k_qs = i8_buf; a.pfx_k_sc = u16_buf; a.pfx_v_qs = i8_buf; a.pfx_v_sc = u16_buf; expect_false(a, true, dev, "pfx+ring"); }
    { auto a = base; a.pfx_len = 64; a.pfx_k_qs = i8_buf + 1; a.pfx_k_sc = u16_buf; a.pfx_v_qs = i8_buf; a.pfx_v_sc = u16_buf; expect_false(a, true, dev, "unaligned pfx_k_qs"); }
    { auto a = base; a.pfx_len = 64; a.pfx_k_qs = i8_buf; a.pfx_k_sc = u16_buf; a.pfx_v_qs = i8_buf; a.pfx_v_sc = nullptr; expect_false(a, true, dev, "null pfx_v_sc"); }

    std::printf("[PASS] direct dispatcher fail-closed guards (31 checks)\n");
}

void run_parity_and_stress_suite(const Q8Pool& pool, int n_head, std::mt19937& rng, cudaStream_t st) {
    const int n_kv = pool.n_kv;
    const int dim = pool.dim;
    const int hq = n_head * dim;
    const float scale = 1.0f / std::sqrt(static_cast<float>(dim));
    const size_t cs = pool.rs ? pool.rs : static_cast<size_t>(n_kv) * static_cast<size_t>(dim);
    const size_t ss = cs >> 5;

    // Split pool into 2-segment CoW prefix + suffix (pfx_len = 1536).
    const int pfx_len = 1536;
    const int sfx_len = pool.kv_rows - pfx_len;
    Q8Pool pfx_pool{pfx_len, n_kv, dim, pool.rs,
                    d_alloc<int8_t>(static_cast<size_t>(pfx_len) * cs),
                    d_alloc<uint16_t>(static_cast<size_t>(pfx_len) * ss),
                    d_alloc<int8_t>(static_cast<size_t>(pfx_len) * cs),
                    d_alloc<uint16_t>(static_cast<size_t>(pfx_len) * ss)};
    Q8Pool sfx_pool{sfx_len, n_kv, dim, pool.rs,
                    d_alloc<int8_t>(static_cast<size_t>(sfx_len) * cs),
                    d_alloc<uint16_t>(static_cast<size_t>(sfx_len) * ss),
                    d_alloc<int8_t>(static_cast<size_t>(sfx_len) * cs),
                    d_alloc<uint16_t>(static_cast<size_t>(sfx_len) * ss)};
    ck(cudaMemcpyAsync(pfx_pool.d_kc, pool.d_kc, static_cast<size_t>(pfx_len) * cs, cudaMemcpyDeviceToDevice, st), "pkc");
    ck(cudaMemcpyAsync(pfx_pool.d_ks, pool.d_ks, static_cast<size_t>(pfx_len) * ss * 2, cudaMemcpyDeviceToDevice, st), "pks");
    ck(cudaMemcpyAsync(pfx_pool.d_vc, pool.d_vc, static_cast<size_t>(pfx_len) * cs, cudaMemcpyDeviceToDevice, st), "pvc");
    ck(cudaMemcpyAsync(pfx_pool.d_vs, pool.d_vs, static_cast<size_t>(pfx_len) * ss * 2, cudaMemcpyDeviceToDevice, st), "pvs");
    ck(cudaMemcpyAsync(sfx_pool.d_kc, pool.d_kc + static_cast<size_t>(pfx_len) * cs, static_cast<size_t>(sfx_len) * cs, cudaMemcpyDeviceToDevice, st), "skc");
    ck(cudaMemcpyAsync(sfx_pool.d_ks, pool.d_ks + static_cast<size_t>(pfx_len) * ss, static_cast<size_t>(sfx_len) * ss * 2, cudaMemcpyDeviceToDevice, st), "sks");
    ck(cudaMemcpyAsync(sfx_pool.d_vc, pool.d_vc + static_cast<size_t>(pfx_len) * cs, static_cast<size_t>(sfx_len) * cs, cudaMemcpyDeviceToDevice, st), "svc");
    ck(cudaMemcpyAsync(sfx_pool.d_vs, pool.d_vs + static_cast<size_t>(pfx_len) * ss, static_cast<size_t>(sfx_len) * ss * 2, cudaMemcpyDeviceToDevice, st), "svs");
    ck(cudaStreamSynchronize(st), "sync cow split");

#if defined(STRATA_POLY_HAS_KV_COW)
    QsaKv2Seg pfx{};
    pfx.k = {pfx_pool.d_kc, pfx_pool.d_ks};
    pfx.v = {pfx_pool.d_vc, pfx_pool.d_vs};
    pfx.pfx_len = pfx_len;
#endif

    q4_qsa_v3_override(1);
    q4_qsa_union_override(0);
    q4_qsa_pair_q8_override(1);

    std::normal_distribution<float> nd(0.0f, 1.0f);

    auto run_case = [&](const char* tag, const Q8Pool& use_pool, int rows, int sel_cap, float q_scale,
                        bool q_outliers, bool has_pfx, int ring, bool with_edges,
                        bool expect_exact_fp32, bool all_epilogues, int q8p_row_off = 17,
                        double fp32_rel_tol = 2e-3) {
        const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        const size_t q8_b = static_cast<size_t>(rows) * strata::kernels::native_q8_1_bytes(hq);
        const int total_act_rows = rows + q8p_row_off + 11;
        const size_t act_b = prefill_q8::act_bytes(total_act_rows, hq);

        std::vector<float> h_q(n_out), h_qg(n_out * 2u);
        std::vector<uint16_t> h_qg_bf16(n_out * 2u);
        for (size_t i = 0; i < n_out; ++i) {
            float v = nd(rng) * q_scale;
            if (q_outliers && ((i & 255u) == 17u || (i & 255u) == 193u)) v *= 15.0f;
            h_q[i] = v;
        }
        for (size_t i = 0; i < h_qg.size(); ++i) {
            h_qg[i] = nd(rng) * 0.8f;
            h_qg_bf16[i] = f32_to_bf16_host(h_qg[i]);
        }

        std::vector<int32_t> h_ids, h_cnt;
        build_sel(rows, sel_cap, use_pool.kv_rows, rng, h_ids, h_cnt, with_edges);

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

        const Kvq8 kq8 = has_pfx ? sfx_pool.kq8() : use_pool.kq8();
        const Kvq8 vq8 = has_pfx ? sfx_pool.vq8() : use_pool.vq8();
#if defined(STRATA_POLY_HAS_KV_COW)
        const QsaKv2Seg* pfx_p = has_pfx ? &pfx : nullptr;
#endif

        const int n_modes = all_epilogues ? 5 : 1;
        for (int mode = 0; mode < n_modes; ++mode) {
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

            q4_qsa_pair_q8_f16pv_override(0);
            const bool ok_ref = q4_qsa_attend_v3(
                d_q, nullptr, nullptr, kq8, vq8, nullptr, nullptr, d_ids, sel_cap, d_cnt,
                out_ref_p, nullptr, 0, dim, n_head, n_kv, rows, scale, ring, st, qg_ptr, q8_ref_p, 0
#if defined(STRATA_POLY_HAS_KV_COW)
                , pfx_p
#endif
                , true, act_ref_p, use_q8p ? total_act_rows : 0, use_q8p ? q8p_row_off : 0, qg_bf16);
            if (!ok_ref) fail("FP32-acc ref q4_qsa_attend_v3 (Q8) returned false");

            q4_qsa_pair_q8_f16pv_override(1);
            const bool ok_got = q4_qsa_attend_v3(
                d_q, nullptr, nullptr, kq8, vq8, nullptr, nullptr, d_ids, sel_cap, d_cnt,
                out_got_p, nullptr, 0, dim, n_head, n_kv, rows, scale, ring, st, qg_ptr, q8_got_p, 0
#if defined(STRATA_POLY_HAS_KV_COW)
                , pfx_p
#endif
                , true, act_got_p, use_q8p ? total_act_rows : 0, use_q8p ? q8p_row_off : 0, qg_bf16);
            if (!ok_got) fail("FP16-acc PV q4_qsa_attend_v3 (Q8) returned false");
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
                    if (ds.nans > 0 || ds.cos_sim < 0.9999 || ds.rel_l2 >= fp32_rel_tol) {
                        std::fprintf(stderr,
                                     "FAIL out [%s mode=%d]: nans=%d cos=%.8f rel_l2=%.4e (tol=%.4e) max_abs=%.4e\n",
                                     tag, mode, ds.nans, ds.cos_sim, ds.rel_l2, fp32_rel_tol, ds.max_abs);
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
                    if (ds.nans > 0 || ds.cos_sim < 0.9998 || ds.rel_l2 > 5e-3) {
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
                // Verify untouched sentinel bytes before q8p_row_off and after q8p_row_off + rows
                // across both q8p_codes and q8p_scales (including 16B code padding and scale-ld tail).
                const size_t pre_bytes = static_cast<size_t>(q8p_row_off) * static_cast<size_t>(hq);
                const size_t post_start = static_cast<size_t>(q8p_row_off + rows) * static_cast<size_t>(hq);
                const size_t sc_off =
                    (static_cast<size_t>(total_act_rows) * static_cast<size_t>(hq) + 15u) & ~size_t(15u);
                for (size_t bi = 0; bi < pre_bytes; ++bi) {
                    if (gb[bi] != 0x5au) fail("q8p_act corrupted sentinel before q8p_row_off");
                }
                for (size_t bi = post_start; bi < sc_off; ++bi) {
                    if (gb[bi] != 0x5au) fail("q8p_act corrupted sentinel after q8p_row_off + rows");
                }
                const int64_t sc_ld = prefill_q8::act_scale_ld(total_act_rows);
                const int nb = hq / 32;
                for (int b = 0; b < nb; ++b) {
                    const size_t grp_base =
                        sc_off + static_cast<size_t>(b) * static_cast<size_t>(sc_ld) * sizeof(float);
                    for (int gr = 0; gr < q8p_row_off; ++gr) {
                        const size_t off = grp_base + static_cast<size_t>(gr) * sizeof(float);
                        for (size_t k = 0; k < sizeof(float); ++k) {
                            if (gb[off + k] != 0x5au) fail("q8p_scales corrupted sentinel before q8p_row_off");
                        }
                    }
                    for (int64_t gr = static_cast<int64_t>(q8p_row_off + rows); gr < sc_ld; ++gr) {
                        const size_t off = grp_base + static_cast<size_t>(gr) * sizeof(float);
                        for (size_t k = 0; k < sizeof(float); ++k) {
                            if (gb[off + k] != 0x5au) fail("q8p_scales corrupted sentinel after q8p_row_off + rows");
                        }
                    }
                }
                if (expect_exact_fp32) {
                    if (std::memcmp(rb.data(), gb.data(), act_b) != 0) {
                        std::fprintf(stderr, "FAIL exact-fp32 q8p [%s mode=%d]: mismatch\n", tag, mode);
                        std::exit(1);
                    }
                } else {
                    const auto ds = compare_vec(dequant_q8p_act_rows(gb, total_act_rows, q8p_row_off, rows, hq),
                                                dequant_q8p_act_rows(rb, total_act_rows, q8p_row_off, rows, hq));
                    if (ds.nans > 0 || ds.cos_sim < 0.9998 || ds.rel_l2 > 5e-3) {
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

    // 1. Parity across rows={32, 33, 64, 128}, sel_count edges (0/1/2048), HAS_PFX={false,true}, all 5 epilogues
    //    (including non-zero q8p_row_off = 17).
    for (int rows : {32, 33, 64, 128}) {
        char tag[64];
        std::snprintf(tag, sizeof(tag), "r%d_1seg", rows);
        run_case(tag, pool, rows, 2048, 0.8f, false, false, 0, true, false, true);
#if defined(STRATA_POLY_HAS_KV_COW)
        std::snprintf(tag, sizeof(tag), "r%d_2seg", rows);
        run_case(tag, pool, rows, 2048, 0.8f, false, true, 0, true, false, true);
#endif
    }
    std::printf("[PASS] rows={32,33,64,128} x sel_count={0,1,2048} x 1seg/2seg x 5 epilogues (non-zero q8p_row_off)\n");

    // 2. Adversarial Stress Regimes 1..4 (Normal, Flat/ReAnchor, Sharp+15x QOutlier, VerySharp) with 10x V outliers
    run_case("stress1_normal_qs0.8", pool, 64, 2048, 0.8f, false, false, 0, true, false, false);
    run_case("stress2_flat_reanchor_qs0.001", pool, 64, 2048, 0.001f, false, false, 0, true, false, true);
    run_case("stress3_sharp_15x_qoutlier_qs3.0", pool, 64, 2048, 3.0f, true, false, 0, true, false, true);
    run_case("stress4_verysharp_qs6.0", pool, 64, 2048, 6.0f, false, false, 0, true, false, false);
#if defined(STRATA_POLY_HAS_KV_COW)
    run_case("stress2_flat_reanchor_2seg", pool, 65, 2048, 0.001f, false, true, 0, true, false, false);
    run_case("stress3_sharp_15x_qoutlier_2seg", pool, 65, 2048, 3.0f, true, true, 0, true, false, false);
#endif
    std::printf("[PASS] stress regimes 1..4 (Normal, Flat/ReAnchor, Sharp+15x QOutlier, VerySharp; rel_l2 < 2e-3)\n");

    // 3. Modular ring wrap (ring=1024, rows=48) and strided Kvq8::rs (non-compact stride)
    run_case("ring1024_r48", pool, 48, 2048, 0.8f, false, false, 1024, true, false, true);
    {
        const size_t stride_rs = static_cast<size_t>(n_kv) * static_cast<size_t>(dim) + 256u;
        Q8Pool spool = make_q8_pool(1024, n_kv, dim, rng, st, true, stride_rs);
        run_case("strided_rs_r33", spool, 33, 512, 0.8f, false, false, 0, true, false, true);
        free_q8_pool(spool);
    }
    std::printf("[PASS] modular ring wrap (ring=1024) + strided Kvq8::rs\n");

    // 4. rows=31 MUST stay on FP32-acc path (0-ULP bit-exact match!)
    run_case("rows31_stays_fp32", pool, 31, 2048, 0.001f, false, false, 0, false, true, true);
#if defined(STRATA_POLY_HAS_KV_COW)
    run_case("rows31_2seg_stays_fp32", pool, 31, 2048, 0.001f, false, true, 0, false, true, true);
#endif
    std::printf("[PASS] rows=31 stays strictly on FP32-acc path (0-ULP)\n");

    // 5. Explicit override(0) GPU rollback even when tier default is ON (0-ULP vs baseline OFF)
    {
        constexpr int rows = 48;
        constexpr int sel_cap = 2048;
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
        q4_qsa_pair_q8_f16pv_override(-1);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr, d_ids, sel_cap, d_cnt,
                              d_base, nullptr, 0, dim, n_head, n_kv, rows, scale, 0, st))
            fail("rollback baseline ref returned false");

        cuda_detail::CudaTierDefaults d_on{};
        d_on.cuda_qsa_pair_q8_f16pv = true;
        cuda_detail::set_active_cuda_tier_defaults(d_on);
        q4_qsa_pair_q8_f16pv_override(0);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, pool.kq8(), pool.vq8(), nullptr, nullptr, d_ids, sel_cap, d_cnt,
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

    // 6. Stress Regime 5: Slow-rising monotone score ramp across 32 tiles/warp (al ~ 0.9993 FP16 cliff)
    {
        constexpr int rows = 32;
        constexpr int ramp_kv = 2048;
        const size_t n_out = static_cast<size_t>(rows) * static_cast<size_t>(hq);
        const size_t rn_kv = static_cast<size_t>(ramp_kv) * cs;
        const size_t rn_sc = static_cast<size_t>(ramp_kv) * ss;
        std::vector<int8_t> hkc(rn_kv, 0), hvc(rn_kv, 0);
        std::vector<uint16_t> hks(rn_sc, 0), hvs(rn_sc, 0);
        for (int r = 0; r < ramp_kv; ++r) {
            const float kval = 0.05f + 0.0004f * static_cast<float>(r);
            const uint16_t ksc_h = f32_to_f16_bits(kval / 127.0f);
            for (int h = 0; h < n_kv; ++h) {
                hks[static_cast<size_t>(r) * ss + h * 8] = ksc_h;
                for (int d = 0; d < 16; ++d) hkc[static_cast<size_t>(r) * cs + h * dim + d] = 127;
                for (int g = 0; g < 8; ++g) {
                    float amax = 0.0f;
                    float tmp[32];
                    for (int j = 0; j < 32; ++j) {
                        tmp[j] = 0.6f + 0.3f * std::sin(0.01f * static_cast<float>(r) + 0.1f * static_cast<float>(g * 32 + j));
                        amax = std::max(amax, std::fabs(tmp[j]));
                    }
                    const float vsc_f = amax / 127.0f;
                    hvs[static_cast<size_t>(r) * ss + h * 8 + g] = f32_to_f16_bits(vsc_f);
                    for (int j = 0; j < 32; ++j) {
                        hvc[static_cast<size_t>(r) * cs + h * dim + g * 32 + j] =
                            static_cast<int8_t>(std::max(-127, std::min(127, static_cast<int>(std::llround(tmp[j] / vsc_f)))));
                    }
                }
            }
        }
        std::vector<float> h_q(n_out, 0.0f);
        for (int r = 0; r < rows; ++r) {
            const float qv = (r < 16) ? 0.1f : 1.0f;
            for (int h = 0; h < n_head; ++h)
                for (int d = 0; d < 16; ++d) h_q[(static_cast<size_t>(r) * n_head + h) * dim + d] = qv;
        }
        std::vector<int32_t> h_ids(static_cast<size_t>(rows) * ramp_kv), h_cnt(rows, ramp_kv);
        for (int r = 0; r < rows; ++r)
            for (int i = 0; i < ramp_kv; ++i) h_ids[static_cast<size_t>(r) * ramp_kv + i] = i;

        int8_t* d_rkc = d_upload(hkc);
        int8_t* d_rvc = d_upload(hvc);
        uint16_t* d_rks = d_upload(hks);
        uint16_t* d_rvs = d_upload(hvs);
        float* d_q = d_upload(h_q);
        int32_t* d_ids = d_upload(h_ids);
        int32_t* d_cnt = d_upload(h_cnt);
        float* d_ref = d_alloc<float>(n_out);
        float* d_got = d_alloc<float>(n_out);

        q4_qsa_pair_q8_f16pv_override(0);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{d_rkc, d_rks, 0}, Kvq8{d_rvc, d_rvs, 0},
                              nullptr, nullptr, d_ids, ramp_kv, d_cnt, d_ref, nullptr, 0,
                              dim, n_head, n_kv, rows, scale, 0, st))
            fail("slow-rising ramp ref returned false");
        q4_qsa_pair_q8_f16pv_override(1);
        if (!q4_qsa_attend_v3(d_q, nullptr, nullptr, Kvq8{d_rkc, d_rks, 0}, Kvq8{d_rvc, d_rvs, 0},
                              nullptr, nullptr, d_ids, ramp_kv, d_cnt, d_got, nullptr, 0,
                              dim, n_head, n_kv, rows, scale, 0, st))
            fail("slow-rising ramp f16pv returned false");
        ck(cudaStreamSynchronize(st), "sync slow-rising ramp");
        const auto ds = compare_vec(d_download(d_got, n_out), d_download(d_ref, n_out));
        if (ds.nans > 0 || ds.cos_sim < 0.9999 || ds.rel_l2 >= 2e-3) {
            std::fprintf(stderr, "FAIL slow-rising ramp: nans=%d cos=%.8f rel_l2=%.4e max_abs=%.4e\n",
                         ds.nans, ds.cos_sim, ds.rel_l2, ds.max_abs);
            std::exit(1);
        }
        cudaFree(d_rkc); cudaFree(d_rvc); cudaFree(d_rks); cudaFree(d_rvs);
        cudaFree(d_q); cudaFree(d_ids); cudaFree(d_cnt); cudaFree(d_ref); cudaFree(d_got);
    }
    std::printf("[PASS] stress regime 5: slow-rising score ramp (32 tiles/warp, unified FP16 rescale)\n");

    // 7. Stress Regime 6: Non-finite FP16 scales (Inf/NaN) + Large V scales (>256 exercising shift > 0)
    {
        constexpr int nf_kv = 512;
        Q8Pool nfpool = make_q8_pool(nf_kv, n_kv, dim, rng, st, false);
        std::vector<uint16_t> h_ks = d_download(nfpool.d_ks, static_cast<size_t>(nf_kv) * ss);
        std::vector<uint16_t> h_vs = d_download(nfpool.d_vs, static_cast<size_t>(nf_kv) * ss);
        const uint16_t bad_bits[4] = {0x7c00u, 0xfc00u, 0x7e00u, 0x7c01u};
        for (int r = 0; r < nf_kv; ++r) {
            if ((r % 5) == 0) h_ks[static_cast<size_t>(r) * ss + (r % static_cast<int>(ss))] = bad_bits[r & 3];
            if ((r % 7) == 0) h_vs[static_cast<size_t>(r) * ss + ((r * 3) % static_cast<int>(ss))] = bad_bits[(r + 1) & 3];
            if (r == 13 || r == 29) {
                for (size_t g = 0; g < ss; ++g) {
                    h_ks[static_cast<size_t>(r) * ss + g] = bad_bits[g & 3];
                    h_vs[static_cast<size_t>(r) * ss + g] = bad_bits[(g + 2) & 3];
                }
            }
        }
        ck(cudaMemcpyAsync(nfpool.d_ks, h_ks.data(), h_ks.size() * 2, cudaMemcpyHostToDevice, st), "H2D bad ks");
        ck(cudaMemcpyAsync(nfpool.d_vs, h_vs.data(), h_vs.size() * 2, cudaMemcpyHostToDevice, st), "H2D bad vs");
        ck(cudaStreamSynchronize(st), "sync bad scales");
        run_case("stress6a_nonfinite_fp16_scales", nfpool, 33, 256, 0.8f, false, false, 0, true, false, true);
        free_q8_pool(nfpool);

        // Large V scales (>256 -> shift in {1,2,3}) with bounded int8 codes in boosted groups so |V| <= 1200
        // (matching FP16-acc domain) while genuinely exercising the vmax/shift/up/down rescaling path.
        Q8Pool lpool = make_q8_pool(512, n_kv, dim, rng, st, false);
        std::vector<int8_t> h_lvc = d_download(lpool.d_vc, static_cast<size_t>(512) * cs);
        std::vector<uint16_t> h_lvs = d_download(lpool.d_vs, static_cast<size_t>(512) * ss);
        const float big_vals[4] = {300.0f, 600.0f, 900.0f, 1200.0f};
        for (int r = 0; r < 512; ++r) {
            if ((r & 7) == 0) {
                const int g_idx = r % static_cast<int>(ss);
                h_lvs[static_cast<size_t>(r) * ss + g_idx] = f32_to_f16_bits(big_vals[(r >> 3) & 3]);
                const size_t base = static_cast<size_t>(r) * cs + static_cast<size_t>(g_idx) * 32u;
                for (size_t d = 0; d < 32u; ++d) {
                    const int v = h_lvc[base + d];
                    h_lvc[base + d] = (v > 0) ? int8_t{1} : ((v < 0) ? int8_t{-1} : int8_t{0});
                }
            }
        }
        ck(cudaMemcpyAsync(lpool.d_vc, h_lvc.data(), h_lvc.size(), cudaMemcpyHostToDevice, st), "H2D large vc");
        ck(cudaMemcpyAsync(lpool.d_vs, h_lvs.data(), h_lvs.size() * 2, cudaMemcpyHostToDevice, st), "H2D large vs");
        ck(cudaStreamSynchronize(st), "sync large vs");
        run_case("stress6b_large_v_scales_shift", lpool, 33, 256, 4.0f, false, false, 0, false, false, false);
        free_q8_pool(lpool);
    }
    std::printf("[PASS] stress regime 6: non-finite FP16 scales guard + large V scales shift>0\n");

    q4_qsa_pair_q8_f16pv_override(-1);
    q4_qsa_pair_q8_override(-1);
    q4_qsa_union_override(-1);
    q4_qsa_v3_override(-1);

    free_q8_pool(pfx_pool);
    free_q8_pool(sfx_pool);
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
    std::printf("poly_qsa_pair_q8_f16pv_test on %s (sm_%d%d, %d SMs)\n",
                prop.name, prop.major, prop.minor, prop.multiProcessorCount);
    if (prop.major < 8) {
        std::printf("SKIP: requires SM80+ (found sm_%d%d)\n", prop.major, prop.minor);
        return 77;
    }

    test_enable_override_and_rollback();

    cudaStream_t st = nullptr;
    ck(cudaStreamCreate(&st), "cudaStreamCreate");
    test_fail_closed_dispatch(dev, st);

    std::mt19937 rng(20261231u);
    constexpr int dim = 256;
    constexpr int n_kv = 2;
    constexpr int n_head = n_kv * 8;
    constexpr int kv_rows = 4096;
    Q8Pool pool = make_q8_pool(kv_rows, n_kv, dim, rng, st, /*v_outliers=*/true);

    run_parity_and_stress_suite(pool, n_head, rng, st);

    free_q8_pool(pool);
    ck(cudaStreamDestroy(st), "cudaStreamDestroy");
    std::printf("poly_qsa_pair_q8_f16pv_test: ALL PASS\n");
    return 0;
}
