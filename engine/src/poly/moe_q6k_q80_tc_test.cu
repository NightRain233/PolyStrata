// src/poly/moe_q6k_q80_tc_test.cu - Standalone GPU unit test for Q6_K & SM100+ Q8_0 MoE prefill TC (exit 77 if no SM80+ GPU).
#include "cuda_hw_topo.hpp"
#include "moe_kquant_tc.hpp"
#include "moe_q6k_q80_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/poly/kernels.hpp"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#define CK(x)                                                                                      \
    do {                                                                                           \
        cudaError_t err__ = (x);                                                                   \
        if (err__ != cudaSuccess) {                                                                \
            std::fprintf(stderr, "CUDA error %s:%d: %s\n", __FILE__, __LINE__,                     \
                         cudaGetErrorString(err__));                                               \
            std::exit(1);                                                                          \
        }                                                                                          \
    } while (0)

namespace {

namespace k = strata::kernels;
namespace p = strata::poly;
namespace tc = strata::poly::moe_q6k_q80_tc;
namespace kq = strata::poly::moe_kquant_tc;
namespace topo_ns = strata::poly::cuda_detail;

constexpr int kTypeQ8_0 = 8;
constexpr int kTypeQ6K = 14;
constexpr size_t kQ80BlkBytes = 34;
constexpr size_t kQ80SbBytes = 272;
constexpr size_t kQ6kSbBytes = 210;
constexpr uint64_t kGiB = uint64_t(1) << 30;

struct RawQ80Blk {
    uint16_t d;
    int8_t qs[32];
};
static_assert(sizeof(RawQ80Blk) == kQ80BlkBytes, "RawQ80Blk size");

struct RawQ6kBlk {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
static_assert(sizeof(RawQ6kBlk) == kQ6kSbBytes, "RawQ6kBlk size");

uint16_t f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

double f16_bits_to_f64(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, sizeof(u));
    return static_cast<double>(__half2float(h));
}

void fill_q8_0(uint8_t* dst, size_t n_blk, std::mt19937& rng) {
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> dd(0.002f, 0.03f);
    for (size_t i = 0; i < n_blk; ++i) {
        RawQ80Blk b{};
        b.d = f32_to_f16((i % 97 == 0) ? 0.0f : dd(rng));
        for (int j = 0; j < 32; ++j) b.qs[j] = static_cast<int8_t>(qd(rng));
        std::memcpy(dst + i * kQ80BlkBytes, &b, kQ80BlkBytes);
    }
}

double dot_q8_0_row_fp64(const uint8_t* row_ptr, const int8_t* xq_row, const float* xd_row, int n_k) {
    const int n_blk = n_k / 32;
    double acc = 0.0;
    for (int ib = 0; ib < n_blk; ++ib) {
        RawQ80Blk b{};
        std::memcpy(&b, row_ptr + static_cast<size_t>(ib) * kQ80BlkBytes, kQ80BlkBytes);
        const double d = f16_bits_to_f64(b.d);
        int64_t sum = 0;
        for (int l = 0; l < 32; ++l) sum += static_cast<int64_t>(b.qs[l]) * static_cast<int64_t>(xq_row[ib * 32 + l]);
        acc += static_cast<double>(sum) * (d * static_cast<double>(xd_row[ib]));
    }
    return acc;
}

void fill_q6k(uint8_t* dst, size_t n_sb, std::mt19937& rng) {
    std::uniform_int_distribution<uint32_t> bd(0, 255);
    std::uniform_int_distribution<int> sd(-128, 127);
    std::uniform_real_distribution<float> dd(0.002f, 0.03f);
    for (size_t i = 0; i < n_sb; ++i) {
        RawQ6kBlk b{};
        for (int j = 0; j < 128; ++j) b.ql[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 64; ++j) b.qh[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 16; ++j) b.scales[j] = static_cast<int8_t>(sd(rng));
        b.d = f32_to_f16((i % 97 == 0) ? 0.0f : dd(rng));
        std::memcpy(dst + i * kQ6kSbBytes, &b, kQ6kSbBytes);
    }
}

double dot_q6k_row_fp64(const uint8_t* row_ptr, const int8_t* xq_row, const float* xd_row, int n_k) {
    const int n_sb = n_k / 256;
    double acc = 0.0;
    for (int sb = 0; sb < n_sb; ++sb) {
        RawQ6kBlk b{};
        std::memcpy(&b, row_ptr + static_cast<size_t>(sb) * kQ6kSbBytes, kQ6kSbBytes);
        const double d = f16_bits_to_f64(b.d);
        for (int n = 0; n < 2; ++n) {
            const uint8_t* ql = b.ql + 64 * n;
            const uint8_t* qh = b.qh + 32 * n;
            const int8_t* sc = b.scales + 8 * n;
            const int base_k = sb * 256 + 128 * n;
            for (int l = 0; l < 32; ++l) {
                const int is = l / 16;
                const int q1 = static_cast<int>((ql[l + 0] & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                const int q2 = static_cast<int>((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                const int q3 = static_cast<int>((ql[l + 0] >> 4) | (((qh[l] >> 4) & 3) << 4)) - 32;
                const int q4 = static_cast<int>((ql[l + 32] >> 4) | (((qh[l] >> 6) & 3) << 4)) - 32;
                const int k1 = base_k + l + 0, k2 = base_k + l + 32, k3 = base_k + l + 64, k4 = base_k + l + 96;
                acc += d * sc[is + 0] * q1 * (static_cast<double>(xq_row[k1]) * xd_row[k1 / 32]);
                acc += d * sc[is + 2] * q2 * (static_cast<double>(xq_row[k2]) * xd_row[k2 / 32]);
                acc += d * sc[is + 4] * q3 * (static_cast<double>(xq_row[k3]) * xd_row[k3 / 32]);
                acc += d * sc[is + 6] * q4 * (static_cast<double>(xq_row[k4]) * xd_row[k4 / 32]);
            }
        }
    }
    return acc;
}

void fill_xq(std::vector<uint8_t>& xq, int64_t rows, int K, std::mt19937& rng, int zero_row = -1) {
    const int nb = K / 32;
    xq.assign(static_cast<size_t>(rows) * (static_cast<size_t>(K) + static_cast<size_t>(nb) * 8u), 0);
    int8_t* q = reinterpret_cast<int8_t*>(xq.data());
    float* d = reinterpret_cast<float*>(xq.data() + static_cast<size_t>(rows) * static_cast<size_t>(K));
    float* ds = d + static_cast<size_t>(rows) * static_cast<size_t>(nb);
    std::uniform_int_distribution<int> qd(-127, 127);
    std::uniform_real_distribution<float> sd(0.005f, 0.04f);
    for (int64_t r = 0; r < rows; ++r) {
        if (r == zero_row) continue;
        for (int b = 0; b < nb; ++b) {
            const float sc = sd(rng);
            int sum = 0;
            for (int l = 0; l < 32; ++l) {
                const int8_t v = static_cast<int8_t>(qd(rng));
                q[static_cast<size_t>(r) * K + b * 32 + l] = v;
                sum += v;
            }
            d[static_cast<size_t>(r) * nb + b] = sc;
            ds[static_cast<size_t>(r) * nb + b] = sc * static_cast<float>(sum);
        }
    }
}

void test_set_env(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

struct ScopedEnv {
    std::string name;
    bool had = false;
    std::string prev;
    explicit ScopedEnv(const char* n) : name(n) {
        if (const char* v = std::getenv(n)) { had = true; prev = v; }
    }
    ~ScopedEnv() {
        if (had) test_set_env(name.c_str(), prev.c_str());
        else test_set_env(name.c_str(), nullptr);
    }
};

void run_ref_grouped_type(int wtype, const uint8_t* d_w, const int64_t* d_slot_at,
                          const std::vector<int32_t>& bounds, const int32_t* d_bounds,
                          const int32_t* d_from, const void* d_xq, int64_t q_rows, float* d_y,
                          int n_out, int K, size_t mat_bytes_ignored, cudaStream_t s) {
    auto tcls = [](int r) { return r <= 32 ? 0 : (r <= 128 ? 1 : 2); };
    const int n_cached = static_cast<int>(bounds.size()) - 1;
    for (int g0 = 0; g0 < n_cached;) {
        const int c = tcls(bounds[g0 + 1] - bounds[g0]);
        int g1 = g0, most = 0;
        for (; g1 < n_cached && tcls(bounds[g1 + 1] - bounds[g1]) == c; ++g1)
            most = std::max(most, bounds[g1 + 1] - bounds[g1]);
        if (most > 0) {
            if (!k::gemm_iq_i8_grouped(wtype, d_w, mat_bytes_ignored, n_out, K, d_xq, q_rows,
                                       d_bounds + g0, g1 - g0, most, nullptr, d_y, n_out, s, d_from, d_slot_at + g0)) {
                std::fprintf(stderr, "FAIL: ref gemm_iq_i8_grouped(type=%d) failed\n", wtype);
                std::exit(1);
            }
        }
        g0 = g1;
    }
}

void run_ref_grouped(const uint8_t* d_w, const int64_t* d_slot_at,
                     const std::vector<int32_t>& bounds, const int32_t* d_bounds,
                     const int32_t* d_from, const void* d_xq, int64_t q_rows, float* d_y,
                     int n_out, int K, size_t mat_bytes_ignored, cudaStream_t s) {
    run_ref_grouped_type(kTypeQ6K, d_w, d_slot_at, bounds, d_bounds, d_from, d_xq, q_rows, d_y,
                         n_out, K, mat_bytes_ignored, s);
}

struct Fp32Stats { double cos = 0.0, rel_l2 = 0.0, max_abs = 0.0; int nan_cnt = 0; };
Fp32Stats compare_fp32(const float* ref, const float* got, size_t n) {
    Fp32Stats st{};
    double dot = 0.0, nr = 0.0, ng = 0.0, num = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = ref[i], g = got[i];
        if (!std::isfinite(g)) ++st.nan_cnt;
        const double d = g - r;
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        num += d * d; dot += r * g; nr += r * r; ng += g * g;
    }
    st.rel_l2 = (nr > 0.0) ? std::sqrt(num / nr) : std::sqrt(num);
    st.cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    return st;
}

void test_enabled_precedence() {
    auto assert_en = [](const char* label, bool want) {
        if (tc::enabled() != want) {
            std::fprintf(stderr, "FAIL [enabled:%s]: got %d want %d\n", label, tc::enabled() ? 1 : 0, want ? 1 : 0);
            std::exit(1);
        }
    };
    ScopedEnv g_kq("STRATA_POLY_CUDA_MOE_KQUANT_TC");
    ScopedEnv g_at("STRATA_CUDA_AUTOTUNE");
    tc::set_override(-1); kq::set_override(-1);
    topo_ns::reset_active_cuda_tier_defaults();
    test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
    test_set_env("STRATA_CUDA_AUTOTUNE", nullptr);

    topo_ns::CudaHwTopo t96{};
    t96.sm_major = 12; t96.sm_minor = 0; t96.sm_count = 188;
    t96.total_vram_bytes = 96 * kGiB; t96.host_ram_bytes = 128 * kGiB;
    t96.cpu_has_avx512_vnni = true;
    topo_ns::CudaTierContext ctx{}; ctx.all_cached = true; ctx.free_vram_bytes = 20 * kGiB;

    const auto d96 = topo_ns::cuda_tier_defaults(t96, ctx, true);
    if (!d96.cuda_moe_kquant_tc || d96.cuda_moe_kquant_tc_ext) {
        std::fprintf(stderr, "FAIL [enabled]: sm120-96g-linux expected kquant_tc=1 ext=0\n");
        std::exit(1);
    }
    topo_ns::set_active_cuda_tier_defaults(d96);
    assert_en("sm120_96g_unset", true);
    test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "0"); assert_en("sm120_96g_env0", false);
    test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "1"); assert_en("sm120_96g_env1", true);
    test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
    { auto c = ctx; c.dump = true; topo_ns::set_active_cuda_tier_defaults(topo_ns::cuda_tier_defaults(t96, c, true)); assert_en("dump", false); }
    { auto c = ctx; c.is_muse_glimmer = true; topo_ns::set_active_cuda_tier_defaults(topo_ns::cuda_tier_defaults(t96, c, true)); assert_en("muse", false); }
    { topo_ns::set_active_cuda_tier_defaults(topo_ns::cuda_tier_defaults(t96, ctx, false)); assert_en("autotune0", false); }
    tc::set_override(1); assert_en("ov1", true);
    tc::set_override(0); assert_en("ov0", false);
    tc::set_override(-1);
    topo_ns::reset_active_cuda_tier_defaults();
    std::printf("[PASS] enabled() precedence\n");
}

void test_negative_guards() {
    alignas(64) uint8_t buf[256]{};
    alignas(16) int64_t at[8]{};
    alignas(16) int32_t i32[8]{};
    alignas(16) float f32[16]{};
    const bool has_q80 = tc::device_supported_q8_0();
    auto make_gu = [&]() {
        tc::Args a{};
        a.slot0 = buf; a.slot_at = at; a.bounds = i32; a.tok_ids = i32; a.xq = buf; a.hq = buf; a.scratch = buf;
        a.n_embd = 2048; a.n_ff = 512; a.gu_bytes = static_cast<size_t>(512) * 8u * kQ6kSbBytes;
        a.n_cached = 4; a.rc = 128; a.q_rows = 16; a.gu_type = kTypeQ6K; a.u_type = kTypeQ6K; a.clamp_limit = 7.0f;
        a.scratch_bytes = tc::required_scratch_bytes(a.n_cached, a.rc);
        return a;
    };
    auto make_dn = [&]() {
        tc::Args a{};
        a.slot0 = buf; a.slot_at = at; a.bounds = i32; a.tok_ids = i32; a.row_w = f32; a.hq = buf; a.out = f32;
        a.scratch = buf; a.n_embd = 2048; a.n_ff = 512; a.d_bytes = static_cast<size_t>(2048) * 2u * kQ80SbBytes;
        a.down_off = static_cast<size_t>(1024) * 8u * kQ80SbBytes;
        a.n_cached = 4; a.rc = 128; a.acc_rows = 16; a.d_type = kTypeQ8_0;
        a.scratch_bytes = tc::required_scratch_bytes(a.n_cached, a.rc);
        return a;
    };
    int n = 0;
    auto chk = [&](const char* name, tc::Args a, bool want) {
        ++n;
        if (tc::gu_ok(a) != want || (!want && tc::run_gu(a, nullptr, true))) {
            std::fprintf(stderr, "FAIL [neg_gu:%s]\n", name); std::exit(1);
        }
    };
    auto chk_dn = [&](const char* name, tc::Args a, bool want) {
        ++n;
        if (tc::dn_scatter_ok(a) != want || (!want && tc::run_dn_scatter(a, nullptr, true))) {
            std::fprintf(stderr, "FAIL [neg_dn:%s]\n", name); std::exit(1);
        }
    };
    tc::set_override(0); chk("off", make_gu(), false); chk_dn("off", make_dn(), false);
    tc::set_override(1); chk("valid_q6k", make_gu(), true);
    { auto a = make_gu(); a.u_type = kTypeQ8_0; chk("mismatch", a, false); }
    { auto a = make_gu(); a.gu_type = kTypeQ8_0; a.u_type = kTypeQ8_0; chk("q80_wrong_bytes", a, false); }
    { auto a = make_gu(); a.gu_type = kTypeQ8_0; a.u_type = kTypeQ8_0;
      a.gu_bytes = static_cast<size_t>(512) * 8u * kQ80SbBytes; chk("q80_valid", a, has_q80); }
    { auto a = make_gu(); a.gu_type = 12; a.u_type = 12; chk("q4k_rejected", a, false); }
    { auto a = make_gu(); a.gu_bytes += kQ6kSbBytes; chk("bytes", a, false); }
    { auto a = make_gu(); a.slot0 = buf + 8; chk("slot0", a, false); }
    { auto a = make_gu(); a.xq = buf + 4; chk("xq", a, false); }
    { auto a = make_gu(); a.hq = buf + 4; chk("hq", a, false); }
    { auto a = make_gu(); a.scratch = buf + 2; chk("scratch", a, false); }
    { auto a = make_gu(); a.scratch_bytes -= 1; chk("short_scratch", a, false); }
    { auto a = make_gu(); a.n_embd = 2048 + 32; chk("embd", a, false); }
    { auto a = make_gu(); a.n_ff = 512 + 64; chk("ff", a, false); }
    { auto a = make_gu(); a.n_cached = 0; chk("nc0", a, false); }
    { auto a = make_gu(); a.rc = 0; chk("rc0", a, false); }
    { auto a = make_gu(); a.q_rows = 0; chk("qr0", a, false); }
    chk_dn("valid_q80", make_dn(), has_q80);
    { auto a = make_dn(); a.d_type = kTypeQ6K; chk_dn("q6k_dn_rejected", a, false); }
    { auto a = make_dn(); a.d_bytes += kQ80SbBytes; chk_dn("dn_bytes", a, false); }
    { auto a = make_dn(); a.down_off += 8; chk_dn("dn_off_misalign", a, false); }
    { auto a = make_dn(); a.row_w = nullptr; chk_dn("dn_row_w_null", a, false); }
    { auto a = make_dn(); a.out = nullptr; chk_dn("dn_out_null", a, false); }
    { auto a = make_dn(); a.acc_rows = 0; chk_dn("dn_acc0", a, false); }
    tc::set_override(-1);
    std::printf("[PASS] negative fail-closed guards (%d/%d)\n", n, n);
}

void test_parity_gu(int n_embd, int n_ff, float limit, const std::vector<int>& cn_cases,
                    int force_tile, const char* label, bool check_fp64 = false) {
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int64_t q_rows = 256;

    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kQ6kSbBytes;
    size_t slot_stride = (2u * gu_bytes + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = n_cached + 4;

    std::mt19937 rng(20270102u + n_embd + n_ff + force_tile * 13 + static_cast<uint32_t>(std::isfinite(limit)));
    std::vector<int> perm(n_slots); std::iota(perm.begin(), perm.end(), 0); std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0xCC);
    for (int g = 0; g < n_cached; ++g) fill_q6k(h_slots.data() + static_cast<size_t>(slot_at[g]), (2u * gu_bytes) / kQ6kSbBytes, rng);

    std::vector<uint8_t> h_xq; fill_xq(h_xq, q_rows, n_embd, rng, 0);
    std::uniform_int_distribution<int32_t> td(0, static_cast<int32_t>(q_rows - 1));
    std::vector<int32_t> tok_ids(rc);
    for (int i = 0; i < rc; ++i) tok_ids[i] = (i == 0) ? 0 : td(rng);

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t gu_tmp_bytes = static_cast<size_t>(rc) * static_cast<size_t>(2 * n_ff) * sizeof(float);
    const size_t scratch_bytes = std::max(gu_tmp_bytes, tc::required_scratch_bytes(n_cached, rc));

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq_ref = nullptr, *d_hq_got = nullptr;
    int64_t* d_slot_at = nullptr; int32_t *d_bounds = nullptr, *d_tok = nullptr; float* d_gu = nullptr;
    CK(cudaMalloc(&d_slots, h_slots.size())); CK(cudaMalloc(&d_slot_at, slot_at.size() * 8));
    CK(cudaMalloc(&d_bounds, bounds.size() * 4)); CK(cudaMalloc(&d_tok, tok_ids.size() * 4));
    CK(cudaMalloc(&d_xq, h_xq.size())); CK(cudaMalloc(&d_hq_ref, hq_bytes));
    CK(cudaMalloc(&d_hq_got, hq_bytes)); CK(cudaMalloc(&d_gu, scratch_bytes));
    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hq_ref, 0xA5, hq_bytes)); CK(cudaMemset(d_hq_got, 0x5A, hq_bytes));

    cudaStream_t stream = nullptr; CK(cudaStreamCreate(&stream));
    run_ref_grouped(d_slots, d_slot_at, bounds, d_bounds, d_tok, d_xq, q_rows, d_gu, 2 * n_ff, n_embd, slot_stride, stream);
    p::swiglu_clamp_i8_rows(d_gu, d_hq_ref, n_ff, rc, limit, stream, nullptr);
    CK(cudaStreamSynchronize(stream));

    tc::set_override(1); tc::set_tile_override(force_tile);
    tc::Args args{};
    args.slot0 = d_slots; args.slot_at = d_slot_at; args.bounds = d_bounds; args.tok_ids = d_tok;
    args.xq = d_xq; args.hq = d_hq_got; args.scratch = d_gu; args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes; args.n_cached = n_cached; args.rc = rc; args.q_rows = q_rows;
    args.n_embd = n_embd; args.n_ff = n_ff; args.gu_type = kTypeQ6K; args.u_type = kTypeQ6K; args.clamp_limit = limit;
    if (!tc::run_gu(args, stream, true)) { std::fprintf(stderr, "FAIL [gu:%s]: run_gu false\n", label); std::exit(1); }
    CK(cudaStreamSynchronize(stream));
    tc::set_tile_override(-1); tc::set_override(-1);

    std::vector<uint8_t> hq_ref(hq_bytes), hq_got(hq_bytes);
    CK(cudaMemcpy(hq_ref.data(), d_hq_ref, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));
    if (std::memcmp(hq_ref.data(), hq_got.data(), hq_bytes) != 0) {
        std::fprintf(stderr, "FAIL [gu:%s]: 0-ULP mismatch\n", label); std::exit(1);
    }

    if (check_fp64) {
        const auto* const xq_i8 = reinterpret_cast<const int8_t*>(h_xq.data());
        const auto* const xd_f32 = reinterpret_cast<const float*>(h_xq.data() + static_cast<size_t>(q_rows) * n_embd);
        const auto* const hq_i8 = reinterpret_cast<const int8_t*>(hq_got.data());
        const auto* const hd_f32 = reinterpret_cast<const float*>(hq_got.data() + static_cast<size_t>(rc) * n_ff);
        const size_t row_bytes = static_cast<size_t>(n_embd / 256) * kQ6kSbBytes;
        const int h_nb = n_ff / 32;
        std::vector<float> fp64_ref(static_cast<size_t>(rc) * n_ff), deq_got(static_cast<size_t>(rc) * n_ff);
        for (int g = 0; g < n_cached; ++g) {
            const uint8_t* const gb = h_slots.data() + static_cast<size_t>(slot_at[g]);
            const uint8_t* const ub = gb + gu_bytes;
            for (int r = bounds[g]; r < bounds[g + 1]; ++r) {
                const int tok = tok_ids[r];
                const int8_t* const xr = xq_i8 + static_cast<size_t>(tok) * n_embd;
                const float* const xdr = xd_f32 + static_cast<size_t>(tok) * (n_embd / 32);
                for (int b = 0; b < h_nb; ++b) {
                    const float got_sc = hd_f32[static_cast<size_t>(r) * h_nb + b];
                    for (int l = 0; l < 32; ++l) {
                        const int f = b * 32 + l;
                        double gv = std::min(dot_q6k_row_fp64(gb + f * row_bytes, xr, xdr, n_embd), (double) limit);
                        double uv = std::min(std::max(dot_q6k_row_fp64(ub + f * row_bytes, xr, xdr, n_embd), -(double) limit), (double) limit);
                        const size_t idx = static_cast<size_t>(r) * n_ff + f;
                        fp64_ref[idx] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
                        deq_got[idx] = static_cast<float>(hq_i8[idx]) * got_sc;
                    }
                }
            }
        }
        const Fp32Stats st = compare_fp32(fp64_ref.data(), deq_got.data(), fp64_ref.size());
        if (st.nan_cnt != 0 || !(st.cos >= 0.9999)) { std::fprintf(stderr, "FAIL [fp64:%s]\n", label); std::exit(1); }
    }
    std::printf("[PASS] gu:Q6_K:%-22s (tile=%3d n_embd=%d n_ff=%d n_cached=%d rc=%d) 0-ULP\n",
                label, force_tile, n_embd, n_ff, n_cached, rc);
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_gu)); CK(cudaFree(d_hq_got)); CK(cudaFree(d_hq_ref)); CK(cudaFree(d_xq));
    CK(cudaFree(d_tok)); CK(cudaFree(d_bounds)); CK(cudaFree(d_slot_at)); CK(cudaFree(d_slots));
}

void test_e2e_and_cuda_graph(int force_tile, const char* label) {
    const int n_embd = 2048, n_ff = 512, q_rows = 64, acc_rows = 64;
    const std::vector<int> cn_cases = (force_tile == 128) ? std::vector<int>{131, 95, 160, 70} : std::vector<int>{17, 64, 33, 5};
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();

    const size_t gu_bytes = static_cast<size_t>(n_ff) * 8u * kQ6kSbBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * 2u * kQ6kSbBytes;
    const size_t down_off = 2u * gu_bytes;
    const size_t slot_stride = (down_off + d_bytes + 15u) & ~size_t(15u);

    std::mt19937 rng(20270104u + force_tile);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(n_cached - 1 - g) * slot_stride;
    std::vector<uint8_t> h_slots(static_cast<size_t>(n_cached) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        fill_q6k(h_slots.data() + slot_at[g], (2u * gu_bytes) / kQ6kSbBytes, rng);
        fill_q6k(h_slots.data() + slot_at[g] + down_off, d_bytes / kQ6kSbBytes, rng);
    }
    std::vector<uint8_t> h_xq; fill_xq(h_xq, q_rows, n_embd, rng, -1);
    std::uniform_int_distribution<int32_t> td(0, q_rows - 1);
    std::uniform_real_distribution<float> wd(0.1f, 1.0f);
    std::vector<int32_t> tok_ids(rc); std::vector<float> row_w(rc);
    for (int i = 0; i < rc; ++i) { tok_ids[i] = td(rng); row_w[i] = wd(rng); }

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t out_bytes = static_cast<size_t>(acc_rows) * n_embd * sizeof(float);
    const size_t scratch_bytes = std::max<size_t>(4096u, tc::required_scratch_bytes(n_cached, rc));

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr; int32_t *d_bounds = nullptr, *d_tok = nullptr;
    float *d_row_w = nullptr, *d_out_eager = nullptr, *d_out_g1 = nullptr;
    CK(cudaMalloc(&d_slots, h_slots.size())); CK(cudaMalloc(&d_slot_at, slot_at.size() * 8));
    CK(cudaMalloc(&d_bounds, bounds.size() * 4)); CK(cudaMalloc(&d_tok, tok_ids.size() * 4));
    CK(cudaMalloc(&d_row_w, row_w.size() * 4)); CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq, hq_bytes)); CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMalloc(&d_out_eager, out_bytes)); CK(cudaMalloc(&d_out_g1, out_bytes));
    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr; CK(cudaStreamCreate(&stream));
    tc::set_override(1); kq::set_override(1); tc::set_tile_override(force_tile);

    auto launch = [&](float* out_ptr) {
        CK(cudaMemsetAsync(out_ptr, 0, out_bytes, stream));
        tc::Args a{};
        a.slot0 = d_slots; a.slot_at = d_slot_at; a.bounds = d_bounds; a.tok_ids = d_tok;
        a.xq = d_xq; a.hq = d_hq; a.scratch = d_scratch; a.scratch_bytes = scratch_bytes;
        a.gu_bytes = gu_bytes; a.n_cached = n_cached; a.rc = rc; a.q_rows = q_rows;
        a.n_embd = n_embd; a.n_ff = n_ff; a.gu_type = kTypeQ6K; a.u_type = kTypeQ6K; a.clamp_limit = 7.0f;
        if (!tc::run_gu(a, stream, true)) { std::fprintf(stderr, "FAIL [graph:%s] gu\n", label); std::exit(1); }
        kq::Args ka{};
        ka.slot0 = d_slots; ka.slot_at = d_slot_at; ka.bounds = d_bounds; ka.tok_ids = d_tok; ka.row_w = d_row_w;
        ka.hq = d_hq; ka.out = out_ptr; ka.scratch = d_scratch; ka.scratch_bytes = scratch_bytes;
        ka.d_bytes = d_bytes; ka.down_off = down_off; ka.n_cached = n_cached; ka.rc = rc; ka.acc_rows = acc_rows;
        ka.n_embd = n_embd; ka.n_ff = n_ff; ka.d_type = kTypeQ6K;
        if (!kq::run_dn_scatter(ka, stream, true)) { std::fprintf(stderr, "FAIL [graph:%s] dn\n", label); std::exit(1); }
    };

    launch(d_out_eager); CK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> hq_e(hq_bytes), hq_1(hq_bytes), hq_2(hq_bytes);
    std::vector<float> out_e(out_bytes / 4), out_1(out_bytes / 4), out_2(out_bytes / 4);
    CK(cudaMemcpy(hq_e.data(), d_hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_e.data(), d_out_eager, out_bytes, cudaMemcpyDeviceToHost));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch(d_out_g1);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    CK(cudaMemsetAsync(d_hq, 0x33, hq_bytes, stream));
    CK(cudaGraphLaunch(exec, stream)); CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hq_1.data(), d_hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_1.data(), d_out_g1, out_bytes, cudaMemcpyDeviceToHost));

    CK(cudaMemsetAsync(d_hq, 0x77, hq_bytes, stream));
    CK(cudaGraphLaunch(exec, stream)); CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hq_2.data(), d_hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_2.data(), d_out_g1, out_bytes, cudaMemcpyDeviceToHost));

    tc::set_tile_override(-1); kq::set_override(-1); tc::set_override(-1);
    if (std::memcmp(hq_e.data(), hq_1.data(), hq_bytes) != 0 || std::memcmp(hq_1.data(), hq_2.data(), hq_bytes) != 0) {
        std::fprintf(stderr, "FAIL [graph:%s]: GU mismatch\n", label); std::exit(1);
    }
    const Fp32Stats s1 = compare_fp32(out_e.data(), out_1.data(), out_e.size());
    const Fp32Stats s2 = compare_fp32(out_1.data(), out_2.data(), out_1.size());
    if (s1.nan_cnt || s2.nan_cnt || !(s1.cos >= 0.999999) || !(s2.cos >= 0.999999)) {
        std::fprintf(stderr, "FAIL [graph:%s]: DN mismatch\n", label); std::exit(1);
    }
    std::printf("[PASS] graph:%-20s (tile=%3d) GU 0-ULP + DN cos=%.7f/replay cos=%.7f\n", label, force_tile, s1.cos, s2.cos);
    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph)); CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_g1)); CK(cudaFree(d_out_eager)); CK(cudaFree(d_scratch)); CK(cudaFree(d_hq));
    CK(cudaFree(d_xq)); CK(cudaFree(d_row_w)); CK(cudaFree(d_tok)); CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at)); CK(cudaFree(d_slots));
}

void test_parity_gu_q80(int n_embd, int n_ff, float limit, const std::vector<int>& cn_cases,
                        int force_tile, const char* label, bool check_fp64 = false) {
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int64_t q_rows = 256;

    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kQ80SbBytes;
    const size_t slot_stride = (2u * gu_bytes + 15u) & ~size_t(15u);
    const int n_slots = n_cached + 4;

    std::mt19937 rng(20270201u + n_embd + n_ff + force_tile * 17 + static_cast<uint32_t>(std::isfinite(limit)));
    std::vector<int> perm(n_slots); std::iota(perm.begin(), perm.end(), 0); std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0xCC);
    for (int g = 0; g < n_cached; ++g)
        fill_q8_0(h_slots.data() + static_cast<size_t>(slot_at[g]), (2u * gu_bytes) / kQ80BlkBytes, rng);

    std::vector<uint8_t> h_xq; fill_xq(h_xq, q_rows, n_embd, rng, 0);
    std::uniform_int_distribution<int32_t> td(0, static_cast<int32_t>(q_rows - 1));
    std::vector<int32_t> tok_ids(rc);
    for (int i = 0; i < rc; ++i) tok_ids[i] = (i == 0) ? 0 : td(rng);

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t gu_tmp_bytes = static_cast<size_t>(rc) * static_cast<size_t>(2 * n_ff) * sizeof(float);
    const size_t scratch_bytes = std::max(gu_tmp_bytes, tc::required_scratch_bytes(n_cached, rc));

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq_ref = nullptr, *d_hq_got = nullptr;
    int64_t* d_slot_at = nullptr; int32_t *d_bounds = nullptr, *d_tok = nullptr; float* d_gu = nullptr;
    CK(cudaMalloc(&d_slots, h_slots.size())); CK(cudaMalloc(&d_slot_at, slot_at.size() * 8));
    CK(cudaMalloc(&d_bounds, bounds.size() * 4)); CK(cudaMalloc(&d_tok, tok_ids.size() * 4));
    CK(cudaMalloc(&d_xq, h_xq.size())); CK(cudaMalloc(&d_hq_ref, hq_bytes));
    CK(cudaMalloc(&d_hq_got, hq_bytes)); CK(cudaMalloc(&d_gu, scratch_bytes));
    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hq_ref, 0xA5, hq_bytes)); CK(cudaMemset(d_hq_got, 0x5A, hq_bytes));

    cudaStream_t stream = nullptr; CK(cudaStreamCreate(&stream));
    run_ref_grouped_type(kTypeQ8_0, d_slots, d_slot_at, bounds, d_bounds, d_tok, d_xq, q_rows, d_gu, 2 * n_ff, n_embd, slot_stride, stream);
    p::swiglu_clamp_i8_rows(d_gu, d_hq_ref, n_ff, rc, limit, stream, nullptr);
    CK(cudaStreamSynchronize(stream));

    tc::set_override(1); tc::set_tile_override(force_tile);
    tc::Args args{};
    args.slot0 = d_slots; args.slot_at = d_slot_at; args.bounds = d_bounds; args.tok_ids = d_tok;
    args.xq = d_xq; args.hq = d_hq_got; args.scratch = d_gu; args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes; args.n_cached = n_cached; args.rc = rc; args.q_rows = q_rows;
    args.n_embd = n_embd; args.n_ff = n_ff; args.gu_type = kTypeQ8_0; args.u_type = kTypeQ8_0; args.clamp_limit = limit;
    if (!tc::run_gu(args, stream, true)) { std::fprintf(stderr, "FAIL [gu_q80:%s]: run_gu false\n", label); std::exit(1); }
    CK(cudaStreamSynchronize(stream));
    tc::set_tile_override(-1); tc::set_override(-1);

    std::vector<uint8_t> hq_ref(hq_bytes), hq_got(hq_bytes);
    CK(cudaMemcpy(hq_ref.data(), d_hq_ref, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));
    const bool exact_bit = (std::memcmp(hq_ref.data(), hq_got.data(), hq_bytes) == 0);
    const int h_nb = n_ff / 32;
    std::vector<float> deq_ref(static_cast<size_t>(rc) * n_ff), deq_got(static_cast<size_t>(rc) * n_ff);
    const auto* const rq = reinterpret_cast<const int8_t*>(hq_ref.data());
    const auto* const gq = reinterpret_cast<const int8_t*>(hq_got.data());
    const auto* const rd = reinterpret_cast<const float*>(hq_ref.data() + static_cast<size_t>(rc) * n_ff);
    const auto* const gd = reinterpret_cast<const float*>(hq_got.data() + static_cast<size_t>(rc) * n_ff);
    for (int r = 0; r < rc; ++r) {
        for (int b = 0; b < h_nb; ++b) {
            const float sr = rd[static_cast<size_t>(r) * h_nb + b], sg = gd[static_cast<size_t>(r) * h_nb + b];
            for (int l = 0; l < 32; ++l) {
                const size_t idx = static_cast<size_t>(r) * n_ff + b * 32 + l;
                deq_ref[idx] = static_cast<float>(rq[idx]) * sr;
                deq_got[idx] = static_cast<float>(gq[idx]) * sg;
            }
        }
    }
    const Fp32Stats ref_st = compare_fp32(deq_ref.data(), deq_got.data(), deq_ref.size());
    if (ref_st.nan_cnt != 0 || !(ref_st.cos >= 0.999999) || !(ref_st.rel_l2 <= 1e-4)) {
        std::fprintf(stderr, "FAIL [gu_q80:%s]: cos=%.7f rel_l2=%.3e\n", label, ref_st.cos, ref_st.rel_l2); std::exit(1);
    }

    if (check_fp64) {
        const auto* const xq_i8 = reinterpret_cast<const int8_t*>(h_xq.data());
        const auto* const xd_f32 = reinterpret_cast<const float*>(h_xq.data() + static_cast<size_t>(q_rows) * n_embd);
        const size_t row_bytes = static_cast<size_t>(n_embd / 256) * kQ80SbBytes;
        std::vector<float> fp64_ref(static_cast<size_t>(rc) * n_ff);
        for (int g = 0; g < n_cached; ++g) {
            const uint8_t* const gb = h_slots.data() + static_cast<size_t>(slot_at[g]);
            const uint8_t* const ub = gb + gu_bytes;
            for (int r = bounds[g]; r < bounds[g + 1]; ++r) {
                const int tok = tok_ids[r];
                const int8_t* const xr = xq_i8 + static_cast<size_t>(tok) * n_embd;
                const float* const xdr = xd_f32 + static_cast<size_t>(tok) * (n_embd / 32);
                for (int f = 0; f < n_ff; ++f) {
                    double gv = std::min(dot_q8_0_row_fp64(gb + f * row_bytes, xr, xdr, n_embd), (double) limit);
                    double uv = std::min(std::max(dot_q8_0_row_fp64(ub + f * row_bytes, xr, xdr, n_embd), -(double) limit), (double) limit);
                    fp64_ref[static_cast<size_t>(r) * n_ff + f] = static_cast<float>((gv / (1.0 + std::exp(-gv))) * uv);
                }
            }
        }
        const Fp32Stats st64 = compare_fp32(fp64_ref.data(), deq_got.data(), fp64_ref.size());
        if (st64.nan_cnt != 0 || !(st64.cos >= 0.9999)) { std::fprintf(stderr, "FAIL [fp64_q80:%s]\n", label); std::exit(1); }
    }
    std::printf("[PASS] gu:Q8_0:%-22s (tile=%3d n_embd=%d n_ff=%d n_cached=%d rc=%d) %s cos=%.7f\n",
                label, force_tile, n_embd, n_ff, n_cached, rc, exact_bit ? "0-ULP" : "near", ref_st.cos);
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_gu)); CK(cudaFree(d_hq_got)); CK(cudaFree(d_hq_ref)); CK(cudaFree(d_xq));
    CK(cudaFree(d_tok)); CK(cudaFree(d_bounds)); CK(cudaFree(d_slot_at)); CK(cudaFree(d_slots));
}

void test_parity_dn_q80(int n_embd, int n_ff, const std::vector<int>& cn_cases,
                        int force_tile, const char* label, bool check_fp64 = false) {
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int acc_rows = 64;

    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * kQ80SbBytes;
    const size_t down_off = 256u;
    const size_t slot_stride = (down_off + d_bytes + 15u) & ~size_t(15u);
    const int n_slots = n_cached + 4;

    std::mt19937 rng(20270211u + n_embd + n_ff + force_tile * 19);
    std::vector<int> perm(n_slots); std::iota(perm.begin(), perm.end(), 0); std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0xCC);
    for (int g = 0; g < n_cached; ++g)
        fill_q8_0(h_slots.data() + static_cast<size_t>(slot_at[g]) + down_off, d_bytes / kQ80BlkBytes, rng);

    std::vector<uint8_t> h_hq; fill_xq(h_hq, rc, n_ff, rng, 0);
    std::uniform_int_distribution<int32_t> td(0, acc_rows - 1);
    std::uniform_real_distribution<float> wd(-0.75f, 1.25f);
    std::vector<int32_t> tok_ids(rc);
    std::vector<float> row_w(rc);
    for (int i = 0; i < rc; ++i) { tok_ids[i] = td(rng); row_w[i] = wd(rng); }
    // Verify OOB tok_ids guard skips negative and >= acc_rows safely.
    if (rc >= 3) { tok_ids[rc - 2] = -1; tok_ids[rc - 1] = acc_rows; }

    const size_t out_bytes = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t dx_bytes = static_cast<size_t>(rc) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t scratch_bytes = std::max<size_t>(4096u, tc::required_scratch_bytes(n_cached, rc));

    uint8_t *d_slots = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr; int32_t *d_bounds = nullptr, *d_tok = nullptr;
    float *d_row_w = nullptr, *d_dx = nullptr, *d_out_got = nullptr;
    CK(cudaMalloc(&d_slots, h_slots.size())); CK(cudaMalloc(&d_slot_at, slot_at.size() * 8));
    CK(cudaMalloc(&d_bounds, bounds.size() * 4)); CK(cudaMalloc(&d_tok, tok_ids.size() * 4));
    CK(cudaMalloc(&d_row_w, row_w.size() * 4)); CK(cudaMalloc(&d_hq, h_hq.size()));
    CK(cudaMalloc(&d_scratch, scratch_bytes)); CK(cudaMalloc(&d_dx, dx_bytes)); CK(cudaMalloc(&d_out_got, out_bytes));
    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hq, h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));

    // Seed non-zero initial values in out[] (models shared-expert residual accumulated into fo_).
    std::vector<float> h_init(static_cast<size_t>(acc_rows) * n_embd);
    for (size_t i = 0; i < h_init.size(); ++i) h_init[i] = wd(rng);
    CK(cudaMemcpy(d_out_got, h_init.data(), out_bytes, cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr; CK(cudaStreamCreate(&stream));
    run_ref_grouped_type(kTypeQ8_0, d_slots + down_off, d_slot_at, bounds, d_bounds, nullptr, d_hq, rc, d_dx,
                         n_embd, n_ff, slot_stride, stream);
    CK(cudaStreamSynchronize(stream));
    std::vector<float> h_dx(static_cast<size_t>(rc) * n_embd);
    CK(cudaMemcpy(h_dx.data(), d_dx, dx_bytes, cudaMemcpyDeviceToHost));
    std::vector<float> h_out_ref = h_init;
    for (int r = 0; r < rc; ++r) {
        const int tok = tok_ids[r];
        if (tok < 0 || tok >= acc_rows) continue;
        const float w = row_w[r];
        for (int c = 0; c < n_embd; ++c) h_out_ref[static_cast<size_t>(tok) * n_embd + c] += h_dx[static_cast<size_t>(r) * n_embd + c] * w;
    }

    tc::set_override(1); tc::set_tile_override(force_tile);
    tc::Args args{};
    args.slot0 = d_slots; args.slot_at = d_slot_at; args.bounds = d_bounds; args.tok_ids = d_tok; args.row_w = d_row_w;
    args.hq = d_hq; args.out = d_out_got; args.scratch = d_scratch; args.scratch_bytes = scratch_bytes;
    args.d_bytes = d_bytes; args.down_off = down_off; args.n_cached = n_cached; args.rc = rc; args.acc_rows = acc_rows;
    args.n_embd = n_embd; args.n_ff = n_ff; args.d_type = kTypeQ8_0;
    if (!tc::run_dn_scatter(args, stream, true)) { std::fprintf(stderr, "FAIL [dn_q80:%s]: run_dn_scatter false\n", label); std::exit(1); }
    CK(cudaStreamSynchronize(stream));
    tc::set_tile_override(-1); tc::set_override(-1);

    std::vector<float> h_out_got(static_cast<size_t>(acc_rows) * n_embd);
    CK(cudaMemcpy(h_out_got.data(), d_out_got, out_bytes, cudaMemcpyDeviceToHost));
    const Fp32Stats st = compare_fp32(h_out_ref.data(), h_out_got.data(), h_out_ref.size());
    if (st.nan_cnt != 0 || !(st.cos >= 0.999999) || !(st.rel_l2 <= 1e-5)) {
        std::fprintf(stderr, "FAIL [dn_q80:%s]: cos=%.7f rel_l2=%.3e max_abs=%.3e\n", label, st.cos, st.rel_l2, st.max_abs);
        std::exit(1);
    }

    if (check_fp64) {
        const auto* const hq_i8 = reinterpret_cast<const int8_t*>(h_hq.data());
        const auto* const hd_f32 = reinterpret_cast<const float*>(h_hq.data() + static_cast<size_t>(rc) * n_ff);
        const size_t row_bytes = static_cast<size_t>(n_ff / 256) * kQ80SbBytes;
        std::vector<double> acc64(h_init.begin(), h_init.end());
        for (int g = 0; g < n_cached; ++g) {
            const uint8_t* const db = h_slots.data() + static_cast<size_t>(slot_at[g]) + down_off;
            for (int r = bounds[g]; r < bounds[g + 1]; ++r) {
                const int tok = tok_ids[r];
                if (tok < 0 || tok >= acc_rows) continue;
                const double w = static_cast<double>(row_w[r]);
                const int8_t* const hr = hq_i8 + static_cast<size_t>(r) * n_ff;
                const float* const hdr = hd_f32 + static_cast<size_t>(r) * (n_ff / 32);
                for (int c = 0; c < n_embd; ++c)
                    acc64[static_cast<size_t>(tok) * n_embd + c] += dot_q8_0_row_fp64(db + c * row_bytes, hr, hdr, n_ff) * w;
            }
        }
        std::vector<float> fp64_ref(acc64.size());
        for (size_t i = 0; i < acc64.size(); ++i) fp64_ref[i] = static_cast<float>(acc64[i]);
        const Fp32Stats st64 = compare_fp32(fp64_ref.data(), h_out_got.data(), fp64_ref.size());
        if (st64.nan_cnt != 0 || !(st64.cos >= 0.999999) || !(st64.rel_l2 <= 1e-5)) {
            std::fprintf(stderr, "FAIL [dn_q80_fp64:%s]: cos=%.7f rel_l2=%.3e\n", label, st64.cos, st64.rel_l2);
            std::exit(1);
        }
    }
    std::printf("[PASS] dn:Q8_0:%-22s (tile=%3d n_embd=%d n_ff=%d n_cached=%d rc=%d) cos=%.7f rel_l2=%.2e\n",
                label, force_tile, n_embd, n_ff, n_cached, rc, st.cos, st.rel_l2);
    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_got)); CK(cudaFree(d_dx)); CK(cudaFree(d_scratch)); CK(cudaFree(d_hq));
    CK(cudaFree(d_row_w)); CK(cudaFree(d_tok)); CK(cudaFree(d_bounds)); CK(cudaFree(d_slot_at)); CK(cudaFree(d_slots));
}

void test_e2e_and_cuda_graph_q80(int force_tile, const char* label) {
    const int n_embd = 2048, n_ff = 512, q_rows = 64, acc_rows = 64;
    const std::vector<int> cn_cases = (force_tile == 128) ? std::vector<int>{131, 95, 160, 70} : std::vector<int>{17, 64, 33, 5};
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();

    const size_t gu_bytes = static_cast<size_t>(n_ff) * 8u * kQ80SbBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * 2u * kQ80SbBytes;
    const size_t down_off = 2u * gu_bytes;
    const size_t slot_stride = (down_off + d_bytes + 15u) & ~size_t(15u);

    std::mt19937 rng(20270221u + force_tile);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(n_cached - 1 - g) * slot_stride;
    std::vector<uint8_t> h_slots(static_cast<size_t>(n_cached) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        fill_q8_0(h_slots.data() + slot_at[g], (2u * gu_bytes) / kQ80BlkBytes, rng);
        fill_q8_0(h_slots.data() + slot_at[g] + down_off, d_bytes / kQ80BlkBytes, rng);
    }
    std::vector<uint8_t> h_xq; fill_xq(h_xq, q_rows, n_embd, rng, -1);
    std::uniform_int_distribution<int32_t> td(0, q_rows - 1);
    std::uniform_real_distribution<float> wd(0.1f, 1.0f);
    std::vector<int32_t> tok_ids(rc); std::vector<float> row_w(rc);
    for (int i = 0; i < rc; ++i) { tok_ids[i] = td(rng); row_w[i] = wd(rng); }

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t out_bytes = static_cast<size_t>(acc_rows) * n_embd * sizeof(float);
    const size_t scratch_bytes = std::max<size_t>(4096u, tc::required_scratch_bytes(n_cached, rc));

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr; int32_t *d_bounds = nullptr, *d_tok = nullptr;
    float *d_row_w = nullptr, *d_out_eager = nullptr, *d_out_g1 = nullptr;
    CK(cudaMalloc(&d_slots, h_slots.size())); CK(cudaMalloc(&d_slot_at, slot_at.size() * 8));
    CK(cudaMalloc(&d_bounds, bounds.size() * 4)); CK(cudaMalloc(&d_tok, tok_ids.size() * 4));
    CK(cudaMalloc(&d_row_w, row_w.size() * 4)); CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq, hq_bytes)); CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMalloc(&d_out_eager, out_bytes)); CK(cudaMalloc(&d_out_g1, out_bytes));
    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * 8, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * 4, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr; CK(cudaStreamCreate(&stream));
    tc::set_override(1); tc::set_tile_override(force_tile);

    auto launch = [&](float* out_ptr) {
        CK(cudaMemsetAsync(out_ptr, 0, out_bytes, stream));
        tc::Args a{};
        a.slot0 = d_slots; a.slot_at = d_slot_at; a.bounds = d_bounds; a.tok_ids = d_tok; a.row_w = d_row_w;
        a.xq = d_xq; a.hq = d_hq; a.out = out_ptr; a.scratch = d_scratch; a.scratch_bytes = scratch_bytes;
        a.gu_bytes = gu_bytes; a.d_bytes = d_bytes; a.down_off = down_off;
        a.n_cached = n_cached; a.rc = rc; a.q_rows = q_rows; a.acc_rows = acc_rows;
        a.n_embd = n_embd; a.n_ff = n_ff; a.gu_type = kTypeQ8_0; a.u_type = kTypeQ8_0; a.d_type = kTypeQ8_0;
        a.clamp_limit = 7.0f;
        if (!tc::run_gu(a, stream, true)) { std::fprintf(stderr, "FAIL [graph_q80:%s] gu\n", label); std::exit(1); }
        // Reuse the exact GroupDesc plan produced by run_gu (plan_groups=false).
        if (!tc::run_dn_scatter(a, stream, false)) { std::fprintf(stderr, "FAIL [graph_q80:%s] dn\n", label); std::exit(1); }
    };

    launch(d_out_eager); CK(cudaStreamSynchronize(stream));
    std::vector<uint8_t> hq_e(hq_bytes), hq_1(hq_bytes), hq_2(hq_bytes);
    std::vector<float> out_e(out_bytes / 4), out_1(out_bytes / 4), out_2(out_bytes / 4);
    CK(cudaMemcpy(hq_e.data(), d_hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_e.data(), d_out_eager, out_bytes, cudaMemcpyDeviceToHost));

    cudaGraph_t graph = nullptr; cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    launch(d_out_g1);
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    CK(cudaMemsetAsync(d_hq, 0x33, hq_bytes, stream));
    CK(cudaGraphLaunch(exec, stream)); CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hq_1.data(), d_hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_1.data(), d_out_g1, out_bytes, cudaMemcpyDeviceToHost));

    CK(cudaMemsetAsync(d_hq, 0x77, hq_bytes, stream));
    CK(cudaGraphLaunch(exec, stream)); CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hq_2.data(), d_hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_2.data(), d_out_g1, out_bytes, cudaMemcpyDeviceToHost));

    tc::set_tile_override(-1); tc::set_override(-1);
    if (std::memcmp(hq_e.data(), hq_1.data(), hq_bytes) != 0 || std::memcmp(hq_1.data(), hq_2.data(), hq_bytes) != 0) {
        std::fprintf(stderr, "FAIL [graph_q80:%s]: GU mismatch\n", label); std::exit(1);
    }
    const Fp32Stats s1 = compare_fp32(out_e.data(), out_1.data(), out_e.size());
    const Fp32Stats s2 = compare_fp32(out_1.data(), out_2.data(), out_1.size());
    if (s1.nan_cnt || s2.nan_cnt || !(s1.cos >= 0.999999) || !(s2.cos >= 0.999999)) {
        std::fprintf(stderr, "FAIL [graph_q80:%s]: DN mismatch\n", label); std::exit(1);
    }
    std::printf("[PASS] graph:%-20s (tile=%3d) GU 0-ULP + DN(reuse-plan) cos=%.7f/replay cos=%.7f\n",
                label, force_tile, s1.cos, s2.cos);
    CK(cudaGraphExecDestroy(exec)); CK(cudaGraphDestroy(graph)); CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_g1)); CK(cudaFree(d_out_eager)); CK(cudaFree(d_scratch)); CK(cudaFree(d_hq));
    CK(cudaFree(d_xq)); CK(cudaFree(d_row_w)); CK(cudaFree(d_tok)); CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at)); CK(cudaFree(d_slots));
}

void run_gate0_microbench_q80() {
    std::printf("\n--- Gate 0 Microbenchmark (Q8_0 GU+DN 2048x512, 256 experts, SM100+ TC vs base) ---\n");
    const int n_embd = 2048, n_ff = 512, n_cached = 256;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * 8u * kQ80SbBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * 2u * kQ80SbBytes;
    const size_t down_off = 2u * gu_bytes;
    const size_t slot_stride = (down_off + d_bytes + 15u) & ~size_t(15u);
    cudaStream_t stream = nullptr; CK(cudaStreamCreate(&stream));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    std::mt19937 rng(42u);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(g) * slot_stride;
    uint8_t* d_slots = nullptr; int64_t* d_slot_at = nullptr;
    CK(cudaMalloc(&d_slots, static_cast<size_t>(n_cached) * slot_stride));
    CK(cudaMalloc(&d_slot_at, n_cached * 8));
    std::vector<uint8_t> h_one(slot_stride, 0);
    fill_q8_0(h_one.data(), (2u * gu_bytes) / kQ80BlkBytes, rng);
    fill_q8_0(h_one.data() + down_off, d_bytes / kQ80BlkBytes, rng);
    for (int g = 0; g < n_cached; ++g) CK(cudaMemcpy(d_slots + g * slot_stride, h_one.data(), slot_stride, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), n_cached * 8, cudaMemcpyHostToDevice));

    for (int rpe : {32, 128, 512}) {
        const int rc = n_cached * rpe, n_tok = rc / 8;
        std::vector<int32_t> bounds(n_cached + 1, 0), tok_ids(rc);
        std::vector<float> row_w(rc, 0.125f);
        for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + rpe;
        std::uniform_int_distribution<int32_t> td(0, n_tok - 1);
        for (int g = 0; g < n_cached; ++g) {
            for (int r = bounds[g]; r < bounds[g + 1]; ++r) tok_ids[r] = td(rng);
            std::sort(tok_ids.begin() + bounds[g], tok_ids.begin() + bounds[g + 1]);
        }
        std::vector<uint8_t> h_xq; fill_xq(h_xq, n_tok, n_embd, rng, -1);
        const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
        const size_t scratch_bytes = std::max(static_cast<size_t>(rc) * (2 * n_ff) * 4u, tc::required_scratch_bytes(n_cached, rc));
        const size_t dx_bytes = static_cast<size_t>(rc) * n_embd * sizeof(float);
        const size_t out_bytes = static_cast<size_t>(n_tok) * n_embd * sizeof(float);
        int32_t *d_bounds = nullptr, *d_tok = nullptr; uint8_t *d_xq = nullptr, *d_hq = nullptr;
        float *d_gu = nullptr, *d_dx = nullptr, *d_out = nullptr, *d_row_w = nullptr;
        CK(cudaMalloc(&d_bounds, bounds.size() * 4)); CK(cudaMalloc(&d_tok, tok_ids.size() * 4));
        CK(cudaMalloc(&d_row_w, row_w.size() * 4)); CK(cudaMalloc(&d_xq, h_xq.size()));
        CK(cudaMalloc(&d_hq, hq_bytes)); CK(cudaMalloc(&d_gu, scratch_bytes));
        CK(cudaMalloc(&d_dx, dx_bytes)); CK(cudaMalloc(&d_out, out_bytes));
        CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out, 0, out_bytes));
        auto time_ms = [&](auto&& fn) -> float {
            for (int w = 0; w < 3; ++w) fn();
            CK(cudaStreamSynchronize(stream));
            CK(cudaEventRecord(ev0, stream));
            for (int it = 0; it < 10; ++it) fn();
            CK(cudaEventRecord(ev1, stream)); CK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1)); return ms / 10.0f;
        };
        const float base_gu_ms = time_ms([&]() {
            run_ref_grouped_type(kTypeQ8_0, d_slots, d_slot_at, bounds, d_bounds, d_tok, d_xq, n_tok, d_gu, 2 * n_ff, n_embd, slot_stride, stream);
            p::swiglu_clamp_i8_rows(d_gu, d_hq, n_ff, rc, 7.0f, stream, nullptr);
        });
        const float base_dn_ms = time_ms([&]() {
            run_ref_grouped_type(kTypeQ8_0, d_slots + down_off, d_slot_at, bounds, d_bounds, nullptr, d_hq, rc, d_dx, n_embd, n_ff, slot_stride, stream);
        });
        tc::Args a{};
        a.slot0 = d_slots; a.slot_at = d_slot_at; a.bounds = d_bounds; a.tok_ids = d_tok; a.row_w = d_row_w;
        a.xq = d_xq; a.hq = d_hq; a.out = d_out; a.scratch = d_gu; a.scratch_bytes = scratch_bytes;
        a.gu_bytes = gu_bytes; a.d_bytes = d_bytes; a.down_off = down_off;
        a.n_cached = n_cached; a.rc = rc; a.q_rows = n_tok; a.acc_rows = n_tok;
        a.n_embd = n_embd; a.n_ff = n_ff; a.gu_type = kTypeQ8_0; a.u_type = kTypeQ8_0; a.d_type = kTypeQ8_0;
        a.clamp_limit = 7.0f;
        tc::set_override(1);
        tc::set_tile_override(64);
        const float tc64_gu = time_ms([&]() { tc::run_gu(a, stream, true); });
        const float tc64_dn = time_ms([&]() { tc::run_dn_scatter(a, stream, false); });
        tc::set_tile_override(128);
        const float tc128_gu = time_ms([&]() { tc::run_gu(a, stream, true); });
        const float tc128_dn = time_ms([&]() { tc::run_dn_scatter(a, stream, false); });
        tc::set_tile_override(-1); tc::set_override(-1);
        std::printf("  [Q8_0 tok=%5d rpe=%3d] GU: base=%.3f tc64=%.3f(%.2fx) tc128=%.3f(%.2fx) | "
                    "DN: base_gemm=%.3f tc64=%.3f(%.2fx) tc128=%.3f(%.2fx)\n",
                    n_tok, rpe, base_gu_ms, tc64_gu, base_gu_ms / tc64_gu, tc128_gu, base_gu_ms / tc128_gu,
                    base_dn_ms, tc64_dn, base_dn_ms / tc64_dn, tc128_dn, base_dn_ms / tc128_dn);
        CK(cudaFree(d_out)); CK(cudaFree(d_dx)); CK(cudaFree(d_gu)); CK(cudaFree(d_hq));
        CK(cudaFree(d_xq)); CK(cudaFree(d_row_w)); CK(cudaFree(d_tok)); CK(cudaFree(d_bounds));
    }
    CK(cudaFree(d_slot_at)); CK(cudaFree(d_slots));
    CK(cudaEventDestroy(ev1)); CK(cudaEventDestroy(ev0)); CK(cudaStreamDestroy(stream));
}

void run_gate0_microbench() {
    std::printf("\n--- Gate 0 Microbenchmark (Q6_K GU 2048x512, 256 experts, 256T 2Mx4N vs base) ---\n");
    const int n_embd = 2048, n_ff = 512, n_cached = 256;
    const size_t gu_bytes = static_cast<size_t>(n_ff) * 8u * kQ6kSbBytes;
    const size_t slot_stride = (2u * gu_bytes + 15u) & ~size_t(15u);
    cudaStream_t stream = nullptr; CK(cudaStreamCreate(&stream));
    cudaEvent_t ev0 = nullptr, ev1 = nullptr; CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    std::mt19937 rng(42u);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(g) * slot_stride;
    uint8_t* d_slots = nullptr; int64_t* d_slot_at = nullptr;
    CK(cudaMalloc(&d_slots, static_cast<size_t>(n_cached) * slot_stride));
    CK(cudaMalloc(&d_slot_at, n_cached * 8));
    std::vector<uint8_t> h_one(slot_stride, 0); fill_q6k(h_one.data(), (2u * gu_bytes) / kQ6kSbBytes, rng);
    for (int g = 0; g < n_cached; ++g) CK(cudaMemcpy(d_slots + g * slot_stride, h_one.data(), slot_stride, cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), n_cached * 8, cudaMemcpyHostToDevice));

    for (int rpe : {32, 128, 512}) {
        const int rc = n_cached * rpe, n_tok = rc / 8;
        std::vector<int32_t> bounds(n_cached + 1, 0), tok_ids(rc);
        for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + rpe;
        std::uniform_int_distribution<int32_t> td(0, n_tok - 1);
        for (int g = 0; g < n_cached; ++g) {
            for (int r = bounds[g]; r < bounds[g + 1]; ++r) tok_ids[r] = td(rng);
            std::sort(tok_ids.begin() + bounds[g], tok_ids.begin() + bounds[g + 1]);
        }
        std::vector<uint8_t> h_xq; fill_xq(h_xq, n_tok, n_embd, rng, -1);
        const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
        const size_t scratch_bytes = std::max(static_cast<size_t>(rc) * (2 * n_ff) * 4u, tc::required_scratch_bytes(n_cached, rc));
        int32_t *d_bounds = nullptr, *d_tok = nullptr; uint8_t *d_xq = nullptr, *d_hq = nullptr; float* d_gu = nullptr;
        CK(cudaMalloc(&d_bounds, bounds.size() * 4)); CK(cudaMalloc(&d_tok, tok_ids.size() * 4));
        CK(cudaMalloc(&d_xq, h_xq.size())); CK(cudaMalloc(&d_hq, hq_bytes)); CK(cudaMalloc(&d_gu, scratch_bytes));
        CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
        auto time_ms = [&](auto&& fn) -> float {
            for (int w = 0; w < 3; ++w) fn();
            CK(cudaStreamSynchronize(stream));
            CK(cudaEventRecord(ev0, stream));
            for (int it = 0; it < 10; ++it) fn();
            CK(cudaEventRecord(ev1, stream)); CK(cudaEventSynchronize(ev1));
            float ms = 0.0f; CK(cudaEventElapsedTime(&ms, ev0, ev1)); return ms / 10.0f;
        };
        const float base_ms = time_ms([&]() {
            run_ref_grouped(d_slots, d_slot_at, bounds, d_bounds, d_tok, d_xq, n_tok, d_gu, 2 * n_ff, n_embd, slot_stride, stream);
            p::swiglu_clamp_i8_rows(d_gu, d_hq, n_ff, rc, 7.0f, stream, nullptr);
        });
        tc::Args a{};
        a.slot0 = d_slots; a.slot_at = d_slot_at; a.bounds = d_bounds; a.tok_ids = d_tok;
        a.xq = d_xq; a.hq = d_hq; a.scratch = d_gu; a.scratch_bytes = scratch_bytes;
        a.gu_bytes = gu_bytes; a.n_cached = n_cached; a.rc = rc; a.q_rows = n_tok;
        a.n_embd = n_embd; a.n_ff = n_ff; a.gu_type = kTypeQ6K; a.u_type = kTypeQ6K; a.clamp_limit = 7.0f;
        tc::set_override(1);
        tc::set_tile_override(64);  const float t64 = time_ms([&]() { tc::run_gu(a, stream, true); });
        tc::set_tile_override(128); const float t128 = time_ms([&]() { tc::run_gu(a, stream, true); });
        tc::set_tile_override(-1); tc::set_override(-1);
        std::printf("  [GU Q6_K tok=%5d rpe=%3d] base=%.3f ms | tc64=%.3f ms (%.2fx) | tc128_256T_2Mx4N=%.3f ms (%.2fx)\n",
                    n_tok, rpe, base_ms, t64, base_ms / t64, t128, base_ms / t128);
        CK(cudaFree(d_gu)); CK(cudaFree(d_hq)); CK(cudaFree(d_xq)); CK(cudaFree(d_tok)); CK(cudaFree(d_bounds));
    }
    CK(cudaFree(d_slot_at)); CK(cudaFree(d_slots));
    CK(cudaEventDestroy(ev1)); CK(cudaEventDestroy(ev0)); CK(cudaStreamDestroy(stream));
}

}  // namespace

int main(int argc, char** argv) {
    bool no_bench = false;
    for (int i = 1; i < argc; ++i) if (std::strcmp(argv[i], "--no-bench") == 0) no_bench = true;
    int dev_cnt = 0;
    if (cudaGetDeviceCount(&dev_cnt) != cudaSuccess || dev_cnt <= 0) return 77;
    if (!tc::device_supported()) return 77;

    test_enabled_precedence();
    test_negative_guards();

    const std::vector<int> cn64 = {1, 7, 33, 63, 64, 65, 96, 127, 130, 0, 15};
    const std::vector<int> cn128 = {1, 63, 64, 65, 127, 128, 129, 257, 0, 140};
    std::vector<int> cn260(260, 0);
    for (int i = 0; i < 260; ++i) cn260[i] = (i % 7 == 0) ? 0 : (1 + (i * 11) % 73);

    test_parity_gu(2048, 512, 7.0f, cn64, 64, "qwen4_lim7_64", false);
    test_parity_gu(2048, 512, std::numeric_limits<float>::infinity(), cn64, 64, "qwen4_inf_64", false);
    test_parity_gu(2048, 512, 7.0f, cn128, 128, "qwen4_lim7_128", false);
    test_parity_gu(2048, 512, std::numeric_limits<float>::infinity(), cn128, 128, "qwen4_inf_128", false);
    test_parity_gu(768, 256, 7.0f, {5, 65, 130}, 64, "gen_odd_nsb_64", true);
    test_parity_gu(768, 256, 7.0f, {5, 65, 130}, 128, "gen_odd_nsb_128", true);
    test_parity_gu(1024, 256, 7.0f, {3, 64, 129}, 128, "gen_even_nsb_128", true);
    test_parity_gu(2048, 512, 7.0f, cn260, 64, "multi_iter_260_64", false);
    test_parity_gu(2048, 512, 7.0f, cn260, 128, "multi_iter_260_128", false);

    test_e2e_and_cuda_graph(64, "q6k_e2e_64");
    test_e2e_and_cuda_graph(128, "q6k_e2e_128");

    if (tc::device_supported_q8_0()) {
        test_parity_gu_q80(2048, 512, 7.0f, cn64, 64, "qwen4_lim7_64", false);
        test_parity_gu_q80(2048, 512, std::numeric_limits<float>::infinity(), cn64, 64, "qwen4_inf_64", false);
        test_parity_gu_q80(2048, 512, 7.0f, cn128, 128, "qwen4_lim7_128", false);
        test_parity_gu_q80(2048, 512, std::numeric_limits<float>::infinity(), cn128, 128, "qwen4_inf_128", false);
        test_parity_gu_q80(768, 256, 7.0f, {5, 65, 130}, 64, "gen_odd_nsb_64", true);
        test_parity_gu_q80(768, 256, 7.0f, {5, 65, 130}, 128, "gen_odd_nsb_128", true);
        test_parity_gu_q80(1024, 256, 7.0f, {3, 64, 129}, 128, "gen_even_nsb_128", true);
        test_parity_gu_q80(2048, 512, 7.0f, cn260, 64, "multi_iter_260_64", false);
        test_parity_gu_q80(2048, 512, 7.0f, cn260, 128, "multi_iter_260_128", false);

        test_parity_dn_q80(2048, 512, cn64, 64, "qwen4_dn_64", false);
        test_parity_dn_q80(2048, 512, cn128, 128, "qwen4_dn_128", false);
        test_parity_dn_q80(512, 256, {5, 65, 130}, 64, "gen_256_dn_64", true);
        test_parity_dn_q80(512, 256, {5, 65, 130}, 128, "gen_256_dn_128", true);
        test_parity_dn_q80(768, 768, {3, 64, 129}, 128, "gen_768_dn_128", true);
        test_parity_dn_q80(2048, 512, cn260, 64, "multi_iter_260_dn_64", false);
        test_parity_dn_q80(2048, 512, cn260, 128, "multi_iter_260_dn_128", false);

        test_e2e_and_cuda_graph_q80(64, "q80_e2e_64");
        test_e2e_and_cuda_graph_q80(128, "q80_e2e_128");
    }

    if (!no_bench) {
        run_gate0_microbench();
        if (tc::device_supported_q8_0()) run_gate0_microbench_q80();
    }
    std::printf("\nALL PASS: poly_moe_q6k_q80_tc_test\n");
    return 0;
}
