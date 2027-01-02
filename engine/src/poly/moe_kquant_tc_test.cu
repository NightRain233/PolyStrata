// src/poly/moe_kquant_tc_test.cu - Standalone GPU unit test for moe_kquant_tc (exit 77 if no SM80+ GPU).
//
// Verifies:
//   - enabled() & ext_enabled() precedence with synthetic CudaHwTopo fixtures (sm120-8g-wddm-32g ON/ON,
//     sm89-24g-linux-resident ON/ON, sm89-24g-linux-partial ON/OFF, sm89-16g-wddm-32g ON/OFF,
//     sm120-8g-wddm-16g OFF/OFF, sm89-8g-wddm OFF/OFF, autotune=0 OFF/OFF) + live env + set_override.
//   - Fail-closed negative checks for flag off, ext_enabled() off, wrong types, misaligned pointers/offsets,
//     insufficient scratch, max_groups > 65535, n_embd/n_ff % 256 != 0, gu_bytes/d_bytes mismatch, n_cached == 0,
//     rc == 0, acc_rows <= 0 (and dn_ok() checks: place_ids == nullptr, acc_rows < rc, tok_ids/row_w == nullptr OK).
//   - Strict 0-ULP memcmp parity for run_gu(Q4_K, Q5_K & IQ4_XS) vs gemm_iq_i8_grouped + swiglu_clamp_i8_rows across
//     shuffled slot_at, limit=7.0f and +inf, all-zero activation row, multi-iter n_cached=260, generic even
//     (512 x 256) and odd-n_sb (768 x 256) N_SB_FIXED=0, plus independent host FP64 Q5_K & IQ4_XS mathematical checks.
//   - High-precision parity (cos >= 0.99999, rel_l2 < 1e-5, sentinel intact, out-of-range tok_id/place_id ignored)
//     for run_dn() (deterministic place_ids store, zero atomicAdd, NaN poison overwrite, bitwise 2x memcmp equality,
//     tok_ids/row_w == nullptr even when dn_strip is enabled) and run_dn_scatter() (Q4_K, Q5_K, Q6_K & IQ4_XS) in
//     BOTH 64-tile (avg_rows <= 64) and 128-tile (avg_rows > 64, cn up to 257) modes, generic N_SB_FIXED=0 (even &
//     odd n_sb) with host FP64 Q4_K & IQ4_XS reference checks, sparse staged mode (down_off=0), and run_gu ->
//     run_dn_scatter E2E (Q4_K/Q5_K/IQ4_XS GU x Q4_K/Q5_K/Q6_K/IQ4_XS DN).
//   - CUDA Graph capture + 2x replay byte-identical for run_gu(Q4_K/Q5_K/IQ4_XS) and run_dn_scatter(Q4_K/Q5_K/Q6_K/IQ4_XS).
//   - Quick Gate 0 microbenchmark printout at Qwen4 2048x512 comparing 64-tile & 128-tile GU & DN vs baseline.
#include "cuda_hw_topo.hpp"
#include "moe_kquant_tc.hpp"
#include "strata/kernels/iq_kernels.hpp"
#include "strata/poly/kernels.hpp"

#if !defined(STRATA_GPU_METAL) && !defined(STRATA_GPU_SYCL)
namespace strata::poly {
// Defined in src/poly/kernels.cu (declared in engine.hpp, which standalone .cu tests do not include).
void moe_gather_add(const float* dx, const int32_t* tok_ids, const int32_t* tok_off,
                    const int32_t* row_idx, const float* row_w, float* acc,
                    int n_embd, int n_tok, int n_rows, int acc_rows, void* stream);
}  // namespace strata::poly
#endif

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
namespace tc = strata::poly::moe_kquant_tc;
namespace topo_ns = strata::poly::cuda_detail;

constexpr int kTypeQ4K = 12;
constexpr int kTypeQ5K = 13;
constexpr int kTypeQ6K = 14;
constexpr int kTypeIq4xs = 23;

constexpr size_t kQ4kBlkBytes = 144;
constexpr size_t kQ5kBlkBytes = 176;
constexpr size_t kQ6kBlkBytes = 210;
constexpr size_t kIq4xsBlkBytes = 136;

constexpr uint64_t kGiB = uint64_t(1) << 30;

struct RawQ4kBlk {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qs[128];
};
struct RawQ5kBlk {
    uint16_t d;
    uint16_t dmin;
    uint8_t scales[12];
    uint8_t qh[32];
    uint8_t qs[128];
};
struct RawQ6kBlk {
    uint8_t ql[128];
    uint8_t qh[64];
    int8_t scales[16];
    uint16_t d;
};
struct RawIq4xsBlk {
    uint16_t d;
    uint16_t scales_h;
    uint8_t scales_l[4];
    uint8_t qs[128];
};
static_assert(sizeof(RawQ4kBlk) == kQ4kBlkBytes, "RawQ4kBlk size");
static_assert(sizeof(RawQ5kBlk) == kQ5kBlkBytes, "RawQ5kBlk size");
static_assert(sizeof(RawQ6kBlk) == kQ6kBlkBytes, "RawQ6kBlk size");
static_assert(sizeof(RawIq4xsBlk) == kIq4xsBlkBytes, "RawIq4xsBlk size");

uint16_t f32_to_f16(float f) {
    __half h = __float2half(f);
    uint16_t u = 0;
    std::memcpy(&u, &h, sizeof(u));
    return u;
}

void fill_q4k(uint8_t* dst, size_t n_blk, std::mt19937& rng) {
    std::uniform_int_distribution<uint32_t> bd(0, 255);
    std::uniform_real_distribution<float> dd(0.002f, 0.04f);
    for (size_t i = 0; i < n_blk; ++i) {
        RawQ4kBlk b{};
        b.d = f32_to_f16((i % 97 == 0) ? 0.0f : dd(rng));
        b.dmin = f32_to_f16((i % 101 == 0) ? 0.0f : dd(rng));
        for (int j = 0; j < 12; ++j) b.scales[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 128; ++j) b.qs[j] = static_cast<uint8_t>(bd(rng));
        std::memcpy(dst + i * kQ4kBlkBytes, &b, kQ4kBlkBytes);
    }
}

void fill_q5k(uint8_t* dst, size_t n_blk, std::mt19937& rng) {
    std::uniform_int_distribution<uint32_t> bd(0, 255);
    std::uniform_real_distribution<float> dd(0.002f, 0.04f);
    for (size_t i = 0; i < n_blk; ++i) {
        RawQ5kBlk b{};
        b.d = f32_to_f16((i % 97 == 0) ? 0.0f : dd(rng));
        b.dmin = f32_to_f16((i % 101 == 0) ? 0.0f : dd(rng));
        for (int j = 0; j < 12; ++j) b.scales[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 32; ++j) b.qh[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 128; ++j) b.qs[j] = static_cast<uint8_t>(bd(rng));
        std::memcpy(dst + i * kQ5kBlkBytes, &b, kQ5kBlkBytes);
    }
}

void fill_q6k(uint8_t* dst, size_t n_blk, std::mt19937& rng) {
    std::uniform_int_distribution<uint32_t> bd(0, 255);
    std::uniform_int_distribution<int> sd(-128, 127);
    std::uniform_real_distribution<float> dd(0.002f, 0.04f);
    for (size_t i = 0; i < n_blk; ++i) {
        RawQ6kBlk b{};
        for (int j = 0; j < 128; ++j) b.ql[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 64; ++j) b.qh[j] = static_cast<uint8_t>(bd(rng));
        for (int j = 0; j < 16; ++j) b.scales[j] = static_cast<int8_t>(sd(rng));
        b.d = f32_to_f16((i % 97 == 0) ? 0.0f : dd(rng));
        std::memcpy(dst + i * kQ6kBlkBytes, &b, kQ6kBlkBytes);
    }
}

void fill_iq4xs(uint8_t* dst, size_t n_blk, std::mt19937& rng) {
    std::uniform_int_distribution<uint32_t> bd(0, 255);
    std::uniform_int_distribution<uint32_t> u16d(0, 65535);
    std::uniform_real_distribution<float> dd(0.0005f, 0.01f);
    for (size_t i = 0; i < n_blk; ++i) {
        RawIq4xsBlk b{};
        b.d = f32_to_f16((i % 97 == 0) ? 0.0f : dd(rng));
        if (i % 17 == 1) {
            // Deterministic edge-case coverage: negative (ls=0,15,31), zero (ls=32), positive (ls=33,48,62,63)
            // scales and all 16 nibble codes 0..15 in both low and high nibbles.
            constexpr uint8_t kEdgeLs[8] = {0, 15, 31, 32, 33, 48, 62, 63};
            uint16_t sh = 0;
            for (int ib = 0; ib < 8; ++ib) {
                const uint8_t ls = kEdgeLs[ib];
                if ((ib & 1) == 0) b.scales_l[ib >> 1] = ls & 0x0Fu;
                else b.scales_l[ib >> 1] |= static_cast<uint8_t>((ls & 0x0Fu) << 4);
                sh |= static_cast<uint16_t>(((ls >> 4) & 3u) << (2 * ib));
            }
            b.scales_h = sh;
            for (int j = 0; j < 128; ++j) {
                const uint8_t lo = static_cast<uint8_t>(j & 15);
                const uint8_t hi = static_cast<uint8_t>((15 - j) & 15);
                b.qs[j] = static_cast<uint8_t>(lo | (hi << 4));
            }
        } else {
            b.scales_h = static_cast<uint16_t>(u16d(rng));
            for (int j = 0; j < 4; ++j) b.scales_l[j] = static_cast<uint8_t>(bd(rng));
            for (int j = 0; j < 128; ++j) b.qs[j] = static_cast<uint8_t>(bd(rng));
        }
        std::memcpy(dst + i * kIq4xsBlkBytes, &b, kIq4xsBlkBytes);
    }
}

void fill_gu_type(int gu_type, uint8_t* dst, size_t n_blk, std::mt19937& rng) {
    if (gu_type == kTypeQ4K) fill_q4k(dst, n_blk, rng);
    else if (gu_type == kTypeQ5K) fill_q5k(dst, n_blk, rng);
    else fill_iq4xs(dst, n_blk, rng);
}

size_t gu_blk_bytes(int gu_type) {
    if (gu_type == kTypeQ4K) return kQ4kBlkBytes;
    if (gu_type == kTypeQ5K) return kQ5kBlkBytes;
    return kIq4xsBlkBytes;
}

void fill_dn_type(int d_type, uint8_t* dst, size_t n_blk, std::mt19937& rng) {
    if (d_type == kTypeQ4K) fill_q4k(dst, n_blk, rng);
    else if (d_type == kTypeQ5K) fill_q5k(dst, n_blk, rng);
    else if (d_type == kTypeIq4xs) fill_iq4xs(dst, n_blk, rng);
    else fill_q6k(dst, n_blk, rng);
}

size_t dn_blk_bytes(int d_type) {
    if (d_type == kTypeQ4K) return kQ4kBlkBytes;
    if (d_type == kTypeQ5K) return kQ5kBlkBytes;
    if (d_type == kTypeIq4xs) return kIq4xsBlkBytes;
    return kQ6kBlkBytes;
}

double f16_bits_to_f64(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, sizeof(h));
    return static_cast<double>(__half2float(h));
}

double dot_q4k_row_fp64(const uint8_t* row_ptr, const int8_t* xq_row, const float* xd_row, int n_k) {
    const int n_sb = n_k / 256;
    double acc = 0.0;
    for (int sb = 0; sb < n_sb; ++sb) {
        RawQ4kBlk b{};
        std::memcpy(&b, row_ptr + static_cast<size_t>(sb) * kQ4kBlkBytes, kQ4kBlkBytes);
        const double d = f16_bits_to_f64(b.d);
        const double dmin = f16_bits_to_f64(b.dmin);
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t sc, m;
            if (ib < 4) {
                sc = b.scales[ib] & 63u;
                m = b.scales[ib + 4] & 63u;
            } else {
                sc = (b.scales[ib + 4] & 15u) | ((b.scales[ib - 4] >> 6) << 4);
                m = (b.scales[ib + 4] >> 4) | ((b.scales[ib] >> 6) << 4);
            }
            const double ws = d * static_cast<double>(sc);
            const double wm = -dmin * static_cast<double>(m);
            const double xd = static_cast<double>(xd_row[sb * 8 + ib]);
            const uint8_t* qs_base = b.qs + 32 * (ib >> 1);
            const int qsh = 4 * (ib & 1);
            const int8_t* x_sub = xq_row + sb * 256 + ib * 32;
            for (int l = 0; l < 32; ++l) {
                const uint32_t lo = (qs_base[l] >> qsh) & 0xFu;
                const double wv = ws * static_cast<double>(lo) + wm;
                acc += wv * (static_cast<double>(x_sub[l]) * xd);
            }
        }
    }
    return acc;
}

double dot_q5k_row_fp64(const uint8_t* row_ptr, const int8_t* xq_row, const float* xd_row, int n_embd) {
    const int n_sb = n_embd / 256;
    double acc = 0.0;
    for (int sb = 0; sb < n_sb; ++sb) {
        RawQ5kBlk b{};
        std::memcpy(&b, row_ptr + static_cast<size_t>(sb) * kQ5kBlkBytes, kQ5kBlkBytes);
        const double d = f16_bits_to_f64(b.d);
        const double dmin = f16_bits_to_f64(b.dmin);
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t sc, m;
            if (ib < 4) {
                sc = b.scales[ib] & 63u;
                m = b.scales[ib + 4] & 63u;
            } else {
                sc = (b.scales[ib + 4] & 15u) | ((b.scales[ib - 4] >> 6) << 4);
                m = (b.scales[ib + 4] >> 4) | ((b.scales[ib] >> 6) << 4);
            }
            const double ws = d * static_cast<double>(sc);
            const double wm = -dmin * static_cast<double>(m);
            const double xd = static_cast<double>(xd_row[sb * 8 + ib]);
            const uint8_t* qs_base = b.qs + 32 * (ib >> 1);
            const int qsh = 4 * (ib & 1);
            const int8_t* x_sub = xq_row + sb * 256 + ib * 32;
            for (int l = 0; l < 32; ++l) {
                const uint32_t lo = (qs_base[l] >> qsh) & 0xFu;
                const uint32_t hi = ((b.qh[l] >> ib) & 1u) << 4;
                const double wv = ws * static_cast<double>(lo | hi) + wm;
                acc += wv * (static_cast<double>(x_sub[l]) * xd);
            }
        }
    }
    return acc;
}

double dot_iq4xs_row_fp64(const uint8_t* row_ptr, const int8_t* xq_row, const float* xd_row, int n_embd) {
    static constexpr int8_t kIq4Nl[16] = {
        -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    const int n_sb = n_embd / 256;
    double acc = 0.0;
    for (int sb = 0; sb < n_sb; ++sb) {
        RawIq4xsBlk b{};
        std::memcpy(&b, row_ptr + static_cast<size_t>(sb) * kIq4xsBlkBytes, kIq4xsBlkBytes);
        const double d = f16_bits_to_f64(b.d);
        for (int ib = 0; ib < 8; ++ib) {
            const int ls = static_cast<int>(((b.scales_l[ib / 2] >> (4 * (ib & 1))) & 0x0Fu) |
                                            (((b.scales_h >> (2 * ib)) & 3u) << 4));
            const double ws = d * static_cast<double>(ls - 32);
            const double xd = static_cast<double>(xd_row[sb * 8 + ib]);
            const uint8_t* qs = b.qs + 16 * ib;
            const int8_t* x_sub = xq_row + sb * 256 + ib * 32;
            for (int l = 0; l < 16; ++l) {
                const double w_lo = ws * static_cast<double>(kIq4Nl[qs[l] & 0x0Fu]);
                const double w_hi = ws * static_cast<double>(kIq4Nl[qs[l] >> 4]);
                acc += w_lo * (static_cast<double>(x_sub[l]) * xd);
                acc += w_hi * (static_cast<double>(x_sub[l + 16]) * xd);
            }
        }
    }
    return acc;
}

const char* type_name(int t) {
    if (t == kTypeQ4K) return "Q4_K";
    if (t == kTypeQ5K) return "Q5_K";
    if (t == kTypeQ6K) return "Q6_K";
    if (t == kTypeIq4xs) return "IQ4_XS";
    return "?";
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
        if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
        }
    }
    ~ScopedEnv() {
        if (had) test_set_env(name.c_str(), prev.c_str());
        else test_set_env(name.c_str(), nullptr);
    }
};

void run_ref_grouped(int ggml_type, const uint8_t* d_w, const int64_t* d_slot_at,
                     const std::vector<int32_t>& bounds, const int32_t* d_bounds,
                     const int32_t* d_from, const int32_t* d_ids,
                     const void* d_xq, int64_t q_rows, float* d_y,
                     int n_out, int K, size_t mat_bytes_ignored, cudaStream_t s) {
    auto tcls = [](int r) { return r <= 32 ? 0 : (r <= 128 ? 1 : 2); };
    const int n_cached = static_cast<int>(bounds.size()) - 1;
    for (int g0 = 0; g0 < n_cached;) {
        const int c = tcls(bounds[g0 + 1] - bounds[g0]);
        int g1 = g0, most = 0;
        for (; g1 < n_cached && tcls(bounds[g1 + 1] - bounds[g1]) == c; ++g1) {
            most = std::max(most, bounds[g1 + 1] - bounds[g1]);
        }
        if (most > 0) {
            const bool ok = k::gemm_iq_i8_grouped(
                ggml_type, d_w, mat_bytes_ignored, n_out, K, d_xq, q_rows,
                d_bounds + g0, g1 - g0, most, d_ids, d_y, n_out, s, d_from, d_slot_at + g0);
            if (!ok) {
                std::fprintf(stderr, "FAIL: ref gemm_iq_i8_grouped(type=%d) returned false\n", ggml_type);
                std::exit(1);
            }
        }
        g0 = g1;
    }
}

struct Fp32Stats {
    double cos = 0.0;
    double rel_l2 = 0.0;
    double max_abs = 0.0;
    int nan_cnt = 0;
};

Fp32Stats compare_fp32(const float* ref, const float* got, size_t n) {
    Fp32Stats st{};
    double dot = 0.0, nr = 0.0, ng = 0.0, num = 0.0;
    for (size_t i = 0; i < n; ++i) {
        const double r = static_cast<double>(ref[i]);
        const double g = static_cast<double>(got[i]);
        if (!std::isfinite(g)) ++st.nan_cnt;
        const double d = g - r;
        st.max_abs = std::max(st.max_abs, std::fabs(d));
        num += d * d;
        dot += r * g;
        nr += r * r;
        ng += g * g;
    }
    st.rel_l2 = (nr > 0.0) ? std::sqrt(num / nr) : std::sqrt(num);
    st.cos = (nr > 0.0 && ng > 0.0) ? (dot / (std::sqrt(nr) * std::sqrt(ng))) : 1.0;
    return st;
}

void test_enabled_precedence() {
    auto assert_en = [](const char* label, bool want_base, bool want_ext) {
        if (tc::enabled() != want_base || tc::ext_enabled() != want_ext) {
            std::fprintf(stderr, "FAIL [enabled_precedence:%s]: got base=%d ext=%d, want base=%d ext=%d\n",
                         label, tc::enabled() ? 1 : 0, tc::ext_enabled() ? 1 : 0,
                         want_base ? 1 : 0, want_ext ? 1 : 0);
            std::exit(1);
        }
    };

    ScopedEnv guard("STRATA_POLY_CUDA_MOE_KQUANT_TC");
    tc::set_override(-1);
    topo_ns::reset_active_cuda_tier_defaults();

    auto make_win_topo = [](int sm_maj, int sm_min, int sm_cnt, uint64_t vram_bytes, uint64_t ram_bytes) {
        topo_ns::CudaHwTopo t{};
        t.sm_major = sm_maj;
        t.sm_minor = sm_min;
        t.sm_count = sm_cnt;
        t.total_vram_bytes = vram_bytes;
        t.host_ram_bytes = ram_bytes;
        t.is_windows = true;
        t.is_wddm = true;
        t.cpu_has_avx512_vnni = true;
        return t;
    };
    auto make_sm89_linux_topo = []() {
        topo_ns::CudaHwTopo t{};
        t.sm_major = 8;
        t.sm_minor = 9;
        t.sm_count = 128;
        t.total_vram_bytes = 24 * kGiB;
        t.host_ram_bytes = 64 * kGiB;
        t.is_windows = false;
        t.is_wddm = false;
        t.cpu_has_avx512_vnni = true;
        return t;
    };
    topo_ns::CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    ctx_part.split = false;

    // 1. sm120-8g-wddm-32g -> base & ext ON when env unset/empty; explicit falsy rolls back both; truthy keeps both.
    {
        const auto topo32 = make_win_topo(12, 0, 26, 8 * kGiB, 32 * kGiB);
        const auto d32 = topo_ns::cuda_tier_defaults(topo32, ctx_part, /*autotune=*/true, false);
        if (!d32.cuda_moe_kquant_tc || !d32.cuda_moe_kquant_tc_ext || d32.cuda_agg_win_outer != 32768 ||
            !d32.cuda_agg_bf16_r) {
            std::fprintf(stderr, "FAIL [enabled_precedence]: sm120-8g-wddm-32g tier mismatch\n");
            std::exit(1);
        }
        topo_ns::set_active_cuda_tier_defaults(d32);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        assert_en("win8g_32g_unset", true, true);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "");
        assert_en("win8g_32g_empty", true, true);
        for (const char* off_v : {"0", "off", "OFF", "false", "FALSE", "yes", "YES"}) {
            test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", off_v);
            assert_en(off_v, false, false);
        }
        for (const char* on_v : {"1", "true", "TRUE", "on", "ON"}) {
            test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", on_v);
            assert_en(on_v, true, true);
        }
        // --dump and is_muse_glimmer keep base ON and ext strictly OFF on sm120-8g-wddm-32g.
        topo_ns::CudaTierContext ctx_dump = ctx_part;
        ctx_dump.dump = true;
        topo_ns::set_active_cuda_tier_defaults(topo_ns::cuda_tier_defaults(topo32, ctx_dump, true, false));
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        assert_en("win8g_32g_dump", true, false);

        topo_ns::CudaTierContext ctx_muse = ctx_part;
        ctx_muse.is_muse_glimmer = true;
        topo_ns::set_active_cuda_tier_defaults(topo_ns::cuda_tier_defaults(topo32, ctx_muse, true, false));
        assert_en("win8g_32g_muse", true, false);

        // STRATA_CUDA_AUTOTUNE=0 rollback
        topo_ns::set_active_cuda_tier_defaults(topo_ns::cuda_tier_defaults(topo32, ctx_part, /*autotune=*/false, false));
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        assert_en("win8g_32g_autotune_off", false, false);
    }

    // 2. sm89-24g-linux-partial (base ON, ext OFF) & sm89-24g-linux-resident (base & ext ON when !dump && !muse).
    {
        const auto topo89 = make_sm89_linux_topo();
        const auto d89p = topo_ns::cuda_tier_defaults(topo89, ctx_part, /*autotune=*/true, false);
        if (!d89p.cuda_moe_kquant_tc || d89p.cuda_moe_kquant_tc_ext) {
            std::fprintf(stderr, "FAIL [enabled_precedence]: sm89-24g-linux-partial tier mismatch\n");
            std::exit(1);
        }
        topo_ns::set_active_cuda_tier_defaults(d89p);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        assert_en("sm89_24g_partial_unset", true, false);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "1");
        assert_en("sm89_24g_partial_env1", true, true);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "0");
        assert_en("sm89_24g_partial_env0", false, false);

        topo_ns::CudaTierContext ctx_res{};
        ctx_res.all_cached = true;
        ctx_res.free_vram_bytes = 20 * kGiB;
        const auto d89r = topo_ns::cuda_tier_defaults(topo89, ctx_res, /*autotune=*/true, false);
        if (!d89r.cuda_moe_kquant_tc || !d89r.cuda_moe_kquant_tc_ext) {
            std::fprintf(stderr, "FAIL [enabled_precedence]: sm89-24g-linux-resident tier mismatch\n");
            std::exit(1);
        }
        topo_ns::set_active_cuda_tier_defaults(d89r);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        assert_en("sm89_24g_resident_unset", true, true);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "0");
        assert_en("sm89_24g_resident_env0", false, false);
        topo_ns::CudaTierContext ctx_res_dump = ctx_res;
        ctx_res_dump.dump = true;
        topo_ns::set_active_cuda_tier_defaults(topo_ns::cuda_tier_defaults(topo89, ctx_res_dump, true, false));
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        assert_en("sm89_24g_resident_dump", false, false);
    }

    // 3. sm89-16g-wddm-32g -> base ON, ext OFF (zero extrapolation); explicit env=1 enables both.
    {
        const auto d89_16w =
            topo_ns::cuda_tier_defaults(make_win_topo(8, 9, 34, 16 * kGiB, 32 * kGiB), ctx_part, true, false);
        if (!d89_16w.cuda_moe_kquant_tc || d89_16w.cuda_moe_kquant_tc_ext) {
            std::fprintf(stderr, "FAIL [enabled_precedence]: sm89-16g-wddm-32g tier mismatch\n");
            std::exit(1);
        }
        topo_ns::set_active_cuda_tier_defaults(d89_16w);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        assert_en("sm89_16g_wddm_unset", true, false);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "1");
        assert_en("sm89_16g_wddm_env1", true, true);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "0");
        assert_en("sm89_16g_wddm_env0", false, false);
    }

    // 4. sm120-8g-wddm-16g -> both OFF (zero extrapolation); explicit env=1 enables both.
    {
        const auto d16 =
            topo_ns::cuda_tier_defaults(make_win_topo(12, 0, 26, 8 * kGiB, 16 * kGiB), ctx_part, /*autotune=*/true, true);
        if (d16.cuda_moe_kquant_tc || d16.cuda_moe_kquant_tc_ext || d16.cuda_agg_win_outer != 17408) {
            std::fprintf(stderr, "FAIL [enabled_precedence]: sm120-8g-wddm-16g tier mismatch\n");
            std::exit(1);
        }
        topo_ns::set_active_cuda_tier_defaults(d16);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        assert_en("win8g_16g_unset", false, false);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "1");
        assert_en("win8g_16g_env1", true, true);
    }

    // 5. sm89-8g-wddm -> both OFF (zero extrapolation); explicit env=1/true/on enables both.
    {
        const auto d89 =
            topo_ns::cuda_tier_defaults(make_win_topo(8, 9, 26, 8 * kGiB, 32 * kGiB), ctx_part, /*autotune=*/true, false);
        if (d89.cuda_moe_kquant_tc || d89.cuda_moe_kquant_tc_ext || d89.cuda_agg_win_outer != 0) {
            std::fprintf(stderr, "FAIL [enabled_precedence]: sm89-8g-wddm tier mismatch\n");
            std::exit(1);
        }
        topo_ns::set_active_cuda_tier_defaults(d89);
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        assert_en("sm89_8g_unset", false, false);
        for (const char* on_v : {"1", "true", "on"}) {
            test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", on_v);
            assert_en(on_v, true, true);
        }
    }

    // 6. Explicit set_override takes highest precedence over both env and tier.
    test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "1");
    tc::set_override(0);
    assert_en("override_0_over_env1", false, false);
    test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", "0");
    tc::set_override(1);
    assert_en("override_1_over_env0", true, true);

    tc::set_override(-1);
    topo_ns::reset_active_cuda_tier_defaults();
    test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
    assert_en("restored_baseline", false, false);
    std::printf("[PASS] enabled_precedence       (32g/sm89r ON/ON, sm89p/16w ON/OFF, 16g/8g OFF/OFF + live env + override)\n");
}

void test_negative_guards() {
    // Check uses_128_tile boundary conditions.
    if (tc::uses_128_tile(0, 128) || tc::uses_128_tile(4, 0) ||
        tc::uses_128_tile(1, 64) || !tc::uses_128_tile(1, 65) ||
        tc::uses_128_tile(4, 256) || !tc::uses_128_tile(4, 257)) {
        std::fprintf(stderr, "FAIL [neg]: uses_128_tile boundary check failed\n");
        std::exit(1);
    }

    uint8_t dummy_buf[256] = {};
    int64_t dummy_at[2] = {};
    int32_t dummy_i32[4] = {};
    float dummy_f32[4] = {};
    auto* aligned = reinterpret_cast<uint8_t*>((reinterpret_cast<uintptr_t>(dummy_buf) + 15u) & ~uintptr_t(15u));

    auto make_valid_gu = [&](int gu_type = kTypeQ4K) {
        tc::Args a{};
        a.slot0 = aligned;
        a.slot_at = dummy_at;
        a.bounds = dummy_i32;
        a.tok_ids = dummy_i32;
        a.xq = aligned;
        a.hq = aligned;
        a.scratch = aligned;
        a.n_embd = 2048;
        a.n_ff = 512;
        a.gu_bytes = static_cast<size_t>(512) * 8u * gu_blk_bytes(gu_type);
        a.n_cached = 4;
        a.rc = 128;
        a.q_rows = 16;
        a.gu_type = gu_type;
        a.u_type = gu_type;
        a.d_type = 18;  // independent of down type
        a.clamp_limit = 7.0f;
        a.scratch_bytes = tc::required_scratch_bytes(a.n_cached, a.rc);
        return a;
    };

    auto make_valid_dn = [&](int d_type) {
        tc::Args a{};
        a.slot0 = aligned;
        a.slot_at = dummy_at;
        a.bounds = dummy_i32;
        a.tok_ids = dummy_i32;
        a.row_w = dummy_f32;
        a.hq = aligned;
        a.out = dummy_f32;
        a.scratch = aligned;
        a.n_embd = 2048;
        a.n_ff = 512;
        a.d_bytes = static_cast<size_t>(2048) * 2u * dn_blk_bytes(d_type);
        a.down_off = static_cast<size_t>(512) * 8u * kQ4kBlkBytes * 2u;
        a.n_cached = 4;
        a.rc = 128;
        a.acc_rows = 16;
        a.gu_type = 18;  // independent of gate/up type
        a.u_type = 16;
        a.d_type = d_type;
        a.scratch_bytes = tc::required_scratch_bytes(a.n_cached, a.rc);
        return a;
    };

    auto make_valid_dn_det = [&](int d_type) {
        tc::Args a = make_valid_dn(d_type);
        a.tok_ids = nullptr;
        a.row_w = nullptr;
        a.place_ids = dummy_i32;
        a.acc_rows = a.rc;
        return a;
    };

    int n_checks = 0;
    auto assert_gu = [&](const char* name, tc::Args a, bool want) {
        ++n_checks;
        if (tc::gu_ok(a) != want) {
            std::fprintf(stderr, "FAIL [neg_gu_ok:%s]: got %d want %d\n", name, tc::gu_ok(a) ? 1 : 0, want ? 1 : 0);
            std::exit(1);
        }
        if (!want && tc::run_gu(a, nullptr, true)) {
            std::fprintf(stderr, "FAIL [neg_run_gu:%s]: expected false\n", name);
            std::exit(1);
        }
    };
    auto assert_dn_det = [&](const char* name, tc::Args a, bool want) {
        ++n_checks;
        if (tc::dn_ok(a) != want) {
            std::fprintf(stderr, "FAIL [neg_dn_det_ok:%s]: got %d want %d\n", name, tc::dn_ok(a) ? 1 : 0, want ? 1 : 0);
            std::exit(1);
        }
        if (!want && tc::run_dn(a, nullptr, true)) {
            std::fprintf(stderr, "FAIL [neg_run_dn_det:%s]: expected false\n", name);
            std::exit(1);
        }
    };
    auto assert_dn = [&](const char* name, tc::Args a, bool want) {
        ++n_checks;
        if (tc::dn_scatter_ok(a) != want) {
            std::fprintf(stderr, "FAIL [neg_dn_ok:%s]: got %d want %d\n", name, tc::dn_scatter_ok(a) ? 1 : 0, want ? 1 : 0);
            std::exit(1);
        }
        if (!want && tc::run_dn_scatter(a, nullptr, true)) {
            std::fprintf(stderr, "FAIL [neg_run_dn:%s]: expected false\n", name);
            std::exit(1);
        }
    };

    tc::set_override(0);
    assert_gu("flag_off_q4k", make_valid_gu(kTypeQ4K), false);
    assert_gu("flag_off_q5k", make_valid_gu(kTypeQ5K), false);
    assert_gu("flag_off_iq4xs", make_valid_gu(kTypeIq4xs), false);
    assert_dn("flag_off_q4k", make_valid_dn(kTypeQ4K), false);
    assert_dn("flag_off_q5k", make_valid_dn(kTypeQ5K), false);
    assert_dn("flag_off_q6k", make_valid_dn(kTypeQ6K), false);
    assert_dn("flag_off_iq4xs", make_valid_dn(kTypeIq4xs), false);
    assert_dn_det("flag_off_q4k", make_valid_dn_det(kTypeQ4K), false);
    assert_dn_det("flag_off_q5k", make_valid_dn_det(kTypeQ5K), false);
    assert_dn_det("flag_off_q6k", make_valid_dn_det(kTypeQ6K), false);
    assert_dn_det("flag_off_iq4xs", make_valid_dn_det(kTypeIq4xs), false);

    // Base ON, ext OFF (e.g. sm89-16g-wddm-32g): Q4_K/Q5_K GU & Q5_K/Q6_K DN allowed; IQ4_XS GU & Q4_K/IQ4_XS DN rejected.
    {
        ScopedEnv guard("STRATA_POLY_CUDA_MOE_KQUANT_TC");
        test_set_env("STRATA_POLY_CUDA_MOE_KQUANT_TC", nullptr);
        tc::set_override(-1);
        topo_ns::CudaTierDefaults d_base_only{};
        d_base_only.cuda_moe_kquant_tc = true;
        d_base_only.cuda_moe_kquant_tc_ext = false;
        topo_ns::set_active_cuda_tier_defaults(d_base_only);
        assert_gu("base_only_q4k", make_valid_gu(kTypeQ4K), true);
        assert_gu("base_only_q5k", make_valid_gu(kTypeQ5K), true);
        assert_gu("base_only_rejects_iq4xs", make_valid_gu(kTypeIq4xs), false);
        assert_dn("base_only_rejects_q4k", make_valid_dn(kTypeQ4K), false);
        assert_dn("base_only_rejects_iq4xs", make_valid_dn(kTypeIq4xs), false);
        assert_dn("base_only_q5k", make_valid_dn(kTypeQ5K), true);
        assert_dn("base_only_q6k", make_valid_dn(kTypeQ6K), true);
        assert_dn_det("base_only_rejects_q4k", make_valid_dn_det(kTypeQ4K), false);
        assert_dn_det("base_only_rejects_iq4xs", make_valid_dn_det(kTypeIq4xs), false);
        assert_dn_det("base_only_q5k", make_valid_dn_det(kTypeQ5K), true);
        assert_dn_det("base_only_q6k", make_valid_dn_det(kTypeQ6K), true);
        topo_ns::reset_active_cuda_tier_defaults();
    }

    tc::set_override(1);
    assert_gu("valid_gu_q4k", make_valid_gu(kTypeQ4K), true);
    assert_gu("valid_gu_q5k", make_valid_gu(kTypeQ5K), true);
    assert_gu("valid_gu_iq4xs", make_valid_gu(kTypeIq4xs), true);
    assert_dn("valid_dn_q4k", make_valid_dn(kTypeQ4K), true);
    assert_dn("valid_dn_q5k", make_valid_dn(kTypeQ5K), true);
    assert_dn("valid_dn_q6k", make_valid_dn(kTypeQ6K), true);
    assert_dn("valid_dn_iq4xs", make_valid_dn(kTypeIq4xs), true);
    assert_dn_det("valid_dn_det_q4k_null_tok_w", make_valid_dn_det(kTypeQ4K), true);
    assert_dn_det("valid_dn_det_q5k_null_tok_w", make_valid_dn_det(kTypeQ5K), true);
    assert_dn_det("valid_dn_det_q6k_null_tok_w", make_valid_dn_det(kTypeQ6K), true);
    assert_dn_det("valid_dn_det_iq4xs_null_tok_w", make_valid_dn_det(kTypeIq4xs), true);

    // GU negative guards (Q4_K, Q5_K & IQ4_XS + mismatches)
    { auto a = make_valid_gu(kTypeQ4K); a.gu_type = kTypeQ5K; assert_gu("gu13_u12_mismatch", a, false); }
    { auto a = make_valid_gu(kTypeQ5K); a.u_type = kTypeQ4K; assert_gu("gu13_u12_q5k_bytes", a, false); }
    { auto a = make_valid_gu(kTypeQ4K); a.u_type = kTypeQ5K; assert_gu("gu12_u13_mismatch", a, false); }
    { auto a = make_valid_gu(kTypeIq4xs); a.u_type = kTypeQ4K; assert_gu("gu23_u12_mismatch", a, false); }
    { auto a = make_valid_gu(kTypeQ4K); a.u_type = kTypeIq4xs; assert_gu("gu12_u23_mismatch", a, false); }
    { auto a = make_valid_gu(kTypeQ4K); a.gu_type = kTypeQ5K; a.u_type = kTypeQ5K; assert_gu("q5k_with_q4k_bytes", a, false); }
    { auto a = make_valid_gu(kTypeQ5K); a.gu_type = kTypeQ4K; a.u_type = kTypeQ4K; assert_gu("q4k_with_q5k_bytes", a, false); }
    { auto a = make_valid_gu(kTypeIq4xs); a.gu_type = kTypeQ4K; a.u_type = kTypeQ4K; assert_gu("q4k_with_iq4xs_bytes", a, false); }
    { auto a = make_valid_gu(kTypeQ4K); a.gu_type = kTypeIq4xs; a.u_type = kTypeIq4xs; assert_gu("iq4xs_with_q4k_bytes", a, false); }
    { auto a = make_valid_gu(kTypeIq4xs); a.gu_bytes += kIq4xsBlkBytes; assert_gu("iq4xs_gu_bytes_mismatch", a, false); }
    { auto a = make_valid_gu(kTypeIq4xs); a.slot0 = aligned + 8; assert_gu("iq4xs_misaligned_slot0", a, false); }
    { auto a = make_valid_gu(kTypeIq4xs); a.xq = aligned + 4; assert_gu("iq4xs_misaligned_xq", a, false); }
    { auto a = make_valid_gu(kTypeQ4K); a.gu_type = 21; a.u_type = 21; assert_gu("gu_type=21", a, false); }
    { auto a = make_valid_gu(kTypeQ5K); a.gu_type = kTypeQ6K; a.u_type = kTypeQ6K; assert_gu("gu_type=14", a, false); }
    { auto a = make_valid_gu(kTypeQ5K); a.gu_bytes += kQ5kBlkBytes; assert_gu("q5k_gu_bytes_mismatch", a, false); }
    { auto a = make_valid_gu(kTypeQ5K); a.slot0 = aligned + 2; assert_gu("q5k_misaligned_slot0", a, false); }
    { auto a = make_valid_gu(kTypeQ5K); a.xq = aligned + 4; assert_gu("q5k_misaligned_xq", a, false); }
    { auto a = make_valid_gu(kTypeQ5K); a.hq = aligned + 4; assert_gu("q5k_misaligned_hq", a, false); }
    { auto a = make_valid_gu(kTypeQ5K); a.scratch = aligned + 2; assert_gu("q5k_misaligned_scratch", a, false); }
    { auto a = make_valid_gu(); a.slot0 = nullptr; assert_gu("null_slot0", a, false); }
    { auto a = make_valid_gu(); a.slot_at = nullptr; assert_gu("null_slot_at", a, false); }
    { auto a = make_valid_gu(); a.bounds = nullptr; assert_gu("null_bounds", a, false); }
    { auto a = make_valid_gu(); a.tok_ids = nullptr; assert_gu("null_tok_ids", a, false); }
    { auto a = make_valid_gu(); a.xq = nullptr; assert_gu("null_xq", a, false); }
    { auto a = make_valid_gu(); a.hq = nullptr; assert_gu("null_hq", a, false); }
    { auto a = make_valid_gu(); a.scratch = nullptr; assert_gu("null_scratch", a, false); }
    { auto a = make_valid_gu(); a.slot0 = aligned + 2; assert_gu("misaligned_slot0", a, false); }
    { auto a = make_valid_gu(); a.xq = aligned + 4; assert_gu("misaligned_xq", a, false); }
    { auto a = make_valid_gu(); a.hq = aligned + 4; assert_gu("misaligned_hq", a, false); }
    { auto a = make_valid_gu(); a.scratch = aligned + 2; assert_gu("misaligned_scratch", a, false); }
    { auto a = make_valid_gu(); a.scratch_bytes -= 1; assert_gu("short_scratch", a, false); }
    { auto a = make_valid_gu(); a.n_embd = 2048 + 32; assert_gu("embd_mod256", a, false); }
    { auto a = make_valid_gu(); a.n_ff = 512 + 64; assert_gu("ff_mod256", a, false); }
    { auto a = make_valid_gu(); a.gu_bytes += kQ4kBlkBytes; assert_gu("gu_bytes_mismatch", a, false); }
    { auto a = make_valid_gu(); a.n_cached = 0; assert_gu("n_cached==0", a, false); }
    { auto a = make_valid_gu(); a.rc = 0; assert_gu("rc==0", a, false); }
    { auto a = make_valid_gu(); a.q_rows = 0; assert_gu("q_rows==0", a, false); }
    { auto a = make_valid_gu(); a.q_rows = -1; assert_gu("q_rows<0", a, false); }
    {
        auto a = make_valid_gu();
        a.n_cached = 65536;
        a.rc = 64;
        a.scratch_bytes = tc::required_scratch_bytes(a.n_cached, a.rc);
        assert_gu("max_groups_gt_65535", a, false);
    }

    // DN scatter negative guards
    for (int bad_dt : {18, 21, -1}) {
        auto a = make_valid_dn(kTypeQ5K);
        a.d_type = bad_dt;
        assert_dn("bad_d_type", a, false);
    }
    { auto a = make_valid_dn(kTypeIq4xs); a.d_type = kTypeQ4K; assert_dn("iq4xs_bytes_with_q4k_type", a, false); }
    { auto a = make_valid_dn(kTypeQ4K); a.d_type = kTypeIq4xs; assert_dn("q4k_bytes_with_iq4xs_type", a, false); }
    { auto a = make_valid_dn(kTypeIq4xs); a.d_bytes += kIq4xsBlkBytes; assert_dn("iq4xs_d_bytes_mismatch", a, false); }
    { auto a = make_valid_dn(kTypeIq4xs); a.down_off += 8; assert_dn("iq4xs_misaligned_down_off", a, false); }
    { auto a = make_valid_dn(kTypeQ4K); a.d_type = kTypeQ5K; assert_dn("q4k_bytes_with_q5k_type", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.d_type = kTypeQ4K; assert_dn("q5k_bytes_with_q4k_type", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.d_type = kTypeQ6K; assert_dn("q5k_bytes_with_q6k_type", a, false); }
    { auto a = make_valid_dn(kTypeQ6K); a.d_type = kTypeQ5K; assert_dn("q6k_bytes_with_q5k_type", a, false); }
    { auto a = make_valid_dn(kTypeQ4K); a.d_bytes += kQ4kBlkBytes; assert_dn("q4k_d_bytes_mismatch", a, false); }
    { auto a = make_valid_dn(kTypeQ4K); a.down_off += 8; assert_dn("q4k_misaligned_down_off", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.d_bytes += kQ5kBlkBytes; assert_dn("q5k_d_bytes_mismatch", a, false); }
    { auto a = make_valid_dn(kTypeQ6K); a.d_bytes += kQ6kBlkBytes; assert_dn("q6k_d_bytes_mismatch", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.down_off += 8; assert_dn("misaligned_down_off", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.slot0 = aligned + 2; assert_dn("misaligned_slot0", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.hq = aligned + 4; assert_dn("misaligned_hq", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.scratch = aligned + 2; assert_dn("misaligned_scratch", a, false); }
    {
        auto a = make_valid_dn(kTypeQ5K);
        a.out = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(dummy_f32) + 2u);
        assert_dn("misaligned_out", a, false);
    }
    { auto a = make_valid_dn(kTypeQ5K); a.row_w = nullptr; assert_dn("null_row_w", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.tok_ids = nullptr; assert_dn("null_tok_ids", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.out = nullptr; assert_dn("null_out", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.acc_rows = 0; assert_dn("acc_rows==0", a, false); }
    { auto a = make_valid_dn(kTypeQ5K); a.acc_rows = -1; assert_dn("acc_rows<0", a, false); }
    { auto a = make_valid_dn(kTypeQ6K); a.scratch_bytes -= 1; assert_dn("short_scratch", a, false); }
    { auto a = make_valid_dn(kTypeQ6K); a.n_embd = 2048 + 32; assert_dn("embd_mod256", a, false); }
    { auto a = make_valid_dn(kTypeQ6K); a.n_ff = 512 + 64; assert_dn("ff_mod256", a, false); }
    { auto a = make_valid_dn(kTypeQ6K); a.n_cached = 0; assert_dn("n_cached==0", a, false); }
    { auto a = make_valid_dn(kTypeQ6K); a.rc = 0; assert_dn("rc==0", a, false); }
    {
        auto a = make_valid_dn(kTypeQ6K);
        a.n_cached = 65536;
        a.rc = 64;
        a.scratch_bytes = tc::required_scratch_bytes(a.n_cached, a.rc);
        assert_dn("max_groups_gt_65535", a, false);
    }

    // DN deterministic (place_ids store) negative & boundary guards
    { auto a = make_valid_dn_det(kTypeQ5K); a.place_ids = nullptr; assert_dn_det("null_place_ids", a, false); }
    {
        auto a = make_valid_dn_det(kTypeQ5K);
        a.place_ids = reinterpret_cast<const int32_t*>(reinterpret_cast<uintptr_t>(dummy_i32) + 2u);
        assert_dn_det("misaligned_place_ids", a, false);
    }
    { auto a = make_valid_dn_det(kTypeQ5K); a.out = nullptr; assert_dn_det("null_out", a, false); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.acc_rows = 0; assert_dn_det("acc_rows==0", a, false); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.acc_rows = -1; assert_dn_det("acc_rows<0", a, false); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.acc_rows = a.rc - 1; assert_dn_det("acc_rows<rc", a, false); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.acc_rows = a.rc + 1; assert_dn_det("acc_rows>rc", a, true); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.tok_ids = dummy_i32; assert_dn_det("non_null_tok_ids_ok", a, true); }
    {
        auto a = make_valid_dn_det(kTypeQ5K);
        a.out = reinterpret_cast<float*>(reinterpret_cast<uintptr_t>(dummy_f32) + 2u);
        assert_dn_det("misaligned_out", a, false);
    }
    { auto a = make_valid_dn_det(kTypeQ5K); a.down_off += 8; assert_dn_det("misaligned_down_off", a, false); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.slot0 = aligned + 2; assert_dn_det("misaligned_slot0", a, false); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.hq = aligned + 4; assert_dn_det("misaligned_hq", a, false); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.scratch = aligned + 2; assert_dn_det("misaligned_scratch", a, false); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.d_bytes += kQ5kBlkBytes; assert_dn_det("d_bytes_mismatch", a, false); }
    { auto a = make_valid_dn_det(kTypeQ5K); a.d_type = 21; assert_dn_det("bad_d_type", a, false); }
    { auto a = make_valid_dn_det(kTypeQ6K); a.scratch_bytes -= 1; assert_dn_det("short_scratch", a, false); }
    { auto a = make_valid_dn_det(kTypeQ6K); a.n_embd = 2048 + 32; assert_dn_det("embd_mod256", a, false); }
    { auto a = make_valid_dn_det(kTypeQ6K); a.n_ff = 512 + 64; assert_dn_det("ff_mod256", a, false); }
    { auto a = make_valid_dn_det(kTypeQ6K); a.n_cached = 0; assert_dn_det("n_cached==0", a, false); }
    { auto a = make_valid_dn_det(kTypeQ6K); a.rc = 0; assert_dn_det("rc==0", a, false); }
    {
        auto a = make_valid_dn_det(kTypeQ6K);
        a.n_cached = 65536;
        a.rc = 64;
        a.scratch_bytes = tc::required_scratch_bytes(a.n_cached, a.rc);
        assert_dn_det("max_groups_gt_65535", a, false);
    }

    tc::set_override(-1);
    std::printf("[PASS] negative fail-closed guards (%d/%d)\n", n_checks, n_checks);
}

void test_parity_gu(int gu_type, int n_embd, int n_ff, float limit, const std::vector<int>& cn_cases,
                    const char* label, bool check_fp64_ref = false) {
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int64_t q_rows = 256;

    const size_t blk_b = gu_blk_bytes(gu_type);
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * blk_b;
    size_t slot_stride = (2u * gu_bytes + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = n_cached + 4;

    std::mt19937 rng(20261230u + static_cast<uint32_t>(gu_type * 4099) + static_cast<uint32_t>(n_embd) +
                     static_cast<uint32_t>(n_ff) + static_cast<uint32_t>(std::isfinite(limit)));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0xCC);
    for (int g = 0; g < n_cached; ++g) {
        fill_gu_type(gu_type, h_slots.data() + static_cast<size_t>(slot_at[g]), (2u * gu_bytes) / blk_b, rng);
    }

    std::vector<uint8_t> h_xq;
    fill_xq(h_xq, q_rows, n_embd, rng, /*zero_row=*/0);
    std::uniform_int_distribution<int32_t> td(0, static_cast<int32_t>(q_rows - 1));
    std::vector<int32_t> tok_ids(rc);
    for (int i = 0; i < rc; ++i) tok_ids[i] = (i == 0) ? 0 : td(rng);

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t gu_tmp_bytes = static_cast<size_t>(rc) * static_cast<size_t>(2 * n_ff) * sizeof(float);
    const size_t scratch_bytes = std::max(gu_tmp_bytes, tc::required_scratch_bytes(n_cached, rc));

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq_ref = nullptr, *d_hq_got = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr;
    float* d_gu = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq_ref, hq_bytes));
    CK(cudaMalloc(&d_hq_got, hq_bytes));
    CK(cudaMalloc(&d_gu, scratch_bytes));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hq_ref, 0xA5, hq_bytes));
    CK(cudaMemset(d_hq_got, 0x5A, hq_bytes));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    run_ref_grouped(gu_type, d_slots, d_slot_at, bounds, d_bounds, d_tok, nullptr,
                    d_xq, q_rows, d_gu, 2 * n_ff, n_embd, slot_stride, stream);
    p::swiglu_clamp_i8_rows(d_gu, d_hq_ref, n_ff, rc, limit, stream, nullptr);
    CK(cudaStreamSynchronize(stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.xq = d_xq;
    args.hq = d_hq_got;
    args.scratch = d_gu;
    args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes;
    args.n_cached = n_cached;
    args.rc = rc;
    args.q_rows = q_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = gu_type;
    args.u_type = gu_type;
    args.d_type = kTypeQ5K;
    args.clamp_limit = limit;

    if (!tc::run_gu(args, stream, /*plan_groups=*/true)) {
        std::fprintf(stderr, "FAIL [gu:%s:%s]: tc::run_gu returned false\n", type_name(gu_type), label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> hq_ref(hq_bytes), hq_got(hq_bytes);
    CK(cudaMemcpy(hq_ref.data(), d_hq_ref, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));

    const size_t q_bytes = static_cast<size_t>(rc) * static_cast<size_t>(n_ff);
    const size_t d_off = q_bytes;
    const size_t ds_off = q_bytes + static_cast<size_t>(rc) * static_cast<size_t>(n_ff / 32) * sizeof(float);
    const int q_cmp = std::memcmp(hq_ref.data(), hq_got.data(), q_bytes);
    const int d_cmp = std::memcmp(hq_ref.data() + d_off, hq_got.data() + d_off, ds_off - d_off);
    const int ds_cmp = std::memcmp(hq_ref.data() + ds_off, hq_got.data() + ds_off, hq_bytes - ds_off);
    if (q_cmp != 0 || d_cmp != 0 || ds_cmp != 0) {
        int q8_diff = 0;
        for (size_t i = 0; i < q_bytes; ++i) {
            if (hq_ref[i] != hq_got[i]) ++q8_diff;
        }
        std::fprintf(stderr, "FAIL [gu:%s:%s]: q_cmp=%d (diff=%d) d_cmp=%d ds_cmp=%d\n",
                     type_name(gu_type), label, q_cmp, q8_diff, d_cmp, ds_cmp);
        std::exit(1);
    }

    if (check_fp64_ref && (gu_type == kTypeQ5K || gu_type == kTypeIq4xs)) {
        const auto* const xq_i8 = reinterpret_cast<const int8_t*>(h_xq.data());
        const auto* const xd_f32 =
            reinterpret_cast<const float*>(h_xq.data() + static_cast<size_t>(q_rows) * static_cast<size_t>(n_embd));
        const auto* const hq_i8 = reinterpret_cast<const int8_t*>(hq_got.data());
        const auto* const hd_f32 = reinterpret_cast<const float*>(hq_got.data() + d_off);
        const size_t row_bytes = static_cast<size_t>(n_embd / 256) * gu_blk_bytes(gu_type);
        const int h_nb = n_ff / 32;
        std::vector<float> fp64_ref(static_cast<size_t>(rc) * static_cast<size_t>(n_ff));
        std::vector<float> fp64_q8(static_cast<size_t>(rc) * static_cast<size_t>(n_ff));
        std::vector<float> deq_got(static_cast<size_t>(rc) * static_cast<size_t>(n_ff));
        double max_norm_err = 0.0;
        for (int g = 0; g < n_cached; ++g) {
            const uint8_t* const gate_base = h_slots.data() + static_cast<size_t>(slot_at[g]);
            const uint8_t* const up_base = gate_base + gu_bytes;
            for (int r = bounds[g]; r < bounds[g + 1]; ++r) {
                const int tok = tok_ids[r];
                const int8_t* const xr = xq_i8 + static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
                const float* const xdr = xd_f32 + static_cast<size_t>(tok) * static_cast<size_t>(n_embd / 32);
                for (int b = 0; b < h_nb; ++b) {
                    double vals[32];
                    double am = 0.0;
                    for (int l = 0; l < 32; ++l) {
                        const int f = b * 32 + l;
                        double gv = (gu_type == kTypeIq4xs)
                                        ? dot_iq4xs_row_fp64(gate_base + static_cast<size_t>(f) * row_bytes, xr, xdr, n_embd)
                                        : dot_q5k_row_fp64(gate_base + static_cast<size_t>(f) * row_bytes, xr, xdr, n_embd);
                        double uv = (gu_type == kTypeIq4xs)
                                        ? dot_iq4xs_row_fp64(up_base + static_cast<size_t>(f) * row_bytes, xr, xdr, n_embd)
                                        : dot_q5k_row_fp64(up_base + static_cast<size_t>(f) * row_bytes, xr, xdr, n_embd);
                        gv = std::min(gv, static_cast<double>(limit));
                        uv = std::min(std::max(uv, -static_cast<double>(limit)), static_cast<double>(limit));
                        vals[l] = (gv / (1.0 + std::exp(-gv))) * uv;
                        am = std::max(am, std::fabs(vals[l]));
                    }
                    const double q_scale = (am == 0.0) ? 0.0 : (am / 127.0);
                    const double got_scale = static_cast<double>(hd_f32[static_cast<size_t>(r) * h_nb + b]);
                    for (int l = 0; l < 32; ++l) {
                        const int f = b * 32 + l;
                        const size_t idx = static_cast<size_t>(r) * static_cast<size_t>(n_ff) + static_cast<size_t>(f);
                        fp64_ref[idx] = static_cast<float>(vals[l]);
                        const int qcode = (am == 0.0) ? 0 : static_cast<int>(std::round(vals[l] * (127.0 / am)));
                        fp64_q8[idx] = static_cast<float>(static_cast<double>(qcode) * q_scale);
                        deq_got[idx] = static_cast<float>(hq_i8[idx]) * static_cast<float>(got_scale);
                        const double step = std::max(q_scale, got_scale);
                        const double err = std::fabs(static_cast<double>(deq_got[idx]) - vals[l]);
                        if (err > 0.55 * step + 1e-3 * std::fabs(vals[l]) + 1e-4) {
                            max_norm_err = std::max(max_norm_err, err);
                        }
                    }
                }
            }
        }
        const Fp32Stats st_raw = compare_fp32(fp64_ref.data(), deq_got.data(), fp64_ref.size());
        const Fp32Stats st_q8 = compare_fp32(fp64_q8.data(), deq_got.data(), fp64_q8.size());
        if (st_raw.nan_cnt != 0 || !(st_raw.cos >= 0.9999) || !(st_q8.cos >= 0.99999) || max_norm_err > 0.0) {
            std::fprintf(stderr, "FAIL [gu:%s:%s fp64]: raw_cos=%.8f q8_cos=%.8f q8_max_abs=%.3e norm_err=%.3e nan=%d\n",
                         type_name(gu_type), label, st_raw.cos, st_q8.cos, st_q8.max_abs, max_norm_err, st_raw.nan_cnt);
            std::exit(1);
        }
    }

    tc::set_override(-1);
    std::printf("[PASS] gu:%-6s:%-19s (n_embd=%d n_ff=%d n_cached=%d rc=%d lim=%.1f) 0-ULP hq/hd/hds\n",
                type_name(gu_type), label, n_embd, n_ff, n_cached, rc, static_cast<double>(limit));

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_gu));
    CK(cudaFree(d_hq_got));
    CK(cudaFree(d_hq_ref));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_parity_dn_scatter(int d_type, int n_embd, int n_ff, const std::vector<int>& cn_cases,
                            bool sparse_aux, bool expect_128, const char* label, bool check_fp64_ref = false) {
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    if (tc::uses_128_tile(n_cached, rc) != expect_128) {
        std::fprintf(stderr, "FAIL [dn:%s]: uses_128_tile(%d,%d) != %d\n", label, n_cached, rc, expect_128 ? 1 : 0);
        std::exit(1);
    }

    const int acc_rows = 48;
    const size_t kGuard = 256;
    constexpr float kSentinel = 123456.75f;

    const size_t blk_b = dn_blk_bytes(d_type);
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kQ4kBlkBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * blk_b;
    const size_t down_off = sparse_aux ? 0u : (2u * gu_bytes);
    size_t slot_stride = sparse_aux ? (std::max(d_bytes, 2u * gu_bytes) + 16u) : (2u * gu_bytes + d_bytes);
    slot_stride = (slot_stride + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = sparse_aux ? (n_cached * 2 + 5) : (n_cached + 4);

    std::mt19937 rng(20261231u + static_cast<uint32_t>(d_type * 997) + static_cast<uint32_t>(n_embd) +
                     static_cast<uint32_t>(n_ff) + static_cast<uint32_t>(rc) + (sparse_aux ? 31u : 0u));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) {
        const int idx = sparse_aux ? perm[g * 2] : perm[g];
        slot_at[g] = static_cast<int64_t>(idx) * static_cast<int64_t>(slot_stride);
    }

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0xCC);
    for (int g = 0; g < n_cached; ++g) {
        fill_dn_type(d_type, h_slots.data() + static_cast<size_t>(slot_at[g]) + down_off, d_bytes / blk_b, rng);
    }

    std::vector<uint8_t> h_hq;
    fill_xq(h_hq, rc, n_ff, rng, /*zero_row=*/0);

    std::uniform_int_distribution<int32_t> td(0, acc_rows - 1);
    std::uniform_real_distribution<float> wd(-1.5f, 1.5f);
    std::vector<int32_t> tok_ids(rc), place_ids(rc);
    std::vector<float> row_w(rc);
    std::iota(place_ids.begin(), place_ids.end(), 0);
    for (int i = 0; i < rc; ++i) {
        tok_ids[i] = (i % 5 == 0) ? 3 : td(rng);  // hot token collision across experts
        if (i == 0) row_w[i] = 0.0f;
        else if (i == 1) row_w[i] = -0.75f;
        else if (i == 2) row_w[i] = 1.25f;
        else row_w[i] = wd(rng);
    }
    if (rc >= 10) {
        tok_ids[rc - 2] = -1;        // out-of-range: must be ignored
        tok_ids[rc - 1] = acc_rows;  // out-of-range: must be ignored
    }

    std::vector<std::vector<int>> tok_rows(acc_rows);
    for (int i = 0; i < rc; ++i) {
        if (tok_ids[i] >= 0 && tok_ids[i] < acc_rows) tok_rows[tok_ids[i]].push_back(i);
    }
    std::vector<int32_t> csr_tok_ids, csr_tok_off, csr_row_idx;
    std::vector<float> csr_row_w;
    int off = 0;
    for (int t = 0; t < acc_rows; ++t) {
        if (tok_rows[t].empty()) continue;
        csr_tok_ids.push_back(t);
        csr_tok_off.push_back(off);
        for (int r : tok_rows[t]) {
            csr_row_idx.push_back(r);
            csr_row_w.push_back(row_w[r]);
            ++off;
        }
    }
    csr_tok_off.push_back(off);

    const size_t out_elems = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd);
    const size_t dx_bytes = static_cast<size_t>(rc) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t scratch_bytes = tc::required_scratch_bytes(n_cached, rc);

    std::uniform_real_distribution<float> init_d(-0.5f, 0.5f);
    std::vector<float> h_init(out_elems + 2 * kGuard, kSentinel);
    for (size_t i = 0; i < out_elems; ++i) h_init[kGuard + i] = init_d(rng);

    uint8_t *d_slots = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_place = nullptr;
    int32_t *d_csr_tids = nullptr, *d_csr_toff = nullptr, *d_csr_ridx = nullptr;
    float *d_row_w = nullptr, *d_csr_rw = nullptr, *d_dx = nullptr, *d_out_ref = nullptr, *d_out_got = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_row_w, row_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_csr_tids, std::max<size_t>(1, csr_tok_ids.size()) * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_toff, csr_tok_off.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_ridx, std::max<size_t>(1, csr_row_idx.size()) * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_rw, std::max<size_t>(1, csr_row_w.size()) * sizeof(float)));
    CK(cudaMalloc(&d_hq, h_hq.size()));
    CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMalloc(&d_dx, dx_bytes));
    CK(cudaMalloc(&d_out_ref, h_init.size() * sizeof(float)));
    CK(cudaMalloc(&d_out_got, h_init.size() * sizeof(float)));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (!csr_tok_ids.empty()) {
        CK(cudaMemcpy(d_csr_tids, csr_tok_ids.data(), csr_tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csr_ridx, csr_row_idx.data(), csr_row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csr_rw, csr_row_w.data(), csr_row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpy(d_csr_toff, csr_tok_off.data(), csr_tok_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hq, h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_out_ref, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_out_got, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    run_ref_grouped(d_type, d_slots + down_off, d_slot_at, bounds, d_bounds, nullptr, d_place,
                    d_hq, rc, d_dx, n_embd, n_ff, slot_stride, stream);
    p::moe_gather_add(d_dx, d_csr_tids, d_csr_toff, d_csr_ridx, d_csr_rw, d_out_ref + kGuard,
                      n_embd, static_cast<int>(csr_tok_ids.size()), rc, acc_rows, stream);

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.row_w = d_row_w;
    args.hq = d_hq;
    args.out = d_out_got + kGuard;
    args.scratch = d_scratch;
    args.scratch_bytes = scratch_bytes;
    args.d_bytes = d_bytes;
    args.down_off = down_off;
    args.n_cached = n_cached;
    args.rc = rc;
    args.acc_rows = acc_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.d_type = d_type;

    // Poison scratch before plan_groups=true (and for 128-tile, also verify plan_groups=false safely replans).
    CK(cudaMemsetAsync(d_scratch, 0xEE, scratch_bytes, stream));
    if (!tc::run_dn_scatter(args, stream, /*plan_groups=*/!expect_128)) {
        std::fprintf(stderr, "FAIL [dn:%s]: tc::run_dn_scatter returned false\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<float> h_ref(h_init.size()), h_got(h_init.size());
    CK(cudaMemcpy(h_ref.data(), d_out_ref, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_got.data(), d_out_got, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));

    for (size_t i = 0; i < kGuard; ++i) {
        if (std::memcmp(&h_got[i], &kSentinel, sizeof(float)) != 0 ||
            std::memcmp(&h_got[kGuard + out_elems + i], &kSentinel, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [dn:%s]: sentinel corrupted at %zu\n", label, i);
            std::exit(1);
        }
    }

    const Fp32Stats st = compare_fp32(h_ref.data() + kGuard, h_got.data() + kGuard, out_elems);
    if (st.nan_cnt != 0 || !(st.cos >= 0.99999) || !(st.rel_l2 < 1e-5)) {
        std::fprintf(stderr, "FAIL [dn:%s]: type=%s tile=%d cos=%.8f rel_l2=%.3e max_abs=%.3e nan=%d\n",
                     label, type_name(d_type), expect_128 ? 128 : 64, st.cos, st.rel_l2, st.max_abs, st.nan_cnt);
        std::exit(1);
    }

    if (check_fp64_ref && (d_type == kTypeQ4K || d_type == kTypeIq4xs)) {
        const auto* const hq_i8 = reinterpret_cast<const int8_t*>(h_hq.data());
        const auto* const hd_f32 =
            reinterpret_cast<const float*>(h_hq.data() + static_cast<size_t>(rc) * static_cast<size_t>(n_ff));
        const size_t row_bytes = static_cast<size_t>(n_ff / 256) * dn_blk_bytes(d_type);
        std::vector<double> acc_fp64(out_elems, 0.0);
        for (size_t i = 0; i < out_elems; ++i) acc_fp64[i] = static_cast<double>(h_init[kGuard + i]);
        for (int g = 0; g < n_cached; ++g) {
            const uint8_t* const dn_base = h_slots.data() + static_cast<size_t>(slot_at[g]) + down_off;
            for (int r = bounds[g]; r < bounds[g + 1]; ++r) {
                const int tok = tok_ids[r];
                if (tok < 0 || tok >= acc_rows) continue;
                const double rw = static_cast<double>(row_w[r]);
                const int8_t* const hr = hq_i8 + static_cast<size_t>(r) * static_cast<size_t>(n_ff);
                const float* const hdr = hd_f32 + static_cast<size_t>(r) * static_cast<size_t>(n_ff / 32);
                double* const dst_row = acc_fp64.data() + static_cast<size_t>(tok) * static_cast<size_t>(n_embd);
                for (int o = 0; o < n_embd; ++o) {
                    const double y = (d_type == kTypeIq4xs)
                                         ? dot_iq4xs_row_fp64(dn_base + static_cast<size_t>(o) * row_bytes, hr, hdr, n_ff)
                                         : dot_q4k_row_fp64(dn_base + static_cast<size_t>(o) * row_bytes, hr, hdr, n_ff);
                    dst_row[o] += y * rw;
                }
            }
        }
        std::vector<float> fp64_ref(out_elems);
        for (size_t i = 0; i < out_elems; ++i) fp64_ref[i] = static_cast<float>(acc_fp64[i]);
        const Fp32Stats st64 = compare_fp32(fp64_ref.data(), h_got.data() + kGuard, out_elems);
        if (st64.nan_cnt != 0 || !(st64.cos >= 0.99999) || !(st64.rel_l2 < 1e-5)) {
            std::fprintf(stderr, "FAIL [dn:%s fp64]: type=%s tile=%d cos=%.8f rel_l2=%.3e max_abs=%.3e nan=%d\n",
                         label, type_name(d_type), expect_128 ? 128 : 64, st64.cos, st64.rel_l2, st64.max_abs, st64.nan_cnt);
            std::exit(1);
        }
    }

    tc::set_override(-1);
    std::printf("[PASS] dn:%-24s (%s tile=%3d n_embd=%d n_ff=%d rc=%d) cos=%.7f rel_l2=%.2e\n",
                label, type_name(d_type), expect_128 ? 128 : 64, n_embd, n_ff, rc, st.cos, st.rel_l2);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_got));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_dx));
    CK(cudaFree(d_scratch));
    CK(cudaFree(d_hq));
    CK(cudaFree(d_csr_rw));
    CK(cudaFree(d_csr_ridx));
    CK(cudaFree(d_csr_toff));
    CK(cudaFree(d_csr_tids));
    CK(cudaFree(d_row_w));
    CK(cudaFree(d_place));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_gu_then_dn_scatter_e2e(int gu_type, int d_type, int n_embd, int n_ff, float limit,
                                 const std::vector<int>& cn_cases, bool expect_128, const char* label) {
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int64_t q_rows = 96;
    const int acc_rows = static_cast<int>(q_rows);
    const size_t kGuard = 256;
    constexpr float kSentinel = 123456.75f;

    const size_t gu_blk_b = gu_blk_bytes(gu_type);
    const size_t blk_b = dn_blk_bytes(d_type);
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * gu_blk_b;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * blk_b;
    size_t slot_stride = ((2u * gu_bytes + d_bytes) + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = n_cached + 4;

    std::mt19937 rng(20261232u + static_cast<uint32_t>(gu_type * 1009) + static_cast<uint32_t>(d_type * 509) +
                     static_cast<uint32_t>(rc));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        uint8_t* const base = h_slots.data() + static_cast<size_t>(slot_at[g]);
        fill_gu_type(gu_type, base, (2u * gu_bytes) / gu_blk_b, rng);
        fill_dn_type(d_type, base + 2u * gu_bytes, d_bytes / blk_b, rng);
    }

    std::vector<uint8_t> h_xq;
    fill_xq(h_xq, q_rows, n_embd, rng, /*zero_row=*/0);

    std::uniform_int_distribution<int32_t> td(0, acc_rows - 1);
    std::uniform_real_distribution<float> wd(-1.5f, 1.5f);
    std::vector<int32_t> tok_ids(rc), place_ids(rc);
    std::vector<float> row_w(rc);
    std::iota(place_ids.begin(), place_ids.end(), 0);
    for (int i = 0; i < rc; ++i) {
        if (i == 0) tok_ids[i] = 0;
        else if (i % 5 == 0) tok_ids[i] = 3;
        else tok_ids[i] = td(rng);
        row_w[i] = (i == 0) ? 0.0f : wd(rng);
    }

    std::vector<std::vector<int>> tok_rows(acc_rows);
    for (int i = 0; i < rc; ++i) tok_rows[tok_ids[i]].push_back(i);
    std::vector<int32_t> csr_tok_ids, csr_tok_off, csr_row_idx;
    std::vector<float> csr_row_w;
    int off = 0;
    for (int t = 0; t < acc_rows; ++t) {
        if (tok_rows[t].empty()) continue;
        csr_tok_ids.push_back(t);
        csr_tok_off.push_back(off);
        for (int r : tok_rows[t]) {
            csr_row_idx.push_back(r);
            csr_row_w.push_back(row_w[r]);
            ++off;
        }
    }
    csr_tok_off.push_back(off);

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t gu_tmp_bytes = static_cast<size_t>(rc) * static_cast<size_t>(2 * n_ff) * sizeof(float);
    const size_t dx_bytes = static_cast<size_t>(rc) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t out_elems = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd);
    const size_t scratch_bytes = std::max(gu_tmp_bytes, tc::required_scratch_bytes(n_cached, rc));

    std::uniform_real_distribution<float> init_d(-0.5f, 0.5f);
    std::vector<float> h_init(out_elems + 2 * kGuard, kSentinel);
    for (size_t i = 0; i < out_elems; ++i) h_init[kGuard + i] = init_d(rng);

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq_ref = nullptr, *d_hq_got = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_place = nullptr;
    int32_t *d_csr_tids = nullptr, *d_csr_toff = nullptr, *d_csr_ridx = nullptr;
    float *d_row_w = nullptr, *d_csr_rw = nullptr, *d_gu = nullptr, *d_dx = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_row_w, row_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_csr_tids, std::max<size_t>(1, csr_tok_ids.size()) * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_toff, csr_tok_off.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_ridx, std::max<size_t>(1, csr_row_idx.size()) * sizeof(int32_t)));
    CK(cudaMalloc(&d_csr_rw, std::max<size_t>(1, csr_row_w.size()) * sizeof(float)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq_ref, hq_bytes));
    CK(cudaMalloc(&d_hq_got, hq_bytes));
    CK(cudaMalloc(&d_gu, scratch_bytes));
    CK(cudaMalloc(&d_dx, dx_bytes));
    CK(cudaMalloc(&d_out_ref, h_init.size() * sizeof(float)));
    CK(cudaMalloc(&d_out_got, h_init.size() * sizeof(float)));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    if (!csr_tok_ids.empty()) {
        CK(cudaMemcpy(d_csr_tids, csr_tok_ids.data(), csr_tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csr_ridx, csr_row_idx.data(), csr_row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_csr_rw, csr_row_w.data(), csr_row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    }
    CK(cudaMemcpy(d_csr_toff, csr_tok_off.data(), csr_tok_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hq_ref, 0xA5, hq_bytes));
    CK(cudaMemset(d_hq_got, 0x5A, hq_bytes));
    CK(cudaMemcpy(d_out_ref, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_out_got, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    run_ref_grouped(gu_type, d_slots, d_slot_at, bounds, d_bounds, d_tok, nullptr,
                    d_xq, q_rows, d_gu, 2 * n_ff, n_embd, slot_stride, stream);
    p::swiglu_clamp_i8_rows(d_gu, d_hq_ref, n_ff, rc, limit, stream, nullptr);
    run_ref_grouped(d_type, d_slots + 2u * gu_bytes, d_slot_at, bounds, d_bounds, nullptr, d_place,
                    d_hq_ref, rc, d_dx, n_embd, n_ff, slot_stride, stream);
    p::moe_gather_add(d_dx, d_csr_tids, d_csr_toff, d_csr_ridx, d_csr_rw, d_out_ref + kGuard,
                      n_embd, static_cast<int>(csr_tok_ids.size()), rc, acc_rows, stream);

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.row_w = d_row_w;
    args.xq = d_xq;
    args.hq = d_hq_got;
    args.out = d_out_got + kGuard;
    args.scratch = d_gu;
    args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes;
    args.d_bytes = d_bytes;
    args.down_off = 2u * gu_bytes;
    args.n_cached = n_cached;
    args.rc = rc;
    args.q_rows = q_rows;
    args.acc_rows = acc_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = gu_type;
    args.u_type = gu_type;
    args.d_type = d_type;
    args.clamp_limit = limit;

    if (!tc::run_gu(args, stream, /*plan_groups=*/true)) {
        std::fprintf(stderr, "FAIL [e2e:%s]: run_gu failed\n", label);
        std::exit(1);
    }
    // Intentionally pass plan_groups=false: 64-tile reuses run_gu's plan; 128-tile must auto-replan safely!
    if (!tc::run_dn_scatter(args, stream, /*plan_groups=*/false)) {
        std::fprintf(stderr, "FAIL [e2e:%s]: run_dn_scatter(plan=false) failed\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> hq_ref(hq_bytes), hq_got(hq_bytes);
    std::vector<float> h_ref(h_init.size()), h_got(h_init.size());
    CK(cudaMemcpy(hq_ref.data(), d_hq_ref, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(hq_got.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ref.data(), d_out_ref, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_got.data(), d_out_got, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));

    if (std::memcmp(hq_ref.data(), hq_got.data(), hq_bytes) != 0) {
        std::fprintf(stderr, "FAIL [e2e:%s]: hq mismatch (expected 0-ULP)\n", label);
        std::exit(1);
    }
    for (size_t i = 0; i < kGuard; ++i) {
        if (std::memcmp(&h_got[i], &kSentinel, sizeof(float)) != 0 ||
            std::memcmp(&h_got[kGuard + out_elems + i], &kSentinel, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [e2e:%s]: sentinel corrupted at %zu\n", label, i);
            std::exit(1);
        }
    }
    const Fp32Stats st = compare_fp32(h_ref.data() + kGuard, h_got.data() + kGuard, out_elems);
    if (st.nan_cnt != 0 || !(st.cos >= 0.99999) || !(st.rel_l2 < 1e-5)) {
        std::fprintf(stderr, "FAIL [e2e:%s]: cos=%.8f rel_l2=%.3e nan=%d\n", label, st.cos, st.rel_l2, st.nan_cnt);
        std::exit(1);
    }

    tc::set_override(-1);
    std::printf("[PASS] e2e:%-23s (%s+%s tile=%3d rc=%d) 0-ULP hq + cos=%.7f rel_l2=%.2e\n",
                label, type_name(gu_type), type_name(d_type), expect_128 ? 128 : 64, rc, st.cos, st.rel_l2);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_got));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_dx));
    CK(cudaFree(d_gu));
    CK(cudaFree(d_hq_got));
    CK(cudaFree(d_hq_ref));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_csr_rw));
    CK(cudaFree(d_csr_ridx));
    CK(cudaFree(d_csr_toff));
    CK(cudaFree(d_csr_tids));
    CK(cudaFree(d_row_w));
    CK(cudaFree(d_place));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_cuda_graph_replay_case(int gu_type, int d_type, const std::vector<int>& cn_cases,
                                 bool expect_128, const char* label) {
    constexpr int n_embd = 2048;
    constexpr int n_ff = 512;
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    if (tc::uses_128_tile(n_cached, rc) != expect_128) {
        std::fprintf(stderr, "FAIL [graph:%s]: uses_128_tile mismatch\n", label);
        std::exit(1);
    }
    const int64_t q_rows = std::max(rc, 64);
    const int acc_rows = static_cast<int>(q_rows);

    const size_t gu_blk_b = gu_blk_bytes(gu_type);
    const size_t blk_b = dn_blk_bytes(d_type);
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * gu_blk_b;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * blk_b;
    size_t slot_stride = ((2u * gu_bytes + d_bytes) + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;

    std::mt19937 rng(20261233u + static_cast<uint32_t>(gu_type * 997) + static_cast<uint32_t>(d_type * 131) +
                     static_cast<uint32_t>(rc));
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(g) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_cached) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        uint8_t* const base = h_slots.data() + static_cast<size_t>(slot_at[g]);
        fill_gu_type(gu_type, base, (2u * gu_bytes) / gu_blk_b, rng);
        fill_dn_type(d_type, base + 2u * gu_bytes, d_bytes / blk_b, rng);
    }

    std::vector<uint8_t> h_xq;
    fill_xq(h_xq, q_rows, n_embd, rng, /*zero_row=*/0);

    // Distinct tok_ids per entry so atomicAdd order is strictly deterministic -> byte-identical 2x replay!
    std::vector<int32_t> tok_ids(rc);
    std::iota(tok_ids.begin(), tok_ids.end(), 0);
    std::shuffle(tok_ids.begin(), tok_ids.end(), rng);
    std::uniform_real_distribution<float> wd(-1.0f, 1.0f);
    std::vector<float> row_w(rc);
    for (int i = 0; i < rc; ++i) row_w[i] = wd(rng);

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t out_bytes = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd) * sizeof(float);
    const size_t scratch_bytes = tc::required_scratch_bytes(n_cached, rc);

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr;
    float *d_row_w = nullptr, *d_out = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_row_w, row_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq, hq_bytes));
    CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMalloc(&d_out, out_bytes));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.row_w = d_row_w;
    args.xq = d_xq;
    args.hq = d_hq;
    args.out = d_out;
    args.scratch = d_scratch;
    args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes;
    args.d_bytes = d_bytes;
    args.down_off = 2u * gu_bytes;
    args.n_cached = n_cached;
    args.rc = rc;
    args.q_rows = q_rows;
    args.acc_rows = acc_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = gu_type;
    args.u_type = gu_type;
    args.d_type = d_type;
    args.clamp_limit = 7.0f;

    // Eager baseline run
    CK(cudaMemsetAsync(d_hq, 0x5A, hq_bytes, stream));
    CK(cudaMemsetAsync(d_out, 0, out_bytes, stream));
    if (!tc::run_gu(args, stream, /*plan_groups=*/true) ||
        !tc::run_dn_scatter(args, stream, /*plan_groups=*/expect_128)) {
        std::fprintf(stderr, "FAIL [graph:%s]: eager run failed\n", label);
        std::exit(1);
    }
    CK(cudaStreamSynchronize(stream));

    std::vector<uint8_t> hq_eager(hq_bytes), hq_r1(hq_bytes), hq_r2(hq_bytes);
    std::vector<uint8_t> out_eager(out_bytes), out_r1(out_bytes), out_r2(out_bytes);
    CK(cudaMemcpy(hq_eager.data(), d_hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_eager.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

    // Capture CUDA Graph
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t exec = nullptr;
    CK(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    if (!tc::run_gu(args, stream, /*plan_groups=*/true) ||
        !tc::run_dn_scatter(args, stream, /*plan_groups=*/expect_128)) {
        std::fprintf(stderr, "FAIL [graph:%s]: capture failed\n", label);
        std::exit(1);
    }
    CK(cudaStreamEndCapture(stream, &graph));
    CK(cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0));

    // Replay 1
    CK(cudaMemsetAsync(d_hq, 0x33, hq_bytes, stream));
    CK(cudaMemsetAsync(d_out, 0, out_bytes, stream));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hq_r1.data(), d_hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_r1.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

    // Replay 2
    CK(cudaMemsetAsync(d_hq, 0x77, hq_bytes, stream));
    CK(cudaMemsetAsync(d_out, 0, out_bytes, stream));
    CK(cudaGraphLaunch(exec, stream));
    CK(cudaStreamSynchronize(stream));
    CK(cudaMemcpy(hq_r2.data(), d_hq, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(out_r2.data(), d_out, out_bytes, cudaMemcpyDeviceToHost));

    if (std::memcmp(hq_eager.data(), hq_r1.data(), hq_bytes) != 0 ||
        std::memcmp(hq_r1.data(), hq_r2.data(), hq_bytes) != 0 ||
        std::memcmp(out_eager.data(), out_r1.data(), out_bytes) != 0 ||
        std::memcmp(out_r1.data(), out_r2.data(), out_bytes) != 0) {
        std::fprintf(stderr, "FAIL [graph:%s]: CUDA Graph 2x replay mismatch\n", label);
        std::exit(1);
    }

    CK(cudaGraphExecDestroy(exec));
    CK(cudaGraphDestroy(graph));
    tc::set_override(-1);

    std::printf("[PASS] graph:%-21s (%s+%s tile=%3d rc=%d) 2x CUDA Graph replay byte-identical\n",
                label, type_name(gu_type), type_name(d_type), expect_128 ? 128 : 64, rc);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out));
    CK(cudaFree(d_scratch));
    CK(cudaFree(d_hq));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_row_w));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

struct ScopedAutotuneOverride {
    explicit ScopedAutotuneOverride(int mode) { topo_ns::set_cuda_autotune_override_for_test(mode); }
    ~ScopedAutotuneOverride() { topo_ns::set_cuda_autotune_override_for_test(-1); }
};

struct ScopedActiveTierDefaults {
    explicit ScopedActiveTierDefaults(const topo_ns::CudaTierDefaults& d) {
        topo_ns::set_active_cuda_tier_defaults(d);
    }
    ~ScopedActiveTierDefaults() { topo_ns::reset_active_cuda_tier_defaults(); }
};

topo_ns::CudaHwTopo make_test_topo(int sm_maj, int sm_min, int sms, uint64_t vram_gib, uint64_t ram_gib,
                                   bool is_win, bool is_wddm, bool is_integrated = false) {
    topo_ns::CudaHwTopo t{};
    t.sm_major = sm_maj;
    t.sm_minor = sm_min;
    t.sm_count = sms;
    t.total_vram_bytes = vram_gib * kGiB;
    t.host_ram_bytes = ram_gib * kGiB;
    t.is_windows = is_win;
    t.is_wddm = is_wddm;
    t.is_integrated = is_integrated;
    return t;
}

topo_ns::CudaTierDefaults make_sm89_24g_partial_settled_defaults(bool autotune = true,
                                                                 bool dump = false,
                                                                 bool is_muse_glimmer = false) {
    const topo_ns::CudaHwTopo topo = make_test_topo(8, 9, 114, 24, 64, false, false);
    topo_ns::CudaTierContext ctx{};
    ctx.all_cached = false;
    ctx.split = false;
    ctx.dump = dump;
    ctx.is_muse_glimmer = is_muse_glimmer;
    return topo_ns::cuda_tier_defaults(topo, ctx, autotune);
}

int host_dn_strip_bucket(int32_t tok) {
    if (tok <= 0) return 0;
    const int b = tok >> 11;
    return (b < 64) ? b : 63;
}

void test_dn_strip_order_case(int d_type, int n_embd, int n_ff, int acc_rows,
                              const std::vector<int>& cn_cases,
                              const std::vector<int32_t>& tok_ids,
                              bool expect_reordered,
                              const char* label) {
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    if (static_cast<int>(tok_ids.size()) != rc || !tc::uses_128_tile(n_cached, rc)) {
        std::fprintf(stderr, "FAIL [strip:%s]: invalid test geometry (n_cached=%d rc=%d)\n", label, n_cached, rc);
        std::exit(1);
    }

    const int max_groups = static_cast<int>(static_cast<size_t>(n_cached) + static_cast<size_t>(rc / 128));
    const size_t scratch_bytes = tc::required_scratch_bytes(n_cached, rc);
    const size_t blk_b = dn_blk_bytes(d_type);
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * blk_b;
    size_t slot_stride = (d_bytes + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;

    std::mt19937 rng(20270101u + static_cast<uint32_t>(d_type * 977) + static_cast<uint32_t>(rc) +
                     static_cast<uint32_t>(n_cached * 13));
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(g) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_cached) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        fill_dn_type(d_type, h_slots.data() + static_cast<size_t>(slot_at[g]), d_bytes / blk_b, rng);
    }

    std::vector<uint8_t> h_hq;
    fill_xq(h_hq, rc, n_ff, rng, /*zero_row=*/0);
    std::uniform_real_distribution<float> wd(-1.25f, 1.25f);
    std::vector<float> row_w(rc);
    for (int i = 0; i < rc; ++i) row_w[i] = (i == 0) ? 0.0f : wd(rng);

    const size_t kGuard = 256;
    constexpr float kSentinel = 123456.75f;
    const size_t out_elems = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd);
    std::vector<float> h_init(out_elems + 2 * kGuard, kSentinel);
    for (size_t i = 0; i < out_elems; ++i) h_init[kGuard + i] = 0.25f;

    uint8_t *d_slots = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr;
    float *d_row_w = nullptr, *d_out_base = nullptr, *d_out_strip = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_row_w, row_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_hq, h_hq.size()));
    CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMalloc(&d_out_base, h_init.size() * sizeof(float)));
    CK(cudaMalloc(&d_out_strip, h_init.size() * sizeof(float)));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hq, h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_out_base, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_out_strip, h_init.data(), h_init.size() * sizeof(float), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.row_w = d_row_w;
    args.hq = d_hq;
    args.scratch = d_scratch;
    args.scratch_bytes = scratch_bytes;
    args.d_bytes = d_bytes;
    args.down_off = 0;
    args.n_cached = n_cached;
    args.rc = rc;
    args.acc_rows = acc_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.d_type = d_type;

    // 1. Rollback path: STRATA_CUDA_AUTOTUNE=0 (even with sm89-24g-linux-partial active) -> stock plan_groups_k<128>
    const topo_ns::CudaTierDefaults d_sm89p = make_sm89_24g_partial_settled_defaults(/*autotune=*/true);
    if (!d_sm89p.cuda_moe_kquant_dn_strip) {
        std::fprintf(stderr, "FAIL [strip:%s]: synthetic sm89-24g-linux-partial did not enable dn_strip\n", label);
        std::exit(1);
    }
    ScopedActiveTierDefaults tier_guard(d_sm89p);

    std::vector<tc::GroupDesc> groups_base(max_groups);
    {
        ScopedAutotuneOverride at_off(0);
        args.out = d_out_base + kGuard;
        CK(cudaMemsetAsync(d_scratch, 0xEE, scratch_bytes, stream));
        if (!tc::run_dn_scatter(args, stream, /*plan_groups=*/true)) {
            std::fprintf(stderr, "FAIL [strip:%s]: autotune=0 run_dn_scatter failed\n", label);
            std::exit(1);
        }
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(groups_base.data(), d_scratch, static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc),
                      cudaMemcpyDeviceToHost));
    }

    // 2. Strip-order path: synthetic sm89-24g-linux-partial + autotune=1 -> plan_groups_dn_strip_k<128>
    std::vector<tc::GroupDesc> groups_strip(max_groups);
    {
        ScopedAutotuneOverride at_on(1);
        args.out = d_out_strip + kGuard;
        CK(cudaMemsetAsync(d_scratch, 0xEE, scratch_bytes, stream));
        if (!tc::run_dn_scatter(args, stream, /*plan_groups=*/true)) {
            std::fprintf(stderr, "FAIL [strip:%s]: autotune=1 run_dn_scatter failed\n", label);
            std::exit(1);
        }
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(groups_strip.data(), d_scratch, static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc),
                      cudaMemcpyDeviceToHost));
    }

    // Verify exact active prefix + zeroed sentinel tail for both plans.
    int n_act_base = 0;
    while (n_act_base < max_groups && groups_base[n_act_base].count > 0) ++n_act_base;
    for (int i = n_act_base; i < max_groups; ++i) {
        if (groups_base[i].g != 0 || groups_base[i].start != 0 || groups_base[i].count != 0) {
            std::fprintf(stderr, "FAIL [strip:%s]: non-zero base tail at %d\n", label, i);
            std::exit(1);
        }
    }
    int n_act_strip = 0;
    while (n_act_strip < max_groups && groups_strip[n_act_strip].count > 0) ++n_act_strip;
    if (n_act_strip != n_act_base) {
        std::fprintf(stderr, "FAIL [strip:%s]: active group count mismatch (strip=%d base=%d)\n",
                     label, n_act_strip, n_act_base);
        std::exit(1);
    }
    for (int i = n_act_strip; i < max_groups; ++i) {
        if (groups_strip[i].g != 0 || groups_strip[i].start != 0 || groups_strip[i].count != 0) {
            std::fprintf(stderr, "FAIL [strip:%s]: non-zero strip tail at %d\n", label, i);
            std::exit(1);
        }
    }

    // Verify exact 1-to-1 bijective permutation AND exact deterministic (bucket, expert, tile) order.
    std::vector<tc::GroupDesc> expected(groups_base.begin(), groups_base.begin() + n_act_base);
    std::stable_sort(expected.begin(), expected.end(), [&](const tc::GroupDesc& a, const tc::GroupDesc& b) {
        return host_dn_strip_bucket(tok_ids[a.start]) < host_dn_strip_bucket(tok_ids[b.start]);
    });
    for (int i = 0; i < n_act_strip; ++i) {
        if (groups_strip[i].g != expected[i].g || groups_strip[i].start != expected[i].start ||
            groups_strip[i].count != expected[i].count) {
            std::fprintf(stderr,
                         "FAIL [strip:%s]: group[%d] mismatch got=(%d,%d,%d) want=(%d,%d,%d)\n",
                         label, i, groups_strip[i].g, groups_strip[i].start, groups_strip[i].count,
                         expected[i].g, expected[i].start, expected[i].count);
            std::exit(1);
        }
    }
    if (expect_reordered) {
        bool differs = false;
        for (int i = 0; i < n_act_strip; ++i) {
            if (groups_strip[i].g != groups_base[i].g || groups_strip[i].start != groups_base[i].start) {
                differs = true;
                break;
            }
        }
        if (!differs) {
            std::fprintf(stderr, "FAIL [strip:%s]: expected strip plan to differ from expert-major plan\n", label);
            std::exit(1);
        }
    }

    // Verify numerical parity (rel_l2 < 1e-6) and guard sentinels intact.
    std::vector<float> h_base(h_init.size()), h_strip(h_init.size());
    CK(cudaMemcpy(h_base.data(), d_out_base, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_strip.data(), d_out_strip, h_init.size() * sizeof(float), cudaMemcpyDeviceToHost));
    for (size_t i = 0; i < kGuard; ++i) {
        if (std::memcmp(&h_strip[i], &kSentinel, sizeof(float)) != 0 ||
            std::memcmp(&h_strip[kGuard + out_elems + i], &kSentinel, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [strip:%s]: sentinel corrupted at %zu\n", label, i);
            std::exit(1);
        }
    }
    const Fp32Stats st = compare_fp32(h_base.data() + kGuard, h_strip.data() + kGuard, out_elems);
    if (st.nan_cnt != 0 || !(st.rel_l2 < 1e-6)) {
        std::fprintf(stderr, "FAIL [strip:%s]: rel_l2=%.3e max_abs=%.3e nan=%d\n",
                     label, st.rel_l2, st.max_abs, st.nan_cnt);
        std::exit(1);
    }

    tc::set_override(-1);
    std::printf("[PASS] strip:%-21s (%s n_cached=%3d rc=%5d grps=%3d) exact-bijection rel_l2=%.2e\n",
                label, type_name(d_type), n_cached, rc, n_act_strip, st.rel_l2);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_strip));
    CK(cudaFree(d_out_base));
    CK(cudaFree(d_scratch));
    CK(cudaFree(d_hq));
    CK(cudaFree(d_row_w));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_gu_stays_expert_major_with_autotune() {
    constexpr int n_embd = 256;
    constexpr int n_ff = 256;
    const std::vector<int> cn_cases = {128, 128, 128, 128};
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    const int64_t q_rows = 8192;

    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kQ4kBlkBytes;
    size_t slot_stride = (2u * gu_bytes + 15u) & ~size_t(15u);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(g) * static_cast<int64_t>(slot_stride);
    std::mt19937 rng(20270102u);
    std::vector<uint8_t> h_slots(static_cast<size_t>(n_cached) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        fill_q4k(h_slots.data() + static_cast<size_t>(slot_at[g]), (2u * gu_bytes) / kQ4kBlkBytes, rng);
    }
    std::vector<uint8_t> h_xq;
    fill_xq(h_xq, q_rows, n_embd, rng);
    // Tokens span 4 strips per expert so a strip planner would reorder them; GU must NOT reorder.
    std::vector<int32_t> tok_ids(rc);
    for (int g = 0; g < n_cached; ++g) {
        for (int i = 0; i < cn_cases[g]; ++i) {
            tok_ids[bounds[g] + i] = ((i * 64) + g * 17) % static_cast<int>(q_rows);
        }
    }

    const int max_groups = static_cast<int>(static_cast<size_t>(n_cached) + static_cast<size_t>(rc / 64));
    const size_t scratch_bytes = tc::required_scratch_bytes(n_cached, rc);
    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr;
    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq, hq_bytes));
    CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.xq = d_xq;
    args.hq = d_hq;
    args.scratch = d_scratch;
    args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes;
    args.n_cached = n_cached;
    args.rc = rc;
    args.q_rows = q_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = kTypeQ4K;
    args.u_type = kTypeQ4K;
    args.d_type = kTypeQ5K;
    args.clamp_limit = 7.0f;

    ScopedActiveTierDefaults tier_guard(make_sm89_24g_partial_settled_defaults(/*autotune=*/true));
    std::vector<tc::GroupDesc> g0(max_groups), g1(max_groups);
    {
        ScopedAutotuneOverride at_off(0);
        CK(cudaMemsetAsync(d_scratch, 0xEE, scratch_bytes, stream));
        if (!tc::run_gu(args, stream, true)) {
            std::fprintf(stderr, "FAIL [gu_expert_major]: autotune=0 failed\n");
            std::exit(1);
        }
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(g0.data(), d_scratch, static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc),
                      cudaMemcpyDeviceToHost));
    }
    {
        ScopedAutotuneOverride at_on(1);
        CK(cudaMemsetAsync(d_scratch, 0xEE, scratch_bytes, stream));
        if (!tc::run_gu(args, stream, true)) {
            std::fprintf(stderr, "FAIL [gu_expert_major]: autotune=1 failed\n");
            std::exit(1);
        }
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(g1.data(), d_scratch, static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc),
                      cudaMemcpyDeviceToHost));
    }

    if (std::memcmp(g0.data(), g1.data(), static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc)) != 0) {
        std::fprintf(stderr, "FAIL [gu_expert_major]: run_gu plan changed under autotune=1\n");
        std::exit(1);
    }
    tc::set_override(-1);
    std::printf("[PASS] strip:gu_stays_expert_major (plan_groups_k<64> byte-identical under autotune=0/1)\n");

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_scratch));
    CK(cudaFree(d_hq));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_gu_then_dn_det_reuse_64(int gu_type, int d_type, const std::vector<int>& cn_cases, const char* label) {
    constexpr int n_embd = 2048;
    constexpr int n_ff = 512;
    constexpr float limit = 7.0f;
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    if (tc::uses_128_tile(n_cached, rc)) {
        std::fprintf(stderr, "FAIL [e2e_det:%s]: expected 64-row tile (n_cached=%d rc=%d)\n", label, n_cached, rc);
        std::exit(1);
    }
    const int64_t q_rows = 96;
    const int acc_rows = rc;
    const size_t kGuard = 256;
    constexpr float kSentinel = 123456.75f;
    float kNanPoison = 0.0f;
    {
        const uint32_t all_ones = 0xFFFFFFFFu;
        std::memcpy(&kNanPoison, &all_ones, sizeof(float));
    }

    const size_t gu_blk_b = gu_blk_bytes(gu_type);
    const size_t dn_blk_b = dn_blk_bytes(d_type);
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * gu_blk_b;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * dn_blk_b;
    const size_t down_off = 2u * gu_bytes;
    size_t slot_stride = ((down_off + d_bytes) + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = n_cached + 4;

    std::mt19937 rng(20270106u + static_cast<uint32_t>(gu_type * 1009) + static_cast<uint32_t>(d_type * 509) +
                     static_cast<uint32_t>(rc));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        uint8_t* const base = h_slots.data() + static_cast<size_t>(slot_at[g]);
        fill_gu_type(gu_type, base, (2u * gu_bytes) / gu_blk_b, rng);
        fill_dn_type(d_type, base + down_off, d_bytes / dn_blk_b, rng);
    }

    std::vector<uint8_t> h_xq;
    fill_xq(h_xq, q_rows, n_embd, rng, /*zero_row=*/0);
    std::uniform_int_distribution<int32_t> td(0, static_cast<int32_t>(q_rows - 1));
    std::vector<int32_t> tok_ids(rc), place_ids(rc);
    for (int i = 0; i < rc; ++i) tok_ids[i] = (i == 0) ? 0 : td(rng);
    std::iota(place_ids.begin(), place_ids.end(), 0);
    std::shuffle(place_ids.begin(), place_ids.end(), rng);

    const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
    const size_t gu_tmp_bytes = static_cast<size_t>(rc) * static_cast<size_t>(2 * n_ff) * sizeof(float);
    const size_t out_elems = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd);
    const size_t total_got_elems = out_elems + 2u * kGuard;
    const size_t scratch_bytes = std::max(gu_tmp_bytes, tc::required_scratch_bytes(n_cached, rc));

    std::vector<float> h_poison(total_got_elems, kSentinel);
    std::fill_n(h_poison.data() + kGuard, out_elems, kNanPoison);

    uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq_ref = nullptr, *d_hq_got = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_place = nullptr;
    float *d_gu = nullptr, *d_out_ref = nullptr, *d_out_got = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_xq, h_xq.size()));
    CK(cudaMalloc(&d_hq_ref, hq_bytes));
    CK(cudaMalloc(&d_hq_got, hq_bytes));
    CK(cudaMalloc(&d_gu, scratch_bytes));
    CK(cudaMalloc(&d_out_ref, out_elems * sizeof(float)));
    CK(cudaMalloc(&d_out_got, total_got_elems * sizeof(float)));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_hq_ref, 0xA5, hq_bytes));
    CK(cudaMemset(d_out_ref, 0xFF, out_elems * sizeof(float)));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    run_ref_grouped(gu_type, d_slots, d_slot_at, bounds, d_bounds, d_tok, nullptr,
                    d_xq, q_rows, d_gu, 2 * n_ff, n_embd, slot_stride, stream);
    p::swiglu_clamp_i8_rows(d_gu, d_hq_ref, n_ff, rc, limit, stream, nullptr);
    run_ref_grouped(d_type, d_slots + down_off, d_slot_at, bounds, d_bounds, nullptr, d_place,
                    d_hq_ref, rc, d_out_ref, n_embd, n_ff, slot_stride, stream);
    CK(cudaStreamSynchronize(stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.place_ids = d_place;
    args.row_w = nullptr;
    args.xq = d_xq;
    args.hq = d_hq_got;
    args.out = d_out_got + kGuard;
    args.scratch = d_gu;
    args.scratch_bytes = scratch_bytes;
    args.gu_bytes = gu_bytes;
    args.d_bytes = d_bytes;
    args.down_off = down_off;
    args.n_cached = n_cached;
    args.rc = rc;
    args.q_rows = q_rows;
    args.acc_rows = acc_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.gu_type = gu_type;
    args.u_type = gu_type;
    args.d_type = d_type;
    args.clamp_limit = limit;

    // Exact Engine::moe_rows() 64-row sequence: run_gu(plan_groups=true) -> run_dn(plan_groups=false), run twice.
    std::vector<uint8_t> hq_ref(hq_bytes), hq_got1(hq_bytes), hq_got2(hq_bytes);
    std::vector<float> h_ref(out_elems), h_got1(total_got_elems), h_got2(total_got_elems);
    CK(cudaMemcpy(hq_ref.data(), d_hq_ref, hq_bytes, cudaMemcpyDeviceToHost));
    CK(cudaMemcpy(h_ref.data(), d_out_ref, out_elems * sizeof(float), cudaMemcpyDeviceToHost));

    auto run_once = [&](std::vector<uint8_t>& hq_out, std::vector<float>& y_out, const char* pass) {
        CK(cudaMemsetAsync(d_hq_got, 0x5A, hq_bytes, stream));
        CK(cudaMemsetAsync(d_gu, 0xEE, scratch_bytes, stream));
        CK(cudaMemcpyAsync(d_out_got, h_poison.data(), total_got_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
        if (!tc::run_gu(args, stream, /*plan_groups=*/true)) {
            std::fprintf(stderr, "FAIL [e2e_det:%s:%s]: run_gu failed\n", label, pass);
            std::exit(1);
        }
        if (!tc::run_dn(args, stream, /*plan_groups=*/false)) {
            std::fprintf(stderr, "FAIL [e2e_det:%s:%s]: run_dn(plan=false) failed\n", label, pass);
            std::exit(1);
        }
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(hq_out.data(), d_hq_got, hq_bytes, cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(y_out.data(), d_out_got, total_got_elems * sizeof(float), cudaMemcpyDeviceToHost));
    };

    run_once(hq_got1, h_got1, "pass1");
    run_once(hq_got2, h_got2, "pass2");

    if (std::memcmp(hq_ref.data(), hq_got1.data(), hq_bytes) != 0 ||
        std::memcmp(hq_got1.data(), hq_got2.data(), hq_bytes) != 0) {
        std::fprintf(stderr, "FAIL [e2e_det:%s]: hq mismatch\n", label);
        std::exit(1);
    }
    if (std::memcmp(h_got1.data(), h_got2.data(), total_got_elems * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL [e2e_det:%s]: 2x run_gu->run_dn output not bitwise identical\n", label);
        std::exit(1);
    }
    for (size_t i = 0; i < kGuard; ++i) {
        if (std::memcmp(&h_got1[i], &kSentinel, sizeof(float)) != 0 ||
            std::memcmp(&h_got1[kGuard + out_elems + i], &kSentinel, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [e2e_det:%s]: sentinel corrupted at %zu\n", label, i);
            std::exit(1);
        }
    }
    const Fp32Stats st = compare_fp32(h_ref.data(), h_got1.data() + kGuard, out_elems);
    if (st.nan_cnt != 0 || !(st.cos >= 0.99999) || !(st.rel_l2 < 1e-5)) {
        std::fprintf(stderr, "FAIL [e2e_det:%s]: cos=%.8f rel_l2=%.3e nan=%d\n", label, st.cos, st.rel_l2, st.nan_cnt);
        std::exit(1);
    }

    tc::set_override(-1);
    std::printf("[PASS] e2e_det:%-19s (%s+%s tile= 64 rc=%d) 0-ULP hq + cos=%.7f rel_l2=%.2e 2x=bitwise\n",
                label, type_name(gu_type), type_name(d_type), rc, st.cos, st.rel_l2);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_got));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_gu));
    CK(cudaFree(d_hq_got));
    CK(cudaFree(d_hq_ref));
    CK(cudaFree(d_xq));
    CK(cudaFree(d_place));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_dn_strip_order_bijection_and_parity() {
    // 1. Multi-strip monotonic tok_ids (Qwen4 2048x512, 8 strips across 0..16383) for both Q5_K & Q6_K.
    {
        const std::vector<int> cn = {0, 257, 513, 1, 128, 385, 0, 256, 129, 300};
        const int acc_rows = 16384;
        std::vector<int32_t> tok_ids;
        for (size_t g = 0; g < cn.size(); ++g) {
            for (int i = 0; i < cn[g]; ++i) {
                const int t = (cn[g] <= 1) ? static_cast<int>((g * 2048) % acc_rows)
                                           : static_cast<int>((int64_t(i) * (acc_rows - 1)) / (cn[g] - 1));
                tok_ids.push_back(t);
            }
        }
        test_dn_strip_order_case(kTypeQ5K, 2048, 512, acc_rows, cn, tok_ids, true, "qwen4_8strips");
        test_dn_strip_order_case(kTypeQ6K, 2048, 512, acc_rows, cn, tok_ids, true, "qwen4_8strips");
    }

    // 2. Multi-chunk n_cached=260 (> 256) spanning 0..131071 + clamped >131071 and <0 tokens.
    {
        std::vector<int> cn(260, 66);
        cn[0] = 0;
        cn[1] = 257;
        cn[128] = 385;
        cn[255] = 129;
        cn[256] = 257;
        cn[259] = 193;
        const int acc_rows = 8192;
        std::vector<int32_t> tok_ids;
        for (int g = 0; g < 260; ++g) {
            for (int i = 0; i < cn[g]; ++i) {
                // Spread tile starts across all 64 buckets plus hostile negative and >131072 values.
                int32_t t = (i % 128 == 0) ? ((g * 1024 + (i / 128) * 4096) % 140000) : ((g * 31 + i * 7) % acc_rows);
                if (g == 1 && i == 0) t = -5;
                if (g == 256 && i == 128) t = 262144;
                tok_ids.push_back(t);
            }
        }
        test_dn_strip_order_case(kTypeQ6K, 256, 256, acc_rows, cn, tok_ids, true, "multi_chunk_260");
        test_dn_strip_order_case(kTypeQ5K, 256, 256, acc_rows, cn, tok_ids, true, "multi_chunk_260");
    }

    // 3. Hostile tok_ids (INT32_MIN, -1, 0, strip boundaries, 65535/65536, 131071/131072, 262144, INT32_MAX).
    {
        const std::vector<int32_t> hostile_starts = {
            std::numeric_limits<int32_t>::max(), 262144, 131072, 131071, 65536, 65535,
            4096, 4095, 2048, 2047, 0, -1, -100000, std::numeric_limits<int32_t>::min()};
        const std::vector<int> cn(7, 256);  // 14 tiles total (2 per expert)
        const int acc_rows = 4096;
        std::vector<int32_t> tok_ids;
        for (int tile = 0; tile < 14; ++tile) {
            tok_ids.push_back(hostile_starts[tile]);
            for (int i = 1; i < 128; ++i) {
                tok_ids.push_back((tile * 131 + i * 17) % acc_rows);
            }
        }
        test_dn_strip_order_case(kTypeQ6K, 2048, 512, acc_rows, cn, tok_ids, true, "hostile_tok_ids");
        test_dn_strip_order_case(kTypeQ5K, 2048, 512, acc_rows, cn, tok_ids, true, "hostile_tok_ids");
    }

    // 4. Small rc (1 tile per expert, uses_128_tile == true) with reversed strip starts across experts.
    {
        const std::vector<int> cn(8, 65);
        const int acc_rows = 16384;
        std::vector<int32_t> tok_ids;
        for (int g = 0; g < 8; ++g) {
            const int32_t base_t = (7 - g) * 2048 + 3;
            for (int i = 0; i < 65; ++i) {
                tok_ids.push_back((base_t + i) % acc_rows);
            }
        }
        test_dn_strip_order_case(kTypeQ6K, 2048, 512, acc_rows, cn, tok_ids, true, "small_1tile_per_exp");
    }

    // 5. Single expert with 33 tiles (rc=4224 -> exercises k0 = 0, 32 multi-wave warp loop).
    {
        const std::vector<int> cn = {4224};
        const int acc_rows = 8192;
        std::vector<int32_t> tok_ids(4224, 0);
        for (int tile = 0; tile < 33; ++tile) {
            const int32_t b_tok = ((32 - tile) % 4) * 2048 + tile;
            for (int i = 0; i < 128; ++i) {
                tok_ids[tile * 128 + i] = (b_tok + i) % acc_rows;
            }
        }
        test_dn_strip_order_case(kTypeQ6K, 256, 256, acc_rows, cn, tok_ids, true, "single_exp_33tiles");
    }

    // 6. Verify run_gu stays 100% expert-major (plan_groups_k<64>) even on sm89-24g-linux-partial.
    test_gu_stays_expert_major_with_autotune();
}

void test_dn_strip_order_tier_matrix() {
    // Deterministic GPU-plan gating check on synthetic CudaHwTopo fixtures (host-GPU independent):
    // verifies ONLY settled sm89-24g-linux-partial (!dump && !is_muse_glimmer && autotune) reorders groups,
    // and EVERY unmeasured/other tier + dump + Muse + STRATA_CUDA_AUTOTUNE=0 stays byte-identical to plan_groups_k<128>.
    constexpr int n_embd = 256;
    constexpr int n_ff = 256;
    const std::vector<int> cn = {256, 256, 256, 256};
    const int n_cached = static_cast<int>(cn.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn[g];
    const int rc = bounds.back();
    const int acc_rows = 8192;
    std::vector<int32_t> tok_ids(rc);
    for (int g = 0; g < n_cached; ++g) {
        for (int i = 0; i < cn[g]; ++i) {
            tok_ids[bounds[g] + i] = static_cast<int32_t>((int64_t(i) * (acc_rows - 1)) / (cn[g] - 1));
        }
    }

    const int max_groups = static_cast<int>(static_cast<size_t>(n_cached) + static_cast<size_t>(rc / 128));
    const size_t scratch_bytes = tc::required_scratch_bytes(n_cached, rc);
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * kQ6kBlkBytes;
    size_t slot_stride = (d_bytes + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;

    std::mt19937 rng(20270103u);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(g) * static_cast<int64_t>(slot_stride);
    std::vector<uint8_t> h_slots(static_cast<size_t>(n_cached) * slot_stride, 0);
    for (int g = 0; g < n_cached; ++g) {
        fill_q6k(h_slots.data() + static_cast<size_t>(slot_at[g]), d_bytes / kQ6kBlkBytes, rng);
    }
    std::vector<uint8_t> h_hq;
    fill_xq(h_hq, rc, n_ff, rng);
    std::vector<float> row_w(rc, 0.5f);

    uint8_t *d_slots = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_tok = nullptr;
    float *d_row_w = nullptr, *d_out = nullptr;
    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_row_w, row_w.size() * sizeof(float)));
    CK(cudaMalloc(&d_hq, h_hq.size()));
    CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMalloc(&d_out, static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd) * sizeof(float)));
    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hq, h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = d_tok;
    args.row_w = d_row_w;
    args.hq = d_hq;
    args.out = d_out;
    args.scratch = d_scratch;
    args.scratch_bytes = scratch_bytes;
    args.d_bytes = d_bytes;
    args.down_off = 0;
    args.n_cached = n_cached;
    args.rc = rc;
    args.acc_rows = acc_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.d_type = kTypeQ6K;

    auto run_and_read_plan = [&](const topo_ns::CudaTierDefaults& d, int autotune_ov, const char* name) {
        ScopedActiveTierDefaults tier_g(d);
        ScopedAutotuneOverride at_g(autotune_ov);
        CK(cudaMemsetAsync(d_scratch, 0xEE, scratch_bytes, stream));
        CK(cudaMemsetAsync(d_out, 0, static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd) * sizeof(float),
                           stream));
        if (!tc::run_dn_scatter(args, stream, /*plan_groups=*/true)) {
            std::fprintf(stderr, "FAIL [tier_matrix:%s]: run_dn_scatter returned false\n", name);
            std::exit(1);
        }
        CK(cudaStreamSynchronize(stream));
        std::vector<tc::GroupDesc> plan(max_groups);
        CK(cudaMemcpy(plan.data(), d_scratch, static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc),
                      cudaMemcpyDeviceToHost));
        return plan;
    };

    const std::vector<tc::GroupDesc> stock_plan = run_and_read_plan(topo_ns::CudaTierDefaults{}, 0, "stock_ref");
    int n_act = 0;
    while (n_act < max_groups && stock_plan[n_act].count > 0) ++n_act;
    std::vector<tc::GroupDesc> expected_strip_plan = stock_plan;
    std::stable_sort(expected_strip_plan.begin(), expected_strip_plan.begin() + n_act,
                     [&](const tc::GroupDesc& a, const tc::GroupDesc& b) {
                         return host_dn_strip_bucket(tok_ids[a.start]) < host_dn_strip_bucket(tok_ids[b.start]);
                     });

    topo_ns::CudaTierContext ctx_part{};
    ctx_part.all_cached = false;
    topo_ns::CudaTierContext ctx_res{};
    ctx_res.all_cached = true;
    ctx_res.free_vram_bytes = 20 * kGiB;

    struct TierCase {
        const char* name;
        topo_ns::CudaTierDefaults defaults;
        int autotune_ov;
        bool want_strip;
    };
    const topo_ns::CudaHwTopo t_s89_24 = make_test_topo(8, 9, 114, 24, 64, false, false);
    const topo_ns::CudaHwTopo t_s89_16w = make_test_topo(8, 9, 34, 16, 32, true, true);
    const topo_ns::CudaHwTopo t_w8_32 = make_test_topo(12, 0, 26, 8, 32, true, true);
    const topo_ns::CudaHwTopo t_w8_16 = make_test_topo(12, 0, 26, 8, 16, true, true);
    const topo_ns::CudaHwTopo t_l96 = make_test_topo(12, 0, 188, 96, 128, false, false);
    const topo_ns::CudaHwTopo t_gb10 = make_test_topo(12, 1, 48, 128, 128, false, false, true);
    const topo_ns::CudaHwTopo t_sm86 = make_test_topo(8, 6, 82, 24, 64, false, false);

    const std::vector<TierCase> cases = {
        {"sm89_24g_partial_on", make_sm89_24g_partial_settled_defaults(true, false, false), 1, true},
        {"baseline_uninit", topo_ns::CudaTierDefaults{}, 1, false},
        {"sm120_8g_wddm_32g", topo_ns::cuda_tier_defaults(t_w8_32, ctx_part, true), 1, false},
        {"sm120_8g_wddm_16g", topo_ns::cuda_tier_defaults(t_w8_16, ctx_part, true, true), 1, false},
        {"sm120_96g_linux", topo_ns::cuda_tier_defaults(t_l96, ctx_res, true), 1, false},
        {"sm121_gb10_128g", topo_ns::cuda_tier_defaults(t_gb10, ctx_res, true), 1, false},
        {"sm89_16g_wddm_32g", topo_ns::cuda_tier_defaults(t_s89_16w, ctx_part, true), 1, false},
        {"sm89_24g_resident", topo_ns::cuda_tier_defaults(t_s89_24, ctx_res, true), 1, false},
        {"sm86_24g_linux", topo_ns::cuda_tier_defaults(t_sm86, ctx_part, true), 1, false},
        {"sm89_24g_partial_dump", make_sm89_24g_partial_settled_defaults(true, true, false), 1, false},
        {"sm89_24g_partial_muse", make_sm89_24g_partial_settled_defaults(true, false, true), 1, false},
        {"sm89_24g_partial_at0_cfg", make_sm89_24g_partial_settled_defaults(false, false, false), 1, false},
        {"sm89_24g_partial_at0_ov", make_sm89_24g_partial_settled_defaults(true, false, false), 0, false},
    };

    for (const auto& tc_case : cases) {
        const std::vector<tc::GroupDesc> got = run_and_read_plan(tc_case.defaults, tc_case.autotune_ov, tc_case.name);
        const auto& want = tc_case.want_strip ? expected_strip_plan : stock_plan;
        if (std::memcmp(got.data(), want.data(), static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc)) != 0) {
            std::fprintf(stderr, "FAIL [tier_matrix:%s]: plan mismatch (want_strip=%d)\n",
                         tc_case.name, tc_case.want_strip ? 1 : 0);
            std::exit(1);
        }
    }

    tc::set_override(-1);
    std::printf("[PASS] strip:tier_gating_matrix (%zu/%zu synthetic tiers verified byte-exact)\n",
                cases.size(), cases.size());

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out));
    CK(cudaFree(d_scratch));
    CK(cudaFree(d_hq));
    CK(cudaFree(d_row_w));
    CK(cudaFree(d_tok));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_parity_dn_det(int d_type, int n_embd, int n_ff, const std::vector<int>& cn_cases,
                        bool expect_128, const char* label) {
    const int n_cached = static_cast<int>(cn_cases.size());
    std::vector<int32_t> bounds(n_cached + 1, 0);
    for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + cn_cases[g];
    const int rc = bounds.back();
    if (tc::uses_128_tile(n_cached, rc) != expect_128) {
        std::fprintf(stderr, "FAIL [dn_det:%s]: uses_128_tile(%d,%d) != %d\n", label, n_cached, rc, expect_128 ? 1 : 0);
        std::exit(1);
    }

    const int acc_rows = rc + 4;
    const size_t kGuard = 256;
    constexpr float kSentinel = 123456.75f;
    float kNanPoison = 0.0f;
    {
        const uint32_t all_ones = 0xFFFFFFFFu;
        std::memcpy(&kNanPoison, &all_ones, sizeof(float));
    }

    const size_t blk_b = dn_blk_bytes(d_type);
    const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * kQ4kBlkBytes;
    const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * blk_b;
    const size_t down_off = 2u * gu_bytes;
    size_t slot_stride = ((down_off + d_bytes) + 15u) & ~size_t(15u);
    if ((slot_stride & 255u) == 0) slot_stride += 16u;
    const int n_slots = n_cached + 4;

    std::mt19937 rng(20270105u + static_cast<uint32_t>(d_type * 1301) + static_cast<uint32_t>(n_embd) +
                     static_cast<uint32_t>(n_ff) + static_cast<uint32_t>(rc));
    std::vector<int> perm(n_slots);
    std::iota(perm.begin(), perm.end(), 0);
    std::shuffle(perm.begin(), perm.end(), rng);
    std::vector<int64_t> slot_at(n_cached);
    for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(perm[g]) * static_cast<int64_t>(slot_stride);

    std::vector<uint8_t> h_slots(static_cast<size_t>(n_slots) * slot_stride, 0xCC);
    for (int g = 0; g < n_cached; ++g) {
        fill_dn_type(d_type, h_slots.data() + static_cast<size_t>(slot_at[g]) + down_off, d_bytes / blk_b, rng);
    }

    std::vector<uint8_t> h_hq;
    fill_xq(h_hq, rc, n_ff, rng, /*zero_row=*/0);

    // Non-identity permuted place_ids + 2 out-of-range sentinels (-1, acc_rows) when rc >= 10.
    std::vector<int32_t> row_perm(acc_rows);
    std::iota(row_perm.begin(), row_perm.end(), 0);
    std::shuffle(row_perm.begin(), row_perm.end(), rng);
    std::vector<int32_t> place_ids(rc), ref_place(rc);
    for (int i = 0; i < rc; ++i) {
        place_ids[i] = row_perm[i];
        ref_place[i] = row_perm[i];
    }
    const bool has_oob = (rc >= 10);
    if (has_oob) {
        place_ids[rc - 2] = -1;
        place_ids[rc - 1] = acc_rows;
        // Redirect OOB rows in reference call to 2 scratch rows past acc_rows so gemm_iq_i8_grouped stays in-bounds.
        ref_place[rc - 2] = acc_rows;
        ref_place[rc - 1] = acc_rows + 1;
    }

    const int max_groups = expect_128
                               ? static_cast<int>(static_cast<size_t>(n_cached) + static_cast<size_t>(rc / 128))
                               : static_cast<int>(static_cast<size_t>(n_cached) + static_cast<size_t>(rc / 64));
    const size_t out_elems = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd);
    const size_t ref_elems = static_cast<size_t>(acc_rows + (has_oob ? 2 : 0)) * static_cast<size_t>(n_embd);
    const size_t total_got_elems = out_elems + 2u * kGuard;
    const size_t scratch_bytes = tc::required_scratch_bytes(n_cached, rc);

    // Valid target rows start as 0xFFFFFFFF (quiet NaN) to prove '=' overwrite (zero atomicAdd / '+=').
    // Guards and untouched gap rows start as kSentinel to prove zero out-of-bounds or sentinel writes.
    std::vector<float> h_init(total_got_elems, kSentinel);
    std::vector<uint8_t> row_written(acc_rows, 0);
    for (int i = 0; i < rc; ++i) {
        const int r = place_ids[i];
        if (r >= 0 && r < acc_rows) {
            row_written[r] = 1;
            std::fill_n(h_init.data() + kGuard + static_cast<size_t>(r) * static_cast<size_t>(n_embd),
                        n_embd, kNanPoison);
        }
    }

    uint8_t *d_slots = nullptr, *d_hq = nullptr, *d_scratch = nullptr;
    int64_t* d_slot_at = nullptr;
    int32_t *d_bounds = nullptr, *d_place = nullptr, *d_ref_place = nullptr;
    float *d_out_ref = nullptr, *d_out_got = nullptr;

    CK(cudaMalloc(&d_slots, h_slots.size()));
    CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
    CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_ref_place, ref_place.size() * sizeof(int32_t)));
    CK(cudaMalloc(&d_hq, h_hq.size()));
    CK(cudaMalloc(&d_scratch, scratch_bytes));
    CK(cudaMalloc(&d_out_ref, ref_elems * sizeof(float)));
    CK(cudaMalloc(&d_out_got, total_got_elems * sizeof(float)));

    CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_ref_place, ref_place.data(), ref_place.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_hq, h_hq.data(), h_hq.size(), cudaMemcpyHostToDevice));
    CK(cudaMemset(d_out_ref, 0xFF, ref_elems * sizeof(float)));

    cudaStream_t stream = nullptr;
    CK(cudaStreamCreate(&stream));

    run_ref_grouped(d_type, d_slots + down_off, d_slot_at, bounds, d_bounds, nullptr, d_ref_place,
                    d_hq, rc, d_out_ref, n_embd, n_ff, slot_stride, stream);
    CK(cudaStreamSynchronize(stream));

    tc::set_override(1);
    tc::Args args{};
    args.slot0 = d_slots;
    args.slot_at = d_slot_at;
    args.bounds = d_bounds;
    args.tok_ids = nullptr;   // must NOT be required or dereferenced by run_dn()
    args.place_ids = d_place;
    args.row_w = nullptr;     // must NOT be required or dereferenced by run_dn()
    args.hq = d_hq;
    args.out = d_out_got + kGuard;
    args.scratch = d_scratch;
    args.scratch_bytes = scratch_bytes;
    args.d_bytes = d_bytes;
    args.down_off = down_off;
    args.n_cached = n_cached;
    args.rc = rc;
    args.acc_rows = acc_rows;
    args.n_embd = n_embd;
    args.n_ff = n_ff;
    args.d_type = d_type;

    std::vector<float> h_ref(ref_elems), h_got1(total_got_elems), h_got2(total_got_elems);
    std::vector<tc::GroupDesc> g1(max_groups), g2(max_groups);
    CK(cudaMemcpy(h_ref.data(), d_out_ref, ref_elems * sizeof(float), cudaMemcpyDeviceToHost));

    // Run 1: poison scratch & valid rows (NaN); 128-row passes plan_groups=false to verify auto-replan.
    {
        ScopedAutotuneOverride at_off(0);
        CK(cudaMemcpyAsync(d_out_got, h_init.data(), total_got_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemsetAsync(d_scratch, 0xEE, scratch_bytes, stream));
        if (!tc::run_dn(args, stream, /*plan_groups=*/!expect_128)) {
            std::fprintf(stderr, "FAIL [dn_det:%s]: run_dn (pass 1) returned false\n", label);
            std::exit(1);
        }
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_got1.data(), d_out_got, total_got_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g1.data(), d_scratch, static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc),
                      cudaMemcpyDeviceToHost));
    }

    // Run 2: re-poison valid rows (NaN) & scratch; enable dn_strip tier to prove run_dn() ignores strip ordering
    // (never dereferences tok_ids == nullptr) and produces bitwise-identical plan + output.
    {
        ScopedActiveTierDefaults tier_on(make_sm89_24g_partial_settled_defaults(/*autotune=*/true));
        ScopedAutotuneOverride at_on(1);
        CK(cudaMemcpyAsync(d_out_got, h_init.data(), total_got_elems * sizeof(float), cudaMemcpyHostToDevice, stream));
        CK(cudaMemsetAsync(d_scratch, 0xEE, scratch_bytes, stream));
        if (!tc::run_dn(args, stream, /*plan_groups=*/true)) {
            std::fprintf(stderr, "FAIL [dn_det:%s]: run_dn (pass 2) returned false\n", label);
            std::exit(1);
        }
        CK(cudaStreamSynchronize(stream));
        CK(cudaMemcpy(h_got2.data(), d_out_got, total_got_elems * sizeof(float), cudaMemcpyDeviceToHost));
        CK(cudaMemcpy(g2.data(), d_scratch, static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc),
                      cudaMemcpyDeviceToHost));
    }

    if (std::memcmp(g1.data(), g2.data(), static_cast<size_t>(max_groups) * sizeof(tc::GroupDesc)) != 0) {
        std::fprintf(stderr, "FAIL [dn_det:%s]: GroupDesc changed under dn_strip tier (must stay plan_groups_k)\n", label);
        std::exit(1);
    }
    if (std::memcmp(h_got1.data(), h_got2.data(), total_got_elems * sizeof(float)) != 0) {
        std::fprintf(stderr, "FAIL [dn_det:%s]: 2x run_dn output not bitwise identical\n", label);
        std::exit(1);
    }

    for (size_t i = 0; i < kGuard; ++i) {
        if (std::memcmp(&h_got1[i], &kSentinel, sizeof(float)) != 0 ||
            std::memcmp(&h_got1[kGuard + out_elems + i], &kSentinel, sizeof(float)) != 0) {
            std::fprintf(stderr, "FAIL [dn_det:%s]: guard sentinel corrupted at %zu\n", label, i);
            std::exit(1);
        }
    }

    std::vector<float> ref_valid, got_valid;
    ref_valid.reserve(static_cast<size_t>(rc) * static_cast<size_t>(n_embd));
    got_valid.reserve(static_cast<size_t>(rc) * static_cast<size_t>(n_embd));
    for (int r = 0; r < acc_rows; ++r) {
        const size_t roff = static_cast<size_t>(r) * static_cast<size_t>(n_embd);
        if (!row_written[r]) {
            for (int c = 0; c < n_embd; ++c) {
                if (std::memcmp(&h_got1[kGuard + roff + c], &kSentinel, sizeof(float)) != 0) {
                    std::fprintf(stderr, "FAIL [dn_det:%s]: gap/OOB row %d col %d corrupted\n", label, r, c);
                    std::exit(1);
                }
            }
            continue;
        }
        ref_valid.insert(ref_valid.end(), h_ref.begin() + static_cast<ptrdiff_t>(roff),
                         h_ref.begin() + static_cast<ptrdiff_t>(roff + n_embd));
        got_valid.insert(got_valid.end(), h_got1.begin() + static_cast<ptrdiff_t>(kGuard + roff),
                         h_got1.begin() + static_cast<ptrdiff_t>(kGuard + roff + n_embd));
    }

    const Fp32Stats st = compare_fp32(ref_valid.data(), got_valid.data(), ref_valid.size());
    if (st.nan_cnt != 0 || !(st.cos >= 0.99999) || !(st.rel_l2 < 1e-5)) {
        std::fprintf(stderr, "FAIL [dn_det:%s]: type=%s tile=%d cos=%.8f rel_l2=%.3e max_abs=%.3e nan=%d\n",
                     label, type_name(d_type), expect_128 ? 128 : 64, st.cos, st.rel_l2, st.max_abs, st.nan_cnt);
        std::exit(1);
    }

    tc::set_override(-1);
    std::printf("[PASS] dn_det:%-20s (%s tile=%3d n_embd=%d n_ff=%d rc=%d) cos=%.7f rel_l2=%.2e 2x=bitwise\n",
                label, type_name(d_type), expect_128 ? 128 : 64, n_embd, n_ff, rc, st.cos, st.rel_l2);

    CK(cudaStreamDestroy(stream));
    CK(cudaFree(d_out_got));
    CK(cudaFree(d_out_ref));
    CK(cudaFree(d_scratch));
    CK(cudaFree(d_hq));
    CK(cudaFree(d_ref_place));
    CK(cudaFree(d_place));
    CK(cudaFree(d_bounds));
    CK(cudaFree(d_slot_at));
    CK(cudaFree(d_slots));
}

void test_cuda_graph_replay() {
    const std::vector<int> cn_64 = {0, 1, 7, 16, 32, 63, 64, 65, 31, 0};          // avg < 64 -> 64-tile
    const std::vector<int> cn_128 = {0, 129, 257, 65, 128, 1, 195, 256};          // avg > 64 -> 128-tile
    const std::vector<int> cn_128_strip = {512, 512, 512, 512, 512, 512, 512, 512};  // 4096 rows -> spans 2 strips
    test_cuda_graph_replay_case(kTypeQ4K, kTypeQ4K, cn_64, false, "q4k_q4k_tile64");
    test_cuda_graph_replay_case(kTypeQ4K, kTypeQ4K, cn_128, true, "q4k_q4k_tile128");
    test_cuda_graph_replay_case(kTypeQ4K, kTypeQ5K, cn_64, false, "q4k_q5k_tile64");
    test_cuda_graph_replay_case(kTypeQ4K, kTypeQ5K, cn_128, true, "q4k_q5k_tile128");
    test_cuda_graph_replay_case(kTypeQ4K, kTypeQ6K, cn_64, false, "q4k_q6k_tile64");
    test_cuda_graph_replay_case(kTypeQ4K, kTypeQ6K, cn_128, true, "q4k_q6k_tile128");
    test_cuda_graph_replay_case(kTypeQ5K, kTypeQ4K, cn_64, false, "q5k_q4k_tile64");
    test_cuda_graph_replay_case(kTypeQ5K, kTypeQ4K, cn_128, true, "q5k_q4k_tile128");
    test_cuda_graph_replay_case(kTypeQ5K, kTypeQ5K, cn_64, false, "q5k_q5k_tile64");
    test_cuda_graph_replay_case(kTypeQ5K, kTypeQ5K, cn_128, true, "q5k_q5k_tile128");
    test_cuda_graph_replay_case(kTypeQ5K, kTypeQ6K, cn_64, false, "q5k_q6k_tile64");
    test_cuda_graph_replay_case(kTypeQ5K, kTypeQ6K, cn_128, true, "q5k_q6k_tile128");
    test_cuda_graph_replay_case(kTypeIq4xs, kTypeQ4K, cn_64, false, "iq4xs_q4k_tile64");
    test_cuda_graph_replay_case(kTypeIq4xs, kTypeQ4K, cn_128, true, "iq4xs_q4k_tile128");
    test_cuda_graph_replay_case(kTypeQ4K, kTypeIq4xs, cn_64, false, "q4k_iq4xs_tile64");
    test_cuda_graph_replay_case(kTypeQ4K, kTypeIq4xs, cn_128, true, "q4k_iq4xs_tile128");
    test_cuda_graph_replay_case(kTypeIq4xs, kTypeIq4xs, cn_64, false, "iq4xs_iq4xs_tile64");
    test_cuda_graph_replay_case(kTypeIq4xs, kTypeIq4xs, cn_128, true, "iq4xs_iq4xs_tile128");
    {
        ScopedActiveTierDefaults tier_on(make_sm89_24g_partial_settled_defaults(/*autotune=*/true));
        ScopedAutotuneOverride at_on(1);
        test_cuda_graph_replay_case(kTypeQ4K, kTypeQ6K, cn_128_strip, true, "q4k_q6k_strip_t128");
        test_cuda_graph_replay_case(kTypeQ5K, kTypeQ5K, cn_128_strip, true, "q5k_q5k_strip_t128");
        test_cuda_graph_replay_case(kTypeIq4xs, kTypeIq4xs, cn_128_strip, true, "iq4xs_iq4xs_strip_t128");
    }
}

void bench_qwen4_ext_kernels() {
    constexpr int n_embd = 2048;
    constexpr int n_ff = 512;
    constexpr int n_cached = 16;
    constexpr int kWarmup = 5;
    constexpr int kIters = 20;

    auto run_pair = [](int gu_type, int d_type, int rows_per_exp, const char* tag) {
        const int rc = n_cached * rows_per_exp;
        const int acc_rows = std::max(256, rows_per_exp * 2);
        const int64_t q_rows = acc_rows;
        std::vector<int32_t> bounds(n_cached + 1, 0);
        for (int g = 0; g < n_cached; ++g) bounds[g + 1] = bounds[g] + rows_per_exp;

        const size_t gu_blk = gu_blk_bytes(gu_type);
        const size_t dn_blk = dn_blk_bytes(d_type);
        const size_t gu_bytes = static_cast<size_t>(n_ff) * static_cast<size_t>(n_embd / 256) * gu_blk;
        const size_t d_bytes = static_cast<size_t>(n_embd) * static_cast<size_t>(n_ff / 256) * dn_blk;
        const size_t slot_stride = ((2u * gu_bytes + d_bytes) + 15u) & ~size_t(15u);

        std::mt19937 rng(20270101u + static_cast<uint32_t>(rows_per_exp) + static_cast<uint32_t>(gu_type * 97 + d_type * 13));
        std::vector<int64_t> slot_at(n_cached);
        for (int g = 0; g < n_cached; ++g) slot_at[g] = static_cast<int64_t>(g) * static_cast<int64_t>(slot_stride);
        std::vector<uint8_t> h_slots(static_cast<size_t>(n_cached) * slot_stride, 0);
        for (int g = 0; g < n_cached; ++g) {
            uint8_t* const base = h_slots.data() + static_cast<size_t>(slot_at[g]);
            fill_gu_type(gu_type, base, (2u * gu_bytes) / gu_blk, rng);
            fill_dn_type(d_type, base + 2u * gu_bytes, d_bytes / dn_blk, rng);
        }

        std::vector<uint8_t> h_xq;
        fill_xq(h_xq, q_rows, n_embd, rng);
        std::uniform_int_distribution<int32_t> td(0, acc_rows - 1);
        std::uniform_real_distribution<float> wd(-1.0f, 1.0f);
        std::vector<int32_t> tok_ids(rc), place_ids(rc);
        std::vector<float> row_w(rc);
        std::iota(place_ids.begin(), place_ids.end(), 0);
        for (int i = 0; i < rc; ++i) {
            tok_ids[i] = td(rng);
            row_w[i] = wd(rng);
        }

        std::vector<std::vector<int>> tok_rows(acc_rows);
        for (int i = 0; i < rc; ++i) tok_rows[tok_ids[i]].push_back(i);
        std::vector<int32_t> csr_tok_ids, csr_tok_off, csr_row_idx;
        std::vector<float> csr_row_w;
        int off = 0;
        for (int t = 0; t < acc_rows; ++t) {
            if (tok_rows[t].empty()) continue;
            csr_tok_ids.push_back(t);
            csr_tok_off.push_back(off);
            for (int r : tok_rows[t]) {
                csr_row_idx.push_back(r);
                csr_row_w.push_back(row_w[r]);
                ++off;
            }
        }
        csr_tok_off.push_back(off);

        const size_t hq_bytes = static_cast<size_t>(rc) * (static_cast<size_t>(n_ff) + static_cast<size_t>(n_ff / 32) * 8u);
        const size_t gu_tmp_bytes = static_cast<size_t>(rc) * static_cast<size_t>(2 * n_ff) * sizeof(float);
        const size_t dx_bytes = static_cast<size_t>(rc) * static_cast<size_t>(n_embd) * sizeof(float);
        const size_t out_bytes = static_cast<size_t>(acc_rows) * static_cast<size_t>(n_embd) * sizeof(float);
        const size_t scratch_bytes = std::max(gu_tmp_bytes, tc::required_scratch_bytes(n_cached, rc));

        uint8_t *d_slots = nullptr, *d_xq = nullptr, *d_hq = nullptr;
        int64_t* d_slot_at = nullptr;
        int32_t *d_bounds = nullptr, *d_tok = nullptr, *d_place = nullptr;
        int32_t *d_csr_tids = nullptr, *d_csr_toff = nullptr, *d_csr_ridx = nullptr;
        float *d_row_w = nullptr, *d_csr_rw = nullptr, *d_gu = nullptr, *d_dx = nullptr, *d_out = nullptr;

        CK(cudaMalloc(&d_slots, h_slots.size()));
        CK(cudaMalloc(&d_slot_at, slot_at.size() * sizeof(int64_t)));
        CK(cudaMalloc(&d_bounds, bounds.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_tok, tok_ids.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_place, place_ids.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_row_w, row_w.size() * sizeof(float)));
        CK(cudaMalloc(&d_csr_tids, std::max<size_t>(1, csr_tok_ids.size()) * sizeof(int32_t)));
        CK(cudaMalloc(&d_csr_toff, csr_tok_off.size() * sizeof(int32_t)));
        CK(cudaMalloc(&d_csr_ridx, std::max<size_t>(1, csr_row_idx.size()) * sizeof(int32_t)));
        CK(cudaMalloc(&d_csr_rw, std::max<size_t>(1, csr_row_w.size()) * sizeof(float)));
        CK(cudaMalloc(&d_xq, h_xq.size()));
        CK(cudaMalloc(&d_hq, hq_bytes));
        CK(cudaMalloc(&d_gu, scratch_bytes));
        CK(cudaMalloc(&d_dx, dx_bytes));
        CK(cudaMalloc(&d_out, out_bytes));

        CK(cudaMemcpy(d_slots, h_slots.data(), h_slots.size(), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_slot_at, slot_at.data(), slot_at.size() * sizeof(int64_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_bounds, bounds.data(), bounds.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tok, tok_ids.data(), tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_place, place_ids.data(), place_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_row_w, row_w.data(), row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        if (!csr_tok_ids.empty()) {
            CK(cudaMemcpy(d_csr_tids, csr_tok_ids.data(), csr_tok_ids.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_csr_ridx, csr_row_idx.data(), csr_row_idx.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
            CK(cudaMemcpy(d_csr_rw, csr_row_w.data(), csr_row_w.size() * sizeof(float), cudaMemcpyHostToDevice));
        }
        CK(cudaMemcpy(d_csr_toff, csr_tok_off.data(), csr_tok_off.size() * sizeof(int32_t), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_xq, h_xq.data(), h_xq.size(), cudaMemcpyHostToDevice));
        CK(cudaMemset(d_out, 0, out_bytes));

        cudaStream_t stream = nullptr;
        cudaEvent_t ev0 = nullptr, ev1 = nullptr;
        CK(cudaStreamCreate(&stream));
        CK(cudaEventCreate(&ev0));
        CK(cudaEventCreate(&ev1));

        tc::set_override(1);
        tc::Args args{};
        args.slot0 = d_slots;
        args.slot_at = d_slot_at;
        args.bounds = d_bounds;
        args.tok_ids = d_tok;
        args.row_w = d_row_w;
        args.xq = d_xq;
        args.hq = d_hq;
        args.out = d_out;
        args.scratch = d_gu;
        args.scratch_bytes = scratch_bytes;
        args.gu_bytes = gu_bytes;
        args.d_bytes = d_bytes;
        args.down_off = 2u * gu_bytes;
        args.n_cached = n_cached;
        args.rc = rc;
        args.q_rows = q_rows;
        args.acc_rows = acc_rows;
        args.n_embd = n_embd;
        args.n_ff = n_ff;
        args.gu_type = gu_type;
        args.u_type = gu_type;
        args.d_type = d_type;
        args.clamp_limit = 7.0f;

        auto time_us = [&](auto&& fn) -> float {
            for (int i = 0; i < kWarmup; ++i) fn();
            CK(cudaEventRecord(ev0, stream));
            for (int i = 0; i < kIters; ++i) fn();
            CK(cudaEventRecord(ev1, stream));
            CK(cudaEventSynchronize(ev1));
            float ms = 0.0f;
            CK(cudaEventElapsedTime(&ms, ev0, ev1));
            return (ms * 1000.0f) / static_cast<float>(kIters);
        };

        const float gu_ref_us = time_us([&]() {
            run_ref_grouped(gu_type, d_slots, d_slot_at, bounds, d_bounds, d_tok, nullptr,
                            d_xq, q_rows, d_gu, 2 * n_ff, n_embd, slot_stride, stream);
            p::swiglu_clamp_i8_rows(d_gu, d_hq, n_ff, rc, 7.0f, stream, nullptr);
        });
        const float gu_tc_us = time_us([&]() {
            if (!tc::run_gu(args, stream, true)) {
                std::fprintf(stderr, "FAIL [bench:%s]: run_gu returned false\n", tag);
                std::exit(1);
            }
        });

        const float dn_ref_us = time_us([&]() {
            run_ref_grouped(d_type, d_slots + 2u * gu_bytes, d_slot_at, bounds, d_bounds, nullptr, d_place,
                            d_hq, rc, d_dx, n_embd, n_ff, slot_stride, stream);
            p::moe_gather_add(d_dx, d_csr_tids, d_csr_toff, d_csr_ridx, d_csr_rw, d_out,
                              n_embd, static_cast<int>(csr_tok_ids.size()), rc, acc_rows, stream);
        });
        const float dn_tc_us = time_us([&]() {
            if (!tc::run_dn_scatter(args, stream, true)) {
                std::fprintf(stderr, "FAIL [bench:%s]: run_dn_scatter returned false\n", tag);
                std::exit(1);
            }
        });

        std::printf("[BENCH] %-7s (e=%d r/e=%3d rc=%4d) GU %-6s: ref=%6.1f us tc=%6.1f us (%.2fx) | "
                    "DN %-6s: ref=%6.1f us tc=%6.1f us (%.2fx)\n",
                    tag, n_cached, rows_per_exp, rc, type_name(gu_type),
                    static_cast<double>(gu_ref_us), static_cast<double>(gu_tc_us),
                    static_cast<double>(gu_ref_us / std::max(gu_tc_us, 1e-3f)), type_name(d_type),
                    static_cast<double>(dn_ref_us), static_cast<double>(dn_tc_us),
                    static_cast<double>(dn_ref_us / std::max(dn_tc_us, 1e-3f)));

        tc::set_override(-1);
        CK(cudaEventDestroy(ev1));
        CK(cudaEventDestroy(ev0));
        CK(cudaStreamDestroy(stream));
        CK(cudaFree(d_out));
        CK(cudaFree(d_dx));
        CK(cudaFree(d_gu));
        CK(cudaFree(d_hq));
        CK(cudaFree(d_xq));
        CK(cudaFree(d_csr_rw));
        CK(cudaFree(d_csr_ridx));
        CK(cudaFree(d_csr_toff));
        CK(cudaFree(d_csr_tids));
        CK(cudaFree(d_row_w));
        CK(cudaFree(d_place));
        CK(cudaFree(d_tok));
        CK(cudaFree(d_bounds));
        CK(cudaFree(d_slot_at));
        CK(cudaFree(d_slots));
    };

    run_pair(kTypeQ4K, kTypeQ4K, 32, "tile64");
    run_pair(kTypeQ4K, kTypeQ4K, 128, "tile128");
    run_pair(kTypeQ5K, kTypeQ5K, 32, "tile64");
    run_pair(kTypeQ5K, kTypeQ5K, 128, "tile128");
    run_pair(kTypeIq4xs, kTypeIq4xs, 32, "tile64");
    run_pair(kTypeIq4xs, kTypeIq4xs, 128, "tile128");
}

}  // namespace

int main(int argc, char** argv) {
    bool run_bench = true;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--no-bench") == 0) run_bench = false;
    }
    int dev_count = 0;
    if (cudaGetDeviceCount(&dev_count) != cudaSuccess || dev_count <= 0) {
        std::printf("SKIP: no CUDA GPU\n");
        return 77;
    }
    if (!tc::device_supported()) {
        std::printf("SKIP: CUDA device < SM80\n");
        return 77;
    }

    cudaDeviceProp prop{};
    CK(cudaGetDeviceProperties(&prop, 0));
    std::printf("Device: %s (SM %d%d, %d SMs)\n", prop.name, prop.major, prop.minor, prop.multiProcessorCount);

    test_enabled_precedence();
    test_negative_guards();

    // Q4_K, Q5_K & IQ4_XS GU 0-ULP parity suite (double-buffered 64-row)
    const std::vector<int> cn_gu = {0, 1, 7, 8, 16, 31, 32, 0, 33, 63, 64, 65, 127, 128, 195, 0};
    const std::vector<int> cn_dn64 = {0, 1, 7, 8, 16, 31, 32, 0, 33, 63, 64, 65, 127, 128, 195, 0};
    const std::vector<int> cn_dn128 = {0, 1, 7, 32, 33, 64, 65, 127, 128, 129, 195, 255, 256, 257, 0};
    std::vector<int> cn_260(260, 0);
    cn_260[0] = 1;
    cn_260[127] = 65;
    cn_260[255] = 7;
    cn_260[256] = 1;
    cn_260[257] = 64;
    cn_260[259] = 33;
    std::vector<int> cn_260_t128(260, 65);
    cn_260_t128[0] = 0;
    cn_260_t128[1] = 1;
    cn_260_t128[127] = 129;
    cn_260_t128[254] = 257;
    cn_260_t128[255] = 0;
    cn_260_t128[256] = 1;
    cn_260_t128[257] = 128;
    cn_260_t128[258] = 0;
    cn_260_t128[259] = 257;
    for (int gt : {kTypeQ4K, kTypeQ5K, kTypeIq4xs}) {
        test_parity_gu(gt, 2048, 512, 7.0f, cn_gu, "qwen4_lim7");
        test_parity_gu(gt, 2048, 512, std::numeric_limits<float>::infinity(), cn_gu, "qwen4_inf");
        test_parity_gu(gt, 512, 256, 7.0f, cn_gu, "generic_512x256",
                       /*check_fp64_ref=*/(gt == kTypeQ5K || gt == kTypeIq4xs));
        if (gt == kTypeIq4xs) {
            // Odd n_sb = 3 (768/256): exercises rb_mod16 == 8 alignment across rows and super-blocks!
            test_parity_gu(gt, 768, 256, 7.0f, cn_gu, "odd_nsb_768x256", /*check_fp64_ref=*/true);
        }
        test_parity_gu(gt, 256, 768, 7.0f, cn_gu, "generic_256x768");
        test_parity_gu(gt, 512, 256, 7.0f, cn_260, "multi_iter_260");
    }

    // Q4_K, Q5_K, Q6_K & IQ4_XS Down scatter parity suite (both 64-tile & 128-tile, N_SB_FIXED=2 & generic N_SB_FIXED=0)
    for (int dt : {kTypeQ4K, kTypeQ5K, kTypeQ6K, kTypeIq4xs}) {
        test_parity_dn_scatter(dt, 2048, 512, cn_dn64, false, false, "qwen4_t64");
        test_parity_dn_scatter(dt, 2048, 512, cn_dn128, false, true, "qwen4_t128");
        test_parity_dn_scatter(dt, 512, 256, cn_dn64, false, false, "generic_512x256_t64",
                               /*check_fp64_ref=*/(dt == kTypeQ4K || dt == kTypeIq4xs));
        test_parity_dn_scatter(dt, 512, 256, cn_dn128, false, true, "generic_512x256_t128",
                               /*check_fp64_ref=*/(dt == kTypeQ4K || dt == kTypeIq4xs));
        test_parity_dn_scatter(dt, 256, 768, cn_dn64, false, false, "generic_256x768_t64",
                               /*check_fp64_ref=*/(dt == kTypeIq4xs));
        test_parity_dn_scatter(dt, 256, 768, cn_dn128, false, true, "generic_256x768_t128",
                               /*check_fp64_ref=*/(dt == kTypeIq4xs));
        test_parity_dn_scatter(dt, 256, 256, cn_260_t128, false, true, "multi_iter_260_t128");
        test_parity_dn_scatter(dt, 2048, 512, {0, 3, 17, 64, 65, 9, 128, 0}, true, false, "staged_t64");
        test_parity_dn_scatter(dt, 2048, 512, {0, 129, 257, 64, 128, 0}, true, true, "staged_t128");
        test_gu_then_dn_scatter_e2e(kTypeQ4K, dt, 2048, 512, 7.0f, cn_dn64, false, "q4k_qwen4_t64");
        test_gu_then_dn_scatter_e2e(kTypeQ4K, dt, 2048, 512, 7.0f, cn_dn128, true, "q4k_qwen4_t128");
        test_gu_then_dn_scatter_e2e(kTypeQ5K, dt, 2048, 512, 7.0f, cn_dn64, false, "q5k_qwen4_t64");
        test_gu_then_dn_scatter_e2e(kTypeQ5K, dt, 2048, 512, 7.0f, cn_dn128, true, "q5k_qwen4_t128");
        test_gu_then_dn_scatter_e2e(kTypeIq4xs, dt, 2048, 512, 7.0f, cn_dn64, false, "iq4xs_qwen4_t64");
        test_gu_then_dn_scatter_e2e(kTypeIq4xs, dt, 2048, 512, 7.0f, cn_dn128, true, "iq4xs_qwen4_t128");
    }

    // Q4_K, Q5_K, Q6_K & IQ4_XS deterministic down (place_ids store, zero atomicAdd, NaN poison, 2x bitwise)
    for (int dt : {kTypeQ4K, kTypeQ5K, kTypeQ6K, kTypeIq4xs}) {
        test_parity_dn_det(dt, 2048, 512, cn_dn64, false, "qwen4_t64");
        test_parity_dn_det(dt, 2048, 512, cn_dn128, true, "qwen4_t128");
        test_parity_dn_det(dt, 512, 256, cn_dn64, false, "generic_512x256_t64");
        test_parity_dn_det(dt, 512, 256, cn_dn128, true, "generic_512x256_t128");
        test_parity_dn_det(dt, 256, 768, cn_dn128, true, "generic_256x768_t128");
        test_gu_then_dn_det_reuse_64(kTypeQ4K, dt, cn_dn64, "q4k_reuse_t64");
        test_gu_then_dn_det_reuse_64(kTypeQ5K, dt, cn_dn64, "q5k_reuse_t64");
        test_gu_then_dn_det_reuse_64(kTypeIq4xs, dt, cn_dn64, "iq4xs_reuse_t64");
    }

    test_dn_strip_order_bijection_and_parity();
    test_dn_strip_order_tier_matrix();
    test_cuda_graph_replay();
    if (run_bench) bench_qwen4_ext_kernels();
    tc::set_override(-1);

    std::printf("ALL PASS\n");
    return 0;
}
