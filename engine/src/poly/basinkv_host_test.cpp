// src/poly/basinkv_host_test.cpp - Host-only unit tests for BasinKV config, partitioning,
// footprint estimation, and deterministic WHT sign generation (runs without GPU).
#include "basinkv.hpp"

#include <cmath>
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace strata::poly;

namespace {

int g_failures = 0;

void expect_true(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failures;
    }
}

template <class Fn>
void expect_throws(Fn&& fn, const char* msg) {
    try {
        fn();
        std::fprintf(stderr, "FAIL (did not throw): %s\n", msg);
        ++g_failures;
    } catch (const std::exception&) {
    }
}

void test_partition_window() {
    int32_t sink = 0, sparse = 0, local = 0;

    basinkv_partition_window(2048, 16, sink, sparse, local);
    expect_true(sink == 4 && sparse == 112 && local == 12, "2048/16 -> 4 + 112 + 12 = 128");
    expect_true((sink + sparse + local) * 16 == 2048, "2048 sum");

    basinkv_partition_window(4096, 16, sink, sparse, local);
    expect_true(sink == 4 && sparse == 240 && local == 12, "4096/16 -> 4 + 240 + 12 = 256");

    basinkv_partition_window(256, 16, sink, sparse, local);
    expect_true(sink >= 1 && sparse >= 1 && local >= 2, "256/16 compact window valid");
    expect_true((sink + sparse + local) * 16 == 256, "256 sum");

    expect_throws([&] { basinkv_partition_window(0, 16, sink, sparse, local); }, "resident=0 throws");
    expect_throws([&] { basinkv_partition_window(128, 16, sink, sparse, local); }, "resident=128 throws");
    expect_throws([&] { basinkv_partition_window(300, 16, sink, sparse, local); }, "non-multiple of 256 throws");
}

void test_parsers() {
    expect_true(basinkv_parse_index_mode("quest") == BasinIndexMode::kQuestInt8, "parse quest");
    expect_true(basinkv_parse_index_mode("quest_int8") == BasinIndexMode::kQuestInt8, "parse quest_int8");
    expect_true(basinkv_parse_index_mode("sphere") == BasinIndexMode::kSphereInt4, "parse sphere");
    expect_true(basinkv_parse_index_mode("sphere_int4") == BasinIndexMode::kSphereInt4, "parse sphere_int4");
    expect_throws([] { (void) basinkv_parse_index_mode("bogus"); }, "unknown index throws");

    expect_true(basinkv_parse_host_quant("int8") == BasinHostQuant::kInt8, "parse int8");
    expect_true(basinkv_parse_host_quant("wht_int4") == BasinHostQuant::kWhtInt4, "parse wht_int4");
    expect_true(basinkv_parse_host_quant("wht4") == BasinHostQuant::kWhtInt4, "parse wht4");
    expect_throws([] { (void) basinkv_parse_host_quant("fp4"); }, "unknown quant throws");

    expect_true(std::string(basinkv_index_mode_name(BasinIndexMode::kQuestInt8)) == "quest", "quest name");
    expect_true(std::string(basinkv_index_mode_name(BasinIndexMode::kSphereInt4)) == "sphere", "sphere name");
    expect_true(std::string(basinkv_host_quant_name(BasinHostQuant::kInt8)) == "int8", "int8 name");
    expect_true(std::string(basinkv_host_quant_name(BasinHostQuant::kWhtInt4)) == "wht_int4", "wht_int4 name");
}

void test_validate_and_alpha() {
    BasinKvConfig cfg;
    cfg.n_layers = 11;
    cfg.n_head_q = 16;
    cfg.n_head_kv = 2;
    cfg.head_dim = 256;
    cfg.rope_dim = 64;
    cfg.max_seq_len = 131072;
    basinkv_validate_config(cfg);
    expect_true(std::fabs(cfg.effective_alpha() - 0.25f) < 1e-6f, "auto alpha for D=256 is 0.25");
    expect_true(cfg.effective_rope_dim() == 64, "effective_rope_dim=64");
    expect_true(cfg.resident_tokens() == 2048, "default resident_tokens=2048");
    expect_true(cfg.max_blocks() == 8192, "131072/16 = 8192 blocks");

    BasinKvConfig c128 = cfg;
    c128.head_dim = 128;
    c128.rope_dim = -1;
    basinkv_validate_config(c128);
    expect_true(std::fabs(c128.effective_alpha() - 1.0f) < 1e-6f, "auto alpha for D=128 is 1.0");
    expect_true(c128.effective_rope_dim() == 128, "default rope_dim=head_dim");

    BasinKvConfig bad = cfg;
    bad.n_head_q = 15;
    expect_throws([&] { basinkv_validate_config(bad); }, "n_head_q not divisible by n_head_kv throws");

    bad = cfg;
    bad.head_dim = 96;
    bad.index_mode = BasinIndexMode::kSphereInt4;
    expect_throws([&] { basinkv_validate_config(bad); }, "unsupported WHT head_dim throws");

    bad = cfg;
    bad.transfer_cap = 65;
    expect_throws([&] { basinkv_validate_config(bad); }, "transfer_cap > 64 throws");

    bad = cfg;
    bad.quest_alpha = 1.5f;
    expect_throws([&] { basinkv_validate_config(bad); }, "quest_alpha > 1 throws");

    bad = cfg;
    bad.sphere_beta = -0.1f;
    expect_throws([&] { basinkv_validate_config(bad); }, "sphere_beta < 0 throws");

    expect_true(basinkv_wht_dim_supported(64) && basinkv_wht_dim_supported(128) &&
                    basinkv_wht_dim_supported(192) && basinkv_wht_dim_supported(256) &&
                    basinkv_wht_dim_supported(320) && basinkv_wht_dim_supported(512),
                "all WHT dims supported");
    expect_true(!basinkv_wht_dim_supported(96) && !basinkv_wht_dim_supported(1024), "non-WHT dims rejected");
}

void test_footprint() {
    BasinKvConfig q_cfg;
    q_cfg.n_layers = 10;
    q_cfg.n_head_q = 16;
    q_cfg.n_head_kv = 2;
    q_cfg.head_dim = 256;
    q_cfg.max_seq_len = 131072;
    q_cfg.index_mode = BasinIndexMode::kQuestInt8;
    q_cfg.host_quant = BasinHostQuant::kInt8;

    BasinKvConfig s_cfg = q_cfg;
    s_cfg.index_mode = BasinIndexMode::kSphereInt4;
    s_cfg.host_quant = BasinHostQuant::kWhtInt4;

    const BasinKvFootprint qfp = basinkv_estimate_footprint(q_cfg);
    const BasinKvFootprint sfp = basinkv_estimate_footprint(s_cfg);

    // Hot KV: 10 layers * 2 (K+V) * 2048 tok * 2 heads * 256 dim * 2 B = 40 MiB exact
    expect_true(qfp.gpu_hot_kv_bytes == 40ULL * 1024ULL * 1024ULL, "Qwen3.6 10-layer hot slab is 40 MiB");
    expect_true(sfp.gpu_hot_kv_bytes == qfp.gpu_hot_kv_bytes, "hot slab unchanged by index/host quant");

    // SphereIndex INT4 is ~3.82x smaller than Quest INT8
    const double idx_ratio = double(qfp.gpu_index_bytes) / double(sfp.gpu_index_bytes);
    expect_true(idx_ratio > 3.7 && idx_ratio < 3.9, "SphereIndex ~3.8x smaller than Quest");

    // WHT-INT4 host KV is ~1.97x smaller than INT8 host KV
    const double host_ratio = double(qfp.host_pinned_bytes) / double(sfp.host_pinned_bytes);
    expect_true(host_ratio > 1.94 && host_ratio < 2.00, "WHT-INT4 host ~1.97x smaller than INT8");

    // Total GPU VRAM for 10 layers at 128K is tiny (< 140 MiB Quest, < 70 MiB Sphere)
    expect_true(qfp.gpu_total_bytes < 140ULL * 1024ULL * 1024ULL, "Quest GPU total < 140 MiB at 128K");
    expect_true(sfp.gpu_total_bytes < 70ULL * 1024ULL * 1024ULL, "Sphere GPU total < 70 MiB at 128K");

    // external_scores adds exact L * H_kv * max_blocks * sizeof(float) to gpu_meta_bytes
    BasinKvConfig ext_cfg = q_cfg;
    ext_cfg.external_scores = true;
    const BasinKvFootprint efp = basinkv_estimate_footprint(ext_cfg);
    const size_t ext_delta = static_cast<size_t>(ext_cfg.n_layers) * static_cast<size_t>(ext_cfg.n_head_kv) *
                             static_cast<size_t>(ext_cfg.max_blocks()) * sizeof(float);
    expect_true(efp.gpu_meta_bytes == qfp.gpu_meta_bytes + ext_delta,
                "external_scores adds exact per-layer score plane bytes to meta footprint");
    expect_true(efp.gpu_hot_kv_bytes == qfp.gpu_hot_kv_bytes && efp.gpu_index_bytes == qfp.gpu_index_bytes,
                "external_scores leaves hot KV and index footprints unchanged");
}

void test_wht_signs() {
    std::vector<float> a, b;
    basinkv_generate_wht_signs(256, 2026ULL, a);
    basinkv_generate_wht_signs(256, 2026ULL, b);
    expect_true(a.size() == 256 && a == b, "WHT signs deterministic");
    int pos = 0, neg = 0;
    for (float v : a) {
        expect_true(v == 1.0f || v == -1.0f, "WHT sign is +/-1");
        if (v > 0.f) ++pos;
        else ++neg;
    }
    expect_true(pos > 90 && neg > 90, "WHT signs roughly balanced");
}

uint16_t f32_to_f16_bits(float x) noexcept {
    uint32_t u = 0;
    std::memcpy(&u, &x, sizeof(u));
    const uint32_t sign = (u >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((u >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = u & 0x007FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant |= 0x00800000u;
        const int shift = 14 - exp;
        const uint32_t half_m = (mant >> shift) + ((mant >> (shift - 1)) & 1u);
        return static_cast<uint16_t>(sign | half_m);
    }
    if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
    return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | ((mant + 0x00001000u) >> 13));
}

void fwht_f64_ref(double* v, int32_t n) {
    for (int32_t len = 1; len < n; len <<= 1) {
        for (int32_t i = 0; i < n; i += (len << 1)) {
            for (int32_t j = 0; j < len; ++j) {
                const double a = v[i + j];
                const double b = v[i + j + len];
                v[i + j] = a + b;
                v[i + j + len] = a - b;
            }
        }
    }
    const double inv = 1.0 / std::sqrt(static_cast<double>(n));
    for (int32_t i = 0; i < n; ++i) v[i] *= inv;
}

void test_packed_row_bytes() {
    expect_true(basinkv_packed_row_bytes(0, 128, BasinHostQuant::kInt8) == 0u, "H=0 -> 0 bytes");
    expect_true(basinkv_packed_row_bytes(2, 0, BasinHostQuant::kWhtInt4) == 0u, "D=0 -> 0 bytes");
    for (int32_t D : {64, 128, 192, 256, 320, 512}) {
        const int32_t H = 4;
        const size_t i8_b = basinkv_packed_row_bytes(H, D, BasinHostQuant::kInt8);
        const size_t w4_b = basinkv_packed_row_bytes(H, D, BasinHostQuant::kWhtInt4);
        expect_true(i8_b == static_cast<size_t>(2 * H) * (static_cast<size_t>(D) + sizeof(float)),
                    "packed_row_bytes INT8 exact formula");
        expect_true(w4_b == static_cast<size_t>(2 * H) * (static_cast<size_t>(D / 2) + sizeof(float)),
                    "packed_row_bytes WHT-INT4 exact formula");
    }
}

void test_cpu_quantize_helpers() {
    // 1) Zero vector (INT8 and WHT-INT4)
    {
        const int32_t D = 128;
        const size_t Du = static_cast<size_t>(D);
        std::vector<uint16_t> z(Du, 0u);
        std::vector<int8_t> qi8(Du, 99);
        float sc = -1.0f;
        basinkv_quantize_vec_f16_int8(z.data(), D, qi8.data(), &sc);
        expect_true(std::fabs(sc - 1e-7f) < 1e-12f, "INT8 zero vec scale == 1e-7");
        bool all_zero = true;
        for (int8_t q : qi8) if (q != 0) all_zero = false;
        expect_true(all_zero, "INT8 zero vec codes == 0");

        std::vector<float> signs;
        basinkv_generate_wht_signs(D, 2026ULL, signs);
        std::vector<uint8_t> qw4(Du / 2u, 0u);
        sc = -1.0f;
        basinkv_quantize_vec_f16_wht4(z.data(), signs.data(), D, qw4.data(), &sc);
        expect_true(std::fabs(sc - 1e-30f) < 1e-35f, "WHT4 zero vec scale == 1e-30");
        bool all_88 = true;
        for (uint8_t b : qw4) if (b != 0x88u) all_88 = false;
        expect_true(all_88, "WHT4 zero vec packed bytes == 0x88");
    }

    // 2) Normal + negative + subnormal values + single-NaN lane parity for INT8 across dims
    {
        std::mt19937 rng(202612);
        std::normal_distribution<float> nd(0.0f, 2.0f);
        for (int32_t D : {64, 128, 192, 256, 320, 512}) {
            const size_t Du = static_cast<size_t>(D);
            std::vector<float> orig(Du);
            std::vector<uint16_t> hbits(Du);
            for (size_t d = 0; d < Du; ++d) {
                orig[d] = (d == 0u) ? 0.0f : (d == 1u ? -1.5e-5f : nd(rng));
                hbits[d] = f32_to_f16_bits(orig[d]);
            }
            std::vector<int8_t> q(Du);
            float scale = 0.0f;
            basinkv_quantize_vec_f16_int8(hbits.data(), D, q.data(), &scale);
            expect_true(scale >= 1e-7f, "INT8 scale positive");
            float max_err = 0.0f;
            for (size_t d = 0; d < Du; ++d) {
                const float recon = static_cast<float>(q[d]) * scale;
                max_err = std::max(max_err, std::fabs(recon - orig[d]));
            }
            expect_true(max_err <= scale * 0.55f + 0.01f, "INT8 CPU quantize reconstruction accurate");
        }

        // Single NaN lane must be ignored by max reduction (matching GPU quantize_token_int8_warp)
        const int32_t D = 64;
        std::vector<uint16_t> hbits(static_cast<size_t>(D), 0u);
        hbits[0] = 0x7E00u; // quiet NaN in IEEE-754 binary16
        hbits[1] = f32_to_f16_bits(2.0f);
        hbits[2] = f32_to_f16_bits(-1.0f);
        std::vector<int8_t> q(static_cast<size_t>(D), 0);
        float scale = 0.0f;
        basinkv_quantize_vec_f16_int8(hbits.data(), D, q.data(), &scale);
        expect_true(std::isfinite(scale) && std::fabs(scale - (2.0f / 127.0f)) < 1e-6f,
                    "INT8 single NaN lane does not collapse scale");
        expect_true(q[1] == 127 && std::abs(static_cast<int>(q[2]) - (-64)) <= 1,
                    "INT8 finite lanes preserved alongside NaN lane");
    }

    // 3) WHT-INT4 normal values + block-diagonal (D=192, 320) vs full (D=64, 128, 256, 512)
    {
        std::mt19937 rng(314159);
        std::normal_distribution<float> nd(0.0f, 1.0f);
        for (int32_t D : {64, 128, 192, 256, 320, 512}) {
            const size_t Du = static_cast<size_t>(D);
            std::vector<float> signs;
            basinkv_generate_wht_signs(D, 2026ULL, signs);
            std::vector<float> orig(Du);
            std::vector<uint16_t> hbits(Du);
            for (size_t d = 0; d < Du; ++d) {
                orig[d] = nd(rng);
                hbits[d] = f32_to_f16_bits(orig[d]);
            }
            std::vector<uint8_t> packed(Du / 2u);
            float scale = 0.0f;
            basinkv_quantize_vec_f16_wht4(hbits.data(), signs.data(), D, packed.data(), &scale);
            expect_true(scale >= 1e-30f, "WHT4 scale positive");

            // Dequantize on CPU in FP64 using matching full or 64-block WHT
            std::vector<double> rec(Du);
            for (size_t p = 0; p < Du / 2u; ++p) {
                const uint8_t b = packed[p];
                rec[2u * p]      = static_cast<double>(static_cast<int>(b & 0xFu) - 8) * static_cast<double>(scale);
                rec[2u * p + 1u] = static_cast<double>(static_cast<int>((b >> 4) & 0xFu) - 8) * static_cast<double>(scale);
            }
            if (D == 64 || D == 128 || D == 256 || D == 512) {
                fwht_f64_ref(rec.data(), D);
            } else {
                for (int32_t off = 0; off < D; off += 64) fwht_f64_ref(rec.data() + off, 64);
            }
            double dot = 0.0, nr = 0.0, no = 0.0;
            for (size_t d = 0; d < Du; ++d) {
                const double r = rec[d] * static_cast<double>(signs[d]);
                dot += r * static_cast<double>(orig[d]);
                nr  += r * r;
                no  += static_cast<double>(orig[d]) * static_cast<double>(orig[d]);
            }
            const double cos_sim = dot / (std::sqrt(nr) * std::sqrt(no));
            expect_true(cos_sim > 0.96, "WHT4 CPU quantize cosine similarity > 0.96");
        }

        // Explicitly verify 64-element block-diagonal structure for D=192 and D=320 vs full D=256:
        // An impulse at index 0 stays inside [0..64) for D=192/320, and spreads across all 256 for D=256.
        for (int32_t D : {192, 256, 320}) {
            const size_t Du = static_cast<size_t>(D);
            std::vector<float> signs(Du, 1.0f);
            std::vector<uint16_t> imp(Du, 0u);
            imp[0] = f32_to_f16_bits(4.0f);
            std::vector<uint8_t> packed(Du / 2u, 0u);
            float scale = 0.0f;
            basinkv_quantize_vec_f16_wht4(imp.data(), signs.data(), D, packed.data(), &scale);
            bool tail_all_zero = true;
            for (size_t p = 32u; p < Du / 2u; ++p) {
                if (packed[p] != 0x88u) tail_all_zero = false;
            }
            if (D == 256) {
                expect_true(!tail_all_zero, "D=256 WHT4 uses full 256-point FWHT (impulse spreads past 64)");
            } else {
                expect_true(tail_all_zero, "D=192/320 WHT4 uses 64-element block-diagonal FWHT (no leakage past 64)");
            }
        }
    }
}

float f16_bits_to_f32_ref(uint16_t h) noexcept {
    const uint32_t sign = (static_cast<uint32_t>(h) & 0x8000u) << 16;
    const uint32_t exp  = (static_cast<uint32_t>(h) >> 10) & 0x1Fu;
    const uint32_t mant = static_cast<uint32_t>(h) & 0x03FFu;
    uint32_t u = 0;
    if (exp == 0u) {
        if (mant == 0u) {
            u = sign;
        } else {
            float v = std::ldexp(static_cast<float>(mant), -24);
            return sign ? -v : v;
        }
    } else if (exp == 31u) {
        u = sign | 0x7F800000u | (mant << 13);
    } else {
        u = sign | ((exp + 112u) << 23) | (mant << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &u, sizeof(out));
    return out;
}

void test_q8_hot_slab_host_helpers() {
    // 1) Parser & name helpers
    expect_true(basinkv_parse_hot_quant("fp16") == BasinHotQuant::kF16, "parse hot quant fp16");
    expect_true(basinkv_parse_hot_quant("f16") == BasinHotQuant::kF16, "parse hot quant f16");
    expect_true(basinkv_parse_hot_quant("q8_0") == BasinHotQuant::kQ8_0, "parse hot quant q8_0");
    expect_true(basinkv_parse_hot_quant("q8") == BasinHotQuant::kQ8_0, "parse hot quant q8");
    expect_true(std::string(basinkv_hot_quant_name(BasinHotQuant::kF16)) == "fp16", "hot quant name fp16");
    expect_true(std::string(basinkv_hot_quant_name(BasinHotQuant::kQ8_0)) == "q8_0", "hot quant name q8_0");
    expect_throws([] { (void) basinkv_parse_hot_quant("q4_0"); }, "unknown hot quant q4_0 throws");
    expect_throws([] { (void) basinkv_parse_hot_quant("int8"); }, "unknown hot quant int8 throws");
    expect_throws([] { (void) basinkv_parse_hot_quant(""); }, "empty hot quant throws");

    // 2) Validation & exact -46.875% (17/32) GPU hot-slab VRAM footprint drop
    BasinKvConfig f16_cfg;
    f16_cfg.n_layers = 10;
    f16_cfg.n_head_q = 16;
    f16_cfg.n_head_kv = 2;
    f16_cfg.head_dim = 256;
    f16_cfg.rope_dim = 64;
    f16_cfg.block_size = 16;
    f16_cfg.sink_blocks = 4;
    f16_cfg.sparse_blocks = 108;
    f16_cfg.local_blocks = 16;
    f16_cfg.max_seq_len = 65536;
    f16_cfg.index_mode = BasinIndexMode::kSphereInt4;
    f16_cfg.host_quant = BasinHostQuant::kWhtInt4;
    f16_cfg.hot_quant = BasinHotQuant::kF16;
    basinkv_validate_config(f16_cfg);

    BasinKvConfig q8_cfg = f16_cfg;
    q8_cfg.hot_quant = BasinHotQuant::kQ8_0;
    expect_true(q8_cfg.hot_is_q8(), "hot_is_q8() true for kQ8_0");
    expect_true(!f16_cfg.hot_is_q8(), "hot_is_q8() false for kF16");
    basinkv_validate_config(q8_cfg);

    const BasinKvFootprint f16_fp = basinkv_estimate_footprint(f16_cfg);
    const BasinKvFootprint q8_fp  = basinkv_estimate_footprint(q8_cfg);
    expect_true(q8_fp.gpu_hot_kv_bytes * 32ULL == f16_fp.gpu_hot_kv_bytes * 17ULL,
                "Q8_0 hot slab is exact 17/32 (-46.875%) of FP16 hot slab");
    expect_true(q8_fp.gpu_index_bytes == f16_fp.gpu_index_bytes,
                "Q8_0 hot slab preserves gpu_index_bytes");
    expect_true(q8_fp.gpu_meta_bytes == f16_fp.gpu_meta_bytes,
                "Q8_0 hot slab preserves gpu_meta_bytes");
    expect_true(q8_fp.host_pinned_bytes == f16_fp.host_pinned_bytes,
                "Q8_0 hot slab preserves host_pinned_bytes");

    // Non-multiple-of-32 head_dim must be rejected when hot_quant == kQ8_0
    BasinKvConfig bad_dim = q8_cfg;
    bad_dim.index_mode = BasinIndexMode::kQuestInt8;
    bad_dim.host_quant = BasinHostQuant::kInt8;
    bad_dim.head_dim = 48;
    bad_dim.rope_dim = 32;
    expect_throws([&] { basinkv_validate_config(bad_dim); }, "Q8_0 hot slab rejects head_dim % 32 != 0");

    // 3) CPU Q8_0 row quantize & dequantize roundtrip (zero, mixed, small/subnormal)
    for (int32_t D : {64, 128, 256}) {
        const int32_t n_rows = 5;
        const int32_t H = 2;
        const size_t n_elems = static_cast<size_t>(n_rows) * static_cast<size_t>(H) * static_cast<size_t>(D);
        const size_t n_groups = n_elems / 32u;

        // Zero rows -> zero codes, zero scales, zero dequant
        std::vector<uint16_t> z_f16(n_elems, 0u);
        std::vector<int8_t> z_codes(n_elems, 77);
        std::vector<uint16_t> z_scales(n_groups, 0x3C00u);
        std::vector<uint16_t> z_out(n_elems, 0x3C00u);
        basinkv_quantize_f16_rows_to_q8(z_f16.data(), n_rows, H, D, z_codes.data(), z_scales.data());
        bool z_ok = true;
        for (int8_t c : z_codes) if (c != 0) z_ok = false;
        for (uint16_t sc : z_scales) if (sc != 0u) z_ok = false;
        expect_true(z_ok, "Q8_0 row quantize of zeros produces zero codes and zero scales");
        basinkv_dequant_q8_rows_to_f16(z_codes.data(), z_scales.data(), n_rows, H, D, z_out.data());
        for (uint16_t h : z_out) if (h != 0u) z_ok = false;
        expect_true(z_ok, "Q8_0 row dequantize of zeros produces exact zero F16");

        // Random + negative + tiny values
        std::mt19937 rng(98765 + D);
        std::normal_distribution<float> nd(0.0f, 1.8f);
        std::vector<uint16_t> src(n_elems), dst(n_elems);
        for (size_t i = 0; i < n_elems; ++i) {
            const float v = (i % 32u == 0u) ? 0.0f : ((i % 32u == 1u) ? -2.0e-4f : nd(rng));
            src[i] = f32_to_f16_bits(v);
        }
        std::vector<int8_t> codes(n_elems);
        std::vector<uint16_t> scales(n_groups);
        basinkv_quantize_f16_rows_to_q8(src.data(), n_rows, H, D, codes.data(), scales.data());
        basinkv_dequant_q8_rows_to_f16(codes.data(), scales.data(), n_rows, H, D, dst.data());

        float worst_ratio = 0.0f;
        for (size_t g = 0; g < n_groups; ++g) {
            const float sc = f16_bits_to_f32_ref(scales[g]);
            expect_true(std::isfinite(sc) && sc >= 0.0f, "Q8_0 group scale finite and non-negative");
            for (size_t j = 0; j < 32u; ++j) {
                const float orig = f16_bits_to_f32_ref(src[g * 32u + j]);
                const float rec  = f16_bits_to_f32_ref(dst[g * 32u + j]);
                const float err  = std::fabs(orig - rec);
                if (sc > 1e-6f) worst_ratio = std::max(worst_ratio, err / sc);
                else expect_true(err < 1e-4f, "Q8_0 tiny group reconstruction error < 1e-4");
            }
        }
        expect_true(worst_ratio <= 0.65f, "Q8_0 CPU row roundtrip max error <= 0.65 * scale");
    }
}

}  // namespace

void test_paged_pool_sizing_and_footprint() {
    expect_true(basinkv_parse_pool_mib("auto") == -1, "pool_mib auto");
    expect_true(basinkv_parse_pool_mib("0") == 0 && basinkv_parse_pool_mib("off") == 0, "pool_mib off");
    expect_true(basinkv_parse_pool_mib("320") == 320, "pool_mib 320");
    expect_throws([] { basinkv_parse_pool_mib("-5"); }, "pool_mib negative rejected");
    expect_throws([] { basinkv_parse_pool_mib("12x"); }, "pool_mib garbage rejected");
    expect_throws([] { basinkv_parse_pool_mib(""); }, "pool_mib empty rejected");

    BasinKvConfig c;
    c.n_layers = 4; c.n_head_q = 16; c.n_head_kv = 2; c.head_dim = 256; c.block_size = 16;
    c.sink_blocks = 4; c.sparse_blocks = 112; c.local_blocks = 12; c.max_seq_len = 32768;
    const size_t blk = c.phys_block_bytes();
    expect_true(blk == 2u * 2u * 16u * (256u + 4u), "phys_block_bytes");
    const int32_t M = c.max_blocks(), W = c.resident_blocks();
    const int32_t floor_blks = 4 * std::min(M, W + 4);
    expect_true(basinkv_resolve_pool_blocks(c, 2, 0, 100) == 100, "explicit pool_blocks");
    expect_throws([&] { basinkv_resolve_pool_blocks(c, 2, 0, 3); }, "pool_blocks below floor");
    expect_throws([&] { basinkv_resolve_pool_blocks(c, 2, 1, 0); }, "1 MiB too small");
    bool msg_ok = false;
    try { basinkv_resolve_pool_blocks(c, 2, 1, 0); } catch (const std::invalid_argument& e) {
        msg_ok = std::string(e.what()).find("is too small for this geometry (need at least") != std::string::npos;
    }
    expect_true(msg_ok, "too-small message");
    const int32_t p320 = basinkv_resolve_pool_blocks(c, 2, 320, 0);
    expect_true(p320 == std::min<int32_t>(static_cast<int32_t>((320ull << 20) / blk), 2 * 4 * M) && p320 >= floor_blks, "320 MiB blocks");
    const int32_t pa = basinkv_resolve_pool_blocks(c, 2, -1, 0);
    expect_true(static_cast<uint64_t>(pa) * blk <= (512ull << 20) && static_cast<uint64_t>(pa) * blk >= (255ull << 20),
                "auto within [256, 512] MiB");
    const BasinKvFootprint st = basinkv_estimate_footprint(c);
    const BasinKvFootprint pg = basinkv_estimate_footprint(c, true);
    expect_true(pg.host_pinned_bytes == 0 && st.host_pinned_bytes > 0, "paged pool has no own cold tier");
    expect_true(pg.gpu_meta_bytes > st.gpu_meta_bytes, "paged adds block tables and staging");
    expect_true(basinkv_estimate_footprint(c, false).gpu_total_bytes == st.gpu_total_bytes, "static overload unchanged");
    BasinKvPool uninit_pool;
    expect_true(uninit_pool.vram_bytes() == 0u, "uninitialized host-only BasinKvPool reports 0 vram_bytes");
}

void test_simd_bit_exact_parity() {
    auto is_f16_nan = [](uint16_t h) noexcept -> bool {
        return ((h & 0x7C00u) == 0x7C00u) && ((h & 0x03FFu) != 0u);
    };
    auto f32_bits = [](float x) noexcept -> uint32_t {
        uint32_t u = 0;
        std::memcpy(&u, &x, sizeof(u));
        return u;
    };
    auto f32_to_f16_rne_ref = [](float x) noexcept -> uint16_t {
        uint32_t u = 0u;
        std::memcpy(&u, &x, sizeof(u));
        const uint32_t sign = (u >> 16) & 0x8000u;
        const uint32_t exp_u = (u >> 23) & 0xFFu;
        uint32_t mant = u & 0x007FFFFFu;
        if (exp_u == 0xFFu) {
            return static_cast<uint16_t>(sign | 0x7C00u | (mant ? (0x0200u | (mant >> 13)) : 0u));
        }
        const int32_t exp = static_cast<int32_t>(exp_u) - 127 + 15;
        if (exp <= 0) {
            if (exp < -10) return static_cast<uint16_t>(sign);
            mant |= 0x00800000u;
            const int shift = 14 - exp;
            const uint32_t round_bit = 1u << (shift - 1);
            const uint32_t mask = (1u << shift) - 1u;
            const uint32_t rem = mant & mask;
            uint32_t half_m = mant >> shift;
            if (rem > round_bit || (rem == round_bit && (half_m & 1u))) ++half_m;
            return static_cast<uint16_t>(sign | half_m);
        }
        if (exp >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
        const uint32_t rem = mant & 0x1FFFu;
        uint32_t half_m = mant >> 13;
        if (rem > 0x1000u || (rem == 0x1000u && (half_m & 1u))) {
            ++half_m;
            if (half_m == 0x0400u) {
                half_m = 0u;
                if (exp + 1 >= 31) return static_cast<uint16_t>(sign | 0x7C00u);
                return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp + 1) << 10));
            }
        }
        return static_cast<uint16_t>(sign | (static_cast<uint32_t>(exp) << 10) | half_m);
    };
    auto ref_q8_quant = [&](const uint16_t* src, int64_t n_groups, int8_t* codes, uint16_t* scales) {
        for (int64_t g = 0; g < n_groups; ++g) {
            const uint16_t* s = src + static_cast<size_t>(g) * 32u;
            float vals[32];
            float amax = 0.0f;
            for (int j = 0; j < 32; ++j) {
                vals[j] = f16_bits_to_f32_ref(s[j]);
                const float a = std::fabs(vals[j]);
                if (a > amax) amax = a;
            }
            const float d = amax / 127.0f;
            const float inv = (d > 0.0f) ? (1.0f / d) : 0.0f;
            scales[static_cast<size_t>(g)] = f32_to_f16_rne_ref(d);
            int8_t* c = codes + static_cast<size_t>(g) * 32u;
            for (int j = 0; j < 32; ++j) {
                c[j] = static_cast<int8_t>(static_cast<int>(std::fmin(std::fmax(std::rintf(vals[j] * inv), -127.0f), 127.0f)));
            }
        }
    };
    auto ref_q8_dequant = [&](const int8_t* codes, const uint16_t* scales, int64_t n_groups, uint16_t* dst) {
        for (int64_t g = 0; g < n_groups; ++g) {
            const float sc = f16_bits_to_f32_ref(scales[static_cast<size_t>(g)]);
            const int8_t* c = codes + static_cast<size_t>(g) * 32u;
            uint16_t* o = dst + static_cast<size_t>(g) * 32u;
            for (int j = 0; j < 32; ++j) {
                o[j] = f32_to_f16_rne_ref(static_cast<float>(c[j]) * sc);
            }
        }
    };
    auto ref_int8 = [](const uint16_t* src, int32_t D, int8_t* dst_q, float* out_scale) {
        float mk = 0.0f;
        for (int32_t d = 0; d < D; ++d) {
            const float a = std::fabs(f16_bits_to_f32_ref(src[d]));
            if (a > mk) mk = a;
        }
        const float sc = std::fmax(mk / 127.0f, 1e-7f);
        const float inv = 1.0f / sc;
        *out_scale = sc;
        for (int32_t d = 0; d < D; ++d) {
            const float x = f16_bits_to_f32_ref(src[d]);
            dst_q[d] = static_cast<int8_t>(static_cast<int>(std::fmin(std::fmax(std::rintf(x * inv), -127.0f), 127.0f)));
        }
    };
    auto ref_wht4 = [](const uint16_t* src, const float* signs, int32_t D, uint8_t* dst_p, float* out_scale) {
        float v[512];
        for (int32_t d = 0; d < D; ++d) v[d] = f16_bits_to_f32_ref(src[d]) * signs[d];
        auto fwht = [](float* buf, int32_t n) {
            for (int32_t len = 1; len < n; len <<= 1) {
                for (int32_t i = 0; i < n; i += (len << 1)) {
                    for (int32_t j = 0; j < len; ++j) {
                        const float a = buf[i + j], b = buf[i + j + len];
                        buf[i + j] = a + b;
                        buf[i + j + len] = a - b;
                    }
                }
            }
        };
        float inv_sqrt = 0.125f;
        if (D == 64 || D == 128 || D == 256 || D == 512) {
            fwht(v, D);
            inv_sqrt = (D == 512) ? 0.04419417382415922f :
                       (D == 256) ? 0.0625f :
                       (D == 128) ? 0.08838834764831845f :
                                    0.125f;
        } else {
            for (int32_t off = 0; off < D; off += 64) fwht(v + off, 64);
        }
        float lm = 0.0f;
        for (int32_t d = 0; d < D; ++d) {
            v[d] *= inv_sqrt;
            const float a = std::fabs(v[d]);
            if (std::isnan(a) || a > lm) lm = a;
        }
        const float sc = std::fmax(lm / 7.0f, 1e-30f);
        *out_scale = sc;
        for (int32_t p = 0; p < D / 2; ++p) {
            const int q0 = static_cast<int>(std::fmin(std::fmax(std::rintf(v[2 * p] / sc), -7.0f), 7.0f));
            const int q1 = static_cast<int>(std::fmin(std::fmax(std::rintf(v[2 * p + 1] / sc), -7.0f), 7.0f));
            dst_p[p] = static_cast<uint8_t>(((q0 + 8) & 0xF) | (((q1 + 8) & 0xF) << 4));
        }
    };

    // Exhaustive all 65,536 IEEE-754 binary16 bit patterns through Q8_0 row quantize & dequantize
    std::vector<uint16_t> all_f16(65536u);
    for (size_t i = 0; i < 65536u; ++i) all_f16[i] = static_cast<uint16_t>(i);
    {
        std::vector<int8_t> c_ref(65536u), c_got(65536u);
        std::vector<uint16_t> s_ref(2048u), s_got(2048u);
        ref_q8_quant(all_f16.data(), 2048, c_ref.data(), s_ref.data());
        basinkv_quantize_f16_rows_to_q8(all_f16.data(), 256, 4, 64, c_got.data(), s_got.data());
        expect_true(c_ref == c_got && s_ref == s_got, "Q8_0 quantize bit-exact across all 65,536 FP16 bit patterns");
    }
    {
        std::vector<int8_t> codes(65536u * 32u);
        for (size_t i = 0; i < codes.size(); ++i) codes[i] = static_cast<int8_t>(static_cast<int>(i % 256u) - 128);
        std::vector<uint16_t> o_ref(codes.size()), o_got(codes.size());
        ref_q8_dequant(codes.data(), all_f16.data(), 65536, o_ref.data());
        basinkv_dequant_q8_rows_to_f16(codes.data(), all_f16.data(), 2048, 4, 256, o_got.data());
        bool ok = true;
        for (size_t i = 0; i < o_ref.size(); ++i) {
            if (o_ref[i] != o_got[i] && !(is_f16_nan(o_ref[i]) && is_f16_nan(o_got[i]))) {
                ok = false;
                break;
            }
        }
        expect_true(ok, "Q8_0 dequantize bit-exact across all 65,536 FP16 scales and int8 codes");
    }

    // INT8 vector quantizer: tail dims, >2048 uncached path, NaN, +/-Inf, -0.0, subnormals
    {
        std::mt19937 rng(202607);
        bool ok = true;
        for (int32_t D : {1, 7, 15, 16, 17, 31, 64, 128, 192, 256, 320, 512, 2051}) {
            std::vector<uint16_t> src(static_cast<size_t>(D));
            for (int trial = 0; trial < 8; ++trial) {
                for (int32_t i = 0; i < D; ++i) {
                    uint16_t b = static_cast<uint16_t>(rng() & 0xFFFFu);
                    if (trial < 5 && ((b & 0x7C00u) == 0x7C00u)) b &= 0x7BFFu;
                    src[static_cast<size_t>(i)] = b;
                }
                if (trial == 6) {
                    std::fill(src.begin(), src.end(), 0u);
                    src[0] = 0x7E00u;
                    if (D > 1) src[1] = 0x4000u;
                } else if (trial == 7) {
                    std::fill(src.begin(), src.end(), 0x8000u);
                    if (D > 1) src[1] = 0x7C00u;
                }
                std::vector<int8_t> qr(static_cast<size_t>(D)), qg(static_cast<size_t>(D));
                float sr = 0.0f, sg = 0.0f;
                ref_int8(src.data(), D, qr.data(), &sr);
                basinkv_quantize_vec_f16_int8(src.data(), D, qg.data(), &sg);
                if (f32_bits(sr) != f32_bits(sg) || qr != qg) ok = false;
            }
        }
        expect_true(ok, "INT8 vector quantize bit-exact across tail/large/NaN/Inf/subnormal inputs");
    }

    // WHT-INT4 vector quantizer across all supported dims + NaN/Inf/subnormals
    {
        std::mt19937 rng(202609);
        bool ok = true;
        for (int32_t D : {64, 128, 192, 256, 320, 512}) {
            std::vector<float> signs;
            basinkv_generate_wht_signs(D, 2026ULL, signs);
            std::vector<uint16_t> src(static_cast<size_t>(D));
            for (int trial = 0; trial < 10; ++trial) {
                for (int32_t i = 0; i < D; ++i) {
                    uint16_t b = static_cast<uint16_t>(rng() & 0xFFFFu);
                    if (trial < 7 && ((b & 0x7C00u) == 0x7C00u)) b &= 0x7BFFu;
                    src[static_cast<size_t>(i)] = b;
                }
                if (trial == 8) {
                    std::fill(src.begin(), src.end(), 0u);
                    src[17] = 0x7E01u;
                    src[3] = 0xC000u;
                } else if (trial == 9) {
                    std::fill(src.begin(), src.end(), 0x8000u);
                }
                std::vector<uint8_t> pr(static_cast<size_t>(D / 2)), pg(static_cast<size_t>(D / 2));
                float sr = 0.0f, sg = 0.0f;
                ref_wht4(src.data(), signs.data(), D, pr.data(), &sr);
                basinkv_quantize_vec_f16_wht4(src.data(), signs.data(), D, pg.data(), &sg);
                if (f32_bits(sr) != f32_bits(sg) || pr != pg) ok = false;
            }
        }
        expect_true(ok, "WHT-INT4 vector quantize bit-exact across all dims and NaN/Inf/subnormals");
    }
}

int main() {
    test_paged_pool_sizing_and_footprint();
    test_partition_window();
    test_parsers();
    test_validate_and_alpha();
    test_footprint();
    test_wht_signs();
    test_packed_row_bytes();
    test_cpu_quantize_helpers();
    test_q8_hot_slab_host_helpers();
    test_simd_bit_exact_parity();
    if (g_failures > 0) {
        std::fprintf(stderr, "poly_basinkv_host_test: %d failure(s)\n", g_failures);
        return 1;
    }
    std::printf("poly_basinkv_host_test: ALL PASSED\n");
    return 0;
}
