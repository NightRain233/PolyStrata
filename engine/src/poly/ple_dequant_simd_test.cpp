// src/poly/ple_dequant_simd_test.cpp - Exhaustive 0-ULP parity and guard tests for ple_dequant_simd.
#include "ple_dequant_simd.hpp"
#include "strata/quant/fp16.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

namespace {

using namespace strata::poly;

constexpr uint32_t kTypeIQ4NL = 20u;
constexpr int kQk4Nl = 32;
constexpr size_t kBlockBytes = 18u;
constexpr int8_t kValuesIq4Nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
};

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* what, int line) {
    ++g_checks;
    if (ok) return;
    ++g_failed;
    std::fprintf(stderr, "ple_dequant_simd_test:%d: FAILED: %s\n", line, what);
}
#define CHECK(x) check((x), #x, __LINE__)

void ref_dequant_iq4_nl_row(const uint8_t* src, float* dst, int head_dim) {
    const int nb = head_dim / kQk4Nl;
    for (int b = 0; b < nb; ++b, src += kBlockBytes, dst += kQk4Nl) {
        uint16_t d_bits = 0;
        std::memcpy(&d_bits, src, sizeof(d_bits));
        const float d = strata::quant::fp16_to_fp32(d_bits);
        const uint8_t* qs = src + 2;
        for (int j = 0; j < 16; ++j) {
            dst[j] = d * static_cast<float>(kValuesIq4Nl[qs[j] & 0x0Fu]);
            dst[j + 16] = d * static_cast<float>(kValuesIq4Nl[qs[j] >> 4]);
        }
    }
}

bool is_fp16_nan(uint16_t h) noexcept {
    return (h & 0x7C00u) == 0x7C00u && (h & 0x03FFu) != 0u;
}

void test_invalid_guards() {
    uint8_t blk[4 * kBlockBytes] = {};
    float out[128] = {};
    int64_t idx[16] = {};

    // Row API invalid guards.
    CHECK(!ple_dequant_iq4_nl_row(8u, blk, out, 128));
    CHECK(!ple_dequant_iq4_nl_row(kTypeIQ4NL, nullptr, out, 128));
    CHECK(!ple_dequant_iq4_nl_row(kTypeIQ4NL, blk, nullptr, 128));
    CHECK(!ple_dequant_iq4_nl_row(kTypeIQ4NL, blk, out, 0));
    CHECK(!ple_dequant_iq4_nl_row(kTypeIQ4NL, blk, out, -32));
    CHECK(!ple_dequant_iq4_nl_row(kTypeIQ4NL, blk, out, 30));

    // Inline gather API invalid guards.
    CHECK(!ple_gather_dequant_iq4_nl_inline(8u, blk, 1, 72, idx, 1, 1, 128, 128, out));
    CHECK(!ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, nullptr, 1, 72, idx, 1, 1, 128, 128, out));
    CHECK(!ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, blk, 1, 72, nullptr, 1, 1, 128, 128, out));
    CHECK(!ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, blk, 1, 72, idx, 1, 1, 128, 128, nullptr));
    CHECK(!ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, blk, 1, 72, idx, 0, 1, 128, 128, out));
    CHECK(!ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, blk, 1, 72, idx, 1, 0, 128, 128, out));
    CHECK(!ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, blk, 1, 72, idx, 1, 1, 30, 30, out));
    CHECK(!ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, blk, 1, 72, idx, 1, 2, 128, 128, out));  // ple_dim != n_heads*head_dim
    CHECK(!ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, blk, 1, 70, idx, 1, 1, 128, 128, out));  // wrong row_bytes
}

void test_exhaustive_fp16_scales_and_bytes() {
    // Probe whether SIMD backend is active on this host CPU.
    uint8_t probe_blk[kBlockBytes] = {};
    float probe_out[kQk4Nl] = {};
    const bool simd_active = ple_dequant_iq4_nl_row(kTypeIQ4NL, probe_blk, probe_out, kQk4Nl);
#if defined(__aarch64__)
    CHECK(simd_active);
#endif
    if (!simd_active) {
        std::printf("ple_dequant_simd_test: SIMD unavailable on host, skipping SIMD parity checks\n");
        return;
    }

    // 1. All 256 byte patterns (covering all 16x16 nibble pairs) across representative FP16 scales.
    uint8_t blk_256[16 * kBlockBytes] = {};
    float got_256[16 * kQk4Nl] = {};
    float ref_256[16 * kQk4Nl] = {};
    const uint16_t kTestScales[] = {0x0000u, 0x8000u, 0x0001u, 0x03FFu, 0x0400u, 0x3C00u, 0xBC00u, 0x7BFFu, 0x7C00u, 0xFC00u};
    for (uint16_t sc : kTestScales) {
        for (int b = 0; b < 16; ++b) {
            uint8_t* p = blk_256 + static_cast<size_t>(b) * kBlockBytes;
            std::memcpy(p, &sc, sizeof(sc));
            for (int j = 0; j < 16; ++j) p[2 + j] = static_cast<uint8_t>(b * 16 + j);
        }
        CHECK(ple_dequant_iq4_nl_row(kTypeIQ4NL, blk_256, got_256, 16 * kQk4Nl));
        ref_dequant_iq4_nl_row(blk_256, ref_256, 16 * kQk4Nl);
        CHECK(std::memcmp(got_256, ref_256, sizeof(got_256)) == 0);
    }

    // 2. Exhaustive 0-ULP parity across ALL 65,536 FP16 scale encodings!
    uint8_t blk[kBlockBytes] = {};
    float got[kQk4Nl] = {};
    float ref[kQk4Nl] = {};
    size_t non_nan_checked = 0;
    size_t nan_checked = 0;
    size_t diffs = 0;
    for (uint32_t h = 0; h < 65536u; ++h) {
        const uint16_t sc = static_cast<uint16_t>(h);
        std::memcpy(blk, &sc, sizeof(sc));
        for (int j = 0; j < 16; ++j) {
            blk[2 + j] = static_cast<uint8_t>(((h + static_cast<uint32_t>(j * 17u)) & 0xFFu));
        }
        const bool ok = ple_dequant_iq4_nl_row(kTypeIQ4NL, blk, got, kQk4Nl);
        if (!ok) {
            ++diffs;
            continue;
        }
        if (is_fp16_nan(sc)) {
            ++nan_checked;
            for (int k = 0; k < kQk4Nl; ++k) {
                if (!std::isnan(got[k])) ++diffs;
            }
        } else {
            ++non_nan_checked;
            ref_dequant_iq4_nl_row(blk, ref, kQk4Nl);
            if (std::memcmp(got, ref, sizeof(got)) != 0) ++diffs;
        }
    }
    CHECK(non_nan_checked == 63490u);
    CHECK(nan_checked == 2046u);
    CHECK(diffs == 0u);
}

void test_inline_gather_parity_and_oob() {
    std::mt19937 rng(20261230u);
    std::uniform_int_distribution<uint32_t> byte_dist(0u, 255u);
    constexpr size_t kTableRows = 1024u;

    uint8_t probe_blk[kBlockBytes] = {};
    float probe_out[kQk4Nl] = {};
    if (!ple_dequant_iq4_nl_row(kTypeIQ4NL, probe_blk, probe_out, kQk4Nl)) return;

    // Cover 1-line (18B/36B), 2-line (72B), 3-line (144B), and 5-line (288B) row prefetch widths.
    for (int head_dim : {32, 64, 128, 256, 512}) {
        const int n_heads = (head_dim == 32) ? 1 : 16;
        const int ple_dim = n_heads * head_dim;
        const size_t row_bytes = static_cast<size_t>(head_dim / kQk4Nl) * kBlockBytes;

        std::vector<uint8_t> table(kTableRows * row_bytes);
        for (size_t r = 0; r < kTableRows; ++r) {
            uint8_t* rp = table.data() + r * row_bytes;
            for (int b = 0; b < head_dim / kQk4Nl; ++b) {
                uint8_t* bp = rp + static_cast<size_t>(b) * kBlockBytes;
                uint16_t sc = static_cast<uint16_t>(byte_dist(rng) | (byte_dist(rng) << 8));
                if (is_fp16_nan(sc)) sc = 0x3C00u;
                std::memcpy(bp, &sc, sizeof(sc));
                for (int j = 0; j < 16; ++j) bp[2 + j] = static_cast<uint8_t>(byte_dist(rng));
            }
        }

        std::uniform_int_distribution<int64_t> row_dist(0, static_cast<int64_t>(kTableRows - 1u));
        for (int n_tok : {1, 16, 64, 256}) {
            const size_t total_rows = static_cast<size_t>(n_tok) * static_cast<size_t>(n_heads);
            std::vector<int64_t> idx(total_rows);
            for (size_t i = 0; i < total_rows; ++i) idx[i] = row_dist(rng);
            // Inject OOB negative and >= table_rows indices to verify safe zero-fill.
            idx[0] = -1;
            if (total_rows > 3) idx[3] = static_cast<int64_t>(kTableRows);
            if (total_rows > 19) idx[19] = static_cast<int64_t>(kTableRows + 77u);
            idx[total_rows - 1u] = -42;

            std::vector<float> got(static_cast<size_t>(n_tok) * static_cast<size_t>(ple_dim), -99.0f);
            std::vector<float> ref(static_cast<size_t>(n_tok) * static_cast<size_t>(ple_dim), 0.0f);

            CHECK(ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, table.data(), kTableRows, row_bytes,
                                                   idx.data(), n_tok, n_heads, head_dim, ple_dim, got.data()));
            for (size_t r = 0; r < total_rows; ++r) {
                float* const dst_r = ref.data() + r * static_cast<size_t>(head_dim);
                if (idx[r] >= 0 && static_cast<size_t>(idx[r]) < kTableRows) {
                    ref_dequant_iq4_nl_row(table.data() + static_cast<size_t>(idx[r]) * row_bytes, dst_r, head_dim);
                } else {
                    std::memset(dst_r, 0, static_cast<size_t>(head_dim) * sizeof(float));
                }
            }
            CHECK(std::memcmp(got.data(), ref.data(), got.size() * sizeof(float)) == 0);
        }

        // Edge case: table_rows == 0 with all OOB indices must safely zero-fill without dereferencing table.
        const int64_t oob_idx[2] = {0, -1};
        std::vector<float> zero_got(static_cast<size_t>(2 * head_dim), 1.0f);
        std::vector<float> zero_ref(static_cast<size_t>(2 * head_dim), 0.0f);
        CHECK(ple_gather_dequant_iq4_nl_inline(kTypeIQ4NL, table.data(), 0u, row_bytes,
                                               oob_idx, 2, 1, head_dim, head_dim, zero_got.data()));
        CHECK(std::memcmp(zero_got.data(), zero_ref.data(), zero_got.size() * sizeof(float)) == 0);
    }
}

}  // namespace

int main() {
    test_invalid_guards();
    test_exhaustive_fp16_scales_and_bytes();
    test_inline_gather_parity_and_oob();
    if (g_failed != 0) {
        std::fprintf(stderr, "poly_ple_dequant_simd_test: %d/%d FAILED\n", g_failed, g_checks);
        return 1;
    }
    std::printf("poly_ple_dequant_simd_test: %d/%d PASS\n", g_checks, g_checks);
    return 0;
}
