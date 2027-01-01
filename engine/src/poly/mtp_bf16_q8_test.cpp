#include "cuda_hw_topo.hpp"
#include "mtp_bf16_q8.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <vector>

using namespace strata::poly;

namespace {

int failed = 0;
#define CHECK(x)                                                                             \
    do {                                                                                     \
        if (!(x)) {                                                                          \
            std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #x);                \
            ++failed;                                                                        \
        }                                                                                    \
    } while (0)

uint16_t f32_to_bf16_rne(float f) {
    uint32_t u = 0;
    std::memcpy(&u, &f, 4);
    if ((u & 0x7FFFFFFFu) > 0x7F800000u) return static_cast<uint16_t>((u >> 16) | 0x0040u);
    u += 0x7FFFu + ((u >> 16) & 1u);
    return static_cast<uint16_t>(u >> 16);
}

// Reference matching inkling2.cpp quant_row_q8_0 exactly.
void ref_quant_row_q8_0(const float* row, int n_in, uint8_t* dst) {
    const int nb = n_in / 32;
    for (int b = 0; b < nb; ++b) {
        const float* x = row + b * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; ++j) amax = std::max(amax, std::fabs(x[j]));
        const uint16_t dh = strata::quant::fp32_to_fp16(amax / 127.0f);
        const float d = strata::quant::fp16_to_fp32(dh);
        const float id = d != 0.0f ? 1.0f / d : 0.0f;
        uint8_t* blk = dst + static_cast<size_t>(b) * 34;
        std::memcpy(blk, &dh, 2);
        for (int j = 0; j < 32; ++j) {
            const int q = std::max(-127, std::min(127, static_cast<int>(std::lrintf(x[j] * id))));
            blk[2 + j] = static_cast<uint8_t>(static_cast<int8_t>(q));
        }
    }
}

void set_test_env(const char* name, const char* val) {
#ifdef _WIN32
    _putenv_s(name, val ? val : "");
#else
    if (val) ::setenv(name, val, 1);
    else ::unsetenv(name);
#endif
}

void test_env_flag_parsing() {
    // Default OFF
    CHECK(!mtp_bf16_to_q8_enabled_str(nullptr));
    CHECK(!mtp_bf16_to_q8_enabled_str(""));
    CHECK(!mtp_bf16_to_q8_enabled_str("   "));
    CHECK(!mtp_bf16_to_q8_enabled_str("0"));
    CHECK(!mtp_bf16_to_q8_enabled_str("false"));
    CHECK(!mtp_bf16_to_q8_enabled_str("FALSE"));
    CHECK(!mtp_bf16_to_q8_enabled_str("off"));
    CHECK(!mtp_bf16_to_q8_enabled_str("no"));
    CHECK(!mtp_bf16_to_q8_enabled_str("2"));
    CHECK(!mtp_bf16_to_q8_enabled_str("true1"));
    CHECK(!mtp_bf16_to_q8_enabled_str("10"));

    // Truthy (case-insensitive + optional surrounding whitespace)
    for (const char* v : {"1", "true", "TRUE", "True", "on", "ON", "On", "yes", "YES", "Yes", " 1 ", "\ttrue\n"}) {
        CHECK(mtp_bf16_to_q8_enabled_str(v));
    }

    // Live process env check (default OFF when unset)
    const char* env_key = "STRATA_POLY_MTP_BF16_TO_Q8";
    set_test_env(env_key, nullptr);
    CHECK(!mtp_bf16_to_q8_enabled());
    set_test_env(env_key, "0");
    CHECK(!mtp_bf16_to_q8_enabled());
    set_test_env(env_key, "1");
    CHECK(mtp_bf16_to_q8_enabled());
    set_test_env(env_key, "YeS");
    CHECK(mtp_bf16_to_q8_enabled());
    set_test_env(env_key, nullptr);
    CHECK(!mtp_bf16_to_q8_enabled());

    // Active CUDA tier default interaction (baseline OFF, tier ON, explicit =0 override, non-CUDA always OFF).
    cuda_detail::CudaTierDefaults d{};
    d.mtp_bf16_to_q8 = true;
    cuda_detail::set_active_cuda_tier_defaults(d);
#if !defined(STRATA_GPU_METAL) && !defined(STRATA_USE_HIP) && !defined(STRATA_GPU_SYCL) && \
    !defined(STRATA_HIP_GFX906) && !defined(__HIP_PLATFORM_AMD__) && !defined(__HIPCC__)
    CHECK(mtp_bf16_to_q8_enabled());
    set_test_env(env_key, "0");
    CHECK(!mtp_bf16_to_q8_enabled());
    set_test_env(env_key, nullptr);
    cuda_detail::reset_active_cuda_tier_defaults();
    CHECK(!mtp_bf16_to_q8_enabled());
#else
    CHECK(!mtp_bf16_to_q8_enabled());
    cuda_detail::reset_active_cuda_tier_defaults();
#endif
}

void test_bf16_to_f32() {
    CHECK(bf16_to_f32(0x0000u) == 0.0f);
    CHECK(bf16_to_f32(0x3F80u) == 1.0f);
    CHECK(bf16_to_f32(0xBF80u) == -1.0f);
    CHECK(bf16_to_f32(0x3F00u) == 0.5f);
    CHECK(bf16_to_f32(0x4040u) == 3.0f);
    CHECK(std::isinf(bf16_to_f32(0x7F80u)) && bf16_to_f32(0x7F80u) > 0.0f);
    CHECK(std::isinf(bf16_to_f32(0xFF80u)) && bf16_to_f32(0xFF80u) < 0.0f);
    CHECK(std::isnan(bf16_to_f32(0x7FC0u)));
}

void test_quant_parity_with_inkling2_ref() {
    constexpr size_t n_in = 128;
    constexpr size_t n_out = 9;
    std::vector<uint16_t> bf16(n_in * n_out);
    std::vector<float> f32(n_in * n_out);
    uint32_t state = 0x12345678u;
    for (size_t i = 0; i < bf16.size(); ++i) {
        state = state * 1664525u + 1013904223u;
        const float u = static_cast<float>(static_cast<int32_t>(state >> 8)) / 8388608.0f;
        const float val = u * (1.0f + static_cast<float>(i % 7) * 0.25f);
        bf16[i] = f32_to_bf16_rne(val);
        f32[i] = bf16_to_f32(bf16[i]);
    }

    const size_t row_bytes = q8_0_row_bytes(n_in);
    CHECK(row_bytes == 4 * 34);
    CHECK(q8_0_matrix_bytes(n_in, n_out) == n_out * row_bytes);

    std::vector<uint8_t> got(q8_0_matrix_bytes(n_in, n_out), 0xAAu);
    std::vector<uint8_t> ref(q8_0_matrix_bytes(n_in, n_out), 0x55u);
    CHECK(quant_bf16_rows_to_q8_0(bf16.data(), n_in, n_out, got.data()));
    for (size_t r = 0; r < n_out; ++r) {
        ref_quant_row_q8_0(f32.data() + r * n_in, static_cast<int>(n_in), ref.data() + r * row_bytes);
    }
    CHECK(got == ref);

    // Check dequantized accuracy is within half a quantization step (0.5 * d + fp16 slack).
    for (size_t r = 0; r < n_out; ++r) {
        for (size_t b = 0; b < n_in / 32; ++b) {
            const uint8_t* blk = got.data() + r * row_bytes + b * 34;
            uint16_t dh = 0;
            std::memcpy(&dh, blk, 2);
            const float d = strata::quant::fp16_to_fp32(dh);
            CHECK(std::isfinite(d));
            for (size_t j = 0; j < 32; ++j) {
                const float dq = d * static_cast<float>(static_cast<int8_t>(blk[2 + j]));
                const float orig = f32[r * n_in + b * 32 + j];
                CHECK(std::fabs(dq - orig) <= 0.55f * d + 1e-6f);
            }
        }
    }
}

void test_quant_edge_cases() {
    // 1. All-zero (+0.0f and -0.0f) block -> exact d=0, qs={0}
    std::vector<uint16_t> zeros(32, 0x0000u);
    zeros[5] = 0x8000u;   // -0.0f in BF16
    std::vector<uint8_t> out(34, 0xFFu);
    CHECK(quant_bf16_rows_to_q8_0(zeros.data(), 32, 1, out.data()));
    for (uint8_t byte : out) CHECK(byte == 0u);

    // 2. Tiny subnormal BF16 values that underflow fp16 scale -> d=0, qs={0}
    std::vector<uint16_t> tiny(32, f32_to_bf16_rne(1e-12f));
    std::fill(out.begin(), out.end(), 0xFFu);
    CHECK(quant_bf16_rows_to_q8_0(tiny.data(), 32, 1, out.data()));
    for (uint8_t byte : out) CHECK(byte == 0u);

    // 3. All non-finite (NaN, +Inf, -Inf) -> d=0, qs={0}, no UB
    std::vector<uint16_t> nonfin(32, 0x7FC0u);   // qNaN
    nonfin[0] = 0x7F80u;                         // +Inf
    nonfin[1] = 0xFF80u;                         // -Inf
    nonfin[2] = 0x7F81u;                         // sNaN
    std::fill(out.begin(), out.end(), 0xFFu);
    CHECK(quant_bf16_rows_to_q8_0(nonfin.data(), 32, 1, out.data()));
    for (uint8_t byte : out) CHECK(byte == 0u);

    // 4. Mixed non-finite + valid finite values -> non-finite zeroed, valid preserved
    std::vector<uint16_t> mixed(32, 0x0000u);
    mixed[0] = 0x7FC0u;   // NaN -> 0
    mixed[1] = 0x7F80u;   // +Inf -> 0
    mixed[2] = 0xFF80u;   // -Inf -> 0
    mixed[3] = f32_to_bf16_rne(2.0f);
    mixed[4] = f32_to_bf16_rne(-1.0f);
    CHECK(quant_bf16_rows_to_q8_0(mixed.data(), 32, 1, out.data()));
    uint16_t dh = 0;
    std::memcpy(&dh, out.data(), 2);
    const float d = strata::quant::fp16_to_fp32(dh);
    CHECK(std::isfinite(d) && d > 0.0f);
    CHECK(static_cast<int8_t>(out[2 + 0]) == 0);
    CHECK(static_cast<int8_t>(out[2 + 1]) == 0);
    CHECK(static_cast<int8_t>(out[2 + 2]) == 0);
    CHECK(std::fabs(d * static_cast<float>(static_cast<int8_t>(out[2 + 3])) - 2.0f) < 0.02f);
    CHECK(std::fabs(d * static_cast<float>(static_cast<int8_t>(out[2 + 4])) - (-1.0f)) < 0.02f);

    // 5. Huge finite BF16 values (> 65504 * 127) -> finite fp16 max scale 65504.0f (0x7BFF), qs clamped to +/-127
    std::vector<uint16_t> huge(32, 0x0000u);
    huge[0] = f32_to_bf16_rne(1e20f);
    huge[1] = f32_to_bf16_rne(-3.38e38f);
    CHECK(quant_bf16_rows_to_q8_0(huge.data(), 32, 1, out.data()));
    std::memcpy(&dh, out.data(), 2);
    CHECK(dh == 0x7BFFu);
    CHECK(std::isfinite(strata::quant::fp16_to_fp32(dh)));
    CHECK(static_cast<int8_t>(out[2 + 0]) == 127);
    CHECK(static_cast<int8_t>(out[2 + 1]) == -127);
    CHECK(static_cast<int8_t>(out[2 + 2]) == 0);

    // 6. Non-multiple-of-32 n_in rejected cleanly
    CHECK(!quant_bf16_rows_to_q8_0(zeros.data(), 30, 1, out.data()));
    CHECK(!quant_bf16_rows_to_q8_0(zeros.data(), 33, 1, out.data()));
    CHECK(!quant_bf16_rows_to_q8_0(nullptr, 32, 1, out.data()));
    CHECK(!quant_bf16_rows_to_q8_0(zeros.data(), 32, 1, nullptr));
    CHECK(quant_bf16_rows_to_q8_0(nullptr, 32, 0, nullptr));
}

void test_plan_eligibility_and_layouts() {
    constexpr int n_layer = 40;
    constexpr int n_expert = 256;
    constexpr size_t ee = 2048;
    constexpr size_t ff = 512;
    constexpr size_t bf16_gu = ee * ff * sizeof(uint16_t);
    constexpr size_t bf16_d = ff * ee * sizeof(uint16_t);
    constexpr size_t q8_gu = ff * (ee / 32) * 34;
    constexpr size_t q8_d = ee * (ff / 32) * 34;

    // Disabled -> never active
    {
        const auto p = plan_mtp_bf16_to_q8(false, 40, n_layer, n_expert, ee, ff, false,
                                           kMtpTypeBF16, bf16_gu, true,
                                           kMtpTypeBF16, bf16_gu, true,
                                           kMtpTypeBF16, bf16_d, true);
        CHECK(!p.active);
    }

    // Trunk layer (il < n_layer) -> NEVER converted even if BF16 and enabled
    {
        const auto p = plan_mtp_bf16_to_q8(true, 39, n_layer, n_expert, ee, ff, false,
                                           kMtpTypeBF16, bf16_gu, true,
                                           kMtpTypeBF16, bf16_gu, true,
                                           kMtpTypeBF16, bf16_d, true);
        CHECK(!p.active);
    }

    // Draft layer (il == n_layer), all-BF16 gated (UD-Q8_K_XL blk.40 shape)
    {
        const auto p = plan_mtp_bf16_to_q8(true, 40, n_layer, n_expert, ee, ff, false,
                                           kMtpTypeBF16, bf16_gu, true,
                                           kMtpTypeBF16, bf16_gu, true,
                                           kMtpTypeBF16, bf16_d, true);
        CHECK(p.active);
        CHECK(p.conv_gate && p.conv_up && p.conv_down);
        CHECK(p.q8_gu_bytes == q8_gu);
        CHECK(p.q8_d_bytes == q8_d);
        CHECK((p.off_gate % 16) == 0);
        CHECK((p.off_up % 16) == 0);
        CHECK((p.off_down % 16) == 0);
        CHECK(p.off_up >= p.off_gate + static_cast<size_t>(n_expert) * q8_gu);
        CHECK(p.off_down >= p.off_up + static_cast<size_t>(n_expert) * q8_gu);
        CHECK(p.total_q8_bytes >= p.off_down + static_cast<size_t>(n_expert) * q8_d);
        CHECK(p.orig_bf16_bytes == static_cast<size_t>(n_expert) * (2 * bf16_gu + bf16_d));
        // 1536 MiB BF16 -> 816 MiB Q8_0
        CHECK(p.orig_bf16_bytes == (size_t(1536) << 20));
        CHECK(p.total_q8_bytes == (size_t(816) << 20));
    }

    // Draft layer ungated (u_bytes == 0)
    {
        const auto p = plan_mtp_bf16_to_q8(true, 40, n_layer, n_expert, ee, ff, true,
                                           kMtpTypeBF16, bf16_gu, true,
                                           kMtpTypeBF16, 0, true,
                                           kMtpTypeBF16, bf16_d, true);
        CHECK(p.active);
        CHECK(p.conv_gate && !p.conv_up && p.conv_down);
        CHECK(p.orig_bf16_bytes == static_cast<size_t>(n_expert) * (bf16_gu + bf16_d));
    }

    // Draft layer partial-BF16 mixed (only down is BF16; gate & up already Q8_0)
    {
        const auto p = plan_mtp_bf16_to_q8(true, 41, n_layer, n_expert, ee, ff, false,
                                           kMtpTypeQ8_0, q8_gu, true,
                                           kMtpTypeQ8_0, q8_gu, true,
                                           kMtpTypeBF16, bf16_d, true);
        CHECK(p.active);
        CHECK(!p.conv_gate && !p.conv_up && p.conv_down);
        CHECK(p.off_down == 0);
        CHECK(p.orig_bf16_bytes == static_cast<size_t>(n_expert) * bf16_d);
    }

    // Draft layer already all-Q8_0 -> inactive
    {
        const auto p = plan_mtp_bf16_to_q8(true, 40, n_layer, n_expert, ee, ff, false,
                                           kMtpTypeQ8_0, q8_gu, true,
                                           kMtpTypeQ8_0, q8_gu, true,
                                           kMtpTypeQ8_0, q8_d, true);
        CHECK(!p.active);
    }

    // Non-multiple-of-32 dims -> inactive
    {
        const auto p1 = plan_mtp_bf16_to_q8(true, 40, n_layer, n_expert, 2040, ff, false,
                                            kMtpTypeBF16, 2040 * ff * 2, true,
                                            kMtpTypeBF16, 2040 * ff * 2, true,
                                            kMtpTypeBF16, ff * 2040 * 2, true);
        CHECK(!p1.active);
        const auto p2 = plan_mtp_bf16_to_q8(true, 40, n_layer, n_expert, ee, 500, false,
                                            kMtpTypeBF16, ee * 500 * 2, true,
                                            kMtpTypeBF16, ee * 500 * 2, true,
                                            kMtpTypeBF16, 500 * ee * 2, true);
        CHECK(!p2.active);
    }
}

}  // namespace

int main() {
    test_env_flag_parsing();
    test_bf16_to_f32();
    test_quant_parity_with_inkling2_ref();
    test_quant_edge_cases();
    test_plan_eligibility_and_layouts();
    if (failed) {
        std::fprintf(stderr, "poly_mtp_bf16_q8_test: %d checks failed\n", failed);
        return 1;
    }
    std::printf("poly_mtp_bf16_q8_test: ok\n");
    return 0;
}
