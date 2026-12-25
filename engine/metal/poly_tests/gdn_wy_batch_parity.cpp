// metal/poly_tests/gdn_wy_batch_parity.cpp - Parity, policy/zero-VRAM gates, fail-closed checks,
// and A-B-A benchmark for opt-in Apple10 batched multi-sequence GDN WY prefill (STRATA_METAL_GDN_WY_BATCH).
//
// Runs live GPU parity on BOTH Apple9 (Metal 4 MPP) and Apple10 via metal_detail::gdn_wy_batch_prefill_raw
// while keeping GdnWyBatchStore at 0 bytes when disabled or on non-Apple10.
#include "test_utils.hpp"
#include "../src/poly/gdn_mpp_v2.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "gdn_state_bf16.hpp"
#include "strata/gpu/metal.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

constexpr struct {
    const char* name;
    uint32_t min_threads;
} kBatchPipelines[] = {
    {"poly_a10_gdn_wy_batch_conv_norm_pack", 32u},
    {"poly_a10_gdn_wy_batch_update_past", 128u},
    {"poly_a10_gdn_wy_batch_prepare_v2", 256u},
    {"poly_a10_gdn_wy_batch_state_scan_v2", 128u},
    {"poly_a10_gdn_wy_batch_out_norm_gate_v2", 128u},
};

struct PolicyOverrideGuard {
    ~PolicyOverrideGuard() {
        md::set_prefill_a10_for_test(-1, -1, false);
        p::metal_prefill_a10_gdn_set_override(-1);
        p::metal_gdn_wy_v3_set_override(-1);
        p::metal_gdn_wy_batch_set_override(-1);
    }
};

std::vector<float> rand_vec(size_t n, std::mt19937& rng, float lo, float hi) {
    std::uniform_real_distribution<float> dist(lo, hi);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

std::vector<uint16_t> pack_bf16_vec(const std::vector<float>& v) {
    std::vector<uint16_t> out(v.size());
    for (size_t i = 0; i < v.size(); ++i) out[i] = p::gdn_f32_to_bf16_rtne(v[i]);
    return out;
}

void poison_buffer(const Buffer& buf, size_t bytes) {
    ck(g::memset_device(buf.ptr, 0xFF, bytes));
}

int compare_exact_bytes(const void* got, const void* ref, size_t bytes, bool is_bf16,
                        const char* label, double* out_max_abs = nullptr) {
    int bad = 0;
    double max_abs = 0.0;
    if (is_bf16) {
        const auto* g16 = static_cast<const uint16_t*>(got);
        const auto* r16 = static_cast<const uint16_t*>(ref);
        const size_t n = bytes / sizeof(uint16_t);
        for (size_t i = 0; i < n; ++i) {
            const uint32_t gu = p::gdn_bf16_to_f32_bits(g16[i]);
            const uint32_t ru = p::gdn_bf16_to_f32_bits(r16[i]);
            float gf = 0.0f, rf = 0.0f;
            std::memcpy(&gf, &gu, sizeof(float));
            std::memcpy(&rf, &ru, sizeof(float));
            if (!std::isfinite(gf) || !std::isfinite(rf)) {
                std::printf("FAIL %s: non-finite BF16 at %zu\n", label, i);
                bad = 1;
                break;
            }
            max_abs = std::max(max_abs, std::fabs(double(gf) - double(rf)));
        }
    } else {
        const auto* gf = static_cast<const float*>(got);
        const auto* rf = static_cast<const float*>(ref);
        const size_t n = bytes / sizeof(float);
        for (size_t i = 0; i < n; ++i) {
            if (!std::isfinite(gf[i]) || !std::isfinite(rf[i])) {
                std::printf("FAIL %s: non-finite FP32 at %zu\n", label, i);
                bad = 1;
                break;
            }
            max_abs = std::max(max_abs, std::fabs(double(gf[i]) - double(rf[i])));
        }
    }
    const bool bitwise_eq = (std::memcmp(got, ref, bytes) == 0);
    if (!bitwise_eq) {
        std::printf("FAIL %s: bitwise mismatch (max_abs=%.3e)\n", label, max_abs);
        bad = 1;
    }
    if (out_max_abs) *out_max_abs = std::max(*out_max_abs, max_abs);
    return bad;
}

int test_policy_and_zero_vram(g::Stream s, bool is_a10) {
    int bad = 0;
    auto expect = [&](bool cond, const char* msg) {
        if (!cond) {
            std::printf("FAIL policy: %s\n", msg);
            ++bad;
        }
    };
    PolicyOverrideGuard guard;

    const size_t init_batch_bytes = md::gdn_wy_batch_store_allocated_bytes();
    expect(init_batch_bytes == 0, "GdnWyBatchStore must start at 0 bytes");

    const int env_batch = md::parse_optional_bool_env("STRATA_METAL_GDN_WY_BATCH");
    if (env_batch < 0) {
        const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
        const bool expect_on = has_m4 && is_a10 && p::metal_prefill_a10_gdn_enabled() &&
                               md::metal_tier_defaults_now().gdn_wy_batch;
        expect(p::metal_gdn_wy_batch_enabled() == expect_on,
               "default STRATA_METAL_GDN_WY_BATCH unset must match tier default");
        md::set_metal_autotune_override_for_test(0);
        expect(!p::metal_gdn_wy_batch_enabled(), "autotune=0 must roll GDN_WY_BATCH back to OFF");
        md::set_metal_autotune_override_for_test(-1);
    }

    // Explicit override=0 must disable everywhere.
    md::set_prefill_a10_for_test(1, -1, true);
    p::metal_prefill_a10_gdn_set_override(1);
    p::metal_gdn_wy_batch_set_override(0);
    expect(!p::metal_gdn_wy_batch_enabled(), "override=0 must disable batch");
    p::warm_gdn_mpp_v2_pipelines();
    expect(md::gdn_wy_batch_store_allocated_bytes() == 0, "override=0 warm must allocate 0 batch bytes");
    expect(!p::metal_gdn_wy_batch_prefill(nullptr, 2, nullptr, nullptr, nullptr, nullptr,
                                          128, 32, 16, 1e-6f, true, s),
           "disabled metal_gdn_wy_batch_prefill must return false");

    // PREFILL_A10=0 or PREFILL_A10_GDN=0 must disable batch even when WY_BATCH=1.
    p::metal_gdn_wy_batch_set_override(1);
    md::set_prefill_a10_for_test(0, -1, false);
    expect(!p::metal_gdn_wy_batch_enabled(), "PREFILL_A10=0 must disable batch");
    md::set_prefill_a10_for_test(1, -1, true);
    p::metal_prefill_a10_gdn_set_override(0);
    expect(!p::metal_gdn_wy_batch_enabled(), "PREFILL_A10_GDN=0 must disable batch");
    p::metal_prefill_a10_gdn_set_override(1);

    const bool has_m4 = (md::mm_backend() == md::MmBackend::Metal4Mpp);
    if (!is_a10) {
        expect(!p::metal_gdn_wy_batch_enabled(),
               "non-Apple10 must keep metal_gdn_wy_batch_enabled() false even with override=1");
        p::warm_gdn_mpp_v2_pipelines();
        expect(md::gdn_wy_batch_store_allocated_bytes() == 0,
               "non-Apple10 must allocate 0 GdnWyBatchStore bytes");
    } else {
        expect(p::metal_gdn_wy_batch_enabled() == has_m4,
               "Apple10 with forced PREFILL_A10=1 + GDN=1 + WY_BATCH=1 must match has_m4");
    }

    // Reset and verify work_bytes math.
    const size_t slot = (md::gdn_mpp_v2_work_bytes(64, 32, 16) + 255ULL) & ~255ULL;
    expect(slot > 0, "slot workspace must be > 0");
    expect(md::gdn_wy_batch_work_bytes(0, 32, 16) == 0, "n_items=0 work_bytes must be 0");
    expect(md::gdn_wy_batch_work_bytes(p::kGdnWyBatchMaxItems + 1, 32, 16) == 0,
           "n_items > max work_bytes must be 0");
    expect(md::gdn_wy_batch_work_bytes(p::kGdnWyBatchMaxItems, 32, 16) ==
               size_t(p::kGdnWyBatchMaxItems) * slot,
           "work_bytes(16) must equal 16 * align256(single_64)");
    expect(md::gdn_wy_batch_store_allocated_bytes() == 0,
           "policy checks must leave GdnWyBatchStore at 0 bytes");

    if (bad == 0) {
        std::printf("PASS policy & zero-VRAM gates (is_apple10=%d, slot_ws=%.2f MiB, max16_ws=%.2f MiB, store_bytes=%zu)\n",
                    int(is_a10), double(slot) / (1024.0 * 1024.0),
                    double(slot * p::kGdnWyBatchMaxItems) / (1024.0 * 1024.0),
                    md::gdn_wy_batch_store_allocated_bytes());
    }
    return bad;
}

int check_compile_batch_pipelines(const md::MetalHwTopo& topo) {
    const std::string& src = md::gdn_mpp_v2_source();
    if (src.empty()) {
        std::printf("FAIL compile: gdn_mpp_v2.metal source is empty\n");
        return 1;
    }
    int bad = 0;
    std::string err;
    for (const auto& spec : kBatchPipelines) {
        auto* pipe = g::metal::pipeline("poly_gdn_mpp_v2", src.c_str(), spec.name, err, /*fast_math=*/false);
        if (!pipe || g::metal::max_threads(pipe) < spec.min_threads) {
            std::printf("FAIL compile %s: pipe=%p max_t=%u need>=%u err=%s\n",
                        spec.name, static_cast<void*>(pipe),
                        pipe ? g::metal::max_threads(pipe) : 0u, spec.min_threads, err.c_str());
            ++bad;
        }
    }
    err.clear();
    auto* pv3 = g::metal::pipeline("poly_gdn_mpp_v2", src.c_str(),
                                   "poly_a10_gdn_wy_batch_state_scan_v3", err, /*fast_math=*/false);
    if (!pv3 || g::metal::max_threads(pv3) < 128u) {
        std::printf("FAIL compile batch_v3: pipe=%p max_t=%u err=%s\n",
                    static_cast<void*>(pv3), pv3 ? g::metal::max_threads(pv3) : 0u, err.c_str());
        ++bad;
    }
    const bool hw_bf16 = topo.is_apple10 || topo.gpu_gen >= 15;
    if (hw_bf16) {
        const std::string bf16_src = std::string("#define STRATA_GDN_BF16 1\n") + src;
        for (const char* fn : {"poly_a10_gdn_wy_batch_state_scan_v2_bf16",
                               "poly_a10_gdn_wy_batch_state_scan_v3_bf16"}) {
            err.clear();
            auto* pb = g::metal::pipeline("poly_gdn_mpp_v2_bf16", bf16_src.c_str(), fn, err, /*fast_math=*/false);
            if (!pb || g::metal::max_threads(pb) < 128u) {
                std::printf("FAIL compile %s: pipe=%p max_t=%u err=%s\n",
                            fn, static_cast<void*>(pb), pb ? g::metal::max_threads(pb) : 0u, err.c_str());
                ++bad;
            }
        }
    }
    if (bad == 0) {
        std::printf("PASS compile-check: 5 base + v3%s batch pipelines compiled\n",
                    hw_bf16 ? " + v2_bf16 + v3_bf16" : " (bf16 skipped)");
    }
    return bad;
}

int test_fail_closed_contracts(g::Stream s) {
    constexpr int kDim = 128;
    constexpr int kKh = 16;
    constexpr int kVh = 32;
    constexpr int kConvDim = (2 * kKh + kVh) * kDim;
    constexpr int kInner = kVh * kDim;
    constexpr int kQkvStride = kConvDim + kInner;
    constexpr int kAbStride = 2 * kVh;
    constexpr int kRows = 28;
    constexpr float eps = 1e-6f;

    Buffer d_qg(size_t(kRows) * size_t(kQkvStride) * 2ULL * sizeof(float));
    Buffer d_ba(size_t(kRows) * size_t(kAbStride) * 2ULL * sizeof(float));
    Buffer d_conv_w(size_t(kConvDim) * 4ULL * sizeof(float));
    Buffer d_dt(size_t(kVh) * sizeof(float));
    Buffer d_a_vec(size_t(kVh) * sizeof(float));
    Buffer d_o_norm(128ULL * sizeof(float));
    Buffer d_past0(size_t(kConvDim) * 3ULL * sizeof(float) + 64ULL);
    Buffer d_past1(size_t(kConvDim) * 3ULL * sizeof(float) + 64ULL);
    Buffer d_state0(size_t(kVh) * 128ULL * 128ULL * sizeof(float) + 64ULL);
    Buffer d_state1(size_t(kVh) * 128ULL * 128ULL * sizeof(float) + 64ULL);
    Buffer d_out0(size_t(kRows) * size_t(kInner) * sizeof(float) + 64ULL);
    Buffer d_out1(size_t(kRows) * size_t(kInner) * sizeof(float) + 64ULL);
    const size_t work_b = md::gdn_wy_batch_work_bytes(2, kVh, kKh);
    Buffer d_work(work_b);

    auto make_item = [&](int off_rows, float* past, float* state, float* out, int rows) {
        const float* qkv = d_qg.as() + size_t(off_rows) * size_t(kQkvStride);
        const float* ba = d_ba.as() + size_t(off_rows) * size_t(kAbStride);
        return p::GdnWyBatchItem{qkv, kQkvStride, qkv + kConvDim, kQkvStride,
                                 ba + kVh, ba, kAbStride, past, state, out, rows};
    };

    int bad = 0;
    auto expect_false = [&](const p::GdnWyBatchItem* items, int n, size_t wb, const char* msg) {
        const bool ok = md::gdn_wy_batch_prefill_raw(items, n, d_conv_w.as(), d_dt.as(), d_a_vec.as(),
                                                     d_o_norm.as(), d_work.ptr, wb,
                                                     kDim, kVh, kKh, eps, true, s, false);
        if (ok) {
            std::printf("FAIL contract: expected false for %s\n", msg);
            ++bad;
        }
    };

    p::GdnWyBatchItem ok_items[2] = {
        make_item(0, d_past0.as(), d_state0.as(), d_out0.as(), kRows),
        make_item(kRows, d_past1.as(), d_state1.as(), d_out1.as(), kRows),
    };
    expect_false(ok_items, 0, work_b, "n_items=0");
    expect_false(ok_items, 1, work_b, "n_items=1");
    expect_false(ok_items, p::kGdnWyBatchMaxItems + 1, work_b, "n_items=17");
    expect_false(ok_items, 2, work_b - 1, "undersized work_bytes");

    {
        p::GdnWyBatchItem it[2] = {ok_items[0], ok_items[1]};
        it[1].rows = 15;
        expect_false(it, 2, work_b, "rows=15");
        it[1].rows = 65;
        expect_false(it, 2, work_b, "rows=65");
    }
    {
        p::GdnWyBatchItem it[2] = {ok_items[0], ok_items[1]};
        it[1].past = it[0].past;
        expect_false(it, 2, work_b, "duplicate past pointer");
        it[1].past = it[0].past + 1;
        expect_false(it, 2, work_b, "overlapping past slice");
    }
    {
        p::GdnWyBatchItem it[2] = {ok_items[0], ok_items[1]};
        it[1].state = it[0].state;
        expect_false(it, 2, work_b, "duplicate state pointer");
        it[1].state = it[0].state + 1;
        expect_false(it, 2, work_b, "overlapping state slice");
    }
    {
        p::GdnWyBatchItem it[2] = {ok_items[0], ok_items[1]};
        it[1].out = d_out1.as() + 1;  // 4-byte aligned, NOT 16-byte aligned
        expect_false(it, 2, work_b, "misaligned out pointer");
    }
    {
        p::GdnWyBatchItem it[2] = {ok_items[0], ok_items[1]};
        it[1].out = it[0].out + 4;  // 16-byte aligned overlap with out[0]
        expect_false(it, 2, work_b, "overlapping out[0]/out[1]");
    }
    {
        p::GdnWyBatchItem it[2] = {ok_items[0], ok_items[1]};
        it[0].past = const_cast<float*>(it[1].qkv_src);
        expect_false(it, 2, work_b, "overlapping past[0]/qkv_src[1]");
    }
    {
        p::GdnWyBatchItem it[2] = {ok_items[0], ok_items[1]};
        it[0].out = static_cast<float*>(d_work.ptr);
        expect_false(it, 2, work_b, "overlapping work/out[0]");
    }

    if (bad == 0) {
        std::printf("PASS fail-closed contract checks (n=0/1/17, rows=15/65, dup/overlap past&state&out&qkv&work, misalign out, ws)\n");
    }
    return bad;
}

struct BatchCaseSpec {
    const char* name;
    std::vector<int> rows;
    bool mixed_strides;
    bool sigmoid_gate;
    bool state_bf16;
    int v3_mode;  // 0 = v2, 1 = v3
    uint32_t seed;
    bool use_public_api = false;
};

int run_batch_parity_case(g::Stream s, const BatchCaseSpec& tc) {
    constexpr int kDim = 128;
    constexpr int kKh = 16;
    constexpr int kVh = 32;
    constexpr int kConvDim = (2 * kKh + kVh) * kDim;
    constexpr int kInner = kVh * kDim;
    constexpr int kQkvStrided = kConvDim + kInner;
    constexpr int kAbStrided = 2 * kVh;
    constexpr float eps = 1e-6f;
    const int n_items = int(tc.rows.size());
    const size_t past_n = size_t(kConvDim) * 3ULL;
    const size_t past_b = past_n * sizeof(float);
    const size_t state_n = size_t(kVh) * 128ULL * 128ULL;
    const size_t state_b = state_n * (tc.state_bf16 ? sizeof(uint16_t) : sizeof(float));

    std::mt19937 rng(tc.seed);
    auto h_conv_w = rand_vec(size_t(kConvDim) * 4ULL, rng, -0.5f, 0.5f);
    auto h_dt = rand_vec(kVh, rng, -0.8f, 0.8f);
    auto h_a_vec = rand_vec(kVh, rng, -0.6f, -0.05f);
    auto h_o_norm = rand_vec(128ULL, rng, 0.5f, 1.6f);
    Buffer d_conv_w(h_conv_w), d_dt(h_dt), d_a_vec(h_a_vec), d_o_norm(h_o_norm);

    // Pack all strided inputs into shared allocations (matching Qwen4::layer_head_pack slicing!).
    size_t total_rows = 0;
    for (int m : tc.rows) total_rows += size_t(m);
    auto h_qg = rand_vec(total_rows * size_t(kQkvStrided), rng, -1.2f, 1.2f);
    auto h_ba = rand_vec(total_rows * size_t(kAbStrided), rng, -2.0f, 2.0f);
    Buffer d_qg(h_qg), d_ba(h_ba);

    const size_t n_vec = static_cast<size_t>(n_items);
    // Packed per-item buffers for mixed-stride coverage.
    std::vector<std::unique_ptr<Buffer>> d_packed_qkv(n_vec);
    std::vector<std::unique_ptr<Buffer>> d_packed_z(n_vec);
    std::vector<std::unique_ptr<Buffer>> d_packed_a(n_vec);
    std::vector<std::unique_ptr<Buffer>> d_packed_b(n_vec);

    Buffer d_out_ref(total_rows * size_t(kInner) * sizeof(float));
    Buffer d_out_got(total_rows * size_t(kInner) * sizeof(float));
    poison_buffer(d_out_ref, total_rows * size_t(kInner) * sizeof(float));
    poison_buffer(d_out_got, total_rows * size_t(kInner) * sizeof(float));

    std::vector<std::unique_ptr<Buffer>> d_past_ref(n_vec), d_past_got(n_vec);
    std::vector<std::unique_ptr<Buffer>> d_state_ref(n_vec), d_state_got(n_vec);
    std::vector<p::GdnWyBatchItem> items_ref(n_vec), items_got(n_vec);
    std::vector<size_t> row_offsets(n_vec, 0);

    size_t r_off = 0;
    for (int i = 0; i < n_items; ++i) {
        const int m = tc.rows[size_t(i)];
        row_offsets[size_t(i)] = r_off;
        auto h_past0 = rand_vec(past_n, rng, -1.0f, 1.0f);
        auto h_state0 = rand_vec(state_n, rng, -0.4f, 0.4f);
        d_past_ref[size_t(i)] = std::make_unique<Buffer>(h_past0);
        d_past_got[size_t(i)] = std::make_unique<Buffer>(h_past0);
        d_state_ref[size_t(i)] = std::make_unique<Buffer>(state_b);
        d_state_got[size_t(i)] = std::make_unique<Buffer>(state_b);
        if (tc.state_bf16) {
            auto h_s16 = pack_bf16_vec(h_state0);
            d_state_ref[size_t(i)]->put(h_s16.data(), state_b);
            d_state_got[size_t(i)]->put(h_s16.data(), state_b);
        } else {
            d_state_ref[size_t(i)]->put(h_state0.data(), state_b);
            d_state_got[size_t(i)]->put(h_state0.data(), state_b);
        }

        const bool use_packed = tc.mixed_strides && ((i & 1) == 1);
        const float* qkv_src = nullptr;
        const float* z_src = nullptr;
        const float* a_src = nullptr;
        const float* b_src = nullptr;
        int qkv_stride = 0, z_stride = 0, ab_stride = 0;
        if (use_packed) {
            d_packed_qkv[size_t(i)] = std::make_unique<Buffer>(rand_vec(size_t(m) * size_t(kConvDim), rng, -1.2f, 1.2f));
            d_packed_z[size_t(i)] = std::make_unique<Buffer>(rand_vec(size_t(m) * size_t(kInner), rng, -1.5f, 1.5f));
            d_packed_a[size_t(i)] = std::make_unique<Buffer>(rand_vec(size_t(m) * size_t(kVh), rng, -2.0f, 2.0f));
            d_packed_b[size_t(i)] = std::make_unique<Buffer>(rand_vec(size_t(m) * size_t(kVh), rng, -2.0f, 2.0f));
            qkv_src = d_packed_qkv[size_t(i)]->as();
            z_src = d_packed_z[size_t(i)]->as();
            a_src = d_packed_a[size_t(i)]->as();
            b_src = d_packed_b[size_t(i)]->as();
            qkv_stride = kConvDim;
            z_stride = kInner;
            ab_stride = kVh;
        } else {
            qkv_src = d_qg.as() + r_off * size_t(kQkvStrided);
            z_src = qkv_src + kConvDim;
            b_src = d_ba.as() + r_off * size_t(kAbStrided);
            a_src = b_src + kVh;
            qkv_stride = kQkvStrided;
            z_stride = kQkvStrided;
            ab_stride = kAbStrided;
        }

        float* out_ref = d_out_ref.as() + r_off * size_t(kInner);
        float* out_got = d_out_got.as() + r_off * size_t(kInner);
        items_ref[size_t(i)] = {qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                                d_past_ref[size_t(i)]->as(), d_state_ref[size_t(i)]->as(), out_ref, m};
        items_got[size_t(i)] = {qkv_src, qkv_stride, z_src, z_stride, a_src, b_src, ab_stride,
                                d_past_got[size_t(i)]->as(), d_state_got[size_t(i)]->as(), out_got, m};
        r_off += size_t(m);
    }

    const size_t ref_ws_b = md::gdn_mpp_v2_work_bytes(64, kVh, kKh);
    const size_t batch_ws_b = md::gdn_wy_batch_work_bytes(n_items, kVh, kKh);
    Buffer d_ref_ws(ref_ws_b);
    Buffer d_batch_ws(batch_ws_b);

    PolicyOverrideGuard guard;
    p::metal_gdn_wy_v3_set_override(tc.v3_mode);

    // Reference: serial single-sequence gdn_mpp_v2_prefill_raw.
    for (int i = 0; i < n_items; ++i) {
        poison_buffer(d_ref_ws, ref_ws_b);
        const auto& it = items_ref[size_t(i)];
        const bool ok = md::gdn_mpp_v2_prefill_raw(
            it.qkv_src, it.qkv_stride, it.z_src, it.z_stride, it.a_src, it.b_src, it.ab_stride,
            d_conv_w.as(), it.past, d_dt.as(), d_a_vec.as(), it.state, d_o_norm.as(), it.out,
            d_ref_ws.ptr, ref_ws_b, kDim, kVh, kKh, it.rows, eps, tc.sigmoid_gate, s, tc.state_bf16);
        if (!ok) {
            std::printf("FAIL %s: serial ref returned false at item %d\n", tc.name, i);
            return 1;
        }
    }
    ck(g::stream_synchronize(s));

    // Candidate: batched launcher (raw or public API).
    bool ok_batch = false;
    if (tc.use_public_api) {
        md::set_prefill_a10_for_test(1, -1, true);
        p::metal_prefill_a10_gdn_set_override(1);
        p::metal_gdn_wy_batch_set_override(1);
        ok_batch = p::metal_gdn_wy_batch_prefill(
            items_got.data(), n_items, d_conv_w.as(), d_dt.as(), d_a_vec.as(), d_o_norm.as(),
            kDim, kVh, kKh, eps, tc.sigmoid_gate, s, tc.state_bf16);
    } else {
        poison_buffer(d_batch_ws, batch_ws_b);
        ok_batch = md::gdn_wy_batch_prefill_raw(
            items_got.data(), n_items, d_conv_w.as(), d_dt.as(), d_a_vec.as(), d_o_norm.as(),
            d_batch_ws.ptr, batch_ws_b, kDim, kVh, kKh, eps, tc.sigmoid_gate, s, tc.state_bf16);
    }
    if (!ok_batch) {
        std::printf("FAIL %s: batch launcher returned false\n", tc.name);
        return 1;
    }
    ck(g::stream_synchronize(s));

    int bad = 0;
    double worst_out = 0.0, worst_past = 0.0, worst_state = 0.0;
    auto all_out_got = d_out_got.read<uint8_t>(total_rows * size_t(kInner) * sizeof(float));
    auto all_out_ref = d_out_ref.read<uint8_t>(total_rows * size_t(kInner) * sizeof(float));
    bad += compare_exact_bytes(all_out_got.data(), all_out_ref.data(), all_out_ref.size(),
                               false, tc.name, &worst_out);

    for (int i = 0; i < n_items; ++i) {
        auto pg = d_past_got[size_t(i)]->read<uint8_t>(past_b);
        auto pr = d_past_ref[size_t(i)]->read<uint8_t>(past_b);
        auto sg = d_state_got[size_t(i)]->read<uint8_t>(state_b);
        auto sr = d_state_ref[size_t(i)]->read<uint8_t>(state_b);
        char lbl[160];
        std::snprintf(lbl, sizeof(lbl), "%s[item%d.past]", tc.name, i);
        bad += compare_exact_bytes(pg.data(), pr.data(), past_b, false, lbl, &worst_past);
        std::snprintf(lbl, sizeof(lbl), "%s[item%d.state]", tc.name, i);
        bad += compare_exact_bytes(sg.data(), sr.data(), state_b, tc.state_bf16, lbl, &worst_state);
    }

    if (bad == 0) {
        std::printf("PASS %-36s B=%2d v%d %-4s %s out_max=%.1e past_max=%.1e state_max=%.1e (bit-exact)\n",
                    tc.name, n_items, tc.v3_mode ? 3 : 2, tc.state_bf16 ? "bf16" : "fp32",
                    tc.sigmoid_gate ? "sig " : "silu", worst_out, worst_past, worst_state);
    }
    return bad;
}

int run_bench(g::Stream s, int v3_mode) {
    constexpr int kDim = 128;
    constexpr int kKh = 16;
    constexpr int kVh = 32;
    constexpr int kRows = 28;
    constexpr int kMaxSeqs = 64;
    constexpr int kConvDim = (2 * kKh + kVh) * kDim;
    constexpr int kInner = kVh * kDim;
    constexpr int kQkvStride = kConvDim + kInner;
    constexpr int kAbStride = 2 * kVh;
    constexpr float eps = 1e-6f;
    constexpr int kWarmup = 3;
    constexpr int kIters = 12;

    const size_t past_n = size_t(kConvDim) * 3ULL;
    const size_t state_n = size_t(kVh) * 128ULL * 128ULL;
    const size_t total_rows = size_t(kMaxSeqs) * size_t(kRows);

    std::mt19937 rng(0xB4C410u + uint32_t(v3_mode));
    Buffer d_qg(rand_vec(total_rows * size_t(kQkvStride), rng, -1.0f, 1.0f));
    Buffer d_ba(rand_vec(total_rows * size_t(kAbStride), rng, -1.5f, 1.5f));
    Buffer d_conv_w(rand_vec(size_t(kConvDim) * 4ULL, rng, -0.4f, 0.4f));
    Buffer d_dt(rand_vec(kVh, rng, -0.5f, 0.5f));
    Buffer d_a_vec(rand_vec(kVh, rng, -0.6f, -0.05f));
    Buffer d_o_norm(rand_vec(128ULL, rng, 0.6f, 1.4f));
    Buffer d_out(total_rows * size_t(kInner) * sizeof(float));
    Buffer d_past(size_t(kMaxSeqs) * past_n * sizeof(float));
    Buffer d_state(size_t(kMaxSeqs) * state_n * sizeof(float));
    ck(g::memset_device(d_past.ptr, 0, size_t(kMaxSeqs) * past_n * sizeof(float)));
    ck(g::memset_device(d_state.ptr, 0, size_t(kMaxSeqs) * state_n * sizeof(float)));

    std::vector<p::GdnWyBatchItem> items(kMaxSeqs);
    for (int i = 0; i < kMaxSeqs; ++i) {
        const size_t r_off = size_t(i) * size_t(kRows);
        const float* qkv = d_qg.as() + r_off * size_t(kQkvStride);
        const float* ba = d_ba.as() + r_off * size_t(kAbStride);
        items[size_t(i)] = {
            qkv, kQkvStride, qkv + kConvDim, kQkvStride, ba + kVh, ba, kAbStride,
            d_past.as() + size_t(i) * past_n,
            d_state.as() + size_t(i) * state_n,
            d_out.as() + r_off * size_t(kInner),
            kRows,
        };
    }

    const size_t single_ws_b = md::gdn_mpp_v2_work_bytes(64, kVh, kKh);
    const size_t batch_ws_b = md::gdn_wy_batch_work_bytes(p::kGdnWyBatchMaxItems, kVh, kKh);
    Buffer d_single_ws(single_ws_b);
    Buffer d_batch_ws(batch_ws_b);

    PolicyOverrideGuard guard;
    p::metal_gdn_wy_v3_set_override(v3_mode);

    auto run_serial = [&](int count) {
        for (int i = 0; i < count; ++i) {
            const auto& it = items[size_t(i)];
            if (!md::gdn_mpp_v2_prefill_raw(it.qkv_src, it.qkv_stride, it.z_src, it.z_stride,
                                            it.a_src, it.b_src, it.ab_stride, d_conv_w.as(), it.past,
                                            d_dt.as(), d_a_vec.as(), it.state, d_o_norm.as(), it.out,
                                            d_single_ws.ptr, single_ws_b, kDim, kVh, kKh, it.rows,
                                            eps, true, s, false)) {
                throw std::runtime_error("bench serial failed");
            }
        }
    };
    auto run_batched = [&](int count) {
        for (int base = 0; base < count; base += p::kGdnWyBatchMaxItems) {
            const int n = std::min(p::kGdnWyBatchMaxItems, count - base);
            if (!md::gdn_wy_batch_prefill_raw(items.data() + base, n, d_conv_w.as(), d_dt.as(), d_a_vec.as(),
                                              d_o_norm.as(), d_batch_ws.ptr, batch_ws_b, kDim, kVh, kKh,
                                              eps, true, s, false)) {
                throw std::runtime_error("bench batch failed");
            }
        }
    };

    auto time_fn = [&](auto&& fn) -> double {
        for (int i = 0; i < kWarmup; ++i) fn();
        ck(g::stream_synchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < kIters; ++i) fn();
        ck(g::stream_synchronize(s));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(kIters);
    };

    // Pre-fault both paths once before timing.
    run_serial(kMaxSeqs);
    run_batched(kMaxSeqs);
    ck(g::stream_synchronize(s));

    for (int count : {16, 64}) {
        const double ser_a = time_fn([&]() { run_serial(count); });
        const double bat = time_fn([&]() { run_batched(count); });
        const double ser_b = time_fn([&]() { run_serial(count); });
        const double ser_avg = 0.5 * (ser_a + ser_b);
        const double speedup = ser_avg / bat;
        const int batches = (count + p::kGdnWyBatchMaxItems - 1) / p::kGdnWyBatchMaxItems;
        std::printf("BENCH v%d %dx (m=%d, %dx%d): serial_A=%.3f ms batch=%.3f ms serial_B=%.3f ms -> "
                    "serial=%.3f ms batch=%.3f ms speedup=%.2fx\n",
                    v3_mode ? 3 : 2, count, kRows, batches, count / batches,
                    ser_a, bat, ser_b, ser_avg, bat, speedup);
        std::printf("JSON_SUMMARY: {\"mode\":\"v%d\",\"seqs\":%d,\"rows\":%d,\"batches\":%d,"
                    "\"serial_a_ms\":%.4f,\"serial_b_ms\":%.4f,\"serial_ms\":%.4f,\"batch_ms\":%.4f,\"speedup\":%.4f}\n",
                    v3_mode ? 3 : 2, count, kRows, batches, ser_a, ser_b, ser_avg, bat, speedup);
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    bool do_bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--bench") do_bench = true;
    }

    g::metal::set_optimize(true);
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    const auto& topo = md::hw_topo();
    const bool hw_bf16 = topo.is_apple10 || topo.gpu_gen >= 15;
    std::printf("gdn_wy_batch_parity: device=%s is_apple10=%d gpu_cores=%d gpu_gen=%d\n",
                topo.device_name.c_str(), int(topo.is_apple10), topo.gpu_cores, topo.gpu_gen);

    int bad = 0;
    bad += test_policy_and_zero_vram(s, topo.is_apple10);
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }

    bad += check_compile_batch_pipelines(topo);
    if (bad == 0) {
        bad += test_fail_closed_contracts(s);
    }

    if (bad == 0) {
        std::vector<BatchCaseSpec> cases = {
            {"b2_m28_v2_fp32",        {28, 28},                         false, true,  false, 0, 7001},
            {"b4_m28_v2_fp32",        {28, 28, 28, 28},                 false, true,  false, 0, 7002},
            {"b8_m28_v2_fp32",        std::vector<int>(8, 28),          false, true,  false, 0, 7003},
            {"b16_m28_v2_fp32",       std::vector<int>(16, 28),         false, true,  false, 0, 7004},
            {"b2_m28_v3_fp32",        {28, 28},                         false, true,  false, 1, 7011},
            {"b4_m28_v3_fp32",        {28, 28, 28, 28},                 false, true,  false, 1, 7012},
            {"b8_m28_v3_fp32",        std::vector<int>(8, 28),          false, true,  false, 1, 7013},
            {"b16_m28_v3_fp32",       std::vector<int>(16, 28),         false, true,  false, 1, 7014},
            {"b6_mixed_rows_v2_sig",  {16, 17, 25, 29, 32, 64},         true,  true,  false, 0, 7021},
            {"b6_mixed_rows_v3_sig",  {16, 17, 25, 29, 32, 64},         true,  true,  false, 1, 7022},
            {"b6_mixed_rows_v2_silu", {16, 17, 25, 29, 32, 64},         true,  false, false, 0, 7023},
            {"b6_mixed_rows_v3_silu", {16, 17, 25, 29, 32, 64},         true,  false, false, 1, 7024},
        };
        if (hw_bf16) {
            cases.push_back({"b4_mixed_v2_bf16_sig", {16, 25, 29, 64}, true, true, true, 0, 7031});
            cases.push_back({"b4_mixed_v3_bf16_sig", {16, 25, 29, 64}, true, true, true, 1, 7032});
        }
        if (topo.is_apple10) {
            cases.push_back({"b4_public_api_v3_fp32",  {16, 25, 29, 64},         false, true, false, 1, 7041, true});
            cases.push_back({"b16_public_api_v3_fp32", std::vector<int>(16, 28), false, true, false, 1, 7042, true});
            if (hw_bf16) {
                cases.push_back({"b4_public_api_v2_bf16", {16, 25, 29, 64}, false, true, true, 0, 7043, true});
            }
        }
        for (const auto& tc : cases) {
            bad += run_batch_parity_case(s, tc);
        }
        if (!topo.is_apple10 && md::gdn_wy_batch_store_allocated_bytes() != 0) {
            std::printf("FAIL zero-VRAM: non-Apple10 parity allocated %zu GdnWyBatchStore bytes\n",
                        md::gdn_wy_batch_store_allocated_bytes());
            ++bad;
        }
    }

    if (bad == 0 && do_bench) {
        bad += run_bench(s, 1);
        bad += run_bench(s, 0);
    }

    ck(g::stream_destroy(s));
    if (bad != 0) {
        std::printf("FAILED: %d error(s)\n", bad);
        return 1;
    }
    std::printf("ALL PASSED\n");
    return 0;
}
