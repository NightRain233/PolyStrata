// metal/poly_tests/mpp_prefill_parity.cpp - Parity tests for Apple10 Metal 4 MPP COOP_K4 kernels:
//  1) COOP_K4 probe & explicit =0 rollback checks (skips COOP_K4-only subtests cleanly on Apple9/M4).
//  2) Direct-dequant COOP_K4 verify/batch Q8_1 GEMM (poly_mm_k4_q8): all 17 quant types, rows 4..16,
//     odd outputs, single / mmvq_indexed / native_mmvq_many_rows (kind==9), plus Metal Graph capture+replay.
//  3) Direct-dequant COOP_K4 dense FP16 GEMM (poly_mm_k4_f16 via Mmq::mul): all 17 types, short-prompt
//     rows=57, odd outputs, contiguous + scattered ids + non-tight ld.
//  4) Zero-sync GPU-planned MoE (metal_moe_mpp_run & metal_moe_mpp_verify_run): all 17 quant types,
//     mixed gu_type != d_type, MS=1 & MS=4, skewed/empty experts, finite & inf clamp, non-contiguous
//     permuted d_slots_ with register_indirect, plus Metal Graph capture+replay.
//  5) QSA batch MPP (q4_qsa_attend_batch_mpp): Q8_0 & FP16, G in {4, 8, 16}, n_ids in {0, 17, 64, 130, 512},
//     ring=0 & ring>0, k_cs != v_cs.
//  6) Flash256 batch MPP (poly_flash_256_mpp): Q8_0 & FP16, per in {1, 3, 4, 8, 16}, rows in {17, 37, 70},
//     window, ring, whole, ml_out.
#include "test_utils.hpp"
#include "mmq.hpp"
#include "qwen4_kernels.hpp"
#include "../src/poly/moe_mpp.hpp"
#include "../src/poly/quantized.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/poly/kernels.hpp"
#include "strata/quant/dequant.hpp"
#include "strata/quant/types.hpp"

#include "ggml.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <memory>
#include <random>
#include <string>
#include <vector>

namespace k = strata::kernels;
namespace p = strata::poly;
namespace q = strata::quant;

namespace {

constexpr int kNvfp4Type = 40;

struct QuantMatrix {
    std::vector<uint8_t> raw;
    std::vector<float> fp32;
    size_t row_bytes = 0;
};

QuantMatrix make_quant_matrix(int type, int rows, int ni, std::mt19937& rng, float scale = 0.6f) {
    QuantMatrix out;
    out.row_bytes = q::row_bytes(type, ni);
    if (type == kNvfp4Type) {
        const size_t nblk = static_cast<size_t>(rows) * static_cast<size_t>(ni / 64);
        out.raw.resize(nblk * 36ULL);
        for (size_t i = 0; i < out.raw.size(); ++i) {
            const size_t at = i % 36ULL;
            // Scale codes 0x20..0x3F (1/8..15/16) keep weights well-scaled for parity checks.
            out.raw[i] = static_cast<uint8_t>(at < 4ULL ? (0x20u + (rng() & 0x1Fu)) : (rng() & 0xFFu));
        }
        out.fp32.resize(static_cast<size_t>(rows) * static_cast<size_t>(ni));
        for (int r = 0; r < rows; ++r) {
            if (!q::dequant_row(q::Type::NVFP4, out.raw.data() + static_cast<size_t>(r) * out.row_bytes,
                                out.fp32.data() + static_cast<size_t>(r) * static_cast<size_t>(ni), ni)) {
                throw std::runtime_error("NVFP4 dequant_row failed");
            }
        }
        return out;
    }
    const auto gt = static_cast<ggml_type>(type);
    ggml_quantize_init(gt);
    std::vector<float> src(static_cast<size_t>(rows) * static_cast<size_t>(ni));
    std::uniform_real_distribution<float> dist(-scale, scale);
    for (float& v : src) v = dist(rng);
    std::vector<float> imp(static_cast<size_t>(ni), 1.0f);
    out.raw.resize(static_cast<size_t>(rows) * out.row_bytes);
    ggml_quantize_chunk(gt, src.data(), out.raw.data(), 0, rows, ni, imp.data());
    out.fp32.resize(src.size());
    ggml_get_type_traits(gt)->to_float(out.raw.data(), out.fp32.data(), out.fp32.size());
    return out;
}

const char* type_label(int type) {
    if (type == kNvfp4Type) return "nvfp4";
    return ggml_type_name(static_cast<ggml_type>(type));
}

std::vector<float> decode_q8_1_as_f16(const Buffer& qbuf, int ni, int rows) {
    const size_t nbytes = k::native_q8_1_bytes(ni, rows);
    const auto bytes = qbuf.read<uint8_t>(nbytes);
    std::vector<float> out(static_cast<size_t>(rows) * static_cast<size_t>(ni));
    const size_t row_b = k::native_q8_1_bytes(ni);
    for (int r = 0; r < rows; ++r) {
        const uint8_t* rb = bytes.data() + static_cast<size_t>(r) * row_b;
        for (int b = 0; b < ni / 32; ++b) {
            const uint8_t* blk = rb + static_cast<size_t>(b) * 36ULL;
            _Float16 d_h{};
            std::memcpy(&d_h, blk, 2);
            const float d = static_cast<float>(d_h);
            const auto* qs = reinterpret_cast<const int8_t*>(blk + 4);
            for (int i = 0; i < 32; ++i) {
                const float v = std::clamp(static_cast<float>(qs[i]) * d, -65504.0f, 65504.0f);
                out[static_cast<size_t>(r) * static_cast<size_t>(ni) + static_cast<size_t>(b * 32 + i)] =
                    static_cast<float>(static_cast<_Float16>(v));
            }
        }
    }
    return out;
}

std::vector<float> cpu_gemm_f16w(const std::vector<float>& w_f32, const std::vector<float>& x_f16,
                                 int rows, int no, int ni, const int32_t* row_ids = nullptr,
                                 const int32_t* out_ids = nullptr, int ld = 0) {
    const int stride = ld > 0 ? ld : no;
    std::vector<float> ref(static_cast<size_t>(rows) * static_cast<size_t>(stride), 0.0f);
    for (int r = 0; r < rows; ++r) {
        const int dst_r = out_ids ? out_ids[r] : r;
        for (int o = 0; o < no; ++o) {
            const int src_o = row_ids ? row_ids[o] : o;
            double acc = 0.0;
            for (int i = 0; i < ni; ++i) {
                const float wh = static_cast<float>(static_cast<_Float16>(
                    w_f32[static_cast<size_t>(src_o) * static_cast<size_t>(ni) + static_cast<size_t>(i)]));
                acc += static_cast<double>(wh) *
                       static_cast<double>(x_f16[static_cast<size_t>(r) * static_cast<size_t>(ni) + static_cast<size_t>(i)]);
            }
            ref[static_cast<size_t>(dst_r) * static_cast<size_t>(stride) + static_cast<size_t>(o)] =
                static_cast<float>(acc);
        }
    }
    return ref;
}

int test_verify_q8(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int all_types[17] = {2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, kNvfp4Type};

    // 1) All 17 quant types at odd output count (63) and rows=12 (exercises >8 chunking + COOP_K4 W8<F>).
    for (int type : all_types) {
        const int ni = 256, no = 63, rows = 12;
        auto wm = make_quant_matrix(type, no, ni, rng);
        auto x = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.5f);
        Buffer dw(wm.raw.size()), dx(x), qx(k::native_q8_1_bytes(ni, rows)),
            dy(static_cast<size_t>(rows) * static_cast<size_t>(no) * 4ULL);
        dw.put(wm.raw.data(), wm.raw.size());
        k::native_quantize_q8_1(dx.as(), qx.ptr, ni, rows, s);
        k::native_mmvq(type, dw.ptr, qx.ptr, dy.as(), ni, no, rows, s);
        ck(g::stream_synchronize(s));
        auto xq = decode_q8_1_as_f16(qx, ni, rows);
        auto ref = cpu_gemm_f16w(wm.fp32, xq, rows, no, ni);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_q8 %s rows=%d no=%d", type_label(type), rows, no);
        bad += compare(dy.read(ref.size()), ref, lbl, 3e-3f);
    }

    // 2) Tile-shape sweep: TN=16 SG=1 (no=5), TN=16 SG=2 (no=1025), TN=32 SG=2 (no=2049), rows in {4,5,8,12,16}.
    for (int type : {8, 12, 13, 18, 21}) {
        const int ni = 256;
        for (int no : {5, 1025, 2049}) {
            auto wm = make_quant_matrix(type, no, ni, rng);
            Buffer dw(wm.raw.size());
            dw.put(wm.raw.data(), wm.raw.size());
            for (int rows : {4, 5, 8, 12, 16}) {
                auto x = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.45f);
                Buffer dx(x), qx(k::native_q8_1_bytes(ni, rows)),
                    dy(static_cast<size_t>(rows) * static_cast<size_t>(no) * 4ULL);
                k::native_quantize_q8_1(dx.as(), qx.ptr, ni, rows, s);
                k::native_mmvq(type, dw.ptr, qx.ptr, dy.as(), ni, no, rows, s);
                ck(g::stream_synchronize(s));
                auto xq = decode_q8_1_as_f16(qx, ni, rows);
                auto ref = cpu_gemm_f16w(wm.fp32, xq, rows, no, ni);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_q8_sweep %s r=%d no=%d", type_label(type), rows, no);
                bad += compare(dy.read(ref.size()), ref, lbl, 3e-3f);
            }
        }
    }

    // 3) mmvq_indexed (row_ids) + native_mmvq_many_rows (kind==9) + Metal Graph/ICB capture & replay.
    for (int type : {8, 12, 13, 14, 18}) {
        const int ni = 256, total_w = 256, no_idx = 67;
        auto wm = make_quant_matrix(type, total_w, ni, rng);
        std::vector<int32_t> rids(static_cast<size_t>(no_idx));
        for (int i = 0; i < no_idx; ++i) rids[static_cast<size_t>(i)] = (i * 37 + 11) % total_w;
        Buffer dw(wm.raw.size()), drids(static_cast<size_t>(no_idx) * 4ULL);
        dw.put(wm.raw.data(), wm.raw.size());
        drids.put(rids.data(), static_cast<size_t>(no_idx) * 4ULL);

        for (int rows : {8, 12}) {
            auto x = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.5f);
            Buffer dx(x), qx(k::native_q8_1_bytes(ni, rows)),
                dy(static_cast<size_t>(rows) * static_cast<size_t>(no_idx) * 4ULL);
            k::native_quantize_q8_1(dx.as(), qx.ptr, ni, rows, s);
            ck(g::stream_synchronize(s));

            // Capture and replay mmvq_indexed in a Metal Graph.
            ck(g::begin_capture(s));
            p::mmvq_indexed(type, dw.ptr, drids.as<int32_t>(), qx.ptr, dy.as(), ni, no_idx, rows, s);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);

            auto xq = decode_q8_1_as_f16(qx, ni, rows);
            auto ref = cpu_gemm_f16w(wm.fp32, xq, rows, no_idx, ni, rids.data());
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_q8_idx_graph %s r=%d", type_label(type), rows);
            bad += compare(dy.read(ref.size()), ref, lbl, 3e-3f);
        }

        // native_mmvq_many_rows (kind==9) with 3 matrices of heterogeneous sizes, captured in Metal Graph.
        const int nos[3] = {37, 1025, 2051};
        auto m0 = make_quant_matrix(type, nos[0], ni, rng);
        auto m1 = make_quant_matrix(type, nos[1], ni, rng);
        auto m2 = make_quant_matrix(type, nos[2], ni, rng);
        Buffer dw0(m0.raw.size()), dw1(m1.raw.size()), dw2(m2.raw.size());
        dw0.put(m0.raw.data(), m0.raw.size());
        dw1.put(m1.raw.data(), m1.raw.size());
        dw2.put(m2.raw.data(), m2.raw.size());
        for (int rows : {4, 8, 12, 16}) {
            auto x0 = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.4f);
            auto x1 = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.5f);
            auto x2 = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.35f);
            Buffer dx0(x0), dx1(x1), dx2(x2);
            Buffer q0(k::native_q8_1_bytes(ni, rows)), q1(k::native_q8_1_bytes(ni, rows)), q2(k::native_q8_1_bytes(ni, rows));
            Buffer y0(static_cast<size_t>(rows) * static_cast<size_t>(nos[0]) * 4ULL);
            Buffer y1(static_cast<size_t>(rows) * static_cast<size_t>(nos[1]) * 4ULL);
            Buffer y2(static_cast<size_t>(rows) * static_cast<size_t>(nos[2]) * 4ULL);
            k::native_quantize_q8_1(dx0.as(), q0.ptr, ni, rows, s);
            k::native_quantize_q8_1(dx1.as(), q1.ptr, ni, rows, s);
            k::native_quantize_q8_1(dx2.as(), q2.ptr, ni, rows, s);
            ck(g::stream_synchronize(s));

            k::NativeMmvqMany many{};
            many.count = 3;
            many.w[0] = dw0.ptr; many.x_q8_1[0] = q0.ptr; many.y[0] = y0.as(); many.n_out[0] = nos[0];
            many.w[1] = dw1.ptr; many.x_q8_1[1] = q1.ptr; many.y[1] = y1.as(); many.n_out[1] = nos[1];
            many.w[2] = dw2.ptr; many.x_q8_1[2] = q2.ptr; many.y[2] = y2.as(); many.n_out[2] = nos[2];

            if (!k::native_mmvq_many_rows_fits(type, many, ni, rows)) {
                std::printf("FAIL: native_mmvq_many_rows_fits returned false for %s r=%d\n", type_label(type), rows);
                ++bad;
                continue;
            }
            ck(g::begin_capture(s));
            k::native_mmvq_many_rows(type, many, ni, rows, s);
            g::Graph gr{};
            ck(g::end_capture(s, &gr));
            g::GraphExec ex{};
            ck(g::graph_instantiate(&ex, gr));
            ck(g::graph_launch(ex, s));
            ck(g::stream_synchronize(s));
            g::graph_exec_destroy(ex);
            g::graph_destroy(gr);

            auto r0 = cpu_gemm_f16w(m0.fp32, decode_q8_1_as_f16(q0, ni, rows), rows, nos[0], ni);
            auto r1 = cpu_gemm_f16w(m1.fp32, decode_q8_1_as_f16(q1, ni, rows), rows, nos[1], ni);
            auto r2 = cpu_gemm_f16w(m2.fp32, decode_q8_1_as_f16(q2, ni, rows), rows, nos[2], ni);
            char lbl[96];
            std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_q8_many %s r=%d [0]", type_label(type), rows);
            bad += compare(y0.read(r0.size()), r0, lbl, 3e-3f);
            std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_q8_many %s r=%d [1]", type_label(type), rows);
            bad += compare(y1.read(r1.size()), r1, lbl, 3e-3f);
            std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_q8_many %s r=%d [2]", type_label(type), rows);
            bad += compare(y2.read(r2.size()), r2, lbl, 3e-3f);
        }
    }
    return bad;
}

int test_dense_f16(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const int all_types[17] = {2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, kNvfp4Type};
    p::Mmq mmq;

    // 1) All 17 quant types on the exact 57-tok short-prompt shape (MS=4, odd tail row 57, odd no=63).
    for (int type : all_types) {
        const int ni = 256, no = 63, rows = 57;
        auto wm = make_quant_matrix(type, no, ni, rng);
        auto x = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.5f);
        std::vector<float> x_h(x.size());
        for (size_t i = 0; i < x.size(); ++i) x_h[i] = static_cast<float>(static_cast<_Float16>(x[i]));
        Buffer dw(wm.raw.size()), dx(x), xq(p::Mmq::q8_bytes(rows, ni)),
            dy(static_cast<size_t>(rows) * static_cast<size_t>(no) * 4ULL);
        dw.put(wm.raw.data(), wm.raw.size());
        p::Mmq::quantize(dx.as(), nullptr, xq.ptr, type, ni, ni, rows, s);
        mmq.mul(dw.ptr, type, no, ni, 0, 1, xq.ptr, nullptr, nullptr, rows, rows, dy.as(), no, s);
        ck(g::stream_synchronize(s));
        auto ref = cpu_gemm_f16w(wm.fp32, x_h, rows, no, ni);
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_f16 %s r=%d no=%d", type_label(type), rows, no);
        bad += compare(dy.read(ref.size()), ref, lbl, 2e-3f);
    }

    // 2) MS=1 (rows=4), MS=2 (rows=29), MS=4 (rows=57, 128) + scattered ids + non-tight ld + large no (2080).
    for (int type : {8, 12, 18}) {
        const int ni = 256;
        for (int no : {5, 1536, 2080}) {
            auto wm = make_quant_matrix(type, no, ni, rng);
            Buffer dw(wm.raw.size());
            dw.put(wm.raw.data(), wm.raw.size());
            for (int rows : {4, 29, 57, 128}) {
                const bool use_ids = (rows == 29 || rows == 57);
                const int ld = (use_ids || rows == 128) ? (no + 7) : no;
                auto x = values(static_cast<size_t>(rows) * static_cast<size_t>(ni), 0.45f);
                std::vector<float> x_h(x.size());
                for (size_t i = 0; i < x.size(); ++i) x_h[i] = static_cast<float>(static_cast<_Float16>(x[i]));
                std::vector<int32_t> ids(static_cast<size_t>(rows));
                for (int r = 0; r < rows; ++r) ids[static_cast<size_t>(r)] = rows - 1 - r;
                Buffer dx(x), xq(p::Mmq::q8_bytes(rows, ni)),
                    dy(static_cast<size_t>(rows) * static_cast<size_t>(ld) * 4ULL),
                    dids(static_cast<size_t>(rows) * 4ULL);
                dids.put(ids.data(), static_cast<size_t>(rows) * 4ULL);
                ck(g::memset_async(dy.ptr, 0, static_cast<size_t>(rows) * static_cast<size_t>(ld) * 4ULL, s));
                p::Mmq::quantize(dx.as(), nullptr, xq.ptr, type, ni, ni, rows, s);
                mmq.mul(dw.ptr, type, no, ni, 0, 1, xq.ptr, nullptr, use_ids ? dids.as<int32_t>() : nullptr,
                        rows, rows, dy.as(), ld, s);
                ck(g::stream_synchronize(s));
                auto ref = cpu_gemm_f16w(wm.fp32, x_h, rows, no, ni, nullptr, use_ids ? ids.data() : nullptr, ld);
                char lbl[96];
                std::snprintf(lbl, sizeof(lbl), "poly_mm_k4_f16_cfg %s r=%d no=%d%s",
                              type_label(type), rows, no, use_ids ? " ids+ld" : "");
                bad += compare(dy.read(ref.size()), ref, lbl, 2e-3f);
            }
        }
    }
    return bad;
}

int run_moe_case(g::Stream s, std::mt19937& rng, int gu_type, int d_type,
                 int n_expert, int n_used, int n_embd, int n_ff, int n,
                 float clamp_limit, bool skewed, bool use_verify, bool graph_replay, const char* tag) {
    const size_t gu_bytes = q::row_bytes(gu_type, n_embd) * static_cast<size_t>(n_ff);
    const size_t d_bytes = q::row_bytes(d_type, n_ff) * static_cast<size_t>(n_embd);
    const size_t up_off = gu_bytes;
    const size_t down_off = 2ULL * gu_bytes;
    const size_t expert_bytes = down_off + d_bytes;

    // Build separate per-expert slabs in non-contiguous permuted allocation order to verify table[e] + register_indirect.
    std::vector<std::unique_ptr<Buffer>> expert_bufs;
    expert_bufs.reserve(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> g_ref(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> u_ref(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> d_ref(static_cast<size_t>(n_expert));

    // Only synthesize distinct weights for active experts + a few extras to keep test runtime brisk for n_expert=256.
    std::vector<int32_t> ids(static_cast<size_t>(n) * static_cast<size_t>(n_used));
    std::vector<bool> used_e(static_cast<size_t>(n_expert), false);
    for (int t = 0; t < n; ++t) {
        for (int k_i = 0; k_i < n_used; ++k_i) {
            int e = 0;
            if (skewed) {
                // 90% concentrated on hot expert 3 (or 3 + k_i for distinct picks per token), leaving most experts empty.
                e = (t % 10 != 0) ? ((3 + k_i) % n_expert) : ((t * 17 + k_i * 31) % n_expert);
            } else {
                e = (t * 7 + k_i * 29 + (t / 13)) % n_expert;
            }
            ids[static_cast<size_t>(t) * static_cast<size_t>(n_used) + static_cast<size_t>(k_i)] = e;
            used_e[static_cast<size_t>(e)] = true;
        }
    }

    auto proto_g = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
    auto proto_u = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
    auto proto_d = make_quant_matrix(d_type, n_embd, n_ff, rng, 0.35f);
    std::vector<uint8_t> proto_blob(expert_bytes);
    std::memcpy(proto_blob.data(), proto_g.raw.data(), gu_bytes);
    std::memcpy(proto_blob.data() + up_off, proto_u.raw.data(), gu_bytes);
    std::memcpy(proto_blob.data() + down_off, proto_d.raw.data(), d_bytes);

    std::vector<const void*> h_table(static_cast<size_t>(n_expert), nullptr);
    int distinct_made = 0;
    for (int e = 0; e < n_expert; ++e) {
        expert_bufs.push_back(std::make_unique<Buffer>(expert_bytes));
        if (used_e[static_cast<size_t>(e)] && distinct_made < 24) {
            auto gm = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
            auto um = make_quant_matrix(gu_type, n_ff, n_embd, rng, 0.35f);
            auto dm = make_quant_matrix(d_type, n_embd, n_ff, rng, 0.35f);
            std::vector<uint8_t> blob(expert_bytes);
            std::memcpy(blob.data(), gm.raw.data(), gu_bytes);
            std::memcpy(blob.data() + up_off, um.raw.data(), gu_bytes);
            std::memcpy(blob.data() + down_off, dm.raw.data(), d_bytes);
            expert_bufs.back()->put(blob.data(), expert_bytes);
            g_ref[static_cast<size_t>(e)] = std::move(gm.fp32);
            u_ref[static_cast<size_t>(e)] = std::move(um.fp32);
            d_ref[static_cast<size_t>(e)] = std::move(dm.fp32);
            ++distinct_made;
        } else {
            expert_bufs.back()->put(proto_blob.data(), expert_bytes);
            g_ref[static_cast<size_t>(e)] = proto_g.fp32;
            u_ref[static_cast<size_t>(e)] = proto_u.fp32;
            d_ref[static_cast<size_t>(e)] = proto_d.fp32;
        }
    }
    // Permute table slots so expert index order != allocation order.
    for (int e = 0; e < n_expert; ++e) {
        const int phys = (e * 13 + 5) % n_expert;
        h_table[static_cast<size_t>(e)] = expert_bufs[static_cast<size_t>(phys)]->ptr;
    }
    // Remap reference vectors to match permuted physical buffers.
    std::vector<std::vector<float>> g_map(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> u_map(static_cast<size_t>(n_expert));
    std::vector<std::vector<float>> d_map(static_cast<size_t>(n_expert));
    for (int e = 0; e < n_expert; ++e) {
        const int phys = (e * 13 + 5) % n_expert;
        g_map[static_cast<size_t>(e)] = g_ref[static_cast<size_t>(phys)];
        u_map[static_cast<size_t>(e)] = u_ref[static_cast<size_t>(phys)];
        d_map[static_cast<size_t>(e)] = d_ref[static_cast<size_t>(phys)];
    }

    Buffer d_table(static_cast<size_t>(n_expert) * sizeof(void*));
    d_table.put(h_table.data(), static_cast<size_t>(n_expert) * sizeof(void*));
    ck(g::metal::register_indirect(d_table.ptr, h_table.data(), h_table.size()));

    auto xn = values(static_cast<size_t>(n) * static_cast<size_t>(n_embd), 0.5f);
    Buffer d_xn(xn), d_ids(ids.size() * 4ULL),
        d_dx(static_cast<size_t>(n) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd) * 4ULL);
    d_ids.put(ids.data(), ids.size() * 4ULL);
    ck(g::memset_async(d_dx.ptr, 0xA5,
                       static_cast<size_t>(n) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd) * 4ULL, s));
    ck(g::stream_synchronize(s));

    auto launch = [&]() -> bool {
        if (use_verify) {
            return p::metal_moe_mpp_verify_run(d_table.as<const void*>(), gu_type, d_type, up_off, down_off,
                                               n_expert, n_used, n_embd, n_ff, n, clamp_limit,
                                               d_xn.as(), d_ids.as<int32_t>(), d_dx.as(), s);
        }
        return p::metal_moe_mpp_run(d_table.as<const void*>(), gu_type, d_type, up_off, down_off,
                                    n_expert, n_used, n_embd, n_ff, n, clamp_limit,
                                    d_xn.as(), d_ids.as<int32_t>(), d_dx.as(), s);
    };

    bool ok = false;
    if (graph_replay) {
        ck(g::begin_capture(s));
        ok = launch();
        g::Graph gr{};
        ck(g::end_capture(s, &gr));
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    } else {
        ok = launch();
        ck(g::stream_synchronize(s));
    }
    if (!ok) {
        std::printf("FAIL %s: metal_moe_mpp%s returned false\n", tag, use_verify ? "_verify_run" : "_run");
        return 1;
    }

    // Exact CPU reference matching FP16 activation + FP16 weight + FP16 post-SwiGLU hs + FP32 accumulation.
    const bool do_clamp = (clamp_limit > 0.0f && std::isfinite(clamp_limit));
    std::vector<float> ref(static_cast<size_t>(n) * static_cast<size_t>(n_used) * static_cast<size_t>(n_embd), 0.0f);
    std::vector<float> xh(static_cast<size_t>(n_embd));
    std::vector<float> hh(static_cast<size_t>(n_ff));
    for (int t = 0; t < n; ++t) {
        for (int i = 0; i < n_embd; ++i) {
            const float v = std::clamp(xn[static_cast<size_t>(t) * static_cast<size_t>(n_embd) + static_cast<size_t>(i)],
                                       -65504.0f, 65504.0f);
            xh[static_cast<size_t>(i)] = static_cast<float>(static_cast<_Float16>(v));
        }
        for (int k_i = 0; k_i < n_used; ++k_i) {
            const int ent = t * n_used + k_i;
            const int e = ids[static_cast<size_t>(ent)];
            const auto& wg = g_map[static_cast<size_t>(e)];
            const auto& wu = u_map[static_cast<size_t>(e)];
            const auto& wd = d_map[static_cast<size_t>(e)];
            for (int f = 0; f < n_ff; ++f) {
                double ag = 0.0, au = 0.0;
                const size_t ro = static_cast<size_t>(f) * static_cast<size_t>(n_embd);
                for (int i = 0; i < n_embd; ++i) {
                    const float gh = static_cast<float>(static_cast<_Float16>(wg[ro + static_cast<size_t>(i)]));
                    const float uh = static_cast<float>(static_cast<_Float16>(wu[ro + static_cast<size_t>(i)]));
                    ag += static_cast<double>(gh) * static_cast<double>(xh[static_cast<size_t>(i)]);
                    au += static_cast<double>(uh) * static_cast<double>(xh[static_cast<size_t>(i)]);
                }
                float gf = static_cast<float>(ag);
                float uf = static_cast<float>(au);
                if (do_clamp) {
                    gf = std::min(gf, clamp_limit);
                    uf = std::clamp(uf, -clamp_limit, clamp_limit);
                }
                const float sv = std::clamp((gf / (1.0f + std::exp(-gf))) * uf, -65504.0f, 65504.0f);
                hh[static_cast<size_t>(f)] = static_cast<float>(static_cast<_Float16>(sv));
            }
            for (int o = 0; o < n_embd; ++o) {
                double ad = 0.0;
                const size_t ro = static_cast<size_t>(o) * static_cast<size_t>(n_ff);
                for (int f = 0; f < n_ff; ++f) {
                    const float dh = static_cast<float>(static_cast<_Float16>(wd[ro + static_cast<size_t>(f)]));
                    ad += static_cast<double>(dh) * static_cast<double>(hh[static_cast<size_t>(f)]);
                }
                ref[static_cast<size_t>(ent) * static_cast<size_t>(n_embd) + static_cast<size_t>(o)] =
                    static_cast<float>(ad);
            }
        }
    }
    return compare(d_dx.read(ref.size()), ref, tag, 5e-3f);
}

int test_moe_mpp(g::Stream s, std::mt19937& rng) {
    int bad = 0;
    const float inf = std::numeric_limits<float>::infinity();

    // 1) All 17 quant types (n=19 -> MS=1, n_expert=32, n_used=4, skewed + empty experts).
    const int all_types[17] = {2, 6, 7, 8, 10, 11, 12, 13, 14, 16, 17, 18, 20, 21, 22, 23, kNvfp4Type};
    for (int type : all_types) {
        char lbl[96];
        std::snprintf(lbl, sizeof(lbl), "poly_moe_mpp type=%s", type_label(type));
        bad += run_moe_case(s, rng, type, type, 32, 4, 256, 256, 19, inf, true, false, false, lbl);
    }

    // 2) Production Qwen4/35B-style geometry: n_expert=256, topk=8, mixed gu_type != d_type, MS=1 & MS=4,
    //    multi-block n_ent (300*8=2400 > 1024), finite clamp, and verify_run with Graph capture+replay.
    bad += run_moe_case(s, rng, 18 /*IQ3_XXS*/, 13 /*Q5_K*/, 256, 8, 256, 256, 57, inf, true, false, false,
                        "poly_moe_mpp IQ3_XXS+Q5_K n=57 skewed");
    bad += run_moe_case(s, rng, 12 /*Q4_K*/, 14 /*Q6_K*/, 256, 8, 256, 256, 128, 1.5f, true, false, false,
                        "poly_moe_mpp Q4_K+Q6_K n=128 MS=4 clamp=1.5");
    bad += run_moe_case(s, rng, 21 /*IQ3_S*/, 23 /*IQ4_XS*/, 256, 8, 256, 256, 300, inf, false, false, false,
                        "poly_moe_mpp IQ3_S+IQ4_XS n=300 multi-block");
    bad += run_moe_case(s, rng, 8 /*Q8_0*/, 8 /*Q8_0*/, 64, 4, 256, 272, 24, 2.0f, true, false, false,
                        "poly_moe_mpp Q8_0 odd n_ff=272 clamp=2.0");
    bad += run_moe_case(s, rng, 12 /*Q4_K*/, 12 /*Q4_K*/, 64, 8, 256, 256, 8, inf, true, true, true,
                        "poly_moe_mpp_verify_run Q4_K n=8 graph");
    return bad;
}

int test_qsa_and_flash_mpp(g::Stream s, std::mt19937& rng) {
    int bad = 0;

    // 1) q4_qsa_attend_batch_mpp vs STRATA_METAL_QSA_MPP=0 reference across Q8_0/FP16, G in {4,8,16},
    //    n_ids in {0, 17, 64, 130, 512}, ring=0 & ring=256, and strided k_cs != v_cs.
    struct QsaCase {
        int G;
        int n_kv;
        int rows;
        int kv_len;
        int sel_cap;
        int ring;
        bool is_q8;
        bool strided_kv;
        const char* name;
    };
    const QsaCase cases[] = {
        {4,  2, 5, 256, 256, 0,   true,  false, "qsa_mpp q8 G=4 n_ids_mix"},
        {8,  2, 5, 600, 512, 0,   true,  true,  "qsa_mpp q8 G=8 strided k_cs!=v_cs"},
        {8,  2, 5, 600, 512, 256, true,  false, "qsa_mpp q8 G=8 ring=256"},
        {16, 1, 5, 256, 256, 0,   true,  false, "qsa_mpp q8 G=16"},
        {8,  2, 5, 256, 256, 0,   false, false, "qsa_mpp f16 G=8"},
        {16, 1, 5, 256, 256, 128, false, false, "qsa_mpp f16 G=16 ring=128"},
    };
    for (const auto& tc : cases) {
        const int dim = 256, n_head = tc.G * tc.n_kv;
        const int phys_len = tc.ring > 0 ? tc.ring : tc.kv_len;
        const size_t base_n = static_cast<size_t>(tc.n_kv) * static_cast<size_t>(dim);
        const size_t k_rs = (tc.is_q8 && tc.strided_kv) ? (base_n + 256ULL) : base_n;
        const size_t v_rs = (tc.is_q8 && tc.strided_kv) ? (base_n + 512ULL) : base_n;

        auto q_h = values(static_cast<size_t>(tc.rows) * static_cast<size_t>(n_head) * static_cast<size_t>(dim), 0.35f);
        auto k_src = values(static_cast<size_t>(phys_len) * base_n, 0.7f);
        auto v_src = values(static_cast<size_t>(phys_len) * base_n, 0.6f);

        Buffer dq(q_h), out_mpp(q_h.size() * 4ULL), out_ref(q_h.size() * 4ULL);
        Buffer dk16(static_cast<size_t>(phys_len) * base_n * 2ULL);
        Buffer dv16(static_cast<size_t>(phys_len) * base_n * 2ULL);
        Buffer dk8(static_cast<size_t>(phys_len) * k_rs);
        Buffer dks(static_cast<size_t>(phys_len) * (k_rs / 32ULL) * 2ULL);
        Buffer dv8(static_cast<size_t>(phys_len) * v_rs);
        Buffer dvs(static_cast<size_t>(phys_len) * (v_rs / 32ULL) * 2ULL);

        if (tc.is_q8) {
            std::vector<int8_t> kc(static_cast<size_t>(phys_len) * k_rs, 0);
            std::vector<uint16_t> ks(static_cast<size_t>(phys_len) * (k_rs / 32ULL), 0);
            std::vector<int8_t> vc(static_cast<size_t>(phys_len) * v_rs, 0);
            std::vector<uint16_t> vs(static_cast<size_t>(phys_len) * (v_rs / 32ULL), 0);
            auto quant_rows = [&](const std::vector<float>& src, size_t rs,
                                  std::vector<int8_t>& codes, std::vector<uint16_t>& scales) {
                for (int r = 0; r < phys_len; ++r) {
                    for (size_t b = 0; b < base_n / 32ULL; ++b) {
                        float mx = 0.0f;
                        for (size_t i = 0; i < 32ULL; ++i)
                            mx = std::max(mx, std::abs(src[static_cast<size_t>(r) * base_n + b * 32ULL + i]));
                        const float d = mx > 0.0f ? (mx / 127.0f) : 0.0f;
                        const _Float16 dh = static_cast<_Float16>(d);
                        const float df = static_cast<float>(dh);
                        uint16_t bits = 0;
                        std::memcpy(&bits, &dh, 2);
                        scales[static_cast<size_t>(r) * (rs / 32ULL) + b] = bits;
                        for (size_t i = 0; i < 32ULL; ++i) {
                            const float v = src[static_cast<size_t>(r) * base_n + b * 32ULL + i];
                            const int qv = df > 0.0f ? std::clamp(int(std::lround(v / df)), -127, 127) : 0;
                            codes[static_cast<size_t>(r) * rs + b * 32ULL + i] = static_cast<int8_t>(qv);
                        }
                    }
                }
            };
            quant_rows(k_src, k_rs, kc, ks);
            quant_rows(v_src, v_rs, vc, vs);
            dk8.put(kc.data(), kc.size());
            dks.put(ks.data(), ks.size() * 2ULL);
            dv8.put(vc.data(), vc.size());
            dvs.put(vs.data(), vs.size() * 2ULL);
        } else {
            Buffer dk_f(k_src), dv_f(v_src);
            p::store_f16(dk_f.as(), dk16.as<uint16_t>(), static_cast<int>(base_n), 0, phys_len, s);
            p::store_f16(dv_f.as(), dv16.as<uint16_t>(), static_cast<int>(base_n), 0, phys_len, s);
            ck(g::stream_synchronize(s));
        }

        // Exercise n_ids in {0, 17, 64, 130, min(512, sel_cap)} across the 5 rows.
        const int counts[5] = {0, 17, 64, std::min(130, tc.sel_cap), std::min(512, tc.sel_cap)};
        std::vector<int32_t> sel_cnt(counts, counts + 5);
        std::vector<int32_t> sel_ids(static_cast<size_t>(tc.rows) * static_cast<size_t>(tc.sel_cap), 0);
        for (int r = 0; r < tc.rows; ++r) {
            for (int c = 0; c < sel_cnt[static_cast<size_t>(r)]; ++c) {
                sel_ids[static_cast<size_t>(r) * static_cast<size_t>(tc.sel_cap) + static_cast<size_t>(c)] =
                    static_cast<int32_t>(rng() % static_cast<uint32_t>(tc.kv_len));
            }
        }
        Buffer dcnt(sel_cnt.size() * 4ULL), dids(sel_ids.size() * 4ULL);
        dcnt.put(sel_cnt.data(), sel_cnt.size() * 4ULL);
        dids.put(sel_ids.data(), sel_ids.size() * 4ULL);

        p::Kvq8 kq{tc.is_q8 ? dk8.as<int8_t>() : nullptr, tc.is_q8 ? dks.as<uint16_t>() : nullptr, tc.is_q8 ? k_rs : 0ULL};
        p::Kvq8 vq{tc.is_q8 ? dv8.as<int8_t>() : nullptr, tc.is_q8 ? dvs.as<uint16_t>() : nullptr, tc.is_q8 ? v_rs : 0ULL};

        // Run MPP path (part_buf = nullptr forces batch branch).
        p::metal_detail::set_mpp_overrides_for_test(1, 1, 1, 8);
        p::q4_qsa_attend(dq.as(), tc.is_q8 ? nullptr : dk16.as<uint16_t>(), tc.is_q8 ? nullptr : dv16.as<uint16_t>(),
                         kq, vq, dids.as<int32_t>(), tc.sel_cap, dcnt.as<int32_t>(), out_mpp.as(),
                         nullptr, 0, dim, n_head, tc.n_kv, tc.rows, 0.0625f, tc.ring, s);
        // Run reference non-MPP path (QSA_MPP=0).
        p::metal_detail::set_mpp_overrides_for_test(1, 0, 1, 8);
        p::q4_qsa_attend(dq.as(), tc.is_q8 ? nullptr : dk16.as<uint16_t>(), tc.is_q8 ? nullptr : dv16.as<uint16_t>(),
                         kq, vq, dids.as<int32_t>(), tc.sel_cap, dcnt.as<int32_t>(), out_ref.as(),
                         nullptr, 0, dim, n_head, tc.n_kv, tc.rows, 0.0625f, tc.ring, s);
        ck(g::stream_synchronize(s));
        bad += compare(out_mpp.read(q_h.size()), out_ref.read(q_h.size()), tc.name, 2e-3f);
    }

    // 1b) Negative sentinel (-1) entries inside sel_ids[0..n_ids-1] must be masked out of softmax (not weighted as s=0).
    {
        const int dim = 256, G = 8, n_kv = 2, n_head = G * n_kv, rows = 3, kv_len = 128, sel_cap = 128;
        const size_t base_n = static_cast<size_t>(n_kv) * static_cast<size_t>(dim);
        auto q_h = values(static_cast<size_t>(rows) * static_cast<size_t>(n_head) * static_cast<size_t>(dim), 0.4f);
        auto k_src = values(static_cast<size_t>(kv_len) * base_n, 0.7f);
        auto v_src = values(static_cast<size_t>(kv_len) * base_n, 0.6f);
        Buffer dq(q_h), dk_f(k_src), dv_f(v_src), out_mpp(q_h.size() * 4ULL);
        Buffer dk16(static_cast<size_t>(kv_len) * base_n * 2ULL);
        Buffer dv16(static_cast<size_t>(kv_len) * base_n * 2ULL);
        p::store_f16(dk_f.as(), dk16.as<uint16_t>(), static_cast<int>(base_n), 0, kv_len, s);
        p::store_f16(dv_f.as(), dv16.as<uint16_t>(), static_cast<int>(base_n), 0, kv_len, s);

        // Row 0: mixed valid + (-1) sentinels across 2 chunks; Row 1: all (-1) sentinels; Row 2: single valid surrounded by -1.
        std::vector<int32_t> sel_cnt = {96, 64, 40};
        std::vector<int32_t> sel_ids(static_cast<size_t>(rows) * static_cast<size_t>(sel_cap), -1);
        for (int c = 0; c < 96; ++c) sel_ids[static_cast<size_t>(c)] = (c % 3 == 0) ? -1 : ((c * 7) % kv_len);
        // Row 1 stays all -1.
        sel_ids[static_cast<size_t>(2 * sel_cap + 17)] = 42;
        Buffer dcnt(sel_cnt.size() * 4ULL), dids(sel_ids.size() * 4ULL);
        dcnt.put(sel_cnt.data(), sel_cnt.size() * 4ULL);
        dids.put(sel_ids.data(), sel_ids.size() * 4ULL);

        p::metal_detail::set_mpp_overrides_for_test(1, 1, 1, 8);
        p::q4_qsa_attend(dq.as(), dk16.as<uint16_t>(), dv16.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                         dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), out_mpp.as(),
                         nullptr, 0, dim, n_head, n_kv, rows, 0.0625f, 0, s);
        ck(g::stream_synchronize(s));

        // Exact CPU reference skipping any sel_ids[r, c] < 0.
        std::vector<float> ref(q_h.size(), 0.0f);
        for (int r = 0; r < rows; ++r) {
            const int nc = sel_cnt[static_cast<size_t>(r)];
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / G;
                std::vector<int> valid_cells;
                std::vector<double> scores;
                double mx = -1e100;
                for (int c = 0; c < nc; ++c) {
                    const int cell = sel_ids[static_cast<size_t>(r) * static_cast<size_t>(sel_cap) + static_cast<size_t>(c)];
                    if (cell < 0) continue;
                    double dot = 0.0;
                    for (int d = 0; d < dim; ++d) {
                        const float qv = static_cast<float>(static_cast<_Float16>(
                            q_h[(static_cast<size_t>(r) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) * static_cast<size_t>(dim) + static_cast<size_t>(d)]));
                        const float kv = static_cast<float>(static_cast<_Float16>(
                            k_src[(static_cast<size_t>(cell) * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * static_cast<size_t>(dim) + static_cast<size_t>(d)]));
                        dot += static_cast<double>(qv) * static_cast<double>(kv);
                    }
                    const double sc = dot * 0.0625;
                    valid_cells.push_back(cell);
                    scores.push_back(sc);
                    mx = std::max(mx, sc);
                }
                if (valid_cells.empty()) continue;
                double denom = 0.0;
                for (double& sc : scores) { sc = std::exp(sc - mx); denom += sc; }
                for (int d = 0; d < dim; ++d) {
                    double acc = 0.0;
                    for (size_t idx = 0; idx < valid_cells.size(); ++idx) {
                        const int cell = valid_cells[idx];
                        const float vv = static_cast<float>(static_cast<_Float16>(
                            v_src[(static_cast<size_t>(cell) * static_cast<size_t>(n_kv) + static_cast<size_t>(kvh)) * static_cast<size_t>(dim) + static_cast<size_t>(d)]));
                        acc += scores[idx] * static_cast<double>(vv);
                    }
                    ref[(static_cast<size_t>(r) * static_cast<size_t>(n_head) + static_cast<size_t>(h)) * static_cast<size_t>(dim) + static_cast<size_t>(d)] =
                        static_cast<float>(acc / denom);
                }
            }
        }
        bad += compare(out_mpp.read(q_h.size()), ref, "qsa_mpp f16 neg_sentinel", 2e-3f);
    }

    // 2) poly_flash_256_mpp vs reference attend() across per in {1, 3, 4, 8, 16}, Q8_0/FP16, window/ring/whole/ml_out.
    p::metal_detail::set_mpp_overrides_for_test(1, 1, 1, 8);
    for (int per : {1, 3, 4, 8, 16}) {
        for (bool is_q8 : {false, true}) {
            for (bool use_win : {false, true}) {
                for (bool whole : {false, true}) {
                    const int dim = 256, kv = 2, heads = per * kv;
                    const int rows = (per == 16) ? 17 : 37;
                    const int total = 160, pos = total - rows;
                    const int window = use_win ? 70 : 0;
                    const int ring = use_win ? 96 : 0;
                    const int n = kv * dim;
                    auto keys = values(static_cast<size_t>(total) * static_cast<size_t>(n), 0.7f);
                    auto vals = values(static_cast<size_t>(total) * static_cast<size_t>(n), 0.6f);
                    auto query = values(static_cast<size_t>(rows) * static_cast<size_t>(heads) * static_cast<size_t>(dim), 0.4f);
                    Buffer dk(keys), dv(vals), dq(query);
                    Buffer kcache(static_cast<size_t>(total) * static_cast<size_t>(n) * 2ULL);
                    Buffer vcache(static_cast<size_t>(total) * static_cast<size_t>(n) * 2ULL);
                    Buffer kscale(static_cast<size_t>(total) * static_cast<size_t>(n / 32) * 2ULL);
                    Buffer vscale(static_cast<size_t>(total) * static_cast<size_t>(n / 32) * 2ULL);
                    Buffer out_mpp(query.size() * 4ULL), out_ref(query.size() * 4ULL);
                    Buffer ml_mpp(static_cast<size_t>(rows) * static_cast<size_t>(heads) * 8ULL);
                    Buffer ml_ref(static_cast<size_t>(rows) * static_cast<size_t>(heads) * 8ULL);
                    if (is_q8) {
                        p::store_q8(dk.as(), kcache.as<int8_t>(), kscale.as<uint16_t>(), n, 0, total, s);
                        p::store_q8(dv.as(), vcache.as<int8_t>(), vscale.as<uint16_t>(), n, 0, total, s);
                    } else {
                        p::store_f16(dk.as(), kcache.as<uint16_t>(), n, 0, total, s);
                        p::store_f16(dv.as(), vcache.as<uint16_t>(), n, 0, total, s);
                    }
                    p::Kvq8 kq{is_q8 ? kcache.as<int8_t>() : nullptr, is_q8 ? kscale.as<uint16_t>() : nullptr};
                    p::Kvq8 vq{is_q8 ? vcache.as<int8_t>() : nullptr, is_q8 ? vscale.as<uint16_t>() : nullptr};

                    p::attend_batch(nullptr, dq.as(), kcache.as<uint16_t>(), vcache.as<uint16_t>(), pos, rows,
                                    nullptr, 0, nullptr, out_mpp.as(), dim, heads, kv, 0.0625f, s,
                                    window, ring, whole, kq, vq, nullptr, nullptr, 0, nullptr, ml_mpp.as());
                    p::attend(dq.as(), kcache.as<uint16_t>(), vcache.as<uint16_t>(), pos, rows,
                              nullptr, 2, out_ref.as(), dim, heads, kv, 0.0625f, s,
                              window, ring, whole, nullptr, 0, 0, kq, vq, nullptr, 0, ml_ref.as());
                    ck(g::stream_synchronize(s));
                    char lbl[96];
                    std::snprintf(lbl, sizeof(lbl), "flash_256_mpp per=%d%s win=%d%s",
                                  per, is_q8 ? " q8" : " f16", window, whole ? " whole" : "");
                    bad += compare(out_mpp.read(query.size()), out_ref.read(query.size()), lbl, 2e-3f);
                    std::snprintf(lbl, sizeof(lbl), "flash_256_mpp_ml per=%d%s win=%d%s",
                                  per, is_q8 ? " q8" : " f16", window, whole ? " whole" : "");
                    bad += compare(ml_mpp.read(static_cast<size_t>(rows) * static_cast<size_t>(heads) * 2ULL),
                                   ml_ref.read(static_cast<size_t>(rows) * static_cast<size_t>(heads) * 2ULL),
                                   lbl, 5e-3f);
                }
            }
        }
    }
    return bad;
}

}  // namespace

int main() {
    int bad = 0;
    g::Stream s{};
    ck(g::stream_create(&s));

    const bool has_k4 = p::metal_detail::coop_k4();
    std::printf("poly_mpp_prefill_parity: coop_k4() = %s\n", has_k4 ? "true (Apple10 Metal 4 COOP_K4)" : "false (Apple9/fallback)");

    // Always verify explicit =0 rollback disables all MPP gates cleanly on every GPU.
    g::metal::set_optimize(true);
    p::metal_detail::set_mpp_overrides_for_test(0, 0, 0, -1);
    if (p::metal_moe_mpp_ready_for(12, 12, 256, 256, 256)) {
        std::printf("FAIL: metal_moe_mpp_ready_for returned true when STRATA_METAL_MOE_MPP=0\n");
        ++bad;
    }
    if (p::mpp_verify_chunk16(12, 256, 256, 12)) {
        std::printf("FAIL: mpp_verify_chunk16 returned true when STRATA_METAL_MPP_VERIFY=0\n");
        ++bad;
    }
    if (p::metal_moe_mpp_run(nullptr, 12, 12, 0, 0, 32, 4, 256, 256, 16, 0.0f, nullptr, nullptr, nullptr, s)) {
        std::printf("FAIL: metal_moe_mpp_run returned true when STRATA_METAL_MOE_MPP=0\n");
        ++bad;
    }
    if (p::metal_moe_mpp_verify_run(nullptr, 12, 12, 0, 0, 32, 4, 256, 256, 16, 0.0f, nullptr, nullptr, nullptr, s)) {
        std::printf("FAIL: metal_moe_mpp_verify_run returned true when STRATA_METAL_MPP_VERIFY=0\n");
        ++bad;
    }

    if (!has_k4) {
        std::printf("Skipping Apple10 COOP_K4 kernel parity subtests on non-COOP_K4 GPU.\n");
        p::metal_detail::set_mpp_overrides_for_test(-1, -1, -1, -1);
        g::metal::set_optimize(false);
        g::stream_destroy(s);
        return bad != 0;
    }

    p::metal_detail::set_mpp_overrides_for_test(1, 1, 1, 8);
    std::mt19937 rng(20261210u);
    bad += test_verify_q8(s, rng);
    bad += test_dense_f16(s, rng);
    bad += test_moe_mpp(s, rng);
    bad += test_qsa_and_flash_mpp(s, rng);

    p::metal_detail::set_mpp_overrides_for_test(-1, -1, -1, -1);
    g::metal::set_optimize(false);
    g::stream_destroy(s);
    std::printf("poly_mpp_prefill_parity: %s (bad=%d)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad != 0;
}
