// metal/poly_tests/qsa_prefill_v3_parity.cpp - Metal GPU parity & safety tests for QSA Prefill V3 / V3-Fast,
// Score V3 / V4 (monotonic uint16_t), Top-K V3 U16, STRATA_METAL_QSA_TOPK_PART_RELEASE (Apple9/M4 + Apple10),
// and end-to-end --kv nvfp4 compatibility.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "../src/poly/quantized.hpp"
#include "qwen4_kernels.hpp"
#include "qwen4_kv_nvfp4.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/poly/kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <random>
#include <string>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace {

uint16_t cpu_encode_qsa_score_u16(float sc, bool masked) {
    if (masked || !(sc > 0.0f)) {
        return (masked || !(sc == sc) || sc < 0.0f) ? uint16_t(0u) : uint16_t(1u);
    }
    const float clamped = std::min(sc, 65504.0f);
    const _Float16 h = _Float16(clamped);
    uint16_t bits = 0;
    std::memcpy(&bits, &h, 2);
    return uint16_t(1u + uint32_t(bits));
}

float cpu_decode_qsa_score_u16(uint16_t u) {
    if (u == 0u) return -INFINITY;
    const uint16_t bits = uint16_t(u - 1u);
    _Float16 h;
    std::memcpy(&h, &bits, 2);
    return float(h);
}

void cpu_qsa_topk_u16_ref(const std::vector<uint16_t>& h_sc, int stride, int top_blocks, int idx_block,
                          const std::vector<int64_t>& row_pos, int sel_cap,
                          std::vector<int32_t>& ref_cnt, std::vector<int32_t>& ref_ids) {
    const int rows = int(row_pos.size());
    ref_cnt.assign(size_t(rows), 0);
    ref_ids.assign(size_t(rows) * size_t(std::max(1, sel_cap)), 0);
    struct Item {
        uint16_t key;
        int32_t blk;
    };
    std::vector<Item> items;
    std::vector<int32_t> chosen;
    for (int r = 0; r < rows; ++r) {
        const int64_t n_kv = std::max<int64_t>(0, row_pos[size_t(r)] + 1);
        const int64_t nv = n_kv / int64_t(idx_block);
        const int64_t n_tail = n_kv - nv * int64_t(idx_block);
        const size_t base = size_t(r) * size_t(sel_cap);
        if (nv <= int64_t(top_blocks)) {
            const int out_cnt = std::max(0, std::min<int>(int(n_kv), sel_cap));
            ref_cnt[size_t(r)] = out_cnt;
            for (int j = 0; j < out_cnt; ++j) ref_ids[base + size_t(j)] = j;
            continue;
        }
        const int64_t nv_eff = std::min<int64_t>(nv, int64_t(stride));
        if (nv_eff <= int64_t(top_blocks)) {
            const int total_full = int(nv_eff * int64_t(idx_block));
            const int out_cnt = std::max(0, std::min<int>(total_full + int(n_tail), sel_cap));
            const int full_emit = std::min(total_full, out_cnt);
            for (int j = 0; j < full_emit; ++j) ref_ids[base + size_t(j)] = j;
            for (int t = 0; full_emit + t < out_cnt; ++t) {
                ref_ids[base + size_t(full_emit + t)] = int32_t(nv * int64_t(idx_block) + t);
            }
            ref_cnt[size_t(r)] = out_cnt;
            continue;
        }
        items.resize(size_t(nv_eff));
        const size_t sc_base = size_t(r) * size_t(stride);
        for (int64_t b = 0; b < nv_eff; ++b) {
            const uint16_t k = std::min<uint16_t>(uint16_t(32767u), h_sc[sc_base + size_t(b)]);
            items[size_t(b)] = {k, int32_t(b)};
        }
        std::partial_sort(items.begin(), items.begin() + top_blocks, items.end(),
                          [](const Item& a, const Item& b) {
                              if (a.key != b.key) return a.key > b.key;
                              return a.blk < b.blk;
                          });
        chosen.resize(size_t(top_blocks));
        for (int k = 0; k < top_blocks; ++k) chosen[size_t(k)] = items[size_t(k)].blk;
        std::sort(chosen.begin(), chosen.end());
        const int total_full = top_blocks * idx_block;
        const int out_cnt = std::max(0, std::min<int>(total_full + int(n_tail), sel_cap));
        int out_i = 0;
        for (int32_t b : chosen) {
            for (int j = 0; j < idx_block && out_i < out_cnt; ++j) {
                ref_ids[base + size_t(out_i++)] = b * idx_block + j;
            }
        }
        for (int64_t j = 0; j < n_tail && out_i < out_cnt; ++j) {
            ref_ids[base + size_t(out_i++)] = int32_t(nv * int64_t(idx_block) + j);
        }
        ref_cnt[size_t(r)] = out_cnt;
    }
}

int verify_topk_strict_vs_cpu(const std::vector<int32_t>& got_cnt, const std::vector<int32_t>& got_ids,
                              const std::vector<int32_t>& ref_cnt, const std::vector<int32_t>& ref_ids,
                              int rows, int sel_cap, const char* label) {
    int errs = 0;
    for (int r = 0; r < rows; ++r) {
        if (got_cnt[size_t(r)] != ref_cnt[size_t(r)]) {
            if (errs < 4) {
                std::printf("[FAIL] %s row=%d count got=%d ref=%d\n", label, r, got_cnt[size_t(r)], ref_cnt[size_t(r)]);
            }
            ++errs;
            continue;
        }
        const int n = ref_cnt[size_t(r)];
        const size_t base = size_t(r) * size_t(sel_cap);
        for (int j = 0; j < n; ++j) {
            if (got_ids[base + size_t(j)] != ref_ids[base + size_t(j)]) {
                if (errs < 4) {
                    std::printf("[FAIL] %s row=%d idx=%d got=%d ref=%d\n",
                                label, r, j, got_ids[base + size_t(j)], ref_ids[base + size_t(j)]);
                }
                ++errs;
                break;
            }
        }
    }
    return errs;
}

int test_compile_all_kernels() {
    struct PipeSpec {
        const char* name;
        uint32_t min_threads;
    };
    const PipeSpec mpp_specs[] = {
        {"q4_qsa_pack_idx_q",                             256u},
        {"q4_qsa_score_mpp_16x64_u16",                    128u},
        {"q4_qsa_score_mpp_16x64_f16idx_u16",             128u},
        {"q4_qsa_score_mpp_64x64_sg4_u16",                128u},
        {"q4_qsa_score_mpp_64x64_sg4_f16idx_u16",         128u},
        {"q4_qsa_score_mpp_64x64_sg4_f16idx_devk_u16",    128u},
        {"q4_qsa_score_mpp_v4_64x64_sg4_u16",             128u},
        {"q4_qsa_score_mpp_v4_64x64_sg4_f16idx_u16",      128u},
        {"q4_qsa_score_mpp_v4_64x64_sg4_f16idx_devk_u16", 128u},
        {"q4_qsa_attend_batch_v3_mpp_q8_8",               256u},
        {"q4_qsa_attend_batch_v3_mpp_f16_8",              256u},
        {"q4_qsa_attend_batch_v3_mpp_nvfp4_8",            256u},
        {"q4_qsa_attend_batch_v3_mpp_q8_8_nopfx",         256u},
        {"q4_qsa_attend_batch_v3_mpp_nvfp4_8_nopfx",      256u},
        {"q4_qsa_attend_batch_v3_mpp_q8_8_cow",           256u},
        {"q4_qsa_attend_batch_v3_mpp_q8_8_cow_nopfx",     256u},
        {"q4_qsa_attend_batch_v3_mpp_nvfp4_8_cow",        256u},
        {"q4_qsa_attend_batch_v3_mpp_nvfp4_8_cow_nopfx",  256u},
    };
    int bad = 0;
    const std::string& src = md::qsa_mpp_source();
    if (src.empty()) {
        std::printf("[FAIL] compile-check: qsa_mpp_source() is empty\n");
        return 1;
    }
    for (const auto& sp : mpp_specs) {
        std::string err;
        auto* pipe = g::metal::pipeline("poly_qsa_mpp", src.c_str(), sp.name, err);
        if (!pipe) {
            std::printf("[FAIL] compile %s: %s\n", sp.name, err.c_str());
            ++bad;
            continue;
        }
        const uint32_t mt = g::metal::max_threads(pipe);
        if (mt < sp.min_threads) {
            std::printf("[FAIL] max_threads %s: got %u need %u\n", sp.name, mt, sp.min_threads);
            ++bad;
        }
    }
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    if (!p::q4_qsa_score_v3_u16_ready(/*f16_idx=*/false) ||
        !p::q4_qsa_score_v3_u16_ready(/*f16_idx=*/true)) {
        std::printf("[FAIL] q4_qsa_score_v3_u16_ready(false/true) returned false\n");
        ++bad;
    }
    g::metal::set_optimize(prev_opt);

    if (bad == 0) {
        std::printf("[PASS] compile-check: %zu/%zu qsa_mpp V3/V4 kernels + topk_u16_small_4/2pass ready\n",
                    std::size(mpp_specs), std::size(mpp_specs));
    }
    return bad;
}

int test_qsa_prefill_v3_and_fast_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            md::set_qsa_prefill_v3_for_test(-1);
            md::set_qsa_prefill_v3_fast_for_test(-1);
            md::set_qsa_v3_cow_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);

    // 0) Policy & override checks (tier-aware defaults + autotune=0 rollback).
    {
        const auto td = md::metal_tier_defaults_now();
        auto check_flag = [&](const char* env_name, bool tier_default,
                              bool (*getter)() noexcept, void (*setter)(int) noexcept) {
            const int env = md::parse_optional_bool_env(env_name);
            const bool expect_on = (env >= 0) ? (env != 0) : tier_default;
            if (getter() != expect_on) {
                std::printf("[FAIL] %s default policy: got=%d expected=%d\n", env_name, int(getter()), int(expect_on));
                ++bad;
            }
            if (env < 0) {
                md::set_metal_autotune_override_for_test(0);
                if (getter()) {
                    std::printf("[FAIL] %s autotune=0 rollback\n", env_name);
                    ++bad;
                }
                md::set_metal_autotune_override_for_test(-1);
            }
            setter(1);
            if (!getter()) { std::printf("[FAIL] %s override(1)\n", env_name); ++bad; }
            setter(0);
            if (getter()) { std::printf("[FAIL] %s override(0)\n", env_name); ++bad; }
            setter(-1);
            if (getter() != expect_on) { std::printf("[FAIL] %s override(-1)\n", env_name); ++bad; }
        };
        check_flag("STRATA_METAL_QSA_PREFILL_V3", td.qsa_prefill_v3,
                   md::q4_qsa_prefill_v3_enabled, md::set_qsa_prefill_v3_for_test);
        check_flag("STRATA_METAL_QSA_PREFILL_V3_FAST", td.qsa_prefill_v3_fast,
                   md::q4_qsa_prefill_v3_fast_enabled, md::set_qsa_prefill_v3_fast_for_test);
    }

    constexpr int kDim = 256;
    constexpr int kNKv = 2;
    constexpr int kG = 8;
    constexpr int kNHead = kNKv * kG;
    constexpr int kCells = 384;
    constexpr int kRows = 37;
    constexpr int kCap = 259;
    constexpr float kMaxAbsTol = 5e-3f;
    constexpr double kMinCos = 0.99999;
    const int kv_elems = kNKv * kDim;
    const int kv_scales = kv_elems / 32;
    const float scale = 1.0f / std::sqrt(float(kDim));

    std::mt19937 rng(0x27A02026u);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);

    std::vector<float> k_src(size_t(kCells) * size_t(kv_elems));
    std::vector<float> v_src(size_t(kCells) * size_t(kv_elems));
    for (float& x : k_src) x = dist(rng);
    for (float& x : v_src) x = dist(rng);
    Buffer dk_src(k_src), dv_src(v_src);

    std::vector<_Float16> k_f16(k_src.size()), v_f16(v_src.size());
    std::vector<float> k_f16_deq(k_src.size()), v_f16_deq(v_src.size());
    for (size_t i = 0; i < k_src.size(); ++i) {
        k_f16[i] = _Float16(k_src[i]);
        v_f16[i] = _Float16(v_src[i]);
        k_f16_deq[i] = float(k_f16[i]);
        v_f16_deq[i] = float(v_f16[i]);
    }
    Buffer dk_f16(k_f16.size() * 2ULL), dv_f16(v_f16.size() * 2ULL);
    dk_f16.put(k_f16.data(), k_f16.size() * 2ULL);
    dv_f16.put(v_f16.data(), v_f16.size() * 2ULL);

    const size_t q8_c_bytes = size_t(kCells) * size_t(kv_elems);
    const size_t q8_s_bytes = size_t(kCells) * size_t(kv_scales) * 2ULL;
    Buffer kc(q8_c_bytes), ks(q8_s_bytes), vc(q8_c_bytes), vs(q8_s_bytes);
    p::store_q8(dk_src.as(), kc.as<int8_t>(), ks.as<uint16_t>(), kv_elems, 0, kCells, s);
    p::store_q8(dv_src.as(), vc.as<int8_t>(), vs.as<uint16_t>(), kv_elems, 0, kCells, s);
    ck(g::stream_synchronize(s));

    const auto kc_h = kc.read<int8_t>(q8_c_bytes);
    const auto vc_h = vc.read<int8_t>(q8_c_bytes);
    const auto ks_h = ks.read<uint16_t>(size_t(kCells) * size_t(kv_scales));
    const auto vs_h = vs.read<uint16_t>(size_t(kCells) * size_t(kv_scales));
    std::vector<float> k_q8_deq(k_src.size()), v_q8_deq(v_src.size());
    for (int r = 0; r < kCells; ++r) {
        for (int e = 0; e < kv_elems; ++e) {
            const size_t ci = size_t(r) * size_t(kv_elems) + size_t(e);
            const size_t si = size_t(r) * size_t(kv_scales) + size_t(e / 32);
            _Float16 sfk, sfv;
            std::memcpy(&sfk, &ks_h[si], 2);
            std::memcpy(&sfv, &vs_h[si], 2);
            k_q8_deq[ci] = float(kc_h[ci]) * float(sfk);
            v_q8_deq[ci] = float(vc_h[ci]) * float(sfv);
        }
    }
    const size_t nv4_hb = p::kv_nvfp4_bytes_per_head(kDim);
    const size_t nv4_bytes = size_t(kCells) * size_t(kNKv) * nv4_hb;
    Buffer dk_nv4(nv4_bytes), dv_nv4(nv4_bytes);
    p::q4_kv_store_nvfp4(dk_src.as(), dv_src.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                         kNKv, kDim, /*pos=*/0, kCells, s, /*ring=*/0);
    ck(g::stream_synchronize(s));

    const auto knv4_h = dk_nv4.read<uint8_t>(nv4_bytes);
    const auto vnv4_h = dv_nv4.read<uint8_t>(nv4_bytes);
    std::vector<float> k_nv4_deq(k_src.size()), v_nv4_deq(v_src.size());
    for (int r = 0; r < kCells; ++r) {
        for (int kvh = 0; kvh < kNKv; ++kvh) {
            const size_t src_off = (size_t(r) * size_t(kNKv) + size_t(kvh)) * nv4_hb;
            const size_t dst_off = (size_t(r) * size_t(kNKv) + size_t(kvh)) * size_t(kDim);
            p::kv_nvfp4_dequantize_head_host(knv4_h.data() + src_off, kDim, k_nv4_deq.data() + dst_off);
            p::kv_nvfp4_dequantize_head_host(vnv4_h.data() + src_off, kDim, v_nv4_deq.data() + dst_off);
        }
    }

    p::Kvq8 kq8_contig = {kc.as<int8_t>(), ks.as<uint16_t>(), size_t(kv_elems)};
    p::Kvq8 vq8_contig = {vc.as<int8_t>(), vs.as<uint16_t>(), size_t(kv_elems)};

    auto cpu_attend_ref = [&](const std::vector<float>& q_h,
                              const std::vector<float>& k_deq, const std::vector<float>& v_deq,
                              const std::vector<int32_t>& ids, const std::vector<int32_t>& cnt,
                              int rows, int sel_cap, int ring) -> std::vector<float> {
        std::vector<float> out(size_t(rows) * size_t(kNHead) * kDim, 0.0f);
        std::vector<double> logits, acc(kDim);
        std::vector<int> eff_cells;
        for (int r = 0; r < rows; ++r) {
            const int n = std::clamp(cnt[size_t(r)], 0, std::max(0, sel_cap));
            if (n <= 0) continue;
            eff_cells.clear();
            for (int j = 0; j < n; ++j) {
                int cell = ids[size_t(r) * size_t(sel_cap) + size_t(j)];
                if (cell < 0) continue;
                if (ring > 0) cell %= ring;
                eff_cells.push_back(cell);
            }
            if (eff_cells.empty()) continue;
            logits.resize(eff_cells.size());
            for (int h = 0; h < kNHead; ++h) {
                const int kvh = h / kG;
                const float* qh = q_h.data() + (size_t(r) * size_t(kNHead) + size_t(h)) * kDim;
                double m = -std::numeric_limits<double>::infinity();
                for (size_t j = 0; j < eff_cells.size(); ++j) {
                    const float* kh = k_deq.data() + (size_t(eff_cells[j]) * kNKv + size_t(kvh)) * kDim;
                    double dot = 0.0;
                    for (int d = 0; d < kDim; ++d) dot += double(qh[d]) * double(kh[d]);
                    const double sc = dot * double(scale);
                    logits[j] = sc;
                    if (sc > m) m = sc;
                }
                double l = 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (size_t j = 0; j < eff_cells.size(); ++j) {
                    const double w = std::exp(logits[j] - m);
                    l += w;
                    const float* vh = v_deq.data() + (size_t(eff_cells[j]) * kNKv + size_t(kvh)) * kDim;
                    for (int d = 0; d < kDim; ++d) acc[size_t(d)] += w * double(vh[d]);
                }
                const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
                float* oh = out.data() + (size_t(r) * size_t(kNHead) + size_t(h)) * kDim;
                for (int d = 0; d < kDim; ++d) oh[d] = float(acc[size_t(d)] * inv_l);
            }
        }
        return out;
    };

    auto check_attend = [&](const std::vector<float>& got, const std::vector<float>& ref,
                            const std::vector<int32_t>& ids, const std::vector<int32_t>& cnt,
                            int rows, int sel_cap, const char* label, float tol = kMaxAbsTol) -> int {
        int errs = 0;
        float max_abs = 0.0f;
        double dot = 0.0, ng = 0.0, nr = 0.0;
        bool has_nz = false;
        for (int r = 0; r < rows; ++r) {
            const int n = std::clamp(cnt[size_t(r)], 0, std::max(0, sel_cap));
            bool any_valid = false;
            for (int j = 0; j < n; ++j) {
                if (ids[size_t(r) * size_t(sel_cap) + size_t(j)] >= 0) {
                    any_valid = true;
                    break;
                }
            }
            const size_t row_off = size_t(r) * size_t(kNHead) * kDim;
            const size_t row_len = size_t(kNHead) * kDim;
            for (size_t i = 0; i < row_len; ++i) {
                const float gv = got[row_off + i];
                const float rv = ref[row_off + i];
                if (!std::isfinite(gv)) {
                    ++errs;
                    continue;
                }
                if (!any_valid) {
                    if (gv != 0.0f) ++errs;
                    continue;
                }
                has_nz = true;
                max_abs = std::max(max_abs, std::abs(gv - rv));
                dot += double(gv) * double(rv);
                ng += double(gv) * double(gv);
                nr += double(rv) * double(rv);
            }
        }
        const double cos_sim = has_nz
            ? ((ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0)
            : 1.0;
        if (max_abs > tol || cos_sim < kMinCos) ++errs;
        if (errs > 0) {
            std::printf("[FAIL] %s: max_abs=%g cos=%.7f errs=%d\n", label, max_abs, cos_sim, errs);
        }
        return errs;
    };

    // Comprehensive 37-row selection table covering empty pairs, half-empty pairs, sorted ascending across
    // tile boundaries (1..257), unsorted, duplicates, negatives, all-negatives, sel_count > sel_cap, and odd tail row 36.
    std::vector<int32_t> ids_h(size_t(kRows) * kCap, 0);
    std::vector<int32_t> cnt_h(size_t(kRows), 0);
    auto set_row = [&](int r, const std::vector<int32_t>& v, int override_cnt = -1) {
        const int n = std::min<int>(int(v.size()), kCap);
        cnt_h[size_t(r)] = (override_cnt >= 0) ? override_cnt : n;
        for (int j = 0; j < n; ++j) ids_h[size_t(r) * kCap + size_t(j)] = v[size_t(j)];
    };
    auto seq_sorted = [&](int start, int n, int step = 1) {
        std::vector<int32_t> v;
        v.reserve(size_t(n));
        for (int j = 0; j < n; ++j) v.push_back((start + j * step) % kCells);
        std::sort(v.begin(), v.end());
        v.erase(std::unique(v.begin(), v.end()), v.end());
        return v;
    };
    set_row(0, {});
    set_row(1, {});
    set_row(2, {});
    set_row(3, seq_sorted(48, 33));
    set_row(4, seq_sorted(50, 33));
    set_row(5, {});
    set_row(6, seq_sorted(0, 128));
    set_row(7, seq_sorted(192, 33));
    set_row(8, {63});
    set_row(9, seq_sorted(100, 15));
    set_row(10, seq_sorted(20, 16));
    set_row(11, seq_sorted(28, 17));
    set_row(12, seq_sorted(48, 31));
    set_row(13, seq_sorted(52, 32));
    set_row(14, seq_sorted(48, 63));
    set_row(15, seq_sorted(48, 64));
    set_row(16, seq_sorted(40, 65));
    set_row(17, seq_sorted(44, 129));
    set_row(18, seq_sorted(10, 257));
    set_row(19, seq_sorted(10, 257), kCap + 19);  // sel_count > sel_cap clamp test!
    set_row(20, seq_sorted(0, 128, 2));
    set_row(21, seq_sorted(1, 128, 2));
    {
        std::vector<int32_t> a, b;
        int c = 63;
        for (int j = 0; j < 35; ++j) { a.push_back(c); c = (c + 73) % kCells; }
        c = 129;
        for (int j = 0; j < 67; ++j) { b.push_back(c); c = (c + 101) % kCells; }
        set_row(22, a);
        set_row(23, b);
    }
    set_row(24, {5, 5, 10, 10, 10, 63, 63, 64, 64, 65, 100, 100, 100, 120, 121, 122, 123, 124});
    set_row(25, {0, 0, 62, 63, 63, 64, 65, 65, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 80});
    set_row(26, {-1, 5, -1, 63, 64, -1, 100, 101, -5, 200});
    set_row(27, {-1, -2, -1, -1});
    set_row(28, {90, 80, 70, 64, 63, 62, 10, 5, 1, 200, 150, 140, 130, 120, 110, 100, 95});
    set_row(29, seq_sorted(50, 33));
    for (int r = 30; r < kRows; ++r) {
        const int cnts[] = {65, 17, 32, 129, 0, 1, 97};
        set_row(r, seq_sorted(32 + (r - 30) * 11, cnts[(r - 30) % 7]));
    }

    std::vector<float> q_h(size_t(kRows) * size_t(kNHead) * kDim);
    for (float& x : q_h) x = dist(rng);
    Buffer dq(q_h);
    // Offset sel_ids by +4 bytes in a separate buffer to test 4B-aligned ((ptr & 15) == 4) handling!
    std::vector<int32_t> ids_off4(1 + ids_h.size(), -99);
    std::memcpy(ids_off4.data() + 1, ids_h.data(), ids_h.size() * sizeof(int32_t));
    Buffer d_ids_aligned(ids_h.size() * sizeof(int32_t));
    d_ids_aligned.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
    Buffer d_ids_off4(ids_off4.size() * sizeof(int32_t));
    d_ids_off4.put(ids_off4.data(), ids_off4.size() * sizeof(int32_t));
    Buffer d_cnt(cnt_h.size() * sizeof(int32_t));
    d_cnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
    Buffer d_out_v3(q_h.size() * sizeof(float));
    Buffer d_out_fast(q_h.size() * sizeof(float));

    const size_t part_big_floats = size_t(kNKv) * 256ULL * 8ULL * 256ULL / 2ULL;   // 2 MiB
    const size_t part_small_floats = size_t(kNKv) * 8ULL * 8ULL * 256ULL / 2ULL;  // 64 KiB (multi-chunk)
    Buffer d_part_big(part_big_floats * sizeof(float));
    Buffer d_part_small(part_small_floats * sizeof(float));

    const auto ref_q8_r0 = cpu_attend_ref(q_h, k_q8_deq, v_q8_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/0);
    const auto ref_q8_r200 = cpu_attend_ref(q_h, k_q8_deq, v_q8_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/200);
    const auto ref_f16_r0 = cpu_attend_ref(q_h, k_f16_deq, v_f16_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/0);
    const auto ref_f16_r200 = cpu_attend_ref(q_h, k_f16_deq, v_f16_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/200);
    const auto ref_nv4_r0 = cpu_attend_ref(q_h, k_nv4_deq, v_nv4_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/0);
    const auto ref_nv4_r200 = cpu_attend_ref(q_h, k_nv4_deq, v_nv4_deq, ids_h, cnt_h, kRows, kCap, /*ring=*/200);

    // 1) Zero-alloc + parity across V3 (q8/f16/nvfp4, ring=0/200, big/small part_buf, 4B-aligned sel_ids) and V3-Fast.
    int v3_bad = 0;
    const size_t alloc_before = g::metal::current_allocated_bytes();
    const size_t store_before = md::q4_qsa_mpp_store_bytes();
    for (int kv_fmt : {1, 0, 2}) {
        const char* fmt_name = (kv_fmt == 1) ? "q8" : (kv_fmt == 2 ? "nvfp4" : "f16");
        for (int ring : {0, 200}) {
            for (int small_part : {0, 1}) {
                for (int off4 : {0, 1}) {
                    const uint16_t* k16 = (kv_fmt == 0) ? dk_f16.as<uint16_t>() : nullptr;
                    const uint16_t* v16 = (kv_fmt == 0) ? dv_f16.as<uint16_t>() : nullptr;
                    p::Kvq8 kq = (kv_fmt == 1) ? kq8_contig : p::Kvq8{};
                    p::Kvq8 vq = (kv_fmt == 1) ? vq8_contig : p::Kvq8{};
                    const int32_t* ids_ptr = off4 ? (d_ids_off4.as<int32_t>() + 1) : d_ids_aligned.as<int32_t>();
                    float* pb = small_part ? d_part_small.as() : d_part_big.as();
                    const size_t pf = small_part ? part_small_floats : part_big_floats;

                    md::set_qsa_prefill_v3_for_test(1);
                    md::set_qsa_prefill_v3_fast_for_test(0);
                    ck(g::memset_async(d_out_v3.ptr, 0xFF, q_h.size() * sizeof(float), s));
                    if (kv_fmt == 2) {
                        p::q4_qsa_attend_nvfp4(dq.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(), ids_ptr, kCap,
                                               d_cnt.as<int32_t>(), d_out_v3.as(), pb, pf, kDim, kNHead, kNKv,
                                               kRows, scale, ring, s);
                    } else {
                        p::q4_qsa_attend(dq.as(), k16, v16, kq, vq, ids_ptr, kCap, d_cnt.as<int32_t>(),
                                         d_out_v3.as(), pb, pf, kDim, kNHead, kNKv, kRows, scale, ring, s);
                    }

                    md::set_qsa_prefill_v3_fast_for_test(1);
                    ck(g::memset_async(d_out_fast.ptr, 0xFF, q_h.size() * sizeof(float), s));
                    if (kv_fmt == 2) {
                        p::q4_qsa_attend_nvfp4(dq.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(), ids_ptr, kCap,
                                               d_cnt.as<int32_t>(), d_out_fast.as(), pb, pf, kDim, kNHead, kNKv,
                                               kRows, scale, ring, s);
                    } else {
                        p::q4_qsa_attend(dq.as(), k16, v16, kq, vq, ids_ptr, kCap, d_cnt.as<int32_t>(),
                                         d_out_fast.as(), pb, pf, kDim, kNHead, kNKv, kRows, scale, ring, s);
                    }
                    ck(g::stream_synchronize(s));

                    const auto& ref = (kv_fmt == 1) ? (ring ? ref_q8_r200 : ref_q8_r0)
                                    : (kv_fmt == 2 ? (ring ? ref_nv4_r200 : ref_nv4_r0)
                                                   : (ring ? ref_f16_r200 : ref_f16_r0));
                    const auto got_v3 = d_out_v3.read(q_h.size());
                    const auto got_fast = d_out_fast.read(q_h.size());
                    char lbl[128];
                    std::snprintf(lbl, sizeof(lbl), "v3 %s r=%d sm=%d off4=%d",
                                  fmt_name, ring, small_part, off4);
                    v3_bad += check_attend(got_v3, ref, ids_h, cnt_h, kRows, kCap, lbl);
                    std::snprintf(lbl, sizeof(lbl), "v3_fast %s r=%d sm=%d off4=%d",
                                  fmt_name, ring, small_part, off4);
                    v3_bad += check_attend(got_fast, ref, ids_h, cnt_h, kRows, kCap, lbl);
                    // V3-Fast vs V3 must agree tightly (identical math; nopfx merely skips ring modulo).
                    float diff_vf = 0.0f;
                    for (size_t i = 0; i < got_v3.size(); ++i) {
                        diff_vf = std::max(diff_vf, std::abs(got_fast[i] - got_v3[i]));
                    }
                    if (diff_vf > 1e-6f) {
                        std::printf("[FAIL] v3_fast vs v3 %s r=%d sm=%d off4=%d: max_diff=%g\n",
                                    fmt_name, ring, small_part, off4, diff_vf);
                        ++v3_bad;
                    }
                }
            }
        }
    }
    const size_t alloc_after = g::metal::current_allocated_bytes();
    const size_t store_after = md::q4_qsa_mpp_store_bytes();
    if (alloc_after != alloc_before || store_after != store_before) {
        std::printf("[FAIL] prefill_v3 zero_alloc with part_buf: alloc_delta=%zd store_delta=%zd\n",
                    static_cast<ptrdiff_t>(alloc_after) - static_cast<ptrdiff_t>(alloc_before),
                    static_cast<ptrdiff_t>(store_after) - static_cast<ptrdiff_t>(store_before));
        ++v3_bad;
    }

    // 2) Negative alignment guards: misaligned sel_ids (+2 B) or NVFP4 pools (+2 B) must reject cleanly in raw V3.
    {
        const auto* mis_ids = reinterpret_cast<const int32_t*>(reinterpret_cast<const uint8_t*>(d_ids_aligned.ptr) + 2);
        const auto* mis_k_nv4 = reinterpret_cast<const uint8_t*>(dk_nv4.ptr) + 2;
        const auto* mis_v_nv4 = reinterpret_cast<const uint8_t*>(dv_nv4.ptr) + 2;
        if (md::q4_qsa_attend_v3_raw(dq.as(), nullptr, nullptr, kq8_contig, vq8_contig, mis_ids, kCap,
                                     d_cnt.as<int32_t>(), d_out_v3.as(), d_part_big.as(), part_big_floats,
                                     kDim, kNHead, kNKv, kRows, scale, 0, s)) {
            std::printf("[FAIL] prefill_v3 failed to reject 2B-misaligned sel_ids\n");
            ++v3_bad;
        }
        if (md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(), mis_ids, kCap,
                                           d_cnt.as<int32_t>(), d_out_v3.as(), d_part_big.as(), part_big_floats,
                                           kDim, kNHead, kNKv, kRows, scale, 0, s) ||
            md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), mis_k_nv4, dv_nv4.as<uint8_t>(), d_ids_aligned.as<int32_t>(),
                                           kCap, d_cnt.as<int32_t>(), d_out_v3.as(), d_part_big.as(), part_big_floats,
                                           kDim, kNHead, kNKv, kRows, scale, 0, s) ||
            md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), dk_nv4.as<uint8_t>(), mis_v_nv4, d_ids_aligned.as<int32_t>(),
                                           kCap, d_cnt.as<int32_t>(), d_out_v3.as(), d_part_big.as(), part_big_floats,
                                           kDim, kNHead, kNKv, kRows, scale, 0, s)) {
            std::printf("[FAIL] prefill_v3 nvfp4 failed to reject 2B-misaligned sel_ids or NVFP4 pool\n");
            ++v3_bad;
        }
    }

    // 3) 2-segment KV CoW guard: when has_cow == true (non-null QsaKv2Seg with pfx_len > 0) and
    //    QSA_PREFILL_V3=1 (and _FAST=1), q4_qsa_attend_nvfp4 must bypass single-segment V3 and fall
    //    through cleanly to the 2-segment CoW kernel.
    {
        constexpr int kPfxLen = 192;
        static_assert(kPfxLen > 0 && kPfxLen < kCells);
        const size_t pfx_bytes = size_t(kPfxLen) * size_t(kNKv) * nv4_hb;
        const size_t sfx_bytes = size_t(kCells - kPfxLen) * size_t(kNKv) * nv4_hb;
        Buffer dk_pfx(pfx_bytes), dv_pfx(pfx_bytes), dk_sfx(sfx_bytes), dv_sfx(sfx_bytes);
        dk_pfx.put(knv4_h.data(), pfx_bytes);
        dv_pfx.put(vnv4_h.data(), pfx_bytes);
        dk_sfx.put(knv4_h.data() + pfx_bytes, sfx_bytes);
        dv_sfx.put(vnv4_h.data() + pfx_bytes, sfx_bytes);

        p::QsaKv2Seg cow_pfx{};
        cow_pfx.k_nvfp4 = dk_pfx.as<uint8_t>();
        cow_pfx.v_nvfp4 = dv_pfx.as<uint8_t>();
        cow_pfx.pfx_len = kPfxLen;

        Buffer d_out_cow_off(q_h.size() * sizeof(float));
        Buffer d_out_cow_v3(q_h.size() * sizeof(float));
        md::set_qsa_prefill_v3_for_test(0);
        md::set_qsa_prefill_v3_fast_for_test(0);
        md::set_qsa_v3_cow_for_test(0);
        ck(g::memset_async(d_out_cow_off.ptr, 0xFF, q_h.size() * sizeof(float), s));
        p::q4_qsa_attend_nvfp4(dq.as(), dk_sfx.as<uint8_t>(), dv_sfx.as<uint8_t>(),
                               d_ids_aligned.as<int32_t>(), kCap, d_cnt.as<int32_t>(),
                               d_out_cow_off.as(), d_part_big.as(), part_big_floats,
                               kDim, kNHead, kNKv, kRows, scale, /*ring=*/0, s, &cow_pfx);

        md::set_qsa_prefill_v3_for_test(1);
        md::set_qsa_prefill_v3_fast_for_test(1);
        md::set_qsa_v3_cow_for_test(0);
        ck(g::memset_async(d_out_cow_v3.ptr, 0xFF, q_h.size() * sizeof(float), s));
        p::q4_qsa_attend_nvfp4(dq.as(), dk_sfx.as<uint8_t>(), dv_sfx.as<uint8_t>(),
                               d_ids_aligned.as<int32_t>(), kCap, d_cnt.as<int32_t>(),
                               d_out_cow_v3.as(), d_part_big.as(), part_big_floats,
                               kDim, kNHead, kNKv, kRows, scale, /*ring=*/0, s, &cow_pfx);
        ck(g::stream_synchronize(s));

        const auto got_cow_off = d_out_cow_off.read(q_h.size());
        const auto got_cow_v3 = d_out_cow_v3.read(q_h.size());
        v3_bad += check_attend(got_cow_v3, ref_nv4_r0, ids_h, cnt_h, kRows, kCap, "v3_nvfp4_cow_bypass");
        float max_diff = 0.0f;
        for (size_t i = 0; i < got_cow_off.size(); ++i) {
            max_diff = std::max(max_diff, std::abs(got_cow_v3[i] - got_cow_off[i]));
        }
        if (max_diff != 0.0f) {
            std::printf("[FAIL] v3_nvfp4_cow_bypass: V3=1 diverged from CoW baseline (max_diff=%g)\n", max_diff);
            ++v3_bad;
        }
    }

    std::printf("[%s] test_qsa_prefill_v3_and_fast_parity (q8/f16/nvfp4, ring=0/200, multi-chunk, off4, nopfx, cow-bypass, 0 B alloc; %d failures)\n",
                v3_bad == 0 ? "PASS" : "FAIL", v3_bad);
    bad += v3_bad;
    return bad;
}

int test_qsa_prefill_v3_cow_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            md::set_qsa_prefill_v3_for_test(-1);
            md::set_qsa_prefill_v3_fast_for_test(-1);
            md::set_qsa_v3_cow_for_test(-1);
            md::set_hw_topo_override_for_test(nullptr);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);

    constexpr int kDim = 256;
    constexpr int kNKv = 2;
    constexpr int kPfxLen = 192;
    constexpr int kSfxCells = 192;
    constexpr int kTotalCells = kPfxLen + kSfxCells;
    constexpr int kRing = 113;  // Strictly < kPfxLen to catch premature tok %= ring before cell < pfx_len!
    constexpr int kCap = 259;
    constexpr float kMaxAbsTol = 5e-3f;
    constexpr double kMinCos = 0.99999;
    const float scale = 1.0f / std::sqrt(float(kDim));
    const int kv_elems = kNKv * kDim;
    const int kv_scales = kv_elems / 32;
    const size_t nv4_hb = p::kv_nvfp4_bytes_per_head(kDim);

    std::mt19937 rng(0x3B1A2026u);
    std::uniform_real_distribution<float> dist_pfx(-1.0f, 1.0f);
    std::uniform_real_distribution<float> dist_sfx(-0.6f, 0.9f);

    // Distinct prefix and suffix pools (both Q8_0 and NVFP4) so segment confusion is immediately detected.
    std::vector<float> kp_src(size_t(kPfxLen) * size_t(kv_elems));
    std::vector<float> vp_src(size_t(kPfxLen) * size_t(kv_elems));
    std::vector<float> ks_src(size_t(kSfxCells) * size_t(kv_elems));
    std::vector<float> vs_src(size_t(kSfxCells) * size_t(kv_elems));
    for (float& x : kp_src) x = dist_pfx(rng);
    for (float& x : vp_src) x = dist_pfx(rng);
    for (float& x : ks_src) x = dist_sfx(rng);
    for (float& x : vs_src) x = dist_sfx(rng);

    Buffer dkp_src(kp_src), dvp_src(vp_src), dks_src(ks_src), dvs_src(vs_src);

    // Contiguous Q8_0 prefix + suffix
    const size_t pfx_q8_cb = size_t(kPfxLen) * size_t(kv_elems);
    const size_t pfx_q8_sb = size_t(kPfxLen) * size_t(kv_scales) * 2ULL;
    const size_t sfx_q8_cb = size_t(kSfxCells) * size_t(kv_elems);
    const size_t sfx_q8_sb = size_t(kSfxCells) * size_t(kv_scales) * 2ULL;
    Buffer kp_c(pfx_q8_cb), kp_s(pfx_q8_sb), vp_c(pfx_q8_cb), vp_s(pfx_q8_sb);
    Buffer ks_c(sfx_q8_cb), ks_s(sfx_q8_sb), vs_c(sfx_q8_cb), vs_s(sfx_q8_sb);
    p::store_q8(dkp_src.as(), kp_c.as<int8_t>(), kp_s.as<uint16_t>(), kv_elems, 0, kPfxLen, s);
    p::store_q8(dvp_src.as(), vp_c.as<int8_t>(), vp_s.as<uint16_t>(), kv_elems, 0, kPfxLen, s);
    p::store_q8(dks_src.as(), ks_c.as<int8_t>(), ks_s.as<uint16_t>(), kv_elems, 0, kSfxCells, s);
    p::store_q8(dvs_src.as(), vs_c.as<int8_t>(), vs_s.as<uint16_t>(), kv_elems, 0, kSfxCells, s);

    // Non-default padded stride Q8_0 prefix + suffix (k_rs = kv_elems + 64, v_rs = kv_elems + 128)
    // Built by repacking contiguous GPU-quantized rows with canary padding bytes so stride bugs fail loudly.
    ck(g::stream_synchronize(s));
    const size_t pad_k_rs = size_t(kv_elems) + 64ULL;
    const size_t pad_v_rs = size_t(kv_elems) + 128ULL;
    const size_t pad_k_ss = pad_k_rs >> 5;
    const size_t pad_v_ss = pad_v_rs >> 5;
    auto repack_padded = [&](const Buffer& c_src, const Buffer& s_src, int n_rows, size_t dst_rs,
                             Buffer& c_dst, Buffer& s_dst) {
        const auto ch = c_src.read<int8_t>(size_t(n_rows) * size_t(kv_elems));
        const auto sh = s_src.read<uint16_t>(size_t(n_rows) * size_t(kv_scales));
        const size_t dst_ss = dst_rs >> 5;
        std::vector<int8_t> cp(size_t(n_rows) * dst_rs, int8_t(127));
        std::vector<uint16_t> sp(size_t(n_rows) * dst_ss, uint16_t(0x7BFFu));
        for (int r = 0; r < n_rows; ++r) {
            std::memcpy(cp.data() + size_t(r) * dst_rs, ch.data() + size_t(r) * size_t(kv_elems), size_t(kv_elems));
            std::memcpy(sp.data() + size_t(r) * dst_ss, sh.data() + size_t(r) * size_t(kv_scales),
                        size_t(kv_scales) * sizeof(uint16_t));
        }
        c_dst.put(cp.data(), cp.size());
        s_dst.put(sp.data(), sp.size() * sizeof(uint16_t));
    };
    Buffer kp_c_pad(size_t(kPfxLen) * pad_k_rs), kp_s_pad(size_t(kPfxLen) * pad_k_ss * 2ULL);
    Buffer vp_c_pad(size_t(kPfxLen) * pad_v_rs), vp_s_pad(size_t(kPfxLen) * pad_v_ss * 2ULL);
    Buffer ks_c_pad(size_t(kSfxCells) * pad_k_rs), ks_s_pad(size_t(kSfxCells) * pad_k_ss * 2ULL);
    Buffer vs_c_pad(size_t(kSfxCells) * pad_v_rs), vs_s_pad(size_t(kSfxCells) * pad_v_ss * 2ULL);
    repack_padded(kp_c, kp_s, kPfxLen, pad_k_rs, kp_c_pad, kp_s_pad);
    repack_padded(vp_c, vp_s, kPfxLen, pad_v_rs, vp_c_pad, vp_s_pad);
    repack_padded(ks_c, ks_s, kSfxCells, pad_k_rs, ks_c_pad, ks_s_pad);
    repack_padded(vs_c, vs_s, kSfxCells, pad_v_rs, vs_c_pad, vs_s_pad);

    // NVFP4 prefix + suffix
    const size_t pfx_nv4_b = size_t(kPfxLen) * size_t(kNKv) * nv4_hb;
    const size_t sfx_nv4_b = size_t(kSfxCells) * size_t(kNKv) * nv4_hb;
    Buffer dk_nv4_p(pfx_nv4_b), dv_nv4_p(pfx_nv4_b), dk_nv4_s(sfx_nv4_b), dv_nv4_s(sfx_nv4_b);
    p::q4_kv_store_nvfp4(dkp_src.as(), dvp_src.as(), dk_nv4_p.as<uint8_t>(), dv_nv4_p.as<uint8_t>(),
                         kNKv, kDim, /*pos=*/0, kPfxLen, s, /*ring=*/0);
    p::q4_kv_store_nvfp4(dks_src.as(), dvs_src.as(), dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(),
                         kNKv, kDim, /*pos=*/0, kSfxCells, s, /*ring=*/0);
    ck(g::stream_synchronize(s));

    // Dequantize prefix + suffix for CPU FP64 reference
    auto deq_q8 = [&](const Buffer& c_buf, const Buffer& s_buf, int n_rows) {
        const auto ch = c_buf.read<int8_t>(size_t(n_rows) * size_t(kv_elems));
        const auto sh = s_buf.read<uint16_t>(size_t(n_rows) * size_t(kv_scales));
        std::vector<float> out(size_t(n_rows) * size_t(kv_elems));
        for (int r = 0; r < n_rows; ++r) {
            for (int e = 0; e < kv_elems; ++e) {
                const size_t ci = size_t(r) * size_t(kv_elems) + size_t(e);
                const size_t si = size_t(r) * size_t(kv_scales) + size_t(e / 32);
                _Float16 sf;
                std::memcpy(&sf, &sh[si], 2);
                out[ci] = float(ch[ci]) * float(sf);
            }
        }
        return out;
    };
    auto deq_nv4 = [&](const Buffer& nv_buf, int n_rows) {
        const auto raw = nv_buf.read<uint8_t>(size_t(n_rows) * size_t(kNKv) * nv4_hb);
        std::vector<float> out(size_t(n_rows) * size_t(kv_elems));
        for (int r = 0; r < n_rows; ++r) {
            for (int kvh = 0; kvh < kNKv; ++kvh) {
                const size_t src_off = (size_t(r) * size_t(kNKv) + size_t(kvh)) * nv4_hb;
                const size_t dst_off = (size_t(r) * size_t(kNKv) + size_t(kvh)) * size_t(kDim);
                p::kv_nvfp4_dequantize_head_host(raw.data() + src_off, kDim, out.data() + dst_off);
            }
        }
        return out;
    };

    const auto kp_q8_deq = deq_q8(kp_c, kp_s, kPfxLen);
    const auto vp_q8_deq = deq_q8(vp_c, vp_s, kPfxLen);
    const auto ks_q8_deq = deq_q8(ks_c, ks_s, kSfxCells);
    const auto vs_q8_deq = deq_q8(vs_c, vs_s, kSfxCells);
    const auto kp_nv4_deq = deq_nv4(dk_nv4_p, kPfxLen);
    const auto vp_nv4_deq = deq_nv4(dv_nv4_p, kPfxLen);
    const auto ks_nv4_deq = deq_nv4(dk_nv4_s, kSfxCells);
    const auto vs_nv4_deq = deq_nv4(dv_nv4_s, kSfxCells);

    p::Kvq8 kq8_sfx = {ks_c.as<int8_t>(), ks_s.as<uint16_t>(), size_t(kv_elems)};
    p::Kvq8 vq8_sfx = {vs_c.as<int8_t>(), vs_s.as<uint16_t>(), size_t(kv_elems)};
    p::Kvq8 kq8_sfx_pad = {ks_c_pad.as<int8_t>(), ks_s_pad.as<uint16_t>(), pad_k_rs};
    p::Kvq8 vq8_sfx_pad = {vs_c_pad.as<int8_t>(), vs_s_pad.as<uint16_t>(), pad_v_rs};

    p::QsaKv2Seg pfx_q8{};
    pfx_q8.k = {kp_c.as<int8_t>(), kp_s.as<uint16_t>()};
    pfx_q8.v = {vp_c.as<int8_t>(), vp_s.as<uint16_t>()};
    pfx_q8.pfx_len = kPfxLen;

    p::QsaKv2Seg pfx_q8_pad{};
    pfx_q8_pad.k = {kp_c_pad.as<int8_t>(), kp_s_pad.as<uint16_t>()};
    pfx_q8_pad.v = {vp_c_pad.as<int8_t>(), vp_s_pad.as<uint16_t>()};
    pfx_q8_pad.pfx_len = kPfxLen;

    p::QsaKv2Seg pfx_nv4{};
    pfx_nv4.k_nvfp4 = dk_nv4_p.as<uint8_t>();
    pfx_nv4.v_nvfp4 = dv_nv4_p.as<uint8_t>();
    pfx_nv4.pfx_len = kPfxLen;

    auto cpu_cow_ref = [&](const std::vector<float>& q_h,
                           const std::vector<float>& kp_deq, const std::vector<float>& vp_deq,
                           const std::vector<float>& ks_deq, const std::vector<float>& vs_deq,
                           const std::vector<int32_t>& ids, const std::vector<int32_t>& cnt,
                           int rows, int n_head, int sel_cap, int ring) -> std::vector<float> {
        const int G = n_head / kNKv;
        std::vector<float> out(size_t(rows) * size_t(n_head) * kDim, 0.0f);
        std::vector<double> logits, acc(kDim);
        std::vector<std::pair<bool, int>> eff;
        for (int r = 0; r < rows; ++r) {
            const int n = std::clamp(cnt[size_t(r)], 0, std::max(0, sel_cap));
            if (n <= 0) continue;
            eff.clear();
            for (int j = 0; j < n; ++j) {
                const int cell = ids[size_t(r) * size_t(sel_cap) + size_t(j)];
                if (cell < 0) continue;
                const bool in_pfx = (cell < kPfxLen);
                int r_idx = in_pfx ? cell : (cell - kPfxLen);
                if (!in_pfx && ring > 0) r_idx %= ring;
                eff.push_back({in_pfx, r_idx});
            }
            if (eff.empty()) continue;
            logits.resize(eff.size());
            for (int h = 0; h < n_head; ++h) {
                const int kvh = h / G;
                const float* qh = q_h.data() + (size_t(r) * size_t(n_head) + size_t(h)) * kDim;
                double m = -std::numeric_limits<double>::infinity();
                for (size_t j = 0; j < eff.size(); ++j) {
                    const auto& ksrc = eff[j].first ? kp_deq : ks_deq;
                    const float* kh = ksrc.data() + (size_t(eff[j].second) * kNKv + size_t(kvh)) * kDim;
                    double dot = 0.0;
                    for (int d = 0; d < kDim; ++d) dot += double(qh[d]) * double(kh[d]);
                    logits[j] = dot * double(scale);
                    if (logits[j] > m) m = logits[j];
                }
                double l = 0.0;
                std::fill(acc.begin(), acc.end(), 0.0);
                for (size_t j = 0; j < eff.size(); ++j) {
                    const double w = std::exp(logits[j] - m);
                    l += w;
                    const auto& vsrc = eff[j].first ? vp_deq : vs_deq;
                    const float* vh = vsrc.data() + (size_t(eff[j].second) * kNKv + size_t(kvh)) * kDim;
                    for (int d = 0; d < kDim; ++d) acc[size_t(d)] += w * double(vh[d]);
                }
                const double inv_l = (l > 0.0) ? (1.0 / l) : 0.0;
                float* oh = out.data() + (size_t(r) * size_t(n_head) + size_t(h)) * kDim;
                for (int d = 0; d < kDim; ++d) oh[d] = float(acc[size_t(d)] * inv_l);
            }
        }
        return out;
    };

    auto check_cow_out = [&](const std::vector<float>& got, const std::vector<float>& ref,
                             const std::vector<int32_t>& ids, const std::vector<int32_t>& cnt,
                             int rows, int n_head, int sel_cap, const char* label,
                             float tol = kMaxAbsTol) -> int {
        int errs = 0;
        float max_abs = 0.0f;
        double dot = 0.0, ng = 0.0, nr = 0.0;
        bool has_nz = false;
        for (int r = 0; r < rows; ++r) {
            const int n = std::clamp(cnt[size_t(r)], 0, std::max(0, sel_cap));
            bool any_valid = false;
            for (int j = 0; j < n; ++j) {
                if (ids[size_t(r) * size_t(sel_cap) + size_t(j)] >= 0) {
                    any_valid = true;
                    break;
                }
            }
            const size_t row_off = size_t(r) * size_t(n_head) * kDim;
            const size_t row_len = size_t(n_head) * kDim;
            for (size_t i = 0; i < row_len; ++i) {
                const float gv = got[row_off + i];
                const float rv = ref[row_off + i];
                if (!std::isfinite(gv)) { ++errs; continue; }
                if (!any_valid) {
                    if (gv != 0.0f) ++errs;
                    continue;
                }
                has_nz = true;
                max_abs = std::max(max_abs, std::abs(gv - rv));
                dot += double(gv) * double(rv);
                ng += double(gv) * double(gv);
                nr += double(rv) * double(rv);
            }
        }
        const double cos_sim = has_nz
            ? ((ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0)
            : 1.0;
        if (max_abs > tol || cos_sim < kMinCos) ++errs;
        if (errs > 0) {
            std::printf("[FAIL] %s: max_abs=%g cos=%.7f errs=%d\n", label, max_abs, cos_sim, errs);
        }
        return errs;
    };

    auto build_cow_sel = [&](int rows, bool allow_neg, std::vector<int32_t>& ids_h, std::vector<int32_t>& cnt_h) {
        ids_h.assign(size_t(rows) * kCap, 0);
        cnt_h.assign(size_t(rows), 0);
        auto set_row = [&](int r, const std::vector<int32_t>& v, int override_cnt = -1) {
            if (r >= rows) return;
            const int n = std::min<int>(int(v.size()), kCap);
            cnt_h[size_t(r)] = (override_cnt >= 0) ? override_cnt : n;
            for (int j = 0; j < n; ++j) ids_h[size_t(r) * kCap + size_t(j)] = v[size_t(j)];
        };
        auto range_vec = [&](int lo, int hi, int step = 1) {
            std::vector<int32_t> v;
            for (int x = lo; x < hi && int(v.size()) < kCap; x += step) v.push_back(x);
            return v;
        };
        // Row 0..1: empty pair
        set_row(0, {});
        set_row(1, {});
        // Row 2..3: purely in prefix (including indices >= kRing = 113 and boundary kPfxLen - 1!)
        set_row(2, range_vec(0, 96));
        set_row(3, range_vec(100, kPfxLen));
        // Row 4..5: purely in suffix (including indices wrapping past kPfxLen + kRing!)
        set_row(4, range_vec(kPfxLen, kPfxLen + 64));
        set_row(5, range_vec(kPfxLen + 90, kTotalCells));
        // Row 6..7: half-empty + straddling pfx_len exact boundary
        set_row(6, {});
        set_row(7, {0, kRing, kPfxLen - 2, kPfxLen - 1, kPfxLen, kPfxLen + 1, kPfxLen + kRing, kTotalCells - 1});
        // Row 8..9: long sorted straddling pfx_len across multiple 32-token tiles
        set_row(8, range_vec(96, 352));
        set_row(9, range_vec(120, kTotalCells), allow_neg ? (kCap + 11) : -1);  // sel_count > sel_cap clamp when allow_neg
        // Row 10..11: interleaved prefix & suffix sorted pairs (tests 2-row parallel merge)
        set_row(10, range_vec(64, 340, 2));
        set_row(11, range_vec(65, 341, 2));
        // Row 12..13: unsorted crossing pfx_len (forces fallback path inside V3 CoW)
        set_row(12, {kTotalCells - 1, kPfxLen + kRing, kPfxLen, kPfxLen - 1, kRing + 5, 10, 0, kPfxLen + 3});
        set_row(13, {kPfxLen - 1, kPfxLen + 40, 150, kPfxLen, 120, kPfxLen + 115, 3});
        // Row 14..15: duplicates straddling pfx_len (forces fallback path)
        set_row(14, {kRing, kRing, kPfxLen - 1, kPfxLen - 1, kPfxLen, kPfxLen, kPfxLen + kRing, kPfxLen + kRing});
        set_row(15, {180, 180, 191, 192, 192, 305, 305});
        // Row 16..17: negatives + all-negatives when allow_neg (else valid non-negative unsorted for legacy Q8 GPU ref)
        if (allow_neg) {
            set_row(16, {-1, 120, -1, kPfxLen - 1, kPfxLen, -5, kPfxLen + kRing + 7, -1});
            set_row(17, {-1, -2, -1, -3});
        } else {
            set_row(16, {kPfxLen + kRing + 7, 120, kPfxLen - 1, kPfxLen, 5});
            set_row(17, {});
        }
        // Row 18..rows-1: mix of prefix-only, suffix-only, straddling, empty, single-token, odd tail row
        for (int r = 18; r < rows; ++r) {
            const int pat = (r - 18) % 6;
            if (pat == 0) set_row(r, range_vec(110 + (r % 17), 260 + (r % 23)));
            else if (pat == 1) set_row(r, range_vec(120, 185, 2));
            else if (pat == 2) set_row(r, range_vec(kPfxLen + (r % 29), kTotalCells, 3));
            else if (pat == 3) set_row(r, {kPfxLen - 1, kPfxLen});
            else if (pat == 4) set_row(r, {});
            else set_row(r, range_vec(32, 320, 2));
        }
    };

    // 1) Default-OFF rollback + fail-closed guards (rows = 33, G = 8).
    {
        constexpr int kRows = 33;
        constexpr int kNHead = kNKv * 8;
        std::vector<float> q_h(size_t(kRows) * kNHead * kDim);
        for (float& x : q_h) x = dist_pfx(rng);
        std::vector<int32_t> ids_h, cnt_h;
        build_cow_sel(kRows, /*allow_neg=*/false, ids_h, cnt_h);

        Buffer dq(q_h);
        Buffer dids(ids_h.size() * sizeof(int32_t));
        dids.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
        Buffer dcnt(cnt_h.size() * sizeof(int32_t));
        dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
        Buffer dout_ref(q_h.size() * sizeof(float));
        Buffer dout_off(q_h.size() * sizeof(float));
        const size_t part_floats = size_t(kNKv) * 64ULL * 8ULL * 256ULL / 2ULL;
        Buffer dpart(part_floats * sizeof(float));

        // V3_COW=0 must fail closed in raw launchers and match V3=0 bit-for-bit in public launchers.
        md::set_qsa_prefill_v3_for_test(1);
        md::set_qsa_prefill_v3_fast_for_test(1);
        md::set_qsa_v3_cow_for_test(0);
        if (md::q4_qsa_attend_v3_raw(dq.as(), nullptr, nullptr, kq8_sfx, vq8_sfx, dids.as<int32_t>(), kCap,
                                     dcnt.as<int32_t>(), dout_off.as(), dpart.as(), part_floats,
                                     kDim, kNHead, kNKv, kRows, scale, 0, s, &pfx_q8)) {
            std::printf("[FAIL] v3_cow default-OFF rollback: q8 raw returned true when V3_COW=0\n");
            ++bad;
        }
        if (md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(),
                                           dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                           dout_off.as(), dpart.as(), part_floats,
                                           kDim, kNHead, kNKv, kRows, scale, 0, s, &pfx_nv4)) {
            std::printf("[FAIL] v3_cow default-OFF rollback: nvfp4 raw returned true when V3_COW=0\n");
            ++bad;
        }
        // Public q4_qsa_attend with V3=1, V3_COW=0 must match V3=0 bit-for-bit.
        md::set_qsa_prefill_v3_for_test(0);
        ck(g::memset_async(dout_ref.ptr, 0xFF, q_h.size() * sizeof(float), s));
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq8_sfx, vq8_sfx, dids.as<int32_t>(), kCap,
                         dcnt.as<int32_t>(), dout_ref.as(), dpart.as(), part_floats,
                         kDim, kNHead, kNKv, kRows, scale, 0, s, &pfx_q8);
        md::set_qsa_prefill_v3_for_test(1);
        md::set_qsa_v3_cow_for_test(0);
        ck(g::memset_async(dout_off.ptr, 0xFF, q_h.size() * sizeof(float), s));
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq8_sfx, vq8_sfx, dids.as<int32_t>(), kCap,
                         dcnt.as<int32_t>(), dout_off.as(), dpart.as(), part_floats,
                         kDim, kNHead, kNKv, kRows, scale, 0, s, &pfx_q8);
        ck(g::stream_synchronize(s));
        if (dout_ref.read(q_h.size()) != dout_off.read(q_h.size())) {
            std::printf("[FAIL] v3_cow default-OFF rollback: q4_qsa_attend(V3=1,COW=0) diverged from V3=0\n");
            ++bad;
        }

        // Fail-closed pointer / alignment / negative-pfx_len / F16 / suffix-less NVFP4 guards when V3_COW=1.
        md::set_qsa_v3_cow_for_test(1);
        auto check_reject_q8 = [&](p::Kvq8 kq, p::Kvq8 vq, const p::QsaKv2Seg& seg, const char* msg) {
            if (md::q4_qsa_attend_v3_raw(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), kCap,
                                         dcnt.as<int32_t>(), dout_off.as(), dpart.as(), part_floats,
                                         kDim, kNHead, kNKv, kRows, scale, 0, s, &seg)) {
                std::printf("[FAIL] v3_cow guard Q8 did not reject: %s\n", msg);
                ++bad;
            }
        };
        {
            p::QsaKv2Seg seg = pfx_q8; seg.k.codes = nullptr;
            check_reject_q8(kq8_sfx, vq8_sfx, seg, "null pfx.k.codes");
        }
        {
            p::QsaKv2Seg seg = pfx_q8; seg.k.scales = nullptr;
            check_reject_q8(kq8_sfx, vq8_sfx, seg, "null pfx.k.scales");
        }
        {
            p::QsaKv2Seg seg = pfx_q8; seg.v.codes = nullptr;
            check_reject_q8(kq8_sfx, vq8_sfx, seg, "null pfx.v.codes");
        }
        {
            p::QsaKv2Seg seg = pfx_q8; seg.v.scales = nullptr;
            check_reject_q8(kq8_sfx, vq8_sfx, seg, "null pfx.v.scales");
        }
        {
            p::QsaKv2Seg seg = pfx_q8; seg.k.codes = kp_c.as<int8_t>() + 4;
            check_reject_q8(kq8_sfx, vq8_sfx, seg, "misaligned pfx.k.codes (+4)");
        }
        {
            p::QsaKv2Seg seg = pfx_q8; seg.v.codes = vp_c.as<int8_t>() + 4;
            check_reject_q8(kq8_sfx, vq8_sfx, seg, "misaligned pfx.v.codes (+4)");
        }
        {
            p::QsaKv2Seg seg = pfx_q8;
            seg.k.scales = reinterpret_cast<const uint16_t*>(reinterpret_cast<const uint8_t*>(kp_s.ptr) + 1);
            check_reject_q8(kq8_sfx, vq8_sfx, seg, "misaligned pfx.k.scales (+1)");
        }
        {
            p::QsaKv2Seg seg = pfx_q8; seg.pfx_len = -4;
            check_reject_q8(kq8_sfx, vq8_sfx, seg, "negative pfx_len");
        }
        {
            p::Kvq8 bad_rs = kq8_sfx; bad_rs.rs = size_t(kv_elems) + 16ULL;
            check_reject_q8(bad_rs, vq8_sfx, pfx_q8, "non-32-aligned kv_rs");
        }
        // F16 with has_cow must reject cleanly
        if (md::q4_qsa_attend_v3_raw(dq.as(), kp_s.as<uint16_t>(), vp_s.as<uint16_t>(), {}, {},
                                     dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                     dout_off.as(), dpart.as(), part_floats,
                                     kDim, kNHead, kNKv, kRows, scale, 0, s, &pfx_q8)) {
            std::printf("[FAIL] v3_cow guard did not reject F16 + has_cow\n");
            ++bad;
        }
        // NVFP4 fail-closed guards
        auto check_reject_nv4 = [&](const uint8_t* ks, const uint8_t* vs, const p::QsaKv2Seg& seg, const char* msg) {
            if (md::q4_qsa_attend_v3_nvfp4_raw(dq.as(), ks, vs, dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                               dout_off.as(), dpart.as(), part_floats,
                                               kDim, kNHead, kNKv, kRows, scale, 0, s, &seg)) {
                std::printf("[FAIL] v3_cow guard NVFP4 did not reject: %s\n", msg);
                ++bad;
            }
        };
        {
            p::QsaKv2Seg seg = pfx_nv4; seg.k_nvfp4 = nullptr;
            check_reject_nv4(dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(), seg, "null pfx.k_nvfp4");
        }
        {
            p::QsaKv2Seg seg = pfx_nv4; seg.v_nvfp4 = nullptr;
            check_reject_nv4(dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(), seg, "null pfx.v_nvfp4");
        }
        {
            p::QsaKv2Seg seg = pfx_nv4; seg.k_nvfp4 = dk_nv4_p.as<uint8_t>() + 2;
            check_reject_nv4(dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(), seg, "misaligned pfx.k_nvfp4 (+2)");
        }
        {
            p::QsaKv2Seg seg = pfx_nv4; seg.v_nvfp4 = dv_nv4_p.as<uint8_t>() + 2;
            check_reject_nv4(dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(), seg, "misaligned pfx.v_nvfp4 (+2)");
        }
        check_reject_nv4(nullptr, dv_nv4_s.as<uint8_t>(), pfx_nv4, "null suffix k_nvfp4");
        check_reject_nv4(dk_nv4_s.as<uint8_t>(), nullptr, pfx_nv4, "null suffix v_nvfp4");
        check_reject_nv4(dk_nv4_s.as<uint8_t>() + 2, dv_nv4_s.as<uint8_t>(), pfx_nv4, "misaligned suffix k_nvfp4 (+2)");
        {
            p::QsaKv2Seg seg = pfx_nv4; seg.pfx_len = -1;
            check_reject_nv4(dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(), seg, "negative pfx_len");
        }
    }

    // 2) Full numerical parity matrix: Q8_0 (contig + padded kv_rs) & NVFP4, G=8 & G=4,
    //    rows=33 (odd tail qt_here==1) & rows=64, multi-chunk (small part_buf) & single-chunk (big part_buf),
    //    ring=0 (_cow and _cow_nopfx) & ring=113 (< pfx_len!).
    const size_t part_big_floats = size_t(kNKv) * 128ULL * 8ULL * 256ULL / 2ULL;
    const size_t part_small_floats = size_t(kNKv) * 8ULL * 8ULL * 256ULL / 2ULL;  // forces chunk_cap = 8!
    Buffer dpart_big(part_big_floats * sizeof(float));
    Buffer dpart_small(part_small_floats * sizeof(float));

    const size_t store_before = md::q4_qsa_mpp_store_bytes();
    const bool orig_is_a10 = md::hw_topo().is_apple10;
    const char* qsa_mpp_env = std::getenv("STRATA_METAL_QSA_MPP");
    const bool mpp_env_disabled = (qsa_mpp_env != nullptr && qsa_mpp_env[0] != '\0' && std::strcmp(qsa_mpp_env, "0") == 0);
    md::MetalHwTopo a10_topo{};
    a10_topo.is_apple10 = true;
    a10_topo.gpu_gen = 17;
    a10_topo.gpu_cores = 40;
    a10_topo.host_ram_bytes = uint64_t(64) << 30;
    const int g_cases[] = {8, 4};
    const int row_cases[] = {33, 64};

    for (int G : g_cases) {
        const int n_head = kNKv * G;
        for (int rows : row_cases) {
            std::vector<float> q_h(size_t(rows) * size_t(n_head) * kDim);
            for (float& x : q_h) x = dist_pfx(rng);
            std::vector<int32_t> ids_h, cnt_h;
            std::vector<int32_t> ids_nn_h, cnt_nn_h;
            build_cow_sel(rows, /*allow_neg=*/true, ids_h, cnt_h);
            build_cow_sel(rows, /*allow_neg=*/false, ids_nn_h, cnt_nn_h);

            Buffer dq(q_h);
            Buffer dids(ids_h.size() * sizeof(int32_t));
            dids.put(ids_h.data(), ids_h.size() * sizeof(int32_t));
            Buffer dcnt(cnt_h.size() * sizeof(int32_t));
            dcnt.put(cnt_h.data(), cnt_h.size() * sizeof(int32_t));
            Buffer dids_nn(ids_nn_h.size() * sizeof(int32_t));
            dids_nn.put(ids_nn_h.data(), ids_nn_h.size() * sizeof(int32_t));
            Buffer dcnt_nn(cnt_nn_h.size() * sizeof(int32_t));
            dcnt_nn.put(cnt_nn_h.data(), cnt_nn_h.size() * sizeof(int32_t));
            Buffer dout_ref(q_h.size() * sizeof(float));
            Buffer dout_cow(q_h.size() * sizeof(float));
            Buffer dout_fast(q_h.size() * sizeof(float));
            Buffer dout_raw(q_h.size() * sizeof(float));

            for (int ring : {0, kRing}) {
                const auto cpu_q8 = cpu_cow_ref(q_h, kp_q8_deq, vp_q8_deq, ks_q8_deq, vs_q8_deq,
                                                ids_h, cnt_h, rows, n_head, kCap, ring);
                const auto cpu_nv4 = cpu_cow_ref(q_h, kp_nv4_deq, vp_nv4_deq, ks_nv4_deq, vs_nv4_deq,
                                                 ids_h, cnt_h, rows, n_head, kCap, ring);

                // mode 0 = Q8 contig, mode 1 = Q8 non-default kv_rs, mode 2 = NVFP4
                for (int mode = 0; mode < 3; ++mode) {
                    if (mode == 1 && G == 4 && rows == 64) continue;  // covered on G=8/33,64 and G=4/33
                    const char* mname = (mode == 0) ? "q8" : (mode == 1 ? "q8_padrs" : "nvfp4");
                    const p::Kvq8 kq = (mode == 1) ? kq8_sfx_pad : kq8_sfx;
                    const p::Kvq8 vq = (mode == 1) ? vq8_sfx_pad : vq8_sfx;
                    const p::QsaKv2Seg& seg = (mode == 2) ? pfx_nv4 : ((mode == 1) ? pfx_q8_pad : pfx_q8);
                    const auto& cpu_ref = (mode == 2) ? cpu_nv4 : cpu_q8;

                    // Reference GPU run with V3=0, V3_COW=0 (uses non-negative sel_ids for legacy Q8 batch kernel)
                    if (!orig_is_a10) md::set_hw_topo_override_for_test(nullptr);
                    md::set_qsa_prefill_v3_for_test(0);
                    md::set_qsa_prefill_v3_fast_for_test(0);
                    md::set_qsa_v3_cow_for_test(0);
                    ck(g::memset_async(dout_ref.ptr, 0xFF, q_h.size() * sizeof(float), s));
                    if (mode == 2) {
                        p::q4_qsa_attend_nvfp4(dq.as(), dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(),
                                               dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                               dout_ref.as(), dpart_big.as(), part_big_floats,
                                               kDim, n_head, kNKv, rows, scale, ring, s, &seg);
                    } else {
                        p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq,
                                         dids_nn.as<int32_t>(), kCap, dcnt_nn.as<int32_t>(),
                                         dout_ref.as(), dpart_big.as(), part_big_floats,
                                         kDim, n_head, kNKv, rows, scale, ring, s, &seg);
                    }
                    ck(g::stream_synchronize(s));
                    const auto gpu_ref = dout_ref.read(q_h.size());

                    // Enable Apple10 topo on Apple9 M4 so qsa_mpp_enabled() is true for public NVFP4 hook too.
                    if (!orig_is_a10) md::set_hw_topo_override_for_test(&a10_topo);

                    for (int small_part : {0, 1}) {
                        float* pb = small_part ? dpart_small.as() : dpart_big.as();
                        const size_t pf = small_part ? part_small_floats : part_big_floats;
                        const int chunk_cap = small_part ? 8 : 128;
                        const uint64_t exp_dispatches = 2ULL * uint64_t((rows + chunk_cap - 1) / chunk_cap);

                        // (a) Direct raw V3 CoW call (_cow and _cow_nopfx): MUST return true and dispatch 2*chunks kernels.
                        md::set_qsa_prefill_v3_for_test(1);
                        md::set_qsa_v3_cow_for_test(1);
                        for (int fast_raw : {0, 1}) {
                            md::set_qsa_prefill_v3_fast_for_test(fast_raw);
                            ck(g::memset_async(dout_raw.ptr, 0xFF, q_h.size() * sizeof(float), s));
                            const uint64_t d0 = g::metal::stats().dispatches;
                            bool raw_ok = false;
                            if (mode == 2) {
                                raw_ok = md::q4_qsa_attend_v3_nvfp4_raw(
                                    dq.as(), dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(),
                                    dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                    dout_raw.as(), pb, pf, kDim, n_head, kNKv, rows, scale, ring, s, &seg);
                            } else {
                                raw_ok = md::q4_qsa_attend_v3_raw(
                                    dq.as(), nullptr, nullptr, kq, vq,
                                    dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                    dout_raw.as(), pb, pf, kDim, n_head, kNKv, rows, scale, ring, s, &seg);
                            }
                            ck(g::stream_synchronize(s));
                            const uint64_t dd = g::metal::stats().dispatches - d0;
                            if (!raw_ok || dd != exp_dispatches) {
                                std::printf("[FAIL] v3_cow_raw(%s,G=%d,R=%d,ring=%d,sm=%d,fast=%d): ok=%d dispatches=%llu exp=%llu\n",
                                            mname, G, rows, ring, small_part, fast_raw, int(raw_ok),
                                            (unsigned long long) dd, (unsigned long long) exp_dispatches);
                                ++bad;
                            } else if (small_part == 0) {
                                char rlbl[128];
                                std::snprintf(rlbl, sizeof(rlbl), "v3_cow_raw_vs_cpu(%s,G=%d,R=%d,ring=%d,fast=%d)",
                                              mname, G, rows, ring, fast_raw);
                                bad += check_cow_out(dout_raw.read(q_h.size()), cpu_ref, ids_h, cnt_h,
                                                     rows, n_head, kCap, rlbl);
                            }
                        }

                        // (b) Public dispatcher V3 CoW (_cow): assert exact 2*chunks dispatches (never 1-dispatch legacy fallback).
                        md::set_qsa_prefill_v3_for_test(1);
                        md::set_qsa_prefill_v3_fast_for_test(0);
                        md::set_qsa_v3_cow_for_test(1);
                        ck(g::memset_async(dout_cow.ptr, 0xFF, q_h.size() * sizeof(float), s));
                        const uint64_t d_cow0 = g::metal::stats().dispatches;
                        if (mode == 2) {
                            p::q4_qsa_attend_nvfp4(dq.as(), dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(),
                                                   dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                                   dout_cow.as(), pb, pf,
                                                   kDim, n_head, kNKv, rows, scale, ring, s, &seg);
                        } else {
                            p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq,
                                             dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                             dout_cow.as(), pb, pf,
                                             kDim, n_head, kNKv, rows, scale, ring, s, &seg);
                        }
                        const uint64_t d_cow_delta = g::metal::stats().dispatches - d_cow0;
                        if ((mode != 2 || !mpp_env_disabled) && d_cow_delta != exp_dispatches) {
                            std::printf("[FAIL] v3_cow public dispatch count (%s,G=%d,R=%d,ring=%d,sm=%d): got=%llu exp=%llu (fallback suspected)\n",
                                        mname, G, rows, ring, small_part,
                                        (unsigned long long) d_cow_delta, (unsigned long long) exp_dispatches);
                            ++bad;
                        }

                        // (c) Public dispatcher V3 CoW Fast (_cow_nopfx when ring == 0; _cow when ring > 0)
                        md::set_qsa_prefill_v3_fast_for_test(1);
                        ck(g::memset_async(dout_fast.ptr, 0xFF, q_h.size() * sizeof(float), s));
                        const uint64_t d_fast0 = g::metal::stats().dispatches;
                        if (mode == 2) {
                            p::q4_qsa_attend_nvfp4(dq.as(), dk_nv4_s.as<uint8_t>(), dv_nv4_s.as<uint8_t>(),
                                                   dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                                   dout_fast.as(), pb, pf,
                                                   kDim, n_head, kNKv, rows, scale, ring, s, &seg);
                        } else {
                            p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq,
                                             dids.as<int32_t>(), kCap, dcnt.as<int32_t>(),
                                             dout_fast.as(), pb, pf,
                                             kDim, n_head, kNKv, rows, scale, ring, s, &seg);
                        }
                        const uint64_t d_fast_delta = g::metal::stats().dispatches - d_fast0;
                        if ((mode != 2 || !mpp_env_disabled) && d_fast_delta != exp_dispatches) {
                            std::printf("[FAIL] v3_cow_fast public dispatch count (%s,G=%d,R=%d,ring=%d,sm=%d): got=%llu exp=%llu (fallback suspected)\n",
                                        mname, G, rows, ring, small_part,
                                        (unsigned long long) d_fast_delta, (unsigned long long) exp_dispatches);
                            ++bad;
                        }
                        ck(g::stream_synchronize(s));

                        const auto got_cow = dout_cow.read(q_h.size());
                        const auto got_fast = dout_fast.read(q_h.size());
                        char lbl[128];
                        std::snprintf(lbl, sizeof(lbl), "v3_cow_vs_cpu(%s,G=%d,R=%d,ring=%d,sm=%d)",
                                      mname, G, rows, ring, small_part);
                        bad += check_cow_out(got_cow, cpu_ref, ids_h, cnt_h, rows, n_head, kCap, lbl);
                        std::snprintf(lbl, sizeof(lbl), "v3_cow_fast_vs_cpu(%s,G=%d,R=%d,ring=%d,sm=%d)",
                                      mname, G, rows, ring, small_part);
                        bad += check_cow_out(got_fast, cpu_ref, ids_h, cnt_h, rows, n_head, kCap, lbl);

                        // Direct GPU-vs-GPU parity against V3=0 baseline
                        if (mode == 2) {
                            std::snprintf(lbl, sizeof(lbl), "v3_cow_vs_gpu(%s,G=%d,R=%d,ring=%d,sm=%d)",
                                          mname, G, rows, ring, small_part);
                            bad += check_cow_out(got_cow, gpu_ref, ids_h, cnt_h, rows, n_head, kCap, lbl);
                        } else if (small_part == 0) {
                            md::set_qsa_prefill_v3_fast_for_test(0);
                            ck(g::memset_async(dout_cow.ptr, 0xFF, q_h.size() * sizeof(float), s));
                            const uint64_t d_nn0 = g::metal::stats().dispatches;
                            p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq,
                                             dids_nn.as<int32_t>(), kCap, dcnt_nn.as<int32_t>(),
                                             dout_cow.as(), pb, pf,
                                             kDim, n_head, kNKv, rows, scale, ring, s, &seg);
                            ck(g::stream_synchronize(s));
                            const uint64_t d_nn_delta = g::metal::stats().dispatches - d_nn0;
                            if (d_nn_delta != exp_dispatches) {
                                std::printf("[FAIL] v3_cow_nn dispatch count (%s,G=%d,R=%d,ring=%d): got=%llu exp=%llu\n",
                                            mname, G, rows, ring,
                                            (unsigned long long) d_nn_delta, (unsigned long long) exp_dispatches);
                                ++bad;
                            }
                            const auto got_cow_nn = dout_cow.read(q_h.size());
                            std::snprintf(lbl, sizeof(lbl), "v3_cow_vs_gpu(%s,G=%d,R=%d,ring=%d,sm=%d)",
                                          mname, G, rows, ring, small_part);
                            bad += check_cow_out(got_cow_nn, gpu_ref, ids_nn_h, cnt_nn_h, rows, n_head, kCap, lbl);
                        }

                        float diff_cf = 0.0f;
                        for (size_t i = 0; i < got_cow.size(); ++i) {
                            diff_cf = std::max(diff_cf, std::abs(got_fast[i] - got_cow[i]));
                        }
                        if (diff_cf > 1e-6f) {
                            std::printf("[FAIL] v3_cow_fast vs v3_cow (%s,G=%d,R=%d,ring=%d,sm=%d): max_diff=%g\n",
                                        mname, G, rows, ring, small_part, diff_cf);
                            ++bad;
                        }
                    }
                    if (!orig_is_a10) md::set_hw_topo_override_for_test(nullptr);
                }
            }
        }
    }

    const size_t store_after = md::q4_qsa_mpp_store_bytes();
    if (store_after != store_before) {
        std::printf("[FAIL] v3_cow zero_store_alloc: delta=%zd\n",
                    static_cast<ptrdiff_t>(store_after) - static_cast<ptrdiff_t>(store_before));
        ++bad;
    }

    std::printf("[%s] test_qsa_prefill_v3_cow_parity (q8/q8_padrs/nvfp4, G=4/8, R=33/64, ring=0/113, multi-chunk, fallback, nopfx, guards; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int test_qsa_score_v3_v4_and_topk_u16_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            p::set_qsa_score_v3_for_test(-1);
            md::set_qsa_score_v4_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);

    // 0) Policy & override checks + CPU uint16 encoder edge invariants.
    {
        const auto td = md::metal_tier_defaults_now();
        auto check_flag = [&](const char* env_name, bool tier_default,
                              bool (*getter)() noexcept, void (*setter)(int) noexcept) {
            const int env = md::parse_optional_bool_env(env_name);
            const bool expect_on = (env >= 0) ? (env != 0) : tier_default;
            if (getter() != expect_on) {
                std::printf("[FAIL] %s default policy: got=%d expected=%d\n", env_name, int(getter()), int(expect_on));
                ++bad;
            }
            if (env < 0) {
                md::set_metal_autotune_override_for_test(0);
                if (getter()) {
                    std::printf("[FAIL] %s autotune=0 rollback\n", env_name);
                    ++bad;
                }
                md::set_metal_autotune_override_for_test(-1);
            }
            setter(1);
            if (!getter()) { std::printf("[FAIL] %s override(1)\n", env_name); ++bad; }
            setter(0);
            if (getter()) { std::printf("[FAIL] %s override(0)\n", env_name); ++bad; }
            setter(-1);
            if (getter() != expect_on) { std::printf("[FAIL] %s override(-1)\n", env_name); ++bad; }
        };
        check_flag("STRATA_METAL_QSA_SCORE_V3", td.qsa_score_v3,
                   p::q4_metal_qsa_score_v3_enabled, p::set_qsa_score_v3_for_test);
        check_flag("STRATA_METAL_QSA_SCORE_V4", td.qsa_score_v4,
                   md::qsa_score_v4_enabled, md::set_qsa_score_v4_for_test);

        if (cpu_encode_qsa_score_u16(-0.0f, false) != 1u ||
            cpu_encode_qsa_score_u16(+0.0f, false) != 1u ||
            cpu_encode_qsa_score_u16(std::numeric_limits<float>::quiet_NaN(), false) != 0u ||
            cpu_encode_qsa_score_u16(-1.0f, false) != 0u ||
            cpu_encode_qsa_score_u16(1.0f, true) != 0u ||
            cpu_encode_qsa_score_u16(INFINITY, false) != 0x7C00u) {
            std::printf("[FAIL] cpu_encode_qsa_score_u16 boundary check\n");
            ++bad;
        }
    }

    constexpr int kIdxHeads = 4;
    constexpr int kIdxDim = 128;
    constexpr int kIdxBlock = 4;
    constexpr int kMaxRows = 130;
    constexpr int kMaxBlocksCap = 16384;
    constexpr int kMaxStrideCap = 16392;

    auto next_unit = [](uint32_t& st) -> float {
        st ^= st << 13u;
        st ^= st >> 17u;
        st ^= st << 5u;
        return (float(st & 0xFFFFFFu) * (1.0f / 8388608.0f)) - 1.0f;
    };
    uint32_t k_state = 0x27B01234u;
    std::vector<float> h_q(size_t(kMaxRows) * kIdxHeads * kIdxDim);
    for (float& x : h_q) x = 0.55f * (next_unit(k_state) + next_unit(k_state));
    std::vector<float> h_pool_f32_base(size_t(kMaxBlocksCap) * kIdxDim);
    for (float& x : h_pool_f32_base) x = 0.45f * (next_unit(k_state) + next_unit(k_state));
    std::vector<uint16_t> h_pool_f16_base(h_pool_f32_base.size());
    for (size_t i = 0; i < h_pool_f32_base.size(); ++i) {
        _Float16 h = _Float16(h_pool_f32_base[i]);
        std::memcpy(&h_pool_f16_base[i], &h, 2);
    }

    Buffer diq(h_q);
    const size_t qh_scratch_bytes = size_t((kMaxRows + 63) & ~63) * kIdxHeads * kIdxDim * 2ULL;
    const size_t qh_chunked_bytes = 64ULL * kIdxHeads * kIdxDim * 2ULL;
    Buffer d_qh_scratch(qh_scratch_bytes);
    Buffer d_qh_chunked(qh_chunked_bytes);
    Buffer dsc_v3(size_t(kMaxRows) * size_t(kMaxStrideCap) * 2ULL + 16ULL);
    Buffer dsc_v4(size_t(kMaxRows) * size_t(kMaxStrideCap) * 2ULL + 16ULL);
    Buffer dsc_f32(size_t(kMaxRows) * size_t(kMaxBlocksCap) * 4ULL);
    Buffer dat(8);

    auto compare_u16_vs_f32 = [&](const std::vector<uint16_t>& got_u16, const std::vector<float>& ref_f32,
                                  int rows, int max_blocks, int stride_u16, int stride_f32,
                                  int64_t base_pos, bool uniform_committed, const char* label) -> int {
        int mm = 0;
        for (int t = 0; t < rows; ++t) {
            const int64_t nv = uniform_committed ? (base_pos / int64_t(kIdxBlock))
                                                 : ((base_pos + int64_t(t) + 1) / int64_t(kIdxBlock));
            for (int b = 0; b < max_blocks; ++b) {
                const uint16_t gu = got_u16[size_t(t) * size_t(stride_u16) + size_t(b)];
                const float rf = ref_f32[size_t(t) * size_t(stride_f32) + size_t(b)];
                if (int64_t(b) >= nv) {
                    if (gu != 0u) {
                        if (mm < 4) std::printf("[FAIL] %s t=%d b=%d masked expected 0 got %u\n", label, t, b, gu);
                        ++mm;
                    }
                } else {
                    if (gu < 1u || gu > 0x7C00u) {
                        if (mm < 4) std::printf("[FAIL] %s t=%d b=%d unmasked out-of-range u16=%u\n", label, t, b, gu);
                        ++mm;
                        continue;
                    }
                    const float df = cpu_decode_qsa_score_u16(gu);
                    const float err = std::abs(df - rf);
                    if (!std::isfinite(df) || err > 2e-2f * (1.0f + std::abs(rf))) {
                        if (mm < 4) {
                            std::printf("[FAIL] %s t=%d b=%d u16=%u deq=%g ref=%g err=%g\n",
                                        label, t, b, gu, df, rf, err);
                        }
                        ++mm;
                    }
                }
            }
        }
        return mm;
    };

    // 1) Strict 0-byte allocation check across Score V3, Score V4, multi-chunk, 3 MiB high-watermark, and Top-K U16.
    {
        const int max_blocks = 4096, stride = 4096, rows = 130;
        const int64_t pos = int64_t(max_blocks) * kIdxBlock - rows - 5;
        Buffer dpool_f(size_t(max_blocks) * kIdxDim * 4ULL);
        dpool_f.put(h_pool_f32_base.data(), size_t(max_blocks) * kIdxDim * 4ULL);
        Buffer dpool_h(size_t(max_blocks) * kIdxDim * 2ULL);
        dpool_h.put(h_pool_f16_base.data(), size_t(max_blocks) * kIdxDim * 2ULL);
        const int sel_cap = 512 * kIdxBlock + kIdxBlock;
        Buffer dids(size_t(rows) * sel_cap * 4ULL), dcnt(size_t(rows) * 4ULL);

        const size_t alloc_before = g::metal::current_allocated_bytes();
        const size_t store_before = md::q4_qsa_mpp_store_bytes();
        md::set_qsa_score_v4_for_test(1);
        bool ok = true;
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_f.as(), false, dsc_v3.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, 17, s, nullptr, false,
                                      d_qh_scratch.as(), qh_scratch_bytes, 0);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_v3.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, 17, s, nullptr, false,
                                      d_qh_scratch.as(), qh_scratch_bytes, 0);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_f.as(), false, dsc_v3.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                      d_qh_scratch.as(), qh_scratch_bytes, 1);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_v3.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                      d_qh_scratch.as(), qh_scratch_bytes, 2);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_v4.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                      d_qh_chunked.as(), qh_chunked_bytes, 4);
        ok &= md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_v4.as(), stride, max_blocks,
                                      kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                      d_qh_chunked.as(), qh_chunked_bytes, 5);
        ok &= p::q4_qsa_topk_v3_u16(dsc_v3.as<uint16_t>(), 1024, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                    512, kIdxBlock, 1024LL * kIdxBlock - rows - 1, rows, s, nullptr, false);
        ok &= p::q4_qsa_topk_v3_u16(dsc_v3.as<uint16_t>(), stride, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                    512, kIdxBlock, pos, rows, s, nullptr, false);
        ck(g::stream_synchronize(s));
        const size_t alloc_after = g::metal::current_allocated_bytes();
        const size_t store_after = md::q4_qsa_mpp_store_bytes();
        if (!ok || alloc_after != alloc_before || store_after != store_before) {
            std::printf("[FAIL] score_v3_v4 zero_alloc: ok=%d alloc_delta=%zd store_delta=%zd\n",
                        int(ok), static_cast<ptrdiff_t>(alloc_after) - static_cast<ptrdiff_t>(alloc_before),
                        static_cast<ptrdiff_t>(store_after) - static_cast<ptrdiff_t>(store_before));
            ++bad;
        } else {
            std::printf("[PASS] score_v3_v4 + topk_v3_u16 zero_alloc: 0 B allocated\n");
        }
        // Negative guards: devK paths (force_path=2 and force_path=5) must reject pool_f16=false.
        if (md::q4_qsa_score_v3_raw(diq.as(), dpool_f.as(), false, dsc_v3.as(), stride, max_blocks,
                                    kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                    d_qh_scratch.as(), qh_scratch_bytes, 2) ||
            md::q4_qsa_score_v3_raw(diq.as(), dpool_f.as(), false, dsc_v4.as(), stride, max_blocks,
                                    kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr, false,
                                    d_qh_scratch.as(), qh_scratch_bytes, 5)) {
            std::printf("[FAIL] score_v3/v4 devK failed to reject pool_f16=false\n");
            ++bad;
        }
    }

    // 2) Full Score V3 & Score V4 parity matrix vs exact CPU FP32 ref and V3-vs-V4 exact U16 parity.
    {
        struct Shape {
            int max_blocks;
            int stride;
            int64_t base_pos;
            std::vector<int> rows_list;
            bool unaligned_out;
            const char* tag;
        };
        const Shape shapes[] = {
            {  64,   64,  120LL, {17, 32, 64, 65}, false, "mb64_s64"},
            {  64,   64,  256LL, {64, 130},        true,  "mb64_s64_unaligned"},
            {  65,   67,  120LL, {33, 64, 130},    false, "mb65_s67_nonmul4"},
            { 127,  128,  288LL, {19, 64, 130},    false, "mb127_s128_pad"},
            {1024, 1027, 3840LL, {65, 130},        false, "mb1024_s1027_nonmul4"},
        };
        int cases = 0;
        int score_bad = 0;
        for (const auto& sh : shapes) {
            const int max_blocks = sh.max_blocks;
            const int stride = sh.stride;
            const int64_t base_pos = sh.base_pos;
            const int64_t nv_poison = (base_pos + kMaxRows + 1) / kIdxBlock;

            std::vector<float> h_pf(h_pool_f32_base.begin(), h_pool_f32_base.begin() + size_t(max_blocks) * kIdxDim);
            std::vector<uint16_t> h_ph(h_pool_f16_base.begin(), h_pool_f16_base.begin() + size_t(max_blocks) * kIdxDim);
            for (int b = int(std::max<int64_t>(0, nv_poison)); b < max_blocks; ++b) {
                for (int d = 0; d < kIdxDim; ++d) {
                    h_pf[size_t(b) * kIdxDim + d] = std::numeric_limits<float>::quiet_NaN();
                    h_ph[size_t(b) * kIdxDim + d] = 0x7E00u;
                }
            }
            Buffer dpool_f(h_pf);
            Buffer dpool_h(h_ph.size() * 2ULL);
            dpool_h.put(h_ph.data(), h_ph.size() * 2ULL);

            const long long h_at = static_cast<long long>(base_pos);
            dat.put(&h_at, 8);
            const size_t pad_u16 = sh.unaligned_out ? 1u : 0u;
            uint16_t* v3_out = dsc_v3.as<uint16_t>() + pad_u16;
            uint16_t* v4_out = dsc_v4.as<uint16_t>() + pad_u16;

            for (int rows : sh.rows_list) {
                for (bool uniform_comm : {false, true}) {
                    std::vector<float> ref_f32(size_t(rows) * size_t(max_blocks), -INFINITY);
                    if (max_blocks <= 127) {
                        const float inv_sqrt_d = 1.0f / std::sqrt(float(kIdxDim));
                        for (int t = 0; t < rows; ++t) {
                            const int64_t nv = uniform_comm ? (base_pos / kIdxBlock)
                                                            : ((base_pos + t + 1) / kIdxBlock);
                            for (int b = 0; b < max_blocks && int64_t(b) < nv; ++b) {
                                double tot = 0.0;
                                for (int h = 0; h < kIdxHeads; ++h) {
                                    double dot = 0.0;
                                    for (int d = 0; d < kIdxDim; ++d) {
                                        dot += double(h_q[(size_t(t) * kIdxHeads + h) * kIdxDim + d]) *
                                               double(h_pf[size_t(b) * kIdxDim + d]);
                                    }
                                    if (dot > 0.0) tot += dot;
                                }
                                ref_f32[size_t(t) * max_blocks + b] = float(tot) * inv_sqrt_d;
                            }
                        }
                    } else {
                        if (!md::q4_qsa_score_v3_raw(diq.as(), dpool_h.as(), true, dsc_f32.as(), max_blocks,
                                                     max_blocks, kIdxHeads, kIdxDim, kIdxBlock, base_pos, rows, s,
                                                     nullptr, uniform_comm, nullptr, 0, /*force_path=*/-1)) {
                            ++score_bad;
                            continue;
                        }
                        ck(g::stream_synchronize(s));
                        ref_f32 = dsc_f32.read(size_t(rows) * size_t(max_blocks));
                    }

                    for (bool pool_f16 : {false, true}) {
                        const void* pool_p = pool_f16 ? dpool_h.ptr : dpool_f.ptr;
                        for (bool use_at : {false, true}) {
                            const long long* at_p = use_at ? dat.as<long long>() : nullptr;
                            const int64_t call_pos = use_at ? 0 : base_pos;
                            const int fp_v3 = (rows < 32) ? 3 : (pool_f16 ? 2 : 1);
                            const bool ok3 = md::q4_qsa_score_v3_raw(
                                diq.as(), pool_p, pool_f16, v3_out, stride, max_blocks, kIdxHeads, kIdxDim, kIdxBlock,
                                call_pos, rows, s, at_p, uniform_comm, d_qh_scratch.as(), qh_scratch_bytes, fp_v3);
                            ck(g::stream_synchronize(s));
                            if (!ok3) {
                                std::printf("[FAIL] score_v3 launch %s r=%d f16=%d uc=%d at=%d\n",
                                            sh.tag, rows, int(pool_f16), int(uniform_comm), int(use_at));
                                ++score_bad;
                                continue;
                            }
                            const auto raw_v3 = dsc_v3.read<uint16_t>(pad_u16 + size_t(rows) * size_t(stride));
                            std::vector<uint16_t> got_v3(raw_v3.begin() + ptrdiff_t(pad_u16), raw_v3.end());
                            char lbl[128];
                            std::snprintf(lbl, sizeof(lbl), "v3 %s r=%d f16=%d uc=%d at=%d",
                                          sh.tag, rows, int(pool_f16), int(uniform_comm), int(use_at));
                            score_bad += compare_u16_vs_f32(got_v3, ref_f32, rows, max_blocks, stride, max_blocks,
                                                            base_pos, uniform_comm, lbl);
                            ++cases;

                            if (rows >= 32) {
                                const int fp_v4 = pool_f16 ? 5 : 4;
                                const bool ok4 = md::q4_qsa_score_v3_raw(
                                    diq.as(), pool_p, pool_f16, v4_out, stride, max_blocks, kIdxHeads, kIdxDim,
                                    kIdxBlock, call_pos, rows, s, at_p, uniform_comm, d_qh_chunked.as(),
                                    qh_chunked_bytes, fp_v4);
                                ck(g::stream_synchronize(s));
                                if (!ok4) {
                                    std::printf("[FAIL] score_v4 launch %s r=%d f16=%d uc=%d at=%d\n",
                                                sh.tag, rows, int(pool_f16), int(uniform_comm), int(use_at));
                                    ++score_bad;
                                    continue;
                                }
                                const auto raw_v4 = dsc_v4.read<uint16_t>(pad_u16 + size_t(rows) * size_t(stride));
                                std::vector<uint16_t> got_v4(raw_v4.begin() + ptrdiff_t(pad_u16), raw_v4.end());
                                int diffs = 0;
                                for (int t = 0; t < rows; ++t) {
                                    for (int b = 0; b < max_blocks; ++b) {
                                        const size_t idx = size_t(t) * size_t(stride) + size_t(b);
                                        if (got_v4[idx] != got_v3[idx]) ++diffs;
                                    }
                                }
                                if (diffs > 0) {
                                    std::printf("[FAIL] score_v4 vs v3 exact %s r=%d f16=%d uc=%d at=%d: %d diffs\n",
                                                sh.tag, rows, int(pool_f16), int(uniform_comm), int(use_at), diffs);
                                    ++score_bad;
                                }
                                ++cases;
                            }
                        }
                    }
                }
            }
        }
        // Padding-zero check on mb=127, stride=128 across all V3 & V4 paths + early-exit.
        {
            constexpr int kMb = 127, kStride = 128;
            Buffer dpool_f(size_t(kMb) * kIdxDim * 4ULL);
            dpool_f.put(h_pool_f32_base.data(), size_t(kMb) * kIdxDim * 4ULL);
            Buffer dpool_h(size_t(kMb) * kIdxDim * 2ULL);
            dpool_h.put(h_pool_f16_base.data(), size_t(kMb) * kIdxDim * 2ULL);
            const std::vector<uint16_t> poison(size_t(70) * kStride, 0x7FFFu);
            struct PadCase { const char* name; int rows; bool f16; int fp; int64_t pos; bool uc; };
            const PadCase pcs[] = {
                {"v3_16x64_f32",   19, false, 3, 288, false},
                {"v3_16x64_f16",   19, true,  3, 288, false},
                {"v3_16x64_early", 19, true,  3,   0, true },
                {"v3_64x64_sk",    70, true,  1, 288, false},
                {"v3_64x64_devk",  70, true,  2, 288, false},
                {"v4_64x64_sk",    70, true,  4, 288, false},
                {"v4_64x64_devk",  70, true,  5, 288, false},
                {"v4_64x64_early", 70, true,  5,   0, true },
            };
            for (const auto& pc : pcs) {
                dsc_v3.put(poison.data(), size_t(pc.rows) * kStride * 2ULL);
                const bool ok = md::q4_qsa_score_v3_raw(
                    diq.as(), pc.f16 ? dpool_h.ptr : dpool_f.ptr, pc.f16, dsc_v3.as(), kStride, kMb,
                    kIdxHeads, kIdxDim, kIdxBlock, pc.pos, pc.rows, s, nullptr, pc.uc,
                    d_qh_scratch.as(), qh_scratch_bytes, pc.fp);
                ck(g::stream_synchronize(s));
                int nz = ok ? 0 : 1;
                if (ok) {
                    const auto got = dsc_v3.read<uint16_t>(size_t(pc.rows) * kStride);
                    for (int t = 0; t < pc.rows; ++t) {
                        if (got[size_t(t) * kStride + (kStride - 1)] != 0u) ++nz;
                    }
                }
                if (nz > 0) {
                    std::printf("[FAIL] score pad_zero %s: %d non-zero\n", pc.name, nz);
                    ++score_bad;
                }
            }
        }
        std::printf("[%s] score_v3 + score_v4 parity + pad_zero (%d cases, %d failures)\n",
                    score_bad == 0 ? "PASS" : "FAIL", cases, score_bad);
        bad += score_bad;
    }

    // 3) Top-K V3 U16 strict bit-exact parity vs CPU uint16 reference across small_4 and 2pass.
    {
        int tk_cases = 0, tk_bad = 0;
        std::mt19937 trng(0x27B709F0u);
        std::uniform_real_distribution<float> u01(0.0f, 1.0f);
        std::uniform_real_distribution<float> upos(0.01f, 80.0f);

        auto fill_u16_pattern = [&](std::vector<uint16_t>& dst, int rows, int stride, int pat) {
            dst.resize(size_t(rows) * size_t(stride));
            for (int r = 0; r < rows; ++r) {
                for (int b = 0; b < stride; ++b) {
                    uint16_t k = 1u;
                    if (pat == 0) k = (u01(trng) < 0.80f) ? uint16_t(1u) : cpu_encode_qsa_score_u16(upos(trng), false);
                    else if (pat == 1) k = 1u;
                    else if (pat == 2) k = 0u;
                    else if (pat == 3) k = 0x4500u;
                    else if (pat == 4) {
                        if (b % 97 == 0) k = 0x5200u;
                        else if (b % 3 == 0) k = 33u;
                        else if (b % 3 == 1) k = 32u;
                        else k = 31u;
                    } else if (pat == 5) {
                        if (b % 200 == 0) k = 25000u;
                        else if (b % 2 == 0) k = uint16_t(16000u + ((b + r) & 31));
                        else k = 1u;
                    } else {
                        k = (b % std::max(1, stride / 100) == 0) ? uint16_t(12000u + (b & 1023)) : uint16_t(1u);
                    }
                    dst[size_t(r) * size_t(stride) + size_t(b)] = k;
                }
            }
        };

        auto run_tk = [&](const char* name, int stride, int top_blocks, int idx_block,
                          const std::vector<int64_t>& row_pos, int sel_cap,
                          bool use_at, bool per_row_at, int pat, bool unaligned_ptr = false) {
            const int rows = int(row_pos.size());
            std::vector<uint16_t> h_sc;
            fill_u16_pattern(h_sc, rows, stride, pat);
            const size_t pad_u16 = unaligned_ptr ? 1u : 0u;
            std::vector<uint16_t> h_buf(pad_u16 + h_sc.size(), 0x7BFFu);
            std::memcpy(h_buf.data() + pad_u16, h_sc.data(), h_sc.size() * 2ULL);
            Buffer dsc(h_buf.size() * 2ULL);
            dsc.put(h_buf.data(), h_buf.size() * 2ULL);
            const uint16_t* sc_ptr = dsc.as<uint16_t>() + pad_u16;

            Buffer dids(size_t(rows) * size_t(std::max(1, sel_cap)) * 4ULL);
            Buffer dcnt(size_t(rows) * 4ULL);
            Buffer d_at(size_t(rows) * 2ULL * sizeof(long long));
            const long long* at_p = nullptr;
            int64_t call_pos = row_pos[0];
            if (per_row_at) {
                std::vector<long long> h_at(size_t(rows) * 2ULL, 0);
                for (int r = 0; r < rows; ++r) h_at[size_t(2 * r)] = static_cast<long long>(row_pos[size_t(r)]);
                d_at.put(h_at.data(), h_at.size() * sizeof(long long));
                at_p = d_at.as<long long>();
                call_pos = 0;
            } else if (use_at) {
                const long long p0 = static_cast<long long>(row_pos[0]);
                d_at.put(&p0, sizeof(long long));
                at_p = d_at.as<long long>();
                call_pos = 0;
            }

            const bool ok = p::q4_qsa_topk_v3_u16(sc_ptr, stride, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                                                  top_blocks, idx_block, call_pos, rows, s, at_p, per_row_at);
            ck(g::stream_synchronize(s));
            if (!ok) {
                std::printf("[FAIL] topk_v3_u16 launch failed: %s\n", name);
                ++tk_bad;
                ++tk_cases;
                return;
            }
            std::vector<int32_t> ref_cnt, ref_ids;
            cpu_qsa_topk_u16_ref(h_sc, stride, top_blocks, idx_block, row_pos, sel_cap, ref_cnt, ref_ids);
            char lbl[128];
            std::snprintf(lbl, sizeof(lbl), "tk_u16 %s s=%d tb=%d pat=%d ua=%d",
                          name, stride, top_blocks, pat, int(unaligned_ptr));
            tk_bad += verify_topk_strict_vs_cpu(
                dcnt.read<int32_t>(size_t(rows)),
                dids.read<int32_t>(size_t(rows) * size_t(std::max(1, sel_cap))),
                ref_cnt, ref_ids, rows, sel_cap, lbl);
            ++tk_cases;
        };

        auto lin_pos = [](int64_t p0, int rows) {
            std::vector<int64_t> v(static_cast<size_t>(rows));
            for (int r = 0; r < rows; ++r) v[size_t(r)] = p0 + r;
            return v;
        };

        for (int stride : {512, 1024, 1025, 4096, 4104, 16384, 65544}) {
            const int rows = (stride >= 65536) ? 4 : 6;
            for (int pat = 0; pat < 7; ++pat) {
                const int tb = (stride == 512) ? 17 : 512;
                const int sel_cap = tb * 4 + 4;
                const int64_t p0 = int64_t(stride) * 4 - rows - 1;
                run_tk("sweep", stride, tb, 4, lin_pos(p0, rows), sel_cap, (pat & 1) != 0, false, pat, false);
            }
        }
        run_tk("nv65544_per_row", 65544, 512, 4,
               {100, 2048, 65534LL * 4 + 1, 65535LL * 4 + 2, 65536LL * 4 + 3, 65544LL * 4 - 1},
               512 * 4 + 4, true, true, 4, false);
        run_tk("trunc_500_4k", 4096, 512, 4, lin_pos(4096LL * 4 - 2, 4), 500, true, false, 1, false);
        run_tk("trunc_passthrough", 16384, 512, 4, {100, 400, 600, 1000}, 500, true, true, 0, false);
        run_tk("unaligned_1024", 1024, 512, 4, lin_pos(1024LL * 4 - 5, 4), 512 * 4 + 4, false, false, 0, true);
        run_tk("unaligned_4104", 4104, 512, 4, lin_pos(4104LL * 4 - 5, 4), 512 * 4 + 4, false, false, 4, true);
        run_tk("nonmul8_4101", 4101, 512, 4, lin_pos(4101LL * 4 - 5, 4), 512 * 4 + 4, false, false, 4, false);
        run_tk("tb_gt2048_4k", 4096, 2100, 4, lin_pos(4096LL * 4 - 5, 4), 9000, true, false, 4, false);

        std::printf("[%s] topk_v3_u16 strict bit-exact parity (%d cases, %d mismatches)\n",
                    tk_bad == 0 ? "PASS" : "FAIL", tk_cases, tk_bad);
        bad += tk_bad;
    }

    // 4) End-to-end q4_qsa_score_v3_u16 -> q4_qsa_topk_v3_u16 vs FP16 q4_qsa_score_f16 -> q4_qsa_topk recall (>= 99.5%).
    {
        constexpr int kE2eRows = 65;
        constexpr int kTopB = 512;
        constexpr int kSelCap = kTopB * kIdxBlock + kIdxBlock;
        Buffer dids_ref(size_t(kE2eRows) * kSelCap * 4ULL), dcnt_ref(size_t(kE2eRows) * 4ULL);
        Buffer dids_u16(size_t(kE2eRows) * kSelCap * 4ULL), dcnt_u16(size_t(kE2eRows) * 4ULL);
        int e2e_bad = 0;

        for (int max_blocks : {1024, 4096, 16384}) {
            const int stride_u16 = (max_blocks + 7) & ~7;
            const int64_t pos = int64_t(max_blocks) * kIdxBlock - kE2eRows - 1;
            Buffer dpool_h(size_t(max_blocks) * kIdxDim * 2ULL);
            dpool_h.put(h_pool_f16_base.data(), size_t(max_blocks) * kIdxDim * 2ULL);

            p::q4_qsa_score_f16(diq.as(), dpool_h.as<uint16_t>(), dsc_f32.as(), max_blocks, max_blocks,
                                kIdxHeads, kIdxDim, kIdxBlock, pos, kE2eRows, s, nullptr);
            p::q4_qsa_topk(dsc_f32.as(), max_blocks, dids_ref.as<int32_t>(), kSelCap, dcnt_ref.as<int32_t>(),
                           kTopB, kIdxBlock, pos, kE2eRows, s, nullptr);

            for (int use_v4 : {0, 1}) {
                md::set_qsa_score_v4_for_test(use_v4);
                const bool ok =
                    p::q4_qsa_score_v3_u16(diq.as(), dpool_h.ptr, /*pool_f16=*/true, dsc_v3.as<uint16_t>(),
                                           stride_u16, max_blocks, kIdxHeads, kIdxDim, kIdxBlock, pos, kE2eRows, s,
                                           nullptr, false, d_qh_scratch.as(), qh_scratch_bytes) &&
                    p::q4_qsa_topk_v3_u16(dsc_v3.as<uint16_t>(), stride_u16, dids_u16.as<int32_t>(), kSelCap,
                                          dcnt_u16.as<int32_t>(), kTopB, kIdxBlock, pos, kE2eRows, s, nullptr, false);
                ck(g::stream_synchronize(s));
                if (!ok) {
                    std::printf("[FAIL] e2e score_v3(v4=%d)+topk_v3 mb=%d launch failed\n", use_v4, max_blocks);
                    ++e2e_bad;
                    continue;
                }
                const auto c_ref = dcnt_ref.read<int32_t>(kE2eRows);
                const auto i_ref = dids_ref.read<int32_t>(size_t(kE2eRows) * kSelCap);
                const auto c_got = dcnt_u16.read<int32_t>(kE2eRows);
                const auto i_got = dids_u16.read<int32_t>(size_t(kE2eRows) * kSelCap);
                size_t total_blks = 0, overlap_blks = 0;
                for (int r = 0; r < kE2eRows; ++r) {
                    if (c_ref[size_t(r)] != c_got[size_t(r)]) {
                        ++e2e_bad;
                        continue;
                    }
                    const size_t base = size_t(r) * kSelCap;
                    int a = 0, b = 0;
                    const int n_full = kTopB * kIdxBlock;
                    while (a < n_full && b < n_full) {
                        const int va = i_ref[base + size_t(a)];
                        const int vb = i_got[base + size_t(b)];
                        if (va == vb) { ++overlap_blks; a += kIdxBlock; b += kIdxBlock; }
                        else if (va < vb) a += kIdxBlock;
                        else b += kIdxBlock;
                    }
                    total_blks += kTopB;
                }
                const double recall = total_blks > 0 ? (100.0 * double(overlap_blks) / double(total_blks)) : 0.0;
                const bool pass = (e2e_bad == 0) && (recall >= 99.5);
                std::printf("[%s] e2e score_v3(v4=%d)->topk_v3_u16 mb=%d: top-512 recall=%.3f%%\n",
                            pass ? "PASS" : "FAIL", use_v4, max_blocks, recall);
                if (!pass) ++e2e_bad;
            }
        }
        bad += e2e_bad;
    }

    return bad;
}

// End-to-end --kv nvfp4 compatibility parity:
// 1) Score V3/V4 + Top-K U16 writing into shared `score_` buffer, followed by `q4_qsa_attend_nvfp4` reusing
//    that exact same `score_` buffer as `part_buf` (mirroring Qwen4::attn()!).
// 2) Verify opt-in `QSA_PREFILL_V3` / `QSA_PREFILL_V3_FAST` on `q4_qsa_attend_nvfp4` matches the default MMA path.
int test_qsa_score_v3_v4_with_nvfp4_kv_parity(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            p::set_qsa_score_v3_for_test(-1);
            md::set_qsa_score_v4_for_test(-1);
            md::set_qsa_prefill_v3_for_test(-1);
            md::set_qsa_prefill_v3_fast_for_test(-1);
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);

    constexpr int kDim = 256;
    constexpr int kNKv = 2;
    constexpr int kG = 8;
    constexpr int kNHead = kNKv * kG;
    constexpr int kIdxHeads = 4;
    constexpr int kIdxDim = 128;
    constexpr int kIdxBlock = 4;
    constexpr int kTopBlocks = 64;
    constexpr int kSelCap = kTopBlocks * kIdxBlock + kIdxBlock;  // 260
    constexpr int kMaxBlocks = 512;
    constexpr int kKvCells = kMaxBlocks * kIdxBlock;             // 2048
    const float scale = 1.0f / std::sqrt(float(kDim));

    std::mt19937 rng(0x4F504E56u);
    std::normal_distribution<float> ndist(0.0f, 0.5f);

    // Populate NVFP4 K/V pools using q4_kv_store_nvfp4.
    const size_t hb = p::kv_nvfp4_bytes_per_head(kDim);
    const size_t kv_pool_bytes = size_t(kKvCells) * size_t(kNKv) * hb;
    Buffer dk_nv4(kv_pool_bytes), dv_nv4(kv_pool_bytes);
    {
        std::vector<float> k_raw(size_t(kKvCells) * size_t(kNKv) * kDim);
        std::vector<float> v_raw(size_t(kKvCells) * size_t(kNKv) * kDim);
        for (float& x : k_raw) x = ndist(rng);
        for (float& x : v_raw) x = ndist(rng);
        Buffer dk_raw(k_raw), dv_raw(v_raw);
        p::q4_kv_store_nvfp4(dk_raw.as(), dv_raw.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                             kNKv, kDim, /*pos=*/0, kKvCells, s, /*ring=*/0);
    }

    // Populate FP16 idx_pool with well-separated block scores so top-64 selection is crisp and realistic.
    std::vector<uint16_t> h_idx_pool(size_t(kMaxBlocks) * kIdxDim);
    for (int b = 0; b < kMaxBlocks; ++b) {
        const float amp = (b % 7 == 0) ? 1.4f : 0.35f;
        for (int d = 0; d < kIdxDim; ++d) {
            const _Float16 h = _Float16(amp * ndist(rng));
            std::memcpy(&h_idx_pool[size_t(b) * kIdxDim + size_t(d)], &h, 2);
        }
    }
    Buffer d_idx_pool(h_idx_pool.size() * 2ULL);
    d_idx_pool.put(h_idx_pool.data(), h_idx_pool.size() * 2ULL);

    for (int rows : {64, 256}) {
        const int64_t pos = int64_t(kKvCells - rows - 3);
        std::vector<float> h_idx_q(size_t(rows) * kIdxHeads * kIdxDim);
        for (float& x : h_idx_q) x = ndist(rng);
        std::vector<float> h_q(size_t(rows) * kNHead * kDim);
        for (float& x : h_q) x = ndist(rng);

        Buffer d_idx_q(h_idx_q);
        Buffer d_q(h_q);
        const size_t qh_bytes = size_t((rows + 63) & ~63) * kIdxHeads * kIdxDim * 2ULL;
        Buffer d_qh_scratch(qh_bytes);

        // Shared score_ / part_buf sized identically to Qwen4::attn().
        const size_t score_f32_floats = size_t(rows) * size_t(kMaxBlocks);
        const int n_chunks = (kSelCap + 63) / 64;
        const size_t part_need_floats = size_t(rows) * size_t(kNHead) * size_t(n_chunks) * (size_t(kDim) + 2ULL);
        const size_t shared_floats = std::max(score_f32_floats, part_need_floats);
        Buffer d_shared(shared_floats * sizeof(float));

        Buffer d_ids_ref(size_t(rows) * kSelCap * sizeof(int32_t));
        Buffer d_cnt_ref(size_t(rows) * sizeof(int32_t));
        Buffer d_ids_v3(size_t(rows) * kSelCap * sizeof(int32_t));
        Buffer d_cnt_v3(size_t(rows) * sizeof(int32_t));
        Buffer d_out_ref(size_t(rows) * kNHead * kDim * sizeof(float));
        Buffer d_out_ref_v3flag(size_t(rows) * kNHead * kDim * sizeof(float));
        Buffer d_out_cand(size_t(rows) * kNHead * kDim * sizeof(float));

        // Baseline: q4_qsa_score_f16 -> q4_qsa_topk -> q4_qsa_attend_nvfp4 (with V3 flags OFF).
        md::set_qsa_prefill_v3_for_test(0);
        md::set_qsa_prefill_v3_fast_for_test(0);
        p::q4_qsa_score_f16(d_idx_q.as(), d_idx_pool.as<uint16_t>(), d_shared.as(), kMaxBlocks, kMaxBlocks,
                            kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s, nullptr);
        p::q4_qsa_topk(d_shared.as(), kMaxBlocks, d_ids_ref.as<int32_t>(), kSelCap, d_cnt_ref.as<int32_t>(),
                       kTopBlocks, kIdxBlock, pos, rows, s, nullptr);
        ck(g::memset_async(d_out_ref.ptr, 0xFF, h_q.size() * sizeof(float), s));
        p::q4_qsa_attend_nvfp4(d_q.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                               d_ids_ref.as<int32_t>(), kSelCap, d_cnt_ref.as<int32_t>(),
                               d_out_ref.as(), d_shared.as(), shared_floats,
                               kDim, kNHead, kNKv, rows, scale, /*ring=*/0, s);

        // Verify opt-in QSA_PREFILL_V3 / V3_FAST on q4_qsa_attend_nvfp4 matches default batch MMA path.
        md::set_qsa_prefill_v3_for_test(1);
        md::set_qsa_prefill_v3_fast_for_test(1);
        ck(g::memset_async(d_out_ref_v3flag.ptr, 0xFF, h_q.size() * sizeof(float), s));
        p::q4_qsa_attend_nvfp4(d_q.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                               d_ids_ref.as<int32_t>(), kSelCap, d_cnt_ref.as<int32_t>(),
                               d_out_ref_v3flag.as(), d_shared.as(), shared_floats,
                               kDim, kNHead, kNKv, rows, scale, /*ring=*/0, s);
        ck(g::stream_synchronize(s));
        const auto out_ref = d_out_ref.read(h_q.size());
        const auto out_ref_v3f = d_out_ref_v3flag.read(h_q.size());
        {
            int nans = 0;
            float max_abs = 0.0f;
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                if (!std::isfinite(out_ref_v3f[i]) || !std::isfinite(out_ref[i])) {
                    ++nans;
                    continue;
                }
                max_abs = std::max(max_abs, std::abs(out_ref_v3f[i] - out_ref[i]));
                dot += double(out_ref_v3f[i]) * double(out_ref[i]);
                ng += double(out_ref_v3f[i]) * double(out_ref_v3f[i]);
                nr += double(out_ref[i]) * double(out_ref[i]);
            }
            const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
            if (nans > 0 || max_abs > 5e-3f || cos_sim < 0.99999) {
                std::printf("[FAIL] nvfp4_kv rows=%d: QSA_PREFILL_V3/V3_FAST vs MMA mismatch max_abs=%g cos=%.7f nans=%d\n",
                            rows, max_abs, cos_sim, nans);
                ++bad;
            }
        }

        // Candidate (both Score V3 and Score V4): score_v3_u16 -> topk_v3_u16 -> q4_qsa_attend_nvfp4 reusing d_shared!
        for (int use_v4 : {0, 1}) {
            md::set_qsa_score_v4_for_test(use_v4);
            const bool ok =
                p::q4_qsa_score_v3_u16(d_idx_q.as(), d_idx_pool.ptr, /*pool_f16=*/true, d_shared.as<uint16_t>(),
                                       kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock, pos, rows, s,
                                       nullptr, false, d_qh_scratch.as(), qh_bytes) &&
                p::q4_qsa_topk_v3_u16(d_shared.as<uint16_t>(), kMaxBlocks, d_ids_v3.as<int32_t>(), kSelCap,
                                      d_cnt_v3.as<int32_t>(), kTopBlocks, kIdxBlock, pos, rows, s, nullptr, false);
            if (!ok) {
                std::printf("[FAIL] nvfp4_kv rows=%d v4=%d: score/topk u16 launch failed\n", rows, use_v4);
                ++bad;
                continue;
            }
            ck(g::memset_async(d_out_cand.ptr, 0xFF, h_q.size() * sizeof(float), s));
            p::q4_qsa_attend_nvfp4(d_q.as(), dk_nv4.as<uint8_t>(), dv_nv4.as<uint8_t>(),
                                   d_ids_v3.as<int32_t>(), kSelCap, d_cnt_v3.as<int32_t>(),
                                   d_out_cand.as(), d_shared.as(), shared_floats,
                                   kDim, kNHead, kNKv, rows, scale, /*ring=*/0, s);
            ck(g::stream_synchronize(s));

            const auto out_cand = d_out_cand.read(h_q.size());
            int nans = 0;
            float max_abs = 0.0f;
            double dot = 0.0, ng = 0.0, nr = 0.0;
            for (size_t i = 0; i < out_ref.size(); ++i) {
                if (!std::isfinite(out_cand[i]) || !std::isfinite(out_ref[i])) {
                    ++nans;
                    continue;
                }
                max_abs = std::max(max_abs, std::abs(out_cand[i] - out_ref[i]));
                dot += double(out_cand[i]) * double(out_ref[i]);
                ng += double(out_cand[i]) * double(out_cand[i]);
                nr += double(out_ref[i]) * double(out_ref[i]);
            }
            const double cos_sim = (ng > 0.0 && nr > 0.0) ? (dot / (std::sqrt(ng) * std::sqrt(nr))) : 0.0;
            const bool pass = (nans == 0) && (cos_sim >= 0.9995) && (max_abs < 5e-2f);
            std::printf("[%s] nvfp4_kv e2e score_v3(v4=%d)->topk_u16->attend_nvfp4 rows=%d: max_abs=%g cos=%.6f nans=%d\n",
                        pass ? "PASS" : "FAIL", use_v4, rows, max_abs, cos_sim, nans);
            if (!pass) ++bad;
        }
    }
    return bad;
}

// Verify STRATA_METAL_QSA_TOPK_PART_RELEASE works on BOTH Apple9/M4 and Apple10 (no is_apple10 gate),
// releases uncaptured QsaMppStore buffers cleanly, preserves bit-exact outputs after re-allocation,
// and keeps graph-captured buffers pinned (never frees them!).
int test_qsa_topk_part_release_and_capture_pin(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    struct Restore {
        bool prev_opt;
        ~Restore() {
            p::set_qsa_topk_part_release_for_test(-1);
            md::q4_qsa_mpp_reset_capture_pin_for_test();
            g::metal::set_optimize(prev_opt);
        }
    } restore{prev_opt};
    g::metal::set_optimize(true);

    // 1) Policy check: NO is_apple10() gate — honors env, tier default, autotune=0 rollback, and override on Apple9/M4 and Apple10!
    {
        const int env = md::parse_optional_bool_env("STRATA_METAL_QSA_TOPK_PART_RELEASE");
        const bool expect_on = (env >= 0) ? (env != 0) : md::metal_tier_defaults_now().qsa_topk_part_release;
        if (p::q4_metal_qsa_topk_part_release_enabled() != expect_on) {
            std::printf("[FAIL] QSA_TOPK_PART_RELEASE policy: got=%d expected=%d\n",
                        int(p::q4_metal_qsa_topk_part_release_enabled()), int(expect_on));
            ++bad;
        }
        if (env < 0) {
            md::set_metal_autotune_override_for_test(0);
            if (p::q4_metal_qsa_topk_part_release_enabled()) {
                std::printf("[FAIL] QSA_TOPK_PART_RELEASE autotune=0 rollback failed\n");
                ++bad;
            }
            md::set_metal_autotune_override_for_test(-1);
        }
        p::set_qsa_topk_part_release_for_test(1);
        if (!p::q4_metal_qsa_topk_part_release_enabled()) {
            std::printf("[FAIL] QSA_TOPK_PART_RELEASE override(1) must enable on Apple9/M4 and Apple10\n");
            ++bad;
        }
        p::set_qsa_topk_part_release_for_test(0);
        if (p::q4_metal_qsa_topk_part_release_enabled()) {
            std::printf("[FAIL] QSA_TOPK_PART_RELEASE override(0) failed\n");
            ++bad;
        }
        p::set_qsa_topk_part_release_for_test(-1);
        if (p::q4_metal_qsa_topk_part_release_enabled() != expect_on) {
            std::printf("[FAIL] QSA_TOPK_PART_RELEASE override(-1) failed\n");
            ++bad;
        }
    }

    constexpr int kRows = 64, kMaxBlocks = 128, kIdxHeads = 4, kIdxDim = 128, kIdxBlock = 4;
    auto h_q = values(size_t(kRows) * kIdxHeads * kIdxDim, 0.4f);
    std::vector<uint16_t> h_pool(size_t(kMaxBlocks) * kIdxDim);
    for (size_t i = 0; i < h_pool.size(); ++i) {
        const _Float16 h = _Float16(0.35f * std::cos(float(i) * 0.23f));
        std::memcpy(&h_pool[i], &h, 2);
    }
    Buffer d_q(h_q);
    Buffer d_pool(h_pool.size() * 2ULL);
    d_pool.put(h_pool.data(), h_pool.size() * 2ULL);
    Buffer d_sc1(size_t(kRows) * kMaxBlocks * 2ULL);
    Buffer d_sc2(size_t(kRows) * kMaxBlocks * 2ULL);

    // 2) Uncaptured release: populate qsa_mpp_store() via idx_qh_scratch=nullptr, release, verify 0 bytes, re-run!
    md::q4_qsa_mpp_reset_capture_pin_for_test();
    if (!p::q4_qsa_score_v3_u16(d_q.as(), d_pool.ptr, /*pool_f16=*/true, d_sc1.as<uint16_t>(),
                                kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                                /*pos=*/256, kRows, s, nullptr, false, /*idx_qh_scratch=*/nullptr, 0)) {
        std::printf("[FAIL] release test: score_v3_u16 (store fallback) launch failed\n");
        return bad + 1;
    }
    ck(g::stream_synchronize(s));
    const size_t bytes_populated = md::q4_qsa_mpp_store_bytes();
    if (bytes_populated == 0) {
        std::printf("[FAIL] release test: expected qsa_mpp_store_bytes() > 0 after uncaptured fallback\n");
        ++bad;
    }
    const auto sc_before_rel = d_sc1.read<uint16_t>(size_t(kRows) * kMaxBlocks);

    p::metal_qsa_topk_part_release_scratch(s);
    if (md::q4_qsa_mpp_store_bytes() != 0 || md::q4_qsa_mpp_k_store_bytes() != 0) {
        std::printf("[FAIL] release test: expected 0 bytes after release, got store=%zu k_store=%zu\n",
                    md::q4_qsa_mpp_store_bytes(), md::q4_qsa_mpp_k_store_bytes());
        ++bad;
    }

    // Re-run after release -> must re-allocate cleanly and match bit-for-bit!
    if (!p::q4_qsa_score_v3_u16(d_q.as(), d_pool.ptr, /*pool_f16=*/true, d_sc2.as<uint16_t>(),
                                kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
                                /*pos=*/256, kRows, s, nullptr, false, /*idx_qh_scratch=*/nullptr, 0)) {
        std::printf("[FAIL] release test: post-release score_v3_u16 launch failed\n");
        ++bad;
    }
    ck(g::stream_synchronize(s));
    const auto sc_after_rel = d_sc2.read<uint16_t>(size_t(kRows) * kMaxBlocks);
    if (sc_before_rel != sc_after_rel) {
        std::printf("[FAIL] release test: post-release output differs from pre-release\n");
        ++bad;
    }

    // Release again before testing graph capture pin.
    p::metal_qsa_topk_part_release_scratch(s);
    if (md::q4_qsa_mpp_store_bytes() != 0) {
        std::printf("[FAIL] release test: second release left %zu bytes\n", md::q4_qsa_mpp_store_bytes());
        ++bad;
    }

    // 3) Capture-pin safety: populate inside begin_capture/end_capture -> release_scratch MUST keep buffer pinned!
    ck(g::begin_capture(s));
    const bool cap_ok = p::q4_qsa_score_v3_u16(
        d_q.as(), d_pool.ptr, /*pool_f16=*/true, d_sc2.as<uint16_t>(),
        kMaxBlocks, kMaxBlocks, kIdxHeads, kIdxDim, kIdxBlock,
        /*pos=*/256, kRows, s, nullptr, false, /*idx_qh_scratch=*/nullptr, 0);
    g::Graph gr{};
    ck(g::end_capture(s, &gr));
    if (!cap_ok) {
        g::graph_destroy(gr);
        std::printf("[FAIL] capture-pin test: score_v3_u16 failed during capture\n");
        ++bad;
    } else {
        const size_t bytes_captured = md::q4_qsa_mpp_store_bytes();
        p::metal_qsa_topk_part_release_scratch(s);
        const size_t bytes_after_rel = md::q4_qsa_mpp_store_bytes();
        if (bytes_captured == 0 || bytes_after_rel != bytes_captured) {
            std::printf("[FAIL] capture-pin test: captured store was not kept pinned (before=%zu after=%zu)\n",
                        bytes_captured, bytes_after_rel);
            ++bad;
        }
        // Replay captured graph to prove buffer remained valid!
        g::GraphExec ex{};
        ck(g::graph_instantiate(&ex, gr));
        ck(g::memset_async(d_sc2.ptr, 0, size_t(kRows) * kMaxBlocks * 2ULL, s));
        ck(g::graph_launch(ex, s));
        ck(g::stream_synchronize(s));
        const auto sc_replayed = d_sc2.read<uint16_t>(size_t(kRows) * kMaxBlocks);
        if (sc_replayed != sc_before_rel) {
            std::printf("[FAIL] capture-pin test: captured graph replay output mismatch\n");
            ++bad;
        }
        g::graph_exec_destroy(ex);
        g::graph_destroy(gr);
    }

    std::printf("[%s] test_qsa_topk_part_release_and_capture_pin (Apple9/M4 + Apple10; %d failures)\n",
                bad == 0 ? "PASS" : "FAIL", bad);
    return bad;
}

int test_qsa_policy_and_cpu_invariants() {
    int bad = 0;
    const auto td = md::metal_tier_defaults_now();
    auto check_flag = [&](const char* env_name, bool tier_default,
                          bool (*getter)() noexcept, void (*setter)(int) noexcept) {
        const int env = md::parse_optional_bool_env(env_name);
        const bool expect_on = (env >= 0) ? (env != 0) : tier_default;
        if (getter() != expect_on) {
            std::printf("[FAIL] %s default policy: got=%d expected=%d\n", env_name, int(getter()), int(expect_on));
            ++bad;
        }
        if (env < 0) {
            md::set_metal_autotune_override_for_test(0);
            if (getter()) {
                std::printf("[FAIL] %s autotune=0 rollback\n", env_name);
                ++bad;
            }
            md::set_metal_autotune_override_for_test(-1);
        }
        setter(1);
        if (!getter()) { std::printf("[FAIL] %s override(1)\n", env_name); ++bad; }
        setter(0);
        if (getter()) { std::printf("[FAIL] %s override(0)\n", env_name); ++bad; }
        setter(-1);
        if (getter() != expect_on) { std::printf("[FAIL] %s override(-1)\n", env_name); ++bad; }
    };
    check_flag("STRATA_METAL_QSA_PREFILL_V3", td.qsa_prefill_v3,
               md::q4_qsa_prefill_v3_enabled, md::set_qsa_prefill_v3_for_test);
    check_flag("STRATA_METAL_QSA_PREFILL_V3_FAST", td.qsa_prefill_v3_fast,
               md::q4_qsa_prefill_v3_fast_enabled, md::set_qsa_prefill_v3_fast_for_test);
    check_flag("STRATA_METAL_QSA_V3_COW", td.qsa_v3_cow,
               md::q4_qsa_v3_cow_enabled, md::set_qsa_v3_cow_for_test);
    check_flag("STRATA_METAL_PACK_HEAD_COW_PAR", td.pack_head_cow_par,
               md::q4_pack_head_cow_par_enabled, md::set_pack_head_cow_par_for_test);
    check_flag("STRATA_METAL_QSA_SCORE_V3", td.qsa_score_v3,
               p::q4_metal_qsa_score_v3_enabled, p::set_qsa_score_v3_for_test);
    check_flag("STRATA_METAL_QSA_SCORE_V4", td.qsa_score_v4,
               md::qsa_score_v4_enabled, md::set_qsa_score_v4_for_test);
    check_flag("STRATA_METAL_QSA_TOPK_PART_RELEASE", td.qsa_topk_part_release,
               p::q4_metal_qsa_topk_part_release_enabled, p::set_qsa_topk_part_release_for_test);

    // Tier-matrix policy check for STRATA_METAL_QSA_TOPK_PART_RELEASE:
    // Verified Apple9 tiers (M4 <= 24 GiB, M3 8..10c 24 GiB) and Apple10 >= 64 GiB ON when autotune ON;
    // unmeasured M3-16G/M3-10c-18G/M3-Pro-14c-18G/M3-14c-24G/M3-16c-24G/M3-32G/M3-7c/M2-24G/M4-32G/M4-Pro-20c/Apple10-48G OFF;
    // AUTOTUNE=0 OFF; explicit =0/=1 wins.
    {
        const char* orig_env_raw = std::getenv("STRATA_METAL_QSA_TOPK_PART_RELEASE");
        const bool had_env = orig_env_raw != nullptr;
        const std::string orig_env = had_env ? orig_env_raw : "";
        struct PolicyRestore {
            bool had_env;
            std::string orig_env;
            ~PolicyRestore() {
                p::set_qsa_topk_part_release_for_test(-1);
                md::set_metal_autotune_override_for_test(-1);
                md::set_hw_topo_override_for_test(nullptr);
                if (had_env) setenv("STRATA_METAL_QSA_TOPK_PART_RELEASE", orig_env.c_str(), 1);
                else unsetenv("STRATA_METAL_QSA_TOPK_PART_RELEASE");
            }
        } pr{had_env, orig_env};

        constexpr uint64_t GiB = uint64_t(1) << 30;
        auto make_topo = [&](bool a10, int gen, int cores, uint64_t ram_gib) {
            md::MetalHwTopo t{};
            t.is_apple10 = a10;
            t.gpu_gen = gen;
            t.gpu_cores = cores;
            t.host_ram_bytes = ram_gib * GiB;
            return t;
        };
        unsetenv("STRATA_METAL_QSA_TOPK_PART_RELEASE");
        md::set_metal_autotune_override_for_test(1);

        const md::MetalHwTopo m4_16 = make_topo(false, 16, 10, 16);
        const md::MetalHwTopo m3_8c_24 = make_topo(false, 15, 8, 24);
        const md::MetalHwTopo m3_10c_24 = make_topo(false, 15, 10, 24);
        const md::MetalHwTopo m3_16 = make_topo(false, 15, 10, 16);
        const md::MetalHwTopo m3_10c_18 = make_topo(false, 15, 10, 18);
        const md::MetalHwTopo m3_pro_14c_18 = make_topo(false, 15, 14, 18);
        const md::MetalHwTopo m3_14c_24 = make_topo(false, 15, 14, 24);
        const md::MetalHwTopo m3_16c_24 = make_topo(false, 15, 16, 24);
        const md::MetalHwTopo m3_32 = make_topo(false, 15, 10, 32);
        const md::MetalHwTopo m3_7c_24 = make_topo(false, 15, 7, 24);
        const md::MetalHwTopo m2_24 = make_topo(false, 14, 10, 24);
        const md::MetalHwTopo m4_32 = make_topo(false, 16, 10, 32);
        const md::MetalHwTopo m4_pro = make_topo(false, 16, 20, 24);
        const md::MetalHwTopo a10_48 = make_topo(true, 17, 20, 48);
        const md::MetalHwTopo a10_64 = make_topo(true, 17, 20, 64);

        md::set_hw_topo_override_for_test(&m4_16);
        if (!p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE M4-16G default ON\n"); ++bad; }
        md::set_metal_autotune_override_for_test(0);
        if (p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE AUTOTUNE=0 rollback\n"); ++bad; }
        md::set_metal_autotune_override_for_test(1);

        for (const md::MetalHwTopo* m3_on : {&m3_8c_24, &m3_10c_24}) {
            md::set_hw_topo_override_for_test(m3_on);
            if (!p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE M3-24G default ON\n"); ++bad; }
        }
        md::set_hw_topo_override_for_test(&m3_10c_24);
        md::set_metal_autotune_override_for_test(0);
        if (p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE M3-24G AUTOTUNE=0 rollback\n"); ++bad; }
        md::set_metal_autotune_override_for_test(1);

        for (const md::MetalHwTopo* on_t : {&m3_16, &m3_10c_18, &m3_pro_14c_18, &m3_14c_24, &m3_16c_24,
                                            &m3_32, &m4_32, &m4_pro}) {
            md::set_hw_topo_override_for_test(on_t);
            if (!p::q4_metal_qsa_topk_part_release_enabled()) {
                std::printf("[FAIL] QSA_TOPK_PART_RELEASE Layer 1 Apple9 base default ON (gen=%d c=%d ram=%lluG)\n",
                            on_t->gpu_gen, on_t->gpu_cores,
                            static_cast<unsigned long long>(on_t->host_ram_bytes >> 30));
                ++bad;
            }
        }
        md::MetalHwTopo a11_24_mut = make_topo(true, 18, 12, 24);
        a11_24_mut.is_apple11 = true;
        const md::MetalHwTopo& a11_24 = a11_24_mut;
        for (const md::MetalHwTopo* off_t : {&m3_7c_24, &m2_24, &a10_48, &a11_24}) {
            md::set_hw_topo_override_for_test(off_t);
            if (p::q4_metal_qsa_topk_part_release_enabled()) {
                std::printf("[FAIL] QSA_TOPK_PART_RELEASE excluded default OFF (a10=%d gen=%d c=%d ram=%lluG)\n",
                            int(off_t->is_apple10), off_t->gpu_gen, off_t->gpu_cores,
                            static_cast<unsigned long long>(off_t->host_ram_bytes >> 30));
                ++bad;
            }
        }
        md::set_hw_topo_override_for_test(&a10_64);
        if (!p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE A10-64G default ON\n"); ++bad; }
        md::set_metal_autotune_override_for_test(0);
        if (p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE A10-64G AUTOTUNE=0 rollback\n"); ++bad; }
        md::set_metal_autotune_override_for_test(1);

        md::set_hw_topo_override_for_test(&a10_48);
        setenv("STRATA_METAL_QSA_TOPK_PART_RELEASE", "1", 1);
        if (!p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE explicit =1 on A10-48G\n"); ++bad; }
        md::set_hw_topo_override_for_test(&a10_64);
        setenv("STRATA_METAL_QSA_TOPK_PART_RELEASE", "0", 1);
        if (p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE explicit =0 on A10-64G\n"); ++bad; }
        md::set_hw_topo_override_for_test(&m4_16);
        setenv("STRATA_METAL_QSA_TOPK_PART_RELEASE", "0", 1);
        if (p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE explicit =0 on M4-16G\n"); ++bad; }
        md::set_hw_topo_override_for_test(&m3_10c_24);
        if (p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE explicit =0 on M3-24G\n"); ++bad; }
        p::set_qsa_topk_part_release_for_test(1);
        if (!p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE override(1)\n"); ++bad; }
        p::set_qsa_topk_part_release_for_test(0);
        if (p::q4_metal_qsa_topk_part_release_enabled()) { std::printf("[FAIL] QSA_TOPK_PART_RELEASE override(0)\n"); ++bad; }
    }

    if (cpu_encode_qsa_score_u16(-0.0f, false) != 1u ||
        cpu_encode_qsa_score_u16(+0.0f, false) != 1u ||
        cpu_encode_qsa_score_u16(std::numeric_limits<float>::quiet_NaN(), false) != 0u ||
        cpu_encode_qsa_score_u16(-1.0f, false) != 0u ||
        cpu_encode_qsa_score_u16(1.0f, true) != 0u ||
        cpu_encode_qsa_score_u16(INFINITY, false) != 0x7C00u) {
        std::printf("[FAIL] cpu_encode_qsa_score_u16 boundary check\n");
        ++bad;
    }
    if (md::q4_qsa_mpp_store_bytes() != 0 || md::q4_qsa_mpp_k_store_bytes() != 0) {
        std::printf("[FAIL] startup QsaMppStore must be 0 B (got store=%zu k_store=%zu)\n",
                    md::q4_qsa_mpp_store_bytes(), md::q4_qsa_mpp_k_store_bytes());
        ++bad;
    }
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        const bool prev_opt = g::metal::optimize();
        g::metal::set_optimize(true);
        if (p::q4_qsa_score_v3_u16_ready(false) || p::q4_qsa_score_v3_u16_ready(true)) {
            std::printf("[FAIL] q4_qsa_score_v3_u16_ready must stay false without Metal 4 MPP\n");
            ++bad;
        }
        g::metal::set_optimize(prev_opt);
    }
    if (bad == 0) {
        std::printf("[PASS] QSA V3/V4 policy, CPU uint16 encoder invariants, and 0-VRAM startup gate\n");
    }
    return bad;
}

}  // namespace

int main() {
    g::Stream s{};
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_qsa_policy_and_cpu_invariants();
    if (md::mm_backend() != md::MmBackend::Metal4Mpp) {
        std::printf("[SKIP] Metal 4 MPP backend unavailable (mm_backend=%s)\n", md::mm_backend_name());
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    bad += test_compile_all_kernels();
    bad += test_qsa_prefill_v3_and_fast_parity(s);
    bad += test_qsa_prefill_v3_cow_parity(s);
    bad += test_qsa_score_v3_v4_and_topk_u16_parity(s);
    bad += test_qsa_score_v3_v4_with_nvfp4_kv_parity(s);
    bad += test_qsa_topk_part_release_and_capture_pin(s);
    ck(g::stream_destroy(s));
    std::printf("\n%s (%d failures)\n", bad == 0 ? "ALL QSA PREFILL V3/V4 TESTS PASSED" : "QSA PREFILL V3/V4 TESTS FAILED",
                bad);
    return bad == 0 ? 0 : 1;
}
