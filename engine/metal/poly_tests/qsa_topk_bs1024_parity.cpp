// metal/poly_tests/qsa_topk_bs1024_parity.cpp - Policy/guard checks, exact CPU parity,
// zero-scratch verification, and Metal ICB Graph capture/replay for STRATA_METAL_QSA_TOPK_BS1024.
#include "test_utils.hpp"
#include "../src/poly/hw_topo.hpp"
#include "qwen4_kernels.hpp"
#include "strata/gpu/metal.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <numeric>
#include <vector>

namespace p = strata::poly;
namespace md = strata::poly::metal_detail;

namespace strata::poly {
void set_qsa_topk_bs1024_for_test(int mode) noexcept;
bool q4_metal_qsa_topk_bs1024_enabled() noexcept;
bool q4_qsa_topk_bs1024_try(const float* score, int score_stride, int32_t* sel_ids, int sel_cap,
                            int32_t* sel_count, int top_blocks, int idx_block, int64_t pos, int rows,
                            void* stream, const long long* at, bool per_row_at);
}  // namespace strata::poly

namespace strata::poly::metal_detail {
size_t q4_qsa_topk_dp_scratch_bytes() noexcept;
void release_qsa_topk_dp_scratch(void* stream);
}  // namespace strata::poly::metal_detail

namespace {

inline uint32_t order_key_safe_cpu(float s) {
    uint32_t b = 0;
    std::memcpy(&b, &s, sizeof(b));
    if ((b & 0x7fffffffu) > 0x7f800000u) return 0u;
    const uint32_t b0 = ((b & 0x7fffffffu) == 0u) ? 0u : b;
    return (b0 & 0x80000000u) ? ~b0 : (b0 | 0x80000000u);
}

inline uint32_t xs32(uint32_t& s) {
    s ^= s << 13;
    s ^= s >> 17;
    s ^= s << 5;
    return s;
}

inline float u01(uint32_t& s) {
    return float(xs32(s) >> 8) * (1.0f / 16777216.0f);
}

inline float rand_normal(uint32_t& s) {
    const float u1 = std::max(1e-7f, u01(s));
    const float u2 = u01(s);
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

void fill_dist(float* dst, size_t n, int dist_id, uint32_t seed) {
    uint32_t s = seed ? seed : 0x12345678u;
    if (dist_id == 0) {
        for (size_t i = 0; i < n; ++i) dst[i] = rand_normal(s) * 2.0f;
    } else if (dist_id == 1) {
        for (size_t i = 0; i < n; ++i) {
            dst[i] = (u01(s) < 0.01f) ? (10.0f + 40.0f * u01(s)) : (0.5f + 0.3f * rand_normal(s));
        }
    } else if (dist_id == 2) {
        for (size_t i = 0; i < n; ++i) dst[i] = std::round((1.0f + rand_normal(s)) * 4.0f) * 0.25f;
    } else {
        for (size_t i = 0; i < n; ++i) dst[i] = std::abs(rand_normal(s)) * 4.0f;
    }
}

const char* dist_name(int d) {
    static const char* kNames[] = {"gauss", "spiky", "tie_heavy", "pos_wide"};
    return (d >= 0 && d < 4) ? kNames[d] : "?";
}

void cpu_ref_topk(const float* scores, int score_stride, int top_blocks, int idx_block,
                  const std::vector<int64_t>& row_pos, int sel_cap,
                  std::vector<int32_t>& out_ids, std::vector<int32_t>& out_cnt) {
    const int rows = int(row_pos.size());
    out_ids.assign(size_t(rows) * size_t(sel_cap), 0);
    out_cnt.assign(size_t(rows), 0);
    std::vector<int> idx;
    for (int r = 0; r < rows; ++r) {
        const int n_kv = std::max(0, int(row_pos[size_t(r)] + 1));
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        int32_t* dst = out_ids.data() + size_t(r) * size_t(sel_cap);
        if (nv <= top_blocks) {
            const int cnt = std::max(0, std::min(n_kv, sel_cap));
            out_cnt[size_t(r)] = cnt;
            for (int i = 0; i < cnt; ++i) dst[i] = i;
            continue;
        }
        const int nv_eff = std::min(nv, score_stride);
        if (nv_eff <= top_blocks) {
            const int total_full = nv_eff * idx_block;
            const int cnt = std::max(0, std::min(total_full + n_tail, sel_cap));
            const int full_emit = std::min(total_full, cnt);
            for (int i = 0; i < full_emit; ++i) dst[i] = i;
            for (int t = 0; full_emit + t < cnt; ++t) dst[full_emit + t] = nv * idx_block + t;
            out_cnt[size_t(r)] = cnt;
            continue;
        }
        idx.resize(size_t(nv_eff));
        std::iota(idx.begin(), idx.end(), 0);
        const float* row = scores + size_t(r) * size_t(score_stride);
        auto cmp = [&](int a, int b) {
            const uint32_t ka = order_key_safe_cpu(row[a]);
            const uint32_t kb = order_key_safe_cpu(row[b]);
            if (ka != kb) return ka > kb;
            return a < b;
        };
        std::nth_element(idx.begin(), idx.begin() + top_blocks, idx.end(), cmp);
        idx.resize(size_t(top_blocks));
        std::sort(idx.begin(), idx.end());
        const int total_full = top_blocks * idx_block;
        const int cnt = std::max(0, std::min(total_full + n_tail, sel_cap));
        const int full_emit = std::min(total_full, cnt);
        for (int i = 0; i < full_emit; ++i) {
            dst[i] = idx[size_t(i / idx_block)] * idx_block + (i % idx_block);
        }
        for (int t = 0; full_emit + t < cnt; ++t) {
            dst[full_emit + t] = nv * idx_block + t;
        }
        out_cnt[size_t(r)] = cnt;
    }
}

int compare_sel(const std::vector<int32_t>& got_ids, const std::vector<int32_t>& got_cnt,
                const std::vector<int32_t>& ref_ids, const std::vector<int32_t>& ref_cnt,
                int rows, int sel_cap, const char* label) {
    int errs = 0;
    for (int r = 0; r < rows; ++r) {
        if (got_cnt[size_t(r)] != ref_cnt[size_t(r)]) {
            if (errs < 3) {
                std::printf("FAIL %s row=%d cnt got=%d ref=%d\n",
                            label, r, got_cnt[size_t(r)], ref_cnt[size_t(r)]);
            }
            ++errs;
            continue;
        }
        const int c = ref_cnt[size_t(r)];
        const int32_t* g_row = got_ids.data() + size_t(r) * size_t(sel_cap);
        const int32_t* r_row = ref_ids.data() + size_t(r) * size_t(sel_cap);
        for (int i = 0; i < c; ++i) {
            if (g_row[i] != r_row[i]) {
                if (errs < 3) {
                    std::printf("FAIL %s row=%d idx=%d got=%d ref=%d (cnt=%d)\n",
                                label, r, i, g_row[i], r_row[i], c);
                }
                ++errs;
                break;
            }
        }
    }
    return errs;
}

int test_policy() {
    int bad = 0;
    md::MetalHwTopo a9{};
    a9.is_apple10 = false;
    a9.gpu_gen = 16;
    a9.gpu_cores = 10;
    a9.host_ram_bytes = 16ULL << 30;

    md::MetalHwTopo a10{};
    a10.is_apple10 = true;
    a10.gpu_gen = 17;
    a10.gpu_cores = 64;
    a10.host_ram_bytes = 256ULL << 30;

    const bool orig_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    md::set_hw_topo_override_for_test(&a10);
    p::set_qsa_topk_bs1024_for_test(-1);
    if (p::q4_metal_qsa_topk_bs1024_enabled()) {
        std::printf("FAIL policy: default must be OFF on Apple10 when env unset\n");
        ++bad;
    }
    p::set_qsa_topk_bs1024_for_test(0);
    if (p::q4_metal_qsa_topk_bs1024_enabled()) {
        std::printf("FAIL policy: override=0 must disable\n");
        ++bad;
    }
    p::set_qsa_topk_bs1024_for_test(1);
    if (!p::q4_metal_qsa_topk_bs1024_enabled()) {
        std::printf("FAIL policy: override=1 must enable on Apple10\n");
        ++bad;
    }
    md::set_hw_topo_override_for_test(&a9);
    if (p::q4_metal_qsa_topk_bs1024_enabled()) {
        std::printf("FAIL policy: non-Apple10 must fail closed even when override=1\n");
        ++bad;
    }
    md::set_hw_topo_override_for_test(&a10);
    g::metal::set_optimize(false);
    if (p::q4_metal_qsa_topk_bs1024_enabled()) {
        std::printf("FAIL policy: optimize=false must disable\n");
        ++bad;
    }

    p::set_qsa_topk_bs1024_for_test(-1);
    md::set_hw_topo_override_for_test(nullptr);
    g::metal::set_optimize(orig_opt);
    return bad;
}

int test_guards(g::Stream s) {
    int bad = 0;
    Buffer d_sc(65537u * sizeof(float));
    Buffer d_ids(4096u * sizeof(int32_t));
    Buffer d_cnt(64u * sizeof(int32_t));
    Buffer d_at(16u * sizeof(long long));

    p::set_qsa_topk_bs1024_for_test(1);
    p::set_qsa_topk_decode_par_for_test(1);

    auto expect_false = [&](const char* label, int stride, int sel_cap, int top_b, int idx_b,
                            int rows, const long long* at, bool per_row_at) {
        if (p::q4_qsa_topk_bs1024_try(d_sc.as<float>(), stride, d_ids.as<int32_t>(), sel_cap,
                                      d_cnt.as<int32_t>(), top_b, idx_b, 0, rows, s, at, per_row_at)) {
            std::printf("FAIL guard [%s]: expected false\n", label);
            ++bad;
        }
    };

    expect_false("rows=0", 32768, 2051, 512, 4, 0, d_at.as<long long>(), true);
    expect_false("stride=4096", 4096, 2051, 512, 4, 32, d_at.as<long long>(), true);
    expect_false("stride=65537", 65537, 2051, 512, 4, 8, d_at.as<long long>(), true);
    expect_false("top_blocks=0", 32768, 2051, 0, 4, 8, d_at.as<long long>(), true);
    expect_false("top_blocks=1025", 32768, 4103, 1025, 4, 8, d_at.as<long long>(), true);
    expect_false("idx_block=0", 32768, 2051, 512, 0, 8, d_at.as<long long>(), true);
    expect_false("sel_cap_too_small", 32768, 2050, 512, 4, 8, d_at.as<long long>(), true);
    expect_false("per_row_at_null", 32768, 2051, 512, 4, 8, nullptr, true);
    expect_false("preserve_dp_fast_16", 16384, 2051, 512, 4, 16, d_at.as<long long>(), true);

    p::set_qsa_topk_decode_par_for_test(-1);
    p::set_qsa_topk_bs1024_for_test(-1);
    return bad;
}

int test_parity_and_graph(g::Stream s) {
    int bad = 0;
    const int idx_block = 4;
    const int top_blocks = 512;
    const int sel_cap = 2051;  // exact Qwen4 value (exercises unaligned rows 1/2/3)
    const int max_rows = 256;
    const int max_stride = 65536;

    std::vector<float> h_sc(size_t(max_rows) * size_t(max_stride), 0.0f);
    Buffer d_sc(h_sc.size() * sizeof(float) + 16u);  // +16 B for misaligned pointer test
    Buffer d_ids_got(size_t(max_rows) * 4099u * sizeof(int32_t));
    Buffer d_cnt_got(size_t(max_rows) * sizeof(int32_t));
    Buffer d_ids_ref(size_t(max_rows) * 4099u * sizeof(int32_t));
    Buffer d_cnt_ref(size_t(max_rows) * sizeof(int32_t));
    Buffer d_at(size_t(max_rows) * 2u * sizeof(long long));

    md::release_qsa_topk_dp_scratch(s);
    p::set_qsa_topk_decode_par_for_test(1);

    // 1. Verify BS1024=1 handles stride=65536 rows=8 without allocating dp scratch (128 KiB).
    {
        const int stride = 65536, rows = 8;
        fill_dist(h_sc.data(), size_t(rows) * size_t(stride), 0, 42u);
        d_sc.put(h_sc.data(), size_t(rows) * size_t(stride) * sizeof(float));
        std::vector<long long> h_at(size_t(rows) * 2u, 0);
        std::vector<int64_t> row_pos(size_t(rows), 0);
        for (int r = 0; r < rows; ++r) {
            row_pos[size_t(r)] = int64_t(stride - (r % 5)) * idx_block - 1 - (r % 4);
            h_at[size_t(r) * 2u] = row_pos[size_t(r)];
        }
        d_at.put(h_at.data(), h_at.size() * sizeof(long long));

        std::vector<int32_t> sentinel_ids(size_t(rows) * size_t(sel_cap), -777);
        std::vector<int32_t> sentinel_cnt(size_t(rows), -777);
        d_ids_got.put(sentinel_ids.data(), sentinel_ids.size() * sizeof(int32_t));
        d_cnt_got.put(sentinel_cnt.data(), sentinel_cnt.size() * sizeof(int32_t));

        p::set_qsa_topk_bs1024_for_test(1);
        p::q4_qsa_topk_seqs_metal(d_sc.as<float>(), stride, d_ids_got.as<int32_t>(), sel_cap,
                                  d_cnt_got.as<int32_t>(), top_blocks, idx_block, d_at.as<long long>(), rows, s);
        ck(g::stream_synchronize(s));
        if (md::q4_qsa_topk_dp_scratch_bytes() != 0u) {
            std::printf("FAIL zero_scratch: expected 0 dp scratch bytes with BS1024=1, got %zu\n",
                        md::q4_qsa_topk_dp_scratch_bytes());
            ++bad;
        }
        p::set_qsa_topk_bs1024_for_test(0);
        p::q4_qsa_topk_seqs_metal(d_sc.as<float>(), stride, d_ids_ref.as<int32_t>(), sel_cap,
                                  d_cnt_ref.as<int32_t>(), top_blocks, idx_block, d_at.as<long long>(), rows, s);
        ck(g::stream_synchronize(s));
        bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                           d_cnt_got.read<int32_t>(size_t(rows)),
                           d_ids_ref.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                           d_cnt_ref.read<int32_t>(size_t(rows)),
                           rows, sel_cap, "bs1024_vs_live_dp(65536,r8)");
    }

    // 2. Full distribution x stride x rows matrix via q4_qsa_topk_seqs_metal.
    p::set_qsa_topk_bs1024_for_test(1);
    const int strides[] = {16384, 32768, 65536};
    const int rows_list[] = {1, 8, 16, 32, 64, 128, 256};
    std::vector<int32_t> ref_ids, ref_cnt;
    for (int dist = 0; dist < 4; ++dist) {
        fill_dist(h_sc.data(), h_sc.size(), dist, 1000u + uint32_t(dist) * 97u);
        d_sc.put(h_sc.data(), h_sc.size() * sizeof(float));
        for (int stride : strides) {
            for (int rows : rows_list) {
                std::vector<long long> h_at(size_t(rows) * 2u, 0);
                std::vector<int64_t> row_pos(size_t(rows), 0);
                for (int r = 0; r < rows; ++r) {
                    const int nv_r = stride - (r % 5);
                    int64_t pv = int64_t(nv_r) * idx_block - 1 + (r % 4);
                    if (pv >= int64_t(stride) * idx_block) pv = int64_t(stride) * idx_block - 1;
                    row_pos[size_t(r)] = pv;
                    h_at[size_t(r) * 2u] = pv;
                }
                d_at.put(h_at.data(), h_at.size() * sizeof(long long));
                cpu_ref_topk(h_sc.data(), stride, top_blocks, idx_block, row_pos, sel_cap, ref_ids, ref_cnt);
                if (stride <= 16384 && rows <= 16) p::set_qsa_topk_decode_par_for_test(0);
                p::q4_qsa_topk_seqs_metal(d_sc.as<float>(), stride, d_ids_got.as<int32_t>(), sel_cap,
                                          d_cnt_got.as<int32_t>(), top_blocks, idx_block, d_at.as<long long>(), rows, s);
                if (stride <= 16384 && rows <= 16) p::set_qsa_topk_decode_par_for_test(1);
                ck(g::stream_synchronize(s));
                char lbl[96];
                std::snprintf(lbl, sizeof lbl, "seqs(%s,st=%d,r=%d)", dist_name(dist), stride, rows);
                bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                                   d_cnt_got.read<int32_t>(size_t(rows)),
                                   ref_ids, ref_cnt, rows, sel_cap, lbl);
            }
        }
    }

    // 3. top_blocks = 1024 (full bitset capacity).
    {
        const int stride = 65536, rows = 8, tb1024 = 1024, cap1024 = tb1024 * idx_block + (idx_block - 1);
        fill_dist(h_sc.data(), size_t(rows) * size_t(stride), 0, 777u);
        d_sc.put(h_sc.data(), size_t(rows) * size_t(stride) * sizeof(float));
        std::vector<long long> h_at(size_t(rows) * 2u, 0);
        std::vector<int64_t> row_pos(size_t(rows), 0);
        for (int r = 0; r < rows; ++r) {
            row_pos[size_t(r)] = int64_t(stride - (r % 3)) * idx_block - 1 - (r % 4);
            h_at[size_t(r) * 2u] = row_pos[size_t(r)];
        }
        d_at.put(h_at.data(), h_at.size() * sizeof(long long));
        cpu_ref_topk(h_sc.data(), stride, tb1024, idx_block, row_pos, cap1024, ref_ids, ref_cnt);
        p::q4_qsa_topk_seqs_metal(d_sc.as<float>(), stride, d_ids_got.as<int32_t>(), cap1024,
                                  d_cnt_got.as<int32_t>(), tb1024, idx_block, d_at.as<long long>(), rows, s);
        ck(g::stream_synchronize(s));
        bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(cap1024)),
                           d_cnt_got.read<int32_t>(size_t(rows)),
                           ref_ids, ref_cnt, rows, cap1024, "tb1024(65536,r8)");
    }

    // 4. Single-seq caller q4_qsa_topk (both at != nullptr and at == nullptr).
    for (int rows : {8, 32}) {
        const int stride = 65536;
        const int64_t base_pos = int64_t(stride - 40) * idx_block + 2;
        std::vector<int64_t> row_pos(size_t(rows), 0);
        for (int r = 0; r < rows; ++r) row_pos[size_t(r)] = base_pos + r;
        const long long at_val[2] = {base_pos, 0};
        d_at.put(at_val, sizeof(at_val));
        cpu_ref_topk(h_sc.data(), stride, top_blocks, idx_block, row_pos, sel_cap, ref_ids, ref_cnt);

        p::q4_qsa_topk(d_sc.as<float>(), stride, d_ids_got.as<int32_t>(), sel_cap,
                       d_cnt_got.as<int32_t>(), top_blocks, idx_block, 0, rows, s, d_at.as<long long>());
        ck(g::stream_synchronize(s));
        char lbl[64];
        std::snprintf(lbl, sizeof lbl, "single_at(r=%d)", rows);
        bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                           d_cnt_got.read<int32_t>(size_t(rows)), ref_ids, ref_cnt, rows, sel_cap, lbl);

        p::q4_qsa_topk(d_sc.as<float>(), stride, d_ids_got.as<int32_t>(), sel_cap,
                       d_cnt_got.as<int32_t>(), top_blocks, idx_block, base_pos, rows, s, nullptr);
        ck(g::stream_synchronize(s));
        std::snprintf(lbl, sizeof lbl, "single_null_at(r=%d)", rows);
        bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                           d_cnt_got.read<int32_t>(size_t(rows)), ref_ids, ref_cnt, rows, sel_cap, lbl);
    }

    // 5. Edge cases (len=0, nv=0/511/512/513, all-0/1.5/-inf/NaN, mixed specials, bkt_cnt>2048,
    //    unaligned4 stride=16385, unaligned score ptr +4 B, nv>stride clamp).
    auto run_edge = [&](const char* label, int stride, int rows, size_t byte_off, int kind) {
        const size_t total = size_t(rows) * size_t(stride);
        std::vector<float> e_sc(total, 0.0f);
        std::vector<int64_t> row_pos(size_t(rows), 0);
        std::vector<long long> h_at(size_t(rows) * 2u, 0);
        uint32_t seed = 0xBEEFu + uint32_t(kind) * 31u;
        for (int r = 0; r < rows; ++r) {
            row_pos[size_t(r)] = int64_t(stride - (r % 3)) * idx_block - 1 - (r % 4);
        }
        if (kind == 0) {
            fill_dist(e_sc.data(), total, 0, seed);
            row_pos[0] = -1;
            row_pos[1] = 1;
            row_pos[2] = int64_t(511) * 4 + 2;
            row_pos[3] = int64_t(512) * 4 - 1;
            row_pos[4] = int64_t(512) * 4 + 2;
            row_pos[5] = int64_t(513) * 4 + 3;
            row_pos[6] = int64_t(stride) * 4 - 1;
            row_pos[7] = int64_t(stride) * 4 - 4;
        } else if (kind == 1) {
            std::fill(e_sc.begin(), e_sc.end(), 0.0f);
        } else if (kind == 2) {
            std::fill(e_sc.begin(), e_sc.end(), 1.5f);
        } else if (kind == 3) {
            std::fill(e_sc.begin(), e_sc.end(), -std::numeric_limits<float>::infinity());
        } else if (kind == 4) {
            std::fill(e_sc.begin(), e_sc.end(), std::numeric_limits<float>::quiet_NaN());
        } else if (kind == 5) {
            for (size_t i = 0; i < total; ++i) {
                const uint32_t m = xs32(seed) % 10u;
                if (m == 0) e_sc[i] = std::numeric_limits<float>::quiet_NaN();
                else if (m == 1) e_sc[i] = -std::numeric_limits<float>::infinity();
                else if (m == 2) e_sc[i] = std::numeric_limits<float>::infinity();
                else if (m == 3) e_sc[i] = -0.0f;
                else if (m == 4) e_sc[i] = +0.0f;
                else if (m == 5) e_sc[i] = 5000.0f;
                else e_sc[i] = rand_normal(seed) * 2.0f;
            }
        } else if (kind == 6) {
            for (size_t i = 0; i < total; ++i) e_sc[i] = 1.0f + float(xs32(seed) & 0x3FFFu) * 1e-6f;
        } else if (kind == 7) {
            fill_dist(e_sc.data(), total, 0, seed);
            for (int r = 0; r < rows; ++r) row_pos[size_t(r)] = int64_t(stride - 2) * idx_block - 1;
        } else if (kind == 8) {
            fill_dist(e_sc.data(), total, 0, seed);
            for (int r = 0; r < rows; ++r) row_pos[size_t(r)] = int64_t(stride + 10) * idx_block + 1;
        }
        for (int r = 0; r < rows; ++r) h_at[size_t(r) * 2u] = row_pos[size_t(r)];
        uint8_t* dst_b = static_cast<uint8_t*>(d_sc.ptr) + byte_off;
        ck(g::memcpy_sync(dst_b, e_sc.data(), total * sizeof(float), g::kHostToDevice));
        d_at.put(h_at.data(), h_at.size() * sizeof(long long));

        cpu_ref_topk(e_sc.data(), stride, top_blocks, idx_block, row_pos, sel_cap, ref_ids, ref_cnt);
        // Set decode_par=0 for stride=16384/16385 rows=8 so bs1024 itself executes every edge case.
        p::set_qsa_topk_decode_par_for_test(0);
        p::q4_qsa_topk_seqs_metal(reinterpret_cast<const float*>(dst_b), stride,
                                  d_ids_got.as<int32_t>(), sel_cap, d_cnt_got.as<int32_t>(),
                                  top_blocks, idx_block, d_at.as<long long>(), rows, s);
        p::set_qsa_topk_decode_par_for_test(1);
        ck(g::stream_synchronize(s));
        bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                           d_cnt_got.read<int32_t>(size_t(rows)),
                           ref_ids, ref_cnt, rows, sel_cap, label);
    };

    run_edge("edge_len0_nv_bounds", 16384, 8, 0, 0);
    run_edge("edge_all_zero",       16384, 8, 0, 1);
    run_edge("edge_all_1p5",        16384, 8, 0, 2);
    run_edge("edge_all_neginf",     16384, 8, 0, 3);
    run_edge("edge_all_nan",        16384, 8, 0, 4);
    run_edge("edge_mixed_specials", 16384, 8, 0, 5);
    run_edge("edge_bkt_gt_2048",    16384, 8, 0, 6);
    run_edge("edge_stride_16385",   16385, 8, 0, 7);
    run_edge("edge_ptr_plus4",      16388, 8, 4, 7);
    run_edge("edge_nv_gt_stride",   16384, 4, 0, 8);

    // 6. stride > 65536 fallback parity (BS1024 returns false -> live dp/large_2pass handles cleanly).
    {
        const int stride = 65540, rows = 4;
        std::vector<float> big_sc(size_t(rows) * size_t(stride));
        fill_dist(big_sc.data(), big_sc.size(), 0, 2026u);
        Buffer d_big(big_sc);
        std::vector<int64_t> row_pos(size_t(rows), 0);
        std::vector<long long> h_at(size_t(rows) * 2u, 0);
        for (int r = 0; r < rows; ++r) {
            row_pos[size_t(r)] = int64_t(stride - 1 - r) * idx_block + (r % 4);
            if (row_pos[size_t(r)] >= int64_t(stride) * idx_block) row_pos[size_t(r)] = int64_t(stride) * idx_block - 1;
            h_at[size_t(r) * 2u] = row_pos[size_t(r)];
        }
        d_at.put(h_at.data(), h_at.size() * sizeof(long long));
        cpu_ref_topk(big_sc.data(), stride, top_blocks, idx_block, row_pos, sel_cap, ref_ids, ref_cnt);
        p::q4_qsa_topk_seqs_metal(d_big.as<float>(), stride, d_ids_got.as<int32_t>(), sel_cap,
                                  d_cnt_got.as<int32_t>(), top_blocks, idx_block, d_at.as<long long>(), rows, s);
        ck(g::stream_synchronize(s));
        bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                           d_cnt_got.read<int32_t>(size_t(rows)),
                           ref_ids, ref_cnt, rows, sel_cap, "fallback_stride_65540");
    }

    // 7. Metal ICB Graph capture + 2x replay (0 B dp scratch, no prewarm needed).
    {
        md::release_qsa_topk_dp_scratch(s);
        const int stride = 65536, rows = 8;
        std::vector<float> s1(size_t(rows) * size_t(stride)), s2(size_t(rows) * size_t(stride));
        fill_dist(s1.data(), s1.size(), 0, 3001u);
        fill_dist(s2.data(), s2.size(), 1, 3002u);
        d_sc.put(s1.data(), s1.size() * sizeof(float));

        g::Graph graph = nullptr;
        g::GraphExec exec = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_topk_seqs_metal(d_sc.as<float>(), stride, d_ids_got.as<int32_t>(), sel_cap,
                                  d_cnt_got.as<int32_t>(), top_blocks, idx_block, d_at.as<long long>(), rows, s);
        ck(g::end_capture(s, &graph));
        ck(g::graph_instantiate(&exec, graph));
        ck(g::graph_destroy(graph));

        const int64_t pos_set[2] = {
            int64_t(stride - 10) * idx_block + 1,
            int64_t(top_blocks - 3) * idx_block + 2,
        };
        for (int it = 0; it < 2; ++it) {
            const auto& cur = (it == 0) ? s1 : s2;
            d_sc.put(cur.data(), cur.size() * sizeof(float));
            std::vector<int64_t> row_pos(size_t(rows), pos_set[it]);
            std::vector<long long> h_at(size_t(rows) * 2u, 0);
            for (int r = 0; r < rows; ++r) h_at[size_t(r) * 2u] = row_pos[size_t(r)];
            d_at.put(h_at.data(), h_at.size() * sizeof(long long));
            ck(g::graph_launch(exec, s));
            ck(g::stream_synchronize(s));
            cpu_ref_topk(cur.data(), stride, top_blocks, idx_block, row_pos, sel_cap, ref_ids, ref_cnt);
            char lbl[64];
            std::snprintf(lbl, sizeof lbl, "graph_replay(it=%d)", it);
            bad += compare_sel(d_ids_got.read<int32_t>(size_t(rows) * size_t(sel_cap)),
                               d_cnt_got.read<int32_t>(size_t(rows)),
                               ref_ids, ref_cnt, rows, sel_cap, lbl);
        }
        ck(g::graph_exec_destroy(exec));
        if (md::q4_qsa_topk_dp_scratch_bytes() != 0u) {
            std::printf("FAIL graph_zero_scratch: dp scratch=%zu\n", md::q4_qsa_topk_dp_scratch_bytes());
            ++bad;
        }
    }

    p::set_qsa_topk_decode_par_for_test(-1);
    p::set_qsa_topk_bs1024_for_test(-1);
    return bad;
}

}  // namespace

int main() {
    g::set_device(0);
    g::Stream s = nullptr;
    ck(g::stream_create(&s));

    int bad = 0;
    bad += test_policy();
    if (!md::hw_topo().is_apple10) {
        std::printf("poly_qsa_topk_bs1024_parity: non-Apple10 GPU; policy=%s, GPU cases SKIP\n",
                    bad == 0 ? "PASS" : "FAIL");
        ck(g::stream_destroy(s));
        return bad ? 1 : 0;
    }
    bad += test_guards(s);
    bad += test_parity_and_graph(s);

    ck(g::stream_destroy(s));
    std::printf("poly_qsa_topk_bs1024_parity: %s (%d failures)\n", bad == 0 ? "ALL PASS" : "FAIL", bad);
    return bad ? 1 : 0;
}
