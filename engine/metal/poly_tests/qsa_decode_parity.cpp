// metal/poly_tests/qsa_decode_parity.cpp - Comprehensive parity, edge-case, Metal Graph/ICB,
// and fail-fast env test suite for Wave 4 Track 1 QSA Decode accelerators.
#include "qsa_decode.hpp"
#include "qwen4_kernels.hpp"
#include "../src/poly/hw_topo.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "test_utils.hpp"
#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace p = strata::poly;

namespace {

struct EnvGuard {
    struct Saved {
        std::string name;
        bool had = false;
        std::string val;
    };
    std::vector<Saved> saved;

    explicit EnvGuard(std::initializer_list<const char*> names) {
        for (const char* n : names) {
            const char* v = std::getenv(n);
            saved.push_back({n, v != nullptr, v ? std::string(v) : std::string()});
        }
    }
    ~EnvGuard() {
        for (const auto& s : saved) {
            if (s.had) setenv(s.name.c_str(), s.val.c_str(), 1);
            else unsetenv(s.name.c_str());
        }
    }
};

std::vector<float> make_rand_vec(size_t n, uint32_t seed, float scale) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(-scale, scale);
    std::vector<float> v(n);
    for (size_t i = 0; i < n; ++i) v[i] = dist(rng);
    return v;
}

int test_env_validation_and_default_off(g::Stream s) {
    int bad = 0;
    const char* kVars[] = {
        "STRATA_METAL_QSA_DECODE_FAST",
        "STRATA_METAL_QSA_TOPK_FAST",
        "STRATA_METAL_QSA_SCORE_FAST",
        "STRATA_METAL_QSA_ATTEND_FAST",
    };

    // 1) Default OFF check before any override or fast-path invocation:
    //    when env is unset, zero scratch must be allocated on calls.
    {
        EnvGuard eg({kVars[0], kVars[1], kVars[2], kVars[3]});
        for (const char* v : kVars) unsetenv(v);
        p::set_qsa_decode_override_for_test(-1, -1, -1);

        // If the test binary was launched without these env vars, default must be OFF.
        const bool all_off = !p::qsa_topk_fast_enabled() && !p::qsa_score_fast_enabled() && !p::qsa_attend_fast_enabled();
        if (!all_off) {
            std::printf("FAIL: default env not OFF\n");
            ++bad;
        }

        const int stride = 4096, top_blocks = 512, idx_block = 4, sel_cap = top_blocks * idx_block + idx_block;
        auto sc = make_rand_vec(size_t(stride), 11u, 1.0f);
        Buffer dsc(sc), dsel(size_t(sel_cap) * 4), dcnt(4);
        // Warm up baseline qwen4 library once, then check allocated bytes don't grow.
        p::q4_qsa_topk(dsc.as(), stride, dsel.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                       top_blocks, idx_block, int64_t(stride) * idx_block - 1, 1, s);
        ck(g::stream_synchronize(s));
        const size_t bytes_before = g::metal::current_allocated_bytes();
        p::q4_qsa_topk(dsc.as(), stride, dsel.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                       top_blocks, idx_block, int64_t(stride) * idx_block - 1, 1, s);
        ck(g::stream_synchronize(s));
        const size_t bytes_after = g::metal::current_allocated_bytes();
        if (bytes_after != bytes_before) {
            std::printf("FAIL: default-OFF path allocated %zu extra bytes\n", bytes_after - bytes_before);
            ++bad;
        }
    }

    // 2) Valid & invalid env combinations via qsa_decode_validate_env().
    {
        EnvGuard eg({kVars[0], kVars[1], kVars[2], kVars[3]});
        const char* valid_vals[] = {"0", "1", "off", "on", "false", "true", "no", "yes", "OFF", "True", "YES", ""};
        for (const char* var : kVars) {
            for (const char* v : kVars) unsetenv(v);
            for (const char* ok : valid_vals) {
                setenv(var, ok, 1);
                try {
                    p::qsa_decode_validate_env();
                } catch (const std::exception& e) {
                    std::printf("FAIL: valid %s=%s rejected: %s\n", var, ok, e.what());
                    ++bad;
                }
            }
            const char* invalid_vals[] = {"2", "-1", "bogus", "true1", "enable", "y", "n"};
            for (const char* inv : invalid_vals) {
                setenv(var, inv, 1);
                bool threw = false;
                try {
                    p::qsa_decode_validate_env();
                } catch (const std::runtime_error&) {
                    threw = true;
                }
                if (!threw) {
                    std::printf("FAIL: invalid %s=%s did not throw\n", var, inv);
                    ++bad;
                }
            }
        }
    }

    // 3) Compile and validate all qsa_decode.metal pipelines explicitly.
    if (!p::qsa_decode_pipelines_ready()) {
        std::printf("FAIL: qsa_decode.metal pipelines failed to compile or max_threads < 256\n");
        ++bad;
    }

    p::set_qsa_decode_override_for_test(-1, -1, -1);
    std::printf("[env/default-off] checks: %d failures\n", bad);
    return bad;
}

int verify_topk_pair(const char* name, const std::vector<float>& scores, int score_stride,
                     int rows, int top_blocks, int idx_block, int64_t pos, g::Stream s,
                     bool expect_fast_4_dispatches = true) {
    const int sel_cap = top_blocks * idx_block + idx_block + 4;
    Buffer dsc(scores);
    Buffer dsel_ref(size_t(rows) * size_t(sel_cap) * 4), dcnt_ref(size_t(rows) * 4);
    Buffer dsel_fast(size_t(rows) * size_t(sel_cap) * 4), dcnt_fast(size_t(rows) * 4);

    // Poison outputs to verify exact writes and no out-of-range corruption.
    std::vector<int32_t> poison_sel(size_t(rows) * size_t(sel_cap), -777777);
    std::vector<int32_t> poison_cnt(size_t(rows), -999);
    dsel_ref.put(poison_sel.data(), poison_sel.size() * 4);
    dcnt_ref.put(poison_cnt.data(), poison_cnt.size() * 4);
    dsel_fast.put(poison_sel.data(), poison_sel.size() * 4);
    dcnt_fast.put(poison_cnt.data(), poison_cnt.size() * 4);

    p::set_qsa_decode_override_for_test(0, 0, 0);
    p::q4_qsa_topk(dsc.as(), score_stride, dsel_ref.as<int32_t>(), sel_cap, dcnt_ref.as<int32_t>(),
                   top_blocks, idx_block, pos, rows, s, nullptr);
    ck(g::stream_synchronize(s));

    p::set_qsa_decode_override_for_test(1, 0, 0);
    const uint64_t d0 = g::metal::stats().dispatches;
    p::q4_qsa_topk(dsc.as(), score_stride, dsel_fast.as<int32_t>(), sel_cap, dcnt_fast.as<int32_t>(),
                   top_blocks, idx_block, pos, rows, s, nullptr);
    const uint64_t d1 = g::metal::stats().dispatches;
    ck(g::stream_synchronize(s));

    int bad = 0;
    if (expect_fast_4_dispatches && (d1 - d0) != 4) {
        std::printf("FAIL [topk %s]: expected 4 fast dispatches, got %llu\n",
                    name, (unsigned long long)(d1 - d0));
        ++bad;
    }

    auto ref_cnt = dcnt_ref.read<int32_t>(size_t(rows));
    auto fast_cnt = dcnt_fast.read<int32_t>(size_t(rows));
    auto ref_ids = dsel_ref.read<int32_t>(size_t(rows) * size_t(sel_cap));
    auto fast_ids = dsel_fast.read<int32_t>(size_t(rows) * size_t(sel_cap));

    for (int qi = 0; qi < rows; ++qi) {
        const int n_kv = int(pos + int64_t(qi) + 1);
        const int nv = n_kv / idx_block;
        const int n_tail = n_kv - nv * idx_block;
        const int expect_cnt = (nv <= top_blocks) ? n_kv : (top_blocks * idx_block + n_tail);
        if (fast_cnt[qi] != expect_cnt || ref_cnt[qi] != expect_cnt) {
            std::printf("FAIL [topk %s] row %d: cnt fast=%d ref=%d expect=%d\n",
                        name, qi, fast_cnt[qi], ref_cnt[qi], expect_cnt);
            ++bad;
        }
        // Bit-exact comparison against baseline kernel (for n_tail <= 256, baseline handles all tail;
        // for n_tail > 256, verify directly against exact tail indices too).
        const int cmp_n = (n_tail <= 256) ? expect_cnt : (nv <= top_blocks ? n_kv : top_blocks * idx_block);
        for (int j = 0; j < cmp_n; ++j) {
            const size_t idx = size_t(qi) * size_t(sel_cap) + size_t(j);
            if (fast_ids[idx] != ref_ids[idx]) {
                if (bad < 5) {
                    std::printf("FAIL [topk %s] row %d pos %d: fast=%d ref=%d\n",
                                name, qi, j, fast_ids[idx], ref_ids[idx]);
                }
                ++bad;
            }
        }
        if (nv > top_blocks && n_tail > 256) {
            for (int t = 0; t < n_tail; ++t) {
                const size_t idx = size_t(qi) * size_t(sel_cap) + size_t(top_blocks * idx_block + t);
                if (fast_ids[idx] != nv * idx_block + t) ++bad;
            }
        }
        // Sentinel beyond expect_cnt must stay untouched.
        for (int j = expect_cnt; j < sel_cap; ++j) {
            if (fast_ids[size_t(qi) * size_t(sel_cap) + size_t(j)] != -777777) ++bad;
        }
    }
    std::printf("[Sub-1 topk] %-30s: %d bit diffs\n", name, bad);
    return bad;
}

int test_sub1_topk(g::Stream s) {
    p::set_qsa_topk_small_for_test(0);
    int bad = 0;
    uint32_t seed = 4000u;

    // 1) Trivial nv <= top_blocks (nv = 100, stride = 4096, rows = 4, idx_block = 4, n_tail > 0)
    {
        const int stride = 4096, rows = 4;
        auto sc = make_rand_vec(size_t(rows) * size_t(stride), seed++, 5.0f);
        bad += verify_topk_pair("nv100_trivial_r4", sc, stride, rows, 512, 4, 100 * 4 + 1, s);
    }

    // 2) Core sizes: nv = 4096, 16384, 65536, 131072 across rows = 1, 4, 8 and idx_block = 1, 4, 16
    {
        auto sc = make_rand_vec(size_t(8) * 4096u, seed++, 2.0f);
        bad += verify_topk_pair("nv4096_r8_tb512_ib4_tail3", sc, 4096, 8, 512, 4, 4095 * 4 + 2, s);
    }
    {
        auto sc = make_rand_vec(size_t(4) * 16384u, seed++, 10.0f);
        bad += verify_topk_pair("nv16384_r4_tb333_ib1_tail0", sc, 16384, 4, 333, 1, 16380, s);
    }
    {
        auto sc = make_rand_vec(size_t(1) * 65536u, seed++, 3.0f);
        bad += verify_topk_pair("nv65536_r1_tb512_ib4_tail2", sc, 65536, 1, 512, 4, 65535 * 4 + 1, s);
    }
    {
        auto sc = make_rand_vec(size_t(1) * 65536u, seed++, 3.0f);
        bad += verify_topk_pair("nv65536_r1_tb2048_ib4_tail3", sc, 65536, 1, 2048, 4, 65535 * 4 + 2, s);
    }
    {
        auto sc = make_rand_vec(size_t(4) * 65536u, seed++, 1.0f);
        bad += verify_topk_pair("nv65536_r4_tb512_ib16_tail11", sc, 65536, 4, 512, 16, 65530 * 16 + 10, s);
    }
    {
        auto sc = make_rand_vec(size_t(1) * 131072u, seed++, 2.5f);
        bad += verify_topk_pair("nv131072_r1_tb1024_ib4_tail1", sc, 131072, 1, 1024, 4, 131071 * 4, s);
    }
    {
        // top_blocks == 1 edge case + large n_tail > 256 (idx_block = 300, n_tail = 275)
        auto sc = make_rand_vec(size_t(2) * 4096u, seed++, 1.0f);
        bad += verify_topk_pair("nv4096_r2_tb1_ib300_tail275", sc, 4096, 2, 1, 300, 4090LL * 300 + 274, s);
    }

    // 3) Mixed rows crossing nv <= top_blocks and nv > top_blocks in the same launch
    {
        const int stride = 4096, rows = 8, top_blocks = 512, idx_block = 4;
        auto sc = make_rand_vec(size_t(rows) * size_t(stride), seed++, 4.0f);
        // pos = 512 * 4 - 2 = 2046 => qi=0..4 have nv <= 512, qi=5..7 have nv == 513 > 512!
        bad += verify_topk_pair("mixed_rows_nv512_513", sc, stride, rows, top_blocks, idx_block, 2046, s);
    }

    // 4) Exact tie-breaking right at threshold + narrow exponent bucket (mode == 1, eq_budget < eq_total)
    {
        const int stride = 16384, rows = 4, top_blocks = 512, idx_block = 4;
        std::mt19937 rng(seed++);
        std::vector<float> sc(size_t(rows) * size_t(stride), 1.0f);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < stride; ++b) {
                // Cluster 4000 items near 2.0f with deliberate ties of 300 exact copies at 2.001f.
                if (b % 4 == 0) {
                    sc[size_t(r) * stride + b] = 2.0f + float((b * 13 + r) % 7) * 0.0005f;
                } else {
                    sc[size_t(r) * stride + b] = 0.5f + float(rng() & 1023u) * 1e-4f;
                }
            }
            // Inject explicit NaNs, -0.0f, +0.0f, -inf, +inf
            sc[size_t(r) * stride + 0] = std::numeric_limits<float>::quiet_NaN();
            sc[size_t(r) * stride + 1] = -INFINITY;
            sc[size_t(r) * stride + 2] = +INFINITY;
            sc[size_t(r) * stride + 3] = -0.0f;
            sc[size_t(r) * stride + 4] = +0.0f;
            sc[size_t(r) * stride + 777] = std::numeric_limits<float>::quiet_NaN();
        }
        bad += verify_topk_pair("ties_nan_inf_negzero_mode1", sc, stride, rows, top_blocks, idx_block,
                                int64_t(stride) * idx_block - rows, s);
    }

    // 5) Adversarial overflow (mode == 2, eq12_cnt > 8192):
    //    a) All-equal 0.0f at nv = 65536
    {
        std::vector<float> sc(size_t(2) * 65536u, 0.0f);
        bad += verify_topk_pair("adv_all_zero_65536_mode2", sc, 65536, 2, 512, 4, 65535 * 4 + 2, s);
    }
    //    b) All-NaN and all--Inf at nv = 16384
    {
        std::vector<float> sc(size_t(2) * 16384u, std::numeric_limits<float>::quiet_NaN());
        for (int b = 0; b < 16384; ++b) sc[16384u + size_t(b)] = -INFINITY;
        bad += verify_topk_pair("adv_all_nan_neginf_mode2", sc, 16384, 2, 512, 4, 16380 * 4 + 1, s);
    }
    //    c) Partial above12 (300 high) + 16000 tied 0.0f with top_blocks = 512 (mode == 2 with above12 > 0)
    {
        std::vector<float> sc(16384u, 0.0f);
        for (int i = 0; i < 300; ++i) sc[size_t((i * 53 + 7) % 16384)] = 10.0f + float(i) * 0.01f;
        bad += verify_topk_pair("adv_partial_high_tied0_mode2", sc, 16384, 1, 512, 4, 16383 * 4 + 3, s);
    }

    // 6) Metal Graph / ICB capture with at != nullptr replayed across mode 0 -> 1 -> mixed -> 2 -> 1
    {
        const int stride = 65536, rows = 4, top_blocks = 512, idx_block = 4;
        const int sel_cap = top_blocks * idx_block + idx_block;
        auto sc_rand = make_rand_vec(size_t(rows) * size_t(stride), seed++, 3.0f);
        std::vector<float> sc_zero(size_t(rows) * size_t(stride), 0.0f);

        Buffer dsc(sc_rand);
        Buffer dsel_ref(size_t(rows) * size_t(sel_cap) * 4), dcnt_ref(size_t(rows) * 4);
        Buffer dsel_grp(size_t(rows) * size_t(sel_cap) * 4), dcnt_grp(size_t(rows) * 4);
        Buffer dat(8);

        int64_t init_pos = 400;
        dat.put(&init_pos, 8);

        p::set_qsa_decode_override_for_test(1, 0, 0);
        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_topk(dsc.as(), stride, dsel_grp.as<int32_t>(), sel_cap, dcnt_grp.as<int32_t>(),
                       top_blocks, idx_block, 0, rows, s, dat.as<long long>());
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));

        struct ReplayStep {
            const char* label;
            int64_t pos;
            bool all_zero;
        };
        const ReplayStep steps[] = {
            {"mode0_nv100",    400,           false},
            {"mode1_nv65535",  65534 * 4 + 2, false},
            {"mixed_nv512",    2046,          false},
            {"mode2_allzero",  32768 * 4 + 1, true},
            {"mode1_again",    65535 * 4 - 4, false},
        };
        int grp_bad = 0;
        for (const auto& st : steps) {
            dsc.put(st.all_zero ? sc_zero.data() : sc_rand.data(), sc_rand.size() * 4);
            dat.put(&st.pos, 8);

            // Replay captured fast graph
            ck(g::graph_launch(gx, s));
            // Reference single-TG kernel with the same at pointer
            p::set_qsa_decode_override_for_test(0, 0, 0);
            p::q4_qsa_topk(dsc.as(), stride, dsel_ref.as<int32_t>(), sel_cap, dcnt_ref.as<int32_t>(),
                           top_blocks, idx_block, 0, rows, s, dat.as<long long>());
            p::set_qsa_decode_override_for_test(1, 0, 0);
            ck(g::stream_synchronize(s));

            auto rc = dcnt_ref.read<int32_t>(size_t(rows));
            auto gc = dcnt_grp.read<int32_t>(size_t(rows));
            auto ri = dsel_ref.read<int32_t>(size_t(rows) * size_t(sel_cap));
            auto gi = dsel_grp.read<int32_t>(size_t(rows) * size_t(sel_cap));
            for (int qi = 0; qi < rows; ++qi) {
                if (gc[qi] != rc[qi]) ++grp_bad;
                for (int j = 0; j < rc[qi]; ++j) {
                    if (gi[size_t(qi) * sel_cap + j] != ri[size_t(qi) * sel_cap + j]) ++grp_bad;
                }
            }
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
        std::printf("[Sub-1 topk] %-30s: %d bit diffs\n", "graph_icb_at_5_replays", grp_bad);
        bad += grp_bad;
    }

    // 7) >2 streams fallback: 3rd distinct stream cleanly falls back to single-TG kernel with 0 bit diffs.
    {
        g::Stream s1 = nullptr, s2 = nullptr;
        ck(g::stream_create(&s1));
        ck(g::stream_create(&s2));
        auto sc = make_rand_vec(4096u, seed++, 2.0f);
        // s already holds slot 0; s1 acquires slot 1; s2 exceeds max 2 slots and falls back cleanly.
        bad += verify_topk_pair("stream_slot1", sc, 4096, 1, 512, 4, 4095 * 4, s1, true);
        bad += verify_topk_pair("stream_slot2_fallback", sc, 4096, 1, 512, 4, 4095 * 4, s2, false);
        ck(g::stream_destroy(s1));
        ck(g::stream_destroy(s2));
    }

    // 8) sel_cap tail guard: sel_cap == top_blocks * idx_block with n_tail > 0 (or at != nullptr)
    //    must cleanly return false with 0 dispatches and zero OOB writes; exact-fit capacities succeed.
    {
        int cap_bad = 0;
        const int stride = 4096, top_blocks = 512, idx_block = 4;
        const int tight_cap = top_blocks * idx_block;            // 2048 (no tail room)
        const int max_tail_cap = tight_cap + (idx_block - 1);    // 2051 (fits worst-case tail)
        const int guard_elems = 16;
        const int rows_max = 2;

        auto sc = make_rand_vec(size_t(rows_max) * size_t(stride), seed++, 2.0f);
        Buffer dsc(sc);
        Buffer dsel(size_t(rows_max * max_tail_cap + guard_elems) * 4);
        Buffer dcnt(size_t(rows_max) * 4);
        Buffer dat(8);
        const int64_t at_pos_even = int64_t(4095) * idx_block - 1;  // n_kv = 4095*4 (n_tail=0)
        dat.put(&at_pos_even, 8);

        auto poison_and_call = [&](int rows, int sel_cap, int64_t pos, const long long* at_ptr,
                                   bool expect_ok, const char* tag) {
            const size_t total_sel = size_t(rows) * size_t(sel_cap) + size_t(guard_elems);
            std::vector<int32_t> psel(total_sel, -777777);
            std::vector<int32_t> pcnt(size_t(rows), -999);
            dsel.put(psel.data(), psel.size() * 4);
            dcnt.put(pcnt.data(), pcnt.size() * 4);

            p::set_qsa_decode_override_for_test(1, 0, 0);
            const uint64_t d0 = g::metal::stats().dispatches;
            const bool ok = p::q4_qsa_topk_fast_try(dsc.as(), stride, dsel.as<int32_t>(), sel_cap,
                                                    dcnt.as<int32_t>(), top_blocks, idx_block,
                                                    pos, rows, s, at_ptr);
            const uint64_t d1 = g::metal::stats().dispatches;
            ck(g::stream_synchronize(s));

            if (ok != expect_ok) {
                std::printf("FAIL [topk sel_cap %s]: ok=%d want=%d\n", tag, int(ok), int(expect_ok));
                ++cap_bad;
            }
            const uint64_t want_d = expect_ok ? 4u : 0u;
            if ((d1 - d0) != want_d) {
                std::printf("FAIL [topk sel_cap %s]: dispatches=%llu want=%llu\n",
                            tag, (unsigned long long)(d1 - d0), (unsigned long long)want_d);
                ++cap_bad;
            }

            auto got_sel = dsel.read<int32_t>(total_sel);
            auto got_cnt = dcnt.read<int32_t>(size_t(rows));
            if (!expect_ok) {
                for (size_t i = 0; i < total_sel; ++i) {
                    if (got_sel[i] != -777777) { ++cap_bad; break; }
                }
                for (int qi = 0; qi < rows; ++qi) {
                    if (got_cnt[qi] != -999) { ++cap_bad; break; }
                }
            } else {
                for (size_t i = size_t(rows) * size_t(sel_cap); i < total_sel; ++i) {
                    if (got_sel[i] != -777777) { ++cap_bad; break; }
                }
                for (int qi = 0; qi < rows; ++qi) {
                    if (got_cnt[qi] <= 0 || got_cnt[qi] > sel_cap) { ++cap_bad; break; }
                }
            }
        };

        // 1) at==nullptr, nv>top_blocks, n_tail=2 > 0, sel_cap == top_blocks * idx_block -> fallback (no OOB)
        poison_and_call(1, tight_cap, int64_t(4095) * idx_block + 1, nullptr, false, "null_gt_tail2_tight");
        // 2) at==nullptr, nv==top_blocks, n_tail=1 > 0, sel_cap == top_blocks * idx_block -> fallback (no OOB)
        poison_and_call(1, tight_cap, int64_t(top_blocks) * idx_block, nullptr, false, "null_eq_tail1_tight");
        // 3) at==nullptr, rows=2 where qi=0 has n_tail=0 but qi=1 has n_tail=1 -> fallback (no OOB)
        poison_and_call(2, tight_cap, int64_t(4095) * idx_block - 1, nullptr, false, "null_r2_row1_tail1_tight");
        // 4) at!=nullptr with sel_cap == top_blocks * idx_block (even if *at has n_tail=0) -> fallback
        poison_and_call(1, tight_cap, 0, dat.as<long long>(), false, "at_tight_fallback");
        // 5) at==nullptr with n_tail=0 and exact sel_cap == top_blocks * idx_block -> succeeds cleanly
        poison_and_call(1, tight_cap, int64_t(4095) * idx_block - 1, nullptr, true, "null_tail0_exact_ok");
        // 6) at!=nullptr with sel_cap == top_blocks * idx_block + (idx_block - 1) -> succeeds cleanly
        const int64_t at_pos_max_tail = int64_t(4095) * idx_block + (idx_block - 2);  // n_tail = idx_block - 1
        dat.put(&at_pos_max_tail, 8);
        poison_and_call(1, max_tail_cap, 0, dat.as<long long>(), true, "at_max_tail_exact_ok");

        std::printf("[Sub-1 topk] %-30s: %d failures\n", "sel_cap_tail_guard", cap_bad);
        bad += cap_bad;
    }

    p::set_qsa_decode_override_for_test(-1, -1, -1);
    p::set_qsa_topk_small_for_test(-1);
    return bad;
}

int test_sub2_score(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    constexpr int idx_dim = 128;
    uint32_t seed = 6000u;

    struct ScoreCase {
        const char* name;
        int rows;
        int max_blocks;
        int score_stride;
        int idx_heads;
        int idx_block;
        int64_t pos;
    };
    const ScoreCase cases[] = {
        {"r1_h4_b256_nv0",       1,   256,   256, 4, 64,        0},  // nv == 0: all -INF, poisoned pool
        {"r1_h4_b259_str271",    1,   259,   271, 4,  4,      513},  // partial causal + non-aligned stride
        {"r4_h4_b1027_str1040",  4,  1027,  1040, 4,  4,     2045},  // rows=4 (overrides batch_mma)
        {"r2_h1_b512_p1024",     2,   512,   520, 1,  4,     1024},  // generic H=1
        {"r3_h2_b777_p2048",     3,   777,   780, 2,  4,     2048},  // generic H=2
        {"r4_h8_b1024_p4096",    4,  1024,  1024, 8,  4,     4096},  // generic H=8
        {"r1_h4_b65536_256k",    1, 65536, 65536, 4,  4,   262140},  // 256K decode!
    };

    for (const auto& tc : cases) {
        auto iq = make_rand_vec(size_t(tc.rows) * size_t(tc.idx_heads) * idx_dim, seed++, 0.6f);
        auto pool = make_rand_vec(size_t(tc.max_blocks) * idx_dim, seed++, 0.6f);

        // Poison ALL future blocks b >= nv_end with NaN/+Inf/-Inf to prove causal guard never leaks them.
        const int64_t nv_end = (tc.pos + int64_t(tc.rows)) / int64_t(tc.idx_block);
        const int valid_b = int(std::clamp<int64_t>(nv_end, 0LL, int64_t(tc.max_blocks)));
        for (int b = valid_b; b < tc.max_blocks; ++b) {
            const float pv = (b % 3 == 0) ? std::numeric_limits<float>::quiet_NaN()
                           : ((b % 3 == 1) ? INFINITY : -INFINITY);
            for (int d = 0; d < idx_dim; ++d) pool[size_t(b) * idx_dim + size_t(d)] = pv;
        }

        Buffer diq(iq), dpool(pool);
        const size_t sc_n = size_t(tc.rows) * size_t(tc.score_stride);
        Buffer dsc_ref(sc_n * 4), dsc_fast(sc_n * 4);
        std::vector<float> poison(sc_n, 1234.5f);
        dsc_ref.put(poison.data(), sc_n * 4);
        dsc_fast.put(poison.data(), sc_n * 4);

        // Exact FP32 baseline
        g::metal::set_optimize(false);
        p::set_qsa_decode_override_for_test(0, 0, 0);
        p::q4_qsa_score(diq.as(), dpool.as(), dsc_ref.as(), tc.score_stride, tc.max_blocks,
                        tc.idx_heads, idx_dim, tc.idx_block, tc.pos, tc.rows, s, nullptr);

        // Sub-2 4-block ILP fast path
        g::metal::set_optimize(true);
        p::set_qsa_decode_override_for_test(0, 1, 0);
        p::q4_qsa_score(diq.as(), dpool.as(), dsc_fast.as(), tc.score_stride, tc.max_blocks,
                        tc.idx_heads, idx_dim, tc.idx_block, tc.pos, tc.rows, s, nullptr);
        ck(g::stream_synchronize(s));

        auto got_ref = dsc_ref.read(sc_n);
        auto got_fast = dsc_fast.read(sc_n);

        int case_bad = 0;
        float max_err = 0.0f;
        for (int t = 0; t < tc.rows; ++t) {
            const int64_t nv = (tc.pos + int64_t(t) + 1) / int64_t(tc.idx_block);
            const size_t ro = size_t(t) * size_t(tc.score_stride);
            for (int b = 0; b < tc.max_blocks; ++b) {
                const float gv = got_fast[ro + size_t(b)];
                const float rv = got_ref[ro + size_t(b)];
                if (int64_t(b) >= nv) {
                    if (!(std::isinf(gv) && gv < 0.0f)) ++case_bad;
                } else {
                    const float err = std::abs(gv - rv);
                    max_err = std::max(max_err, err);
                    if (!std::isfinite(gv) || err > 1e-5f * (1.0f + std::abs(rv))) ++case_bad;
                }
            }
            for (int b = tc.max_blocks; b < tc.score_stride; ++b) {
                if (got_fast[ro + size_t(b)] != 1234.5f) ++case_bad;
            }
        }
        std::printf("[Sub-2 score] %-26s: %d mismatches (max_err=%g)\n", tc.name, case_bad, max_err);
        bad += case_bad;
    }

    // Graph capture + replay with dynamic at != nullptr
    {
        const int rows = 4, max_blocks = 1027, score_stride = 1040, idx_heads = 4, idx_block = 4;
        auto iq = make_rand_vec(size_t(rows) * idx_heads * idx_dim, seed++, 0.6f);
        auto pool = make_rand_vec(size_t(max_blocks) * idx_dim, seed++, 0.6f);
        Buffer diq(iq), dpool(pool);
        const size_t sc_n = size_t(rows) * size_t(score_stride);
        Buffer dsc_ref(sc_n * 4), dsc_grp(sc_n * 4), dat(8);

        int64_t p0 = 0;
        dat.put(&p0, 8);
        p::set_qsa_decode_override_for_test(0, 1, 0);
        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_score(diq.as(), dpool.as(), dsc_grp.as(), score_stride, max_blocks,
                        idx_heads, idx_dim, idx_block, 0, rows, s, dat.as<long long>());
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));

        int grp_bad = 0;
        float max_err = 0.0f;
        for (int64_t dyn_pos : {int64_t(0), int64_t(13), int64_t(2047), int64_t(4104)}) {
            dat.put(&dyn_pos, 8);
            ck(g::graph_launch(gx, s));
            g::metal::set_optimize(false);
            p::set_qsa_decode_override_for_test(0, 0, 0);
            p::q4_qsa_score(diq.as(), dpool.as(), dsc_ref.as(), score_stride, max_blocks,
                            idx_heads, idx_dim, idx_block, 0, rows, s, dat.as<long long>());
            p::set_qsa_decode_override_for_test(0, 1, 0);
            ck(g::stream_synchronize(s));

            auto r = dsc_ref.read(sc_n);
            auto gv = dsc_grp.read(sc_n);
            for (int t = 0; t < rows; ++t) {
                const int64_t nv = (dyn_pos + int64_t(t) + 1) / int64_t(idx_block);
                const size_t ro = size_t(t) * size_t(score_stride);
                for (int b = 0; b < max_blocks; ++b) {
                    if (int64_t(b) >= nv) {
                        if (!(std::isinf(gv[ro + b]) && gv[ro + b] < 0.0f)) ++grp_bad;
                    } else {
                        const float err = std::abs(gv[ro + b] - r[ro + b]);
                        max_err = std::max(max_err, err);
                        if (!std::isfinite(gv[ro + b]) || err > 1e-5f * (1.0f + std::abs(r[ro + b]))) ++grp_bad;
                    }
                }
            }
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
        std::printf("[Sub-2 score] %-26s: %d mismatches (max_err=%g)\n", "graph_icb_at_4_replays", grp_bad, max_err);
        bad += grp_bad;
    }

    // Graph-mode rows = 8 with at != nullptr (both idx_heads = 4 and idx_heads = 2) vs FP64 CPU reference + GPU baseline.
    // Verifies fast path triggers for rows=5..16 ONLY when at != nullptr (preserving batch_mma when at == nullptr).
    for (int idx_heads : {4, 2}) {
        const int rows = 8, max_blocks = 1027, score_stride = 1040, idx_block = 4;
        auto iq = make_rand_vec(size_t(rows) * size_t(idx_heads) * idx_dim, seed++, 0.6f);
        auto pool = make_rand_vec(size_t(max_blocks) * idx_dim, seed++, 0.6f);
        Buffer diq(iq), dpool(pool);
        const size_t sc_n = size_t(rows) * size_t(score_stride);
        Buffer dsc_fast(sc_n * 4), dsc_ref(sc_n * 4), dat(8);

        int64_t p0 = 2045;
        dat.put(&p0, 8);
        g::metal::set_optimize(true);
        p::set_qsa_decode_override_for_test(0, 1, 0);

        int case_bad = 0;
        // Guardrail: at == nullptr with rows = 8 must NOT take fast_try (falls through to batch_mma).
        if (p::q4_qsa_score_fast_try(diq.as(), dpool.as(), dsc_fast.as(), score_stride, max_blocks,
                                     idx_heads, idx_dim, idx_block, p0, rows, s, nullptr)) {
            std::printf("FAIL [Sub-2 score r8 h=%d]: fast_try unexpectedly accepted rows=8 with at==nullptr\n", idx_heads);
            ++case_bad;
        }
        // Fast path MUST trigger for rows = 8 with at != nullptr.
        if (!p::q4_qsa_score_fast_try(diq.as(), dpool.as(), dsc_fast.as(), score_stride, max_blocks,
                                      idx_heads, idx_dim, idx_block, 0, rows, s, dat.as<long long>())) {
            std::printf("FAIL [Sub-2 score r8 h=%d]: fast_try rejected rows=8 with at!=nullptr\n", idx_heads);
            ++case_bad;
        }
        ck(g::stream_synchronize(s));

        // Capture in Metal Graph and replay across dynamic positions including boundary causal masking.
        std::vector<float> poison(sc_n, 1234.5f);
        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_score(diq.as(), dpool.as(), dsc_fast.as(), score_stride, max_blocks,
                        idx_heads, idx_dim, idx_block, 0, rows, s, dat.as<long long>());
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));

        float max_cpu_err = 0.0f;
        float max_gpu_err = 0.0f;
        const double inv_sqrt_d = 1.0 / std::sqrt(double(idx_dim));
        for (int64_t dyn_pos : {int64_t(0), int64_t(13), int64_t(2045), int64_t(4100)}) {
            dsc_fast.put(poison.data(), sc_n * 4);
            dat.put(&dyn_pos, 8);
            ck(g::graph_launch(gx, s));
            g::metal::set_optimize(false);
            p::set_qsa_decode_override_for_test(0, 0, 0);
            p::q4_qsa_score(diq.as(), dpool.as(), dsc_ref.as(), score_stride, max_blocks,
                            idx_heads, idx_dim, idx_block, 0, rows, s, dat.as<long long>());
            g::metal::set_optimize(true);
            p::set_qsa_decode_override_for_test(0, 1, 0);
            ck(g::stream_synchronize(s));

            auto gv = dsc_fast.read(sc_n);
            auto rv = dsc_ref.read(sc_n);
            for (int t = 0; t < rows; ++t) {
                const int64_t nv = (dyn_pos + int64_t(t) + 1) / int64_t(idx_block);
                const size_t ro = size_t(t) * size_t(score_stride);
                for (int b = 0; b < max_blocks; ++b) {
                    const float got = gv[ro + size_t(b)];
                    const float g_ref = rv[ro + size_t(b)];
                    if (int64_t(b) >= nv) {
                        if (!(std::isinf(got) && got < 0.0f)) ++case_bad;
                    } else {
                        double cpu_sum = 0.0;
                        for (int h = 0; h < idx_heads; ++h) {
                            double d = 0.0;
                            const size_t qoff = (size_t(t) * size_t(idx_heads) + size_t(h)) * idx_dim;
                            const size_t koff = size_t(b) * idx_dim;
                            for (int k = 0; k < idx_dim; ++k) d += double(iq[qoff + k]) * double(pool[koff + k]);
                            if (d > 0.0) cpu_sum += d;
                        }
                        const float cpu_ref = float(cpu_sum * inv_sqrt_d);
                        const float e_cpu = std::abs(got - cpu_ref);
                        const float e_gpu = std::abs(got - g_ref);
                        max_cpu_err = std::max(max_cpu_err, e_cpu);
                        max_gpu_err = std::max(max_gpu_err, e_gpu);
                        if (!std::isfinite(got) || e_cpu > 1e-5f * (1.0f + std::abs(cpu_ref)) ||
                            e_gpu > 1e-5f * (1.0f + std::abs(g_ref))) {
                            ++case_bad;
                        }
                    }
                }
                for (int b = max_blocks; b < score_stride; ++b) {
                    if (gv[ro + size_t(b)] != 1234.5f) ++case_bad;
                }
            }
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
        char label[48];
        std::snprintf(label, sizeof(label), "r8_h%d_at_graph_cpu_ref", idx_heads);
        std::printf("[Sub-2 score] %-26s: %d mismatches (max_cpu=%g max_gpu=%g)\n",
                    label, case_bad, max_cpu_err, max_gpu_err);
        bad += case_bad;
    }

    g::metal::set_optimize(prev_opt);
    p::set_qsa_decode_override_for_test(-1, -1, -1);
    return bad;
}

int test_sub3_attend(g::Stream s) {
    int bad = 0;
    constexpr int dim = 256;
    uint32_t seed = 8000u;

    struct AttendCase {
        const char* name;
        int rows;
        int n_kv;
        int G;
        int n_cache;
        int sel_cap;
        int fixed_n_ids;  // < 0 => varied per row
        int ring;
        size_t extra_rs_cols;
        bool tight_part_fallback;
    };
    const AttendCase cases[] = {
        {"r1_kv2_G8_n0_empty",        1, 2, 8,  256,   64,    0,   0,   0, false},
        {"r1_kv2_G8_n1_single",       1, 2, 8,  256,   64,    1,   0,   0, false},
        {"r2_kv2_G8_n31_partial",     2, 2, 8,  256,   64,   31,   0,   0, false},
        {"r2_kv2_G8_n32_exact",       2, 2, 8,  256,   64,   32,   0,   0, false},
        {"r2_kv2_G8_n33_cross",       2, 2, 8,  256,   64,   33,   0,   0, false},
        {"r4_kv2_G1_n150_ring",       4, 2, 1,  128,  160,  150, 128,   0, false},
        {"r4_kv4_G4_n512_strided",    4, 4, 4,  600,  512,   -1,   0, 256, false},
        {"r1_kv2_G8_n2048_256k",      1, 2, 8, 2500, 2048, 2048,   0,   0, false},
        {"r4_kv2_G8_n2048_mixed",     4, 2, 8, 2500, 2048,   -1,   0,   0, false},
        {"r8_kv2_G8_tight_fallback",  8, 2, 8,  512,  256,  200,   0,   0, true},
    };

    for (const auto& tc : cases) {
        const int n_head = tc.n_kv * tc.G;
        const float scale = 1.0f / std::sqrt(float(dim));
        const size_t row_elems = size_t(tc.n_kv) * dim + tc.extra_rs_cols;
        auto q = make_rand_vec(size_t(tc.rows) * size_t(n_head) * dim, seed++, 0.5f);
        auto kf = make_rand_vec(size_t(tc.n_cache) * row_elems, seed++, 0.5f);
        auto vf = make_rand_vec(size_t(tc.n_cache) * row_elems, seed++, 0.5f);

        std::vector<int32_t> h_ids(size_t(tc.rows) * size_t(tc.sel_cap), 0);
        std::vector<int32_t> h_cnt(size_t(tc.rows), 0);
        std::mt19937 rng(seed++);
        for (int r = 0; r < tc.rows; ++r) {
            int cnt = tc.fixed_n_ids;
            if (cnt < 0) {
                const int preset[4] = {0, 31, tc.sel_cap - 13, tc.sel_cap};
                cnt = std::clamp(preset[r & 3], 0, tc.sel_cap);
            }
            h_cnt[r] = cnt;
            const int mod_cap = tc.ring > 0 ? tc.ring * 3 : tc.n_cache;
            for (int j = 0; j < cnt; ++j) {
                h_ids[size_t(r) * tc.sel_cap + size_t(j)] = int(rng() % uint32_t(mod_cap));
            }
        }

        Buffer dq(q), dkf(kf), dvf(vf);
        Buffer dids(h_ids.size() * 4), dcnt(h_cnt.size() * 4);
        dids.put(h_ids.data(), h_ids.size() * 4);
        dcnt.put(h_cnt.data(), h_cnt.size() * 4);

        Buffer dkc(size_t(tc.n_cache) * row_elems), dks(size_t(tc.n_cache) * (row_elems / 32) * 2);
        Buffer dvc(size_t(tc.n_cache) * row_elems), dvs(size_t(tc.n_cache) * (row_elems / 32) * 2);
        p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), int(row_elems), 0, tc.n_cache, s);
        p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), int(row_elems), 0, tc.n_cache, s);

        const int chunks_64 = (tc.sel_cap + 63) / 64;
        const int chunks_32 = (tc.sel_cap + 31) / 32;
        const size_t need_64 = size_t(tc.rows) * size_t(n_head) * size_t(chunks_64) * size_t(dim + 2);
        const size_t need_32 = size_t(tc.rows) * size_t(n_head) * size_t(chunks_32) * size_t(dim + 2);
        const size_t part_floats = tc.tight_part_fallback ? need_64 : need_32;

        Buffer dpart(part_floats * 4);
        Buffer dout_ref(size_t(tc.rows) * size_t(n_head) * dim * 4);
        Buffer dout_fast(size_t(tc.rows) * size_t(n_head) * dim * 4);

        p::Kvq8 kq{dkc.as<int8_t>(), dks.as<uint16_t>(), row_elems};
        p::Kvq8 vq{dvc.as<int8_t>(), dvs.as<uint16_t>(), row_elems};

        p::set_qsa_decode_override_for_test(0, 0, 0);
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), tc.sel_cap,
                         dcnt.as<int32_t>(), dout_ref.as(), dpart.as(), part_floats,
                         dim, n_head, tc.n_kv, tc.rows, scale, tc.ring, s);

        p::set_qsa_decode_override_for_test(0, 0, 1);
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), tc.sel_cap,
                         dcnt.as<int32_t>(), dout_fast.as(), dpart.as(), part_floats,
                         dim, n_head, tc.n_kv, tc.rows, scale, tc.ring, s);
        ck(g::stream_synchronize(s));

        auto ref_gpu = dout_ref.read(size_t(tc.rows) * size_t(n_head) * dim);
        auto got_fast = dout_fast.read(size_t(tc.rows) * size_t(n_head) * dim);

        // Also compare directly against FP64 CPU reference on dequantized Q8_0 K/V.
        auto kc = dkc.read<int8_t>(size_t(tc.n_cache) * row_elems);
        auto ks = dks.read<uint16_t>(size_t(tc.n_cache) * (row_elems / 32));
        auto vc = dvc.read<int8_t>(size_t(tc.n_cache) * row_elems);
        auto vs = dvs.read<uint16_t>(size_t(tc.n_cache) * (row_elems / 32));

        int case_bad = 0;
        float max_gpu_err = 0.0f;
        float max_cpu_err = 0.0f;
        const float tol = 2e-3f;
        for (size_t i = 0; i < ref_gpu.size(); ++i) {
            const float err = std::abs(got_fast[i] - ref_gpu[i]);
            max_gpu_err = std::max(max_gpu_err, err);
            if (!std::isfinite(got_fast[i]) || err > tol * (1.0f + std::abs(ref_gpu[i]))) ++case_bad;
        }
        // Check row 0 against FP64 CPU reference.
        for (int h = 0; h < n_head; ++h) {
            const int kvh = h / tc.G;
            const int cnt = h_cnt[0];
            std::vector<double> sc(size_t(cnt), 0.0);
            double mx = -1e300;
            for (int j = 0; j < cnt; ++j) {
                int cell = h_ids[size_t(j)];
                if (tc.ring > 0) cell %= tc.ring;
                double dot = 0.0;
                const size_t base = size_t(cell) * row_elems + size_t(kvh) * dim;
                for (int d = 0; d < dim; ++d) {
                    const float kv = float(kc[base + size_t(d)]) * ggml_fp16_to_fp32(ks[(base + size_t(d)) >> 5]);
                    dot += double(q[size_t(h) * dim + size_t(d)]) * double(kv);
                }
                sc[size_t(j)] = dot * scale;
                if (sc[size_t(j)] > mx) mx = sc[size_t(j)];
            }
            double sum = 0.0;
            for (int j = 0; j < cnt; ++j) {
                sc[size_t(j)] = std::exp(sc[size_t(j)] - mx);
                sum += sc[size_t(j)];
            }
            for (int d = 0; d < dim; ++d) {
                double acc = 0.0;
                for (int j = 0; j < cnt; ++j) {
                    int cell = h_ids[size_t(j)];
                    if (tc.ring > 0) cell %= tc.ring;
                    const size_t base = size_t(cell) * row_elems + size_t(kvh) * dim + size_t(d);
                    const float vv = float(vc[base]) * ggml_fp16_to_fp32(vs[base >> 5]);
                    acc += sc[size_t(j)] * double(vv);
                }
                const float ref_v = (sum > 0.0) ? float(acc / sum) : 0.0f;
                const float got_v = got_fast[size_t(h) * dim + size_t(d)];
                const float err = std::abs(got_v - ref_v);
                max_cpu_err = std::max(max_cpu_err, err);
                if (!std::isfinite(got_v) || err > tol * (1.0f + std::abs(ref_v))) ++case_bad;
            }
        }
        std::printf("[Sub-3 attend] %-25s: %d mismatches (max_gpu=%g max_fp64=%g)\n",
                    tc.name, case_bad, max_gpu_err, max_cpu_err);
        bad += case_bad;
    }

    // Graph capture + replay parity for Sub-3 attend
    {
        const int rows = 2, n_kv = 2, G = 8, n_head = 16, n_cache = 300, sel_cap = 256;
        const float scale = 1.0f / std::sqrt(float(dim));
        auto q = make_rand_vec(size_t(rows) * size_t(n_head) * dim, seed++, 0.5f);
        auto kf = make_rand_vec(size_t(n_cache) * size_t(n_kv) * dim, seed++, 0.5f);
        auto vf = make_rand_vec(size_t(n_cache) * size_t(n_kv) * dim, seed++, 0.5f);
        std::vector<int32_t> h_ids(size_t(rows) * size_t(sel_cap), 0);
        for (size_t i = 0; i < h_ids.size(); ++i) h_ids[i] = int((i * 19 + 3) % size_t(n_cache));
        int32_t h_cnt[2] = {200, 95};

        Buffer dq(q), dkf(kf), dvf(vf), dids(h_ids.size() * 4), dcnt(8);
        dids.put(h_ids.data(), h_ids.size() * 4);
        dcnt.put(h_cnt, 8);
        Buffer dkc(size_t(n_cache) * size_t(n_kv) * dim), dks(size_t(n_cache) * size_t(n_kv) * (dim / 32) * 2);
        Buffer dvc(size_t(n_cache) * size_t(n_kv) * dim), dvs(size_t(n_cache) * size_t(n_kv) * (dim / 32) * 2);
        p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
        p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), n_kv * dim, 0, n_cache, s);

        const size_t part_floats = size_t(rows) * size_t(n_head) * size_t((sel_cap + 31) / 32) * size_t(dim + 2);
        Buffer dpart(part_floats * 4), dout_dir(size_t(rows) * size_t(n_head) * dim * 4),
               dout_grp(size_t(rows) * size_t(n_head) * dim * 4);
        p::Kvq8 kq{dkc.as<int8_t>(), dks.as<uint16_t>()};
        p::Kvq8 vq{dvc.as<int8_t>(), dvs.as<uint16_t>()};

        p::set_qsa_decode_override_for_test(0, 0, 1);
        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sel_cap,
                         dcnt.as<int32_t>(), dout_grp.as(), dpart.as(), part_floats,
                         dim, n_head, n_kv, rows, scale, 0, s);
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));

        int grp_bad = 0;
        for (int c_val : {0, 45, 256}) {
            int32_t cnt2[2] = {c_val, std::max(0, c_val - 17)};
            dcnt.put(cnt2, 8);
            ck(g::graph_launch(gx, s));
            p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sel_cap,
                             dcnt.as<int32_t>(), dout_dir.as(), dpart.as(), part_floats,
                             dim, n_head, n_kv, rows, scale, 0, s);
            ck(g::stream_synchronize(s));
            auto a = dout_dir.read<uint32_t>(size_t(rows) * size_t(n_head) * dim);
            auto b = dout_grp.read<uint32_t>(size_t(rows) * size_t(n_head) * dim);
            if (a != b) ++grp_bad;
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
        std::printf("[Sub-3 attend] %-25s: %d mismatches\n", "graph_icb_3_replays", grp_bad);
        bad += grp_bad;
    }

    p::set_qsa_decode_override_for_test(-1, -1, -1);
    return bad;
}

// Round 2 R2-1: Register-cached parallel QSA top-K (q4_qsa_topk_small_4 / _16) bit-exact parity + graph replay.
int test_r2_topk_small(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);
    p::set_qsa_decode_override_for_test(0, 0, 0);

    // Env / hw_topo check when STRATA_METAL_QSA_TOPK_SMALL is unset.
    if (p::metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_TOPK_SMALL") < 0) {
        p::set_qsa_topk_small_for_test(-1);
        p::metal_detail::MetalHwTopo t = p::metal_detail::hw_topo();
        t.is_apple10 = true;
        p::metal_detail::set_hw_topo_override_for_test(&t);
        if (!p::q4_metal_qsa_topk_small_enabled()) {
            std::printf("FAIL [R2-1 topk_small]: expected auto-ON on simulated apple10\n");
            ++bad;
        }
        t.is_apple10 = false;
        p::metal_detail::set_hw_topo_override_for_test(&t);
        if (p::q4_metal_qsa_topk_small_enabled()) {
            std::printf("FAIL [R2-1 topk_small]: expected auto-OFF on simulated non-apple10\n");
            ++bad;
        }
        p::metal_detail::set_hw_topo_override_for_test(nullptr);
    }

    auto verify_small = [&](const char* name, const std::vector<float>& scores, int score_stride,
                            int rows, int top_blocks, int idx_block, int64_t pos, bool use_at) {
        const int sel_cap = top_blocks * idx_block + idx_block + 4;
        Buffer dsc(scores);
        Buffer dsel_ref(size_t(rows) * size_t(sel_cap) * 4), dcnt_ref(size_t(rows) * 4);
        Buffer dsel_got(size_t(rows) * size_t(sel_cap) * 4), dcnt_got(size_t(rows) * 4);
        Buffer dat(8);
        dat.put(&pos, 8);
        const long long* at_ptr = use_at ? dat.as<long long>() : nullptr;

        std::vector<int32_t> psel(size_t(rows) * size_t(sel_cap), -777777);
        std::vector<int32_t> pcnt(size_t(rows), -999);
        dsel_ref.put(psel.data(), psel.size() * 4); dcnt_ref.put(pcnt.data(), pcnt.size() * 4);
        dsel_got.put(psel.data(), psel.size() * 4); dcnt_got.put(pcnt.data(), pcnt.size() * 4);

        p::set_qsa_topk_small_for_test(0);
        p::q4_qsa_topk(dsc.as(), score_stride, dsel_ref.as<int32_t>(), sel_cap, dcnt_ref.as<int32_t>(),
                       top_blocks, idx_block, use_at ? 0 : pos, rows, s, at_ptr);

        p::set_qsa_topk_small_for_test(1);
        const uint64_t d0 = g::metal::stats().dispatches;
        p::q4_qsa_topk(dsc.as(), score_stride, dsel_got.as<int32_t>(), sel_cap, dcnt_got.as<int32_t>(),
                       top_blocks, idx_block, use_at ? 0 : pos, rows, s, at_ptr);
        const uint64_t d1 = g::metal::stats().dispatches;
        ck(g::stream_synchronize(s));

        int cbad = 0;
        if ((d1 - d0) != 1) {
            std::printf("FAIL [R2-1 %s]: expected 1 dispatch, got %llu\n",
                        name, static_cast<unsigned long long>(d1 - d0));
            ++cbad;
        }
        auto rc = dcnt_ref.read<int32_t>(size_t(rows));
        auto gc = dcnt_got.read<int32_t>(size_t(rows));
        auto ri = dsel_ref.read<int32_t>(size_t(rows) * size_t(sel_cap));
        auto gi = dsel_got.read<int32_t>(size_t(rows) * size_t(sel_cap));
        for (int qi = 0; qi < rows; ++qi) {
            if (gc[qi] != rc[qi]) {
                std::printf("FAIL [R2-1 %s] row %d cnt got=%d ref=%d\n", name, qi, gc[qi], rc[qi]);
                ++cbad;
            }
            const int n_kv = int(pos + int64_t(qi) + 1);
            const int nv = n_kv / idx_block;
            const int n_tail = n_kv - nv * idx_block;
            const int cmp_n = (n_tail <= 256) ? rc[qi] : (nv <= top_blocks ? n_kv : top_blocks * idx_block);
            for (int j = 0; j < cmp_n; ++j) {
                const size_t idx = size_t(qi) * size_t(sel_cap) + size_t(j);
                if (gi[idx] != ri[idx]) {
                    if (cbad < 5) {
                        std::printf("FAIL [R2-1 %s] row %d pos %d got=%d ref=%d\n",
                                    name, qi, j, gi[idx], ri[idx]);
                    }
                    ++cbad;
                }
            }
            for (int j = rc[qi]; j < sel_cap; ++j) {
                if (gi[size_t(qi) * size_t(sel_cap) + size_t(j)] != -777777) ++cbad;
            }
        }
        std::printf("[R2-1 topk_small] %-28s: %d bit diffs\n", name, cbad);
        bad += cbad;
    };

    uint32_t seed = 9200u;
    // 1) Trivial nv <= top_blocks (small_4 & small_16)
    verify_small("trivial_nv100_str1024_r4", make_rand_vec(4u * 1024u, seed++, 3.0f), 1024, 4, 512, 4, 100 * 4 + 2, false);
    verify_small("trivial_nv512_str2048_r2", make_rand_vec(2u * 2048u, seed++, 3.0f), 2048, 2, 512, 4, 512 * 4 - 2, false);

    // 2) Core sizes: nv = 600, 1024, 1500, 4096 across rows = 1..8 and at={false,true}
    verify_small("nv600_str1024_r1",    make_rand_vec(1u * 1024u, seed++, 5.0f), 1024, 1, 256, 4, 600 * 4 + 1, false);
    verify_small("nv600_str1024_r4_at", make_rand_vec(4u * 1024u, seed++, 5.0f), 1024, 4, 256, 4, 600 * 4 - 2, true);
    verify_small("nv1024_str1024_r8",   make_rand_vec(8u * 1024u, seed++, 2.0f), 1024, 8, 512, 4, 1022 * 4 + 3, false);
    verify_small("nv1500_str2048_r4",   make_rand_vec(4u * 2048u, seed++, 4.0f), 2048, 4, 512, 4, 1500 * 4 + 2, false);
    verify_small("nv4096_str4096_r1",   make_rand_vec(1u * 4096u, seed++, 3.0f), 4096, 1, 512, 4, 4096 * 4 - 1, false);
    verify_small("nv4096_str4096_r8_at", make_rand_vec(8u * 4096u, seed++, 3.0f), 4096, 8, 512, 4, 4094 * 4 + 1, true);

    // 3) Heavy ties + all-equal + NaN / -Inf / +Inf / -0.0 / +0.0
    {
        const int stride = 1024, rows = 4, top_blocks = 256, idx_block = 4;
        std::vector<float> sc(size_t(rows) * stride, 0.0f);
        for (int r = 0; r < rows; ++r) {
            for (int b = 0; b < stride; ++b) {
                sc[size_t(r) * stride + b] = (b % 3 == 0) ? 1.5f : ((b % 3 == 1) ? 1.5f : -0.5f);
            }
            sc[size_t(r) * stride + 0] = std::numeric_limits<float>::quiet_NaN();
            sc[size_t(r) * stride + 1] = -INFINITY;
            sc[size_t(r) * stride + 2] = +INFINITY;
            sc[size_t(r) * stride + 3] = -0.0f;
            sc[size_t(r) * stride + 4] = +0.0f;
            sc[size_t(r) * stride + 511] = std::numeric_limits<float>::quiet_NaN();
        }
        verify_small("heavy_ties_specials_str1024", sc, stride, rows, top_blocks, idx_block, 1023 * 4 + 2, false);
    }
    {
        std::vector<float> sc(4u * 4096u, 0.0f);
        for (int b = 0; b < 4096; ++b) {
            sc[4096u + size_t(b)] = -0.0f;
            sc[2u * 4096u + size_t(b)] = std::numeric_limits<float>::quiet_NaN();
            sc[3u * 4096u + size_t(b)] = -INFINITY;
        }
        verify_small("all_equal_specials_str4096", sc, 4096, 4, 512, 4, 4095 * 4 + 1, false);
    }
    // 4) Defensive !cached fallback (per > MAX_PER: small_4 with nv=1280 -> per=5 > 4, rows=1 on safe 1500-float buffer)
    verify_small("uncached_per5_in_small4", make_rand_vec(1500u, seed++, 2.0f), 1024, 1, 256, 4, 1280 * 4 + 1, true);

    // 5) Dispatch precedence: when both topk_small and topk_fast are ON, stride==4096 uses 1-dispatch small_16,
    //    while stride==8192 uses 4-dispatch q4_qsa_topk_fast_try.
    {
        int prec_bad = 0;
        p::set_qsa_topk_small_for_test(1);
        p::set_qsa_decode_override_for_test(1, 0, 0);
        const int tb = 512, ib = 4, cap = tb * ib + ib;
        Buffer dsc4(make_rand_vec(4096u, seed++, 2.0f)), dsc8(make_rand_vec(8192u, seed++, 2.0f));
        Buffer dsel(size_t(cap) * 4), dcnt(4);
        const uint64_t a0 = g::metal::stats().dispatches;
        p::q4_qsa_topk(dsc4.as(), 4096, dsel.as<int32_t>(), cap, dcnt.as<int32_t>(), tb, ib, 4095 * 4, 1, s);
        const uint64_t a1 = g::metal::stats().dispatches;
        const uint64_t b0 = g::metal::stats().dispatches;
        p::q4_qsa_topk(dsc8.as(), 8192, dsel.as<int32_t>(), cap, dcnt.as<int32_t>(), tb, ib, 8191 * 4, 1, s);
        const uint64_t b1 = g::metal::stats().dispatches;
        ck(g::stream_synchronize(s));
        if ((a1 - a0) != 1 || (b1 - b0) != 4) {
            std::printf("FAIL [R2-1 precedence]: stride4096=%llu (want 1), stride8192=%llu (want 4)\n",
                        static_cast<unsigned long long>(a1 - a0),
                        static_cast<unsigned long long>(b1 - b0));
            ++prec_bad;
        }
        p::set_qsa_decode_override_for_test(0, 0, 0);
        std::printf("[R2-1 topk_small] %-28s: %d failures\n", "precedence_4k_vs_8k", prec_bad);
        bad += prec_bad;
    }

    // 6) Metal Graph capture + 4 dynamic replays with at != nullptr
    {
        const int stride = 4096, rows = 4, top_blocks = 512, idx_block = 4;
        const int sel_cap = top_blocks * idx_block + idx_block;
        auto sc_rand = make_rand_vec(size_t(rows) * stride, seed++, 3.0f);
        std::vector<float> sc_ties(size_t(rows) * stride, 1.0f);
        Buffer dsc(sc_rand);
        Buffer dsel_grp(size_t(rows) * sel_cap * 4), dcnt_grp(size_t(rows) * 4);
        Buffer dsel_ref(size_t(rows) * sel_cap * 4), dcnt_ref(size_t(rows) * 4);
        Buffer dat(8);
        int64_t init_pos = 1000;
        dat.put(&init_pos, 8);

        p::set_qsa_topk_small_for_test(1);
        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        p::q4_qsa_topk(dsc.as(), stride, dsel_grp.as<int32_t>(), sel_cap, dcnt_grp.as<int32_t>(),
                       top_blocks, idx_block, 0, rows, s, dat.as<long long>());
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));

        int grp_bad = 0;
        const std::pair<int64_t, bool> steps[] = {
            {400, false}, {4095 * 4 - 4, false}, {2046, false}, {3000 * 4 + 2, true}
        };
        for (const auto& [dyn_pos, use_ties] : steps) {
            dsc.put(use_ties ? sc_ties.data() : sc_rand.data(), sc_rand.size() * 4);
            dat.put(&dyn_pos, 8);
            ck(g::graph_launch(gx, s));
            p::set_qsa_topk_small_for_test(0);
            p::q4_qsa_topk(dsc.as(), stride, dsel_ref.as<int32_t>(), sel_cap, dcnt_ref.as<int32_t>(),
                           top_blocks, idx_block, 0, rows, s, dat.as<long long>());
            p::set_qsa_topk_small_for_test(1);
            ck(g::stream_synchronize(s));
            auto gc = dcnt_grp.read<int32_t>(size_t(rows));
            auto rc = dcnt_ref.read<int32_t>(size_t(rows));
            auto gi = dsel_grp.read<int32_t>(size_t(rows) * sel_cap);
            auto ri = dsel_ref.read<int32_t>(size_t(rows) * sel_cap);
            for (int qi = 0; qi < rows; ++qi) {
                if (gc[qi] != rc[qi]) ++grp_bad;
                for (int j = 0; j < rc[qi]; ++j) {
                    if (gi[size_t(qi) * sel_cap + j] != ri[size_t(qi) * sel_cap + j]) ++grp_bad;
                }
            }
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
        std::printf("[R2-1 topk_small] %-28s: %d bit diffs\n", "graph_icb_4_replays", grp_bad);
        bad += grp_bad;
    }

    p::set_qsa_topk_small_for_test(-1);
    p::set_qsa_decode_override_for_test(-1, -1, -1);
    g::metal::set_optimize(prev_opt);
    return bad;
}

// Round 2 R2-2: Fused QSA split-attend + merge + sigmoid gate + Q8_1 quant (q4_qsa_attend_gated_try).
int test_r2_attend_gated(g::Stream s) {
    int bad = 0;
    const bool prev_opt = g::metal::optimize();
    g::metal::set_optimize(true);

    // Env / hw_topo check when STRATA_METAL_QSA_MERGE_GATE_Q8 is unset.
    if (p::metal_detail::parse_optional_bool_env("STRATA_METAL_QSA_MERGE_GATE_Q8") < 0) {
        p::set_qsa_merge_gate_q8_for_test(-1);
        p::metal_detail::MetalHwTopo t = p::metal_detail::hw_topo();
        t.is_apple10 = true;
        p::metal_detail::set_hw_topo_override_for_test(&t);
        if (!p::q4_metal_qsa_merge_gate_q8_enabled()) {
            std::printf("FAIL [R2-2 merge_gate_q8]: expected auto-ON on simulated apple10\n");
            ++bad;
        }
        t.is_apple10 = false;
        p::metal_detail::set_hw_topo_override_for_test(&t);
        if (p::q4_metal_qsa_merge_gate_q8_enabled()) {
            std::printf("FAIL [R2-2 merge_gate_q8]: expected auto-OFF on simulated non-apple10\n");
            ++bad;
        }
        p::metal_detail::set_hw_topo_override_for_test(nullptr);
    }

    struct Case {
        const char* name;
        int rows;
        int dim;
        int n_kv;
        int G;
        int sel_cap;
        bool is_q8;
        bool attend_fast;
        bool write_out;
    };
    const Case cases[] = {
        {"fast_d256_r1_out0",   1, 256, 2, 8, 256, true,  true,  false},
        {"fast_d256_r4_out1",   4, 256, 2, 8, 256, true,  true,  true},
        {"std_q8_d256_r1_out0", 1, 256, 2, 8, 256, true,  false, false},
        {"std_q8_d256_r4_out1", 4, 256, 2, 8, 256, true,  false, true},
        {"std_q8_d128_r2_out0", 2, 128, 2, 4, 192, true,  false, false},
        {"std_q8_d128_r4_out1", 4, 128, 2, 4, 192, true,  false, true},
        {"std_f16_d256_r2_out0", 2, 256, 2, 8, 256, false, false, false},
        {"std_f16_d128_r1_out1", 1, 128, 2, 4, 192, false, false, true},
    };

    uint32_t seed = 9500u;
    for (const auto& tc : cases) {
        const int n_head = tc.n_kv * tc.G;
        const int n_cache = 320;
        const int d_inner = n_head * tc.dim;
        const float scale = 1.0f / std::sqrt(float(tc.dim));
        auto q = make_rand_vec(size_t(tc.rows) * d_inner, seed++, 0.5f);
        auto qg = make_rand_vec(size_t(tc.rows) * size_t(n_head) * size_t(2 * tc.dim), seed++, 0.8f);
        auto kf = make_rand_vec(size_t(n_cache) * tc.n_kv * tc.dim, seed++, 0.5f);
        auto vf = make_rand_vec(size_t(n_cache) * tc.n_kv * tc.dim, seed++, 0.5f);

        std::vector<int32_t> h_ids(size_t(tc.rows) * tc.sel_cap, 0);
        std::vector<int32_t> h_cnt(size_t(tc.rows), 0);
        std::mt19937 rng(seed++);
        for (int r = 0; r < tc.rows; ++r) {
            const int presets[4] = {tc.sel_cap, tc.sel_cap - 19, 31, 0};
            h_cnt[r] = std::clamp(presets[r & 3], 0, tc.sel_cap);
            for (int j = 0; j < h_cnt[r]; ++j) h_ids[size_t(r) * tc.sel_cap + j] = int(rng() % uint32_t(n_cache));
        }

        Buffer dq(q), dqg(qg), dkf(kf), dvf(vf);
        Buffer dids(h_ids.size() * 4), dcnt(h_cnt.size() * 4);
        dids.put(h_ids.data(), h_ids.size() * 4);
        dcnt.put(h_cnt.data(), h_cnt.size() * 4);

        const size_t kv_elems = size_t(tc.n_kv) * tc.dim;
        Buffer dkc(size_t(n_cache) * kv_elems), dks(size_t(n_cache) * (kv_elems / 32) * 2);
        Buffer dvc(size_t(n_cache) * kv_elems), dvs(size_t(n_cache) * (kv_elems / 32) * 2);
        Buffer dkh(size_t(n_cache) * kv_elems * 2), dvh(size_t(n_cache) * kv_elems * 2);
        if (tc.is_q8) {
            p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), int(kv_elems), 0, n_cache, s);
            p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), int(kv_elems), 0, n_cache, s);
        } else {
            std::vector<uint16_t> kh(kf.size()), vh(vf.size());
            for (size_t i = 0; i < kf.size(); ++i) {
                kh[i] = ggml_fp32_to_fp16(kf[i]);
                vh[i] = ggml_fp32_to_fp16(vf[i]);
            }
            dkh.put(kh.data(), kh.size() * 2);
            dvh.put(vh.data(), vh.size() * 2);
        }

        const int chunks_32 = (tc.sel_cap + 31) / 32;
        const size_t part_floats = size_t(tc.rows) * size_t(n_head) * size_t(chunks_32) * size_t(tc.dim + 2);
        const size_t q8_b = strata::kernels::native_q8_1_bytes(d_inner, tc.rows);
        Buffer dpart(part_floats * 4);
        Buffer dout_ref(size_t(tc.rows) * d_inner * 4), dout_fus(size_t(tc.rows) * d_inner * 4);
        Buffer dq8_ref(q8_b), dq8_fus(q8_b);
        std::vector<float> poison_out(size_t(tc.rows) * d_inner, -123.25f);
        dout_fus.put(poison_out.data(), poison_out.size() * 4);

        p::Kvq8 kq = tc.is_q8 ? p::Kvq8{dkc.as<int8_t>(), dks.as<uint16_t>(), kv_elems} : p::Kvq8{};
        p::Kvq8 vq = tc.is_q8 ? p::Kvq8{dvc.as<int8_t>(), dvs.as<uint16_t>(), kv_elems} : p::Kvq8{};
        const uint16_t* k16 = tc.is_q8 ? nullptr : dkh.as<uint16_t>();
        const uint16_t* v16 = tc.is_q8 ? nullptr : dvh.as<uint16_t>();

        p::set_qsa_decode_override_for_test(0, 0, tc.attend_fast ? 1 : 0);
        p::set_qsa_merge_gate_q8_for_test(1);

        // Reference unfused: q4_qsa_attend + q4_mul_sigmoid_q8_1 (3 dispatches)
        const uint64_t r0 = g::metal::stats().dispatches;
        p::q4_qsa_attend(dq.as(), k16, v16, kq, vq, dids.as<int32_t>(), tc.sel_cap, dcnt.as<int32_t>(),
                         dout_ref.as(), dpart.as(), part_floats, tc.dim, n_head, tc.n_kv, tc.rows, scale, 0, s);
        p::q4_mul_sigmoid_q8_1(dout_ref.as(), dqg.as(), dq8_ref.ptr, tc.dim, n_head, tc.rows, s);
        const uint64_t r1 = g::metal::stats().dispatches;

        // Fused: q4_qsa_attend_gated_try (2 dispatches)
        const uint64_t f0 = g::metal::stats().dispatches;
        const bool ok = p::q4_qsa_attend_gated_try(
            dq.as(), k16, v16, kq, vq, dids.as<int32_t>(), tc.sel_cap, dcnt.as<int32_t>(),
            tc.write_out ? dout_fus.as() : nullptr, dqg.as(), dq8_fus.ptr, dpart.as(), part_floats,
            tc.dim, n_head, tc.n_kv, tc.rows, scale, 0, s);
        const uint64_t f1 = g::metal::stats().dispatches;
        ck(g::stream_synchronize(s));

        int cbad = 0;
        if (!ok || (r1 - r0) != 3 || (f1 - f0) != 2) {
            std::printf("FAIL [R2-2 %s]: ok=%d dispatches ref=%llu fus=%llu\n",
                        tc.name, int(ok),
                        static_cast<unsigned long long>(r1 - r0),
                        static_cast<unsigned long long>(f1 - f0));
            ++cbad;
        }
        auto q8r = dq8_ref.read<uint8_t>(q8_b);
        auto q8f = dq8_fus.read<uint8_t>(q8_b);
        if (q8r != q8f) {
            size_t bdiff = 0;
            for (size_t i = 0; i < q8_b; ++i) bdiff += (q8r[i] != q8f[i]);
            std::printf("FAIL [R2-2 %s]: q8 byte diffs=%zu\n", tc.name, bdiff);
            ++cbad;
        }
        auto outf = dout_fus.read(poison_out.size());
        if (tc.write_out) {
            auto outr = dout_ref.read(poison_out.size());
            cbad += compare(outf, outr, (std::string("R2-2 ") + tc.name + " [out]").c_str(), 0.0f);
        } else {
            for (float v : outf) {
                if (v != -123.25f) { ++cbad; break; }
            }
        }
        std::printf("[R2-2 merge_gate_q8] %-22s: %d failures\n", tc.name, cbad);
        bad += cbad;
    }

    // Fallback guards (must return false with 0 dispatches): disabled, rows=20, part_floats too small.
    {
        int fb_bad = 0;
        const int dim = 256, n_head = 16, n_kv = 2, sel_cap = 256;
        Buffer dq(size_t(20) * n_head * dim * 4), dqg(size_t(20) * n_head * 2 * dim * 4);
        Buffer dids(size_t(20) * sel_cap * 4), dcnt(20 * 4), dpart(1024 * 4);
        Buffer dq8(strata::kernels::native_q8_1_bytes(n_head * dim, 20));
        Buffer dkh(64 * 2), dvh(64 * 2);
        auto check_fb = [&](const char* tag, int rows, size_t pf) {
            const uint64_t d0 = g::metal::stats().dispatches;
            const bool ok = p::q4_qsa_attend_gated_try(
                dq.as(), dkh.as<uint16_t>(), dvh.as<uint16_t>(), p::Kvq8{}, p::Kvq8{},
                dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(), nullptr, dqg.as(), dq8.ptr,
                dpart.as(), pf, dim, n_head, n_kv, rows, 0.0625f, 0, s);
            const uint64_t d1 = g::metal::stats().dispatches;
            if (ok || d1 != d0) {
                std::printf("FAIL [R2-2 fallback %s]: ok=%d dispatches=%llu\n",
                            tag, int(ok), static_cast<unsigned long long>(d1 - d0));
                ++fb_bad;
            }
        };
        p::set_qsa_decode_override_for_test(0, 0, 0);
        p::set_qsa_merge_gate_q8_for_test(0);
        check_fb("disabled", 1, 1ULL << 20);
        p::set_qsa_merge_gate_q8_for_test(1);
        check_fb("rows20", 20, 1ULL << 20);
        check_fb("small_part", 2, 16);
        {
            Buffer dkc(64), dvc(64);
            const uint64_t d0 = g::metal::stats().dispatches;
            const bool ok = p::q4_qsa_attend_gated_try(
                dq.as(), nullptr, nullptr, p::Kvq8{dkc.as<int8_t>(), nullptr, 0},
                p::Kvq8{dvc.as<int8_t>(), nullptr, 0}, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                nullptr, dqg.as(), dq8.ptr, dpart.as(), 1ULL << 20, dim, n_head, n_kv, 1, 0.0625f, 0, s);
            const uint64_t d1 = g::metal::stats().dispatches;
            if (ok || d1 != d0) {
                std::printf("FAIL [R2-2 fallback null_q8_scales]: ok=%d dispatches=%llu\n",
                            int(ok), static_cast<unsigned long long>(d1 - d0));
                ++fb_bad;
            }
        }
        std::printf("[R2-2 merge_gate_q8] %-22s: %d failures\n", "fallback_guards", fb_bad);
        bad += fb_bad;
    }

    // Metal Graph capture + 3 replays (varying sel_count: 0, 45, 256)
    {
        const int rows = 2, dim = 256, n_kv = 2, G = 8, n_head = 16, n_cache = 300, sel_cap = 256;
        const float scale = 1.0f / std::sqrt(float(dim));
        auto q = make_rand_vec(size_t(rows) * n_head * dim, seed++, 0.5f);
        auto qg = make_rand_vec(size_t(rows) * n_head * 2 * dim, seed++, 0.8f);
        auto kf = make_rand_vec(size_t(n_cache) * n_kv * dim, seed++, 0.5f);
        auto vf = make_rand_vec(size_t(n_cache) * n_kv * dim, seed++, 0.5f);
        std::vector<int32_t> h_ids(size_t(rows) * sel_cap, 0);
        for (size_t i = 0; i < h_ids.size(); ++i) h_ids[i] = int((i * 19 + 3) % size_t(n_cache));
        int32_t h_cnt[2] = {200, 95};

        Buffer dq(q), dqg(qg), dkf(kf), dvf(vf), dids(h_ids.size() * 4), dcnt(8);
        dids.put(h_ids.data(), h_ids.size() * 4);
        dcnt.put(h_cnt, 8);
        Buffer dkc(size_t(n_cache) * n_kv * dim), dks(size_t(n_cache) * n_kv * (dim / 32) * 2);
        Buffer dvc(size_t(n_cache) * n_kv * dim), dvs(size_t(n_cache) * n_kv * (dim / 32) * 2);
        p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
        p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), n_kv * dim, 0, n_cache, s);

        const size_t part_floats = size_t(rows) * n_head * size_t((sel_cap + 31) / 32) * size_t(dim + 2);
        const size_t q8_b = strata::kernels::native_q8_1_bytes(n_head * dim, rows);
        Buffer dpart(part_floats * 4), dq8_grp(q8_b), dq8_dir(q8_b);
        p::Kvq8 kq{dkc.as<int8_t>(), dks.as<uint16_t>()}, vq{dvc.as<int8_t>(), dvs.as<uint16_t>()};

        p::set_qsa_decode_override_for_test(0, 0, 1);
        p::set_qsa_merge_gate_q8_for_test(1);
        g::Graph gr = nullptr;
        g::GraphExec gx = nullptr;
        ck(g::begin_capture(s));
        const bool ok_cap = p::q4_qsa_attend_gated_try(
            dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
            nullptr, dqg.as(), dq8_grp.ptr, dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
        ck(g::end_capture(s, &gr));
        ck(g::graph_instantiate(&gx, gr));

        int grp_bad = ok_cap ? 0 : 1;
        for (int c_val : {0, 45, 256}) {
            int32_t cnt2[2] = {c_val, std::max(0, c_val - 17)};
            dcnt.put(cnt2, 8);
            ck(g::graph_launch(gx, s));
            const bool ok_dir = p::q4_qsa_attend_gated_try(
                dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                nullptr, dqg.as(), dq8_dir.ptr, dpart.as(), part_floats, dim, n_head, n_kv, rows, scale, 0, s);
            ck(g::stream_synchronize(s));
            if (!ok_dir || dq8_grp.read<uint8_t>(q8_b) != dq8_dir.read<uint8_t>(q8_b)) ++grp_bad;
        }
        ck(g::graph_exec_destroy(gx));
        ck(g::graph_destroy(gr));
        std::printf("[R2-2 merge_gate_q8] %-22s: %d failures\n", "graph_icb_3_replays", grp_bad);
        bad += grp_bad;
    }

    p::set_qsa_merge_gate_q8_for_test(-1);
    p::set_qsa_decode_override_for_test(-1, -1, -1);
    g::metal::set_optimize(prev_opt);
    return bad;
}

void bench_local_m4(g::Stream s) {
    // Informational microbenchmark at 256K QSA Decode geometry (rows=1, max_blocks=65536, top_blocks=512, sel=2048).
    const int max_blocks = 65536, idx_heads = 4, idx_dim = 128, idx_block = 4, top_blocks = 512;
    const int sel_cap = top_blocks * idx_block + idx_block;
    const int64_t pos = int64_t(max_blocks) * idx_block - 1;
    auto iq = make_rand_vec(size_t(idx_heads) * idx_dim, 9001u, 0.5f);
    auto pool = make_rand_vec(size_t(max_blocks) * idx_dim, 9002u, 0.5f);
    auto sc = make_rand_vec(size_t(max_blocks), 9003u, 2.0f);
    Buffer diq(iq), dpool(pool), dsc(sc), dsel(size_t(sel_cap) * 4), dcnt(4);

    auto measure = [&](auto fn, int warmup, int iters) {
        for (int i = 0; i < warmup; ++i) fn();
        ck(g::stream_synchronize(s));
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < iters; ++i) fn();
        ck(g::stream_synchronize(s));
        const auto t1 = std::chrono::steady_clock::now();
        return std::chrono::duration<double, std::milli>(t1 - t0).count() / double(iters);
    };

    p::set_qsa_decode_override_for_test(0, 0, 0);
    const double topk_base = measure([&] {
        p::q4_qsa_topk(dsc.as(), max_blocks, dsel.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                       top_blocks, idx_block, pos, 1, s);
    }, 3, 20);
    p::set_qsa_decode_override_for_test(1, 0, 0);
    const double topk_fast = measure([&] {
        p::q4_qsa_topk(dsc.as(), max_blocks, dsel.as<int32_t>(), sel_cap, dcnt.as<int32_t>(),
                       top_blocks, idx_block, pos, 1, s);
    }, 3, 20);

    p::set_qsa_decode_override_for_test(0, 0, 0);
    const double score_base = measure([&] {
        p::q4_qsa_score(diq.as(), dpool.as(), dsc.as(), max_blocks, max_blocks,
                        idx_heads, idx_dim, idx_block, pos, 1, s);
    }, 3, 20);
    p::set_qsa_decode_override_for_test(0, 1, 0);
    const double score_fast = measure([&] {
        p::q4_qsa_score(diq.as(), dpool.as(), dsc.as(), max_blocks, max_blocks,
                        idx_heads, idx_dim, idx_block, pos, 1, s);
    }, 3, 20);

    const int dim = 256, n_head = 16, n_kv = 2, n_cache = 4096, n_sel = 2048;
    auto q = make_rand_vec(size_t(n_head) * dim, 9004u, 0.4f);
    auto kf = make_rand_vec(size_t(n_cache) * size_t(n_kv) * dim, 9005u, 0.5f);
    auto vf = make_rand_vec(size_t(n_cache) * size_t(n_kv) * dim, 9006u, 0.5f);
    std::vector<int32_t> h_ids(static_cast<size_t>(n_sel), 0);
    for (int i = 0; i < n_sel; ++i) h_ids[size_t(i)] = (i * 2) % n_cache;
    int32_t h_cnt = n_sel;
    Buffer dq(q), dkf(kf), dvf(vf), dids(size_t(n_sel) * 4), dcnt_a(4), dout(size_t(n_head) * dim * 4);
    dids.put(h_ids.data(), h_ids.size() * 4);
    dcnt_a.put(&h_cnt, 4);
    Buffer dkc(size_t(n_cache) * size_t(n_kv) * dim), dks(size_t(n_cache) * size_t(n_kv) * (dim / 32) * 2);
    Buffer dvc(size_t(n_cache) * size_t(n_kv) * dim), dvs(size_t(n_cache) * size_t(n_kv) * (dim / 32) * 2);
    p::store_q8(dkf.as(), dkc.as<int8_t>(), dks.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
    p::store_q8(dvf.as(), dvc.as<int8_t>(), dvs.as<uint16_t>(), n_kv * dim, 0, n_cache, s);
    const size_t part_floats = size_t(n_head) * size_t((n_sel + 31) / 32) * size_t(dim + 2);
    Buffer dpart(part_floats * 4);
    p::Kvq8 kq{dkc.as<int8_t>(), dks.as<uint16_t>()}, vq{dvc.as<int8_t>(), dvs.as<uint16_t>()};
    const float scale = 1.0f / std::sqrt(float(dim));

    p::set_qsa_decode_override_for_test(0, 0, 0);
    const double attend_base = measure([&] {
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), n_sel,
                         dcnt_a.as<int32_t>(), dout.as(), dpart.as(), part_floats,
                         dim, n_head, n_kv, 1, scale, 0, s);
    }, 3, 20);
    p::set_qsa_decode_override_for_test(0, 0, 1);
    const double attend_fast = measure([&] {
        p::q4_qsa_attend(dq.as(), nullptr, nullptr, kq, vq, dids.as<int32_t>(), n_sel,
                         dcnt_a.as<int32_t>(), dout.as(), dpart.as(), part_floats,
                         dim, n_head, n_kv, 1, scale, 0, s);
    }, 3, 20);

    p::set_qsa_decode_override_for_test(-1, -1, -1);
    std::printf("[local bench 256K r=1] topk: %.3f -> %.3f ms (%.2fx) | score: %.3f -> %.3f ms (%.2fx) | attend: %.3f -> %.3f ms (%.2fx)\n",
                topk_base, topk_fast, topk_base / std::max(topk_fast, 1e-6),
                score_base, score_fast, score_base / std::max(score_fast, 1e-6),
                attend_base, attend_fast, attend_base / std::max(attend_fast, 1e-6));
}

}  // namespace

int main() {
    g::Stream s = nullptr;
    ck(g::stream_create(&s));
    int bad = 0;
    bad += test_env_validation_and_default_off(s);
    bad += test_sub1_topk(s);
    bad += test_sub2_score(s);
    bad += test_sub3_attend(s);
    bad += test_r2_topk_small(s);
    bad += test_r2_attend_gated(s);
    if (bad == 0) bench_local_m4(s);
    ck(g::stream_destroy(s));
    std::printf("poly_qsa_decode_parity: %s (%d failures)\n", bad == 0 ? "PASS" : "FAIL", bad);
    return bad == 0 ? 0 : 1;
}
