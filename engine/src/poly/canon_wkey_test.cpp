// src/poly/canon_wkey_test.cpp - unit tests for canonical whole-step CUDA Graph wkey helpers (canon_wkey.hpp).
#include "canon_wkey.hpp"
#include "cuda_hw_topo.hpp"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using strata::poly::append_canon_step_wkey;
using strata::poly::append_canon_win_wkey;
using strata::poly::append_indirect_step_wkey;
using strata::poly::cuda_draft_rows_graph_enabled;
using strata::poly::is_indirect_step_wkey;
using strata::poly::kCanonWkeySentinel;
using strata::poly::kIndirectWkeySentinel;
using strata::poly::make_indirect_draft_rows_gkey;
using strata::poly::parse_cuda_canon_wkey_env;
using strata::poly::parse_cuda_draft_rows_graph_env;
using strata::poly::parse_cuda_indirect_graph_env;
using strata::poly::resolve_cuda_draft_rows_graph_enabled;

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "canon_wkey_test:%d: FAILED: %s\n", line, what);
    ++failures;
}
#define CHECK(x) check((x), #x, __LINE__)

int max_room_of(const std::vector<int>& rks) {
    int m = 0;
    for (size_t i = 0; i < rks.size(); ++i) {
        if (i == 0 || rks[i] > m) m = rks[i];
    }
    return m;
}

std::vector<int> build_canon_step(int R,
                                  int picks_code,
                                  int bell_code,
                                  bool taps,
                                  int multi_ro,
                                  const std::vector<int>& row_room_keys,
                                  int gdn_mode_key,
                                  const std::vector<int>& rseq,
                                  const std::vector<int>& rsnap_slot,
                                  int mode,
                                  const std::vector<uint8_t>* cow = nullptr,
                                  const std::vector<int>* row_modes = nullptr) {
    std::vector<int> wkey{R, picks_code, bell_code};
    if (taps) wkey.push_back(100);
    if (multi_ro != 0) wkey.push_back(multi_ro);
    append_canon_step_wkey(wkey,
                           max_room_of(row_room_keys),
                           gdn_mode_key,
                           R,
                           rseq.data(),
                           rsnap_slot.data(),
                           mode,
                           cow ? cow->data() : nullptr,
                           row_modes ? row_modes->data() : nullptr);
    return wkey;
}

std::vector<int> build_legacy_step(int R,
                                   int picks_code,
                                   int bell_code,
                                   bool taps,
                                   int multi_ro,
                                   const std::vector<int>& row_room_keys,
                                   int gdn_mode_key,
                                   int n_layers,
                                   const std::vector<int>& rseq,
                                   const std::vector<int>& rsnap_slot,
                                   int mode) {
    std::vector<int> wkey{R, picks_code, bell_code};
    if (taps) wkey.push_back(100);
    if (multi_ro != 0) wkey.push_back(multi_ro);
    for (int i = 0; i < R; ++i) {
        wkey.push_back(rseq[(size_t) i]);
        wkey.push_back(rsnap_slot[(size_t) i]);
        wkey.push_back(mode);
        for (int il = 0; il < n_layers; ++il) {
            const bool is_gdn = (il % 4) != 3;
            wkey.push_back(is_gdn ? gdn_mode_key : row_room_keys[(size_t) i]);
        }
    }
    return wkey;
}

std::vector<int> build_canon_win(int R,
                                 int picks_code,
                                 int tree_code,
                                 const std::vector<int>& seq_room_keys,
                                 int gdn_mode_key,
                                 const std::vector<int>& seqs,
                                 const std::vector<int>& counts,
                                 const std::vector<uint8_t>* cow = nullptr) {
    std::vector<int> wkey{-R, picks_code, tree_code};
    append_canon_win_wkey(wkey,
                          max_room_of(seq_room_keys),
                          gdn_mode_key,
                          (int) seqs.size(),
                          seqs.data(),
                          counts.data(),
                          cow ? cow->data() : nullptr);
    return wkey;
}

std::vector<int> build_legacy_win(int R,
                                  int picks_code,
                                  int tree_code,
                                  const std::vector<int>& seq_room_keys,
                                  int gdn_mode_key,
                                  int n_layers,
                                  const std::vector<int>& seqs,
                                  const std::vector<int>& counts) {
    std::vector<int> wkey{-R, picks_code, tree_code};
    for (size_t i = 0; i < seqs.size(); ++i) {
        wkey.push_back(seqs[i]);
        wkey.push_back(counts[i]);
        for (int il = 0; il < n_layers; ++il) {
            const bool is_gdn = (il % 4) != 3;
            wkey.push_back(is_gdn ? gdn_mode_key : seq_room_keys[i]);
        }
    }
    return wkey;
}

void test_env_parser() {
    CHECK(!parse_cuda_canon_wkey_env(nullptr));
    CHECK(!parse_cuda_canon_wkey_env(""));
    CHECK(!parse_cuda_canon_wkey_env("0"));
    CHECK(!parse_cuda_canon_wkey_env("false"));
    CHECK(!parse_cuda_canon_wkey_env("true"));
    CHECK(!parse_cuda_canon_wkey_env("2"));
    CHECK(!parse_cuda_canon_wkey_env("10"));
    CHECK(!parse_cuda_canon_wkey_env(" 1"));
    CHECK(!parse_cuda_canon_wkey_env("1 "));
    CHECK(parse_cuda_canon_wkey_env("1"));
}

void test_enabled_guard() {
#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL)
    CHECK(!strata::poly::cuda_canon_wkey_enabled());
#else
    const bool expected = parse_cuda_canon_wkey_env(std::getenv("STRATA_POLY_CUDA_CANON_WKEY"));
    CHECK(strata::poly::cuda_canon_wkey_enabled() == expected);
#endif
}

void test_step_invariance_under_same_max_room() {
    const std::vector<int> rseq = {0, 1, 2};
    const std::vector<int> rsnap = {-1, 0, -1};
    const std::vector<uint8_t> cow = {0, 0, 0};

    const auto k1 = build_canon_step(3, 1, 0, false, 0, {1, 1, 2}, 0, rseq, rsnap, 1, &cow);
    const auto k2 = build_canon_step(3, 1, 0, false, 0, {2, 2, 2}, 0, rseq, rsnap, 1, &cow);
    const auto k3 = build_canon_step(3, 1, 0, false, 0, {0, 2, 1}, 0, rseq, rsnap, 1, &cow);
    const auto k_null_cow = build_canon_step(3, 1, 0, false, 0, {0, 2, 1}, 0, rseq, rsnap, 1, nullptr);

    CHECK(k1 == k2);
    CHECK(k2 == k3);
    CHECK(k3 == k_null_cow);
    CHECK(k1[0] == 3);
    CHECK(k1[3] == kCanonWkeySentinel);
}

void test_win_invariance_under_same_max_room() {
    const std::vector<int> seqs = {0, 3, 5};
    const std::vector<int> counts = {2, 1, 3};
    const std::vector<uint8_t> cow = {0, 1, 0};

    const auto k1 = build_canon_win(6, 1, 1, {1, 1, 2}, 4, seqs, counts, &cow);
    const auto k2 = build_canon_win(6, 1, 1, {2, 2, 2}, 4, seqs, counts, &cow);
    const auto k3 = build_canon_win(6, 1, 1, {0, 2, 1}, 4, seqs, counts, &cow);

    CHECK(k1 == k2);
    CHECK(k2 == k3);
    CHECK(k1[0] == -6);
    CHECK(k1[3] == kCanonWkeySentinel);
}

void test_sensitivity() {
    const std::vector<int> rseq = {0, 1, 2};
    const std::vector<int> rsnap = {-1, 0, -1};
    const std::vector<uint8_t> cow0 = {0, 0, 0};
    const auto base = build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, rseq, rsnap, 1, &cow0);

    // max_room_key change (1 vs 2)
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 2, 1}, 0, rseq, rsnap, 1, &cow0) != base);

    // rseq order change
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, {0, 2, 1}, rsnap, 1, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, {1, 0, 2}, rsnap, 1, &cow0) != base);

    // rsnap_slot change
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, rseq, {-1, 1, -1}, 1, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, rseq, {-1, -1, -1}, 1, &cow0) != base);

    // mode change (uniform & per-row)
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, rseq, rsnap, 0, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, rseq, rsnap, 2, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, rseq, rsnap, 10, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, rseq, rsnap, 11, &cow0) != base);
    const std::vector<int> modes_a = {1, 1, 1};
    const std::vector<int> modes_b = {1, 2, 1};
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, rseq, rsnap, 1, &cow0, &modes_a) == base);
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 0, rseq, rsnap, 1, &cow0, &modes_b) != base);

    // gdn_mode_key change
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 1, rseq, rsnap, 1, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 3, rseq, rsnap, 1, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, false, 0, {1, 1, 1}, 4, rseq, rsnap, 1, &cow0) != base);

    // header flag changes
    CHECK(build_canon_step(3, 2, 0, false, 0, {1, 1, 1}, 0, rseq, rsnap, 1, &cow0) != base);
    CHECK(build_canon_step(3, 1, 1, false, 0, {1, 1, 1}, 0, rseq, rsnap, 1, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, true, 0, {1, 1, 1}, 0, rseq, rsnap, 1, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, false, 1, {1, 1, 1}, 0, rseq, rsnap, 1, &cow0) != base);
    CHECK(build_canon_step(3, 1, 0, true, 1, {1, 1, 1}, 0, rseq, rsnap, 1, &cow0) !=
          build_canon_step(3, 1, 0, false, 1, {1, 1, 1}, 0, rseq, rsnap, 1, &cow0));

    // cow_mask sensitivity across both 32-bit words (rows 0, 31, 32, 63) for step_impl R=64
    std::vector<int> rseq64(64), rsnap64(64, -1), rks64(64, 1);
    for (int i = 0; i < 64; ++i) rseq64[(size_t) i] = i;
    std::vector<uint8_t> cow64(64, 0);
    const auto base64 = build_canon_step(64, 1, 0, false, 0, rks64, 0, rseq64, rsnap64, 0, &cow64);

    const int probe_rows[] = {0, 31, 32, 63};
    std::vector<std::vector<int>> cow_keys;
    for (int r : probe_rows) {
        std::vector<uint8_t> c = cow64;
        c[(size_t) r] = 1;
        auto k = build_canon_step(64, 1, 0, false, 0, rks64, 0, rseq64, rsnap64, 0, &c);
        CHECK(k != base64);
        for (const auto& prev : cow_keys) CHECK(k != prev);
        cow_keys.push_back(std::move(k));
    }

    // Even when cow_mask word 0 has the same bit pattern as kCanonWkeySentinel (bits 0,1,2,31),
    // distinct headers remain disjoint.
    std::vector<uint8_t> cow_sentinel_bits(64, 0);
    cow_sentinel_bits[0] = 1;
    cow_sentinel_bits[1] = 1;
    cow_sentinel_bits[2] = 1;
    cow_sentinel_bits[31] = 1;
    const auto k_sent_a = build_canon_step(64, 1, 0, false, 0, rks64, 0, rseq64, rsnap64, 0, &cow_sentinel_bits);
    const auto k_sent_b = build_canon_step(64, 1, 0, true, 0, rks64, 0, rseq64, rsnap64, 0, &cow_sentinel_bits);
    CHECK(k_sent_a != base64);
    CHECK(k_sent_a != k_sent_b);

    // step_windows sensitivity: counts, max_room_key, gdn_mode_key, seqs order, and cow_mask (0, 31, 32, 63)
    const auto wbase = build_canon_win(4, 1, 1, {1, 1, 1}, 4, {0, 1, 2}, {1, 2, 1}, &cow0);
    CHECK(build_canon_win(4, 1, 1, {1, 2, 1}, 4, {0, 1, 2}, {1, 2, 1}, &cow0) != wbase);
    CHECK(build_canon_win(4, 1, 1, {1, 1, 1}, 4, {0, 1, 2}, {2, 1, 1}, &cow0) != wbase);
    CHECK(build_canon_win(4, 1, 1, {1, 1, 1}, 4, {0, 2, 1}, {1, 2, 1}, &cow0) != wbase);
    CHECK(build_canon_win(4, 1, 1, {1, 1, 1}, 3, {0, 1, 2}, {1, 2, 1}, &cow0) != wbase);
    // Same total R=4 but different n (2 seqs x 2 vs 4 seqs x 1)
    CHECK(build_canon_win(4, 1, 1, {1, 1}, 4, {0, 1}, {2, 2}) !=
          build_canon_win(4, 1, 1, {1, 1, 1, 1}, 4, {0, 1, 2, 3}, {1, 1, 1, 1}));

    std::vector<int> counts64(64, 1);
    const auto wbase64 = build_canon_win(64, 1, 1, rks64, 4, rseq64, counts64, &cow64);
    std::vector<std::vector<int>> wcow_keys;
    for (int r : probe_rows) {
        std::vector<uint8_t> c = cow64;
        c[(size_t) r] = 1;
        auto k = build_canon_win(64, 1, 1, rks64, 4, rseq64, counts64, &c);
        CHECK(k != wbase64);
        for (const auto& prev : wcow_keys) CHECK(k != prev);
        wcow_keys.push_back(std::move(k));
    }
}

void test_disjointness_from_legacy_and_between_modes() {
    for (int R = 1; R <= 64; ++R) {
        std::vector<int> rseq((size_t) R);
        std::vector<int> rsnap((size_t) R, -1);
        std::vector<int> rks((size_t) R);
        std::vector<int> counts((size_t) R, 1);
        std::vector<uint8_t> cow((size_t) R, 0);
        for (int i = 0; i < R; ++i) {
            rseq[(size_t) i] = i;
            rks[(size_t) i] = i % 4;
            if ((i & 1) == 0) cow[(size_t) i] = 1;
        }

        const auto canon_step = build_canon_step(R, 1, 0, false, 0, rks, 0, rseq, rsnap, 0, &cow);
        const auto canon_win = build_canon_win(R, 1, 1, rks, 4, rseq, counts, &cow);

        // Preserve sign semantics of wkey[0] for step_passes_ eviction logic.
        CHECK(!canon_step.empty() && canon_step[0] > 0 && canon_step[0] == R);
        CHECK(!canon_win.empty() && canon_win[0] < 0 && canon_win[0] == -R);
        CHECK(canon_step != canon_win);

        // Disjoint from legacy keys for various layer counts (including 0, 1, 4, 41).
        const int layer_counts[] = {0, 1, 4, 41};
        for (int nl : layer_counts) {
            const auto leg_step = build_legacy_step(R, 1, 0, false, 0, rks, 0, nl, rseq, rsnap, 0);
            const auto leg_win = build_legacy_win(R, 1, 1, rks, 4, nl, rseq, counts);
            CHECK(canon_step != leg_step);
            CHECK(canon_step != leg_win);
            CHECK(canon_win != leg_win);
            CHECK(canon_win != leg_step);
        }

        // Disjoint from step_batch legacy key format {-2, R, picks, bell, ...}.
        std::vector<int> leg_batch{-2, R, 1, 0};
        for (int i = 0; i < R; ++i) {
            leg_batch.push_back(rseq[(size_t) i]);
            leg_batch.push_back(rks[(size_t) i]);
        }
        CHECK(canon_step != leg_batch);
        CHECK(canon_win != leg_batch);
    }
}

void test_indirect_env_and_wkey() {
    CHECK(!parse_cuda_indirect_graph_env(nullptr));
    CHECK(!parse_cuda_indirect_graph_env(""));
    CHECK(!parse_cuda_indirect_graph_env("0"));
    CHECK(!parse_cuda_indirect_graph_env("false"));
    CHECK(!parse_cuda_indirect_graph_env("true"));
    CHECK(!parse_cuda_indirect_graph_env("2"));
    CHECK(!parse_cuda_indirect_graph_env("10"));
    CHECK(!parse_cuda_indirect_graph_env(" 1"));
    CHECK(!parse_cuda_indirect_graph_env("1 "));
    CHECK(parse_cuda_indirect_graph_env("1"));

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(__HIPCC__)
    CHECK(!strata::poly::cuda_indirect_graph_enabled());
#else
    const bool expected = parse_cuda_indirect_graph_env(std::getenv("STRATA_POLY_CUDA_INDIRECT_GRAPH"));
    CHECK(strata::poly::cuda_indirect_graph_enabled() == expected);
#endif

    // Indirect step_impl wkey omits rseq[] and rsnap_slot[], so any permutation/subset/snap assignment
    // with the same (R, header, max_room_key, gdn_mode_key, row_mode, cow_mode) yields the exact same key.
    auto make_ind_step = [](int R, int picks, int bell, int max_rk, int gdn_mode, int row_mode, int cow_mode = 0) {
        std::vector<int> k{R, picks, bell};
        append_indirect_step_wkey(k, max_rk, gdn_mode, row_mode, cow_mode);
        return k;
    };
    auto make_ind_win = [](int R, int picks, int tree_code, int max_rk, int gdn_mode, int row_mode, int cow_mode = 0) {
        std::vector<int> k{-R, picks, tree_code};
        append_indirect_step_wkey(k, max_rk, gdn_mode, row_mode, cow_mode);
        return k;
    };
    auto make_ind_batch = [](int R, int picks, int bell, int max_rk, int gdn_mode, int row_mode, int cow_mode = 0) {
        std::vector<int> k{-2, R, picks, bell};
        append_indirect_step_wkey(k, max_rk, gdn_mode, row_mode, cow_mode);
        return k;
    };

    const auto s_a = make_ind_step(4, 1, 0, max_room_of({0, 2, 1, 2}), 0, 1);
    const auto s_b = make_ind_step(4, 1, 0, max_room_of({2, 0, 0, 1}), 0, 1);
    CHECK(s_a == s_b);
    CHECK(s_a[0] == 4);
    CHECK(s_a[3] == kIndirectWkeySentinel);
    CHECK(s_a.size() == 8u && s_a[7] == 0);
    CHECK(is_indirect_step_wkey(s_a));
    CHECK(kIndirectWkeySentinel != kCanonWkeySentinel);
    CHECK(kIndirectWkeySentinel < -1);

    // Default cow_mode=0 equals explicit cow_mode=0 and is distinct from cow_mode=1.
    const auto s_cow0 = make_ind_step(4, 1, 0, 2, 0, 1, 0);
    const auto s_cow1 = make_ind_step(4, 1, 0, 2, 0, 1, 1);
    CHECK(s_cow0 == s_a);
    CHECK(s_cow1 != s_a);
    CHECK(s_cow1[0] == 4 && s_cow1[3] == kIndirectWkeySentinel && s_cow1[7] == 1);
    CHECK(is_indirect_step_wkey(s_cow1));

    const auto b_cow0 = make_ind_batch(4, 1, 0, 2, 3, 12, 0);
    const auto b_cow1 = make_ind_batch(4, 1, 0, 2, 3, 12, 1);
    CHECK(b_cow0 != b_cow1);
    CHECK(b_cow0[0] == -2 && b_cow0[1] == 4 && b_cow0[4] == kIndirectWkeySentinel);
    CHECK(b_cow1[0] == -2 && b_cow1[1] == 4 && b_cow1[4] == kIndirectWkeySentinel && b_cow1[8] == 1);
    CHECK(is_indirect_step_wkey(b_cow0));
    CHECK(is_indirect_step_wkey(b_cow1));

    // Sensitivity to R, max_room_key, gdn_mode_key, row_mode, cow_mode, and header flags.
    CHECK(make_ind_step(5, 1, 0, 2, 0, 1) != s_a);
    CHECK(make_ind_step(4, 1, 0, 3, 0, 1) != s_a);
    CHECK(make_ind_step(4, 1, 0, 2, 3, 1) != s_a);
    CHECK(make_ind_step(4, 1, 0, 2, 0, 0) != s_a);
    CHECK(make_ind_step(4, 2, 0, 2, 0, 1) != s_a);
    CHECK(make_ind_step(4, 1, 1, 2, 0, 1) != s_a);

    // Distinct row_mode values for guesses==nullptr (0), any_guess==true (1..3), any_guess==false (5..7),
    // and multi-draft modes (10, 11) must never collide for any snap_dtype (0..2).
    const int distinct_row_modes[] = {0, 1, 2, 3, 5, 6, 7, 10, 11};
    std::vector<std::vector<int>> rm_keys;
    for (int rm : distinct_row_modes) {
        auto k = make_ind_step(4, 1, 0, 2, 0, rm);
        for (const auto& prev : rm_keys) CHECK(k != prev);
        rm_keys.push_back(std::move(k));
    }

    // Disjointness across all R=1..64 vs legacy keys, canon_wkey keys, and between step/win/batch modes
    // (including R=2 where step_windows wkey[0] == -2 matches step_batch wkey[0] == -2).
    for (int R = 1; R <= 64; ++R) {
        std::vector<int> rseq((size_t) R), rsnap((size_t) R, -1), rks((size_t) R, 1), counts((size_t) R, 1);
        for (int i = 0; i < R; ++i) rseq[(size_t) i] = i;

        const auto ind_step = make_ind_step(R, 1, 0, 1, 0, 0, 0);
        const auto ind_step_cow = make_ind_step(R, 1, 0, 1, 0, 0, 1);
        const auto ind_win = make_ind_win(R, 1, 1, 1, 4, 0, 0);
        const auto ind_batch = make_ind_batch(R, 1, 0, 1, 3, 12, 0);
        const auto ind_batch_cow = make_ind_batch(R, 1, 0, 1, 3, 12, 1);

        CHECK(ind_step[0] == R && ind_step[0] > 0);
        CHECK(ind_step_cow[0] == R && ind_step_cow != ind_step);
        CHECK(ind_win[0] == -R && ind_win[0] < 0);
        CHECK(ind_batch[0] == -2 && ind_batch[1] == R);
        CHECK(ind_batch_cow[0] == -2 && ind_batch_cow[1] == R && ind_batch_cow != ind_batch);
        CHECK(is_indirect_step_wkey(ind_step));
        CHECK(is_indirect_step_wkey(ind_step_cow));
        CHECK(is_indirect_step_wkey(ind_win));
        CHECK(is_indirect_step_wkey(ind_batch));
        CHECK(is_indirect_step_wkey(ind_batch_cow));
        CHECK(ind_step != ind_win);
        CHECK(ind_step != ind_batch);
        CHECK(ind_win != ind_batch);

        const auto canon_step = build_canon_step(R, 1, 0, false, 0, rks, 0, rseq, rsnap, 0);
        const auto canon_win = build_canon_win(R, 1, 1, rks, 4, rseq, counts);
        CHECK(!is_indirect_step_wkey(canon_step));
        CHECK(!is_indirect_step_wkey(canon_win));
        CHECK(ind_step != canon_step);
        CHECK(ind_step != canon_win);
        CHECK(ind_step_cow != canon_step);
        CHECK(ind_step_cow != canon_win);
        CHECK(ind_win != canon_step);
        CHECK(ind_win != canon_win);
        CHECK(ind_batch != canon_step);
        CHECK(ind_batch != canon_win);
        CHECK(ind_batch_cow != canon_step);
        CHECK(ind_batch_cow != canon_win);

        for (int nl : {0, 1, 4, 41}) {
            const auto leg_step = build_legacy_step(R, 1, 0, false, 0, rks, 0, nl, rseq, rsnap, 0);
            const auto leg_win = build_legacy_win(R, 1, 1, rks, 4, nl, rseq, counts);
            CHECK(!is_indirect_step_wkey(leg_step));
            CHECK(!is_indirect_step_wkey(leg_win));
            CHECK(ind_step != leg_step);
            CHECK(ind_step != leg_win);
            CHECK(ind_step_cow != leg_step);
            CHECK(ind_step_cow != leg_win);
            CHECK(ind_win != leg_step);
            CHECK(ind_win != leg_win);
            CHECK(ind_batch != leg_step);
            CHECK(ind_batch != leg_win);
            CHECK(ind_batch_cow != leg_step);
            CHECK(ind_batch_cow != leg_win);
        }

        std::vector<int> leg_batch{-2, R, 1, 0};
        for (int i = 0; i < R; ++i) {
            leg_batch.push_back(rseq[(size_t) i]);
            leg_batch.push_back(rks[(size_t) i]);
        }
        CHECK(!is_indirect_step_wkey(leg_batch));
        CHECK(ind_step != leg_batch);
        CHECK(ind_step_cow != leg_batch);
        CHECK(ind_win != leg_batch);
        CHECK(ind_batch != leg_batch);
        CHECK(ind_batch_cow != leg_batch);
    }

    // Adversarial canonical wkey whose packed CoW bitmask equals kIndirectWkeySentinel (bits 3 and 31)
    // must NEVER be misclassified as an indirect step wkey.
    {
        std::vector<int> rseq32(32), rsnap32(32, -1), rks32(32, 1), counts32(32, 1);
        for (int i = 0; i < 32; ++i) rseq32[(size_t) i] = i;
        std::vector<uint8_t> cow_ind_bits(32, 0);
        cow_ind_bits[3] = 1;
        cow_ind_bits[31] = 1;
        const auto c_step = build_canon_step(32, 1, 0, false, 0, rks32, 0, rseq32, rsnap32, 0, &cow_ind_bits);
        const auto c_win = build_canon_win(32, 1, 1, rks32, 4, rseq32, counts32, &cow_ind_bits);
        CHECK(!is_indirect_step_wkey(c_step));
        CHECK(!is_indirect_step_wkey(c_win));
        CHECK(!is_indirect_step_wkey({}));
        CHECK(!is_indirect_step_wkey({1, 0, 0, kIndirectWkeySentinel, 0, 0, 0}));
    }
}

void test_indirect_draft_rows_env_and_gkey() {
    // Strictly Default-OFF parser: only exact "1" enables it.
    CHECK(!parse_cuda_draft_rows_graph_env(nullptr));
    CHECK(!parse_cuda_draft_rows_graph_env(""));
    CHECK(!parse_cuda_draft_rows_graph_env("0"));
    CHECK(!parse_cuda_draft_rows_graph_env("true"));
    CHECK(!parse_cuda_draft_rows_graph_env("10"));
    CHECK(!parse_cuda_draft_rows_graph_env(" 1"));
    CHECK(parse_cuda_draft_rows_graph_env("1"));

    // 2-arg backward compatibility (default tier_default = false):
    // when STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH is unset/off, stays OFF even when indirect_graph_on == true.
    CHECK(!resolve_cuda_draft_rows_graph_enabled(nullptr, /*indirect_graph_on=*/true));
    CHECK(!resolve_cuda_draft_rows_graph_enabled("", /*indirect_graph_on=*/true));
    CHECK(!resolve_cuda_draft_rows_graph_enabled("0", /*indirect_graph_on=*/true));
    // Requires cuda_indirect_graph_enabled() as prerequisite even when env == "1".
    CHECK(!resolve_cuda_draft_rows_graph_enabled("1", /*indirect_graph_on=*/false));
    // Active when BOTH STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH=1 AND indirect_graph_on == true.
    CHECK(resolve_cuda_draft_rows_graph_enabled("1", /*indirect_graph_on=*/true));

    // 3-arg tri-state with tier_default == true (verified sm120-96g-linux):
    CHECK(resolve_cuda_draft_rows_graph_enabled(nullptr, /*indirect_graph_on=*/true, /*tier_default=*/true));
    CHECK(resolve_cuda_draft_rows_graph_enabled("", /*indirect_graph_on=*/true, /*tier_default=*/true));
    CHECK(!resolve_cuda_draft_rows_graph_enabled("0", /*indirect_graph_on=*/true, /*tier_default=*/true));
    CHECK(!resolve_cuda_draft_rows_graph_enabled("false", /*indirect_graph_on=*/true, /*tier_default=*/true));
    CHECK(!resolve_cuda_draft_rows_graph_enabled("true", /*indirect_graph_on=*/true, /*tier_default=*/true));
    CHECK(resolve_cuda_draft_rows_graph_enabled("1", /*indirect_graph_on=*/true, /*tier_default=*/true));
    // Prerequisite indirect_graph_on == false always overrides both tier_default and explicit env.
    CHECK(!resolve_cuda_draft_rows_graph_enabled(nullptr, /*indirect_graph_on=*/false, /*tier_default=*/true));
    CHECK(!resolve_cuda_draft_rows_graph_enabled("1", /*indirect_graph_on=*/false, /*tier_default=*/true));
    CHECK(!resolve_cuda_draft_rows_graph_enabled(nullptr, /*indirect_graph_on=*/true, /*tier_default=*/false));
    CHECK(resolve_cuda_draft_rows_graph_enabled("1", /*indirect_graph_on=*/true, /*tier_default=*/false));

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || defined(__HIPCC__) || \
    defined(STRATA_HIP_GFX906) || defined(__HIP_PLATFORM_AMD__)
    {
        strata::poly::cuda_detail::CudaTierDefaults d{};
        d.cuda_indirect_graph = true;
        d.cuda_draft_rows_graph = true;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(d);
        CHECK(!cuda_draft_rows_graph_enabled());
        strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
    }
#else
    // Baseline tier stays OFF when STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH is not "1".
    const char* raw_dr = std::getenv("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH");
    if (!parse_cuda_draft_rows_graph_env(raw_dr)) CHECK(!cuda_draft_rows_graph_enabled());

    // Live tri-state and zero stale static caching across active tier and env changes.
    if (strata::poly::cuda_indirect_graph_env_state() < 0) {
        auto set_env_local = [](const char* k, const char* v) {
#if defined(_WIN32)
            _putenv_s(k, v ? v : "");
#else
            if (v) setenv(k, v, 1);
            else unsetenv(k);
#endif
        };
        const bool had_prev = (raw_dr != nullptr);
        const std::string prev = had_prev ? std::string(raw_dr) : std::string();
        set_env_local("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", nullptr);

        strata::poly::cuda_detail::CudaTierDefaults d{};
        d.cuda_indirect_graph = true;
        d.cuda_draft_rows_graph = true;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(d);
        CHECK(cuda_draft_rows_graph_enabled());
        set_env_local("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "0");
        CHECK(!cuda_draft_rows_graph_enabled());
        set_env_local("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "1");
        CHECK(cuda_draft_rows_graph_enabled());
        set_env_local("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", nullptr);
        CHECK(cuda_draft_rows_graph_enabled());

        d.cuda_indirect_graph = false;
        strata::poly::cuda_detail::set_active_cuda_tier_defaults(d);
        CHECK(!cuda_draft_rows_graph_enabled());
        set_env_local("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", "1");
        CHECK(!cuda_draft_rows_graph_enabled());

        strata::poly::cuda_detail::reset_active_cuda_tier_defaults();
        if (had_prev) set_env_local("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", prev.c_str());
        else set_env_local("STRATA_POLY_CUDA_DRAFT_ROWS_GRAPH", nullptr);
    }
#endif

    // Store-only mode (out == nullptr): mode=2, 5 ints, completely independent of rows[i].seq,
    // out_h, max_room_key, and any_cow.
    const auto store_a = make_indirect_draft_rows_gkey(false, false, 12, 0, 0, 0, false);
    const auto store_b = make_indirect_draft_rows_gkey(false, true, 12, 0, 0, 7, true);
    CHECK(store_a == store_b);
    CHECK(store_a.size() == 5u);
    CHECK(store_a[0] == 0);
    CHECK(store_a[1] == 12);
    CHECK(store_a[4] == 2);

    // Store-only sensitivity to m, head_tag, head_rows_tag.
    CHECK(make_indirect_draft_rows_gkey(false, false, 11, 0, 0, 0, false) != store_a);
    CHECK(make_indirect_draft_rows_gkey(false, false, 12, 1, 0, 0, false) != store_a);
    CHECK(make_indirect_draft_rows_gkey(false, false, 12, 0, 32768, 0, false) != store_a);

    // Output mode (out != nullptr): mode=2, 7 ints, omits rows[i].seq but distinguishes
    // out_h, m, head_tag, head_rows_tag, max_room_key, and any_cow.
    const auto out_base = make_indirect_draft_rows_gkey(true, false, 16, 2, 32768, 3, false);
    CHECK(out_base.size() == 7u);
    CHECK(out_base[0] == 1);
    CHECK(out_base[1] == 16);
    CHECK(out_base[2] == 2);
    CHECK(out_base[3] == 32768);
    CHECK(out_base[4] == 2);
    CHECK(out_base[5] == 3);
    CHECK(out_base[6] == 0);

    const auto out_h_key = make_indirect_draft_rows_gkey(true, true, 16, 2, 32768, 3, false);
    CHECK(out_h_key[0] == 2);
    CHECK(out_h_key != out_base);
    CHECK(make_indirect_draft_rows_gkey(false, false, 16, 2, 32768, 3, false) != out_base);
    CHECK(make_indirect_draft_rows_gkey(true, false, 15, 2, 32768, 3, false) != out_base);
    CHECK(make_indirect_draft_rows_gkey(true, false, 16, 1, 32768, 3, false) != out_base);
    CHECK(make_indirect_draft_rows_gkey(true, false, 16, 2, 65536, 3, false) != out_base);
    CHECK(make_indirect_draft_rows_gkey(true, false, 16, 2, 32768, 4, false) != out_base);
    const auto out_cow = make_indirect_draft_rows_gkey(true, false, 16, 2, 32768, 3, true);
    CHECK(out_cow != out_base);
    CHECK(out_cow[6] == 1);

    // Arbitrary sequence subsets of the same cardinality m map to the same indirect draft key,
    // and never collide with legacy mode 0 (per-row seq+head_key) or mode 1 (canonical max_rk+seq).
    for (int m = 1; m <= 32; ++m) {
        for (int out_code = 0; out_code <= 2; ++out_code) {
            const bool has_out = (out_code > 0);
            const bool has_out_h = (out_code == 2);
            const int head_tag = has_out ? 2 : 0;
            const int head_rows_tag = has_out ? 32768 : 0;
            const int max_rk = has_out ? 4 : 0;

            std::vector<int> leg_mode1{out_code, m, head_tag, head_rows_tag, 1, max_rk};
            std::vector<int> leg_mode0{out_code, m, head_tag, head_rows_tag, 0};
            for (int i = 0; i < m; ++i) {
                leg_mode1.push_back(i);
                leg_mode0.push_back(i);
                leg_mode0.push_back(max_rk);
            }

            for (bool cow : {false, true}) {
                const auto ind = make_indirect_draft_rows_gkey(has_out, has_out_h, m, head_tag, head_rows_tag, max_rk,
                                                               cow);
                CHECK(ind != leg_mode1);
                CHECK(ind != leg_mode0);
            }
        }
    }
}

void test_gdn_zero_copy_snap_env_and_ro_refresh() {
    using strata::poly::cuda_gdn_zero_copy_snap_enabled;
    using strata::poly::cuda_gdn_zero_copy_snap_override;
    using strata::poly::gdn_ro_refresh_needed;
    using strata::poly::parse_cuda_gdn_zero_copy_snap_env;
    using strata::poly::rebuild_gdn_ro_table;

    // Exact "1" parser checks
    CHECK(!parse_cuda_gdn_zero_copy_snap_env(nullptr));
    CHECK(!parse_cuda_gdn_zero_copy_snap_env(""));
    CHECK(!parse_cuda_gdn_zero_copy_snap_env("0"));
    CHECK(!parse_cuda_gdn_zero_copy_snap_env("1 "));
    CHECK(!parse_cuda_gdn_zero_copy_snap_env(" 1"));
    CHECK(!parse_cuda_gdn_zero_copy_snap_env("10"));
    CHECK(!parse_cuda_gdn_zero_copy_snap_env("true"));
    CHECK(!parse_cuda_gdn_zero_copy_snap_env("yes"));
    CHECK(parse_cuda_gdn_zero_copy_snap_env("1"));

#if defined(STRATA_GPU_METAL) || defined(STRATA_GPU_SYCL) || defined(STRATA_USE_HIP) || \
    defined(__HIP_PLATFORM_AMD__) || defined(__HIPCC__)
    CHECK(!cuda_gdn_zero_copy_snap_enabled());
    cuda_gdn_zero_copy_snap_override(1);
    CHECK(!cuda_gdn_zero_copy_snap_enabled());
    cuda_gdn_zero_copy_snap_override(-1);
#else
    constexpr const char* kZcEnv = "STRATA_POLY_CUDA_GDN_ZERO_COPY_SNAP";
    const char* raw_zc = std::getenv(kZcEnv);
    CHECK(cuda_gdn_zero_copy_snap_enabled() == parse_cuda_gdn_zero_copy_snap_env(raw_zc));
    cuda_gdn_zero_copy_snap_override(1);
    CHECK(cuda_gdn_zero_copy_snap_enabled());
    cuda_gdn_zero_copy_snap_override(0);
    CHECK(!cuda_gdn_zero_copy_snap_enabled());
    cuda_gdn_zero_copy_snap_override(-1);
#endif

    // Dirty-refresh guard checks (never refreshes when clean, missing table, or capturing/recording)
    CHECK(!gdn_ro_refresh_needed(/*dirty=*/false, true, 30, false, false));
    CHECK(!gdn_ro_refresh_needed(true, /*has_table=*/false, 30, false, false));
    CHECK(!gdn_ro_refresh_needed(true, true, /*layer_count=*/0, false, false));
    CHECK(!gdn_ro_refresh_needed(true, true, 30, /*recording=*/true, false));
    CHECK(!gdn_ro_refresh_needed(true, true, 30, false, /*capturing=*/true));
    CHECK(gdn_ro_refresh_needed(true, true, 30, false, false));

    // Table pointer rebuild after a zero-copy sequence state swap
    struct FakeRoLayer {
        float* past;
        float* state;
        float* raw_qkv;
        float* qkv;
    };
    struct FakeOff {
        size_t past_off;
        size_t state_off;
    };
    float buf_s0[64]{}, buf_s1[64]{}, buf_s2[64]{}, buf_snap[64]{};
    float stash0[4]{}, stash1[4]{};
    const FakeRoLayer base[2] = {
        {buf_s0 + 2, buf_s0 + 10, stash0 + 0, stash0 + 2},
        {buf_s0 + 20, buf_s0 + 30, stash1 + 0, stash1 + 2},
    };
    const FakeOff offs[2] = {{2u, 10u}, {20u, 30u}};
    float* seq_bases[3] = {buf_s0, buf_s1, buf_s2};
    FakeRoLayer out[6]{};

    rebuild_gdn_ro_table(out, base, offs, 2, seq_bases, 3);
    CHECK(out[2].past == buf_s1 + 2 && out[2].state == buf_s1 + 10);
    CHECK(out[3].past == buf_s1 + 20 && out[3].state == buf_s1 + 30);

    // Swap seq 1 to buf_snap and rebuild: seq 1 updates, seq 0/2 and stash pointers stay exact.
    seq_bases[1] = buf_snap;
    rebuild_gdn_ro_table(out, base, offs, 2, seq_bases, 3);
    CHECK(out[0].past == buf_s0 + 2 && out[0].state == buf_s0 + 10);
    CHECK(out[1].past == buf_s0 + 20 && out[1].state == buf_s0 + 30);
    CHECK(out[2].past == buf_snap + 2 && out[2].state == buf_snap + 10);
    CHECK(out[3].past == buf_snap + 20 && out[3].state == buf_snap + 30);
    CHECK(out[4].past == buf_s2 + 2 && out[4].state == buf_s2 + 10);
    CHECK(out[5].past == buf_s2 + 20 && out[5].state == buf_s2 + 30);
    CHECK(out[2].raw_qkv == stash0 + 0 && out[2].qkv == stash0 + 2);
    CHECK(out[3].raw_qkv == stash1 + 0 && out[3].qkv == stash1 + 2);
}

}  // namespace

int main() {
    test_env_parser();
    test_enabled_guard();
    test_step_invariance_under_same_max_room();
    test_win_invariance_under_same_max_room();
    test_sensitivity();
    test_disjointness_from_legacy_and_between_modes();
    test_indirect_env_and_wkey();
    test_indirect_draft_rows_env_and_gkey();
    test_gdn_zero_copy_snap_env_and_ro_refresh();
    if (failures > 0) {
        std::fprintf(stderr, "canon_wkey_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("PASS canon_wkey_test\n");
    return 0;
}
