// src/poly/cuda_moe_agg_test.cpp - Host unit tests for pure C++17 cuda_moe_agg.hpp helpers.
#include "cuda_moe_agg.hpp"

#include <cstdio>
#include <cstdlib>
#include <map>
#include <set>
#include <vector>

namespace {

int g_checks = 0;
int g_failed = 0;

void check(bool ok, const char* msg) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::fprintf(stderr, "FAIL: %s\n", msg);
    }
}

void test_flag_parser() {
    using strata::poly::cuda_moe_agg_flag_on;
    using strata::poly::parse_cuda_agg_win_outer;

    check(!cuda_moe_agg_flag_on(nullptr), "flag nullptr -> false");
    check(!cuda_moe_agg_flag_on(""), "flag empty -> false");
    check(!cuda_moe_agg_flag_on("0"), "flag '0' -> false");
    check(cuda_moe_agg_flag_on("1"), "flag '1' -> true");
    check(!cuda_moe_agg_flag_on("2"), "flag '2' -> false");
    check(!cuda_moe_agg_flag_on("10"), "flag '10' -> false");
    check(!cuda_moe_agg_flag_on("true"), "flag 'true' -> false");
    check(!cuda_moe_agg_flag_on(" 1"), "flag ' 1' -> false");

    // STRATA_POLY_CUDA_AGG_WIN_OUTER parser
    check(parse_cuda_agg_win_outer(nullptr) == 0, "win_outer nullptr -> 0");
    check(parse_cuda_agg_win_outer("") == 0, "win_outer empty -> 0");
    check(parse_cuda_agg_win_outer("0") == 0, "win_outer '0' -> 0");
    check(parse_cuda_agg_win_outer("00") == 0, "win_outer '00' -> 0");
    check(parse_cuda_agg_win_outer("1") == 8192, "win_outer '1' -> 8192");
    check(parse_cuda_agg_win_outer("2048") == 2048, "win_outer '2048' -> 2048");
    check(parse_cuda_agg_win_outer("4096") == 4096, "win_outer '4096' -> 4096");
    check(parse_cuda_agg_win_outer("8192") == 8192, "win_outer '8192' -> 8192");
    check(parse_cuda_agg_win_outer("12288") == 12288, "win_outer '12288' -> 12288");
    check(parse_cuda_agg_win_outer("16384") == 16384, "win_outer '16384' -> 16384");
    check(parse_cuda_agg_win_outer("512") == 2048, "win_outer '512' clamped -> 2048");
    check(parse_cuda_agg_win_outer("2") == 2048, "win_outer '2' clamped -> 2048");
    check(parse_cuda_agg_win_outer("99999") == 16384, "win_outer '99999' clamped -> 16384");
    check(parse_cuda_agg_win_outer("999999999999999999999999") == 16384, "win_outer huge digits clamped -> 16384");
    check(parse_cuda_agg_win_outer("999999999999999999999999abc") == 0, "win_outer huge digits + garbage -> 0");
    check(parse_cuda_agg_win_outer("abc") == 0, "win_outer 'abc' -> 0");
    check(parse_cuda_agg_win_outer("-1") == 0, "win_outer '-1' -> 0");
    check(parse_cuda_agg_win_outer("-4096") == 0, "win_outer '-4096' -> 0");
    check(parse_cuda_agg_win_outer("+4096") == 0, "win_outer '+4096' -> 0");
    check(parse_cuda_agg_win_outer("4096x") == 0, "win_outer trailing garbage -> 0");
    check(parse_cuda_agg_win_outer(" 4096") == 0, "win_outer leading space -> 0");
    check(parse_cuda_agg_win_outer("4096 ") == 0, "win_outer trailing space -> 0");
}

void test_window_partitioning() {
    using namespace strata::poly;

    // Empty / null
    check(partition_cuda_agg_windows(nullptr, 4).empty(), "null pack_m -> empty");
    int dummy = 1024;
    check(partition_cuda_agg_windows(&dummy, 0).empty(), "n_packs=0 -> empty");

    // 4K: 4 x 1024 -> 1 window
    {
        const int pm[4] = {1024, 1024, 1024, 1024};
        const auto wins = partition_cuda_agg_windows(pm, 4);
        check(wins.size() == 1, "4x1024 -> 1 window");
        check(wins[0].p0 == 0 && wins[0].p1 == 4 && wins[0].tokens == 4096, "4x1024 window bounds");
    }

    // HTTP 4K chat prompt with trailing 5-token turn_at mark: 5 packs -> single window (Case A!)
    {
        const int pm[5] = {1024, 1024, 1024, 916, 5};
        const auto wins = partition_cuda_agg_windows(pm, 5);
        check(wins.size() == 1, "HTTP 4K 5-pack chat prompt -> 1 window");
        check(wins[0].p0 == 0 && wins[0].p1 == 5 && wins[0].tokens == 3993, "HTTP 4K 5-pack bounds");
    }

    // 7-pack mark split: 7 x 512 -> 2 windows, each <= 6 packs & <= 4096 tokens
    {
        const int pm[7] = {512, 512, 512, 512, 512, 512, 512};
        const auto wins = partition_cuda_agg_windows(pm, 7);
        check(wins.size() == 2, "7x512 -> 2 windows");
        check(wins[0].p0 == 0 && wins[0].p1 == 6 && wins[0].tokens == 3072, "7x512 win0");
        check(wins[1].p0 == 6 && wins[1].p1 == 7 && wins[1].tokens == 512, "7x512 win1");
        for (const auto& w : wins) {
            check(w.p1 - w.p0 <= kCudaAggMaxPacksPerWin && w.tokens <= kCudaAggMaxWindow,
                  "7x512 respects pack & token caps");
        }
    }

    // 64K: 64 x 1024 -> 16 windows
    {
        std::vector<int> pm(64, 1024);
        const auto wins = partition_cuda_agg_windows(pm.data(), 64);
        check(wins.size() == 16, "64x1024 -> 16 windows");
        int covered = 0;
        for (size_t i = 0; i < wins.size(); ++i) {
            check(wins[i].p0 == static_cast<int>(i * 4) && wins[i].p1 == static_cast<int>((i + 1) * 4),
                  "64x1024 window range");
            check(wins[i].tokens == 4096, "64x1024 window tokens");
            covered += wins[i].tokens;
        }
        check(covered == 65536, "64x1024 total covered");
    }

    // Oversized single pack (> 4096) forms its own 1-pack window
    {
        const int pm[4] = {1024, 5000, 1024, 1024};
        const auto wins = partition_cuda_agg_windows(pm, 4);
        check(wins.size() == 3, "oversized pack -> 3 windows");
        check(wins[0].p0 == 0 && wins[0].p1 == 1 && wins[0].tokens == 1024, "oversized win0");
        check(wins[1].p0 == 1 && wins[1].p1 == 2 && wins[1].tokens == 5000, "oversized win1");
        check(wins[2].p0 == 2 && wins[2].p1 == 4 && wins[2].tokens == 2048, "oversized win2");
    }

    // Window-Outer multi-pack partitioning with 768-token packs at W=8192 and W=12288 (32K=43 packs, 64K=84 packs)
    const auto verify_win_outer_partition = [&](int n_packs, int pack_tokens, int tail_tokens, int W,
                                                int expected_full_packs) {
        std::vector<int> pm(static_cast<size_t>(n_packs), pack_tokens);
        if (tail_tokens > 0 && n_packs > 0) pm.back() = tail_tokens;
        int expected_total = 0;
        for (int m : pm) expected_total += m;
        const int max_packs = std::max(kCudaAggMaxPacksPerWin, (W + 255) / 256);
        const auto wins = partition_cuda_agg_windows(pm.data(), n_packs, W, max_packs);
        check(!wins.empty(), "win_outer partition non-empty");
        check(wins.front().p0 == 0 && wins.back().p1 == n_packs, "win_outer exact pack coverage [0, n_packs)");
        int covered_tokens = 0;
        int covered_packs = 0;
        for (size_t i = 0; i < wins.size(); ++i) {
            const auto& w = wins[i];
            if (i > 0) check(w.p0 == wins[i - 1].p1, "win_outer windows contiguous");
            const int wp = w.p1 - w.p0;
            check(wp >= 1 && wp <= max_packs, "win_outer pack count within [1, max_packs]");
            check(w.tokens > 0 && w.tokens <= W, "win_outer token count within (0, W]");
            int sum_w = 0;
            for (int p = w.p0; p < w.p1; ++p) sum_w += pm[static_cast<size_t>(p)];
            check(sum_w == w.tokens, "win_outer window token sum exact");
            if (i + 1 < wins.size()) {
                check(wp == expected_full_packs, "win_outer full window packs exact");
            }
            covered_tokens += w.tokens;
            covered_packs += wp;
        }
        check(covered_tokens == expected_total, "win_outer total tokens conserved");
        check(covered_packs == n_packs, "win_outer total packs conserved");
    };
    // 32K (43 packs of 768, last pack 512 -> 32768 tokens) at W=8192 (10 packs/win = 7680) and W=12288 (16 packs/win)
    verify_win_outer_partition(43, 768, 512, 8192, 10);
    verify_win_outer_partition(43, 768, 512, 12288, 16);
    // 64K (84 packs of 768 -> 64512 tokens) at W=8192 (10 packs/win) and W=12288 (16 packs/win)
    verify_win_outer_partition(84, 768, 768, 8192, 10);
    verify_win_outer_partition(84, 768, 768, 12288, 16);
}

void test_coarse_subbatches() {
    using namespace strata::poly;

    // Empty / zero-count inputs
    check(plan_cuda_agg_subbatches({}, 8192).empty(), "empty entries -> empty subbatches");
    check(plan_cuda_agg_subbatches({{0, 0, 0}, {1, -5, 1}}, 8192).empty(), "zero/neg counts -> empty");
    check(plan_cuda_agg_subbatches({{0, 10, 0}}, 0).empty(), "rr_cap=0 -> empty");

    // Zipf skew + >128 2x ratio guard + <=128 greedy packing + huge expert > rr_cap slicing
    const int rr_cap = 256;
    std::vector<CudaAggExpertEntry> entries = {
        {10, 600, 100},  // > rr_cap: sliced into 256, 256, 88 (3 dedicated sub-batches)
        {3, 240, 30},    // >128: max_rows=240; next 150 exceeds rr_cap (390 > 256)
        {4, 150, 40},    // >128: max_rows=150; next 70 has 150 > 2*70 -> splits!
        {5, 70, 50},     // <=128: packs greedily with 60, 40, 20, 10, 10 (total=210 <= 256)
        {6, 60, 60},
        {8, 40, 80},
        {9, 20, 90},
        {2, 10, 20},
        {1, 10, 10},     // tie-break by expert_id: 1 before 2
    };
    const auto sbs = plan_cuda_agg_subbatches(entries, rr_cap);
    check(!sbs.empty(), "skewed entries produce subbatches");

    std::map<int32_t, std::vector<std::pair<int, int>>> seen;
    int total_rows_out = 0;
    for (const auto& sb : sbs) {
        check(sb.total_rows > 0 && sb.total_rows <= rr_cap, "subbatch total_rows within [1, rr_cap]");
        int sum = 0;
        int mx = 0;
        int mn = rr_cap + 1;
        for (const auto& sl : sb.slices) {
            check(sl.len > 0 && sl.len <= rr_cap, "slice len within [1, rr_cap]");
            sum += sl.len;
            mx = std::max(mx, sl.len);
            mn = std::min(mn, sl.len);
            seen[sl.expert_id].push_back({sl.row_offset, sl.len});
        }
        check(sum == sb.total_rows, "subbatch total_rows matches sum of slices");
        check(mx == sb.max_rows, "subbatch max_rows matches max slice");
        if (mx > 128) {
            check(mx <= 2 * mn, "coarse ratio invariant: max_rows <= 2 * min_rows when max_rows > 128");
        }
        total_rows_out += sum;
    }

    int total_rows_in = 0;
    for (const auto& e : entries) {
        total_rows_in += e.count;
        auto& vec = seen[e.expert_id];
        std::sort(vec.begin(), vec.end());
        int cursor = 0;
        for (const auto& [off, len] : vec) {
            check(off == cursor, "expert slices contiguous from 0");
            cursor += len;
        }
        check(cursor == e.count, "expert total rows 100% preserved");
    }
    check(total_rows_out == total_rows_in, "total rows preserved across all subbatches");

    // Verify huge expert 10 produced 3 dedicated 1-slice subbatches: 256, 256, 88
    check(sbs.size() >= 3 && sbs[0].slices.size() == 1 && sbs[0].slices[0].expert_id == 10 &&
              sbs[0].slices[0].row_offset == 0 && sbs[0].slices[0].len == 256,
          "huge expert chunk 0");
    check(sbs[1].slices.size() == 1 && sbs[1].slices[0].expert_id == 10 && sbs[1].slices[0].row_offset == 256 &&
              sbs[1].slices[0].len == 256,
          "huge expert chunk 1");
    check(sbs[2].slices.size() == 1 && sbs[2].slices[0].expert_id == 10 && sbs[2].slices[0].row_offset == 512 &&
              sbs[2].slices[0].len == 88,
          "huge expert chunk 2");

    // Verify <=128 entries packed into one compact sub-batch with tie-break (1 before 2)
    const auto& last_sb = sbs.back();
    check(last_sb.slices.size() == 6 && last_sb.total_rows == 210 &&
              last_sb.slices[4].expert_id == 1 && last_sb.slices[5].expert_id == 2,
          "<=128 experts packed into 1 sub-batch with expert_id tie-break");

    // Realistic 256-expert 4K window (32,768 total rows, Zipf-skewed, rr_cap=8192) -> compact <= 6 sub-batches!
    std::vector<CudaAggExpertEntry> win4k;
    win4k.reserve(256);
    int rem = 4096 * 8;
    for (int e = 0; e < 256; ++e) {
        const int c = (e < 16) ? 320 : (e < 64) ? 180 : (e < 160) ? 110 : 88;
        const int take = (e == 255) ? std::max(1, rem) : std::min(c, std::max(1, rem - (255 - e)));
        win4k.push_back({e, take, e});
        rem -= take;
    }
    const auto sbs_4k = plan_cuda_agg_subbatches(win4k, 8192);
    check(sbs_4k.size() <= 6, "256-expert 4K window packs into <= 6 sub-batches");
    int sum_4k = 0;
    for (const auto& sb : sbs_4k) {
        check(sb.total_rows <= 8192, "4K window subbatch <= rr_cap");
        int mn = 8192;
        for (const auto& sl : sb.slices) mn = std::min(mn, sl.len);
        if (sb.max_rows > 128) check(sb.max_rows <= 2 * mn, "4K window >128 ratio invariant");
        sum_4k += sb.total_rows;
    }
    check(sum_4k == 4096 * 8, "4K window 100% rows preserved");
}

void test_out_sync_helper() {
    using strata::poly::cuda_agg_needs_out_sync;

    // Non-final turns always need out-sync (D2H + ring slot release).
    check(cuda_agg_needs_out_sync(0, 2, 0, 5), "non-final turn needs out sync");
    check(cuda_agg_needs_out_sync(39, 41, 63, 64), "penultimate turn last pack needs out sync");

    // Final turn with n_packs <= 6: no ring slot is reused on the final turn.
    for (int p = 0; p < 6; ++p) {
        check(!cuda_agg_needs_out_sync(40, 41, p, 6), "final turn n_packs=6 never reuses slots");
    }

    // Final turn with n_packs = 7: pack 0 reuses slot for pack 6; packs 1..6 do not.
    check(cuda_agg_needs_out_sync(0, 1, 0, 7), "final turn n_packs=7 pack 0 needs out sync");
    for (int p = 1; p < 7; ++p) {
        check(!cuda_agg_needs_out_sync(0, 1, p, 7), "final turn n_packs=7 packs 1..6 need no out sync");
    }

    // Final turn with n_packs = 64: packs 0..57 need out sync; packs 58..63 do not.
    check(cuda_agg_needs_out_sync(40, 41, 57, 64), "final turn n_packs=64 pack 57 needs out sync");
    check(!cuda_agg_needs_out_sync(40, 41, 58, 64), "final turn n_packs=64 pack 58 needs no out sync");
}

void test_ring_disjointness_exhaustive() {
    using namespace strata::poly;

    auto verify_ring = [&](const std::vector<int>& pm, int turns, bool mix_non_moe) {
        const int n_packs = static_cast<int>(pm.size());
        const auto wins = partition_cuda_agg_windows(pm.data(), n_packs);
        if (wins.size() <= 1) return;

        const int64_t total_seq = static_cast<int64_t>(turns) * n_packs;
        int64_t next_fetch_seq = 0;
        int64_t d2h_queued_seq = 0;

        int64_t slot_owner[kCudaAggRingSlots];
        bool ev_out_synced[kCudaAggRingSlots];
        for (int s = 0; s < kCudaAggRingSlots; ++s) {
            slot_owner[s] = -1;
            ev_out_synced[s] = true;
        }

        auto kick_fetch = [&](int64_t limit_seq, int cur_turn, int cur_win_p0, bool phase_b) {
            const int64_t cap = std::min(limit_seq, total_seq);
            while (next_fetch_seq < cap) {
                const int fk = static_cast<int>(next_fetch_seq / n_packs);
                const int fp = static_cast<int>(next_fetch_seq % n_packs);
                if (next_fetch_seq >= d2h_queued_seq + kCudaAggRingSlots) break;
                if (phase_b && fk > cur_turn &&
                    !cuda_agg_can_prefetch_next_layer(fp, cur_win_p0, cur_turn, turns)) {
                    break;
                }
                const int s = cuda_agg_ring_slot(fk, n_packs, fp);
                if (!ev_out_synced[s]) {
                    check(false, "ring WAR hazard: rs_ H2D overwrote slot without ev_agg_out_[s] sync");
                    return;
                }
                if (slot_owner[s] >= 0 && slot_owner[s] >= d2h_queued_seq) {
                    check(false, "ring WAR violation: prefetch overwrote active slot");
                    return;
                }
                if (fk > 0) {
                    const int64_t prev_turn_seq = static_cast<int64_t>(fk - 1) * n_packs + fp;
                    if (prev_turn_seq >= d2h_queued_seq) {
                        check(false, "layer-boundary race: H2D(k+1, p) before D2H(k, p)");
                        return;
                    }
                }
                slot_owner[s] = next_fetch_seq;
                ++next_fetch_seq;
            }
        };

        kick_fetch(2, 0, 0, false);
        for (int k = 0; k < turns; ++k) {
            const bool is_non_moe = mix_non_moe && (k == 0 || k == turns - 1 || (k % 5) == 0);
            if (is_non_moe) {
                for (int p = 0; p < n_packs; ++p) {
                    const int64_t cur_seq = static_cast<int64_t>(k) * n_packs + p;
                    const int s = cuda_agg_ring_slot(k, n_packs, p);
                    if (slot_owner[s] != cur_seq) {
                        check(false, "non-MoE turn slot did not hold expected pack");
                        return;
                    }
                    ev_out_synced[s] = false;
                    kick_fetch(cur_seq + 3, k, p, true);
                    if (cuda_agg_needs_out_sync(k, turns, p, n_packs)) {
                        ev_out_synced[s] = true;
                    }
                    d2h_queued_seq = cur_seq + 1;
                    kick_fetch(cur_seq + 3, k, p + 1, false);
                }
                continue;
            }
            for (size_t wi = 0; wi < wins.size(); ++wi) {
                const auto& w = wins[wi];
                const int64_t win_seq0 = static_cast<int64_t>(k) * n_packs + w.p0;
                const int64_t win_seq1 = static_cast<int64_t>(k) * n_packs + w.p1;

                std::set<int> active_slots;
                for (int p = w.p0; p < w.p1; ++p) {
                    const int64_t cur_seq = static_cast<int64_t>(k) * n_packs + p;
                    const int s = cuda_agg_ring_slot(k, n_packs, p);
                    if (slot_owner[s] != cur_seq) {
                        check(false, "Phase A slot did not hold expected pack");
                        return;
                    }
                    ev_out_synced[s] = false;
                    active_slots.insert(s);
                    kick_fetch(std::min(win_seq1, cur_seq + 3), k, w.p0, false);
                }

                const int64_t before_b = next_fetch_seq;
                kick_fetch(std::min(win_seq1 + 2, win_seq0 + kCudaAggRingSlots), k, w.p0, true);
                for (int64_t seq = before_b; seq < next_fetch_seq; ++seq) {
                    const int fk = static_cast<int>(seq / n_packs);
                    const int fp = static_cast<int>(seq % n_packs);
                    const int ps = cuda_agg_ring_slot(fk, n_packs, fp);
                    if (active_slots.count(ps) != 0) {
                        check(false, "Phase B prefetch collided with active window slot");
                        return;
                    }
                }

                for (int p = w.p0; p < w.p1; ++p) {
                    const int64_t cur_seq = static_cast<int64_t>(k) * n_packs + p;
                    const int s = cuda_agg_ring_slot(k, n_packs, p);
                    if (slot_owner[s] != cur_seq) {
                        check(false, "Phase C active slot was clobbered");
                        return;
                    }
                    if (cuda_agg_needs_out_sync(k, turns, p, n_packs)) {
                        ev_out_synced[s] = true;
                    }
                }
                d2h_queued_seq = win_seq1;
                kick_fetch(win_seq1 + 2, k, w.p1, false);
            }
        }
        if (next_fetch_seq != total_seq || d2h_queued_seq != total_seq) {
            check(false, "ring simulation did not process all (turn, pack) pairs");
        }
    };

    // Explicit final-turn WAR verification for n_packs > 6 across turns = 1, 2, 41 (MoE & non-MoE final turns)
    for (int np : {7, 8, 12, 32, 64}) {
        const std::vector<int> pm(static_cast<size_t>(np), 1024);
        for (int t : {1, 2, 41}) {
            verify_ring(pm, t, /*mix_non_moe=*/false);
            verify_ring(pm, t, /*mix_non_moe=*/true);
        }
    }

    // Exhaustively test ALL n_packs in [2..65] and ALL turns in [1..42]
    for (int n_packs = 2; n_packs <= 65; ++n_packs) {
        const std::vector<int> pm(static_cast<size_t>(n_packs), n_packs <= 4 ? 3000 : 1024);
        for (int turns = 1; turns <= 42; ++turns) {
            verify_ring(pm, turns, /*mix_non_moe=*/(turns == 41 || turns == 7));
        }
    }
    // Uneven & full-6-pack window cases (max_packs = 6 with 6-slot ring)
    verify_ring({4096, 1024, 1024, 1024, 1024}, 41, true);
    verify_ring({1024, 4096, 1024, 1024, 1024, 512}, 41, true);
    verify_ring({2048, 2048, 2048}, 41, true);
    verify_ring({600, 600, 600, 600, 600, 600, 1024, 1024, 1024, 1024}, 41, false);
    verify_ring({600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600, 600}, 41, true);
    check(true, "6-slot monotonic ring disjointness + final-turn ev_out_synced across n_packs=[2..65], turns=[1..42]");
}

void test_vram_layout_alignment() {
    using namespace strata::poly;

    const size_t part_floats = 4u * 1024u * 2048u;  // 32 MiB/slot
    const size_t xq_bytes = 4096u * 2048u * 2u + 4096u * 4u;

    // Single-window 4K (4 packs -> 2 extra r slots)
    const auto L4k = compute_cuda_agg_vram_layout(4096, 2048, 4, 8, 256, 8192, 128, xq_bytes,
                                                  /*single_window=*/true, /*n_packs=*/4, part_floats);
    check(L4k.extra_r_slots == 2, "4K single-window extra_r_slots == 2");
    check(L4k.bytes_r == 2u * part_floats * sizeof(float), "4K bytes_r exact");
    check((L4k.off_r % 256) == 0 && (L4k.off_xq % 256) == 0 && (L4k.off_fo % 256) == 0 &&
              (L4k.off_tail % 256) == 0 && (L4k.off_d_ids % 256) == 0 && (L4k.off_d_wts % 256) == 0 &&
              (L4k.off_d_tab % 256) == 0 && (L4k.total_bytes % 256) == 0,
          "4K layout all 256-byte aligned");
    check(L4k.off_r + L4k.bytes_r <= L4k.off_xq &&
              L4k.off_xq + L4k.bytes_xq <= L4k.off_fo &&
              L4k.off_fo + L4k.bytes_fo <= L4k.off_tail &&
              L4k.off_tail + L4k.bytes_tail <= L4k.off_d_ids &&
              L4k.off_d_ids + L4k.bytes_d_ids <= L4k.off_d_wts &&
              L4k.off_d_wts + L4k.bytes_d_wts <= L4k.off_d_tab &&
              L4k.off_d_tab + L4k.bytes_d_tab <= L4k.total_bytes,
          "4K layout sections non-overlapping and contained in total_bytes");
    check(L4k.tab_slot_bytes > 0 && (L4k.tab_slot_bytes % 256) == 0, "tab_slot_bytes > 0 and 256B aligned");
    check(L4k.bytes_d_tab == static_cast<size_t>(kCudaAggTabSlots) * L4k.tab_slot_bytes,
          "bytes_d_tab == kCudaAggTabSlots * tab_slot_bytes");

    // Single-window 2 packs -> 0 extra r slots
    const auto L2p = compute_cuda_agg_vram_layout(2048, 2048, 0, 8, 256, 8192, 128, xq_bytes / 2,
                                                  /*single_window=*/true, /*n_packs=*/2, part_floats);
    check(L2p.extra_r_slots == 0 && L2p.bytes_r == 0 && L2p.bytes_tail == 0,
          "2-pack single-window has 0 extra_r_slots and 0 tail bytes");

    // Multi-window 64K -> 4 extra r slots (kCudaAggRingSlots - 2), off_xn == 0, bytes_xn == 0
    const auto L64k = compute_cuda_agg_vram_layout(4096, 2048, 4, 8, 256, 8192, 128, xq_bytes,
                                                   /*single_window=*/false, /*n_packs=*/64, part_floats);
    check(L64k.extra_r_slots == 4, "multi-window extra_r_slots == 4");
    check(L64k.bytes_r == 4u * part_floats * sizeof(float), "multi-window bytes_r == 4 slots");
    check(L64k.off_xn == 0 && L64k.bytes_xn == 0, "legacy multi-window has off_xn == 0 && bytes_xn == 0");
    check(L64k.total_bytes > L4k.total_bytes, "multi-window total_bytes > 4K total_bytes");

    // Window-Outer with need_xn_buf=false (e.g. W=8192, 8 x 1024 packs, dx_cap=8192 -> reuses dx_)
    const size_t xq_bytes_8k = 8192u * 2048u * 2u + 8192u * 4u;
    const auto Lwo_no_xn = compute_cuda_agg_vram_layout(8192, 2048, 4, 8, 256, 8192, 128, xq_bytes_8k,
                                                        /*single_window=*/false, /*max_win_packs=*/8, part_floats,
                                                        /*win_outer=*/true, /*need_xn_buf=*/false);
    check(Lwo_no_xn.extra_r_slots == 6, "win_outer 8-pack extra_r_slots == max(0, 8 - 2) == 6");
    check(Lwo_no_xn.bytes_r == 6u * part_floats * sizeof(float), "win_outer 8-pack bytes_r exact");
    check(Lwo_no_xn.off_xn == 0 && Lwo_no_xn.bytes_xn == 0, "win_outer need_xn_buf=false -> off_xn==0, bytes_xn==0");
    check((Lwo_no_xn.off_r % 256) == 0 && (Lwo_no_xn.off_xq % 256) == 0 && (Lwo_no_xn.off_fo % 256) == 0 &&
              (Lwo_no_xn.off_tail % 256) == 0 && (Lwo_no_xn.off_d_ids % 256) == 0 &&
              (Lwo_no_xn.off_d_wts % 256) == 0 && (Lwo_no_xn.off_d_tab % 256) == 0 &&
              (Lwo_no_xn.total_bytes % 256) == 0,
          "win_outer need_xn_buf=false all 256-byte aligned");
    check(Lwo_no_xn.off_r + Lwo_no_xn.bytes_r <= Lwo_no_xn.off_xq &&
              Lwo_no_xn.off_xq + Lwo_no_xn.bytes_xq <= Lwo_no_xn.off_fo &&
              Lwo_no_xn.off_fo + Lwo_no_xn.bytes_fo <= Lwo_no_xn.off_tail &&
              Lwo_no_xn.off_tail + Lwo_no_xn.bytes_tail <= Lwo_no_xn.off_d_ids &&
              Lwo_no_xn.off_d_ids + Lwo_no_xn.bytes_d_ids <= Lwo_no_xn.off_d_wts &&
              Lwo_no_xn.off_d_wts + Lwo_no_xn.bytes_d_wts <= Lwo_no_xn.off_d_tab &&
              Lwo_no_xn.off_d_tab + Lwo_no_xn.bytes_d_tab <= Lwo_no_xn.total_bytes,
          "win_outer need_xn_buf=false sections non-overlapping");

    // Window-Outer with need_xn_buf=true (e.g. W=12288, 16 x 768 packs, dx_cap=6144 -> allocates off_xn/bytes_xn)
    const int max_win_12k = 12288;
    const int n_embd = 2048;
    const size_t xq_bytes_12k = static_cast<size_t>(max_win_12k) * static_cast<size_t>(n_embd) * 2u +
                                static_cast<size_t>(max_win_12k) * 4u;
    const auto Lwo_12k_no_xn = compute_cuda_agg_vram_layout(max_win_12k, n_embd, 4, 8, 256, 6144, 128, xq_bytes_12k,
                                                            /*single_window=*/false, /*max_win_packs=*/16, part_floats,
                                                            /*win_outer=*/true, /*need_xn_buf=*/false);
    const auto Lwo_xn = compute_cuda_agg_vram_layout(max_win_12k, n_embd, 4, 8, 256, 6144, 128, xq_bytes_12k,
                                                     /*single_window=*/false, /*max_win_packs=*/16, part_floats,
                                                     /*win_outer=*/true, /*need_xn_buf=*/true);
    const size_t expect_xn_bytes = static_cast<size_t>(max_win_12k) * static_cast<size_t>(n_embd) * sizeof(float);
    check(Lwo_xn.extra_r_slots == 14, "win_outer 16-pack extra_r_slots == max(0, 16 - 2) == 14");
    check(Lwo_xn.bytes_r == 14u * part_floats * sizeof(float), "win_outer 16-pack bytes_r exact");
    check(Lwo_xn.bytes_xn == expect_xn_bytes, "win_outer need_xn_buf=true bytes_xn == max_win*n_embd*4");
    check((Lwo_xn.off_xn % 256) == 0 && (Lwo_xn.total_bytes % 256) == 0, "win_outer off_xn & total_bytes 256B aligned");
    check(Lwo_xn.off_r + Lwo_xn.bytes_r <= Lwo_xn.off_xq &&
              Lwo_xn.off_xq + Lwo_xn.bytes_xq <= Lwo_xn.off_fo &&
              Lwo_xn.off_fo + Lwo_xn.bytes_fo <= Lwo_xn.off_tail &&
              Lwo_xn.off_tail + Lwo_xn.bytes_tail <= Lwo_xn.off_d_ids &&
              Lwo_xn.off_d_ids + Lwo_xn.bytes_d_ids <= Lwo_xn.off_d_wts &&
              Lwo_xn.off_d_wts + Lwo_xn.bytes_d_wts <= Lwo_xn.off_d_tab &&
              Lwo_xn.off_d_tab + Lwo_xn.bytes_d_tab <= Lwo_xn.off_xn &&
              Lwo_xn.off_xn + Lwo_xn.bytes_xn <= Lwo_xn.total_bytes,
          "win_outer need_xn_buf=true all sections non-overlapping and contained in total_bytes");
    check(Lwo_xn.total_bytes >= Lwo_12k_no_xn.total_bytes + expect_xn_bytes,
          "win_outer need_xn_buf=true grows total_bytes by at least bytes_xn");

    // Window-Outer with 2-pack window -> 0 extra_r_slots
    const auto Lwo_2p = compute_cuda_agg_vram_layout(2048, n_embd, 0, 8, 256, 8192, 128, xq_bytes / 2,
                                                     /*single_window=*/false, /*max_win_packs=*/2, part_floats,
                                                     /*win_outer=*/true, /*need_xn_buf=*/false);
    check(Lwo_2p.extra_r_slots == 0 && Lwo_2p.bytes_r == 0 && Lwo_2p.bytes_xn == 0,
          "win_outer 2-pack window has 0 extra_r_slots and 0 bytes_xn");

    // W=2048 Window-Outer reservation max(wo, lo) must never under-reserve below the 4096 Layer-Outer fallback
    {
        const int wo_cap = parse_cuda_agg_win_outer("2048");
        const int rows = 1024;
        const int max_win_rows = 2048;
        const int max_win_packs = 2;
        const int64_t dx_cap = static_cast<int64_t>(rows) * 8;
        const auto xq_for = [&](int w) -> size_t {
            return static_cast<size_t>(w) * static_cast<size_t>(n_embd) * 2u + static_cast<size_t>(w) * 4u;
        };
        const auto lay = compute_cuda_agg_vram_layout(max_win_rows, n_embd, 4, 8, 256, 8192, 128, xq_for(max_win_rows),
                                                      /*single_window=*/false, max_win_packs, part_floats,
                                                      /*win_outer=*/true, /*need_xn_buf=*/false);
        const int most_win_wo = std::max({max_win_rows, kCudaAggMaxWindow, wo_cap, rows});
        const int most_packs = std::max({max_win_packs, (wo_cap + 255) / 256, kCudaAggRingSlots});
        const bool most_need_xn = static_cast<int64_t>(most_win_wo) > dx_cap;
        const auto most_lay_wo = compute_cuda_agg_vram_layout(most_win_wo, n_embd, 4, 8, 256, 8192, 128,
                                                              xq_for(most_win_wo), /*single_window=*/false, most_packs,
                                                              part_floats, /*win_outer=*/true, most_need_xn);
        const int most_win_lo = std::max({max_win_rows, kCudaAggMaxWindow, rows});
        const auto most_lay_lo = compute_cuda_agg_vram_layout(most_win_lo, n_embd, 4, 8, 256, 8192, 128,
                                                              xq_for(most_win_lo), /*single_window=*/false,
                                                              kCudaAggRingSlots, part_floats, /*win_outer=*/false,
                                                              /*need_xn_buf=*/false);
        const size_t reserved_most = std::max({lay.total_bytes, most_lay_wo.total_bytes, most_lay_lo.total_bytes});
        const auto fallback_lo_4k = compute_cuda_agg_vram_layout(kCudaAggMaxWindow, n_embd, 4, 8, 256, 8192, 128,
                                                                 xq_for(kCudaAggMaxWindow), /*single_window=*/false,
                                                                 /*max_win_packs=*/4, part_floats, /*win_outer=*/false,
                                                                 /*need_xn_buf=*/false);
        check(lay.total_bytes < fallback_lo_4k.total_bytes, "W=2048 live layout < 4096 Layer-Outer fallback");
        check(reserved_most >= fallback_lo_4k.total_bytes,
              "W=2048 Window-Outer VA reservation max(wo, lo) >= 4096 Layer-Outer fallback");
    }
}

}  // namespace

int main() {
    test_flag_parser();
    test_window_partitioning();
    test_coarse_subbatches();
    test_out_sync_helper();
    test_ring_disjointness_exhaustive();
    test_vram_layout_alignment();
    std::printf("poly_cuda_moe_agg_test: %d checks, %d failed\n", g_checks, g_failed);
    return g_failed ? 1 : 0;
}
