// src/poly/bco_fold_last_test.cpp - host-only tests for BCO final-token folding (bco_fold_last.hpp).
#include "bco_fold_last.hpp"

#include <algorithm>
#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using strata::poly::bco_fold_last_can_fit_logits;
using strata::poly::bco_fold_last_chunk_action;
using strata::poly::bco_fold_last_eligible;
using strata::poly::bco_fold_resolve_follower;
using strata::poly::bco_follower_fold_allowed;
using strata::poly::bco_follower_read_len;
using strata::poly::BcoFoldChunkAction;
using strata::poly::BcoFoldChunkCheck;
using strata::poly::BcoFoldLastPrereqs;
using strata::poly::BcoFoldResolveKind;
using strata::poly::BcoLogitsPool;

namespace {

int failures = 0;

void check(bool ok, const char* what, int line) {
    if (ok) return;
    std::fprintf(stderr, "bco_fold_last_test:%d: FAILED: %s\n", line, what);
    ++failures;
}
#define CHECK(x) check((x), #x, __LINE__)

BcoFoldLastPrereqs make_valid_prereqs() {
    BcoFoldLastPrereqs p{};
    p.env_enabled = true;
    p.decision_empty = true;
    p.admit_valid = true;
    p.prefill_only = false;
    p.ephemeral = false;
    p.pictures_empty = true;
    p.co_set_non_empty = true;
    p.any_co_non_exact = true;
    p.engine_co_reads = true;
    p.basinkv_paged = false;
    p.chunk_co = false;
    p.stable = false;
    p.bco_split_active = false;
    p.max_new = 1;
    p.prompt_len = 512;
    p.lead_resumed = 128;
    p.max_read = 8192;
    p.first_most = 2048;
    p.can_bco_read_with_logits = true;
    return p;
}

void test_eligible_happy_and_fail_closed() {
    // Happy path: partial resume.
    const BcoFoldLastPrereqs base = make_valid_prereqs();
    CHECK(bco_fold_last_eligible(base));

    // Happy path: lead_rem == 1 (only final token unread).
    {
        auto p = base;
        p.prompt_len = 128;
        p.lead_resumed = 127;
        CHECK(bco_fold_last_eligible(p));
    }

    // Happy path: cold prompt (lead_resumed == 0) at minimum prompt_len == 2.
    {
        auto p = base;
        p.prompt_len = 2;
        p.lead_resumed = 0;
        p.max_read = 2;
        p.first_most = 2;
        CHECK(bco_fold_last_eligible(p));
    }

    // Every single fail-closed prerequisite toggled independently.
    {
        auto p = base;
        p.env_enabled = false;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.decision_empty = false;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.admit_valid = false;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.prefill_only = true;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.ephemeral = true;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.pictures_empty = false;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.co_set_non_empty = false;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.any_co_non_exact = false;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.engine_co_reads = false;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.basinkv_paged = true;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.chunk_co = true;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.stable = true;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.bco_split_active = true;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.max_new = 0;
        CHECK(!bco_fold_last_eligible(p));
        p.max_new = 2;
        CHECK(!bco_fold_last_eligible(p));
        p.max_new = -1;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.prompt_len = 1;
        p.lead_resumed = 0;
        CHECK(!bco_fold_last_eligible(p));
        p.prompt_len = 0;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.lead_resumed = -1;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.lead_resumed = p.prompt_len;   // lead_rem == 0
        CHECK(!bco_fold_last_eligible(p));
        p.lead_resumed = p.prompt_len + 1;   // lead_rem < 0
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.max_read = (p.prompt_len - p.lead_resumed) - 1;
        CHECK(!bco_fold_last_eligible(p));
        p.max_read = 0;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.first_most = (p.prompt_len - p.lead_resumed) - 1;
        CHECK(!bco_fold_last_eligible(p));
        p.first_most = 0;
        CHECK(!bco_fold_last_eligible(p));
    }
    {
        auto p = base;
        p.can_bco_read_with_logits = false;
        CHECK(!bco_fold_last_eligible(p));
    }
}

void test_can_fit_logits() {
    // Qwen4-like shapes: 64 and 65 seqs with 4 HC streams, embd=2048, vocab=248320, wlogits_rows=65, rows=512.
    CHECK(bco_fold_last_can_fit_logits(/*next=*/false, /*split=*/false, /*draft=*/false, /*dump=*/false,
                                       /*co_reads=*/true, /*has_wlogits=*/true, /*total_seqs=*/64,
                                       /*wlogits_rows=*/65, /*rows=*/512, /*buf_rows=*/512,
                                       /*streams=*/4, /*n_embd=*/2048, /*n_vocab=*/248320));
    CHECK(bco_fold_last_can_fit_logits(false, false, false, false, true, true, 65, 65, 512, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 66, 65, 512, 512, 4, 2048, 248320));

    // Individual mode/capability gates.
    CHECK(!bco_fold_last_can_fit_logits(true, false, false, false, true, true, 16, 65, 512, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, true, false, false, true, true, 16, 65, 512, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, true, false, true, true, 16, 65, 512, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, true, true, true, 16, 65, 512, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, false, true, 16, 65, 512, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, false, 16, 65, 512, 512, 4, 2048, 248320));

    // Row bounds.
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 0, 65, 512, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, -1, 65, 512, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 32, 31, 512, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 32, 65, 31, 512, 4, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 32, 65, 512, 31, 4, 2048, 248320));

    // Invalid dimensions.
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 2, 65, 512, 512, 0, 2048, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 2, 65, 512, 512, 4, 0, 248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 2, 65, 512, 512, 4, 2048, 0));

    // Staging capacity boundary: total_seqs * streams * n_embd <= wlogits_rows * n_vocab.
    // 4 * 4 * 2048 = 32768 vs 4 * 8192 = 32768 (exact fit) and 4 * 8191 = 32764 (fail).
    CHECK(bco_fold_last_can_fit_logits(false, false, false, false, true, true, 4, 4, 64, 64, 4, 2048, 8192));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 4, 4, 64, 64, 4, 2048, 8191));

    // 64-bit multiplication safety (values whose 32-bit product would overflow).
    CHECK(bco_fold_last_can_fit_logits(false, false, false, false, true, true, 1000, 1000, 2048, 2048, 4, 4096,
                                       248320));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, 100000, 100000, 100000, 100000, 1000,
                                        100000, 1000000));
    CHECK(bco_fold_last_can_fit_logits(false, false, false, false, true, true, INT_MAX, INT_MAX, INT_MAX, INT_MAX, 1,
                                       1024, 2048));
    CHECK(!bco_fold_last_can_fit_logits(false, false, false, false, true, true, INT_MAX, INT_MAX, INT_MAX, INT_MAX, 4,
                                        2048, 4096));
}

void test_logits_pool() {
    // Lazy 0-alloc initial state.
    BcoLogitsPool pool;
    CHECK(pool.max_cap == 0);
    CHECK(pool.free_list.empty());

    // Recycling with max_cap == 0 releases heap capacity without growing free_list.
    std::vector<float> tmp{1.0f, 2.0f};
    pool.recycle(tmp);
    CHECK(tmp.empty());
    CHECK(tmp.capacity() == 0);
    CHECK(pool.free_list.empty());

    // Configure cap = 2.
    pool.set_max_cap(2);
    CHECK(pool.max_cap == 2);
    CHECK(pool.free_list.empty());

    // Recycling empty / zero-capacity vector does not enqueue into free_list.
    std::vector<float> zero_cap;
    CHECK(zero_cap.capacity() == 0);
    pool.recycle(zero_cap);
    CHECK(pool.free_list.empty());

    // Bit-exact copy (including -0.0f and subnormal).
    const float src1[4] = {-0.0f, 3.25f, -12345.5f, 1.0e-40f};
    std::vector<float> a = pool.acquire_copy(src1, 4);
    CHECK(a.size() == 4);
    CHECK(std::memcmp(a.data(), src1, sizeof(src1)) == 0);

    const float* const ptr_a = a.data();
    const size_t cap_a = a.capacity();
    pool.recycle(a);
    CHECK(a.empty());
    CHECK(pool.free_list.size() == 1);

    // Next acquire_copy reuses the exact same heap buffer without reallocating.
    const float src2[4] = {42.0f, -7.5f, 0.0f, 99.125f};
    std::vector<float> b = pool.acquire_copy(src2, 4);
    CHECK(pool.free_list.empty());
    CHECK(b.size() == 4);
    CHECK(b.data() == ptr_a);
    CHECK(b.capacity() == cap_a);
    CHECK(std::memcmp(b.data(), src2, sizeof(src2)) == 0);

    // Respects max_cap == 2 when recycling 3 buffers.
    std::vector<float> c = pool.acquire_copy(src1, 4);
    std::vector<float> d = pool.acquire_copy(src2, 4);
    std::vector<std::vector<float>> batch;
    batch.push_back(std::move(b));
    batch.push_back(std::move(c));
    batch.push_back(std::move(d));
    pool.recycle_all(batch);
    CHECK(batch.empty());
    CHECK(pool.free_list.size() == 2);

    // When pool is full (free_list.size() == max_cap), recycle() releases heap capacity.
    std::vector<float> extra(16, 1.5f);
    CHECK(extra.capacity() >= 16);
    pool.recycle(extra);
    CHECK(extra.empty());
    CHECK(extra.capacity() == 0);
    CHECK(pool.free_list.size() == 2);

    // Shrinking max_cap trims free_list.
    pool.set_max_cap(1);
    CHECK(pool.free_list.size() == 1);

    // Zero-length and nullptr acquire_copy stay safe.
    std::vector<float> e = pool.acquire_copy(nullptr, 0);
    CHECK(e.empty());
    std::vector<float> z = pool.acquire_copy(nullptr, 3);
    CHECK(z.size() == 3 && z[0] == 0.0f && z[1] == 0.0f && z[2] == 0.0f);
}

void test_chunk_loop_fail_closed_no_double_feed() {
    // Direct unit checks of bco_fold_last_chunk_action().
    BcoFoldChunkCheck ok{};
    ok.bco_fold_this = true;
    ok.has_co_read = true;
    ok.text = true;
    ok.last = false;
    ok.bco_split_active = false;
    ok.stable = false;
    ok.chunk_co = false;
    ok.can_bco_read_with_logits = true;
    ok.pos = 128;
    ok.chunk_m = 64;
    ok.prompt_len = 192;
    CHECK(bco_fold_last_chunk_action(ok) == BcoFoldChunkAction::fold_execute);

    // Non-folding path stays normal regardless of alignment.
    {
        auto c = ok;
        c.bco_fold_this = false;
        c.chunk_m = 32;
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::normal);
    }
    // Any chunk split / misalignment / capability loss MUST fail closed with abort_fold.
    {
        auto c = ok;
        c.chunk_m = 63;  // e.g. max_lead = max_read - co_sum or piece budget truncation
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::abort_fold);
    }
    {
        auto c = ok;
        c.chunk_m = 0;   // max_lead == 0
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::abort_fold);
    }
    {
        auto c = ok;
        c.stable = true;
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::abort_fold);
    }
    {
        auto c = ok;
        c.bco_split_active = true;
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::abort_fold);
    }
    {
        auto c = ok;
        c.chunk_co = true;
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::abort_fold);
    }
    {
        auto c = ok;
        c.has_co_read = false;
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::abort_fold);
    }
    {
        auto c = ok;
        c.text = false;
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::abort_fold);
    }
    {
        auto c = ok;
        c.last = true;
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::abort_fold);
    }
    {
        auto c = ok;
        c.can_bco_read_with_logits = false;
        CHECK(bco_fold_last_chunk_action(c) == BcoFoldChunkAction::abort_fold);
    }

    // End-to-end simulation of Session::generate() + serve() proving ZERO double-feed and exact leader logits
    // when stable prefix split, bco_split_active, or max_lead truncation interrupts a folded BCO wave.
    struct SimCoRead {
        int seq = 0;
        std::vector<int32_t> tokens;
        int64_t start_pos = 0;
    };
    struct SimResult {
        std::vector<int32_t> lead_fed;
        int32_t lead_logits_tok = -1;
        bool co_done = false;
        bool bco_folded_logits = false;
        std::vector<std::vector<int32_t>> co_fed;
        std::vector<int32_t> co_logits_tok;
        int step_calls = 0;
        int iters = 0;
    };
    auto run_sim = [&](int64_t lead_n, int64_t lead_resumed, int64_t max_read, int64_t most,
                       bool stable, int64_t prefix_at, bool bco_split_active, int64_t bco_split_at,
                       int64_t co_len) -> SimResult {
        SimResult res{};
        std::vector<int32_t> lead_ids((size_t) lead_n);
        for (int64_t k = 0; k < lead_n; ++k) lead_ids[(size_t) k] = (int32_t) (1000 + k);
        std::vector<int32_t> co_ids((size_t) co_len);
        for (int64_t k = 0; k < co_len; ++k) co_ids[(size_t) k] = (int32_t) (5000 + k);

        // Follower planned with folded full length (includes final token co_ids.back()).
        std::vector<SimCoRead> co_read{{1, co_ids, 0}};
        res.co_fed.resize(1);
        res.co_logits_tok.assign(1, -1);
        res.lead_fed.assign(lead_ids.begin(), lead_ids.begin() + (std::ptrdiff_t) lead_resumed);

        bool bco_fold_this = true;
        bool bco_split_fired = false;
        for (int64_t i = lead_resumed; i < lead_n;) {
            ++res.iters;
            CHECK(res.iters <= 64);  // must never infinite-loop on max_lead == 0
            if (bco_split_active && !bco_split_fired && i == bco_split_at) {
                bco_split_fired = true;
            }
            const bool read_to_end = bco_fold_this;
            const bool last = !read_to_end && (i == lead_n - 1);
            const int64_t end_target = read_to_end ? lead_n : (lead_n - 1);
            const int64_t end_for_iter =
                (bco_split_active && !bco_split_fired && i < bco_split_at) ? bco_split_at : end_target;
            const bool text = true;
            const int64_t text_run = end_for_iter - i;
            const int64_t room = std::min<int64_t>({text_run, max_read, most});
            int64_t m = last ? 1 : (stable && i < prefix_at ? std::min(room, prefix_at - i) : room);
            if (text && !last && !co_read.empty()) {
                int64_t co_sum = 0;
                for (const auto& cr : co_read) co_sum += (int64_t) cr.tokens.size();
                const int64_t max_lead = std::max<int64_t>(0, max_read - co_sum);
                if (m > max_lead) m = max_lead;
            }
            const auto fold_action = bco_fold_last_chunk_action({
                bco_fold_this, !co_read.empty(), text, last, bco_split_active, stable, /*chunk_co=*/false,
                /*can_bco_read_with_logits=*/true, i, m, lead_n,
            });
            if (fold_action == BcoFoldChunkAction::abort_fold) {
                bco_fold_this = false;
                co_read.clear();
                res.co_done = false;
                continue;
            }
            if (text && !last) {
                const bool with_co = !co_read.empty();
                const bool do_bco_fold = (fold_action == BcoFoldChunkAction::fold_execute);
                for (int64_t k = 0; k < m; ++k) res.lead_fed.push_back(lead_ids[(size_t) (i + k)]);
                if (with_co) {
                    for (size_t j = 0; j < co_read.size(); ++j) {
                        for (int32_t tok : co_read[j].tokens) res.co_fed[j].push_back(tok);
                    }
                    if (do_bco_fold) {
                        res.lead_logits_tok = res.lead_fed.back();
                        for (size_t j = 0; j < co_read.size(); ++j) res.co_logits_tok[j] = res.co_fed[j].back();
                        res.bco_folded_logits = true;
                    }
                    res.co_done = true;
                }
                co_read.clear();
            } else {
                res.lead_fed.push_back(lead_ids[(size_t) i]);
                if (last) res.lead_logits_tok = res.lead_fed.back();
            }
            i += m;
        }
        // serve() follower resolution when co_ok (co_done) is true and NOT folded: would call engine.step(last).
        if (res.co_done && !res.bco_folded_logits) {
            ++res.step_calls;
            res.co_fed[0].push_back(co_ids.back());
            res.co_logits_tok[0] = co_ids.back();
        }
        return res;
    };

    // Case 1: Happy path (single aligned folded pass).
    {
        const auto r = run_sim(/*lead_n=*/64, /*lead_resumed=*/16, /*max_read=*/256, /*most=*/256,
                               /*stable=*/false, /*prefix_at=*/-1, /*bco_split_active=*/false, /*bco_split_at=*/0,
                               /*co_len=*/40);
        CHECK(r.co_done && r.bco_folded_logits && r.step_calls == 0);
        CHECK((int64_t) r.lead_fed.size() == 64 && r.lead_logits_tok == 1063);
        CHECK((int64_t) r.co_fed[0].size() == 40 && r.co_logits_tok[0] == 5039);
    }
    // Case 2: stable && i < prefix_at splits chunk -> MUST abort_fold, ZERO double-feed, exact solo leader logits!
    {
        const auto r = run_sim(/*lead_n=*/64, /*lead_resumed=*/0, /*max_read=*/256, /*most=*/256,
                               /*stable=*/true, /*prefix_at=*/32, /*bco_split_active=*/false, /*bco_split_at=*/0,
                               /*co_len=*/40);
        CHECK(!r.co_done && !r.bco_folded_logits && r.step_calls == 0);
        CHECK(r.co_fed[0].empty());
        CHECK((int64_t) r.lead_fed.size() == 64 && r.lead_logits_tok == 1063);
    }
    // Case 3: max_lead = max_read - co_sum partial truncation -> MUST abort_fold, ZERO double-feed!
    {
        const auto r = run_sim(/*lead_n=*/64, /*lead_resumed=*/0, /*max_read=*/80, /*most=*/256,
                               /*stable=*/false, /*prefix_at=*/-1, /*bco_split_active=*/false, /*bco_split_at=*/0,
                               /*co_len=*/40);  // max_lead = 40 < 64
        CHECK(!r.co_done && !r.bco_folded_logits && r.step_calls == 0);
        CHECK(r.co_fed[0].empty());
        CHECK((int64_t) r.lead_fed.size() == 64 && r.lead_logits_tok == 1063);
    }
    // Case 4: max_lead == 0 truncation (co_sum >= max_read) -> MUST abort_fold without infinite loop!
    {
        const auto r = run_sim(/*lead_n=*/64, /*lead_resumed=*/0, /*max_read=*/40, /*most=*/256,
                               /*stable=*/false, /*prefix_at=*/-1, /*bco_split_active=*/false, /*bco_split_at=*/0,
                               /*co_len=*/40);  // max_lead = 0
        CHECK(!r.co_done && !r.bco_folded_logits && r.step_calls == 0);
        CHECK(r.co_fed[0].empty());
        CHECK((int64_t) r.lead_fed.size() == 64 && r.lead_logits_tok == 1063);
    }
    // Case 5: bco_split_active -> MUST abort_fold, ZERO double-feed!
    {
        const auto r = run_sim(/*lead_n=*/64, /*lead_resumed=*/0, /*max_read=*/256, /*most=*/256,
                               /*stable=*/false, /*prefix_at=*/-1, /*bco_split_active=*/true, /*bco_split_at=*/32,
                               /*co_len=*/40);
        CHECK(!r.co_done && !r.bco_folded_logits && r.step_calls == 0);
        CHECK(r.co_fed[0].empty());
        CHECK((int64_t) r.lead_fed.size() == 64 && r.lead_logits_tok == 1063);
    }
    // Case 6: lead_resumed == lead_n - 1 (single unread token) with max_lead == 0 -> abort_fold & solo eval(last)!
    {
        const auto r = run_sim(/*lead_n=*/64, /*lead_resumed=*/63, /*max_read=*/40, /*most=*/256,
                               /*stable=*/false, /*prefix_at=*/-1, /*bco_split_active=*/false, /*bco_split_at=*/0,
                               /*co_len=*/40);
        CHECK(!r.co_done && !r.bco_folded_logits && r.step_calls == 0);
        CHECK(r.co_fed[0].empty());
        CHECK((int64_t) r.lead_fed.size() == 64 && r.lead_logits_tok == 1063);
    }
}

void test_prefix_restore_with_fold_last_accounting() {
    // Pass 1 prefix-restored followers MUST be excluded from folding even when BCO_FOLD_LAST=1.
    CHECK(!bco_follower_fold_allowed(/*bco_fold_active=*/true, /*prefix_restore=*/true));
    CHECK(!bco_follower_fold_allowed(/*bco_fold_active=*/false, /*prefix_restore=*/true));
    CHECK(bco_follower_fold_allowed(/*bco_fold_active=*/true, /*prefix_restore=*/false));
    CHECK(!bco_follower_fold_allowed(/*bco_fold_active=*/false, /*prefix_restore=*/false));

    CHECK(bco_follower_read_len(100, 60, /*fold_follower=*/true) == 40);
    CHECK(bco_follower_read_len(100, 60, /*fold_follower=*/false) == 39);
    CHECK(bco_follower_read_len(100, 99, /*fold_follower=*/true) == 1);
    CHECK(bco_follower_read_len(100, 99, /*fold_follower=*/false) == 0);

    // Resolution predicates across all follower classes.
    CHECK(bco_fold_resolve_follower(/*is_exact=*/true, -1, 3, false, true, true) ==
          BcoFoldResolveKind::copy_exact_lead);
    CHECK(bco_fold_resolve_follower(/*is_exact=*/true, -1, 3, false, false, true) ==
          BcoFoldResolveKind::drop_invalid);
    CHECK(bco_fold_resolve_follower(/*is_exact=*/true, -1, 3, false, true, false) ==
          BcoFoldResolveKind::drop_invalid);
    CHECK(bco_fold_resolve_follower(/*is_exact=*/false, 1, 3, true, true, true) ==
          BcoFoldResolveKind::use_folded_logits);
    CHECK(bco_fold_resolve_follower(/*is_exact=*/false, 1, 3, false, true, true) ==
          BcoFoldResolveKind::drop_invalid);
    CHECK(bco_fold_resolve_follower(/*is_exact=*/false, 3, 3, true, true, true) ==
          BcoFoldResolveKind::drop_invalid);
    CHECK(bco_fold_resolve_follower(/*is_exact=*/false, -1, 3, false, true, true) ==
          BcoFoldResolveKind::step_last_token);

    // Full mixed-wave simulation with BOTH STRATA_POLY_BCO_PREFIX_RESTORE=1 AND STRATA_POLY_BCO_FOLD_LAST=1:
    //   F0: exact prompt (copied from lead)
    //   F1: Pass 1 prefix-restored with non-empty suffix (restored=20, prompt=32 -> co_read=11, step=1)
    //   F2: Pass 1 forked follower (folded, fork_pos=16, prompt=30 -> co_read=14, step=0)
    //   F3: Pass 1 prefix-restored with 0 suffix (restored=25, prompt=26 -> not in co_read, step=1)
    //   F4: Pass 0 warm-resumed follower (folded, warm=12, prompt=20 -> co_read=8, step=0)
    struct FollowerSpec {
        bool exact = false;
        bool prefix_restore = false;
        int64_t start_pos = 0;
        std::vector<int32_t> ids;
    };
    auto make_ids = [](int32_t base, int64_t len) {
        std::vector<int32_t> v((size_t) len);
        for (int64_t i = 0; i < len; ++i) v[(size_t) i] = base + (int32_t) i;
        return v;
    };
    const std::vector<int32_t> lead_ids = make_ids(100, 28);
    const std::vector<FollowerSpec> wave = {
        {/*exact=*/true,  /*prefix_restore=*/false, 16, lead_ids},
        {/*exact=*/false, /*prefix_restore=*/true,  20, make_ids(200, 32)},
        {/*exact=*/false, /*prefix_restore=*/false, 16, make_ids(300, 30)},
        {/*exact=*/false, /*prefix_restore=*/true,  25, make_ids(400, 26)},
        {/*exact=*/false, /*prefix_restore=*/false, 12, make_ids(500, 20)},
    };

    const bool bco_fold_active = true;
    struct Planned {
        size_t idx = 0;
        bool exact = false;
        bool folded = false;
        int64_t start_pos = 0;
        int64_t len = 0;
    };
    std::vector<Planned> planned;
    int planned_folded_co_n = 0;
    for (size_t i = 0; i < wave.size(); ++i) {
        const auto& f = wave[i];
        if (f.exact) {
            planned.push_back({i, true, false, f.start_pos, 0});
            continue;
        }
        const bool fold_f = bco_follower_fold_allowed(bco_fold_active, f.prefix_restore);
        const int64_t read_len = bco_follower_read_len((int64_t) f.ids.size(), f.start_pos, fold_f);
        CHECK(read_len >= (fold_f ? 1 : 0));
        const bool folded_co = fold_f && read_len > 0;
        if (folded_co) ++planned_folded_co_n;
        planned.push_back({i, false, folded_co, f.start_pos, read_len});
    }
    CHECK(planned_folded_co_n == 2);  // F2 and F4 folded; F1 and F3 excluded!

    // Commit to co_read and co_folded_read_idx identically to main.cpp.
    struct CoEntry {
        size_t follower_idx = 0;
        int64_t start_pos = 0;
        int64_t len = 0;
    };
    std::vector<CoEntry> co_read;
    std::vector<int> co_folded_read_idx;
    const bool arm_fold = bco_fold_active && planned_folded_co_n > 0;
    CHECK(arm_fold);
    for (const auto& pc : planned) {
        if (pc.len > 0) {
            if (arm_fold) co_folded_read_idx.push_back(pc.folded ? (int) co_read.size() : -1);
            co_read.push_back({pc.idx, pc.start_pos, pc.len});
        } else if (arm_fold) {
            co_folded_read_idx.push_back(-1);
        }
    }
    CHECK(co_read.size() == 3u);  // [F1 (non-folded, idx 0), F2 (folded, idx 1), F4 (folded, idx 2)]
    CHECK(co_folded_read_idx.size() == wave.size());
    CHECK(co_folded_read_idx[0] == -1);
    CHECK(co_folded_read_idx[1] == -1);  // F1 is in co_read[0], but NOT marked folded!
    CHECK(co_folded_read_idx[2] == 1);   // F2 maps to co_read[1] / co_folded_logits[1]!
    CHECK(co_folded_read_idx[3] == -1);  // F3 has len==0 (not in co_read), NOT marked folded!
    CHECK(co_folded_read_idx[4] == 2);   // F4 maps to co_read[2] / co_folded_logits[2]!

    // Simulate pre-existing restored/forked KV contents on each follower sequence.
    std::vector<std::vector<int32_t>> kv_seqs(wave.size());
    for (size_t i = 0; i < wave.size(); ++i) {
        if (!wave[i].exact) {
            kv_seqs[i].assign(wave[i].ids.begin(), wave[i].ids.begin() + (std::ptrdiff_t) wave[i].start_pos);
        }
    }
    // Simulate folded Engine::read(..., want_bco_logits=true): evaluates lead and all co_read entries.
    const std::vector<float> lead_folded_logits = {static_cast<float>(lead_ids.back())};
    std::vector<std::vector<float>> co_folded_logits(co_read.size());
    for (size_t j = 0; j < co_read.size(); ++j) {
        const auto& ce = co_read[j];
        const auto& src_ids = wave[ce.follower_idx].ids;
        for (int64_t k = 0; k < ce.len; ++k) kv_seqs[ce.follower_idx].push_back(src_ids[(size_t) (ce.start_pos + k)]);
        // Engine::read computes logits for the last token of co_read[j] (penultimate for F1, final for F2 & F4).
        co_folded_logits[j] = {static_cast<float>(kv_seqs[ce.follower_idx].back())};
    }

    // Simulate serve() resolution using bco_fold_resolve_follower().
    std::vector<float> final_logits_tok(wave.size(), -1.0f);
    std::vector<size_t> stepped_followers;
    for (size_t i = 0; i < wave.size(); ++i) {
        const int fi = co_folded_read_idx[i];
        const bool slot_valid = (fi >= 0 && (size_t) fi < co_folded_logits.size() && co_folded_logits[(size_t) fi].size() == 1u);
        const auto act = bco_fold_resolve_follower(wave[i].exact, fi, co_folded_logits.size(), slot_valid,
                                                   /*lead_at_n=*/true, lead_folded_logits.size() == 1u);
        if (act == BcoFoldResolveKind::copy_exact_lead) {
            kv_seqs[i] = lead_ids;
            final_logits_tok[i] = lead_folded_logits[0];
        } else if (act == BcoFoldResolveKind::use_folded_logits) {
            final_logits_tok[i] = co_folded_logits[(size_t) fi][0];
        } else if (act == BcoFoldResolveKind::step_last_token) {
            stepped_followers.push_back(i);
            kv_seqs[i].push_back(wave[i].ids.back());
            final_logits_tok[i] = static_cast<float>(wave[i].ids.back());
        } else {
            CHECK(false);
        }
    }
    // Only F1 and F3 ran engine.step(); F0, F2, F4 did NOT step.
    CHECK(stepped_followers.size() == 2u && stepped_followers[0] == 1u && stepped_followers[1] == 3u);
    // EVERY follower holds its EXACT prompt tokens (0 dropped, 0 double-fed) AND exact final-token logits!
    for (size_t i = 0; i < wave.size(); ++i) {
        CHECK(kv_seqs[i] == wave[i].ids);
        CHECK(final_logits_tok[i] == static_cast<float>(wave[i].ids.back()));
    }

    // Also verify all-Pass-1-restored wave: planned_folded_co_n == 0 -> arm_fold == false (zero folded entries).
    {
        int folded_n = 0;
        for (size_t i : {size_t{1}, size_t{3}}) {
            const bool fold_f = bco_follower_fold_allowed(bco_fold_active, wave[i].prefix_restore);
            if (fold_f) ++folded_n;
        }
        CHECK(folded_n == 0);
        CHECK(!(bco_fold_active && folded_n > 0));
    }
}

}  // namespace

int main() {
    test_eligible_happy_and_fail_closed();
    test_can_fit_logits();
    test_logits_pool();
    test_chunk_loop_fail_closed_no_double_feed();
    test_prefix_restore_with_fold_last_accounting();
    if (failures != 0) {
        std::fprintf(stderr, "bco_fold_last_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("bco_fold_last_test: PASS\n");
    return 0;
}
