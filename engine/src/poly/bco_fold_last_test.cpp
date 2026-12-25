// src/poly/bco_fold_last_test.cpp - host-only tests for BCO final-token folding (bco_fold_last.hpp).
#include "bco_fold_last.hpp"

#include <climits>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

using strata::poly::bco_fold_last_can_fit_logits;
using strata::poly::bco_fold_last_eligible;
using strata::poly::BcoFoldLastPrereqs;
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

}  // namespace

int main() {
    test_eligible_happy_and_fail_closed();
    test_can_fit_logits();
    test_logits_pool();
    if (failures != 0) {
        std::fprintf(stderr, "bco_fold_last_test: %d failure(s)\n", failures);
        return 1;
    }
    std::printf("bco_fold_last_test: PASS\n");
    return 0;
}
