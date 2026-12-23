#include "pinned_upload.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using strata::poly::PinnedBatchRange;
using strata::poly::PinnedDoubleUploader;
using strata::poly::PinnedExpertSlot;
using strata::poly::pack_pinned_expert_slot;
using strata::poly::plan_pinned_batches;

void check(bool ok, const char* msg) {
    if (ok) return;
    std::fprintf(stderr, "FAIL: %s\n", msg);
    std::exit(1);
}

std::vector<uint8_t> make_pattern(size_t n, uint8_t seed) {
    std::vector<uint8_t> v(n);
    for (size_t i = 0; i < n; ++i) {
        v[i] = static_cast<uint8_t>((i * 37u + seed * 13u + 7u) & 0xFFu);
    }
    return v;
}

void test_pack_pinned_expert_slot() {
    struct Case {
        size_t gu;
        size_t u;
        size_t d;
        size_t tail;
        bool null_gate;
        bool null_up;
        bool null_down;
    };
    const std::array<Case, 9> cases = {{
        {64, 64, 128, 256, false, false, false},    // aligned + kTail=256
        {17, 31, 53, 19, false, false, false},      // unaligned sizes + unaligned tail
        {48, 0, 96, 256, false, true, false},       // zero-length up slice (nullptr)
        {0, 32, 0, 16, true, false, true},          // zero-length gate and down slices
        {0, 0, 0, 256, true, true, true},           // all zero-length slices, tail only
        {33, 29, 41, 0, false, false, false},       // zero tail (slot_bytes == used)
        {1, 1, 1, 253, false, false, false},        // tiny slices + kTail
        {128, 256, 64, 512, false, false, false},   // asymmetric gate/up/down
        {16, 16, 16, 32, false, true, false},       // defensive null pointer with non-zero length
    }};

    constexpr size_t kGuard = 32;
    constexpr uint8_t kDirty = 0xAAu;
    for (size_t ci = 0; ci < cases.size(); ++ci) {
        const Case& tc = cases[ci];
        const size_t used = tc.gu + tc.u + tc.d;
        const size_t slot_bytes = used + tc.tail;

        const auto g = make_pattern(tc.gu, static_cast<uint8_t>(ci * 3u + 1u));
        const auto u = make_pattern(tc.u, static_cast<uint8_t>(ci * 3u + 2u));
        const auto d = make_pattern(tc.d, static_cast<uint8_t>(ci * 3u + 3u));

        // Reference: pre-dirtied guards, slot region zeroed, then 3 copies.
        std::vector<uint8_t> expected(kGuard + slot_bytes + kGuard, kDirty);
        std::memset(expected.data() + kGuard, 0, slot_bytes);
        if (tc.gu > 0 && !tc.null_gate) std::memcpy(expected.data() + kGuard, g.data(), tc.gu);
        if (tc.u > 0 && !tc.null_up) std::memcpy(expected.data() + kGuard + tc.gu, u.data(), tc.u);
        if (tc.d > 0 && !tc.null_down) std::memcpy(expected.data() + kGuard + tc.gu + tc.u, d.data(), tc.d);

        // Actual: entire buffer pre-dirtied with 0xAA to prove tail is explicitly zeroed to 0x00.
        std::vector<uint8_t> actual(kGuard + slot_bytes + kGuard, kDirty);
        PinnedExpertSlot slot{};
        slot.dst_off = kGuard;
        slot.slot_bytes = slot_bytes;
        slot.gate = (tc.gu > 0 && !tc.null_gate) ? g.data() : nullptr;
        slot.gu_bytes = tc.gu;
        slot.up = (tc.u > 0 && !tc.null_up) ? u.data() : nullptr;
        slot.u_bytes = tc.u;
        slot.down = (tc.d > 0 && !tc.null_down) ? d.data() : nullptr;
        slot.d_bytes = tc.d;

        pack_pinned_expert_slot(actual.data(), slot);
        check(actual == expected, "pack_pinned_expert_slot single-case byte parity");

        // Explicitly confirm tail bytes were cleared from 0xAA to 0x00.
        for (size_t t = 0; t < tc.tail; ++t) {
            check(actual[kGuard + used + t] == 0x00u, "pack_pinned_expert_slot tail zeroed");
        }
    }

    // Multi-slot contiguous packing at consecutive dst_off values.
    const auto g0 = make_pattern(40, 11);
    const auto u0 = make_pattern(40, 12);
    const auto d0 = make_pattern(60, 13);
    const auto g1 = make_pattern(25, 21);
    const auto u1 = make_pattern(35, 22);
    const auto d1 = make_pattern(45, 23);
    const size_t s0 = 40 + 40 + 60 + 256;
    const size_t s1 = 25 + 35 + 45 + 256;
    std::vector<uint8_t> staged(s0 + s1, kDirty);
    std::vector<uint8_t> ref(s0 + s1, 0);
    std::memcpy(ref.data(), g0.data(), g0.size());
    std::memcpy(ref.data() + 40, u0.data(), u0.size());
    std::memcpy(ref.data() + 80, d0.data(), d0.size());
    std::memcpy(ref.data() + s0, g1.data(), g1.size());
    std::memcpy(ref.data() + s0 + 25, u1.data(), u1.size());
    std::memcpy(ref.data() + s0 + 60, d1.data(), d1.size());

    pack_pinned_expert_slot(staged.data(), PinnedExpertSlot{0, s0, g0.data(), g0.size(), u0.data(), u0.size(), d0.data(), d0.size()});
    pack_pinned_expert_slot(staged.data(), PinnedExpertSlot{s0, s1, g1.data(), g1.size(), u1.data(), u1.size(), d1.data(), d1.size()});
    check(staged == ref, "pack_pinned_expert_slot multi-slot contiguous parity");

    // Null buffer guard (no crash).
    pack_pinned_expert_slot(nullptr, PinnedExpertSlot{0, 64, g0.data(), g0.size(), u0.data(), u0.size(), d0.data(), d0.size()});
    std::puts("PASS pack_pinned_expert_slot");
}

void test_plan_pinned_batches() {
    std::vector<PinnedBatchRange> out;

    // 1. Empty inputs clear stale output.
    out.push_back({99, 1, 123});
    plan_pinned_batches(nullptr, 0, 1024, out);
    check(out.empty(), "plan_pinned_batches nullptr empty");

    const size_t dummy = 16;
    out.push_back({99, 1, 123});
    plan_pinned_batches(&dummy, 0, 1024, out);
    check(out.empty(), "plan_pinned_batches n=0 empty");

    // 2. Exact boundary: sum == max_chunk_bytes packs into one batch.
    {
        const std::array<size_t, 4> items = {400, 600, 1000, 1};
        plan_pinned_batches(items.data(), items.size(), 1000, out);
        check(out.size() == 3, "exact boundary batch count");
        check(out[0].first == 0 && out[0].count == 2 && out[0].bytes == 1000, "exact boundary batch 0");
        check(out[1].first == 2 && out[1].count == 1 && out[1].bytes == 1000, "exact boundary batch 1");
        check(out[2].first == 3 && out[2].count == 1 && out[2].bytes == 1, "exact boundary batch 2");
    }

    // 3. Single oversized item surrounded by normal items.
    {
        const std::array<size_t, 6> items = {300, 400, 2500, 500, 500, 200};
        plan_pinned_batches(items.data(), items.size(), 1000, out);
        check(out.size() == 4, "oversized surrounded batch count");
        check(out[0].first == 0 && out[0].count == 2 && out[0].bytes == 700, "pre-oversized batch");
        check(out[1].first == 2 && out[1].count == 1 && out[1].bytes == 2500, "oversized singleton");
        check(out[2].first == 3 && out[2].count == 2 && out[2].bytes == 1000, "post-oversized exact batch");
        check(out[3].first == 5 && out[3].count == 1 && out[3].bytes == 200, "trailing batch");
    }

    // 4. Oversized at start, consecutive oversized, oversized at end.
    {
        const std::array<size_t, 5> items = {2000, 1500, 400, 600, 1001};
        plan_pinned_batches(items.data(), items.size(), 1000, out);
        check(out.size() == 4, "edge oversized batch count");
        check(out[0].first == 0 && out[0].count == 1 && out[0].bytes == 2000, "start oversized");
        check(out[1].first == 1 && out[1].count == 1 && out[1].bytes == 1500, "second oversized");
        check(out[2].first == 2 && out[2].count == 2 && out[2].bytes == 1000, "middle normal");
        check(out[3].first == 4 && out[3].count == 1 && out[3].bytes == 1001, "end oversized");
    }

    // 5. Multi-chunk sweep verifying exact coverage, ordering, and sums.
    {
        constexpr size_t kMaxChunk = 16u * 1024u;
        std::vector<size_t> items(137);
        size_t total_expected = 0;
        for (size_t i = 0; i < items.size(); ++i) {
            items[i] = (i % 19 == 7) ? (kMaxChunk + 512u) : (1024u + (i * 389u) % 4096u);
            total_expected += items[i];
        }
        plan_pinned_batches(items.data(), items.size(), kMaxChunk, out);
        size_t cursor = 0;
        size_t total_actual = 0;
        for (const PinnedBatchRange& r : out) {
            check(r.first == cursor, "sweep contiguous first");
            check(r.count > 0, "sweep non-empty count");
            size_t sum = 0;
            for (size_t j = 0; j < r.count; ++j) sum += items[r.first + j];
            check(sum == r.bytes, "sweep exact byte sum");
            if (r.bytes > kMaxChunk) {
                check(r.count == 1, "sweep oversized must be singleton");
            } else if (cursor + r.count < items.size()) {
                // Next item did not fit (either oversized or sum + next > kMaxChunk).
                check(items[cursor + r.count] > kMaxChunk - r.bytes, "sweep greedy packing");
            }
            cursor += r.count;
            total_actual += r.bytes;
        }
        check(cursor == items.size(), "sweep covers all items");
        check(total_actual == total_expected, "sweep covers all bytes");
    }

    // 6. max_chunk_bytes == 0: zero-byte items coalesce, positive items emit oversized singletons.
    {
        const std::array<size_t, 6> items = {0, 0, 1, 0, 5, 0};
        plan_pinned_batches(items.data(), items.size(), 0, out);
        check(out.size() == 5, "max_chunk==0 batch count");
        check(out[0].first == 0 && out[0].count == 2 && out[0].bytes == 0, "max_chunk==0 leading zeros");
        check(out[1].first == 2 && out[1].count == 1 && out[1].bytes == 1, "max_chunk==0 singleton 1");
        check(out[2].first == 3 && out[2].count == 1 && out[2].bytes == 0, "max_chunk==0 middle zero");
        check(out[3].first == 4 && out[3].count == 1 && out[3].bytes == 5, "max_chunk==0 singleton 5");
        check(out[4].first == 5 && out[4].count == 1 && out[4].bytes == 0, "max_chunk==0 trailing zero");
    }

    // 7. Near-SIZE_MAX item sizes do not overflow sum + next_b.
    {
        constexpr size_t kMax = std::numeric_limits<size_t>::max();
        const std::array<size_t, 5> items = {kMax - 10u, 10u, 1u, kMax, kMax};
        plan_pinned_batches(items.data(), items.size(), kMax, out);
        check(out.size() == 4, "SIZE_MAX max_chunk batch count");
        check(out[0].first == 0 && out[0].count == 2 && out[0].bytes == kMax, "SIZE_MAX exact fit");
        check(out[1].first == 2 && out[1].count == 1 && out[1].bytes == 1u, "SIZE_MAX split before kMax");
        check(out[2].first == 3 && out[2].count == 1 && out[2].bytes == kMax, "SIZE_MAX singleton 3");
        check(out[3].first == 4 && out[3].count == 1 && out[3].bytes == kMax, "SIZE_MAX singleton 4");

        const std::array<size_t, 5> items2 = {kMax - 100u, kMax - 50u, kMax, 50u, kMax - 150u};
        plan_pinned_batches(items2.data(), items2.size(), kMax - 100u, out);
        check(out.size() == 4, "near-SIZE_MAX batch count");
        check(out[0].first == 0 && out[0].count == 1 && out[0].bytes == kMax - 100u, "near-SIZE_MAX exact 0");
        check(out[1].first == 1 && out[1].count == 1 && out[1].bytes == kMax - 50u, "near-SIZE_MAX oversized 1");
        check(out[2].first == 2 && out[2].count == 1 && out[2].bytes == kMax, "near-SIZE_MAX oversized 2");
        check(out[3].first == 3 && out[3].count == 2 && out[3].bytes == kMax - 100u, "near-SIZE_MAX exact sum");
    }

    std::puts("PASS plan_pinned_batches");
}

struct MockState {
    int alloc_calls = 0;
    int free_calls = 0;
    int fail_on_alloc_call = 0;       // 1-indexed alloc call that returns nullptr (0 = never)
    int throw_on_alloc_call = 0;      // 1-indexed alloc call that throws (0 = never)
    int throw_on_wait_call = 0;       // 1-indexed wait_slot call that throws (0 = never)
    int throw_on_submit_call = 0;     // 1-indexed submit_slot call that throws after arming DMA (0 = never)
    int wait_calls = 0;
    int submit_calls = 0;
    int sync_all_calls = 0;
    bool slot_inflight[2] = {false, false};
    uint8_t* ptrs[2] = {nullptr, nullptr};
    bool freed[2] = {false, false};
    bool violation = false;
    std::string violation_msg;
    std::vector<std::unique_ptr<uint8_t[]>> owned_bufs;
    std::vector<std::string> log;

    void fail(const std::string& msg) {
        if (!violation) {
            violation = true;
            violation_msg = msg;
        }
    }
};

struct MockOps {
    MockState* st = nullptr;

    uint8_t* alloc(size_t bytes) {
        ++st->alloc_calls;
        st->log.push_back("alloc");
        if (st->throw_on_alloc_call == st->alloc_calls) {
            throw std::runtime_error("injected alloc failure");
        }
        if (st->fail_on_alloc_call == st->alloc_calls) {
            return nullptr;
        }
        auto buf = std::make_unique<uint8_t[]>(bytes);
        uint8_t* raw = buf.get();
        const size_t idx = st->owned_bufs.size();
        if (idx < 2) {
            st->ptrs[idx] = raw;
            st->freed[idx] = false;
        }
        st->owned_bufs.push_back(std::move(buf));
        return raw;
    }

    void free(uint8_t* ptr) {
        ++st->free_calls;
        st->log.push_back("free");
        // Verify no slot is still in flight when freeing its buffer (or any buffer).
        for (size_t s = 0; s < 2; ++s) {
            if (st->ptrs[s] == ptr) {
                if (st->slot_inflight[s]) {
                    st->fail("free() called while slot " + std::to_string(s) + " still armed/in-flight");
                }
                if (st->freed[s]) {
                    st->fail("double free on slot " + std::to_string(s));
                }
                st->freed[s] = true;
            }
        }
    }

    void wait_slot(int slot) {
        ++st->wait_calls;
        st->log.push_back("wait:" + std::to_string(slot));
        if (st->throw_on_wait_call == st->wait_calls) {
            throw std::runtime_error("injected wait_slot failure");
        }
        st->slot_inflight[static_cast<size_t>(slot)] = false;
    }

    void submit_slot(int slot, uint8_t* dev_dst, const uint8_t* host_src, size_t bytes) {
        ++st->submit_calls;
        st->log.push_back("submit:" + std::to_string(slot));
        const size_t idx = static_cast<size_t>(slot);
        if (st->slot_inflight[idx]) {
            st->fail("submit_slot() reused armed slot " + std::to_string(slot) + " without wait_slot");
        }
        if (st->ptrs[idx] != host_src) {
            st->fail("submit_slot() passed wrong host_src for slot " + std::to_string(slot));
        }
        if (dev_dst && host_src && bytes > 0) {
            std::memcpy(dev_dst, host_src, bytes);
        }
        st->slot_inflight[idx] = true;
        if (st->throw_on_submit_call == st->submit_calls) {
            throw std::runtime_error("injected submit_slot failure after async DMA queued");
        }
    }

    void sync_all() {
        ++st->sync_all_calls;
        st->log.push_back("sync_all");
        st->slot_inflight[0] = false;
        st->slot_inflight[1] = false;
    }
};

void test_pinned_double_uploader() {
    // 1. Ping-pong 0 -> 1 -> 0 -> 1 normal path + finish().
    {
        MockState st;
        constexpr size_t kChunk = 256;
        std::vector<uint8_t> dev(4 * kChunk, 0);
        std::vector<uint8_t> expected(4 * kChunk, 0);

        {
            PinnedDoubleUploader<MockOps> up(kChunk, MockOps{&st});
            check(up.ready(), "uploader ready on normal alloc");
            int slot = 0;
            for (size_t b = 0; b < 4; ++b) {
                const bool was_armed = up.armed(slot);
                uint8_t* pin = up.begin_slot(slot);
                check(pin != nullptr, "begin_slot returns non-null");
                check(!up.armed(slot), "begin_slot clears armed");
                if (b >= 2) check(was_armed, "slot armed before reuse");
                check(!st.slot_inflight[static_cast<size_t>(slot)], "slot waited before host write");

                const auto pat = make_pattern(kChunk, static_cast<uint8_t>(b + 10u));
                std::memcpy(pin, pat.data(), kChunk);
                std::memcpy(expected.data() + b * kChunk, pat.data(), kChunk);
                up.submit(slot, dev.data() + b * kChunk, kChunk);
                check(up.armed(slot), "submit arms slot");
                slot ^= 1;
            }
            up.finish();
            check(!up.armed(0) && !up.armed(1), "finish disarms both slots");
            check(!st.slot_inflight[0] && !st.slot_inflight[1], "finish waits both slots");
        }

        check(!st.violation, st.violation_msg.c_str());
        check(dev == expected, "ping-pong copied bytes match expected");
        check(st.alloc_calls == 2 && st.free_calls == 2, "normal alloc/free balanced");
        check(st.submit_calls == 4, "4 submits");
        check(st.wait_calls == 4, "4 waits (2 reuse + 2 finish)");
        const std::vector<std::string> expected_log = {
            "alloc", "alloc",
            "submit:0", "submit:1",
            "wait:0", "submit:0",
            "wait:1", "submit:1",
            "wait:0", "wait:1",
            "free", "free",
        };
        check(st.log == expected_log, "exact ping-pong call ordering");
    }

    // 2. Exception unwind while both slots are armed: destructor MUST wait before free().
    {
        MockState st;
        std::vector<uint8_t> dev(512, 0);
        bool caught = false;
        try {
            PinnedDoubleUploader<MockOps> up(256, MockOps{&st});
            check(up.ready(), "unwind uploader ready");
            uint8_t* p0 = up.begin_slot(0);
            std::memset(p0, 0x11, 128);
            up.submit(0, dev.data(), 128);
            uint8_t* p1 = up.begin_slot(1);
            std::memset(p1, 0x22, 128);
            up.submit(1, dev.data() + 128, 128);
            throw std::runtime_error("simulated mid-upload error");
        } catch (const std::runtime_error&) {
            caught = true;
        }
        check(caught, "exception propagated");
        check(!st.violation, st.violation_msg.c_str());
        check(!st.slot_inflight[0] && !st.slot_inflight[1], "destructor synced armed slots");
        check(st.alloc_calls == 2 && st.free_calls == 2, "unwind alloc/free balanced");
        const std::vector<std::string> expected_log = {
            "alloc", "alloc",
            "submit:0", "submit:1",
            "wait:0", "wait:1",
            "free", "free",
        };
        check(st.log == expected_log, "unwind waits armed slots strictly before free");
    }

    // 3. wait_slot throws during finish(): destructor falls back to sync_all() before free().
    {
        MockState st;
        st.throw_on_wait_call = 1;
        std::vector<uint8_t> dev(512, 0);
        bool caught = false;
        try {
            PinnedDoubleUploader<MockOps> up(256, MockOps{&st});
            uint8_t* p0 = up.begin_slot(0);
            std::memset(p0, 0x33, 64);
            up.submit(0, dev.data(), 64);
            uint8_t* p1 = up.begin_slot(1);
            std::memset(p1, 0x44, 64);
            up.submit(1, dev.data() + 64, 64);
            up.finish();
        } catch (const std::runtime_error&) {
            caught = true;
        }
        check(caught, "wait_slot exception propagated from finish()");
        check(!st.violation, st.violation_msg.c_str());
        check(st.sync_all_calls == 1, "destructor invoked sync_all after failed wait_slot");
        check(st.alloc_calls == 2 && st.free_calls == 2, "failed wait alloc/free balanced");
    }

    // 4. Second alloc() returns nullptr -> !ready() and first buffer freed immediately with zero leaks.
    {
        MockState st;
        st.fail_on_alloc_call = 2;
        {
            PinnedDoubleUploader<MockOps> up(256, MockOps{&st});
            check(!up.ready(), "second alloc nullptr -> !ready()");
            check(st.alloc_calls == 2 && st.free_calls == 1, "first buffer freed immediately on second alloc failure");
            check(up.begin_slot(0) == nullptr, "begin_slot returns nullptr when !ready()");
            up.submit(0, nullptr, 64);
            up.finish();
        }
        check(!st.violation, st.violation_msg.c_str());
        check(st.alloc_calls == 2 && st.free_calls == 1, "no double free on partial alloc failure");
        check(st.submit_calls == 0 && st.wait_calls == 0, "no submit/wait when !ready()");
    }

    // 5. First alloc() returns nullptr -> !ready(), zero frees.
    {
        MockState st;
        st.fail_on_alloc_call = 1;
        {
            PinnedDoubleUploader<MockOps> up(256, MockOps{&st});
            check(!up.ready(), "first alloc nullptr -> !ready()");
        }
        check(!st.violation, st.violation_msg.c_str());
        check(st.alloc_calls == 1 && st.free_calls == 0, "first alloc nullptr does not try second or free");
    }

    // 6. Second alloc() throws -> first buffer freed without leaking.
    {
        MockState st;
        st.throw_on_alloc_call = 2;
        bool caught = false;
        try {
            PinnedDoubleUploader<MockOps> up(256, MockOps{&st});
        } catch (const std::runtime_error&) {
            caught = true;
        }
        check(caught, "second alloc throw propagated");
        check(!st.violation, st.violation_msg.c_str());
        check(st.alloc_calls == 2 && st.free_calls == 1, "first buffer freed when second alloc throws");
    }

    // 7. chunk_bytes == 0 -> !ready(), zero allocs.
    {
        MockState st;
        {
            PinnedDoubleUploader<MockOps> up(0, MockOps{&st});
            check(!up.ready(), "zero chunk_bytes -> !ready()");
        }
        check(st.alloc_calls == 0 && st.free_calls == 0, "zero chunk_bytes skips alloc");
    }

    // 8. wait_slot throws during begin_slot(0) while slot 1 is armed:
    //    destructor waits slot 1 and runs sync_all() before free().
    {
        MockState st;
        st.throw_on_wait_call = 1;
        std::vector<uint8_t> dev(512, 0);
        bool caught = false;
        try {
            PinnedDoubleUploader<MockOps> up(256, MockOps{&st});
            std::memset(up.begin_slot(0), 0x11, 64);
            up.submit(0, dev.data(), 64);
            std::memset(up.begin_slot(1), 0x22, 64);
            up.submit(1, dev.data() + 64, 64);
            (void) up.begin_slot(0);  // wait_slot(0) throws while slot 1 is armed
        } catch (const std::runtime_error&) {
            caught = true;
        }
        check(caught, "begin_slot wait_slot exception propagated");
        check(!st.violation, st.violation_msg.c_str());
        check(st.sync_all_calls == 1, "destructor ran sync_all after begin_slot wait_slot throw");
        check(st.alloc_calls == 2 && st.free_calls == 2, "begin_slot throw alloc/free balanced");
        const std::vector<std::string> expected_log = {
            "alloc", "alloc",
            "submit:0", "submit:1",
            "wait:0", "wait:1",
            "sync_all",
            "free", "free",
        };
        check(st.log == expected_log, "begin_slot throw drains slot 1 + sync_all strictly before free");
    }

    // 9. Prior begin_slot(0) wait_slot failure is NOT clobbered by a later successful begin_slot(1).
    {
        MockState st;
        st.throw_on_wait_call = 1;
        std::vector<uint8_t> dev(512, 0);
        {
            PinnedDoubleUploader<MockOps> up(256, MockOps{&st});
            std::memset(up.begin_slot(0), 0x11, 64);
            up.submit(0, dev.data(), 64);
            std::memset(up.begin_slot(1), 0x22, 64);
            up.submit(1, dev.data() + 64, 64);
            bool caught = false;
            try {
                (void) up.begin_slot(0);
            } catch (const std::runtime_error&) {
                caught = true;
            }
            check(caught, "caught injected begin_slot(0) failure");
            // Subsequent successful begin_slot(1) must NOT clear sync_needed_.
            check(up.begin_slot(1) != nullptr, "subsequent begin_slot(1) succeeds");
        }
        check(!st.violation, st.violation_msg.c_str());
        check(st.sync_all_calls == 1, "sync_needed_ preserved across subsequent begin_slot(1) and synced in dtor");
        check(st.alloc_calls == 2 && st.free_calls == 2, "preserved sync_needed_ alloc/free balanced");
    }

    // 10. submit_slot throws on slot 1 while slot 0 is armed (and slot 1 DMA already queued):
    //     destructor waits slot 0 and runs sync_all() before free().
    {
        MockState st;
        st.throw_on_submit_call = 2;
        std::vector<uint8_t> dev(512, 0);
        bool caught = false;
        try {
            PinnedDoubleUploader<MockOps> up(256, MockOps{&st});
            std::memset(up.begin_slot(0), 0x55, 64);
            up.submit(0, dev.data(), 64);
            std::memset(up.begin_slot(1), 0x66, 64);
            up.submit(1, dev.data() + 64, 64);  // throws after arming slot_inflight[1]
        } catch (const std::runtime_error&) {
            caught = true;
        }
        check(caught, "submit_slot exception propagated");
        check(!st.violation, st.violation_msg.c_str());
        check(st.sync_all_calls == 1, "destructor ran sync_all after submit_slot throw");
        check(!st.slot_inflight[0] && !st.slot_inflight[1], "both slots drained before free");
        check(st.alloc_calls == 2 && st.free_calls == 2, "submit_slot throw alloc/free balanced");
        const std::vector<std::string> expected_log = {
            "alloc", "alloc",
            "submit:0", "submit:1",
            "wait:0", "sync_all",
            "free", "free",
        };
        check(st.log == expected_log, "submit_slot throw waits slot 0 + sync_all strictly before free");
    }

    // 11. submit() with bytes > chunk_bytes_ throws std::invalid_argument without submitting.
    {
        MockState st;
        std::vector<uint8_t> dev(512, 0);
        bool caught_invalid = false;
        {
            PinnedDoubleUploader<MockOps> up(256, MockOps{&st});
            check(up.ready(), "oversized submit uploader ready");
            (void) up.begin_slot(0);
            try {
                up.submit(0, dev.data(), 257);
            } catch (const std::invalid_argument&) {
                caught_invalid = true;
            }
            check(caught_invalid, "submit(bytes > chunk_bytes_) threw std::invalid_argument");
            check(!up.armed(0), "failed oversized submit did not arm slot");
        }
        check(!st.violation, st.violation_msg.c_str());
        check(st.submit_calls == 0 && st.wait_calls == 0 && st.sync_all_calls == 0, "oversized submit did not touch ops");
        check(st.alloc_calls == 2 && st.free_calls == 2, "oversized submit alloc/free balanced");
    }

    std::puts("PASS PinnedDoubleUploader");
}

}  // namespace

int main() {
    test_pack_pinned_expert_slot();
    test_plan_pinned_batches();
    test_pinned_double_uploader();
    return 0;
}
