// src/poly/conversations_test.cpp - Conversations against an engine whose state can be checked: after every
// request the engine must hold exactly what reading the prompt from its first token gives.
//
//   g++ -std=c++20 src/poly/conversations_test.cpp src/poly/spill.cpp -o conversations_test && ./conversations_test
#include "conversations.hpp"
#include "shared_prefix_writer.hpp"

#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <random>
#include <thread>
#include <unordered_map>

using strata::poly::CacheOptions;
using strata::poly::Conversations;
using strata::poly::DiskPrefixLoad;
using strata::poly::PrefixStreamLoader;

namespace {

int checks = 0;
void check(bool ok, const char* what) {
    ++checks;
    if (!ok) {
        std::fprintf(stderr, "FAIL: %s\n", what);
        std::exit(1);
    }
}

uint64_t mix(uint64_t h, int32_t t) { return (h ^ (uint64_t) (uint32_t) t) * 0x9E3779B97F4A7C15ull + 0x7F4A7C15ull; }

// The recurrent state is a hash of the tokens read.  A token leaves two rows, as the real engine's layers do: the
// hash after it, and the token.
struct Fake {
    static constexpr int64_t ctx = 1 << 16;
    uint64_t h = 1;
    int64_t at = 0, read = 0;
    mutable int64_t save_state_calls = 0;
    mutable int64_t save_rows_calls = 0;
    int64_t load_rows_calls = 0;
    size_t state = 8;   // bytes a checkpoint takes; the hash is the first 8
    std::vector<uint64_t> a = std::vector<uint64_t>(ctx), b = std::vector<uint64_t>(ctx);

    void reset() { h = 1, at = 0; }
    void eval(const int32_t* t, int64_t n) {
        for (int64_t i = 0; i < n; ++i, ++at, ++read) {
            a[(size_t) at] = h = mix(h, t[i]);
            b[(size_t) at] = (uint64_t) t[i];
        }
    }
    size_t state_bytes() const { return state; }
    void save_state(uint8_t* dst) const {
        ++save_state_calls;
        std::memcpy(dst, &h, 8);
    }
    void load_state(const uint8_t* src, int64_t pos) { std::memcpy(&h, src, 8), at = pos; }
    size_t row_bytes() const { return 16; }
    void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
        ++save_rows_calls;
        std::memcpy(dst, &a[(size_t) first], (size_t) n * 8);
        std::memcpy(dst + n * 8, &b[(size_t) first], (size_t) n * 8);
    }
    void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
        ++load_rows_calls;
        std::memcpy(&a[(size_t) first], src + (first - from) * 8, (size_t) n * 8);
        std::memcpy(&b[(size_t) first], src + count * 8 + (first - from) * 8, (size_t) n * 8);
    }

    bool holds(const std::vector<int32_t>& ids) const {
        uint64_t x = 1;
        for (size_t i = 0; i < ids.size(); ++i)
            if (a[i] != (x = mix(x, ids[i])) || b[i] != (uint64_t) ids[i]) return false;
        return at == (int64_t) ids.size() && h == x;
    }
};

// Above zero: the prompts are read this many tokens at a time, past the checkpoints inside (inside()), as an
// engine does that reads several calls together.  Zero: a call at a time, up to the next checkpoint.
int64_t far = 0;
// Above zero: one such read in so many is given up part way (rewind()), and the request is made again.
unsigned quits = 0;

struct Chat {
    Fake e;
    Conversations<Fake> kept;
    std::mt19937 rng{7};
    std::vector<std::pair<int64_t, uint8_t*>> due;
    explicit Chat(const CacheOptions& o) : kept(e, o) {}

    // A request as the server makes it: the prompt, where its last turn begins, then `reply` generated tokens.
    // Returns where the prompt was taken up, and leaves the tokens the engine then holds in `ids`.
    int64_t ask(std::vector<int32_t>& ids, int reply = 3, int64_t turn = -1, int64_t prefix = -1,
                bool auto_capture = false) {
        const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
        kept.turn_at(turn);
        if (prefix > 0 && prefix < n) kept.prefix_at(prefix);
        check(from >= 0 && from < n && e.at == from, "a prompt is taken up before its last token");
        for (int64_t i = from; i < n;) {
            const bool last = i == n - 1;
            const int64_t room = std::min<int64_t>(n - 1 - i, far > 0 ? far : 100);
            const int64_t m = last ? 1 : far > 0 ? room : kept.until_checkpoint(i, room);
            kept.before(i, last);
            if (far > 0 && !last && quits > 0 && rng() % quits == 0) {
                // the engine got part of the way, a state among the ones due written or not, and stopped
                kept.inside(i, m, due);
                e.eval(ids.data() + i, m / 2);
                if (!due.empty() && due[0].second && due[0].first <= m / 2) e.save_state(due[0].second);
                e.h ^= 0x5EEDull;
                const int64_t back = kept.rewind();
                check(back <= i && e.at == back && e.holds(kept.seq()), "a read given up leaves the last checkpoint");
                return ask(ids, reply, turn, prefix, auto_capture);
            }
            if (far > 0 && !last) {
                kept.inside(i, m, due);
                int64_t done = 0;
                for (const auto& d : due) {   // the engine writes a state when it has read up to it
                    e.eval(ids.data() + i + done, d.first - done);
                    done = d.first;
                    if (d.second) e.save_state(d.second);
                }
                e.eval(ids.data() + i + done, m - done);
            } else {
                e.eval(ids.data() + i, m);
            }
            kept.read(ids.data() + i, m);
            i += m;
        }
        kept.prompt_was(n);
        for (int k = 0; k < reply; ++k) {
            const int32_t t = 1000000 + (int32_t) (rng() % 1000);
            e.eval(&t, 1);
            kept.read(&t, 1);
            ids.push_back(t);
        }
        check(e.holds(ids) && kept.seq() == ids, "the engine holds the prompt and the reply");
        if (auto_capture && prefix > 0 && prefix < n) (void) kept.pin_auto_prefix(prefix);
        kept.release();   // between requests, as the server does: what comes back is read from the file cache
        return from;
    }
};

std::vector<int32_t> text(int seed, int n) {
    std::vector<int32_t> v((size_t) n);
    std::mt19937 r((unsigned) seed);
    for (int32_t& t : v) t = (int32_t) (r() % 50000);
    return v;
}

std::vector<int32_t> operator+(std::vector<int32_t> a, const std::vector<int32_t>& b) {
    a.insert(a.end(), b.begin(), b.end());
    return a;
}

CacheOptions options(int64_t park_mib, int slots = 4) {
    CacheOptions o;
    o.every = 2048;
    o.park_mib = park_mib;
    o.park_slots = slots;
    return o;
}

void one_conversation() {
    Chat c(options(0));
    std::vector<int32_t> a = text(1, 5000);
    check(c.ask(a) == 0, "a first prompt is read from its start");
    const std::vector<int32_t> turn1 = a;
    a = a + text(2, 300);
    check(c.ask(a) == (int64_t) turn1.size(), "a prompt that goes on from the reply goes on from the engine");

    // the client sends the reply back in other tokens: back to the checkpoint before the first prompt's last token
    std::vector<int32_t> b(turn1.begin(), turn1.begin() + 5000);
    b = b + text(3, 400);
    check(c.ask(b) == 4999, "a rewritten reply costs the reply");

    // an edit far back: the last checkpoint before it
    std::vector<int32_t> d(b.begin(), b.begin() + 3000);
    d = d + text(4, 100);
    check(c.ask(d) == 2048, "an edit goes back to the checkpoint before it");
    check(c.kept.parked() == 0, "nothing is parked without a budget");

    std::vector<int32_t> other = text(5, 4000);
    check(c.ask(other) == 0, "another conversation starts from nothing");
    check(c.ask(d) == 0, "and without a budget the first one is gone");
}

void two_conversations() {
    Chat c(options(64));
    std::vector<int32_t> a = text(1, 9000), b = text(2, 3000);
    c.ask(a);
    c.ask(b);
    check(c.kept.parked() == 1, "the first conversation is parked");
    a = a + text(3, 200);
    const int64_t before = c.e.read;
    check(c.ask(a) == 8999, "it comes back at the end of its prompt");
    check(c.e.read - before == 3 + 200 + 1 + 3, "and only the reply and the new turn are read");
    b = b + text(4, 100);
    check(c.ask(b) == 2999, "so does the second");

    // a side request too short to be worth a slot
    std::vector<int32_t> title = text(6, 300);
    c.ask(title);
    a = a + text(7, 50);
    check(c.ask(a) > 9000, "a short request between two turns costs nothing");
    check(c.kept.parked() == 1, "and is not kept");
}

void shared_start() {
    Chat c(options(64));
    const std::vector<int32_t> sys = text(1, 5000);
    std::vector<int32_t> a = sys + text(2, 6000), sub = sys + text(3, 2500);
    c.ask(a);
    check(c.ask(sub) == 4096, "a prompt with the same start takes it from the checkpoint inside");
    check(c.kept.parked() == 1, "and the first conversation is kept whole");
    sub = sub + text(4, 100);
    check(c.ask(sub) == 7503, "the second goes on from where the engine is");
    a = a + text(5, 100);
    check(c.ask(a) == 10999, "and so does the first");
    std::vector<int32_t> sub2 = sys + text(6, 2500);
    check(c.ask(sub2) == 4096, "a third shares the start again");
    check(c.kept.parked() == 2, "with both others parked");
}

// The server says where a prompt's last turn begins.  The chat's next request has the reply in other tokens than
// the ones the prompt ended with after the turn's header (a template drops the reply's thinking): it goes on from
// the turn, and not from a checkpoint thousands of tokens back.
void last_turn() {
    const std::vector<int32_t> sys = text(1, 5000), head = text(2, 3), think = text(3, 2);
    Chat c(options(64));
    std::vector<int32_t> a = sys + head + think;
    check(c.ask(a, 3, 5000) == 0, "a first prompt is read from its start");
    std::vector<int32_t> b = sys + head + text(4, 300) + head + think;
    check(c.ask(b, 3, 5303) == 5000, "the next turn goes on from where the last one began");
    std::vector<int32_t> d = sys + head + text(4, 300) + head + text(5, 200) + head + think;
    check(c.ask(d, 3, 5506) == 5303, "and so does the one after it");

    Chat e(options(64));
    a = sys + head + think;
    e.ask(a);
    b = sys + head + text(4, 300) + head + think;
    check(e.ask(b) == 4096, "without the place, the checkpoint before the last token is past where they differ");
}

void limits() {
    // two slots: a third conversation pushes out the one not used for longest
    Chat c(options(64, 2));
    std::vector<int32_t> v[4] = {text(1, 3000), text(2, 3000), text(3, 3000), text(4, 3000)};
    for (auto& x : v) c.ask(x);
    check(c.kept.parked() == 2 && c.kept.evictions() == 1, "the slots bound what is parked");
    v[0] = v[0] + text(5, 10);
    check(c.ask(v[0]) == 0, "the pushed-out conversation is read again");
    v[2] = v[2] + text(6, 10);
    check(c.ask(v[2]) == 2999, "a kept one is not");

    // a budget of 1 MiB with checkpoints of 300 KiB: a parked conversation holds one checkpoint and its rows
    Chat d(options(1, 8));
    d.e.state = 300 << 10;
    std::vector<int32_t> w[4] = {text(1, 1500), text(2, 1500), text(3, 1500), text(4, 1500)};
    for (auto& x : w) d.ask(x);
    check(d.kept.parked_bytes() <= (1u << 20) && d.kept.parked() == 3, "the budget bounds what is parked");
    for (auto& x : w) d.ask(x = x + text(9, 5));

    // the host says no
    CacheOptions o = options(64);
    o.admit = [](size_t) { return false; };
    Chat e(o);
    std::vector<int32_t> p = text(1, 3000), q = text(2, 3000);
    e.ask(p);
    e.ask(q);
    check(e.kept.parked() == 0, "nothing is parked when the host has no memory to spare");
}

using Restored = Conversations<Fake>::Restored;

std::vector<uint8_t> saved(Chat& c) {
    std::vector<uint8_t> f;
    check(c.kept.save(1000, [&](const void* p, size_t n) {
              f.insert(f.end(), (const uint8_t*) p, (const uint8_t*) p + n);
              return true;
          }),
          "a conversation is saved");
    check(f.size() == c.kept.save_bytes(), "in the bytes it said it takes");
    return f;
}

// Restores f, of which only the first `have` bytes can be read.
Restored restored(Chat& c, const std::vector<uint8_t>& f, size_t have = SIZE_MAX, int64_t most = Fake::ctx) {
    size_t at = 0;
    return c.kept.restore(f.size(), most, 1000, [&](void* p, size_t n) {
        if (n > std::min(have, f.size()) - at) return false;
        std::memcpy(p, f.data() + at, n);
        at += n;
        return true;
    });
}

// A session file: a conversation leaves one engine as bytes and takes another, with its checkpoints.
void session_files() {
    Chat a(options(0));
    std::vector<int32_t> ids = text(1, 5000);
    a.ask(ids);
    const std::vector<uint8_t> f = saved(a);
    check(a.e.holds(ids) && a.kept.seq() == ids, "saving leaves the conversation as it was");

    Chat b(options(0));
    check(restored(b, f) == Restored::ok && b.e.holds(ids) && b.kept.seq() == ids, "another engine takes it whole");
    std::vector<int32_t> next = ids + text(2, 300);
    const int64_t before = b.e.read;
    check(b.ask(next) == (int64_t) ids.size(), "and the next turn goes on from its end");
    check(b.e.read - before == 300 + 3, "reading the new turn and the reply only");

    Chat c(options(0));
    restored(c, f);
    std::vector<int32_t> edit(ids.begin(), ids.begin() + 4500);
    edit = edit + text(3, 100);
    check(c.ask(edit) == 4096, "an edit goes back to a checkpoint that came with it");
    Chat c2(options(0));
    restored(c2, f);
    std::vector<int32_t> early(ids.begin(), ids.begin() + 3000);
    early = early + text(11, 100);
    check(c2.ask(early) == 0, "and one before the two checkpoints a file has is read from the start");

    Chat d(options(64));
    std::vector<int32_t> mine = text(4, 3000);
    d.ask(mine);
    check(restored(d, f) == Restored::ok && d.e.holds(ids) && d.kept.parked() == 1, "the one in the engine is parked");
    mine = mine + text(5, 10);
    check(d.ask(mine) == 2999, "and comes back");
    next = ids + text(6, 20);
    check(d.ask(next) == (int64_t) ids.size(), "and so does the restored one, parked in its turn");

    Chat e(options(64));
    std::vector<int32_t> held = text(7, 2000);
    e.ask(held);
    std::vector<uint8_t> g = f;
    g.pop_back();
    check(restored(e, g) == Restored::other, "bytes that do not add up are refused");
    check(restored(e, f, SIZE_MAX, 5000) == Restored::other, "and a conversation longer than the context");
    e.e.state = 16;
    check(restored(e, f) == Restored::other, "and a file of an engine with another state");
    check(e.e.holds(held) && e.kept.seq() == held && e.kept.parked() == 0, "a refused file changes nothing");

    Chat h(options(64));
    std::vector<int32_t> was = text(8, 3000);
    h.ask(was);
    check(restored(h, f, f.size() - 100) == Restored::cut && h.kept.seq().empty() && h.e.at == 0,
          "a file that ends inside its rows leaves the engine empty");
    was = was + text(9, 10);
    check(h.ask(was) == 2999, "and the conversation it held parked");

    CacheOptions tight = options(64);
    tight.admit = [](size_t) { return false; };
    Chat t(tight);
    std::vector<int32_t> gone = text(10, 3000);
    t.ask(gone);
    check(restored(t, f) == Restored::ok && t.e.holds(ids) && t.kept.parked() == 0,
          "a host with no memory to spare for parking still takes the file");
}

// Pins f, of which only the first `have` bytes can be read.
Restored pinned(Chat& c, const std::vector<uint8_t>& f, size_t have = SIZE_MAX) {
    size_t at = 0;
    return c.kept.pin(f.size(), Fake::ctx, 1000, [&](void* p, size_t n) {
        if (n > std::min(have, f.size()) - at) return false;
        std::memcpy(p, f.data() + at, n);
        at += n;
        return true;
    });
}

// A pinned conversation: a system prompt that every chat starts with, read once and saved.  A new chat goes on
// from its end whatever took the engine since, and neither the slots nor the budget nor a long chat push it out.
void pinned_prompt() {
    const std::vector<int32_t> sys = text(1, 3000);
    Chat maker(options(0));
    std::vector<int32_t> ids = sys;
    maker.ask(ids, 0);
    const std::vector<uint8_t> f = saved(maker);

    for (const int64_t budget : {0, 64}) {
        Chat c(options(budget, 2));
        check(pinned(c, f) == Restored::ok && c.kept.pinned_tokens() == 3000 && c.e.at == 0 && c.e.read == 0,
              "a file is pinned without touching the engine");
        std::vector<int32_t> q = sys + text(2, 50);
        check(c.ask(q) == 3000 && c.e.read == 50 + 3, "a chat that starts with it reads its own tokens only");
        q = sys + text(3, 60);
        check(c.ask(q) == 3000, "and so does the next new chat");
        for (int k = 0; k < 4; ++k) {
            std::vector<int32_t> other = text(10 + k, 9000);
            c.ask(other);
        }
        q = sys + text(4, 70);
        check(c.ask(q) == 3000, "after other conversations took the engine and every slot, a new chat still does");
        check(c.kept.parked() <= 2 && c.kept.parked_bytes() <= ((size_t) budget << 20),
              "it is outside the slots and the budget");
        std::vector<int32_t> big = sys + text(5, 30000);
        c.ask(big);
        q = sys + text(6, 10);
        check(c.ask(q) == 3000, "after a long chat that began from it, the next one starts there again");
        std::vector<int32_t> part(sys.begin(), sys.begin() + 2500);
        part = part + text(7, 10);
        check(c.ask(part) == 2048, "a prompt that leaves it inside takes its checkpoint before that place");
        q = sys + text(8, 5);
        check(c.ask(q) == 3000, "and it is whole for the chat after that");
    }

    Chat d(options(64));
    check(pinned(d, f, f.size() - 100) == Restored::cut && d.kept.pinned_tokens() == 0, "a file cut short pins nothing");
    std::vector<int32_t> q = sys + text(9, 5);
    check(d.ask(q) == 0, "and the prompt is read from its start");
}

void multi_slot_host_ram_pins() {
    const std::vector<int32_t> common = text(100, 1200);
    const std::vector<int32_t> meta = common + text(200, 1800);        // 3000 tokens
    const std::vector<int32_t> alter_ego = common + text(300, 600);    // 1800 tokens

    Chat c(options(64, 2));
    std::vector<int32_t> m = meta;
    c.ask(m, 0);
    check(c.kept.pin_current("meta", true) == Restored::ok, "pin_current captures meta");
    check(c.kept.pinned_count() == 1 && c.kept.pinned_tokens("meta") == 3000, "meta tokens recorded");
    const std::vector<uint8_t> meta_bin = saved(c);

    std::vector<int32_t> a = alter_ego;
    c.ask(a, 0);
    check(c.kept.pin_current("alter_ego", true) == Restored::ok, "pin_current captures alter_ego");
    check(c.kept.pinned_count() == 2 && c.kept.pinned_tokens("alter_ego") == 1800, "both pins coexist");
    const std::vector<uint8_t> alter_bin = saved(c);

    // Longer match vs shorter match, alternating slots with parallel=1
    std::vector<int32_t> qm1 = meta + text(400, 40);
    int64_t read_before = c.e.read;
    check(c.ask(qm1) == 3000 && (c.e.read - read_before) == 40 + 3, "meta pin hit restores all 3000 tokens");
    std::vector<int32_t> qa1 = alter_ego + text(500, 35);
    read_before = c.e.read;
    check(c.ask(qa1) == 1800 && (c.e.read - read_before) == 35 + 3, "alternating to alter_ego hits 1800 tokens");
    for (int k = 0; k < 4; ++k) {
        std::vector<int32_t> noise = text(600 + k, 4000);
        c.ask(noise);
        c.kept.release();
    }
    std::vector<int32_t> qm2 = meta + text(700, 25);
    check(c.ask(qm2) == 3000, "meta remains pinned after unrelated traffic and release() cycles");
    std::vector<int32_t> qa2 = alter_ego + text(800, 20);
    check(c.ask(qa2) == 1800, "alter_ego remains pinned too");

    Chat restarted(options(0, 1));
    auto load = [&](const std::string& name, const std::vector<uint8_t>& bytes) {
        size_t at = 0;
        return restarted.kept.pin_named(name, true, bytes.size(), Fake::ctx, 1000, [&](void* p, size_t n) {
            if (n > bytes.size() - at) return false;
            std::memcpy(p, bytes.data() + at, n);
            at += n;
            return true;
        });
    };
    check(load("meta", meta_bin) == Restored::ok && load("alter_ego", alter_bin) == Restored::ok,
          "restarted engine reloads persisted multi-slot .bin pins");
    check(restarted.kept.pinned_count() == 2 && restarted.e.at == 0 && restarted.e.read == 0,
          "reload touches neither engine KV nor position");
    std::vector<int32_t> qr1 = meta + text(900, 15);
    check(restarted.ask(qr1) == 3000, "reloaded meta resumes at 3000");
    std::vector<int32_t> qr2 = alter_ego + text(901, 15);
    check(restarted.ask(qr2) == 1800, "reloaded alter_ego resumes at 1800");

    // Unpinning one slot keeps the other intact
    check(restarted.kept.unpin_named("meta") && !restarted.kept.unpin_named("meta"), "unpin_named removes target only");
    check(restarted.kept.pinned_count() == 1 && restarted.kept.pinned_tokens("alter_ego") == 1800,
          "remaining pin survives unpin_named");
}

void resident_pin_skips_spill_and_respects_budget() {
    // Verify resident Spill blob stays in heap across release(), whereas normal Spill leaves heap.
    const size_t n = (size_t(3) << 20) + 64;
    auto resident = std::make_shared<const strata::poly::Spill>(n);
    check(resident->pin_ram() && resident->is_pinned_ram(), "pin_ram marks blob resident");
    for (int i = 0; i < 20; ++i) {
        resident->release();
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    check(resident->has_heap(), "resident pinned blob never leaves heap RAM");
    resident->unpin_ram();
    check(!resident->is_pinned_ram(), "unpin_ram clears residency lock");

    // pin_mib LRU eviction
    CacheOptions o = options(0, 1);
    o.pin_mib = 2;   // each 500-token pin with marks at 499 & 500 takes ~1.18 MiB; 2 pins (~2.36 MiB) exceed 2 MiB
    Chat bounded(o);
    bounded.e.state = 600 << 10;
    std::vector<int32_t> p1 = text(10, 500);
    bounded.ask(p1, 0);
    check(bounded.kept.pin_current("first", true) == Restored::ok, "first pin fits 2 MiB budget");
    std::vector<int32_t> p2 = text(20, 500);
    bounded.ask(p2, 0);
    check(bounded.kept.pin_current("second", true) == Restored::ok, "second pin evicts LRU first pin to fit");
    check(bounded.kept.pinned_count() == 1 && bounded.kept.pinned_tokens("first") == 0 &&
          bounded.kept.pinned_tokens("second") == 500,
          "LRU pin evicted cleanly while newest pin kept");
}

void evict_to_ram_budget_cases() {
    constexpr uint64_t MiB = uint64_t(1) << 20;
    uint64_t sim_avail = 4096 * MiB;
    bool return_unknown = false;

    CacheOptions o = options(64, 4);
    o.available = [&]() -> std::optional<uint64_t> {
        if (return_unknown) return std::nullopt;
        return sim_avail;
    };

    Chat maker(options(0));
    std::vector<int32_t> pin_ids = text(77, 1500);
    maker.ask(pin_ids, 0);
    const std::vector<uint8_t> pin_bin = saved(maker);

    Chat c(o);
    check(pinned(c, pin_bin) == Restored::ok && c.kept.pinned_count() == 1, "pinned entry present before RAM pressure");

    std::vector<int32_t> p1 = text(1, 2200), p2 = text(2, 2200), p3 = text(3, 2200), cur_p = text(4, 2200);
    c.ask(p1);
    c.ask(p2);
    c.ask(p3);
    c.ask(cur_p);   // cur_p is cur_; p1, p2, p3 are parked in LRU order (p1 oldest)
    check(c.kept.parked() == 3, "three conversations parked before pressure");

    // Above floor: 0 evictions.
    check(c.kept.evict_to_ram_budget(3072 * MiB) == 0 && c.kept.parked() == 3, "above floor evicts nothing");

    // Unknown reading: fail-safe, 0 evictions.
    return_unknown = true;
    check(c.kept.evict_to_ram_budget(3072 * MiB) == 0 && c.kept.parked() == 3, "nullopt available evicts nothing");
    return_unknown = false;

    // Unset available callback: 0 evictions.
    Chat no_cb(options(64, 4));
    std::vector<int32_t> u1 = text(51, 2200), u2 = text(52, 2200);
    no_cb.ask(u1);
    no_cb.ask(u2);
    check(no_cb.kept.evict_to_ram_budget(uint64_t(1) << 40) == 0 && no_cb.kept.parked() == 1,
          "unset available callback evicts nothing");

    // Gradual recovery simulation: each evicted parked slot raises simulated avail by 200 MiB.
    uint64_t base_free = 2800 * MiB;
    CacheOptions o3 = options(64, 4);
    std::unique_ptr<Chat> dyn;
    o3.available = [&]() -> std::optional<uint64_t> {
        const size_t cur_parked = dyn ? dyn->kept.parked() : 3;
        const size_t evicted_so_far = 3 > cur_parked ? (3 - cur_parked) : 0;
        return base_free + evicted_so_far * 200 * MiB;
    };
    dyn = std::make_unique<Chat>(o3);
    check(pinned(*dyn, pin_bin) == Restored::ok, "pinned entry loaded");
    std::vector<int32_t> q1 = text(11, 2200), q2 = text(12, 2200), q3 = text(13, 2200), qcur = text(14, 2200);
    dyn->ask(q1);
    dyn->ask(q2);
    dyn->ask(q3);
    dyn->ask(qcur);
    check(dyn->kept.parked() == 3 && dyn->kept.parked_bytes() > 0, "3 parked with nonzero bytes before pressure");

    // Floor = 3072 MiB, base_free = 2800 MiB -> shortfall 272 MiB -> 2 LRU evictions (q1, q2) reach 3200 MiB!
    const size_t ev = dyn->kept.evict_to_ram_budget(3072 * MiB);
    check(ev == 2 && dyn->kept.parked() == 1 && dyn->kept.evictions() == 2,
          "evict_to_ram_budget stops once avail recovers past floor");
    check(dyn->kept.pinned_tokens() == 1500 && dyn->kept.seq() == qcur, "pinned and cur_ preserved");

    // Verify q1 (LRU) was evicted while q3 (MRU) stayed parked!
    std::vector<int32_t> q1_next = q1 + text(15, 5);
    check(dyn->ask(q1_next) == 0, "oldest parked q1 was evicted");
    std::vector<int32_t> q3_next = q3 + text(16, 5);
    check(dyn->ask(q3_next) > 2000, "most recent parked q3 remained cached");

    // Concurrent reader/evictor thread safety check.
    base_free = 1000 * MiB;
    std::atomic<bool> stop_threads{false};
    std::thread reader([&] {
        while (!stop_threads.load()) {
            (void) dyn->kept.parked();
            (void) dyn->kept.parked_bytes();
            (void) dyn->kept.evictions();
            (void) dyn->kept.seq();
            (void) dyn->kept.pinned_tokens();
        }
    });
    for (int k = 0; k < 50; ++k) (void) dyn->kept.evict_to_ram_budget(3072 * MiB);
    stop_threads.store(true);
    reader.join();
    check(dyn->kept.parked() == 0 && dyn->kept.pinned_tokens() == 1500,
          "concurrent evict_to_ram_budget drains parked slots safely without touching pinned");

    // Verify eviction log deduplicates shared pinned_ blobs (reports 0 MiB freed instead of counting shared pin).
    std::FILE* log_f = std::tmpfile();
    if (log_f) {
        CacheOptions maker_shared_opts = options(0);
        maker_shared_opts.every = 100;
        maker_shared_opts.checkpoints = 32;
        CacheOptions lo = options(256, 4);
        lo.every = 100;
        lo.checkpoints = 32;
        lo.log = log_f;
        uint64_t fake_avail = 2000 * MiB;
        lo.available = [&]() -> std::optional<uint64_t> { return fake_avail; };
        auto maker_shared = std::make_unique<Chat>(maker_shared_opts);
        maker_shared->e.state = 64 * 1024;   // 64 KiB * 24 marks = 1.5 MiB shared by pinned_
        std::vector<int32_t> pin_seq = text(77, 2500);
        maker_shared->ask(pin_seq, 0);
        const std::vector<uint8_t> pin_bytes = saved(*maker_shared);

        Chat shared_chat(lo);
        shared_chat.e.state = 64 * 1024;
        check(pinned(shared_chat, pin_bytes) == Restored::ok, "shared pinned loaded");
        std::vector<int32_t> s1 = pin_seq + text(78, 10);
        std::vector<int32_t> s2 = pin_seq + text(79, 10);
        shared_chat.ask(s1, 2);
        shared_chat.ask(s2, 2);
        check(shared_chat.kept.parked() == 1 && shared_chat.kept.parked_bytes() < 1 * MiB,
              "parked slot sharing pinned blob excludes pinned bytes from held");
        fake_avail = 1000 * MiB;
        check(shared_chat.kept.evict_to_ram_budget(3072 * MiB) == 1, "shared parked slot evicted");
        std::fflush(log_f);
        std::rewind(log_f);
        char buf[1024] = {};
        const size_t nread = std::fread(buf, 1, sizeof(buf) - 1, log_f);
        buf[nread] = '\0';
        std::fclose(log_f);
        check(std::strstr(buf, "(0 MiB)") != nullptr,
              "evict_to_ram_budget log reports 0 MiB freed rather than counting shared pinned blob");
    }
}

// Any order of prompts over conversations that share starts, under any options: the engine always ends up
// holding the prompt.  Now and then the conversation is saved as a session file, and one saved earlier comes back.
// Half the rounds have a pinned conversation, which some prompts start with.
void any_order() {
    std::mt19937 rng(11);
    const int64_t every[] = {0, 64, 256, 1000}, budget[] = {0, 1, 64};
    for (int round = 0; round < 60; ++round) {
        CacheOptions o;
        o.checkpoints = (int) (rng() % 5);
        o.every = every[rng() % 4];
        o.park_mib = budget[rng() % 3];
        o.park_slots = (int) (rng() % 4);
        o.park_min = rng() % 2 ? 200 : 0;
        Chat c(o);
        c.e.state = rng() % 2 ? 100 << 10 : 8;
        c.rng.seed((unsigned) round);
        std::vector<std::vector<int32_t>> chats;
        std::vector<std::vector<uint8_t>> files;
        std::vector<int32_t> sys;
        if (rng() % 2) {
            Chat maker(o);
            maker.e.state = c.e.state;
            sys = text((int) rng(), 300 + (int) (rng() % 3000));
            std::vector<int32_t> read = sys;
            maker.ask(read, 0);
            check(pinned(c, saved(maker)) == Restored::ok, "a conversation is pinned");
            chats.push_back(sys);
        }
        for (int step = 0; step < 40; ++step) {
            if (!c.kept.seq().empty() && rng() % 6 == 0) {
                files.push_back(saved(c));
                check(restored(c, files[rng() % files.size()]) == Restored::ok && c.e.holds(c.kept.seq()),
                      "a session file comes back whole");
            }
            std::vector<int32_t> ids;
            const unsigned what = rng() % 10;
            if (chats.empty() || what == 0) {
                ids = text((int) rng(), 1 + (int) (rng() % 1500));
            } else {
                ids = chats[rng() % chats.size()];
                if (what < 4) ids.resize(1 + rng() % ids.size());   // goes on from somewhere inside
                ids = ids + text((int) rng(), (int) (rng() % 400));
            }
            const int64_t turn = rng() % 2 ? (int64_t) (rng() % ids.size()) : -1;
            c.ask(ids, (int) (rng() % 5), turn);
            chats.push_back(ids);
            check(c.kept.parked() <= (size_t) std::max(o.park_slots, 0), "no more parked than slots");
            check(c.kept.parked_bytes() <= ((size_t) o.park_mib << 20), "no more parked than the budget");
        }
    }
}

}  // namespace

// A long prompt read in one go has more checkpoints due than a conversation keeps.  Only the ones it keeps get a
// state, and they are the ones that reading up to each checkpoint in turn leaves: where a prompt that goes on
// from each place is taken up says which are there.
void long_read() {
    std::vector<int64_t> left[2];
    const std::vector<int32_t> a = text(1, 31000);
    for (int way = 0; way < 2; ++way) {
        far = way ? 40000 : 0;
        for (int64_t place = 2048; place < 31000; place += 2048) {
            Chat c(options(0));
            c.e.state = 1 << 20;
            std::vector<int32_t> first = a;
            check(c.ask(first) == 0, "a first prompt is read from its start");
            std::vector<int32_t> b(a.begin(), a.begin() + place + 1);
            b = b + text(3, 5);
            left[way].push_back(c.ask(b));
        }
    }
    far = 0;
    check(left[0] == left[1], "a read past its checkpoints keeps the ones a read to each of them keeps");
    const std::vector<int64_t> six = {0,     0,     0,     8192,  8192,  8192,  8192, 16384,
                                      16384, 16384, 22528, 22528, 22528, 28672, 30720};
    check(left[1] == six, "which are five of the fifteen inside, beside the one before the prompt's last token");
}

// What is kept leaves the heap for a temporary file after a release, and reads back the same, before and after its
// pages leave the process again.  The writer is a thread: the heap goes once it is done and a release follows.
void spill() {
    const size_t n = (size_t(3) << 20) + 123;   // not a whole number of pages
    auto s = std::make_shared<const strata::poly::Spill>(n);
    uint8_t* heap = s->data();
    check(heap != nullptr && s->bytes() == n, "a spill has its bytes");
    for (size_t i = 0; i < n; ++i) heap[i] = (uint8_t) (i * 131 + (i >> 9));
    std::vector<uint8_t> want(heap, heap + n);
    s->release();   // hands it to the writer
    const uint8_t* p = heap;
    for (int k = 0; k < 500 && p == heap; ++k) {
        std::this_thread::sleep_for(std::chrono::milliseconds(10));
        s->release();   // frees the heap once it is written
        p = s->data();
    }
    check(p != heap, "the heap is let go once the file holds it");
    check(std::memcmp(p, want.data(), n) == 0, "the file holds the same bytes");
    s->release();   // the pages the read brought back leave the process
    check(std::memcmp(s->data(), want.data(), n) == 0, "and reads back the same after its pages left");
}

void auto_shared_prefix() {
    // 0. Strict byte-identical default: when auto_prefix_mib == 0, prefix_at() is a complete no-op
    //    (takes no checkpoint, does not split reads, and pin_auto_prefix() rejects).
    {
        CacheOptions off = options(0, 0);
        check(off.auto_prefix_mib == 0, "auto_prefix_mib defaults to 0");
        Chat c(off);
        const std::vector<int32_t> sys = text(299, 512);
        std::vector<int32_t> p1 = sys + text(300, 120);
        c.kept.resume(p1);
        c.kept.prefix_at(512);
        check(c.kept.until_checkpoint(0, 1000) == 1000, "prefix_at() is a no-op when auto_prefix_mib == 0");
        c.ask(p1, 1, -1, 512, true);
        check(c.kept.auto_prefix_count() == 0 && c.kept.auto_prefix_bytes() == 0,
              "nothing auto-pinned when auto_prefix_mib == 0");
        std::vector<int32_t> p2 = sys + text(298, 80);
        check(c.kept.max_reach(p2) == 0, "no checkpoint was taken at 512 when auto_prefix_mib == 0");
    }

    // 1. Capture, idempotent re-capture, cross-request reuse after unrelated prompt wipes cur_,
    //    and zero-copy reuse when cur_ still shares rows.
    for (const int64_t f : {int64_t(0), int64_t(6000), int64_t(700)}) {
        far = f;
        CacheOptions o = options(0, 0);   // NO parked conversation cache at all!
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);

        const std::vector<int32_t> sys = text(301, 512);
        std::vector<int32_t> a = sys + text(302, 120);
        check(c.ask(a, 1, 550, 512, true) == 0, "first shared-prefix prompt reads from 0");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 512 &&
                  c.kept.auto_prefix_bytes() > 0,
              "auto_prefix captured 512 tokens");
        check(c.kept.pinned_count() == 0 && c.kept.pinned_tokens() == 0 && c.kept.pinned_bytes() == 0,
              "auto_prefix is completely separate from explicit pinned_");

        // Idempotent re-capture: zero extra save_rows calls, count stays 1
        const int64_t saves_before = c.e.save_rows_calls;
        check(c.kept.pin_auto_prefix(512) == Restored::ok, "idempotent pin_auto_prefix returns ok");
        check(c.e.save_rows_calls == saves_before && c.kept.auto_prefix_count() == 1,
              "idempotent pin_auto_prefix performs zero GPU row saves and adds no duplicate");

        // Unrelated short prompt wipes cur_ completely
        std::vector<int32_t> noise = text(303, 90);
        check(c.ask(noise, 1) == 0, "unrelated prompt wipes cur_");

        // Next request sharing `sys` resumes at 512 from auto_prefixes_ even with park_mib == 0
        std::vector<int32_t> b = sys + text(304, 80);
        check(c.kept.max_reach(b) == 512, "max_reach finds auto_prefixes_ match");
        const int64_t read_before = c.e.read;
        check(c.ask(b, 1, 550, 512, true) == 512, "second prompt resumes at 512 from auto_prefixes_");
        check(c.e.read - read_before == 80 + 1, "only suffix and reply are read");
        check(c.kept.auto_prefix_count() == 1, "re-capturing same prefix keeps count at 1");

        // Zero-copy reuse when cur_ shares blobs with auto_prefixes_ even if cur_ dropped the checkpoint at 512
        {
            CacheOptions o1 = options(0, 0);
            o1.checkpoints = 3;
            o1.every = 300;
            o1.auto_prefix_mib = 16;
            o1.auto_prefix_slots = 4;
            o1.auto_prefix_min = 256;
            Chat zc(o1);
            std::vector<int32_t> z1 = sys + text(305, 500);
            check(zc.ask(z1, 1, -1, 512, true) == 0, "zero-copy setup captures 512");
            check(zc.kept.auto_prefix_count() == 1, "zero-copy setup stored 512 in auto_prefixes_");
            std::vector<int32_t> z2 = z1 + text(306, 1200);
            check(zc.ask(z2, 1, -1, -1, false) == (int64_t) z1.size(), "continuation keeps shared blob [0..512)");
            const int64_t loads_before = zc.e.load_rows_calls;
            std::vector<int32_t> z3 = sys + text(307, 60);
            check(zc.ask(z3, 1, -1, 512, true) == 512, "auto_prefix hit when cur_ dropped checkpoint at 512");
            check(zc.e.load_rows_calls == loads_before, "zero-copy reuse performs zero load_rows copies");
        }

        // Long prompt (> checkpoints * every): drop_of protects active prefix_ so pin_auto_prefix succeeds
        {
            CacheOptions ol = options(0, 0);
            ol.checkpoints = 4;
            ol.every = 500;
            ol.auto_prefix_mib = 16;
            ol.auto_prefix_slots = 4;
            ol.auto_prefix_min = 256;
            Chat lc(ol);
            std::vector<int32_t> big = sys + text(308, 4000);
            check(lc.ask(big, 1, 4400, 512, true) == 0, "long prompt with prefix_at=512");
            check(lc.kept.auto_prefix_count() == 1 && lc.kept.auto_prefix_tokens() == 512,
                  "prefix_at checkpoint protected through long prompt");
            std::vector<int32_t> noise2 = text(309, 60);
            lc.ask(noise2, 1);
            std::vector<int32_t> follow = sys + text(310, 40);
            check(lc.ask(follow, 1) == 512, "protected prefix resumes cleanly after wipe");
        }

        // prefix_at == turn_at and prefix_at % every == 0 deduplication
        {
            CacheOptions od = options(0, 0);
            od.every = 512;
            od.auto_prefix_mib = 16;
            od.auto_prefix_slots = 4;
            od.auto_prefix_min = 256;
            Chat dc(od);
            std::vector<int32_t> p = sys + text(311, 100);
            check(dc.ask(p, 1, 512, 512, true) == 0, "prefix_at == turn_at == every deduplicates cleanly");
            check(dc.kept.auto_prefix_count() == 1 && dc.kept.auto_prefix_tokens() == 512,
                  "deduplicated checkpoint captures cleanly");
        }
    }
    far = 0;

    // 2. auto_prefix_admit gate: rejection must neither allocate/save rows nor evict/mutate existing auto_prefixes_.
    {
        bool allow_admit = true;
        size_t last_need = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 1;
        o.auto_prefix_slots = 1;
        o.auto_prefix_min = 256;
        o.auto_prefix_admit = [&](size_t need) {
            last_need = need;
            return allow_admit;
        };
        Chat c(o);
        const std::vector<int32_t> s1 = text(350, 300), s2 = text(351, 300);
        std::vector<int32_t> p1 = s1 + text(352, 20);
        c.ask(p1, 1, -1, 300, true);
        check(c.kept.auto_prefix_count() == 1 && last_need == 300 * 16,
              "auto_prefix_admit called with tail_bytes and admitted first prefix");

        // Now deny admission: even though auto_prefix_slots == 1, existing s1 must NOT be evicted and save_rows not called!
        allow_admit = false;
        const int64_t saves_before = c.e.save_rows_calls;
        std::vector<int32_t> p2 = s2 + text(353, 20);
        c.ask(p2, 1, -1, 300, false);
        check(c.kept.pin_auto_prefix(300) == Restored::memory, "denied auto_prefix_admit returns Restored::memory");
        check(c.e.save_rows_calls == saves_before, "denied auto_prefix_admit does zero row saves");
        check(c.kept.auto_prefix_count() == 1, "denied auto_prefix_admit leaves existing auto_prefixes_ count intact");
        std::vector<int32_t> wipe_admit = text(356, 40);
        c.ask(wipe_admit, 1);   // wipe cur_ so max_reach inspects auto_prefixes_ only
        std::vector<int32_t> q1 = s1 + text(354, 10), q2 = s2 + text(355, 10);
        check(c.kept.max_reach(q1) == 300 && c.kept.max_reach(q2) == 0,
              "denied auto_prefix_admit neither evicted s1 nor captured s2");

        // Re-enable admission: s2 is now admitted and evicts LRU s1
        allow_admit = true;
        std::vector<int32_t> p2b = s2 + text(357, 20);
        c.ask(p2b, 1, -1, 300, false);
        check(c.kept.pin_auto_prefix(300) == Restored::ok, "re-enabled auto_prefix_admit captures s2");
        c.ask(wipe_admit, 1);
        check(c.kept.max_reach(q1) == 0 && c.kept.max_reach(q2) == 300, "s2 replaced s1 once admitted");
    }

    // 3. LRU eviction by auto_prefix_slots and auto_prefix_mib NEVER evicts explicit pinned_ entries
    {
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 2;
        o.auto_prefix_slots = 2;
        o.auto_prefix_min = 256;
        Chat c(o);
        c.e.state = 600 << 10;

        const std::vector<int32_t> exp_sys = text(400, 300);
        std::vector<int32_t> exp_p = exp_sys;
        c.ask(exp_p, 0);
        check(c.kept.pin_current("explicit", true) == Restored::ok, "explicit pin created");

        const std::vector<int32_t> s1 = text(401, 300), s2 = text(402, 300), s3 = text(403, 300);
        std::vector<int32_t> p1 = s1 + text(411, 20);
        std::vector<int32_t> p2 = s2 + text(412, 20);
        std::vector<int32_t> p3 = s3 + text(413, 20);
        c.ask(p1, 1, -1, 300, true);
        c.ask(p2, 1, -1, 300, true);
        check(c.kept.auto_prefix_count() == 2, "two auto prefixes fit");
        std::vector<int32_t> p1b = s1 + text(414, 20);
        check(c.ask(p1b, 1, -1, 300, true) == 300, "s1 hits and updates LRU stamp");
        c.ask(p3, 1, -1, 300, true);
        check(c.kept.auto_prefix_count() == 2, "auto_prefix_slots=2 enforced");
        check(c.kept.pinned_count() == 1 && c.kept.pinned_tokens("explicit") == 300,
              "explicit pin untouched by auto_prefix slot eviction");
        std::vector<int32_t> q_s1 = s1 + text(415, 10);
        std::vector<int32_t> q_s2 = s2 + text(416, 10);
        std::vector<int32_t> q_s3 = s3 + text(417, 10);
        std::vector<int32_t> q_exp = exp_sys + text(418, 10);
        check(c.kept.max_reach(q_s1) == 300, "MRU s1 kept");
        check(c.kept.max_reach(q_s2) == 0, "LRU s2 evicted");
        check(c.kept.max_reach(q_s3) == 300, "newest s3 kept");
        check(c.kept.max_reach(q_exp) == 300, "explicit pin kept");

        // Tight auto_prefix_mib eviction: 1 MiB budget with 700 KiB state -> only 1 auto prefix fits
        CacheOptions ob = options(0, 0);
        ob.auto_prefix_mib = 1;
        ob.auto_prefix_slots = 4;
        ob.auto_prefix_min = 256;
        Chat cb(ob);
        cb.e.state = 700 << 10;
        std::vector<int32_t> ex = exp_sys;
        cb.ask(ex, 0);
        check(cb.kept.pin_current("exp2", true) == Restored::ok, "explicit pin in tight-budget chat");
        std::vector<int32_t> b1 = s1 + text(421, 20);
        std::vector<int32_t> b2 = s2 + text(422, 20);
        cb.ask(b1, 1, -1, 300, true);
        check(cb.kept.auto_prefix_count() == 1 && cb.kept.auto_prefix_bytes() <= (1u << 20), "b1 fits 1 MiB");
        cb.ask(b2, 1, -1, 300, true);
        check(cb.kept.auto_prefix_count() == 1 && cb.kept.auto_prefix_bytes() <= (1u << 20),
              "b2 evicts b1 to stay within 1 MiB");
        check(cb.kept.pinned_count() == 1 && cb.kept.pinned_tokens("exp2") == 300,
              "explicit pin untouched by auto_prefix_mib eviction");
        std::vector<int32_t> b1_q = s1 + text(423, 10);
        std::vector<int32_t> b2_q = s2 + text(424, 10);
        check(cb.kept.max_reach(b1_q) == 0 && cb.kept.max_reach(b2_q) == 300, "b1 evicted, b2 kept");

        // Oversized prefix (> budget alone) returns Restored::memory WITHOUT evicting existing entry
        cb.e.state = 2 << 20;
        std::vector<int32_t> huge = s3 + text(425, 20);
        cb.ask(huge, 1, -1, 300, false);
        check(cb.kept.pin_auto_prefix(300) == Restored::memory, "oversized prefix returns memory");
        check(cb.kept.auto_prefix_count() == 1 && cb.kept.max_reach(b2_q) == 300,
              "failed oversized capture preserves existing auto_prefixes_");

        // clear_auto_prefixes drops auto_prefixes_ only, never explicit pinned_
        cb.kept.clear_auto_prefixes();
        check(cb.kept.auto_prefix_count() == 0 && cb.kept.auto_prefix_bytes() == 0 && cb.kept.auto_prefix_tokens() == 0,
              "clear_auto_prefixes empties auto_prefixes_");
        check(cb.kept.pinned_count() == 1 && cb.kept.pinned_tokens("exp2") == 300,
              "clear_auto_prefixes preserves explicit pinned_");
    }

    // 4. Negative vision token rejection, min-length rejection, and parked held() exclusion
    {
        CacheOptions o = options(64, 4);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);
        c.e.state = 256 << 10;

        std::vector<int32_t> vis = text(501, 300);
        vis[100] = -42;
        std::vector<int32_t> vis_p = vis + text(502, 20);
        c.ask(vis_p, 1, -1, 300, false);
        check(c.kept.pin_auto_prefix(300) == Restored::other && c.kept.auto_prefix_count() == 0,
              "synthetic negative vision token IDs in prefix are rejected");

        std::vector<int32_t> short_p = text(503, 300);
        c.ask(short_p, 1, -1, 200, false);
        check(c.kept.pin_auto_prefix(200) == Restored::other && c.kept.auto_prefix_count() == 0,
              "prefix shorter than auto_prefix_min is rejected");

        const std::vector<int32_t> sys = text(505, 1100);
        std::vector<int32_t> a = sys + text(506, 20);
        std::vector<int32_t> b = text(507, 1200);
        c.ask(a, 1, -1, 1100, true);
        check(c.kept.auto_prefix_count() == 1, "1100-token prefix auto-captured");
        const size_t ap_bytes = c.kept.auto_prefix_bytes();
        c.ask(b, 1);
        check(c.kept.parked() == 1 && c.kept.parked_bytes() < ap_bytes + (300u << 10),
              "parked conversation excludes blobs shared with auto_prefixes_");
    }

    // 5. Tie-breaking & max_reach across slots_, pinned_, and auto_prefixes_
    {
        CacheOptions o = options(64, 2);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);
        const std::vector<int32_t> base = text(601, 300);
        const std::vector<int32_t> longer = base + text(602, 200);

        std::vector<int32_t> bp = base;
        c.ask(bp, 0);
        check(c.kept.pin_current("base_pin", true) == Restored::ok, "explicit 300-token pin");

        std::vector<int32_t> lp = longer + text(603, 30);
        c.ask(lp, 1, -1, 500, true);
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 500, "500-token auto prefix");

        std::vector<int32_t> wipe = text(604, 50);
        c.ask(wipe, 1);

        std::vector<int32_t> q_long = longer + text(605, 10);
        check(c.kept.max_reach(q_long) == 500, "max_reach picks longer auto_prefix over shorter explicit pin");
        check(c.ask(q_long, 1) == 500, "resume picks longer auto_prefix (500) over shorter explicit pin (300)");

        c.ask(wipe, 1);
        std::vector<int32_t> q_base = base + text(606, 10);
        check(c.kept.max_reach(q_base) == 300, "max_reach finds explicit 300-token pin");
        check(c.ask(q_base, 1) == 300, "resume hits explicit 300-token pin");
    }
}

void persistent_shared_prefix() {
    namespace fs = std::filesystem;
    constexpr char kMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
    constexpr uint64_t kFrame = sizeof(kMagic) + 8 + 8;
    constexpr size_t kPiece = 1000;

    auto fnv = [](uint64_t h, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        return h;
    };

    const fs::path tmp_dir =
        fs::temp_directory_path() / ("polystrata_conv_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    check(!ec && fs::is_directory(tmp_dir), "temp dir created for persistent prefix tests");

    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{tmp_dir};

    auto write_prefix_file = [&](Chat& src, int64_t at, uint64_t binds, const fs::path& path) {
        const uint64_t body = src.kept.prefix_save_bytes(at, kPiece);
        check(body > 0, "prefix_save_bytes returns positive size");
        std::vector<uint8_t> raw;
        uint64_t h = 1469598103934665603ull;
        auto put = [&](const void* p, size_t n) {
            raw.insert(raw.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
            h = fnv(h, p, n);
            return true;
        };
        check(put(kMagic, sizeof kMagic) && put(&binds, 8), "POLYSES1 header written");
        check(src.kept.save_prefix(at, kPiece, put), "save_prefix succeeded");
        check(raw.size() == sizeof(kMagic) + 8 + body, "save_prefix wrote exact prefix_save_bytes");
        raw.insert(raw.end(), reinterpret_cast<const uint8_t*>(&h), reinterpret_cast<const uint8_t*>(&h) + 8);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size());
        out.close();
        check(out.good(), "persisted prefix file written");
        return raw.size();
    };

    auto make_loader = [&](uint64_t want_binds, int* load_calls = nullptr, bool* unlinked_corrupt = nullptr) {
        return [&, want_binds, load_calls, unlinked_corrupt](const std::string& path_str,
                                                             const PrefixStreamLoader& load) -> DiskPrefixLoad {
            if (load_calls) ++(*load_calls);
            std::error_code e;
            const fs::path p(path_str);
            const uint64_t total = fs::file_size(p, e);
            if (e || total < kFrame) return DiskPrefixLoad::corrupt;
            std::ifstream in(p, std::ios::binary);
            if (!in.is_open()) return DiskPrefixLoad::corrupt;
            uint64_t h = 1469598103934665603ull;
            auto get = [&](void* dst, size_t n) {
                in.read(static_cast<char*>(dst), (std::streamsize) n);
                if ((size_t) in.gcount() != n) return false;
                h = fnv(h, dst, n);
                return true;
            };
            char magic[8] = {};
            uint64_t bound = 0;
            if (!get(magic, 8) || std::memcmp(magic, kMagic, 8) != 0) {
                in.close();
                fs::remove(p, e);
                if (unlinked_corrupt) *unlinked_corrupt = true;
                return DiskPrefixLoad::corrupt;
            }
            if (!get(&bound, 8) || bound != want_binds) {
                // Foreign binds: NEVER delete foreign file!
                return DiskPrefixLoad::corrupt;
            }
            const Restored r = load(total - kFrame, Fake::ctx, kPiece, get);
            if (r == Restored::memory) return DiskPrefixLoad::memory;
            uint64_t want = 0;
            bool intact = false;
            if (r == Restored::ok) {
                in.read(reinterpret_cast<char*>(&want), 8);
                intact = ((size_t) in.gcount() == 8 && want == h);
            }
            in.close();
            if (!intact) {
                fs::remove(p, e);
                if (unlinked_corrupt) *unlinked_corrupt = true;
                return DiskPrefixLoad::corrupt;
            }
            return DiskPrefixLoad::ok;
        };
    };

    const uint64_t kBindsA = 0x1122334455667788ull;
    const uint64_t kBindsB = 0x8877665544332211ull;
    const std::vector<int32_t> sys1 = text(701, 512);
    const std::vector<int32_t> sys2 = text(702, 400);
    const std::vector<int32_t> sys3 = text(703, 350);

    // 1. save_prefix + pin_auto_prefix captured_new idempotency + lazy register + on-demand hydration + zero-copy reuse
    const fs::path f1 = tmp_dir / "prefix-sys1.bin";
    {
        CacheOptions o = options(0, 0);
        o.every = 200;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat producer(o);
        std::vector<int32_t> p = sys1 + text(710, 120);
        check(producer.ask(p, 2, -1, 512, false) == 0, "producer reads prompt from 0");
        bool cap1 = false, cap2 = true;
        std::string disk1, disk2;
        check(producer.kept.pin_auto_prefix(512, &cap1, &disk1) == Restored::ok && cap1 && disk1.empty(),
              "first pin_auto_prefix reports captured_new == true");
        const size_t written = write_prefix_file(producer, 512, kBindsA, f1);
        check(written > 0 && producer.kept.attach_auto_prefix_disk_path(512, p, f1.string()),
              "attach_auto_prefix_disk_path records path");
        // Verify idempotency: second capture reports captured_new == false and returns existing disk path
        const int64_t saves_before = producer.e.save_rows_calls;
        check(producer.kept.pin_auto_prefix(512, &cap2, &disk2) == Restored::ok && !cap2 && disk2 == f1.string(),
              "second pin_auto_prefix reports captured_new == false and preserves disk_path");
        check(producer.e.save_rows_calls == saves_before, "idempotent capture does zero GPU saves");
    }

    {
        int load_calls = 0;
        std::FILE* log_f = std::tmpfile();
        CacheOptions o = options(0, 0);
        o.every = 200;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.log = log_f;
        o.load_disk_prefix = make_loader(kBindsA, &load_calls);
        Chat restarted(o);

        check(restarted.kept.register_disk_auto_prefix(sys1, f1.string(), 512 * 16 + 3 * 8),
              "lazy register_disk_auto_prefix succeeds");
        check(restarted.kept.auto_prefix_count() == 1 && restarted.kept.auto_prefix_disk_lazy_count() == 1 &&
                  restarted.kept.auto_prefix_bytes() == 0 && restarted.kept.auto_prefix_tokens() == 512,
              "lazy entry uses 0 RAM/Spill bytes before matching request");
        check(load_calls == 0, "no disk read at startup before matching request");

        // Unrelated request must NOT hydrate the lazy entry!
        std::vector<int32_t> unrelated = text(711, 100);
        check(restarted.ask(unrelated, 1) == 0 && load_calls == 0 && restarted.kept.auto_prefix_disk_lazy_count() == 1,
              "unrelated request leaves lazy disk prefix untouched");

        // Matching request triggers on-demand hydration, resumes at 512, and leaves engine state exact!
        std::vector<int32_t> q1 = sys1 + text(712, 80);
        check(restarted.kept.max_reach(q1) == 512, "max_reach sees lazy disk prefix");
        const int64_t read_before = restarted.e.read;
        check(restarted.ask(q1, 2, -1, 512, true) == 512, "matching request hydrates lazy disk prefix and resumes at 512");
        check(load_calls == 1 && restarted.kept.auto_prefix_disk_lazy_count() == 0 && restarted.kept.auto_prefix_bytes() > 0,
              "exactly one disk load hydrated entry into RAM/Spill");
        check(restarted.e.read - read_before == 80 + 2, "only suffix and reply read after disk hydration");

        // Next matching request reuses hydrated entry in memory with zero disk reads and zero-copy when cur_ shares blobs!
        const int64_t loads_before = restarted.e.load_rows_calls;
        std::vector<int32_t> q2 = sys1 + text(713, 40);
        check(restarted.ask(q2, 1, -1, 512, true) == 512, "second request reuses hydrated prefix");
        check(load_calls == 1 && restarted.e.load_rows_calls == loads_before,
              "second request does 0 disk reads and 0 GPU load_rows copies (zero-copy)");

        // clear_auto_prefixes() dehydrates disk-backed entry (frees 100% RAM/Spill) while preserving reloadability
        restarted.kept.clear_auto_prefixes();
        check(restarted.kept.auto_prefix_count() == 1 && restarted.kept.auto_prefix_disk_lazy_count() == 1 &&
                  restarted.kept.auto_prefix_bytes() == 0,
              "clear_auto_prefixes dehydrates disk-backed entry and frees 100% RAM/Spill bytes");

        // Wipe cur_ then send matching request -> cleanly re-hydrates from disk!
        std::vector<int32_t> wipe = text(714, 60);
        check(restarted.ask(wipe, 1) == 0, "wipe cur_ after dehydration");
        std::vector<int32_t> q3 = sys1 + text(715, 50);
        check(restarted.ask(q3, 1, -1, 512, true) == 512, "dehydrated disk prefix re-hydrates cleanly on next match");
        check(load_calls == 2 && restarted.kept.auto_prefix_disk_lazy_count() == 0 && restarted.kept.auto_prefix_bytes() > 0,
              "re-hydration read from disk once and restored RAM/Spill state");

        if (log_f) {
            std::fflush(log_f);
            std::rewind(log_f);
            char buf[2048] = {};
            const size_t nr = std::fread(buf, 1, sizeof(buf) - 1, log_f);
            buf[nr] = '\0';
            std::fclose(log_f);
            check(std::strstr(buf, "shared prefix cache: loaded 512 tokens from disk") != nullptr,
                  "disk hydration logged expected observability line");
            check(std::strstr(buf, "dehydrated 1 disk-backed entries") != nullptr,
                  "dehydration logged expected observability line");
        }
    }

    // 2. Corrupt trailing checksum & truncated file -> graceful fallback (NO crash, broken entry evicted, fallback to explicit pin or 0)
    {
        const fs::path f_bad_crc = tmp_dir / "prefix-bad-crc.bin";
        const fs::path f_trunc = tmp_dir / "prefix-trunc.bin";
        fs::copy_file(f1, f_bad_crc, fs::copy_options::overwrite_existing, ec);
        check(!ec, "copied f1 for bad-checksum test");
        // Flip the last byte (trailing checksum)
        {
            std::fstream fs_rw(f_bad_crc, std::ios::binary | std::ios::in | std::ios::out);
            fs_rw.seekg(-1, std::ios::end);
            char b = 0;
            fs_rw.read(&b, 1);
            b ^= 0xFF;
            fs_rw.seekp(-1, std::ios::end);
            fs_rw.write(&b, 1);
            fs_rw.close();
        }
        // Truncate copy
        fs::copy_file(f1, f_trunc, fs::copy_options::overwrite_existing, ec);
        fs::resize_file(f_trunc, fs::file_size(f_trunc) - 64, ec);
        check(!ec, "truncated file created");

        bool unlinked_crc = false;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.load_disk_prefix = make_loader(kBindsA, nullptr, &unlinked_crc);
        Chat c(o);

        // Add an explicit shorter pin (first 300 tokens of sys1) to verify fallback selects next best candidate!
        std::vector<int32_t> short_pin(sys1.begin(), sys1.begin() + 300);
        c.ask(short_pin, 0);
        check(c.kept.pin_current("fallback_pin", true) == Restored::ok, "shorter explicit pin created");
        std::vector<int32_t> wipe = text(720, 40);
        c.ask(wipe, 1);

        // Register corrupt checksum file (512 tokens > 300-token explicit pin)
        check(c.kept.register_disk_auto_prefix(sys1, f_bad_crc.string(), 512 * 16 + 3 * 8),
              "corrupt checksum file registered lazily");
        std::vector<int32_t> q = sys1 + text(721, 30);
        check(c.ask(q, 1) == 300, "corrupt checksum falls back cleanly to 300-token explicit pin without crashing");
        check(c.kept.auto_prefix_count() == 0 && unlinked_crc && !fs::exists(f_bad_crc),
              "corrupt checksum entry evicted and corrupt file unlinked");

        // Now test truncated file with no fallback pin -> falls back cleanly to 0!
        bool unlinked_trunc = false;
        CacheOptions o2 = options(0, 0);
        o2.auto_prefix_mib = 16;
        o2.auto_prefix_slots = 4;
        o2.auto_prefix_min = 256;
        o2.load_disk_prefix = make_loader(kBindsA, nullptr, &unlinked_trunc);
        Chat c2(o2);
        check(c2.kept.register_disk_auto_prefix(sys1, f_trunc.string(), 512 * 16 + 3 * 8),
              "truncated file registered lazily");
        std::vector<int32_t> q2 = sys1 + text(722, 30);
        check(c2.ask(q2, 1) == 0 && c2.kept.auto_prefix_count() == 0 && unlinked_trunc && !fs::exists(f_trunc),
              "truncated file falls back cleanly to prefill from 0 and removes broken entry");
    }

    // 3. Version/model binds mismatch -> skipped cleanly WITHOUT deleting foreign file
    {
        const fs::path f_foreign = tmp_dir / "prefix-foreign.bin";
        fs::copy_file(f1, f_foreign, fs::copy_options::overwrite_existing, ec);
        check(!ec && fs::exists(f_foreign), "foreign binds file ready");

        bool unlinked = false;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.load_disk_prefix = make_loader(kBindsB, nullptr, &unlinked);   // expects B, file has A
        Chat c(o);
        check(c.kept.register_disk_auto_prefix(sys1, f_foreign.string(), 512 * 16 + 3 * 8),
              "foreign file registered");
        std::vector<int32_t> q = sys1 + text(730, 30);
        check(c.ask(q, 1) == 0 && c.kept.auto_prefix_count() == 0,
              "binds mismatch falls back cleanly to prefill from 0");
        check(!unlinked && fs::exists(f_foreign), "binds mismatch MUST NOT delete foreign model's file");
    }

    // 4. Temporary memory/admit refusal keeps lazy entry intact on disk; once RAM recovers it hydrates cleanly!
    {
        bool allow_admit = false;
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.auto_prefix_admit = [&](size_t) { return allow_admit; };
        o.load_disk_prefix = make_loader(kBindsA, &load_calls);
        Chat c(o);
        check(c.kept.register_disk_auto_prefix(sys1, f1.string(), 512 * 16 + 3 * 8), "lazy prefix registered");

        std::vector<int32_t> q1 = sys1 + text(740, 20);
        check(c.ask(q1, 1) == 0, "admit refusal falls back to prefill from 0");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_disk_lazy_count() == 1 && fs::exists(f1),
              "admit refusal preserves lazy entry and disk file");

        // Wipe cur_ and allow admission -> now hydrates from disk cleanly!
        std::vector<int32_t> wipe = text(741, 40);
        c.ask(wipe, 1);
        allow_admit = true;
        std::vector<int32_t> q2 = sys1 + text(742, 20);
        check(c.ask(q2, 1) == 512 && c.kept.auto_prefix_disk_lazy_count() == 0,
              "once RAM recovers, preserved lazy entry hydrates from disk");
    }

    // 5. Slot/budget cap enforcement & isolation from explicit pinned_ (including dehydration under tight auto_prefix_mib)
    {
        const fs::path f2 = tmp_dir / "prefix-sys2.bin";
        const fs::path f3 = tmp_dir / "prefix-sys3.bin";
        {
            CacheOptions o = options(0, 0);
            o.auto_prefix_mib = 16;
            o.auto_prefix_slots = 4;
            o.auto_prefix_min = 256;
            Chat p(o);
            p.e.state = 700 << 10;
            std::vector<int32_t> a = sys2 + text(750, 20);
            p.ask(a, 1, -1, 400, false);
            write_prefix_file(p, 400, kBindsA, f2);
            std::vector<int32_t> b = sys3 + text(751, 20);
            p.ask(b, 1, -1, 350, false);
            write_prefix_file(p, 350, kBindsA, f3);
        }

        // Tight 1 MiB budget with 700 KiB state, 2 slots: hydrating sys3 dehydrates sys2 instead of losing it,
        // slot cap=2 refuses 3rd lazy register, and explicit pinned_ is completely untouched!
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 1;
        o.auto_prefix_slots = 2;
        o.auto_prefix_min = 256;
        o.load_disk_prefix = make_loader(kBindsA);
        Chat c(o);
        c.e.state = 700 << 10;

        // Explicit pin must never be evicted
        std::vector<int32_t> exp_tok = text(760, 300);
        c.ask(exp_tok, 0);
        check(c.kept.pin_current("exp_persist", true) == Restored::ok, "explicit pin created");
        std::vector<int32_t> wipe = text(761, 40);
        c.ask(wipe, 1);

        const size_t approx2 = 700u << 10;
        check(c.kept.register_disk_auto_prefix(sys2, f2.string(), approx2), "register sys2 (slot 1/2)");
        check(c.kept.register_disk_auto_prefix(sys3, f3.string(), approx2), "register sys3 (slot 2/2)");
        check(!c.kept.register_disk_auto_prefix(sys1, f1.string(), approx2), "slot cap=2 rejects 3rd lazy prefix");

        // Hydrate sys2 -> uses ~700 KiB <= 1 MiB
        std::vector<int32_t> q2 = sys2 + text(762, 15);
        check(c.ask(q2, 1) == 400 && c.kept.auto_prefix_bytes() <= (1u << 20), "sys2 hydrated within 1 MiB");
        c.ask(wipe, 1);

        // Hydrate sys3 -> dehydrates sys2 to stay <= 1 MiB while keeping BOTH indexed!
        std::vector<int32_t> q3 = sys3 + text(763, 15);
        check(c.ask(q3, 1) == 350 && c.kept.auto_prefix_bytes() <= (1u << 20), "sys3 hydrated within 1 MiB");
        check(c.kept.auto_prefix_count() == 2 && c.kept.auto_prefix_disk_lazy_count() == 1,
              "sys2 dehydrated rather than dropped when sys3 hydrated under byte budget");
        check(c.kept.pinned_count() == 1 && c.kept.pinned_tokens("exp_persist") == 300,
              "explicit pin untouched by disk prefix hydration");

        // sys2 still reloads cleanly from disk!
        c.ask(wipe, 1);
        std::vector<int32_t> q2b = sys2 + text(764, 15);
        check(c.ask(q2b, 1) == 400 && c.kept.auto_prefix_bytes() <= (1u << 20), "dehydrated sys2 reloads cleanly");

        // Verify auto_prefix_disk_paths() reports all active disk-backed entries (both hydrated and dehydrated)
        const std::vector<std::string> paths = c.kept.auto_prefix_disk_paths();
        check(paths.size() == 2 &&
                  std::find(paths.begin(), paths.end(), f2.string()) != paths.end() &&
                  std::find(paths.begin(), paths.end(), f3.string()) != paths.end(),
              "auto_prefix_disk_paths exposes all active auto-prefix disk paths for prune protection");
    }

    // 6. Retry-save distinction: unpersisted auto-prefix hit vs explicit pinned_ hit
    {
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);

        // Explicit pin match reports matched_explicit_pin == true (caller must NOT save into shared_prefix_dir)
        std::vector<int32_t> exp_tok = text(770, 300);
        c.ask(exp_tok, 0);
        check(c.kept.pin_current("exp_only", true) == Restored::ok, "explicit pin created");
        std::vector<int32_t> exp_req = exp_tok + text(771, 20);
        c.ask(exp_req, 1, -1, 300, false);
        bool cap_exp = true, hit_exp = false;
        std::string disk_exp = "nonempty";
        check(c.kept.pin_auto_prefix(300, &cap_exp, &disk_exp, &hit_exp) == Restored::ok && !cap_exp && hit_exp &&
                  disk_exp.empty(),
              "explicit pin dedup sets matched_explicit_pin=true and captured_new=false");

        // Unpersisted auto-prefix: first capture has captured_new=true; if disk save was skipped (no attach),
        // second hit has captured_new=false, matched_explicit_pin=false, existing_disk_path=="" -> triggers retry save!
        const std::vector<int32_t> retry_sys = text(772, 320);
        std::vector<int32_t> r1 = retry_sys + text(773, 20);
        c.ask(r1, 1, -1, 320, false);
        bool cap1 = false, exp1 = true;
        std::string d1;
        check(c.kept.pin_auto_prefix(320, &cap1, &d1, &exp1) == Restored::ok && cap1 && !exp1 && d1.empty(),
              "initial auto-prefix capture has captured_new=true and empty disk_path");
        check(c.kept.auto_prefix_disk_paths().empty(), "unpersisted entry has no disk path yet");

        // Simulate earlier disk save skipped: second hit still sees empty disk_path and matched_explicit_pin=false
        std::vector<int32_t> r2 = retry_sys + text(774, 20);
        c.ask(r2, 1, -1, 320, false);
        bool cap2 = true, exp2 = true;
        std::string d2;
        check(c.kept.pin_auto_prefix(320, &cap2, &d2, &exp2) == Restored::ok && !cap2 && !exp2 && d2.empty(),
              "second hit on unpersisted auto-prefix reports empty existing_disk_path for retry save");

        // Once retry save succeeds and attaches path, third hit reports non-empty existing_disk_path
        const fs::path f_retry = tmp_dir / "prefix-retry.bin";
        write_prefix_file(c, 320, kBindsA, f_retry);
        check(c.kept.attach_auto_prefix_disk_path(320, r2, f_retry.string()), "retry save attaches disk path");
        bool cap3 = true, exp3 = true;
        std::string d3;
        check(c.kept.pin_auto_prefix(320, &cap3, &d3, &exp3) == Restored::ok && !cap3 && !exp3 && d3 == f_retry.string(),
              "after retry save attaches path, subsequent hits skip rewrite and only touch mtime");
    }
}

struct CowFake : Fake {
    struct CowSnap {
        std::vector<uint64_t> a, b;
        size_t index_bytes = 0;
    };
    bool cow_enabled = true;
    bool fail_next_mount = false;
    uint64_t next_cow_id = 0;
    std::unordered_map<uint64_t, CowSnap> snaps;
    int64_t cow_capture_calls = 0;
    int64_t cow_mount_calls = 0;
    int64_t cow_mount_fail_calls = 0;
    int64_t cow_release_calls = 0;

    bool supports_cow_prefix() const { return cow_enabled; }
    uint64_t capture_cow_prefix(int64_t prefix_len) {
        check(prefix_len > 0 && prefix_len <= at, "cow capture valid range");
        ++cow_capture_calls;
        const uint64_t id = ++next_cow_id;
        CowSnap s;
        s.a.assign(a.begin(), a.begin() + prefix_len);
        s.b.assign(b.begin(), b.begin() + prefix_len);
        s.index_bytes = static_cast<size_t>(prefix_len) * 2u;   // compact index metadata (much smaller than KV rows)
        snaps.emplace(id, std::move(s));
        return id;
    }
    bool mount_cow_prefix(uint64_t id, int64_t target_len) {
        if (fail_next_mount) {
            fail_next_mount = false;
            ++cow_mount_fail_calls;
            snaps.erase(id);
            return false;
        }
        auto it = snaps.find(id);
        if (it == snaps.end()) {
            ++cow_mount_fail_calls;
            return false;
        }
        const int64_t avail = static_cast<int64_t>(it->second.a.size());
        const int64_t n = (target_len >= 0 && target_len < avail) ? target_len : avail;
        ++cow_mount_calls;
        std::copy(it->second.a.begin(), it->second.a.begin() + n, a.begin());
        std::copy(it->second.b.begin(), it->second.b.begin() + n, b.begin());
        at = n;
        return true;
    }
    bool has_cow_prefix(uint64_t id) const { return snaps.find(id) != snaps.end(); }
    size_t cow_prefix_bytes(uint64_t id) const {
        auto it = snaps.find(id);
        return it != snaps.end() ? it->second.index_bytes : 0u;
    }
    void release_cow_prefix(uint64_t id) {
        if (snaps.erase(id) > 0) ++cow_release_calls;
    }
    void evict_cow_id(uint64_t id) { snaps.erase(id); }
};

static_assert(!strata::poly::detail::HasCowPrefixApi<Fake>::value, "Fake must stay CoW-unaware");
static_assert(strata::poly::detail::HasCowPrefixApi<CowFake>::value, "CowFake must satisfy HasCowPrefixApi");

void auto_shared_prefix_cow() {
    CacheOptions o = options(0, 0);
    o.auto_prefix_mib = 16;
    o.auto_prefix_slots = 2;
    o.auto_prefix_min = 256;
    o.every = 256;

    CowFake e;
    {
        Conversations<CowFake> kept(e, o);
        auto run_req = [&](std::vector<int32_t>& ids, int64_t prefix_pos, bool capture) -> int64_t {
            const int64_t n = static_cast<int64_t>(ids.size());
            const int64_t from = kept.resume(ids);
            if (prefix_pos > 0 && prefix_pos < n) kept.prefix_at(prefix_pos);
            check(from >= 0 && from < n && e.at == from, "cow resume leaves engine at from");
            for (int64_t i = from; i < n;) {
                const bool last = (i == n - 1);
                const int64_t m = last ? 1 : kept.until_checkpoint(i, std::min<int64_t>(n - 1 - i, 100));
                kept.before(i, last);
                e.eval(ids.data() + i, m);
                kept.read(ids.data() + i, m);
                i += m;
            }
            kept.prompt_was(n);
            check(e.holds(ids), "cow engine state exact");
            if (capture && prefix_pos > 0 && prefix_pos < n) {
                check(kept.pin_auto_prefix(prefix_pos) == Conversations<CowFake>::Restored::ok,
                      "cow pin_auto_prefix ok");
            }
            kept.release();
            return from;
        };

        // 1. Capture uses capture_cow_prefix with ZERO save_rows calls
        const std::vector<int32_t> sys1 = text(701, 512);
        std::vector<int32_t> p1 = sys1 + text(702, 60);
        const int64_t saves0 = e.save_rows_calls;
        check(run_req(p1, 512, true) == 0, "cow first prompt reads from 0");
        check(e.save_rows_calls == saves0 && e.cow_capture_calls == 1,
              "cow pin_auto_prefix skips save_rows and calls capture_cow_prefix");
        check(kept.auto_prefix_count() == 1 && kept.auto_prefix_tokens() == 512, "cow auto_prefix tracked");

        // 2. Wipe cur_ with unrelated prompt, then resume shares sys1 via mount_cow_prefix with ZERO load_rows
        std::vector<int32_t> noise = text(703, 50);
        check(run_req(noise, -1, false) == 0, "cow wipe cur_");
        std::vector<int32_t> p2 = sys1 + text(704, 40);
        const int64_t loads0 = e.load_rows_calls;
        check(kept.max_reach(p2) == 512, "cow max_reach == 512");
        check(run_req(p2, 512, true) == 512, "cow second prompt resumes at 512");
        check(e.load_rows_calls == loads0 && e.cow_mount_calls == 1,
              "cow resume uses mount_cow_prefix with zero load_rows");
        check(e.cow_capture_calls == 1, "cow idempotent re-capture does not re-capture");

        // 3. Partial checkpoint mount (target_len=256 < prefix_len=512)
        check(run_req(noise, -1, false) == 0, "cow wipe before partial mount");
        std::vector<int32_t> p_partial(sys1.begin(), sys1.begin() + 280);
        p_partial.insert(p_partial.end(), {99991, 99992, 99993});
        const int64_t loads1 = e.load_rows_calls;
        check(kept.max_reach(p_partial) == 256, "cow max_reach finds intermediate checkpoint 256");
        check(run_req(p_partial, -1, false) == 256, "cow partial checkpoint mounts cleanly at 256");
        check(e.load_rows_calls == loads1 && e.cow_mount_calls == 2,
              "cow partial mount uses mount_cow_prefix with zero load_rows");

        // 4. Engine-side Tier-1 eviction of CoW snapshot: max_reach/resume prune dead entry & fall back cleanly
        check(run_req(noise, -1, false) == 0, "cow wipe before tier1 eviction");
        const uint64_t dead_id = e.snaps.begin()->first;
        e.evict_cow_id(dead_id);
        check(kept.max_reach(p2) == 0, "cow max_reach returns 0 after engine-side snapshot eviction");
        check(run_req(p2, 512, true) == 0, "cow resume falls back cleanly to 0 and re-captures");
        check(e.cow_capture_calls == 2 && e.snaps.size() == 1, "cow re-captured after eviction");

        // 5. Slot-limit LRU eviction releases old CoW snapshot IDs
        const std::vector<int32_t> sys2 = text(710, 512);
        const std::vector<int32_t> sys3 = text(711, 512);
        std::vector<int32_t> q2 = sys2 + text(712, 30);
        std::vector<int32_t> q3 = sys3 + text(713, 30);
        run_req(q2, 512, true);
        check(e.snaps.size() == 2, "two live cow snapshots");
        run_req(q3, 512, true);
        check(e.snaps.size() == 2 && e.cow_release_calls >= 1,
              "auto_prefix_slots=2 eviction calls release_cow_prefix");
    }
    // 6. ~Conversations() releases all remaining CoW snapshots (zero leaks)
    check(e.snaps.empty(), "~Conversations releases all remaining cow prefix snapshots");
}

void auto_shared_prefix_cow_disk_seam() {
    namespace fs = std::filesystem;
    constexpr char kMagic[8] = {'P', 'O', 'L', 'Y', 'S', 'E', 'S', '1'};
    constexpr uint64_t kFrame = sizeof(kMagic) + 8 + 8;
    constexpr size_t kPiece = 1000;
    constexpr uint64_t kBinds = 0x55AA12349876CDEFULL;

    auto fnv = [](uint64_t h, const void* p, size_t n) {
        const auto* b = static_cast<const uint8_t*>(p);
        for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
        return h;
    };

    const fs::path tmp_dir =
        fs::temp_directory_path() /
        ("polystrata_cow_disk_seam_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(tmp_dir, ec);
    check(!ec && fs::is_directory(tmp_dir), "temp dir created for CoW x disk seam tests");
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{tmp_dir};

    auto write_prefix_file = [&](Conversations<CowFake>& kept, int64_t at, const fs::path& path) {
        const uint64_t body = kept.prefix_save_bytes(at, kPiece);
        check(body > 0, "cow+disk prefix_save_bytes > 0");
        std::vector<uint8_t> raw;
        uint64_t h = 1469598103934665603ull;
        auto put = [&](const void* p, size_t n) {
            raw.insert(raw.end(), static_cast<const uint8_t*>(p), static_cast<const uint8_t*>(p) + n);
            h = fnv(h, p, n);
            return true;
        };
        check(put(kMagic, sizeof kMagic) && put(&kBinds, 8), "cow+disk header written");
        check(kept.save_prefix(at, kPiece, put), "cow+disk save_prefix succeeded");
        check(raw.size() == sizeof(kMagic) + 8 + body, "cow+disk save_prefix exact size");
        raw.insert(raw.end(), reinterpret_cast<const uint8_t*>(&h), reinterpret_cast<const uint8_t*>(&h) + 8);
        std::ofstream out(path, std::ios::binary | std::ios::trunc);
        out.write(reinterpret_cast<const char*>(raw.data()), (std::streamsize) raw.size());
        out.close();
        check(out.good(), "cow+disk file written");
    };

    auto make_loader = [&](int* load_calls, bool* deny_mem = nullptr) {
        return [&, load_calls, deny_mem](const std::string& path_str,
                                         const PrefixStreamLoader& load) -> DiskPrefixLoad {
            if (load_calls) ++(*load_calls);
            if (deny_mem && *deny_mem) return DiskPrefixLoad::memory;
            std::error_code e;
            const fs::path p(path_str);
            const uint64_t total = fs::file_size(p, e);
            if (e || total < kFrame) return DiskPrefixLoad::corrupt;
            std::ifstream in(p, std::ios::binary);
            if (!in.is_open()) return DiskPrefixLoad::corrupt;
            uint64_t h = 1469598103934665603ull;
            auto get = [&](void* dst, size_t n) {
                in.read(static_cast<char*>(dst), (std::streamsize) n);
                if ((size_t) in.gcount() != n) return false;
                h = fnv(h, dst, n);
                return true;
            };
            char magic[8] = {};
            uint64_t bound = 0;
            if (!get(magic, 8) || std::memcmp(magic, kMagic, 8) != 0) return DiskPrefixLoad::corrupt;
            if (!get(&bound, 8) || bound != kBinds) return DiskPrefixLoad::corrupt;
            const Restored r = load(total - kFrame, Fake::ctx, kPiece, get);
            if (r == Restored::memory) return DiskPrefixLoad::memory;
            uint64_t want = 0;
            bool intact = false;
            if (r == Restored::ok) {
                in.read(reinterpret_cast<char*>(&want), 8);
                intact = ((size_t) in.gcount() == 8 && want == h);
            }
            return intact ? DiskPrefixLoad::ok : DiskPrefixLoad::corrupt;
        };
    };

    auto run_req = [](CowFake& e, Conversations<CowFake>& kept, const std::vector<int32_t>& ids,
                      int64_t prefix_pos) -> int64_t {
        const int64_t n = static_cast<int64_t>(ids.size());
        const int64_t from = kept.resume(ids);
        if (prefix_pos > 0 && prefix_pos < n) kept.prefix_at(prefix_pos);
        check(from >= 0 && from < n && e.at == from, "cow+disk resume leaves engine at from");
        for (int64_t i = from; i < n;) {
            const bool last = (i == n - 1);
            const int64_t m = last ? 1 : kept.until_checkpoint(i, std::min<int64_t>(n - 1 - i, 100));
            kept.before(i, last);
            e.eval(ids.data() + i, m);
            kept.read(ids.data() + i, m);
            i += m;
        }
        kept.prompt_was(n);
        check(e.holds(ids), "cow+disk engine state exact");
        kept.release();
        return from;
    };

    const std::vector<int32_t> sys1 = text(901, 512);
    const std::vector<int32_t> sys2 = text(902, 400);
    const std::vector<int32_t> noise = text(903, 50);
    const fs::path f1 = tmp_dir / "cow-sys1.bin";

    // Test A: CoW capture + disk persistence + severe RAM dehydration via clear_auto_prefixes() ->
    // releases cow_id (0 live CoW snaps), leaves disk_lazy == 1, and resumes via load_disk_prefix.
    {
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;
        o.load_disk_prefix = make_loader(&load_calls);

        CowFake e;
        Conversations<CowFake> kept(e, o);

        std::vector<int32_t> p1 = sys1 + text(910, 40);
        check(run_req(e, kept, p1, 512) == 0, "Test A: first prompt reads from 0");
        bool cap_new = false, exp_hit = true;
        std::string existing_disk = "x";
        check(kept.pin_auto_prefix(512, &cap_new, &existing_disk, &exp_hit) == Restored::ok,
              "Test A: CoW pin_auto_prefix ok");
        check(cap_new && existing_disk.empty() && !exp_hit, "Test A: brand-new CoW capture flags");
        check(e.cow_capture_calls == 1 && e.snaps.size() == 1 && e.save_rows_calls == 0,
              "Test A: CoW capture succeeded with zero save_rows");

        write_prefix_file(kept, 512, f1);
        check(kept.attach_auto_prefix_disk_path(512, p1, f1.string()), "Test A: attach disk_path");

        // Second unpersisted CoW entry to verify clear_auto_prefixes releases its cow_id AND erases it.
        std::vector<int32_t> p2 = sys2 + text(911, 30);
        check(run_req(e, kept, p2, 400) == 0, "Test A: second prompt reads from 0");
        check(kept.pin_auto_prefix(400) == Restored::ok && e.snaps.size() == 2,
              "Test A: two live CoW snapshots before clear_auto_prefixes");

        kept.clear_auto_prefixes();
        check(e.snaps.empty() && e.cow_release_calls == 2,
              "Test A: clear_auto_prefixes released ALL CoW refcounts (both dehydrated and erased)");
        check(kept.auto_prefix_count() == 1 && kept.auto_prefix_disk_lazy_count() == 1 &&
                  kept.auto_prefix_bytes() == 0,
              "Test A: disk-backed entry dehydrated to lazy while RAM-only entry erased");

        check(run_req(e, kept, noise, -1) == 0, "Test A: wipe cur_");
        std::vector<int32_t> q1 = sys1 + text(912, 35);
        check(run_req(e, kept, q1, 512) == 512, "Test A: resume hydrates dehydrated entry from disk");
        check(load_calls == 1 && kept.auto_prefix_disk_lazy_count() == 0 && kept.auto_prefix_bytes() > 0,
              "Test A: exactly one disk hydration restored entry cleanly");
    }

    // Test B: CoW pool eviction of disk-backed entry (both before resume() AND mid-resume() mount failure) ->
    // entry is dehydrated (NOT erased) and seamlessly hydrates from disk via load_disk_prefix!
    {
        // B1: CoW snapshot evicted by pool BEFORE resume()
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;
        o.load_disk_prefix = make_loader(&load_calls);

        CowFake e;
        Conversations<CowFake> kept(e, o);
        std::vector<int32_t> p1 = sys1 + text(920, 40);
        check(run_req(e, kept, p1, 512) == 0, "Test B1: initial prompt");
        check(kept.pin_auto_prefix(512) == Restored::ok && e.snaps.size() == 1, "Test B1: CoW capture");
        check(kept.attach_auto_prefix_disk_path(512, p1, f1.string()), "Test B1: attach disk_path");
        check(run_req(e, kept, noise, -1) == 0, "Test B1: wipe cur_");

        const uint64_t cid = e.snaps.begin()->first;
        e.evict_cow_id(cid);
        check(!e.has_cow_prefix(cid) && e.snaps.empty(), "Test B1: CoW snapshot evicted from pool");

        std::vector<int32_t> q1 = sys1 + text(921, 30);
        check(kept.max_reach(q1) == 512,
              "Test B1: max_reach still reports 512 for disk-backed entry after CoW eviction");
        check(run_req(e, kept, q1, 512) == 512,
              "Test B1: resume dehydrates evicted disk-backed CoW entry and hydrates from disk");
        check(load_calls == 1 && kept.auto_prefix_count() == 1 && kept.auto_prefix_disk_lazy_count() == 0,
              "Test B1: entry preserved and hydrated from disk");
    }
    {
        // B2: CoW mount fails mid-resume() on disk-backed entry -> dehydrates and hydrates in the SAME resume() call
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;
        o.load_disk_prefix = make_loader(&load_calls);

        CowFake e;
        Conversations<CowFake> kept(e, o);
        std::vector<int32_t> p1 = sys1 + text(922, 40);
        check(run_req(e, kept, p1, 512) == 0, "Test B2: initial prompt");
        check(kept.pin_auto_prefix(512) == Restored::ok && e.snaps.size() == 1, "Test B2: CoW capture");
        check(kept.attach_auto_prefix_disk_path(512, p1, f1.string()), "Test B2: attach disk_path");
        check(run_req(e, kept, noise, -1) == 0, "Test B2: wipe cur_");

        e.fail_next_mount = true;
        std::vector<int32_t> q2 = sys1 + text(923, 30);
        check(run_req(e, kept, q2, 512) == 512,
              "Test B2: mid-resume mount failure falls back to disk hydration in same resume() call");
        check(e.cow_mount_fail_calls == 1 && load_calls == 1 && kept.auto_prefix_count() == 1 &&
                  kept.auto_prefix_disk_lazy_count() == 0,
              "Test B2: mount attempted once, then disk hydration succeeded");
    }
    {
        // B3: CoW mount fails mid-resume() on RAM-only entry -> erases dead entry and falls back to explicit pin
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;

        CowFake e;
        Conversations<CowFake> kept(e, o);
        std::vector<int32_t> short_pin(sys1.begin(), sys1.begin() + 300);
        check(run_req(e, kept, short_pin, -1) == 0, "Test B3: read shorter explicit pin");
        check(kept.pin_current("fallback", true) == Restored::ok, "Test B3: explicit 300-token pin");

        std::vector<int32_t> p1 = sys1 + text(924, 40);
        check(run_req(e, kept, p1, 512) == 300, "Test B3: read full 512 prompt from explicit pin");
        check(kept.pin_auto_prefix(512) == Restored::ok && e.snaps.size() == 1, "Test B3: RAM-only CoW capture");
        check(run_req(e, kept, noise, -1) == 0, "Test B3: wipe cur_");

        e.fail_next_mount = true;
        std::vector<int32_t> q3 = sys1 + text(925, 30);
        check(run_req(e, kept, q3, -1) == 300,
              "Test B3: mid-resume mount failure on RAM-only entry falls back to 300-token explicit pin");
        check(e.cow_mount_fail_calls == 1 && kept.auto_prefix_count() == 0,
              "Test B3: dead RAM-only CoW entry erased cleanly");
    }

    // Test C: CoW upgrade of lazy disk entry in place -> cow_id != 0, disk_lazy == false, disk_path preserved,
    // captured_new == false, existing_disk_path == disk_path.
    {
        int load_calls = 0;
        bool deny_mem = true;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 256;
        o.load_disk_prefix = make_loader(&load_calls, &deny_mem);

        CowFake e;
        {
            Conversations<CowFake> kept(e, o);
            check(kept.register_disk_auto_prefix(sys1, f1.string(), 512 * 16 + 3 * 8),
                  "Test C: register lazy disk prefix");
            check(kept.auto_prefix_count() == 1 && kept.auto_prefix_disk_lazy_count() == 1 && e.snaps.empty(),
                  "Test C: lazy entry starts with 0 live CoW snapshots");

            // Disk hydration temporarily refuses for RAM pressure -> prompt reads from 0 while lazy entry stays.
            std::vector<int32_t> p1 = sys1 + text(930, 40);
            check(run_req(e, kept, p1, 512) == 0, "Test C: prompt reads from 0 when lazy disk load refused");
            check(load_calls == 1 && kept.auto_prefix_disk_lazy_count() == 1,
                  "Test C: lazy entry still lazy after memory refusal");

            // Now pin_auto_prefix upgrades the matching lazy entry IN PLACE via CoW!
            bool cap_new = true, exp_hit = true;
            std::string existing_disk;
            const int64_t saves0 = e.save_rows_calls;
            check(kept.pin_auto_prefix(512, &cap_new, &existing_disk, &exp_hit) == Restored::ok,
                  "Test C: pin_auto_prefix upgrades lazy disk entry in place");
            check(!cap_new && !exp_hit && existing_disk == f1.string(),
                  "Test C: reports captured_new=false and preserves existing_disk_path");
            check(kept.auto_prefix_count() == 1 && kept.auto_prefix_disk_lazy_count() == 0,
                  "Test C: upgraded in place with disk_lazy=false and no duplicate slot");
            check(e.snaps.size() == 1 && e.cow_capture_calls == 1 && e.save_rows_calls == saves0,
                  "Test C: upgraded via CoW with cow_id != 0 and zero save_rows");
            const auto paths = kept.auto_prefix_disk_paths();
            check(paths.size() == 1 && paths[0] == f1.string(), "Test C: disk_path preserved on upgraded entry");

            // Subsequent matching prompt after wipe mounts directly via CoW with zero disk loads!
            deny_mem = false;
            check(run_req(e, kept, noise, -1) == 0, "Test C: wipe cur_");
            std::vector<int32_t> q2 = sys1 + text(931, 30);
            check(run_req(e, kept, q2, 512) == 512, "Test C: upgraded CoW entry serves subsequent resume");
            check(e.cow_mount_calls == 1 && load_calls == 1,
                  "Test C: resumed via CoW mount with zero extra disk loads");
        }
        check(e.snaps.empty(), "Test C: ~Conversations released upgraded CoW snapshot");
    }

    // Test D (Fix 4): max_reach() matches resume()'s dehydrated reach when a disk-backed CoW prefix
    // with intermediate checkpoints (mark at 300 inside 600-token prefix) is evicted from BasinKV Tier-1:
    // partial match (350 tokens) returns 0 (matching resume()), full match (>600 tokens) returns 600.
    {
        const std::vector<int32_t> sys600 = text(940, 600);
        const fs::path f600 = tmp_dir / "cow-sys600.bin";
        int load_calls = 0;
        CacheOptions o = options(0, 0);
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        o.every = 300;   // places intermediate checkpoint at 300 inside 600-token prefix
        o.load_disk_prefix = make_loader(&load_calls);

        CowFake e;
        Conversations<CowFake> kept(e, o);
        std::vector<int32_t> p600 = sys600 + text(941, 30);
        check(run_req(e, kept, p600, 600) == 0, "Test D: initial 600-token prefix read from 0");
        check(kept.pin_auto_prefix(600) == Restored::ok && e.snaps.size() == 1, "Test D: CoW capture 600");
        write_prefix_file(kept, 600, f600);
        check(kept.attach_auto_prefix_disk_path(600, p600, f600.string()), "Test D: attach disk_path");
        check(run_req(e, kept, noise, -1) == 0, "Test D: wipe cur_");

        // While CoW is live, partial 350-token match hits intermediate mark 300.
        std::vector<int32_t> q_partial(sys600.begin(), sys600.begin() + 350);
        q_partial.insert(q_partial.end(), {99901, 99902, 99903});
        std::vector<int32_t> q_full = sys600 + text(942, 20);
        check(kept.max_reach(q_partial) == 300, "Test D: live CoW max_reach sees intermediate mark 300");
        check(kept.max_reach(q_full) == 600, "Test D: live CoW max_reach sees full 600");

        // Evict CoW snapshot from BasinKV pool: resume() will dehydrate to lazy ({600, nullptr}).
        const uint64_t cid = e.snaps.begin()->first;
        e.evict_cow_id(cid);
        check(!e.has_cow_prefix(cid), "Test D: CoW snapshot evicted");

        // max_reach() MUST agree with dehydrated resume(): 0 for 350-token partial match, 600 for >600 full match.
        check(kept.max_reach(q_partial) == 0,
              "Test D: evicted disk-backed CoW max_reach returns 0 for partial 350-token match");
        check(kept.max_reach(q_full) == 600,
              "Test D: evicted disk-backed CoW max_reach returns 600 for full >600-token match");
        // Exact-length (n == 600) also cannot resume at 600 (must leave >=1 token to eval).
        check(kept.max_reach(sys600) == 0,
              "Test D: evicted disk-backed CoW max_reach returns 0 when prompt length == prefix length");

        // Confirm resume() agrees on partial match (returns 0 without hydrating) and then hydrates on full match!
        check(run_req(e, kept, q_partial, -1) == 0 && load_calls == 0,
              "Test D: partial match resumes at 0 with 0 disk loads (matches max_reach)");
        check(kept.auto_prefix_disk_lazy_count() == 1, "Test D: evicted entry dehydrated to lazy");
        check(run_req(e, kept, noise, -1) == 0, "Test D: wipe cur_ before full match");
        check(run_req(e, kept, q_full, 600) == 600 && load_calls == 1,
              "Test D: full match hydrates from disk and resumes at 600");
    }
}

void async_shared_prefix_disk_writer() {
    namespace fs = std::filesystem;
    struct TestHasher {
        uint64_t h = 0xcbf29ce484222325ULL;
        void update(const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 0x100000001b3ULL;
            }
        }
        uint64_t digest() const { return h; }
    };
    using Writer = strata::poly::SharedPrefixDiskWriterT<TestHasher>;

    const fs::path tmp = fs::temp_directory_path() / "strata_async_prefix_writer_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // 1. Spill::ReadPin keeps blob readable across release() until unpin_read(), AND release() -> pin_read() ->
    //    unpin_read() never leaks used_=true (heap_ is freed once written to temp spill file).
    {
        auto s = std::make_shared<strata::poly::Spill>(4096);
        uint8_t* p = s->data();
        check(p != nullptr, "Spill::ReadPin: allocated");
        for (size_t i = 0; i < 4096; ++i) p[i] = (uint8_t) ((i * 7 + 3) & 0xFF);
        strata::poly::Spill::ReadPin pin(s);
        check((bool) pin && pin.data() == p, "Spill::ReadPin: zero-copy heap pin");
        s->release();
        bool intact = true;
        for (size_t i = 0; i < 4096; ++i)
            if (pin.data()[i] != (uint8_t) ((i * 7 + 3) & 0xFF)) intact = false;
        check(intact, "Spill::ReadPin: payload stays valid after release()");
        pin.reset();

        // Exercise release() -> pin_read() -> unpin_read() (previously leaked used_=true, preventing heap_ free).
        auto s2 = std::make_shared<strata::poly::Spill>(4096);
        uint8_t* p2 = s2->data();
        check(p2 != nullptr, "Spill::ReadPin(s2): allocated");
        for (size_t i = 0; i < 4096; ++i) p2[i] = (uint8_t) ((i * 11 + 5) & 0xFF);
        s2->release();
        {
            strata::poly::Spill::ReadPin pin2(s2);
            check((bool) pin2, "Spill::ReadPin(s2): pin_read after release()");
            bool intact2 = true;
            for (size_t i = 0; i < 4096; ++i)
                if (pin2.data()[i] != (uint8_t) ((i * 11 + 5) & 0xFF)) intact2 = false;
            check(intact2, "Spill::ReadPin(s2): payload intact after release() -> pin_read()");
        }
        const char* no_spill = std::getenv("STRATA_NO_SPILL");
        if (!no_spill || std::atoi(no_spill) == 0) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while ((s->has_heap() || s2->has_heap()) && std::chrono::steady_clock::now() < deadline) {
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            check(!s->has_heap() && !s2->has_heap(),
                  "Spill::unpin_read() must free heap_ once filed without leaking used_=true");
        }
    }

    // 2. capture_prefix_snapshot() produces byte-identical files to save_prefix() via async writer,
    //    returns non-blocking, deduplicates in-flight & saved (binds, hash), enforces bounded queue depth,
    //    and cleanly drains pending jobs on RAII destruction.
    {
        Fake e;
        CacheOptions o;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 64;
        o.every = 128;
        Conversations<Fake> kept(e, o);

        auto make_prompt = [](int base, int n) {
            std::vector<int32_t> ids((size_t) n);
            for (int i = 0; i < n; ++i) ids[(size_t) i] = base + i;
            return ids;
        };
        const auto p1 = make_prompt(100, 256);
        const auto p2 = make_prompt(500, 256);
        const auto p3 = make_prompt(900, 256);
        const auto p4 = make_prompt(1300, 256);

        auto feed = [&](const std::vector<int32_t>& ids, int64_t at) {
            const int64_t n = (int64_t) ids.size();
            const int64_t from = kept.resume(ids);
            kept.prefix_at(at);
            for (int64_t i = from; i < n;) {
                const bool last = i == n - 1;
                const int64_t m = last ? 1 : kept.until_checkpoint(i, n - 1 - i);
                kept.before(i, last);
                e.eval(ids.data() + i, m);
                kept.read(ids.data() + i, m);
                i += m;
            }
            kept.prompt_was(n);
            bool cap_new = false;
            check(kept.pin_auto_prefix(at, &cap_new) == strata::poly::Restored::ok, "async test: pin_auto_prefix");
        };

        // Feed p1 and capture both sync reference bytes and async zero-copy snapshot.
        feed(p1, 192);
        std::vector<uint8_t> sync_bytes;
        const uint64_t binds = 0x1122334455667788ULL;
        {
            TestHasher h;
            auto put = [&](const void* d, size_t n) {
                const auto* b = static_cast<const uint8_t*>(d);
                sync_bytes.insert(sync_bytes.end(), b, b + n);
                h.update(d, n);
                return true;
            };
            check(put(Writer::kMagic, sizeof(Writer::kMagic)) && put(&binds, sizeof(binds)), "sync hdr");
            check(kept.save_prefix(192, 65536, put), "sync save_prefix");
            const uint64_t dig = h.digest();
            const auto* db = reinterpret_cast<const uint8_t*>(&dig);
            sync_bytes.insert(sync_bytes.end(), db, db + sizeof(dig));
        }

        auto make_job = [&](uint64_t key_hash, const std::string& fname, int64_t at) -> Writer::Job {
            Conversations<Fake>::PrefixDiskSnapshot snap;
            check(kept.capture_prefix_snapshot(at, 65536, snap) && snap.valid(), "capture_prefix_snapshot");
            check(!snap.row_slices.empty() && snap.copied_rows.empty(),
                  "standard KV snapshot uses zero-copy Spill::ReadPin slices");
            Writer::Job j;
            j.key = {binds, key_hash};
            j.at = at;
            j.max_context = 4096;
            j.piece_bytes = 65536;
            j.free_floor_mib = 0;   // avoid host disk-free dependency in unit test
            j.max_slots = 4;
            j.dir = tmp;
            j.fname = fname;
            j.final_path = tmp / fname;
            j.final_utf8 = j.final_path.string();
            j.payload.head = {snap.head.row_bytes, snap.head.state_bytes, snap.head.tokens,
                              snap.head.prompt,    snap.head.marks,       snap.head.piece_rows};
            j.payload.body_bytes = snap.body_bytes;
            j.payload.tokens = std::move(snap.tokens);
            for (auto& m : snap.marks) j.payload.marks.push_back({m.pos, std::move(m.pin)});
            for (auto& rs : snap.row_slices) j.payload.row_slices.push_back({std::move(rs.pin), rs.byte_offset, rs.byte_len});
            j.payload.copied_rows = std::move(snap.copied_rows);
            return j;
        };

        std::mutex gate_mu;
        std::condition_variable gate_cv;
        bool started_first = false;
        bool release_first = false;
        std::atomic<int> on_saved_calls{0};

        {
            Writer writer(/*max_pending=*/1, /*log=*/nullptr);

            // Job 1 blocks inside worker hook so we can test non-blocking enqueue, in-flight dedup, and queue-full drop.
            Writer::Job j1 = make_job(0x0000000000000001ULL, "prefix-0000000000000001.bin", 192);
            j1.before_write_hook = [&] {
                std::unique_lock<std::mutex> lk(gate_mu);
                started_first = true;
                gate_cv.notify_all();
                gate_cv.wait(lk, [&] { return release_first; });
            };
            j1.on_saved = [&](int64_t, const std::vector<int32_t>&, const std::string&) {
                ++on_saved_calls;
                return std::vector<fs::path>{};
            };
            const auto t_enq0 = std::chrono::steady_clock::now();
            check(writer.enqueue(std::move(j1)) == Writer::EnqueueResult::queued, "async job 1 queued");
            const double enq_ms =
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_enq0).count();
            check(enq_ms < 50.0, "async enqueue returns immediately without blocking on disk");

            // Wait until worker thread is actively holding job 1.
            {
                std::unique_lock<std::mutex> lk(gate_mu);
                gate_cv.wait(lk, [&] { return started_first; });
            }

            // Duplicate of in-flight key 1 -> dedup_inflight!
            Writer::Job j1_dup = make_job(0x0000000000000001ULL, "prefix-0000000000000001.bin", 192);
            check(writer.enqueue(std::move(j1_dup)) == Writer::EnqueueResult::dedup_inflight,
                  "in-flight duplicate key must be deduplicated");

            // Queue depth = 1: job 2 fills the single pending slot; job 3 must drop cleanly (queue_full)!
            feed(p2, 192);
            Writer::Job j2 = make_job(0x0000000000000002ULL, "prefix-0000000000000002.bin", 192);
            j2.on_saved = [&](int64_t, const std::vector<int32_t>&, const std::string&) {
                ++on_saved_calls;
                return std::vector<fs::path>{};
            };
            check(writer.enqueue(std::move(j2)) == Writer::EnqueueResult::queued, "job 2 fills bounded pending queue");

            feed(p3, 192);
            Writer::Job j3 = make_job(0x0000000000000003ULL, "prefix-0000000000000003.bin", 192);
            check(writer.enqueue(std::move(j3)) == Writer::EnqueueResult::queue_full,
                  "job 3 must be dropped when pending queue is full");

            // Release worker and let RAII ~Writer() drain both job 1 and job 2 cleanly!
            {
                std::lock_guard<std::mutex> lk(gate_mu);
                release_first = true;
            }
            gate_cv.notify_all();
            writer.flush();

            const auto st = writer.stats();
            check(st.written == 2 && st.dedup_inflight == 1 && st.dropped_full == 1 && st.errors == 0,
                  "writer stats match 2 written, 1 in-flight dedup, 1 queue-full drop");
            check(on_saved_calls.load() == 2, "on_saved invoked for both written jobs");
            const auto completed = writer.take_completed();
            check(completed.size() == 2, "take_completed returns both written jobs for main-thread attach");
            for (const auto& c : completed) kept.attach_auto_prefix_disk_path(c.at, c.tokens, c.path_utf8);
            check(kept.auto_prefix_disk_paths().size() == 2, "main-thread attach recorded both disk paths");

            // Already-saved key 1 -> dedup_saved!
            feed(p1, 192);
            Writer::Job j1_again = make_job(0x0000000000000001ULL, "prefix-0000000000000001.bin", 192);
            check(writer.enqueue(std::move(j1_again)) == Writer::EnqueueResult::dedup_saved,
                  "already-saved key on disk must be deduplicated without rewrite");

            // Queue job 4 right before scope exit to prove ~Writer() drains pending job before returning.
            feed(p4, 192);
            Writer::Job j4 = make_job(0x0000000000000004ULL, "prefix-0000000000000004.bin", 192);
            check(writer.enqueue(std::move(j4)) == Writer::EnqueueResult::queued, "job 4 queued before destruction");
        }   // ~Writer() drains job 4 and joins cleanly

        // Verify byte-for-byte identity of job 1 file against synchronous save_prefix() output,
        // and verify job 4 completed during RAII destructor drain.
        const fs::path f1 = tmp / "prefix-0000000000000001.bin";
        const fs::path f4 = tmp / "prefix-0000000000000004.bin";
        check(fs::exists(f1) && fs::exists(f4), "both job 1 and destructor-drained job 4 exist on disk");
        std::ifstream in(f1, std::ios::binary);
        std::vector<uint8_t> async_bytes((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        check(async_bytes == sync_bytes, "async writer output is byte-for-byte identical to sync save_prefix()");
    }

    fs::remove_all(tmp, ec);
}

void pin_current_idempotent_and_resident_transitions() {
    using PinDiskInfo = Conversations<Fake>::PinDiskInfo;
    Chat c(options(0, 0));
    const std::vector<int32_t> sys_a = text(951, 512);
    const std::vector<int32_t> sys_b = text(952, 512);
    const std::vector<int32_t> other = text(953, 300);

    // Helper: read exact token list into cur_ with reply=0.
    auto load_exact = [&](const std::vector<int32_t>& toks) {
        std::vector<int32_t> copy = toks;
        c.ask(copy, /*reply=*/0);
    };
    auto find_resident = [&](const std::string& slot_name) -> int {
        for (const auto& info : c.kept.pinned_info())
            if (info.name == slot_name) return info.resident ? 1 : 0;
        return -1;
    };

    // 1. First pin_current("sys", resident=true): fresh capture, reused == false, saves state and rows.
    load_exact(sys_a);
    const int64_t st0 = c.e.save_state_calls;
    const int64_t rw0 = c.e.save_rows_calls;
    bool reused = true;
    PinDiskInfo disk{"stale", 99, 88, true};
    check(c.kept.pin_current("sys", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: initial capture succeeds");
    check(!reused && disk.path.empty() && !disk.verified && disk.size == 0 && disk.mtime_ns == 0,
          "idempotent pin_current: initial capture sets reused=false and clears disk metadata");
    check(c.e.save_state_calls > st0 && c.e.save_rows_calls > rw0,
          "idempotent pin_current: initial capture saves state and rows");

    c.kept.set_pinned_disk_path("sys", "/tmp/pin-sys.bin", 123456, 789012345, /*verified=*/true);

    // 2. Repeated pin_current("sys", resident=true) on exact same cur_: reused == true, ZERO save_state/save_rows calls.
    const int64_t st1 = c.e.save_state_calls;
    const int64_t rw1 = c.e.save_rows_calls;
    reused = false;
    disk = {};
    check(c.kept.pin_current("sys", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: immediate repeat succeeds");
    check(reused && disk.verified && disk.path == "/tmp/pin-sys.bin" && disk.size == 123456 &&
              disk.mtime_ns == 789012345,
          "idempotent pin_current: immediate repeat returns reused=true and exact disk fingerprint");
    check(c.e.save_state_calls == st1 && c.e.save_rows_calls == rw1,
          "idempotent pin_current: immediate repeat makes zero save_state/save_rows calls");

    // 3. Switch away and re-read sys_a (cur_ has no end mark and unsaved last token row): still hits fast path!
    load_exact(other);
    load_exact(sys_a);
    const int64_t st2 = c.e.save_state_calls;
    const int64_t rw2 = c.e.save_rows_calls;
    reused = false;
    disk = {};
    check(c.kept.pin_current("sys", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: repeat after switching away succeeds");
    check(reused && disk.verified && disk.path == "/tmp/pin-sys.bin" && disk.size == 123456 &&
              disk.mtime_ns == 789012345,
          "idempotent pin_current: repeat after switch returns reused=true and exact disk fingerprint");
    check(c.e.save_state_calls == st2 && c.e.save_rows_calls == rw2,
          "idempotent pin_current: repeat after switch makes zero save_state/save_rows calls");

    // 4. Same name, DIFFERENT tokens: invalidates old entry (reused == false, empty disk) and saves new content.
    load_exact(sys_b);
    const int64_t st3 = c.e.save_state_calls;
    const int64_t rw3 = c.e.save_rows_calls;
    reused = true;
    disk = {"stale", 1, 2, true};
    check(c.kept.pin_current("sys", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: different tokens re-pin succeeds");
    check(!reused && disk.path.empty() && !disk.verified,
          "idempotent pin_current: different tokens invalidates reuse and clears disk metadata");
    check(c.e.save_state_calls > st3 && c.e.save_rows_calls > rw3,
          "idempotent pin_current: different tokens saves new state and rows");
    load_exact(other);
    std::vector<int32_t> follow_b = sys_b + text(954, 16);
    check(c.ask(follow_b, /*reply=*/1) == (int64_t) sys_b.size(),
          "idempotent pin_current: updated pin serves new sequence");

    // 5. Resident upgrade (false -> true): reuses existing slot in place with zero save_state/save_rows calls.
    load_exact(sys_a);
    reused = true;
    disk = {};
    check(c.kept.pin_current("spill_slot", /*resident=*/false, &reused, &disk) == Restored::ok,
          "idempotent pin_current: non-resident spill pin succeeds");
    check(!reused, "idempotent pin_current: initial non-resident pin sets reused=false");
    c.kept.set_pinned_disk_path("spill_slot", "/tmp/pin-spill.bin", 222222, 333333333, /*verified=*/true);
    c.kept.release();
    check(find_resident("spill_slot") == 0, "idempotent pin_current: spill_slot starts resident=false");
    check(c.kept.pinned_ram_blobs("spill_slot") == 0,
          "idempotent pin_current: spill_slot blobs are not RAM-pinned before upgrade");

    const int64_t st4 = c.e.save_state_calls;
    const int64_t rw4 = c.e.save_rows_calls;
    reused = false;
    disk = {};
    check(c.kept.pin_current("spill_slot", /*resident=*/true, &reused, &disk) == Restored::ok,
          "idempotent pin_current: upgrade false -> true succeeds");
    check(reused && disk.verified && disk.path == "/tmp/pin-spill.bin" && disk.size == 222222 &&
              disk.mtime_ns == 333333333,
          "idempotent pin_current: upgrade false -> true hits fast path and preserves disk fingerprint");
    check(c.e.save_state_calls == st4 && c.e.save_rows_calls == rw4,
          "idempotent pin_current: upgrade false -> true makes zero save_state/save_rows calls");
    check(find_resident("spill_slot") == 1 && c.kept.pinned_ram_blobs("spill_slot") > 0,
          "idempotent pin_current: spill_slot upgraded to resident=true with RAM-pinned blobs");

    // 6. In-place resident downgrade (true -> false) on unshared blobs: reused == true, ZERO save_state/save_rows,
    //    resident flips to false, and blobs are unpinned from RAM.
    load_exact(sys_b);
    c.kept.set_pinned_disk_path("sys", "/tmp/pin-sys-b.bin", 444444, 555555555, /*verified=*/true);
    check(find_resident("sys") == 1 && c.kept.pinned_ram_blobs("sys") > 0,
          "idempotent pin_current: sys starts resident=true with RAM-pinned blobs before downgrade");
    const int64_t st5 = c.e.save_state_calls;
    const int64_t rw5 = c.e.save_rows_calls;
    reused = false;
    disk = {};
    check(c.kept.pin_current("sys", /*resident=*/false, &reused, &disk) == Restored::ok,
          "idempotent pin_current: in-place downgrade true -> false succeeds");
    check(reused && disk.verified && disk.path == "/tmp/pin-sys-b.bin" && disk.size == 444444 &&
              disk.mtime_ns == 555555555,
          "idempotent pin_current: in-place downgrade returns reused=true and preserves disk fingerprint");
    check(c.e.save_state_calls == st5 && c.e.save_rows_calls == rw5,
          "idempotent pin_current: in-place downgrade makes zero save_state/save_rows calls");
    check(find_resident("sys") == 0 && c.kept.pinned_ram_blobs("sys") == 0,
          "idempotent pin_current: in-place downgrade clears resident and unpins unshared blobs");

    // 7. Shared-blob safety across two resident pins: downgrading shared_a must NOT unpin blobs shared with shared_b!
    const std::vector<int32_t> sys_shared = text(955, 512);
    load_exact(sys_shared);
    check(c.kept.pin_current("shared_a", /*resident=*/true) == Restored::ok,
          "shared-blob downgrade: pin shared_a succeeds");
    check(c.kept.pin_current("shared_b", /*resident=*/true) == Restored::ok,
          "shared-blob downgrade: pin shared_b from same cur_ succeeds");
    const size_t shared_b_pinned_before = c.kept.pinned_ram_blobs("shared_b");
    check(shared_b_pinned_before > 0 && c.kept.pinned_ram_blobs("shared_a") > 0,
          "shared-blob downgrade: both shared pins have RAM-pinned blobs");

    const int64_t st6 = c.e.save_state_calls;
    const int64_t rw6 = c.e.save_rows_calls;
    reused = false;
    check(c.kept.pin_current("shared_a", /*resident=*/false, &reused) == Restored::ok,
          "shared-blob downgrade: downgrade shared_a succeeds");
    check(reused && c.e.save_state_calls == st6 && c.e.save_rows_calls == rw6,
          "shared-blob downgrade: downgrade shared_a is in-place with zero saves");
    check(find_resident("shared_a") == 0 && find_resident("shared_b") == 1,
          "shared-blob downgrade: shared_a is spill while shared_b remains resident");
    check(c.kept.pinned_ram_blobs("shared_b") == shared_b_pinned_before,
          "shared-blob downgrade: blobs shared with resident shared_b stay RAM-pinned");

    // Once shared_b is also downgraded, all shared blobs unpin cleanly.
    reused = false;
    check(c.kept.pin_current("shared_b", /*resident=*/false, &reused) == Restored::ok,
          "shared-blob downgrade: downgrade shared_b succeeds");
    check(reused && find_resident("shared_b") == 0 && c.kept.pinned_ram_blobs("shared_b") == 0 &&
              c.kept.pinned_ram_blobs("shared_a") == 0,
          "shared-blob downgrade: downgrading last resident sharer unpins all shared blobs");

    // 8. Disk path uniqueness + invalidate_pinned_disk_path():
    //    Assigning the same path to shared_b must invalidate shared_a's stale claim, and invalidate_pinned_disk_path
    //    must clear only the matching path.
    c.kept.set_pinned_disk_path("shared_a", "/tmp/shared-pin.bin", 1000, 2000, /*verified=*/true);
    c.kept.set_pinned_disk_path("sys", "/tmp/other-pin.bin", 3000, 4000, /*verified=*/true);
    c.kept.set_pinned_disk_path("shared_b", "/tmp/shared-pin.bin", 5000, 6000, /*verified=*/true);

    disk = {"stale", 1, 2, true};
    check(c.kept.pin_current("shared_a", /*resident=*/false, &reused, &disk) == Restored::ok && reused,
          "disk uniqueness: shared_a still reuses in-memory entry");
    check(disk.path.empty() && !disk.verified && disk.size == 0 && disk.mtime_ns == 0,
          "disk uniqueness: set_pinned_disk_path on shared_b cleared shared_a's duplicate path");

    disk = {};
    check(c.kept.pin_current("shared_b", /*resident=*/false, &reused, &disk) == Restored::ok && reused,
          "disk uniqueness: shared_b reuses in-memory entry");
    check(disk.verified && disk.path == "/tmp/shared-pin.bin" && disk.size == 5000 && disk.mtime_ns == 6000,
          "disk uniqueness: shared_b retains new fingerprint");

    c.kept.invalidate_pinned_disk_path("/tmp/shared-pin.bin");
    disk = {"stale", 1, 2, true};
    check(c.kept.pin_current("shared_b", /*resident=*/false, &reused, &disk) == Restored::ok && reused,
          "disk invalidation: shared_b still reuses in-memory entry");
    check(disk.path.empty() && !disk.verified && disk.size == 0 && disk.mtime_ns == 0,
          "disk invalidation: invalidate_pinned_disk_path cleared shared_b's fingerprint");

    // Unrelated entry on /tmp/other-pin.bin stays intact.
    load_exact(sys_b);
    disk = {};
    check(c.kept.pin_current("sys", /*resident=*/false, &reused, &disk) == Restored::ok && reused,
          "disk invalidation: unrelated sys slot reuses");
    check(disk.verified && disk.path == "/tmp/other-pin.bin" && disk.size == 3000 && disk.mtime_ns == 4000,
          "disk invalidation: unrelated entry's disk fingerprint untouched");
}

int main() {
    spill();
    for (const int64_t f : {0, 6000, 700}) {   // 700: reads that start and end between checkpoints
        far = f;
        one_conversation();
        two_conversations();
        shared_start();
        last_turn();
        limits();
        any_order();
    }
    far = 0;
    session_files();
    pinned_prompt();
    multi_slot_host_ram_pins();
    resident_pin_skips_spill_and_respects_budget();
    evict_to_ram_budget_cases();
    auto_shared_prefix();
    persistent_shared_prefix();
    auto_shared_prefix_cow();
    auto_shared_prefix_cow_disk_seam();
    async_shared_prefix_disk_writer();
    pin_current_idempotent_and_resident_transitions();
    quits = 3;   // with reads given up, the places a prompt is taken up from are others: any order, any options
    for (const int64_t f : {6000, 700}) {
        far = f;
        any_order();
    }
    quits = 0;
    long_read();
    std::printf("conversations_test: %d checks passed\n", checks);
    return 0;
}
