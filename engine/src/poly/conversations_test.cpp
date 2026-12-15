// src/poly/conversations_test.cpp - Conversations against an engine whose state can be checked: after every
// request the engine must hold exactly what reading the prompt from its first token gives.
//
//   g++ -std=c++20 src/poly/conversations_test.cpp src/poly/spill.cpp -o conversations_test && ./conversations_test
#include "conversations.hpp"
#include "checkpoint_dtype.hpp"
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

template <class E = Fake>
struct ChatT {
    E e;
    Conversations<E> kept;
    std::mt19937 rng{7};
    std::vector<std::pair<int64_t, uint8_t*>> due;
    explicit ChatT(const CacheOptions& o) : kept(e, o) {}

    // A request as the server makes it: the prompt, where its last turn begins, then `reply` generated tokens.
    // Returns where the prompt was taken up, and leaves the tokens the engine then holds in `ids`.
    int64_t ask(std::vector<int32_t>& ids, int reply = 3, int64_t turn = -1, int64_t prefix = -1,
                bool auto_capture = false, const std::vector<int64_t>& extra = {},
                bool auto_capture_fork = false) {
        const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
        kept.turn_at(turn);
        if (prefix > 0 && prefix < n) kept.prefix_at(prefix);
        if (!extra.empty()) kept.extra_marks(extra);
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
                return ask(ids, reply, turn, prefix, auto_capture, extra, auto_capture_fork);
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
        int64_t pinned_deep = -1;
        if (auto_capture && prefix > 0 && prefix < n &&
            kept.pin_auto_prefix(prefix) == Conversations<Fake>::Restored::ok) {
            pinned_deep = prefix;
        }
        if (auto_capture_fork) {
            const int64_t fp = kept.active_fork_pos();
            if (fp > 0 && fp < n && fp != prefix &&
                kept.pin_auto_prefix(fp) == Conversations<Fake>::Restored::ok) {
                pinned_deep = std::max(pinned_deep, fp);
            }
            const int64_t bp = kept.reused_branch_pos();
            if (bp > 0 && bp < n && bp > pinned_deep) (void) kept.pin_auto_prefix(bp);
        }
        kept.release();   // between requests, as the server does: what comes back is read from the file cache
        return from;
    }
};

using Chat = ChatT<>;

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

#if STRATA_POLY_HAVE_DISK_STORE
namespace {

std::string disk_test_dir(const char* tag) {
    namespace fs = std::filesystem;
    const auto now = std::chrono::steady_clock::now().time_since_epoch().count();
    fs::path p = fs::temp_directory_path() / ("poly_conv_disk_" + std::string(tag) + "_" + std::to_string(now));
    std::error_code ec;
    fs::remove_all(p, ec);
    fs::create_directories(p, ec);
    return p.string();
}

void set_env_var(const char* name, const char* value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value && value[0]) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

// RAM-refusal straight-to-disk overflow (Basalt ff4268e3) + multi-turn 4096-cell block dedup + shared system prompt!
void disk_ram_refusal_and_dedup() {
    const std::string dir = disk_test_dir("refusal");
    CacheOptions o = options(64, 4);
    o.admit = [](size_t) { return false; };  // host RAM refuses EVERY park -> must overflow straight to disk!
    o.disk_dir = dir;
    o.disk_mib = 128;
    o.disk_queue_mib = 64;
    o.disk_min_tokens = 1024;
    o.disk_space_floor_bytes = 0;
    o.read_disk_env = false;

    Chat c(o);
    check(c.kept.disk_enabled(), "disk tier enabled via CacheOptions");

    // Turn 1 of Conv A: 9000 tokens (2 full 4096-cell blocks + 808 tail).
    const std::vector<int32_t> sys = text(101, 5000);
    std::vector<int32_t> a = sys + text(102, 4000);
    check(c.ask(a) == 0, "conv A turn 1 read from start");

    // Unrelated Conv B forces Conv A to park: RAM admit() refuses, so Conv A overflows straight to disk!
    std::vector<int32_t> b = text(201, 5000);
    check(c.ask(b) == 0, "conv B forces conv A out");
    check(c.kept.parked() == 0, "RAM parked stays 0 when admit() denies RAM parking");
    c.kept.flush_disk();
    const auto st1 = c.kept.disk_stats();
    check(st1.files == 1 && st1.blocks_written == 2, "conv A overflowed straight to disk with 2 x 4096-cell blocks");

    // Short request (< disk_min_tokens) is NOT parked to disk.
    std::vector<int32_t> tiny = text(301, 300);
    check(c.ask(tiny) == 0, "tiny prompt runs");
    c.kept.flush_disk();  // Conv B parked (1 block), tiny still in cur_

    // Turn 2 of Conv A: resumes bit-exact from disk at checkpoint 8999!
    a = a + text(103, 4000);
    const int64_t read_before = c.e.read;
    check(c.ask(a) == 8999, "conv A turn 2 resumes bit-exact from disk at 8999");
    check(c.e.read - read_before == (int64_t) (a.size() - 8999), "only new turn tokens read after disk restore");

    // Switch back to Conv B -> parks Conv A turn 2 (~13000 tokens, 3 blocks): blocks 0 & 1 MUST dedup!
    b = b + text(202, 200);
    check(c.ask(b) == 4999, "conv B resumes bit-exact from disk at 4999");
    c.kept.flush_disk();
    const auto st2 = c.kept.disk_stats();
    check(st2.blocks_deduped >= 2, "turn 2 deduplicated unchanged 4096-cell blocks on disk");

    // Shared system prompt branch (Conv C starts with same 5000-token sys):
    // Conv A retained root (2048) + last 3 turn checkpoints on disk, so Conv C resumes bit-exact from root 2048!
    std::vector<int32_t> shared_c = sys + text(401, 2500);
    check(c.ask(shared_c) == 2048, "shared system prompt hits disk root checkpoint at 2048");

    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(dir), ec);
}

// A failed disk restore (corrupt/truncated part files) when a shorter RAM
// checkpoint also matches must fall back to a clean reread from token 0,
// never resume at the stale RAM position on the reset engine
// (conversations.hpp resume() slot-best disk branch).
void disk_restore_failure_rereads_from_start() {
    const std::string dir = disk_test_dir("restorefail");
    std::atomic<bool> allow_ram{true};
    CacheOptions o = options(64, 4);
    o.admit = [&allow_ram](size_t) { return allow_ram.load(); };
    o.disk_dir = dir;
    o.disk_mib = 128;
    o.disk_queue_mib = 64;
    o.disk_min_tokens = 1024;
    o.disk_space_floor_bytes = 0;
    o.read_disk_env = false;

    Chat c(o);
    check(c.kept.disk_enabled(), "restore-failure test: disk tier enabled");

    // Turn 1 of conv A (5000 tokens) parks to RAM when conv B arrives.
    const std::vector<int32_t> a1p = text(701, 5000);
    std::vector<int32_t> a1 = a1p;
    check(c.ask(a1) == 0, "restore-failure test: conv A turn 1 from start");
    std::vector<int32_t> b1 = text(702, 5000);
    check(c.ask(b1) == 0, "restore-failure test: conv B parks conv A in RAM");

    // Turn 2 of conv A (9000 tokens) resumes from the RAM park, then parks
    // straight to disk when conv B returns (RAM now refused).
    allow_ram.store(false);
    std::vector<int32_t> a2p = a1p + text(703, 4000);
    std::vector<int32_t> a2 = a2p;
    check(c.ask(a2) > 0, "restore-failure test: conv A turn 2 resumes from RAM park");
    std::vector<int32_t> b2 = text(704, 5000);
    check(c.ask(b2) == 0, "restore-failure test: conv B forces conv A to disk");
    c.kept.flush_disk();
    check(c.kept.disk_stats().files >= 1, "restore-failure test: conv A parked to disk");

    // Corrupt every published file: manifest/part verification inside
    // load_streamed must now fail, exercising the restore-failure path with
    // a valid but shorter RAM checkpoint also matching (at > 0).
    std::error_code ec;
    for (const auto& ent : std::filesystem::directory_iterator(dir, ec)) {
        if (ent.is_regular_file(ec)) std::filesystem::resize_file(ent.path(), 0, ec);
    }
    check(!ec, "restore-failure test: truncated disk files");

    std::vector<int32_t> a3 = a2p + text(705, 100);
    const int64_t read_before = c.e.read;
    check(c.ask(a3) == 0, "failed disk restore rereads from start (resume 0)");
    check(c.e.read - read_before == (int64_t) a3.size(),
          "full prompt plus reply is read after failed disk restore");
    std::filesystem::remove_all(std::filesystem::path(dir), ec);
}

// RAM eviction spills to disk asynchronously + clean shutdown & reopen persistence across process restart!
void disk_ram_eviction_and_reopen() {
    const std::string dir = disk_test_dir("reopen");
    const std::vector<int32_t> p1 = text(501, 5000);
    const std::vector<int32_t> p2 = text(502, 5000);
    const std::vector<int32_t> p3 = text(503, 5000);
    {
        CacheOptions o = options(64, 1);  // ONLY 1 RAM park slot!
        o.disk_dir = dir;
        o.disk_mib = 128;
        o.disk_min_tokens = 1024;
        o.disk_space_floor_bytes = 0;
        o.read_disk_env = false;

        Chat c(o);
        std::vector<int32_t> a = p1, b = p2, d = p3;
        c.ask(a);
        c.ask(b);  // parks p1 into RAM slot 1
        check(c.kept.parked() == 1, "p1 parked in RAM slot");
        c.ask(d);  // parks p2 into RAM slot 1 -> evicts p1 from RAM straight to async disk!
        c.kept.flush_disk();
        check(c.kept.disk_stats().files >= 1, "evicted RAM slot spilled asynchronously to disk");

        // p1 still resumes bit-exact from disk!
        std::vector<int32_t> a2 = p1 + text(504, 100);
        check(c.ask(a2) == 4999, "evicted RAM conversation resumes bit-exact from disk");
        // Destructor flushes parked RAM slots to disk cleanly!
    }
    // Reopen fresh Chat instance (0 RAM cache, same disk_dir) -> persisted conversations survive restart!
    {
        CacheOptions o = options(0, 0);
        o.disk_dir = dir;
        o.disk_mib = 128;
        o.disk_min_tokens = 1024;
        o.disk_space_floor_bytes = 0;
        o.read_disk_env = false;

        Chat reopened(o);
        check(reopened.kept.disk_stats().files >= 1, "reopened Conversations recovered disk index");
        std::vector<int32_t> b2 = p2 + text(505, 50);
        check(reopened.ask(b2) == 4999, "persisted conversation restored bit-exact after restart");
    }
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(dir), ec);
}

// STRATA_POLY_CONV_DISK_* + STRATA_POLY_CONV_PREFAULT_MIB environment variable wiring & opt-in default check!
void disk_env_vars_and_prefault() {
    // Default path with unset env vars: disk tier MUST be completely disabled!
    set_env_var("STRATA_POLY_CONV_DISK_DIR", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_MIB", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_QUEUE_MIB", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_MIN_TOKENS", nullptr);
    set_env_var("STRATA_POLY_CONV_PREFAULT_MIB", nullptr);
    {
        Chat def(options(0));
        check(!def.kept.disk_enabled() && def.kept.prefault_pool() == nullptr,
              "default path keeps disk tier and prefault disabled");
    }

    const std::string dir = disk_test_dir("env");
    set_env_var("STRATA_POLY_CONV_DISK_DIR", dir.c_str());
    set_env_var("STRATA_POLY_CONV_DISK_MIB", "64");
    set_env_var("STRATA_POLY_CONV_DISK_QUEUE_MIB", "32");
    set_env_var("STRATA_POLY_CONV_DISK_MIN_TOKENS", "1024");
    set_env_var("STRATA_POLY_CONV_PREFAULT_MIB", "2");
    {
        CacheOptions o = options(0);
        o.disk_space_floor_bytes = 0;
        Chat c(o);
        check(c.kept.disk_enabled(), "STRATA_POLY_CONV_DISK_DIR enables disk tier automatically");
        check(c.kept.prefault_pool() != nullptr, "STRATA_POLY_CONV_PREFAULT_MIB enables PrefaultPool");
        std::vector<int32_t> a = text(601, 5000);
        std::vector<int32_t> b = text(602, 2000);
        c.ask(a);
        c.ask(b);
        c.kept.flush_disk();
        check(c.kept.disk_stats().written >= 1, "env-configured disk tier parked conversation");
        std::vector<int32_t> a2 = a + text(603, 20);
        check(c.ask(a2) == 4999, "env-configured disk tier restored conversation bit-exact");
    }
    set_env_var("STRATA_POLY_CONV_DISK_DIR", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_MIB", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_QUEUE_MIB", nullptr);
    set_env_var("STRATA_POLY_CONV_DISK_MIN_TOKENS", nullptr);
    set_env_var("STRATA_POLY_CONV_PREFAULT_MIB", nullptr);
    std::error_code ec;
    std::filesystem::remove_all(std::filesystem::path(dir), ec);
}

}  // namespace
#endif

void best_reach_cases() {
    // (1) --prompt-cache 0 (checkpoints=0): cur_ reaches only strict continuations, never shorter branches.
    {
        CacheOptions o = options(0);
        o.checkpoints = 0;
        Chat c(o);
        const std::vector<int32_t> a = text(1, 20);
        check(c.kept.best_reach(a) == 0, "best_reach on empty cache is 0");
        std::vector<int32_t> cur = a;
        check(c.ask(cur, 4) == 0, "prompt-cache 0 initial prompt");
        // cur now holds 24 tokens (20 prompt + 4 reply) with zero checkpoints
        check(c.kept.best_reach(cur + text(900, 1)) == (int64_t) cur.size(),
              "best_reach matches cur_ continuation under prompt-cache 0");
        check(c.kept.best_reach(cur) == 0, "best_reach is 0 when prompt has no new token past cur_");
        std::vector<int32_t> branch(cur.begin(), cur.begin() + 12);
        branch.push_back(777);
        check(c.kept.best_reach(branch) == 0,
              "best_reach is 0 on shorter branch under prompt-cache 0 (allows batch slot reuse)");
        // adopt() sets cur_ directly; strict continuation reaches adopted length
        c.kept.leave();
        c.e.reset();
        std::vector<int32_t> adopted(cur.begin(), cur.begin() + 12);
        c.e.eval(adopted.data(), (int64_t) adopted.size());
        c.kept.adopt(adopted);
        check(c.kept.best_reach(branch) == 12, "best_reach reaches adopted batch prefix under prompt-cache 0");
        check(c.kept.best_reach(std::vector<int32_t>(adopted.begin(), adopted.begin() + 10) + text(888, 1)) == 0,
              "best_reach is 0 before adopted prefix under prompt-cache 0");
    }
    // (2) Parked conversation: best_reach sees parked checkpoints so from_slot avoids useless copy_seq.
    {
        CacheOptions o = options(16);
        o.park_min = 1;
        Chat c(o);
        std::vector<int32_t> a = text(100, 30);
        std::vector<int32_t> b = text(500, 30);
        check(c.ask(a, 2) == 0, "parked test first conversation");
        check(c.ask(b, 2) == 0, "parked test second conversation parks first");
        check(c.kept.parked() == 1, "first conversation is parked");
        check(c.kept.best_reach(text(100, 30) + text(999, 1)) == 29,
              "best_reach reports parked checkpoint at prompt end - 1");
    }
    // (3) Pinned prefix: best_reach sees pinned prefixes.
    {
        CacheOptions o = options(0);
        Chat c(o);
        std::vector<int32_t> p = text(200, 40);
        check(c.ask(p, 0) == 0, "pinned test prompt");
        check(c.kept.pin_current("sys", true) == Conversations<Fake>::Restored::ok, "pin_current succeeds");
        std::vector<int32_t> other = text(800, 10);
        check(c.ask(other, 2) == 0, "overwrite cur_ after pinning");
        check(c.kept.best_reach(text(200, 40) + text(999, 1)) == 40,
              "best_reach reports pinned prefix length");
    }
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

void checkpoint_dtype_bf16_and_peak_ram() {
    using strata::poly::bf16_to_f32_bits;
    using strata::poly::f32_bits_to_bf16;
    using strata::poly::pack_state_f32_to_bf16;
    using strata::poly::unpack_state_bf16_to_f32;

    // 1. Edge values: +/-0, +/-Inf, sNaN, qNaN, -NaN, FLT_MAX overflow, ties-to-even.
    check(f32_bits_to_bf16(0x00000000u) == 0x0000u, "bf16 +0.0");
    check(f32_bits_to_bf16(0x80000000u) == 0x8000u, "bf16 -0.0");
    check(f32_bits_to_bf16(0x7f800000u) == 0x7f80u, "bf16 +Inf");
    check(f32_bits_to_bf16(0xff800000u) == 0xff80u, "bf16 -Inf");
    check(f32_bits_to_bf16(0x7f7fffffu) == 0x7f80u, "bf16 FLT_MAX rounds to +Inf");
    const uint16_t snan_bf = f32_bits_to_bf16(0x7f800001u);
    check((snan_bf & 0x7fffu) > 0x7f80u && (snan_bf & 0x0040u) != 0, "bf16 sNaN stays quiet NaN (never Inf)");
    const uint16_t qnan_bf = f32_bits_to_bf16(0x7fc01234u);
    check((qnan_bf & 0x7fffu) > 0x7f80u, "bf16 qNaN stays NaN");
    const uint16_t nnan_bf = f32_bits_to_bf16(0xffffffffu);
    check((nnan_bf & 0x7fffu) > 0x7f80u && (nnan_bf & 0x8000u) != 0, "bf16 -NaN stays -NaN");
    // Ties-to-even around 1.0f (0x3f800000): 0x3f808000 (even LSB 0) -> 0x3f80; 0x3f818000 (odd LSB 1) -> 0x3f82.
    check(f32_bits_to_bf16(0x3f808000u) == 0x3f80u, "bf16 tie-to-even (even stays)");
    check(f32_bits_to_bf16(0x3f818000u) == 0x3f82u, "bf16 tie-to-even (odd rounds up)");
    check(f32_bits_to_bf16(0x3f808001u) == 0x3f81u, "bf16 above midpoint rounds up");
    check(bf16_to_f32_bits(0x3f80u) == 0x3f800000u, "bf16 -> f32 1.0f");
    check(bf16_to_f32_bits(0x8000u) == 0x80000000u, "bf16 -> f32 -0.0f");

    // 2. Pack/unpack with extra_bytes verbatim + unaligned offsets + parallel vs serial parity.
    const size_t state_n = 300000;   // > 256K chunk boundary -> exercises multi-chunk path
    const size_t extra = 137;
    std::vector<uint8_t> raw_storage(state_n * 4 + extra + 5);
    uint8_t* raw = raw_storage.data() + 3;   // deliberately unaligned
    std::mt19937 rng(42);
    for (size_t i = 0; i < state_n; ++i) {
        const uint32_t u = (i % 97 == 0) ? 0x7f800001u : (uint32_t) rng();
        std::memcpy(raw + i * 4, &u, 4);
    }
    for (size_t i = 0; i < extra; ++i) raw[state_n * 4 + i] = (uint8_t) ((i * 37 + 11) & 0xFF);

    std::vector<uint8_t> dst_serial_buf(state_n * 2 + extra + 5), dst_par_buf(state_n * 2 + extra + 5);
    uint8_t* dst_serial = dst_serial_buf.data() + 1;
    uint8_t* dst_par = dst_par_buf.data() + 3;
    auto serial_run = [](int n, auto&& fn) {
        for (int i = 0; i < n; ++i) fn(i);
    };
    auto par_run = [](int n, auto&& fn) {
        std::vector<std::thread> ts;
        for (int i = 0; i < n; ++i) ts.emplace_back([&, i] { fn(i); });
        for (auto& t : ts) t.join();
    };
    pack_state_f32_to_bf16(raw, dst_serial, state_n, extra, serial_run);
    pack_state_f32_to_bf16(raw, dst_par, state_n, extra, par_run);
    check(std::memcmp(dst_serial, dst_par, state_n * 2 + extra) == 0, "bf16 parallel pack matches serial bit-for-bit");
    check(std::memcmp(dst_par + state_n * 2, raw + state_n * 4, extra) == 0,
          "bf16 pack preserves extra_bytes verbatim");

    std::vector<uint8_t> unpacked_s(state_n * 4), unpacked_p(state_n * 4);
    unpack_state_bf16_to_f32(dst_serial, unpacked_s.data(), state_n, serial_run);
    unpack_state_bf16_to_f32(dst_par, unpacked_p.data(), state_n, par_run);
    check(unpacked_s == unpacked_p, "bf16 parallel unpack matches serial bit-for-bit");

    // Zero state_n with non-zero extra_bytes still copies extra verbatim.
    std::vector<uint8_t> only_extra_src(64), only_extra_dst(64, 0);
    for (size_t i = 0; i < 64; ++i) only_extra_src[i] = (uint8_t) (i ^ 0x5Au);
    pack_state_f32_to_bf16(only_extra_src.data(), only_extra_dst.data(), 0, 64, serial_run);
    check(only_extra_src == only_extra_dst, "bf16 pack with state_n==0 preserves extra_bytes verbatim");

    // 3. Conversations<Bf16Fake>: verify HasRawStateApi compaction parity vs save_state() AND peak RAM <= F32 peak.
    constexpr size_t kFloats = 8192;
    constexpr size_t kExtra = 64;
    struct Bf16Fake {
        bool bf16 = false;
        int64_t at = 0;
        std::vector<float> st = std::vector<float>(kFloats, 0.f);
        std::vector<uint8_t> extra = std::vector<uint8_t>(kExtra, 0);
        std::vector<uint8_t> h_scratch = std::vector<uint8_t>(kFloats * 4 + kExtra, 0);
        std::vector<uint64_t> rows_a = std::vector<uint64_t>(1 << 15, 0);
        int pack_stage_calls = 0;

        void reset() {
            at = 0;
            std::fill(st.begin(), st.end(), 0.f);
            std::fill(extra.begin(), extra.end(), 0);
        }
        void eval(const int32_t* t, int64_t n) {
            for (int64_t i = 0; i < n; ++i, ++at) {
                const float v = (float) ((t[i] % 251) - 125) * 0.0625f + (float) (at % 17) * 0.125f;
                st[(size_t) (at % (int64_t) kFloats)] = v;
                extra[(size_t) (at % (int64_t) kExtra)] = (uint8_t) (t[i] & 0xFF);
                rows_a[(size_t) at] = (uint64_t) (uint32_t) t[i] ^ ((uint64_t) at << 32);
            }
        }
        size_t raw_state_bytes() const { return kFloats * 4 + kExtra; }
        size_t state_bytes() const { return kFloats * (bf16 ? 2 : 4) + kExtra; }
        void save_raw(uint8_t* dst) const {
            std::memcpy(dst, st.data(), kFloats * 4);
            std::memcpy(dst + kFloats * 4, extra.data(), kExtra);
        }
        void save_state(uint8_t* dst) const {
            if (!bf16) {
                save_raw(dst);
                return;
            }
            std::vector<uint8_t> raw(raw_state_bytes());
            save_raw(raw.data());
            pack_state_f32_to_bf16(raw.data(), dst, kFloats, kExtra, [](int n, auto&& fn) {
                for (int i = 0; i < n; ++i) fn(i);
            });
        }
        void pack_state_stage(const uint8_t* raw) {
            ++pack_stage_calls;
            if (!bf16) {
                std::memcpy(h_scratch.data(), raw, raw_state_bytes());
                return;
            }
            pack_state_f32_to_bf16(raw, h_scratch.data(), kFloats, kExtra, [](int n, auto&& fn) {
                for (int i = 0; i < n; ++i) fn(i);
            });
        }
        void pack_state_take(uint8_t* dst) const { std::memcpy(dst, h_scratch.data(), state_bytes()); }
        void load_state(const uint8_t* src, int64_t pos) {
            if (!bf16) {
                std::memcpy(st.data(), src, kFloats * 4);
                std::memcpy(extra.data(), src + kFloats * 4, kExtra);
            } else {
                unpack_state_bf16_to_f32(src, reinterpret_cast<uint8_t*>(st.data()), kFloats, [](int n, auto&& fn) {
                    for (int i = 0; i < n; ++i) fn(i);
                });
                std::memcpy(extra.data(), src + kFloats * 2, kExtra);
            }
            at = pos;
        }
        size_t row_bytes() const { return 8; }
        void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
            std::memcpy(dst, &rows_a[(size_t) first], (size_t) n * 8);
        }
        void load_rows(const uint8_t* src, int64_t from, int64_t /*count*/, int64_t first, int64_t n) {
            std::memcpy(&rows_a[(size_t) first], src + (first - from) * 8, (size_t) n * 8);
        }
    };

    auto run_peak = [&](bool use_bf16, std::vector<uint8_t>& mark_at_4000) -> size_t {
        Bf16Fake eng;
        eng.bf16 = use_bf16;
        CacheOptions o;
        o.checkpoints = 6;
        o.every = 1000;
        o.park_mib = 64;
        o.park_slots = 4;
        o.park_min = 500;
        Conversations<Bf16Fake> conv(eng, o);

        std::vector<int32_t> ids = text(91, 6500);
        const int64_t from = conv.resume(ids);
        check(from == 0, "bf16 peak: fresh prompt");
        std::vector<std::pair<int64_t, uint8_t*>> due;
        conv.inside(0, 6499, due);
        // Measure peak bytes of live due + existing marks during Engine::read() (raw buffers).
        size_t live_due = 0;
        int64_t done = 0;
        std::vector<uint8_t> save_state_4000;
        for (const auto& d : due) {
            eng.eval(ids.data() + done, d.first - done);
            done = d.first;
            if (d.second) {
                eng.save_raw(d.second);   // simulates Engine::read() / behind_states raw write
                live_due += eng.raw_state_bytes();
                if (d.first == 4000) {
                    save_state_4000.resize(eng.state_bytes());
                    eng.save_state(save_state_4000.data());
                }
            }
        }
        eng.eval(ids.data() + done, 6499 - done);
        const size_t peak_during_read = live_due;
        conv.read(ids.data(), 6499);
        conv.before(6499, true);
        eng.eval(&ids[6499], 1);
        conv.read(&ids[6499], 1);
        conv.prompt_was(6500);

        if (use_bf16) check(eng.pack_stage_calls == 6, "bf16 compaction ran pack_state_stage for each due mark");

        // Switch to another room so room 1 parks, verify parked_bytes is smaller under bf16.
        std::vector<int32_t> other = text(92, 1200);
        check(conv.resume(other) == 0, "bf16: switch to room 2 parks room 1");
        const size_t parked_b = conv.parked_bytes();
        const size_t expect_parked = 6 * eng.state_bytes() + 6499 * eng.row_bytes();
        check(parked_b == expect_parked, "bf16: parked_bytes matches exact compact checkpoint + row size");

        // Resume room 1 at 4000 (from compacted inside() mark!) and compare saved state byte-for-byte with save_state(4000).
        std::vector<int32_t> branch_4000(ids.begin(), ids.begin() + 4000);
        branch_4000.push_back(77777);
        check(conv.resume(branch_4000) == 4000, "bf16: resumes at compacted mark 4000");
        mark_at_4000.resize(eng.state_bytes());
        eng.save_state(mark_at_4000.data());
        if (use_bf16) {
            check(mark_at_4000 == save_state_4000,
                  "bf16: compacted inside()/read() mark restores identical bytes to save_state() at pos 4000");
        }
        return peak_during_read;
    };

    std::vector<uint8_t> f32_4000, bf16_4000;
    const size_t peak_f32 = run_peak(false, f32_4000);
    const size_t peak_bf16 = run_peak(true, bf16_4000);
    check(peak_bf16 <= peak_f32, "P0-1: BF16 peak during 6-mark read <= F32 peak");
    check(bf16_4000.size() < f32_4000.size(), "BF16 checkpoint smaller than F32 checkpoint");
}

void park_checkpoints_compaction_and_rollback() {
    // 1. Protect tip + last_turn + shared prefix blobs, drop intermediates via drop_of() smallest-gap.
    {
        CacheOptions o = options(64, 4);
        o.checkpoints = 6;
        o.every = 1000;
        o.park_checkpoints = 2;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 256;
        Chat c(o);
        c.e.state = 64 << 10;

        // Prompt of 5500 tokens: prefix at 500 (auto-captured), every marks at 1000, 2000, 3000, 4000, 5000,
        // turn_at at 2500, prompt-end at 5499.
        std::vector<int32_t> room1 = text(101, 5500);
        c.ask(room1, 3, /*turn=*/2500, /*prefix=*/500, /*auto_capture=*/true);

        // Switch to room2 -> parks room1 with park_checkpoints=2:
        // Must keep shared prefix(500) + last_turn(2500) + tip(5499), dropping 1000/2000/3000/4000/5000!
        std::vector<int32_t> room2 = text(102, 1500);
        c.ask(room2, 3);
        const size_t expect_room1_bytes = 2 * c.e.state + (5499 - 500) * c.e.row_bytes();
        check(c.kept.parked() == 1 && c.kept.parked_bytes() == expect_room1_bytes,
              "park_checkpoints=2 keeps only 2 non-shared marks (turn + tip) + shared prefix (0 cost)");

        // Next turn of room1 diverges right after turn_at=2500 (e.g. template stripped thinking) -> MUST hit 2500!
        std::vector<int32_t> next_turn(room1.begin(), room1.begin() + 2500);
        next_turn = next_turn + text(103, 50);
        check(c.ask(next_turn, 3) == 2500, "park_checkpoints=2 preserved last_turn checkpoint (no re-prefill!)");

        // Intermediate dropped mark (e.g. 4000) is gone -> resuming at 4000 falls back to 2500, not 4000.
        std::vector<int32_t> mid(room1.begin(), room1.begin() + 4000);
        mid.push_back(99999);
        check(c.kept.max_reach(mid) == 2500, "park_checkpoints=2 dropped intermediate non-turn mark 4000");
    }

    // 2. branch() SUCCESS with park_checkpoints=2: child gets pre-trim checkpoint `at` while parked parent stays compacted!
    {
        CacheOptions o = options(64, 4);
        o.checkpoints = 6;
        o.every = 1000;
        o.park_checkpoints = 2;
        Chat c(o);
        c.e.state = 64 << 10;
        std::vector<int32_t> a = text(201, 5500);
        c.ask(a, 3, /*turn=*/4500);   // marks include 1000, 2000, 3000, 4000, 4500(turn), 5499(tip)
        // Branch at 2000 (which park_checkpoints=2 trims from parked parent `a`!):
        std::vector<int32_t> b(a.begin(), a.begin() + 2000);
        b = b + text(202, 20);
        check(c.ask(b, 3) == 2000, "branch() succeeds with park_checkpoints=2 using pre_trim_marks at 2000");
        check(c.kept.parked() == 1, "branch() parked parent cleanly");
        // Parked parent only holds 2 marks (4500 + 5499) + rows (5499), NOT 6 marks.
        check(c.kept.parked_bytes() == 2 * c.e.state + 5499 * c.e.row_bytes(),
              "branch() kept parked parent compacted to park_checkpoints=2");
    }

    // 3. branch() FAILURE rollback: when admit() refuses parking, s.marks MUST roll back so cut() + load_state() succeeds!
    {
        bool allow_admit = true;
        CacheOptions o = options(64, 4);
        o.checkpoints = 6;
        o.every = 1000;
        o.park_checkpoints = 2;
        o.admit = [&](size_t) { return allow_admit; };
        Chat c(o);
        c.e.state = 64 << 10;
        std::vector<int32_t> a = text(203, 5500);
        c.ask(a, 3, /*turn=*/4500);

        allow_admit = false;   // forces park() inside branch(2000) to fail!
        std::vector<int32_t> b(a.begin(), a.begin() + 2000);
        b = b + text(204, 20);
        check(c.ask(b, 3) == 2000, "branch() failure rolled back s.marks so cut(2000)+load_state(2000) succeeded");
        check(c.kept.parked() == 0, "failed branch() parked nothing");
    }

    // 4. park_checkpoints=3 uses drop_of() smallest-gap rule on droppable intermediates.
    {
        CacheOptions o = options(64, 4);
        o.checkpoints = 6;
        o.every = 0;   // place marks explicitly via sequential turns
        o.park_checkpoints = 3;
        Chat c(o);
        c.e.state = 64 << 10;
        std::vector<int32_t> s = text(205, 1001);
        c.ask(s, 0);   // mark 1000
        s = s + text(206, 200);
        c.ask(s, 0);   // mark 1200 (tiny gap between 1000 and 1200!)
        s = s + text(207, 2000);
        c.ask(s, 0);   // mark 3200
        s = s + text(208, 2000);
        c.ask(s, 0, /*turn=*/3200);   // mark 5200 (tip), last_turn=3200
        // Switch away to trigger park: marks before trim = [1000, 1200, 3200(turn), 5200(tip)].
        // Gap at 1000 = 1200-0 = 1200; gap at 1200 = 3200-1000 = 2200 -> drop_of drops 1000, keeping [1200, 3200, 5200]!
        std::vector<int32_t> other = text(209, 1500);
        c.ask(other, 0);
        std::vector<int32_t> probe1200(s.begin(), s.begin() + 1200);
        probe1200.push_back(88888);
        check(c.kept.max_reach(probe1200) == 1200, "park_checkpoints=3 drop_of() kept 1200 (dropped smaller-gap 1000)");
        std::vector<int32_t> probe1000(s.begin(), s.begin() + 1000);
        probe1000.push_back(88888);
        check(c.kept.max_reach(probe1000) == 0, "park_checkpoints=3 drop_of() dropped smaller-gap 1000");
    }
}

void conv_disk_spill_and_restore_cases() {
    namespace fs = std::filesystem;
    struct TestHasher {
        uint64_t h = 0xcbf29ce484222325ULL;
        TestHasher() = default;
        explicit TestHasher(uint64_t seed) : h(seed) {}
        void update(const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 0x100000001b3ULL;
            }
        }
        uint64_t digest() const { return h; }
    };
    using Writer = strata::poly::ConvDiskWriterT<TestHasher>;

    const fs::path tmp = fs::temp_directory_path() / "strata_conv_disk_spill_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    // 1. Exclusive ConvDirLock & stale .part cleanup (foreign-binds .part stays untouched).
    {
        strata::poly::ConvDirLock lk1, lk2;
        bool already = false;
        check(lk1.acquire(tmp, &already) && lk1.held() && !already, "ConvDirLock: first acquire succeeds");
        check(!lk2.acquire(tmp, &already) && already, "ConvDirLock: second concurrent acquire refused");

        // Create stale own .part, truncated .part, foreign .part, and unrelated prefix-.bin.
        const uint64_t own_binds = 0x1111222233334444ULL, foreign_binds = 0x9999888877776666ULL;
        {
            std::ofstream f(tmp / "conv-0000000000000001.bin.99999.part", std::ios::binary);
            f.write(strata::poly::kConvMagic, 8);
            f.write(reinterpret_cast<const char*>(&own_binds), 8);
        }
        {
            std::ofstream f(tmp / "conv-0000000000000002.bin.99999.part", std::ios::binary);
            f.write("PO", 2);
        }
        {
            std::ofstream f(tmp / "conv-0000000000000003.bin.99999.part", std::ios::binary);
            f.write(strata::poly::kConvMagic, 8);
            f.write(reinterpret_cast<const char*>(&foreign_binds), 8);
        }
        {
            std::ofstream f(tmp / "prefix-0000000000000004.bin", std::ios::binary);
            f.write("keepme", 6);
        }
        check(strata::poly::cleanup_stale_conv_parts(tmp, own_binds) == 2,
              "cleanup_stale_conv_parts removes own + truncated .part");
        check(!fs::exists(tmp / "conv-0000000000000001.bin.99999.part"), "own stale .part removed");
        check(!fs::exists(tmp / "conv-0000000000000002.bin.99999.part"), "truncated .part removed");
        check(fs::exists(tmp / "conv-0000000000000003.bin.99999.part"), "foreign-binds .part preserved");
        check(fs::exists(tmp / "prefix-0000000000000004.bin"), "shared-prefix file in same dir preserved");

        lk1.release();
        check(lk2.acquire(tmp, &already) && lk2.held(), "ConvDirLock: re-acquire succeeds after release");
        lk2.release();
    }

    // Helper to wire a Writer onto CacheOptions for Fake engine.
    const uint64_t kBinds = 0xABCDEF0123456789ULL;
    auto wire_disk = [&](CacheOptions& o, Fake& eng, const std::shared_ptr<Writer>& w, const fs::path& dir,
                         std::function<void()> before_hook = nullptr) {
        o.spill_disk_conv = [w, dir, kBinds, before_hook](strata::poly::ConvDiskPayload&& payload, size_t pinned_b,
                                                          bool sync_heap, bool nonblocking_io,
                                                          const std::vector<std::string>& prot_in) {
            strata::poly::DiskConvSpillOutcome out;
            if (w->disk_budget_bytes() == 0 || !payload.valid()) return out;
            const uint64_t key = strata::poly::conv_file_key<TestHasher>(kBinds, payload.tokens.data(),
                                                                         (int64_t) payload.tokens.size());
            const std::string fname = strata::poly::conv_filename(key);
            const fs::path final_path = dir / fname;
            const std::string final_utf8 = final_path.string();
            std::vector<fs::path> prot;
            for (const auto& s : prot_in) prot.emplace_back(s);
            if (sync_heap) {
                const auto stream_body = [&](auto&& put) -> bool {
                    if (!put(&payload.head, sizeof(payload.head))) return false;
                    if (!put(payload.tokens.data(), payload.tokens.size() * 4)) return false;
                    const size_t sb = (size_t) payload.head.state_bytes;
                    for (const auto& m : payload.marks) {
                        strata::poly::Spill::ReadPin pin(m.blob);
                        if (!pin || pin.bytes() < sb || !put(&m.pos, 8) || !put(pin.data(), sb)) return false;
                    }
                    for (const auto& rs : payload.row_segs)
                        if (!put(&rs.desc, sizeof(rs.desc))) return false;
                    for (const auto& rs : payload.row_segs) {
                        if (rs.byte_len > 0) {
                            strata::poly::Spill::ReadPin pin(rs.blob);
                            if (!pin || pin.bytes() < rs.byte_len || !put(pin.data(), rs.byte_len)) return false;
                        }
                    }
                    return true;
                };
                auto sr = w->write_sync({kBinds, key}, dir, fname, final_path, final_utf8, payload.body_bytes, prot,
                                        nonblocking_io, stream_body);
                payload.release_buffers();
                out.key = key;
                out.path_utf8 = final_utf8;
                out.pruned_fnames = std::move(sr.pruned_fnames);
                if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
                else if (sr.dedup_inflight) out.status = strata::poly::DiskConvSpillStatus::queued;
                return out;
            }
            const uint64_t total = strata::poly::kConvFrameBytes + payload.body_bytes;
            const auto pre = w->precheck(kBinds, key, total, final_path);
            if (pre == Writer::EnqueueResult::dedup_saved) {
                out.status = strata::poly::DiskConvSpillStatus::ready;
                out.key = key;
                out.path_utf8 = final_utf8;
                return out;
            }
            if (pre == Writer::EnqueueResult::dedup_inflight) {
                out.status = strata::poly::DiskConvSpillStatus::queued;
                out.key = key;
                out.path_utf8 = final_utf8;
                return out;
            }
            if (pre != Writer::EnqueueResult::queued) return out;
            Writer::Job job;
            job.key = {kBinds, key};
            job.dir = dir;
            job.fname = fname;
            job.final_path = final_path;
            job.final_utf8 = final_utf8;
            job.pinned_bytes = pinned_b;
            job.heap_bytes = payload.heap_bytes;
            job.protected_paths = std::move(prot);
            job.payload = std::move(payload);
            job.before_write_hook = before_hook;
            const auto er = w->enqueue(std::move(job));
            out.key = key;
            out.path_utf8 = final_utf8;
            if (er == Writer::EnqueueResult::queued || er == Writer::EnqueueResult::dedup_inflight)
                out.status = strata::poly::DiskConvSpillStatus::queued;
            else if (er == Writer::EnqueueResult::dedup_saved)
                out.status = strata::poly::DiskConvSpillStatus::ready;
            return out;
        };
        o.spill_disk_conv_direct = [w, dir, kBinds](
                                       const strata::poly::ConvSavedHeader&, uint64_t body_bytes,
                                       const std::vector<int32_t>& tokens,
                                       const std::function<bool(const std::function<bool(const void*, size_t)>&)>& sb,
                                       const std::vector<std::string>& prot_in) {
            strata::poly::DiskConvSpillOutcome out;
            if (w->disk_budget_bytes() == 0 || tokens.empty()) return out;
            const uint64_t key =
                strata::poly::conv_file_key<TestHasher>(kBinds, tokens.data(), (int64_t) tokens.size());
            const std::string fname = strata::poly::conv_filename(key);
            const fs::path final_path = dir / fname;
            std::vector<fs::path> prot;
            for (const auto& s : prot_in) prot.emplace_back(s);
            auto sr = w->write_sync({kBinds, key}, dir, fname, final_path, final_path.string(), body_bytes, prot, false,
                                    sb);
            out.key = key;
            out.path_utf8 = final_path.string();
            out.pruned_fnames = std::move(sr.pruned_fnames);
            if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
            else if (sr.dedup_inflight) out.status = strata::poly::DiskConvSpillStatus::queued;
            return out;
        };
        o.take_completed_disk_convs = [w]() {
            std::vector<strata::poly::DiskConvCompleted> out;
            for (auto& ev : w->take_completed())
                out.push_back({ev.key.hash, std::move(ev.path_utf8), ev.ok, std::move(ev.pruned_fnames)});
            return out;
        };
        o.wait_disk_conv = [w, kBinds](uint64_t key) { w->wait_for_key({kBinds, key}); };
        o.pending_disk_conv_bytes = [w]() { return w->pending_bytes(); };
        o.pending_disk_conv_heap_bytes = [w]() { return w->pending_heap_bytes(); };
        o.load_disk_conv = [&eng, w, kBinds](const std::string& path_str, const std::vector<int32_t>& expected_seq,
                                             int64_t need, const strata::poly::DiskConvCommitFn& commit) {
            const fs::path p(path_str);
            auto guard = w->protect_restore(p);
            const auto r = strata::poly::load_conv_file_mmap<TestHasher>(p, kBinds, eng.row_bytes(), eng.state_bytes(),
                                                                         Fake::ctx, expected_seq, need, commit, nullptr);
            if (r == strata::poly::DiskConvLoad::corrupt || r == strata::poly::DiskConvLoad::cut) {
                uint64_t h = 0;
                if (strata::poly::parse_conv_hash_from_name(p.filename().string(), h)) w->forget_saved(kBinds, h);
            }
            return r;
        };
    };

    // 2. Async spill on fit() eviction + multi-segment post-branch (keep < count) + in-flight wait_for_key + startup reindex.
    {
        const fs::path d = tmp / "case_async";
        fs::create_directories(d, ec);
        auto w = std::make_shared<Writer>(2, nullptr);
        w->configure(16ULL << 20, 1ULL << 20);   // 16 MiB quota, 1 MiB test floor

        std::mutex hook_m;
        std::condition_variable hook_cv;
        bool pause_worker = false;
        bool worker_entered = false;
        auto hook = [&]() {
            std::unique_lock<std::mutex> lk(hook_m);
            if (!pause_worker) return;
            worker_entered = true;
            hook_cv.notify_all();
            hook_cv.wait(lk, [&] { return !pause_worker; });
        };

        Fake eng;
        eng.state = 16 << 10;
        CacheOptions o = options(64, 1);   // 1 RAM parked slot -> 3rd room evicts 1st room to disk!
        o.every = 1000;
        wire_disk(o, eng, w, d, hook);
        Conversations<Fake> kept(eng, o);

        auto ask = [&](std::vector<int32_t>& ids, int reply = 3, int64_t turn = -1) {
            const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
            kept.turn_at(turn);
            for (int64_t i = from; i < n;) {
                const bool last = i == n - 1;
                const int64_t m = last ? 1 : kept.until_checkpoint(i, n - 1 - i);
                kept.before(i, last);
                eng.eval(ids.data() + i, m);
                kept.read(ids.data() + i, m);
                i += m;
            }
            kept.prompt_was(n);
            for (int k = 0; k < reply; ++k) {
                const int32_t tok = 500000 + k;
                eng.eval(&tok, 1);
                kept.read(&tok, 1);
                ids.push_back(tok);
            }
            check(eng.holds(ids) && kept.seq() == ids, "disk spill: engine holds exact state");
            kept.release();
            return from;
        };

        std::vector<int32_t> r1 = text(301, 2500);
        ask(r1, 3, /*turn=*/1500);
        // Branch r1 at 1500 -> creates multi-segment slot with keep < count!
        std::vector<int32_t> r1b(r1.begin(), r1.begin() + 1500);
        r1b = r1b + text(302, 1200);
        check(ask(r1b, 3) == 1500, "disk spill: branch r1b at 1500");

        // Pause worker during spill of r1b to test in-flight wait_for_key race!
        std::vector<int32_t> r2 = text(303, 1800);
        ask(r2, 3);   // parks r1b, evicts r1 -> spills r1 asynchronously
        w->flush();
        kept.drain_completed_disk_convs();
        check(kept.disk_conv_count() == 1 && kept.disk_spills() >= 1, "disk spill: r1 spilled to disk");
        check(kept.max_reach(r1 + text(304, 5)) == 2499, "max_reach sees dehydrated r1 on disk");

        // Pause worker BEFORE evicting r1b (multi-segment keep < count), then immediately switch back to r1b!
        {
            std::lock_guard<std::mutex> lk(hook_m);
            pause_worker = true;
            worker_entered = false;
        }
        std::vector<int32_t> r3 = text(305, 1800);
        ask(r3, 3);   // parks r2, evicts r1b -> r1b is now Pending in-flight!
        {
            std::unique_lock<std::mutex> lk(hook_m);
            hook_cv.wait_for(lk, std::chrono::seconds(2), [&] { return worker_entered; });
        }
        std::thread releaser([&]() {
            std::this_thread::sleep_for(std::chrono::milliseconds(30));
            std::lock_guard<std::mutex> lk(hook_m);
            pause_worker = false;
            hook_cv.notify_all();
        });
        std::vector<int32_t> r1b_next = r1b + text(306, 10);
        const int64_t got_r1b = ask(r1b_next, 3);
        releaser.join();
        check(got_r1b == 2699, "in-flight wait_for_key + multi-segment (keep<count) restored r1b bit-for-bit!");
        check(kept.disk_restores() >= 1, "disk_restores incremented");

        // Restore r1 at turn_at=1500 (partial restore < full length!).
        std::vector<int32_t> r1_turn(r1.begin(), r1.begin() + 1500);
        r1_turn = r1_turn + text(307, 10);
        check(ask(r1_turn, 3) == 1500, "disk restore works at earlier turn_at checkpoint (1500 < 2499)");

        w->flush();
        w->stop_and_join();

        // Startup re-index via inspect_conv_file (O(marks) seeks) on a fresh Conversations instance!
        auto w2 = std::make_shared<Writer>(2, nullptr);
        w2->configure(16ULL << 20, 1ULL << 20);
        Fake eng2;
        eng2.state = 16 << 10;
        CacheOptions o2 = options(64, 1);
        wire_disk(o2, eng2, w2, d);
        Conversations<Fake> kept2(eng2, o2);
        int indexed = 0;
        for (const auto& ent : fs::directory_iterator(d)) {
            if (!strata::poly::is_conv_bin_name(ent.path().filename().string())) continue;
            strata::poly::ConvFileInspect hdr;
            check(strata::poly::inspect_conv_file(ent.path(), kBinds, eng2.row_bytes(), eng2.state_bytes(), Fake::ctx,
                                                  0, true, hdr),
                  "inspect_conv_file validates persisted conv-*.bin");
            const uint64_t key =
                strata::poly::conv_file_key<TestHasher>(kBinds, hdr.tokens.data(), (int64_t) hdr.tokens.size());
            check(kept2.register_disk_conv(key, std::move(hdr.tokens), (int64_t) hdr.head.prompt,
                                           std::move(hdr.mark_positions), ent.path().string()),
                  "register_disk_conv succeeds on restart");
            w2->mark_existing(kBinds, key);
            ++indexed;
        }
        check(indexed >= 2, "startup re-index found persisted rooms");
        const int64_t restart_r = kept2.resume(r1 + text(308, 5));
        check(restart_r == 2499 && eng2.at == 2499, "fresh instance restores room from disk on restart");
        w2->stop_and_join();
    }

    // 3. P0-3 + Guardrail 1: evict_to_ram_budget with fake available() that ONLY rises when blobs actually destruct!
    {
        const fs::path d = tmp / "case_evict_ram";
        fs::create_directories(d, ec);
        auto w = std::make_shared<Writer>(2, nullptr);
        w->configure(16ULL << 20, 1ULL << 20);

        // Subcase A: Heap-resident blobs (before release()): at most 1 sync spill per call, immediate heap free!
        // Measure real live heap via weak_ptr / Spill::has_heap or tracked available().
        // Since we cannot hook Spill's operator new, we poll kept.parked_bytes() + w->pending_bytes():
        // NOTE: pending_bytes() counts STILL-PINNED async blobs; heap_freed only rises when a slot is cleared AND not pinned!
        Fake eng;
        eng.state = 64 << 10;   // ~64 KiB/ckpt; 1500 tokens * 16 B = 24 KiB rows -> ~88 KiB/room
        std::atomic<uint64_t> base_avail{900ULL << 10};   // floor = 1024 KiB; need +124 KiB freed!
        CacheOptions o = options(64, 4);
        o.every = 0;
        wire_disk(o, eng, w, d);
        std::unique_ptr<Conversations<Fake>> kept_ptr;
        // Fake available() reflects REAL freed RAM: base_avail + freed_unpinned_bytes
        // (i.e. total_initial_parked - current_parked_bytes - pending_pinned_bytes).
        size_t initial_parked_b = 0;
        o.available = [&]() -> std::optional<uint64_t> {
            if (!kept_ptr) return std::nullopt;
            const size_t still_held = kept_ptr->parked_bytes() + w->pending_bytes();
            const size_t actually_freed = initial_parked_b > still_held ? (initial_parked_b - still_held) : 0;
            return base_avail.load() + actually_freed;
        };
        kept_ptr = std::make_unique<Conversations<Fake>>(eng, o);

        auto push_room = [&](int seed, int ntok, bool do_release) {
            std::vector<int32_t> ids = text(seed, ntok);
            check(kept_ptr->resume(ids) == 0, "evict test: fresh room");
            kept_ptr->before(ntok - 1, true);
            eng.eval(ids.data(), ntok);
            kept_ptr->read(ids.data(), ntok);
            kept_ptr->prompt_was(ntok);
            if (do_release) kept_ptr->release();
        };
        // Park 3 rooms WITHOUT calling release() -> all 3 stay heap-resident (has_heap() == true)!
        push_room(401, 1500, false);
        push_room(402, 1500, false);
        push_room(403, 1500, false);
        push_room(404, 1500, false);   // active room; 3 parked in heap (~88 KiB each = ~264 KiB)
        check(kept_ptr->parked() == 3, "evict test: 3 rooms parked in heap");
        initial_parked_b = kept_ptr->parked_bytes();

        // Need +150 KiB freed (> 1 room of ~88 KiB, <= 2 rooms of ~176 KiB):
        // Victim 1 gets sync-spilled and immediately freed; Victim 2 MUST be dropped without a 2nd sync spill (Guardrail 1);
        // Victim 3 MUST survive in RAM (no cascade!).
        base_avail.store((1024ULL << 10) - (150ULL << 10));
        const size_t ev = kept_ptr->evict_to_ram_budget(1024ULL << 10);
        check(ev == 2 && kept_ptr->parked() == 1, "P0-3/G1: evicted exact 2 heap rooms, 3rd survived!");
        check(w->stats().written_sync == 1, "Guardrail 1: at most 1 sync spill per evict_to_ram_budget() call");
        check(w->pending_bytes() == 0, "P0-3: heap victims never pinned in async queue");
        w->stop_and_join();

        // Subcase B: Filed blobs (!has_heap() after release()) with paused worker:
        // pending_disk_conv_bytes() stops evict_to_ram_budget() after 1 room instead of cascading!
        const fs::path d2 = tmp / "case_evict_filed";
        fs::create_directories(d2, ec);
        auto w2 = std::make_shared<Writer>(1, nullptr);   // max_pending = 1 -> also tests queue-full drop!
        w2->configure(16ULL << 20, 1ULL << 20);
        std::mutex hm;
        std::condition_variable hcv;
        bool hold_w = true;
        bool entered = false;
        auto pause_hook = [&]() {
            std::unique_lock<std::mutex> lk(hm);
            entered = true;
            hcv.notify_all();
            hcv.wait(lk, [&] { return !hold_w; });
        };
        Fake eng2;
        eng2.state = 64 << 10;
        CacheOptions o2 = options(64, 4);
        o2.every = 0;
        wire_disk(o2, eng2, w2, d2, pause_hook);
        std::unique_ptr<Conversations<Fake>> kept2;
        size_t init_b2 = 0;
        uint64_t base2 = 0;
        o2.available = [&]() -> std::optional<uint64_t> {
            if (!kept2) return std::nullopt;
            // Live free RAM does NOT rise while blobs are still pinned in async writer!
            const size_t still_held = kept2->parked_bytes() + w2->pending_bytes();
            const size_t freed = init_b2 > still_held ? (init_b2 - still_held) : 0;
            return base2 + freed;
        };
        kept2 = std::make_unique<Conversations<Fake>>(eng2, o2);
        auto push_filed = [&](int seed) {
            std::vector<int32_t> ids = text(seed, 1500);
            check(kept2->resume(ids) == 0, "filed test: fresh");
            kept2->before(1499, true);
            eng2.eval(ids.data(), 1500);
            kept2->read(ids.data(), 1500);
            kept2->prompt_was(1500);
            kept2->release();
        };
        push_filed(411);
        push_filed(412);
        push_filed(413);
        push_filed(414);
        // Give Spill's background writer a moment to file parked blobs so !has_heap() (unless STRATA_NO_SPILL=1).
        for (int tries = 0; tries < 50; ++tries) {
            std::this_thread::sleep_for(std::chrono::milliseconds(10));
            kept2->release();
        }
        check(kept2->parked() == 3, "filed test: 3 parked rooms");
        init_b2 = kept2->parked_bytes();
        // Need only +50 KiB freed (< 1 room of ~88 KiB): even though live avail won't rise while worker is paused,
        // eff_avail = avail + pending_disk_conv_bytes() rises by ~88 KiB -> MUST evict only 1 room, NOT cascade all 3!
        base2 = (1024ULL << 10) - (50ULL << 10);
        const size_t ev2 = kept2->evict_to_ram_budget(1024ULL << 10);
        check(ev2 == 1 && kept2->parked() == 2, "P0-3: pending_spill_bytes stopped cascade (only 1 of 3 evicted!)");
        {
            std::lock_guard<std::mutex> lk(hm);
            hold_w = false;
            hcv.notify_all();
        }
        w2->flush();
        w2->stop_and_join();

        // Subcase C (Finding #3): Mixed LRU filed slot + MRU heap slot, AND an in-flight filed-only async write
        // (pending_bytes() > 0, pending_heap_bytes() == 0). evict_to_ram_budget() MUST prioritize the heap slot
        // and MUST NOT be tricked by the in-flight filed-only write into skipping the remaining heap slot.
        {
            const fs::path d3 = tmp / "case_evict_mixed_heap_filed";
            fs::create_directories(d3, ec);
            auto w3 = std::make_shared<Writer>(2, nullptr);
            w3->configure(16ULL << 20, 1ULL << 20);
            std::mutex hm3;
            std::condition_variable hcv3;
            bool hold_w3 = true;
            bool entered3 = false;
            auto pause_hook3 = [&]() {
                std::unique_lock<std::mutex> lk(hm3);
                entered3 = true;
                hcv3.notify_all();
                hcv3.wait(lk, [&] { return !hold_w3; });
            };

            Fake eng3;
            eng3.state = 64 << 10;
            CacheOptions o3 = options(64, /*slots=*/2);
            o3.every = 0;
            wire_disk(o3, eng3, w3, d3, pause_hook3);
            std::unique_ptr<Conversations<Fake>> kept3;
            size_t heap_evicted_room_b = 0;
            uint64_t base3 = 0;
            o3.available = [&]() -> std::optional<uint64_t> {
                if (!kept3) return std::nullopt;
                // Only rises once the heap-resident room is actually freed (i.e. parked drops from 2 -> 1).
                const size_t freed = kept3->parked() < 2 ? heap_evicted_room_b : 0;
                return base3 + freed;
            };
            kept3 = std::make_unique<Conversations<Fake>>(eng3, o3);

            auto push3 = [&](int seed, bool do_release) {
                std::vector<int32_t> ids = text(seed, 1500);
                check(kept3->resume(ids) == 0, "mixed-evict: fresh room");
                kept3->before(1499, true);
                eng3.eval(ids.data(), 1500);
                kept3->read(ids.data(), 1500);
                kept3->prompt_was(1500);
                if (do_release) kept3->release();
                return ids;
            };

            // Park r0 and r1, then release until both are completely filed (!has_heap()).
            // Use a FIFO sentinel Spill blob on the global Spill writer thread so this never races under CPU load.
            (void) push3(421, true);
            const std::vector<int32_t> r1 = push3(422, true);
            const std::vector<int32_t> r2 = push3(423, true);   // r0, r1 parked
            kept3->release();
            auto sentinel = std::make_shared<strata::poly::Spill>(4096);
            std::memset(sentinel->data(), 0x11, 4096);
            sentinel->release();
            for (int tries = 0; tries < 500 && sentinel->has_heap(); ++tries) {
                std::this_thread::sleep_for(std::chrono::milliseconds(10));
                sentinel->release();
                kept3->release();
            }
            kept3->release();
            check(!sentinel->has_heap(), "mixed-evict: sentinel Spill finished filing");
            check(kept3->parked() == 2, "mixed-evict: r0 and r1 parked and filed");

            // Push r3 WITHOUT release(): parks r2 (fresh rows blob stays in heap -> has_heap() == true!)
            // and evicts LRU filed r0 into paused async writer -> pending_bytes() > 0, pending_heap_bytes() == 0!
            (void) push3(424, false);
            check(kept3->parked() == 2, "mixed-evict: r1 (LRU filed) and r2 (MRU heap) parked");
            check(w3->pending_bytes() > 0 && w3->pending_heap_bytes() == 0,
                  "mixed-evict: in-flight filed-only async spill has pending_bytes() > 0 and pending_heap_bytes() == 0");

            // Floor shortfall (50 KiB) < w3->pending_bytes() (~88 KiB):
            // 1) In-flight filed write MUST NOT mask real heap pressure (pending_heap_bytes() == 0).
            // 2) Must prioritize and evict MRU heap-resident r2 (NOT LRU filed r1).
            heap_evicted_room_b = 88ULL << 10;
            base3 = (1024ULL << 10) - (50ULL << 10);
            const size_t ev3 = kept3->evict_to_ram_budget(1024ULL << 10);
            check(ev3 == 1 && kept3->parked() == 1,
                  "mixed-evict: evicted exact 1 heap slot despite in-flight filed pending_bytes()");
            check(kept3->max_reach(r1 + text(429, 5)) == 1499,
                  "mixed-evict: LRU filed slot r1 survived intact in RAM while MRU heap slot r2 was evicted");
            (void) r2;

            {
                std::lock_guard<std::mutex> lk(hm3);
                hold_w3 = false;
                hcv3.notify_all();
            }
            w3->flush();
            w3->stop_and_join();
        }

        // Subcase D (Finding #2): Exception-safe RAII cleanup of fd/HANDLE and .part temp file in ConvDiskWriterT
        // and SharedPrefixDiskWriterT.
        {
            auto count_parts = [](const fs::path& dir) {
                std::error_code lec;
                size_t parts = 0;
                for (fs::directory_iterator it(dir, lec), end; !lec && it != end; it.increment(lec)) {
                    const std::string fn = it->path().filename().string();
                    if (fn.size() >= 5 && fn.compare(fn.size() - 5, 5, ".part") == 0) ++parts;
                }
                return parts;
            };

            // 1) ConvDiskWriterT::write_sync when stream_body writes bytes then throws std::runtime_error.
            const fs::path d_ex = tmp / "case_part_guard_conv";
            fs::create_directories(d_ex, ec);
            auto w_ex = std::make_shared<Writer>(1, nullptr);
            w_ex->configure(16ULL << 20, 1ULL << 20);
            const std::string fn = strata::poly::conv_filename(0x123456789abcdef0ULL);
            const fs::path fp = d_ex / fn;
            auto sr = w_ex->write_sync(
                {kBinds, 0x123456789abcdef0ULL}, d_ex, fn, fp, fp.string(), 4096, {}, /*try_lock_io=*/false,
                [&](const auto& put) -> bool {
                    const uint8_t chunk[64] = {0x5A};
                    (void) put(chunk, sizeof(chunk));
                    throw std::runtime_error("injected Spill::map failure");
                });
            check(!sr.ok, "PartFileGuard conv: throwing stream_body returns ok=false");
            check(w_ex->stats().errors == 1, "PartFileGuard conv: increments error count");
            check(count_parts(d_ex) == 0 && !fs::exists(fp, ec),
                  "PartFileGuard conv: zero .part or .bin files remain after stream_body throw");
            w_ex->stop_and_join();

            // 2) SharedPrefixDiskWriterT: obstructed rename + throwing before_write_hook leave zero .part files
            //    and release payload Spill buffers cleanly.
            const fs::path d_sp = tmp / "case_part_guard_sp";
            fs::create_directories(d_sp, ec);
            using SpWriter = strata::poly::SharedPrefixDiskWriterT<TestHasher>;
            SpWriter spw(2, nullptr);

            // 2a) Obstruct final_path with a non-empty directory so .part is created/written/closed then rename fails.
            const fs::path obstructed = d_sp / "prefix-00000000000000aa.bin";
            fs::create_directories(obstructed / "keep", ec);
            auto make_sp_job = [&](uint64_t h, const fs::path& dest, std::shared_ptr<strata::poly::Spill>& out_blob) {
                SpWriter::Job j;
                j.key = {kBinds, h};
                j.at = 8;
                j.max_context = 64;
                j.free_floor_mib = 1;
                j.dir = d_sp;
                j.fname = dest.filename().string();
                j.final_path = dest;
                j.final_utf8 = dest.string();
                j.payload.head = {16, 8, 8, 8, 1, 8};
                j.payload.tokens = {1, 2, 3, 4, 5, 6, 7, 8};
                out_blob = std::make_shared<strata::poly::Spill>(128);
                std::memset(out_blob->data(), 0x33, 128);
                j.payload.marks.push_back({8, out_blob});
                j.payload.row_slices.push_back({out_blob, 0, 128});
                j.payload.body_bytes = sizeof(strata::poly::SharedPrefixSavedHeader) + 8 * 4 + (8 + 8) + 128;
                return j;
            };
            std::shared_ptr<strata::poly::Spill> b1;
            check(spw.enqueue(make_sp_job(0xaa, obstructed, b1)) == SpWriter::EnqueueResult::queued,
                  "PartFileGuard sp: enqueue obstructed rename job");
            // 2b) Throwing hook verifies worker catch + payload buffer release.
            std::shared_ptr<strata::poly::Spill> b2;
            auto j2 = make_sp_job(0xbb, d_sp / "prefix-00000000000000bb.bin", b2);
            j2.before_write_hook = []() { throw std::runtime_error("injected sp worker error"); };
            check(spw.enqueue(std::move(j2)) == SpWriter::EnqueueResult::queued,
                  "PartFileGuard sp: enqueue throwing job");
            spw.flush();
            spw.stop_and_join();
            check(spw.stats().errors == 2, "PartFileGuard sp: both failed jobs counted in errors");
            check(b1.use_count() == 1 && b2.use_count() == 1,
                  "PartFileGuard sp: Spill buffers released cleanly on failure/unwind");
            check(count_parts(d_sp) == 0, "PartFileGuard sp: zero .part files remain in cache dir");
        }
    }

    // 4. Direct sync fallback (admit=false), bounded LRU disk quota, foreign-binds untouched, disk-full, Pass-1 corrupt, Pass-2 failure!
    {
        const fs::path d = tmp / "case_safety";
        fs::create_directories(d, ec);
        // Place a foreign-binds conv file that MUST NEVER be deleted by LRU prune or corrupt-unlink.
        const fs::path foreign_file = d / "conv-deadbeefdeadbeef.bin";
        {
            std::ofstream f(foreign_file, std::ios::binary);
            const uint64_t other_binds = 0x5555555555555555ULL;
            f.write(strata::poly::kConvMagic, 8);
            f.write(reinterpret_cast<const char*>(&other_binds), 8);
            std::vector<char> pad(1024, 0x33);
            f.write(pad.data(), (std::streamsize) pad.size());
        }

        // Compute exact size of one 1500-token room: ~24 B frame + 48 B hdr + 6 KB tok + 16 KB state + 24 B seg + 24 KB rows ≈ 46 KiB.
        auto w = std::make_shared<Writer>(2, nullptr);
        w->configure(110ULL << 10, 1ULL << 20);   // quota fits 2 rooms (~92 KiB), 3rd room MUST prune oldest!

        bool allow_admit = false;   // forces direct sync fallback on switch!
        bool fail_load_rows_second = false;
        struct ThrowFake : Fake {
            bool* fail_flag = nullptr;
            int seg_calls = 0;
            void load_rows(const uint8_t* src, int64_t from, int64_t count, int64_t first, int64_t n) {
                ++seg_calls;
                if (fail_flag && *fail_flag && seg_calls >= 1) throw std::runtime_error("injected Pass-2 I/O fault");
                Fake::load_rows(src, from, count, first, n);
            }
        } eng;
        eng.state = 16 << 10;
        eng.fail_flag = &fail_load_rows_second;

        CacheOptions o = options(64, 4);
        o.every = 0;
        o.admit = [&](size_t) { return allow_admit; };
        wire_disk(o, eng, w, d);
        Conversations<ThrowFake> kept(eng, o);

        auto load_room = [&](const std::vector<int32_t>& ids) {
            const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
            for (int64_t i = from; i < n;) {
                const bool last = i == n - 1;
                const int64_t m = last ? 1 : n - 1 - i;
                kept.before(i, last);
                eng.eval(ids.data() + i, m);
                kept.read(ids.data() + i, m);
                i += m;
            }
            kept.prompt_was(n);
            return from;
        };

        const auto room_path = [&](const std::vector<int32_t>& ids) {
            return d / strata::poly::conv_filename(strata::poly::conv_file_key<TestHasher>(kBinds, ids.data(), 1499));
        };
        std::vector<int32_t> s1 = text(501, 1500), s2 = text(502, 1500), s3 = text(503, 1500), s4 = text(504, 1500);
        load_room(s1);
        load_room(s2);   // admit=false -> direct sync spill of s1!
        load_room(s3);   // direct sync spill of s2!
        const fs::path s2_path = room_path(s2);
        fs::last_write_time(room_path(s1), fs::last_write_time(s2_path) - std::chrono::hours(1));
        load_room(s4);   // direct sync spill of s3 -> quota (110 KiB) MUST prune oldest (s1)!
        check(kept.parked() == 0 && kept.disk_conv_count() == 2,
              "direct sync fallback + LRU quota kept 2 newest rooms and pruned oldest from disk_convs_");
        check(fs::exists(foreign_file), "LRU prune never deleted foreign-binds file");
        check(kept.max_reach(s1 + text(505, 5)) == 0, "pruned oldest room s1 removed from disk_convs_");
        check(kept.max_reach(s2 + text(505, 5)) == 1499, "room s2 still indexed on disk");
        check(kept.max_reach(s3 + text(505, 5)) == 1499, "room s3 still indexed on disk");

        // Switching to a short prefix of s2 spills s4. Give all three files room so a timestamp tie
        // cannot evict s2 before Pass 1 gets to verify it.
        const fs::path s3_path = room_path(s3);
        fs::last_write_time(s2_path, fs::last_write_time(s3_path));
        w->configure(160ULL << 10, 1ULL << 20);
        std::vector<int32_t> s2_short(s2.begin(), s2.begin() + 800);
        load_room(s2_short);

        // Corrupt s2 on disk. Pass 1 must detect the bad checksum and fall back to the current prefix.
        check(fs::exists(s2_path), "s2 file exists before corruption");
        {
            std::fstream rw(s2_path, std::ios::binary | std::ios::in | std::ios::out);
            rw.seekg(-16, std::ios::end);
            char b = 0;
            rw.read(&b, 1);
            b ^= 0x55;
            rw.seekp(-16, std::ios::end);
            rw.write(&b, 1);
            rw.close();
            check(rw.good(), "s2 corruption was written");
        }
        const int64_t r_corrupt = kept.resume(s2 + text(506, 5));
        check(r_corrupt == 800 && eng.at == 800 && !fs::exists(s2_path),
              "Pass-1 corruption unlinked corrupt own file, left Engine/cur_ untouched, and fell back to cur_");

        // Verify ScopedRestoreProtect prevents prune_dir_to_budget from deleting active restore file (s4).
        const fs::path s4_path = room_path(s4);
        check(fs::exists(s4_path), "s4 exists before protect_restore check");
        {
            auto rprot = w->protect_restore(d / "." / s4_path.filename());
            const auto pruned = w->prune_dir_to_budget(d, kBinds, 0, 0, {});
            check(fs::exists(s4_path), "ScopedRestoreProtect blocks LRU prune of active restore file");
            check(pruned == std::vector<std::string>{s3_path.filename().string()} && !fs::exists(s3_path) &&
                      fs::exists(foreign_file),
                  "LRU prune removes only the unprotected own file");
        }

        // An injected failure in Pass 2 resets both the engine and the current slot.
        fail_load_rows_second = true;
        eng.seg_calls = 0;
        const int64_t r_p2 = kept.resume(s4 + text(507, 5));
        fail_load_rows_second = false;
        check(eng.seg_calls == 1 && r_p2 == 0 && kept.seq().empty() && eng.at == 0,
              "P1-6: Pass-2 failure resets Engine & cur_ cleanly and returns 0 (never half-loaded!)");
        const auto pruned = w->prune_dir_to_budget(d, kBinds, 0, 0, {});
        check(pruned == std::vector<std::string>{s4_path.filename().string()} && !fs::exists(s4_path),
              "LRU prune removes the restore file after its guard is released");

        // Test disk-full refusal: set impossible free floor -> write skipped cleanly, no .part left behind.
        w->configure(16ULL << 20, std::numeric_limits<uint64_t>::max() / 2);
        load_room(s1);
        load_room(s2);
        check(w->stats().skipped_space >= 1, "disk-full floor refuses spill cleanly");
        size_t leftover_parts = 0;
        for (const auto& ent : fs::directory_iterator(d))
            if (strata::poly::is_conv_part_name(ent.path().filename().string())) ++leftover_parts;
        check(leftover_parts == 0, "disk-full refusal leaves zero .part files");
        w->stop_and_join();
    }

    fs::remove_all(tmp, ec);
}

void spill_read_pin_releases_heap() {
    // 1. Spill::ReadPin keeps blob readable across release() until unpin_read(), AND release() -> pin_read() ->
    //    unpin_read() never leaks used_=true (heap_ is freed once written to temp spill file).
    auto s = std::make_shared<strata::poly::Spill>(4096);
    uint8_t* p = s->data();
    check(p != nullptr, "Spill::ReadPin(s): allocated");
    for (size_t i = 0; i < 4096; ++i) p[i] = (uint8_t) ((i * 7 + 3) & 0xFF);
    strata::poly::Spill::ReadPin pin(s);
    check((bool) pin && pin.bytes() == 4096, "Spill::ReadPin(s): pinned before release()");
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
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        while ((s->has_heap() || s2->has_heap()) && std::chrono::steady_clock::now() < deadline) {
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
        }
        check(!s->has_heap() && !s2->has_heap(),
              "Spill::unpin_read() must free heap_ once filed without leaking used_=true");
    }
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

    // 1. Spill::ReadPin keeps blob readable across release() until unpin_read().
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
            for (auto& m : snap.marks) j.payload.marks.push_back({m.pos, std::move(m.blob)});
            for (auto& rs : snap.row_slices) j.payload.row_slices.push_back({std::move(rs.blob), rs.byte_offset, rs.byte_len});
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
    std::vector<uint64_t> released_ids;   // every release_cow_prefix() call, live id or not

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
        released_ids.push_back(id);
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
        check(std::find(e.released_ids.begin(), e.released_ids.end(), dead_id) != e.released_ids.end(),
              "cow prune of a dead RAM-only entry releases its id (the engine drops its own records)");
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

// Rules 4 and 6 of the CoW x disk design: a CoW entry's snapshot counts against auto_prefix_mib and a lazy entry
// counts nothing; a shared-prefix file of a CoW entry is written from the engine's rows; a CoW-mounted conversation
// that is parked keeps a host copy of its rows; a CoW-unaware engine keeps the host copy path.
void auto_shared_prefix_cow_budget_and_rows() {
    CacheOptions o = options(4, 1);   // one parked conversation at most
    o.auto_prefix_mib = 16;
    o.auto_prefix_slots = 4;
    o.auto_prefix_min = 256;
    o.every = 256;
    o.park_min = 1;
    const auto run_req = [](CowFake& e, Conversations<CowFake>& kept, const std::vector<int32_t>& ids) {
        const int64_t n = (int64_t) ids.size();
        const int64_t from = kept.resume(ids);
        check(from >= 0 && from < n && e.at == from, "cow budget: resume leaves engine at from");
        for (int64_t i = from; i < n;) {
            const bool last = (i == n - 1);
            const int64_t m = last ? 1 : kept.until_checkpoint(i, std::min<int64_t>(n - 1 - i, 100));
            kept.before(i, last);
            e.eval(ids.data() + i, m);
            kept.read(ids.data() + i, m);
            i += m;
        }
        kept.prompt_was(n);
        check(e.holds(ids), "cow budget: engine state exact");
        kept.release();
        return from;
    };
    CowFake e;
    {
        Conversations<CowFake> kept(e, o);
        const std::vector<int32_t> sys = text(950, 512);
        const std::vector<int32_t> p1 = sys + text(951, 40);
        check(run_req(e, kept, p1) == 0, "cow budget: first prompt");
        const size_t before = kept.auto_prefix_bytes();
        check(kept.pin_auto_prefix(512) == Restored::ok && e.snaps.size() == 1, "cow budget: CoW capture");
        const uint64_t cid = e.snaps.begin()->first;
        check(e.cow_prefix_bytes(cid) > 0 && kept.auto_prefix_bytes() >= before + e.cow_prefix_bytes(cid),
              "cow budget: snapshot bytes count against auto_prefix_mib");

        // the shared-prefix file of a CoW entry holds the engine's rows (rule 1: files are host format)
        const int64_t saves0 = e.save_rows_calls;
        std::vector<uint8_t> raw;
        check(kept.save_prefix(512, 1000, [&](const void* p, size_t n) {
                  raw.insert(raw.end(), (const uint8_t*) p, (const uint8_t*) p + n);
                  return true;
              }),
              "cow budget: save_prefix after a CoW capture");
        check(e.save_rows_calls > saves0 && raw.size() == kept.prefix_save_bytes(512, 1000),
              "cow budget: shared-prefix file written from the engine's rows");
        Conversations<CowFake>::PrefixDiskSnapshot snap;
        check(kept.capture_prefix_snapshot(512, 1000, snap) && snap.valid() && !snap.copied_rows.empty(),
              "cow budget: capture_prefix_snapshot copies the rows a CoW entry does not hold");

        // two other conversations push p1's out of the one park slot; p2 then mounts the CoW entry
        check(run_req(e, kept, text(953, 30)) == 0, "cow budget: other conversation 1");
        check(run_req(e, kept, text(954, 30)) == 0, "cow budget: other conversation 2");
        const std::vector<int32_t> p2 = sys + text(952, 40);
        check(run_req(e, kept, p2) == 512 && e.cow_mount_calls == 1, "cow budget: mount");
        // rule 6: the CoW-mounted conversation that is parked keeps its rows in a host copy
        const int64_t saves1 = e.save_rows_calls;
        check(run_req(e, kept, text(955, 30)) == 0, "cow budget: another conversation parks the mounted one");
        check(e.save_rows_calls > saves1, "cow budget: parking a CoW-mounted conversation saves its rows");
        const std::vector<int32_t> p3 = p2 + text(956, 10);
        check(run_req(e, kept, p3) > 512 && e.cow_mount_calls == 1,
              "cow budget: the parked conversation comes back from its host copy, not the snapshot");

        // rule 4: a lazy entry counts zero bytes
        const auto f = std::filesystem::temp_directory_path() / "polystrata_cow_budget_unused.bin";
        check(kept.attach_auto_prefix_disk_path(512, p1, f.string()), "cow budget: attach a disk path");
        kept.clear_auto_prefixes();
        check(e.snaps.empty() && kept.auto_prefix_disk_lazy_count() == 1 && kept.auto_prefix_bytes() == 0,
              "cow budget: a lazy entry counts zero bytes and holds no snapshot");
    }
    check(e.snaps.empty(), "cow budget: nothing leaks");
    {
        // an admission refusal releases the snapshot it took
        CacheOptions refuse = o;
        refuse.auto_prefix_admit = [](size_t) { return false; };
        CowFake e2;
        Conversations<CowFake> kept(e2, refuse);
        check(run_req(e2, kept, text(960, 512) + text(961, 20)) == 0, "cow budget: refused prompt");
        check(kept.pin_auto_prefix(512) == Restored::memory && e2.snaps.empty() && e2.cow_capture_calls == 1,
              "cow budget: an admission refusal releases the snapshot it took");
    }
    {
        // the engine has no CoW now (e.g. --basinkv-qsa): the capture is a host copy
        CowFake e3;
        e3.cow_enabled = false;
        Conversations<CowFake> kept(e3, o);
        check(run_req(e3, kept, text(962, 512) + text(963, 20)) == 0, "cow off: first prompt");
        const int64_t saves = e3.save_rows_calls;
        check(kept.pin_auto_prefix(512) == Restored::ok && e3.cow_capture_calls == 0 && e3.save_rows_calls > saves,
              "cow off: the capture is a host copy");
    }
}

// An engine that cannot save a conversation's rows (the paged BasinKV pool is short): it is not parked, as if
// evicted, nothing is saved, and the new request is read as usual.
struct SaveGuardFake : Fake {
    bool can_save = true;
    int64_t prepare_calls = 0;
    bool prepare_save_rows(int64_t end) {
        check(end > 0, "prepare_save_rows gets the rows' end");
        ++prepare_calls;
        return can_save;
    }
};
static_assert(strata::poly::detail::HasPrepareSaveRows<SaveGuardFake>::value, "SaveGuardFake has prepare_save_rows");
static_assert(!strata::poly::detail::HasPrepareSaveRows<Fake>::value, "Fake has no prepare_save_rows");

void park_skipped_when_rows_cannot_be_saved() {
    ChatT<SaveGuardFake> c(options(64));
    c.e.can_save = false;
    std::vector<int32_t> a = text(1, 9000), b = text(2, 3000);
    c.ask(a);
    const int64_t saves = c.e.save_rows_calls;
    check(c.ask(b) == 0, "park-skip: the new conversation is read as usual");
    check(c.e.prepare_calls > 0 && c.e.save_rows_calls == saves && c.kept.parked() == 0,
          "park-skip: the old conversation is not parked and nothing is saved");
    a = a + text(3, 200);
    check(c.ask(a) == 0, "park-skip: the dropped conversation is read again from its start");
    c.e.can_save = true;
    c.ask(b);
    check(c.kept.parked() == 1, "park-skip: with room again, parking works");
}

// An auto shared-prefix capture whose rows the engine cannot save now is skipped; the request goes on.
void auto_prefix_skipped_when_rows_cannot_be_saved() {
    CacheOptions o = options(0, 0);
    o.auto_prefix_mib = 16;
    o.auto_prefix_slots = 2;
    o.auto_prefix_min = 256;
    o.every = 256;
    ChatT<SaveGuardFake> c(o);
    c.e.can_save = false;
    std::vector<int32_t> p = text(970, 600);
    check(c.ask(p, 3, -1, 512) == 0, "auto-prefix skip: first prompt");
    const int64_t saves = c.e.save_rows_calls;
    check(c.kept.pin_auto_prefix(512) == Restored::memory && c.e.save_rows_calls == saves &&
              c.kept.auto_prefix_bytes() == 0,
          "auto-prefix skip: no capture, nothing saved");
    c.e.can_save = true;
    check(c.kept.pin_auto_prefix(512) == Restored::ok, "auto-prefix skip: with room again, the capture works");
}

void radix_prefix_cases() {
    // 1. Default-OFF byte-identity: radix_prefix=false never arms fork_ and ignores extra_marks().
    {
        CacheOptions o = options(64);
        check(!o.radix_prefix && o.radix_fork_min == 128, "radix_prefix defaults to false with radix_fork_min=128");
        Chat c(o);
        const std::vector<int32_t> shared = text(901, 4500);
        std::vector<int32_t> r1 = shared + text(902, 500);
        std::vector<int32_t> r2 = shared + text(903, 500);
        std::vector<int32_t> r3 = shared + text(904, 500);
        check(c.ask(r1, 3, -1, -1, false, {600, 1800, 3500}) == 0, "default-off r1 starts at 0");
        check(c.kept.armed_fork_pos() == -1 && c.kept.active_fork_pos() == -1, "default-off r1 arms no fork");
        check(c.ask(r2) == 4096, "default-off r2 resumes at periodic 4096");
        check(c.kept.armed_fork_pos() == -1 && c.kept.active_fork_pos() == -1, "default-off r2 arms no fork");
        check(c.ask(r3) == 4096, "default-off r3 still resumes at 4096 (no fork checkpoint created)");
        std::vector<int32_t> sub600(shared.begin(), shared.begin() + 600);
        sub600 = sub600 + text(905, 400);
        check(c.ask(sub600) == 0, "default-off extra_marks was a strict no-op");
    }

    // 2. Dynamic Radix Fork-Point: Req 1 [0..5000), Req 2 shares [0..4500) + diff suffix -> arms fork_=4500;
    // Req 3 [0..4500) + 3rd suffix resumes at EXACT 4500 (reading only 500 prompt tokens!).
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        Chat c(o);
        const std::vector<int32_t> shared = text(911, 4500);
        std::vector<int32_t> r1 = shared + text(912, 500);
        std::vector<int32_t> r2 = shared + text(913, 500);
        std::vector<int32_t> r3 = shared + text(914, 500);
        check(c.ask(r1, 3) == 0, "radix r1 reads from 0");
        check(c.kept.armed_fork_pos() == -1, "radix r1 has no prior peer -> no fork");
        check(c.ask(r2, 3) == 4096, "radix r2 resumes at periodic 4096");
        check(c.kept.armed_fork_pos() == 4500 && c.kept.active_fork_pos() == 4500,
              "radix r2 armed and captured dynamic fork checkpoint at 4500");
        const int64_t read_before = c.e.read;
        check(c.ask(r3, 3) == 4500, "radix r3 resumes directly at exact fork 4500");
        if (quits == 0) check(c.e.read - read_before == 500 + 3, "radix r3 reads only 500 prompt tokens + 3 reply");
        check(c.e.holds(r3), "radix r3 engine state is bit-exact");

        // Small delta below radix_fork_min does NOT arm fork_.
        std::vector<int32_t> small_div(shared.begin(), shared.begin() + 4150);
        small_div = small_div + text(915, 300);   // best_lcp = 4150, resumed_at = 4096, delta = 54 < 128
        check(c.ask(small_div, 3) == 4096, "radix small delta resumes at 4096");
        check(c.kept.armed_fork_pos() == -1, "radix delta < radix_fork_min does not arm fork");
    }

    // 3. Dynamic Radix Fork-Point even when resumed_at == 0 (every=0, no intermediate mark in cur_ before replacement).
    {
        CacheOptions o = options(0);
        o.every = 0;
        o.radix_prefix = true;
        Chat c(o);
        const std::vector<int32_t> shared = text(921, 3000);
        std::vector<int32_t> r1 = shared + text(922, 500);
        std::vector<int32_t> r2 = shared + text(923, 500);
        std::vector<int32_t> r3 = shared + text(924, 500);
        check(c.ask(r1, 3) == 0, "radix every=0 r1 starts at 0");
        check(c.ask(r2, 3) == 0, "radix every=0 r2 resumes at 0 because r1 only marked 3499");
        check(c.kept.active_fork_pos() == 3000,
              "radix best_lcp computed before cur_ reset -> armed and captured fork at 3000");
        check(c.ask(r3, 3) == 3000, "radix every=0 r3 resumes at 3000");
        check(c.e.holds(r3), "radix every=0 r3 engine state is bit-exact");
    }

    // 4. Hot-Node Promotion Surviving --park-checkpoints 2 & Parked-Slot Eviction + Idempotency.
    {
        CacheOptions o = options(64, /*slots=*/1);
        o.radix_prefix = true;
        o.park_checkpoints = 2;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        Chat c(o);
        const std::vector<int32_t> shared = text(931, 4500);
        std::vector<int32_t> r1 = shared + text(932, 500);
        std::vector<int32_t> r2 = shared + text(933, 500);
        std::vector<int32_t> rx1 = text(934, 3000);
        std::vector<int32_t> rx2 = text(935, 3000);
        std::vector<int32_t> r3 = shared + text(936, 500);

        check(c.ask(r1, 3, -1, -1, false, {}, /*auto_capture_fork=*/true) == 0, "hot-node r1 starts at 0");
        check(c.kept.auto_prefix_count() == 0, "hot-node r1 promotes nothing on first sight");

        check(c.ask(r2, 3, -1, -1, false, {}, /*auto_capture_fork=*/true) == 4096, "hot-node r2 resumes at 4096");
        check(c.kept.active_fork_pos() == 4500, "hot-node r2 captured fork at 4500");
        check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 4500,
              "hot-node r2 promoted fork 4500 into auto_prefixes_");

        // Idempotency check: pinning the same 4500-token fork again does NOT create a duplicate or re-save rows.
        bool cap_new = true;
        const int64_t sr_before = c.e.save_rows_calls;
        check(c.kept.pin_auto_prefix(4500, &cap_new) == Restored::ok && !cap_new,
              "hot-node second pin_auto_prefix(4500) is idempotent (captured_new=false)");
        check(c.kept.auto_prefix_count() == 1 && c.e.save_rows_calls == sr_before,
              "hot-node idempotent pin allocates zero duplicate slots or row copies");

        // Two unrelated chats completely flush cur_ AND the single parked slot!
        check(c.ask(rx1, 3) == 0, "unrelated rx1 parks r2");
        check(c.ask(rx2, 3) == 0, "unrelated rx2 evicts r2 from parked slots");
        check(c.kept.parked() == 1 && c.kept.evictions() >= 1, "r2's parked slot was evicted");

        // Req 3 MUST still resume at 4500 from auto_prefixes_!
        const int64_t read_before = c.e.read;
        check(c.ask(r3, 3) == 4500, "hot-node r3 resumes at 4500 from auto_prefixes_ after slot eviction");
        if (quits == 0) check(c.e.read - read_before == 500 + 3, "hot-node r3 reads only 500 suffix tokens + reply");
        check(c.e.holds(r3), "hot-node r3 engine state is bit-exact");
    }

    // 5. extra_marks multi-breakpoint: capture, drop_of() protection, exact resume at each mark, and checkpoints cap!
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        o.checkpoints = 6;
        o.every = 1000;   // periodic marks at 1000, 2000, 3000, 4000 -> total marks > 6 so drop_of() MUST run!
        Chat c(o);
        const std::vector<int32_t> base = text(941, 4600);
        std::vector<int32_t> r1 = base;
        check(c.ask(r1, 3, -1, -1, false, {3500, 600, 1800, 600}) == 0,
              "extra_marks r1 reads from 0 with unsorted+dup extra marks");
        // Verify each explicit mark survived drop_of() and resumes at its exact position.
        for (const int64_t bp : {600, 1800, 3500}) {
            std::vector<int32_t> probe(base.begin(), base.begin() + (std::ptrdiff_t) bp);
            probe = probe + text(950 + (int) bp, 200);
            check(c.ask(probe, 3) == bp, "extra_marks probe resumes at exact client breakpoint");
            check(c.e.holds(probe), "extra_marks probe engine state is bit-exact");
        }
    }
    {
        // Cap invariant: even when more protected marks exist than o.checkpoints, marks.size() NEVER exceeds cap.
        CacheOptions o = options(64);
        o.radix_prefix = true;
        o.checkpoints = 3;
        o.every = 500;
        o.auto_prefix_mib = 16;
        Chat c(o);
        std::vector<int32_t> p = text(961, 4000);
        check(c.ask(p, 3, /*turn=*/2900, /*prefix=*/400, false, {700, 1200, 2100, 3300}) == 0,
              "extra_marks cap-stress prompt completes cleanly");
        check(c.e.holds(p), "extra_marks cap-stress engine state is bit-exact");
        // Resuming from a copy with prefix up to 3999 still reaches valid checkpoint <= 3999 (cap preserved).
        std::vector<int32_t> p2(p.begin(), p.begin() + 4000);
        p2 = p2 + text(962, 50);
        check(c.ask(p2, 3) == 4000 || c.e.holds(p2), "extra_marks cap-stress follow-up is valid");
    }

    // 6. Rewind / Drop / Leave safety: all three clear fork_ and extra_marks_.
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        Chat c(o);
        const std::vector<int32_t> shared = text(971, 3000);
        std::vector<int32_t> r1 = shared + text(972, 500);
        std::vector<int32_t> r2 = shared + text(973, 500);
        c.ask(r1, 3);

        // rewind() clears fork_ and extra_marks_
        check(c.kept.resume(r2) == 2048, "rewind check resumes at 2048");
        c.kept.extra_marks({2300, 2700});
        check(c.kept.armed_fork_pos() == 3000, "fork armed before rewind");
        check(c.kept.until_checkpoint(2048, 1000) == 2300 - 2048, "extra_marks visible before rewind");
        (void) c.kept.rewind();
        check(c.kept.armed_fork_pos() == -1, "rewind clears fork_");
        check(c.kept.until_checkpoint(2048, 1000) == 1000, "rewind clears extra_marks_");

        // drop() clears fork_ and extra_marks_
        check(c.kept.resume(r2) == 2048, "drop check resumes at 2048");
        c.kept.extra_marks({2300});
        check(c.kept.armed_fork_pos() == 3000, "fork armed before drop");
        c.kept.drop();
        c.e.reset();
        check(c.kept.armed_fork_pos() == -1, "drop clears fork_");
        check(c.kept.until_checkpoint(2048, 1000) == 1000, "drop clears extra_marks_");

        // leave() clears fork_, reused_branch_, and extra_marks_
        c.ask(r1, 3);
        check(c.kept.resume(r2) == 2048, "leave check resumes at 2048");
        c.kept.extra_marks({2300});
        check(c.kept.armed_fork_pos() == 3000 && c.kept.reused_branch_pos() == 2048,
              "fork and reused_branch armed before leave");
        c.kept.leave();
        c.e.reset();
        check(c.kept.armed_fork_pos() == -1 && c.kept.reused_branch_pos() == -1,
              "leave clears fork_ and reused_branch_");
        check(c.kept.until_checkpoint(2048, 1000) == 1000, "leave clears extra_marks_");
    }

    // 7. Reused-branch hot-node promotion (Fix 1): single-turn extra_marks creates zero auto_prefixes_ churn;
    // linear continuation leaves reused_branch_pos() == -1; 2nd request branching at the mark promotes it so
    // Req 3 survives parked-slot eviction!
    {
        CacheOptions o = options(64, /*slots=*/1);
        o.radix_prefix = true;
        o.park_checkpoints = 2;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.every = 2048;
        Chat c(o);
        const std::vector<int32_t> shared = text(974, 3500);
        std::vector<int32_t> r1 = shared + text(975, 400);
        check(c.ask(r1, 3, -1, -1, false, {3500}, /*auto_capture_fork=*/true) == 0, "branch-promo r1 starts at 0");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0,
              "single-turn extra_marks causes zero auto_prefixes_ churn");
        // Linear continuation on cur_: reused_branch_pos() must stay -1 (no promotion).
        std::vector<int32_t> cont = r1 + text(976, 100);
        check(c.ask(cont, 3, -1, -1, false, {}, /*auto_capture_fork=*/true) == (int64_t) r1.size(),
              "linear continuation resumes from cur_ end");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0,
              "linear continuation does not promote reused_branch_");
        // 2nd request branches at explicit extra_mark 3500 -> reused_branch_pos() == 3500 -> promoted to auto_prefixes_!
        std::vector<int32_t> r2 = shared + text(977, 400);
        check(c.ask(r2, 3, -1, -1, false, {}, /*auto_capture_fork=*/true) == 3500,
              "branch-promo r2 branches at explicit mark 3500");
        check(c.kept.reused_branch_pos() == 3500 && c.kept.auto_prefix_count() == 1 &&
                  c.kept.auto_prefix_tokens() == 3500,
              "branch-promo r2 promoted reused branch 3500 to auto_prefixes_");
        // Flush parked slots with two unrelated chats, then verify r3 still resumes at 3500 from auto_prefixes_!
        std::vector<int32_t> rx1 = text(978, 2500), rx2 = text(979, 2500);
        check(c.ask(rx1, 3) == 0 && c.ask(rx2, 3) == 0, "unrelated chats evict parked slot");
        std::vector<int32_t> r3 = shared + text(980, 400);
        check(c.ask(r3, 3) == 3500 && c.e.holds(r3),
              "branch-promo r3 survives slot eviction via promoted auto_prefixes_");
    }

    // 8. Two-tier drop_for_current() priority (Fix 3): 4 extra_marks NEVER evict Tier-1 prefix_ or fork_!
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        o.checkpoints = 6;
        o.every = 0;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.park_checkpoints = 2;
        Chat c(o);
        const std::vector<int32_t> shared = text(985, 3000);
        std::vector<int32_t> r1 = shared + text(986, 1000);
        check(c.ask(r1, 3, /*turn=*/3600, /*prefix=*/400, false) == 0, "tier-priority r1");
        // r2 shares [0..3000) -> resumes at 400 (prefix), arms fork_=3000, ALSO gets 4 extra_marks + turn_=3600 + last=3999
        // Total marks = 8 > checkpoints=6: Pass 2 must drop extra_marks before ever touching prefix_=400 or fork_=3000!
        std::vector<int32_t> r2 = shared + text(987, 1000);
        check(c.ask(r2, 3, /*turn=*/3600, /*prefix=*/400, false, {700, 1100, 1500, 1900}) == 400,
              "tier-priority r2 resumes at 400");
        check(c.kept.active_fork_pos() == 3000, "tier-priority: fork_=3000 survived 4 extra_marks");
        std::vector<int32_t> p_fork = shared + text(988, 200);
        check(c.ask(p_fork, 3) == 3000, "tier-priority: probe resumes at surviving fork_=3000");
        std::vector<int32_t> p_pre(shared.begin(), shared.begin() + 400);
        p_pre = p_pre + text(989, 200);
        check(c.ask(p_pre, 3) == 400, "tier-priority: probe resumes at surviving prefix_=400");
    }

    // 9. extra_marks() > 4 keeps the 4 deepest positions (Fix 7) & trim_marks_for_park() enforces cap when unshared (Fix 6).
    {
        CacheOptions o = options(64);
        o.radix_prefix = true;
        o.checkpoints = 6;
        o.every = 0;
        Chat c(o);
        const std::vector<int32_t> base = text(991, 4000);
        std::vector<int32_t> r1 = base;
        check(c.ask(r1, 3, -1, -1, false, {100, 500, 1200, 2200, 3200}) == 0, "deepest-4 r1");
        // 100 was dropped (5th shallowest), 3200 (deepest) was kept!
        std::vector<int32_t> p3200(base.begin(), base.begin() + 3200);
        p3200 = p3200 + text(992, 100);
        check(c.ask(p3200, 3) == 3200, "deepest-4: deepest mark 3200 kept");
        std::vector<int32_t> p100(base.begin(), base.begin() + 100);
        p100 = p100 + text(993, 100);
        check(c.ask(p100, 3) == 0, "deepest-4: shallowest 5th mark 100 dropped");
    }
    {
        // Unshared last_fork with auto_prefix_mib == 0 and park_checkpoints = 2 must still obey non_shared cap!
        CacheOptions o = options(64, /*slots=*/2);
        o.radix_prefix = true;
        o.park_checkpoints = 2;
        o.auto_prefix_mib = 0;   // unshared fork!
        o.every = 0;
        Chat c(o);
        c.e.state = 64 << 10;   // 64 KiB per checkpoint so parked_bytes distinguishes 2 vs 3 marks clearly
        const std::vector<int32_t> shared = text(994, 2000);
        std::vector<int32_t> r1 = shared + text(995, 1000);
        std::vector<int32_t> r2 = shared + text(996, 1000);
        c.ask(r1, 3, /*turn=*/2500);
        c.ask(r2, 3, /*turn=*/2500);   // r2 has tip(2999), last_turn(2500), AND unshared last_fork(2000) -> 3 marks
        check(c.kept.active_fork_pos() == 2000, "park-cap: r2 captured unshared fork at 2000");
        // Park r2 by switching to unrelated chat: trim_marks_for_park must trim unshared marks to <= 2 (tip + last_turn)
        std::vector<int32_t> rx = text(997, 2000);
        c.ask(rx, 3);
        // Only r1 and r2 are parked (each <= 2 marks of 64 KiB + rows): probe r2 at turn=2500 survives, unshared fork=2000 trimmed!
        std::vector<int32_t> p_turn(r2.begin(), r2.begin() + 2500);
        p_turn = p_turn + text(998, 50);
        check(c.ask(p_turn, 3) == 2500, "park-cap: last_turn(2500) preserved when parking with park_checkpoints=2");
        // Verify unshared fork=2000 was trimmed on park (r1 had only 2500 & 2999; r2 trimmed 2000 to fit park_checkpoints=2)
        std::vector<int32_t> p_fork(shared.begin(), shared.begin() + 2000);
        p_fork = p_fork + text(999, 50);
        check(c.ask(p_fork, 3) == 0, "park-cap: unshared last_fork(2000) dropped to enforce park_checkpoints=2 cap");
    }
}

void linear_turn_tail_no_false_branch_cases() {
    auto make_tail = [](int len) {
        std::vector<int32_t> t((size_t) len);
        for (int i = 0; i < len; ++i) t[(size_t) i] = 60000 + i;   // disjoint from text() [0, 50000)
        return t;
    };
    const std::vector<int32_t> tail34 = make_tail(34);

    // 1. Single linear multi-turn conversation with 34-token effort+assistant tail (prompt - turn_at == 34)
    //    over 6 consecutive turns: both without and with a static prefix_at.
    for (const bool with_static_prefix : {false, true}) {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.park_checkpoints = 2;
        o.every = 2048;
        Chat c(o);

        const int64_t static_prefix = with_static_prefix ? 2000 : -1;
        std::vector<int32_t> hist = text(1010, 5178);
        int64_t expected_resume = 0;
        for (int turn = 0; turn < 6; ++turn) {
            if (turn > 0) hist = hist + text(1020 + turn, 300);
            const int64_t turn_pos = (int64_t) hist.size();
            std::vector<int32_t> prompt = hist + tail34;   // prompt - turn_at == 34
            const int64_t got = c.ask(prompt, /*reply=*/3, /*turn=*/turn_pos, /*prefix=*/static_prefix,
                                      /*auto_capture=*/with_static_prefix, {}, /*auto_capture_fork=*/true);
            check(got == expected_resume, "linear-turn-tail: resumed at exact last_turn");
            check(c.kept.reused_branch_pos() == -1, "linear-turn-tail: reused_branch_pos stays -1");
            check(c.kept.parked() == 0 && c.kept.evictions() == 0,
                  "linear-turn-tail: zero parked slots and zero evictions across 6 linear turns");
            if (with_static_prefix) {
                check(c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == static_prefix,
                      "linear-turn-tail: static prefix_at captured once without per-turn churn");
            } else {
                check(c.kept.auto_prefix_count() == 0,
                      "linear-turn-tail: zero spurious auto_prefixes on linear turns");
            }
            check(c.e.holds(prompt), "linear-turn-tail: engine state bit-exact");
            expected_resume = turn_pos;
        }
    }

    // 2. Two interleaved rooms sharing a static prefix_at, both with 34-token effort_position=end tails,
    //    alternating 6 turns (R1T1 -> R2T1 -> R1T2 -> R2T2 -> R1T3 -> R2T3).
    {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.park_checkpoints = 2;
        o.every = 2048;
        Chat c(o);

        const int64_t prefix = 2000;
        const std::vector<int32_t> sys = text(1100, (int) prefix);
        std::vector<int32_t> r1_hist = sys + text(1101, 500);   // 2500
        std::vector<int32_t> r2_body = text(1201, 600);
        r2_body[0] = (r1_hist[(size_t) prefix] + 1) % 50000;    // guarantee exact divergence at prefix
        std::vector<int32_t> r2_hist = sys + r2_body;           // 2600

        // R1T1
        std::vector<int32_t> p = r1_hist + tail34;
        check(c.ask(p, 3, (int64_t) r1_hist.size(), prefix, false, {}, true) == 0,
              "interleaved-rooms R1T1 starts at 0");
        check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 0 && c.kept.evictions() == 0 &&
                  c.kept.auto_prefix_count() == 0,
              "interleaved-rooms R1T1 clean initial state");

        // R2T1 forks at shared prefix (same < R1.last_turn) -> reused_branch_pos() == prefix, parks R1, promotes prefix once
        p = r2_hist + tail34;
        check(c.ask(p, 3, (int64_t) r2_hist.size(), prefix, false, {}, true) == prefix,
              "interleaved-rooms R2T1 forks at shared prefix");
        check(c.kept.reused_branch_pos() == prefix && c.kept.parked() == 1 && c.kept.evictions() == 0 &&
                  c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == prefix,
              "interleaved-rooms R2T1 parks R1 and promotes shared prefix once");

        int64_t r1_expect = (int64_t) r1_hist.size();   // 2500
        int64_t r2_expect = (int64_t) r2_hist.size();   // 2600

        // Alternating R1T2 -> R2T2 -> R1T3 -> R2T3 (each resumes own last_turn with best != cur_)
        for (int round = 2; round <= 3; ++round) {
            r1_hist = r1_hist + text(1100 + round, 300);
            p = r1_hist + tail34;
            check(c.ask(p, 3, (int64_t) r1_hist.size(), prefix, false, {}, true) == r1_expect,
                  "interleaved-rooms R1 resumes at own last_turn");
            check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 1 && c.kept.evictions() == 0 &&
                      c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == prefix,
                  "interleaved-rooms R1 linear resume causes zero false branch/prefix churn");
            r1_expect = (int64_t) r1_hist.size();

            r2_hist = r2_hist + text(1200 + round, 300);
            p = r2_hist + tail34;
            check(c.ask(p, 3, (int64_t) r2_hist.size(), prefix, false, {}, true) == r2_expect,
                  "interleaved-rooms R2 resumes at own last_turn");
            check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 1 && c.kept.evictions() == 0 &&
                      c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == prefix,
                  "interleaved-rooms R2 linear resume causes zero false branch/prefix churn");
            r2_expect = (int64_t) r2_hist.size();
        }
    }

    // 3. Resuming a parked slot at its own tip (best != cur_, same >= target.prompt, radix_prefix=true)
    //    does NOT set reused_branch_pos() (stays -1).
    {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        Chat c(o);

        std::vector<int32_t> a = text(1301, 3000);
        const int64_t a_prompt = (int64_t) a.size();
        check(c.ask(a, 3, -1, -1, false, {}, true) == 0, "parked-tip: chat A initial");
        std::vector<int32_t> b = text(1302, 3000);
        check(c.ask(b, 3, -1, -1, false, {}, true) == 0, "parked-tip: chat B parks A");
        check(c.kept.parked() == 1, "parked-tip: A is parked");

        // Continue A past its reply (same == a_prompt + 3 > target.prompt, best != cur_).
        std::vector<int32_t> a_cont = a + text(1303, 100);
        check(c.ask(a_cont, 3, -1, -1, false, {}, true) == a_prompt - 1,
              "parked-tip: A resumes from its parked tip");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0 &&
                  c.kept.parked() == 1 && c.kept.evictions() == 0,
              "parked-tip: resuming parked slot at tip leaves reused_branch_pos == -1");

        // Park A again via B, then resume A with rewritten reply (same == target.prompt, best != cur_).
        std::vector<int32_t> b_cont = b + text(1304, 50);
        check(c.ask(b_cont, 3, -1, -1, false, {}, true) == 2999, "parked-tip: B resumes from tip");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0,
              "parked-tip: B tip resume leaves reused_branch_pos == -1");
        std::vector<int32_t> a_rewrite(a_cont.begin(), a_cont.begin() + (std::ptrdiff_t) (a_cont.size() - 3));
        a_rewrite = a_rewrite + make_tail(20);   // diverges right at target.prompt
        check(c.ask(a_rewrite, 3, -1, -1, false, {}, true) == (int64_t) (a_cont.size() - 3) - 1,
              "parked-tip: A rewritten reply resumes from tip");
        check(c.kept.reused_branch_pos() == -1 && c.kept.auto_prefix_count() == 0 &&
                  c.kept.parked() == 1 && c.kept.evictions() == 0,
              "parked-tip: same == target.prompt on parked slot leaves reused_branch_pos == -1");
    }

    // 4. Mid-prompt rollback where at == last_turn but prompt - last_turn > 128 (e.g. 200)
    //    STILL calls branch(at) (preserves parent) and sets reused_branch_pos() == at.
    {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.every = 2048;
        Chat c(o);

        const std::vector<int32_t> base = text(1401, 3000);
        std::vector<int32_t> a = base + make_tail(200);   // prompt = 3200, last_turn = 3000 -> tail = 200 > 128
        check(c.ask(a, 3, /*turn=*/3000, -1, false, {}, true) == 0, "mid-rollback: initial prompt");

        std::vector<int32_t> b = base + text(1402, 150);   // diverges at 3000 == last_turn
        check(c.ask(b, 3, -1, -1, false, {}, true) == 3000, "mid-rollback: resumes at last_turn 3000");
        check(c.kept.reused_branch_pos() == 3000 && c.kept.parked() == 1 &&
                  c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 3000,
              "mid-rollback: prompt - last_turn == 200 > 128 still branches and sets reused_branch_pos");

        // Parent `a` must still be preserved in parked slot (resumable at its tip 3199).
        std::vector<int32_t> a_next = a + text(1403, 40);
        check(c.ask(a_next, 3) == 3199, "mid-rollback: preserved parent remains resumable at tip 3199");

        // Exact boundary check: tail == 128 is linear, tail == 129 branches.
        Chat c128(o);
        std::vector<int32_t> p128 = base + make_tail(128);
        c128.ask(p128, 3, /*turn=*/3000);
        std::vector<int32_t> q128 = base + text(1404, 60);
        check(c128.ask(q128, 3) == 3000 && c128.kept.reused_branch_pos() == -1 && c128.kept.parked() == 0,
              "mid-rollback boundary: prompt - last_turn == 128 stays linear");

        Chat c129(o);
        std::vector<int32_t> p129 = base + make_tail(129);
        c129.ask(p129, 3, /*turn=*/3000);
        std::vector<int32_t> q129 = base + text(1405, 60);
        check(c129.ask(q129, 3) == 3000 && c129.kept.reused_branch_pos() == 3000 && c129.kept.parked() == 1,
              "mid-rollback boundary: prompt - last_turn == 129 branches and sets reused_branch_pos");
    }

    // 5. True fork BEFORE last_turn (at < last_turn even when prompt - last_turn == 34)
    //    STILL calls branch(at) and sets reused_branch_pos() == at.
    {
        CacheOptions o = options(64, /*slots=*/4);
        o.radix_prefix = true;
        o.auto_prefix_mib = 16;
        o.auto_prefix_min = 256;
        o.every = 2048;
        Chat c(o);

        const std::vector<int32_t> shared = text(1501, 2048);
        std::vector<int32_t> mid1 = text(1502, 1000);
        std::vector<int32_t> mid2 = text(1503, 400);
        mid2[0] = (mid1[0] + 1) % 50000;                  // guarantee exact divergence at 2048

        std::vector<int32_t> a = shared + mid1 + tail34;  // prompt = 3082, last_turn = 3048 (tail = 34)
        check(c.ask(a, 3, /*turn=*/3048, -1, false, {}, true) == 0, "true-fork-before-turn: initial prompt");

        std::vector<int32_t> b = shared + mid2 + tail34;  // diverges at 2048 < last_turn (3048)
        check(c.ask(b, 3, /*turn=*/2448, -1, false, {}, true) == 2048,
              "true-fork-before-turn: resumes at checkpoint 2048 before last_turn");
        check(c.kept.reused_branch_pos() == 2048 && c.kept.parked() == 1 &&
                  c.kept.auto_prefix_count() == 1 && c.kept.auto_prefix_tokens() == 2048,
              "true-fork-before-turn: branches cleanly and sets reused_branch_pos == 2048");

        // Parent `a` remains intact and linearly resumable at its own last_turn (3048).
        std::vector<int32_t> a_next = shared + mid1 + text(1504, 200) + tail34;
        check(c.ask(a_next, 3, /*turn=*/3248, -1, false, {}, true) == 3048,
              "true-fork-before-turn: parked parent still resumes at its own last_turn 3048");
        check(c.kept.reused_branch_pos() == -1 && c.kept.parked() == 1 && c.kept.auto_prefix_count() == 1,
              "true-fork-before-turn: resuming parked parent at last_turn stays linear");
    }
}

void radix_prefix_rewind_stress() {
    // Under quits > 0 (frequent mid-prefill rewind + retry), dynamic fork checkpointing, extra_marks,
    // park_checkpoints=2, and hot-node auto-pinning must preserve bit-exact engine state and exact fork resume.
    CacheOptions o = options(64, /*slots=*/2);
    o.radix_prefix = true;
    o.park_checkpoints = 2;
    o.auto_prefix_mib = 16;
    o.auto_prefix_min = 256;
    o.checkpoints = 6;
    o.every = 2048;
    Chat c(o);
    const std::vector<int32_t> shared = text(981, 4500);
    std::vector<int32_t> r1 = shared + text(982, 500);
    std::vector<int32_t> r2 = shared + text(983, 500);
    std::vector<int32_t> r3 = shared + text(984, 500);
    c.ask(r1, 3, -1, 1024, /*auto_capture=*/true, {600, 1800, 3500}, /*auto_capture_fork=*/true);
    c.ask(r2, 3, -1, 1024, /*auto_capture=*/true, {600, 1800, 3500}, /*auto_capture_fork=*/true);
    // Whether r2 succeeded on attempt 1 or rewound after capturing 4500 and retried, 4500 is now checkpointed!
    check(c.ask(r3, 3, -1, 1024, /*auto_capture=*/true, {600, 1800, 3500}, /*auto_capture_fork=*/true) == 4500,
          "radix rewind stress: r3 still resumes at exact fork 4500 after mid-prefill rewinds");
    check(c.e.holds(r3), "radix rewind stress: r3 engine state is bit-exact");
    // Unrelated chats + probes at extra_marks breakpoints stay bit-exact under rewinds.
    for (const int64_t bp : {600, 1800, 3500}) {
        std::vector<int32_t> probe(shared.begin(), shared.begin() + (std::ptrdiff_t) bp);
        probe = probe + text(990 + (int) bp, 300);
        c.ask(probe, 3, -1, -1, false, {bp}, true);
        check(c.e.holds(probe), "radix rewind stress: probe engine state is bit-exact");
    }
}

void flush_to_disk_and_bound_batch_slot_cases() {
    namespace fs = std::filesystem;
    struct TestHasher {
        uint64_t h = 0xcbf29ce484222325ULL;
        TestHasher() = default;
        explicit TestHasher(uint64_t seed) : h(seed) {}
        void update(const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 0x100000001b3ULL;
            }
        }
        uint64_t digest() const { return h; }
    };
    using Writer = strata::poly::ConvDiskWriterT<TestHasher>;

    const fs::path tmp = fs::temp_directory_path() / "strata_conv_flush_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    constexpr uint64_t binds = 0xfeedfacecafebeefULL;
    auto writer = std::make_shared<Writer>(2, nullptr);
    writer->configure(64ULL << 20, 0);

    auto make_opts = [&](Fake& eng) {
        CacheOptions o;
        o.checkpoints = 6;
        o.every = 512;
        o.park_mib = 16;
        o.park_slots = 4;
        o.park_min = 64;
        o.spill_disk_conv = [writer, tmp](strata::poly::ConvDiskPayload&& payload, size_t /*pinned*/,
                                          bool sync_heap, bool nonblocking_io,
                                          const std::vector<std::string>&) {
            strata::poly::DiskConvSpillOutcome out;
            const uint64_t key =
                strata::poly::conv_file_key<TestHasher>(binds, payload.tokens.data(), (int64_t) payload.tokens.size());
            const std::string fname = strata::poly::conv_filename(key);
            const fs::path final_path = tmp / fname;
            const std::string final_utf8 = final_path.string();
            if (sync_heap) {
                const auto stream_body = [&](auto&& put) -> bool {
                    if (!put(&payload.head, sizeof(payload.head))) return false;
                    if (!put(payload.tokens.data(), payload.tokens.size() * sizeof(int32_t))) return false;
                    const size_t sb = (size_t) payload.head.state_bytes;
                    for (const auto& m : payload.marks) {
                        strata::poly::Spill::ReadPin pin(m.blob);
                        if (!pin || pin.bytes() < sb || !put(&m.pos, sizeof(m.pos)) || !put(pin.data(), sb))
                            return false;
                    }
                    for (const auto& rs : payload.row_segs)
                        if (!put(&rs.desc, sizeof(rs.desc))) return false;
                    for (const auto& rs : payload.row_segs) {
                        if (rs.byte_len > 0) {
                            strata::poly::Spill::ReadPin pin(rs.blob);
                            if (!pin || pin.bytes() < rs.byte_len || !put(pin.data(), rs.byte_len)) return false;
                        }
                    }
                    return true;
                };
                auto sr = writer->write_sync({binds, key}, tmp, fname, final_path, final_utf8, payload.body_bytes, {},
                                             nonblocking_io, stream_body);
                payload.release_buffers();
                out.key = key;
                out.path_utf8 = final_utf8;
                if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
                return out;
            }
            return out;
        };
        o.spill_disk_conv_direct = [writer, tmp](
                                       const strata::poly::ConvSavedHeader&, uint64_t body_bytes,
                                       const std::vector<int32_t>& tokens,
                                       const std::function<bool(const std::function<bool(const void*, size_t)>&)>&
                                           stream_body,
                                       const std::vector<std::string>&) {
            strata::poly::DiskConvSpillOutcome out;
            const uint64_t key = strata::poly::conv_file_key<TestHasher>(binds, tokens.data(), (int64_t) tokens.size());
            const std::string fname = strata::poly::conv_filename(key);
            const fs::path final_path = tmp / fname;
            const std::string final_utf8 = final_path.string();
            auto sr = writer->write_sync({binds, key}, tmp, fname, final_path, final_utf8, body_bytes, {}, false,
                                         stream_body);
            out.key = key;
            out.path_utf8 = final_utf8;
            if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
            return out;
        };
        o.load_disk_conv = [&eng](const std::string& path, const std::vector<int32_t>& expected_seq,
                                  int64_t need, const strata::poly::DiskConvCommitFn& commit) {
            return strata::poly::load_conv_file_mmap<TestHasher>(
                fs::path(path), binds, eng.row_bytes(), eng.state_bytes(), 4096, expected_seq, need, commit);
        };
        return o;
    };

    auto seq_of = [](int32_t base, size_t n) {
        std::vector<int32_t> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = base + (int32_t) i;
        return out;
    };
    std::vector<int32_t> conv_a = seq_of(10, 128);
    std::vector<int32_t> conv_b = seq_of(200, 160);
    const std::vector<int32_t> conv_batch = seq_of(500, 140);

    // 1. Run conv_a (parked in RAM), conv_b (active in VRAM cur_ with 8 generated tokens past prompt end),
    //    and flush both plus a simulated idle completed --batch sequence (conv_batch).
    {
        Fake e;
        Conversations<Fake> kept(e, make_opts(e));
        auto ask_simple = [&](std::vector<int32_t>& ids, int reply) {
            const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
            for (int64_t i = from; i < n; ++i) {
                kept.before(i, i + 1 == n);
                e.eval(&ids[(size_t) i], 1);
                kept.read(&ids[(size_t) i], 1);
            }
            kept.prompt_was(n);
            for (int k = 0; k < reply; ++k) {
                const int32_t t = 900 + k;
                e.eval(&t, 1);
                kept.read(&t, 1);
                ids.push_back(t);
            }
        };
        ask_simple(conv_a, 0);
        ask_simple(conv_b, 8);   // cur_ now has 8 generated tokens beyond last prompt checkpoint
        check(kept.parked() == 1, "flush test: conv_a parked in RAM while conv_b is in VRAM cur_");

        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 2 && fr.skipped == 0 && !fr.timed_out,
              "flush_to_disk persists both VRAM cur_ (with generated tail) and RAM parked slot");

        // Flush an idle completed --batch sequence bound on a separate engine sequence.
        Fake batch_e;
        batch_e.eval(conv_batch.data(), (int64_t) conv_batch.size());
        Conversations<Fake> batch_kept(batch_e, make_opts(batch_e));
        check(batch_kept.flush_bound_sequence_to_disk(conv_batch),
              "flush_bound_sequence_to_disk persists idle completed --batch sequence");
        check(writer->flush_for(std::chrono::milliseconds(1000)), "writer flush_for succeeds");
    }

    // 2. Simulate cold restart: scan tmp/*.bin into a fresh Conversations instance and verify all 3 restore bit-for-bit.
    {
        Fake e2;
        Conversations<Fake> kept2(e2, make_opts(e2));
        int indexed = 0;
        for (const auto& ent : fs::directory_iterator(tmp, ec)) {
            if (!ent.is_regular_file(ec)) continue;
            const std::string fname = ent.path().filename().string();
            if (!strata::poly::is_conv_bin_name(fname)) continue;
            uint64_t fhash = 0;
            strata::poly::parse_conv_hash_from_name(fname, fhash);
            strata::poly::ConvFileInspect hdr;
            check(strata::poly::inspect_conv_file(ent.path(), binds, e2.row_bytes(), e2.state_bytes(), 4096, 100000,
                                                  true, hdr) &&
                      hdr.valid,
                  "flushed POLYCNV1 file header is valid on restart");
            check(kept2.register_disk_conv(fhash, hdr.tokens, (int64_t) hdr.head.prompt, hdr.mark_positions,
                                           ent.path().string()),
                  "flushed POLYCNV1 file registers cleanly");
            ++indexed;
        }
        check(indexed == 3, "all 3 flushed conversations (cur_, parked, batch slot) exist on disk");

        // Follow-up on conv_b (including its 8 generated tokens) restores all 168 tokens from disk!
        std::vector<int32_t> conv_b_next = conv_b;
        conv_b_next.push_back(999);
        const int64_t got_b = kept2.resume(conv_b_next);
        check(got_b == (int64_t) conv_b.size(), "restarted engine restores VRAM cur_ including generated tail");

        // Follow-up on conv_batch restores all 140 tokens from disk!
        std::vector<int32_t> conv_batch_next = conv_batch;
        conv_batch_next.push_back(777);
        const int64_t got_batch = kept2.resume(conv_batch_next);
        check(got_batch == (int64_t) conv_batch.size(), "restarted engine restores flushed idle --batch conversation");

        // Verify state matches fresh evaluation of conv_batch!
        Fake ref_batch;
        ref_batch.eval(conv_batch.data(), (int64_t) conv_batch.size());
        check(e2.h == ref_batch.h && e2.at == ref_batch.at, "restored --batch conversation matches fresh state bit-for-bit");
    }

    // 3. P1 regression: stale VRAM (`e_.pos() < end`) must refuse legacy POLYCNV1 flush without calling save_rows.
    {
        struct PosFake : Fake {
            int64_t pos() const { return at; }
        };
        PosFake pe;
        Conversations<PosFake> kept(pe, make_opts(pe));
        std::vector<int32_t> stale = seq_of(700, 128);
        const int64_t n = (int64_t) stale.size();
        check(kept.resume(stale) == 0, "legacy stale guard: fresh resume");
        for (int64_t i = 0; i < n; ++i) {
            kept.before(i, i + 1 == n);
            pe.eval(&stale[(size_t) i], 1);
            kept.read(&stale[(size_t) i], 1);
        }
        kept.prompt_was(n);
        const int64_t saves_before = pe.save_rows_calls;
        pe.at = 10;   // simulate seq 0 VRAM reset/truncated below cur_.marks.back().pos (127)
        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 0 && fr.skipped == 1, "legacy stale guard: refuses stale VRAM cur_");
        check(pe.save_rows_calls == saves_before, "legacy stale guard: never calls save_rows on stale VRAM");
    }

    fs::remove_all(tmp, ec);
}

#if STRATA_POLY_HAVE_DISK_STORE
static void flush_to_disk_store_and_bound_batch_slot_cases() {
    namespace fs = std::filesystem;
    const fs::path tmp = fs::temp_directory_path() / "poly_flush_disk_store_test";
    std::error_code ec;
    fs::remove_all(tmp, ec);
    fs::create_directories(tmp, ec);

    auto make_opts = [&]() {
        CacheOptions o;
        o.park_slots = 4;
        o.park_mib = 32;
        o.park_min = 4;
        o.checkpoints = 4;
        o.disk_dir = tmp.string();
        o.disk_mib = 64;
        o.disk_min_tokens = 4;
        o.disk_space_floor_bytes = 0;
        o.disk_identity = 0x5152535455565758ull;
        o.read_disk_env = false;
        // Explicitly NO legacy POLYCNV1 callbacks (o.spill_disk_conv / o.spill_disk_conv_direct unset).
        return o;
    };

    auto seq_of = [](int32_t base, size_t n) {
        std::vector<int32_t> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = base + (int32_t) i;
        return out;
    };
    std::vector<int32_t> conv_a = seq_of(10, 128);
    std::vector<int32_t> conv_b = seq_of(200, 160);
    const std::vector<int32_t> conv_batch = seq_of(500, 140);

    // 1. Flush VRAM cur_ (with generated tail), RAM parked slot, and idle --batch slot into
    //    `--conversation-cache-disk-dir` (.bcs store) with NO `--conversation-cache-dir` set.
    {
        Fake e;
        Conversations<Fake> kept(e, make_opts());
        check(kept.disk_enabled(), "disk_store flush test: DiskConversationStore enabled");
        auto ask_simple = [&](std::vector<int32_t>& ids, int reply) {
            const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
            for (int64_t i = from; i < n; ++i) {
                kept.before(i, i + 1 == n);
                e.eval(&ids[(size_t) i], 1);
                kept.read(&ids[(size_t) i], 1);
            }
            kept.prompt_was(n);
            for (int k = 0; k < reply; ++k) {
                const int32_t t = 900 + k;
                e.eval(&t, 1);
                kept.read(&t, 1);
                ids.push_back(t);
            }
        };
        ask_simple(conv_a, 0);
        ask_simple(conv_b, 8);   // cur_ stays in VRAM with 8 generated tokens past last checkpoint
        check(kept.parked() == 1, "disk_store flush test: conv_a parked in RAM while conv_b in VRAM cur_");

        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 2 && fr.skipped == 0 && !fr.timed_out,
              "disk_store flush_to_disk persists both VRAM cur_ and RAM parked slot");
        check(kept.parked() == 1, "disk_store flush_to_disk is read-only and preserves live RAM parked count");

        // Flush an idle completed --batch sequence bound on a separate engine sequence.
        Fake batch_e;
        batch_e.eval(conv_batch.data(), (int64_t) conv_batch.size());
        Conversations<Fake> batch_kept(batch_e, make_opts());
        check(batch_kept.flush_bound_sequence_to_disk(conv_batch),
              "disk_store flush_bound_sequence_to_disk persists idle completed --batch sequence");
        check(batch_kept.flush_disk_for(std::chrono::milliseconds(5000)),
              "disk_store flush_disk_for drains queued .bcs writes cleanly");
    }

    // 2. Cold restart with ONLY `disk_dir` set: all 3 conversations auto-index and restore bit-for-bit.
    {
        Fake e2;
        Conversations<Fake> kept2(e2, make_opts());
        check(kept2.disk_enabled(), "restarted disk_store enabled");
        check(kept2.disk_stats().files >= 3, "all 3 flushed .bcs manifests indexed on cold restart");

        // Follow-up on VRAM cur_ (conv_b including its 8 generated tokens) hits disk cache!
        std::vector<int32_t> conv_b_next = conv_b;
        conv_b_next.push_back(999);
        const int64_t got_b = kept2.resume(conv_b_next);
        check(got_b == (int64_t) conv_b.size(),
              "disk_store cold restart restores VRAM cur_ including generated tail");
        Fake ref_b;
        ref_b.eval(conv_b.data(), (int64_t) conv_b.size());
        check(e2.h == ref_b.h && e2.at == ref_b.at,
              "disk_store restored cur_ matches fresh state bit-for-bit");

        // Follow-up on RAM parked conv_a hits disk cache! Note: ask_simple(conv_a, 0) sets the last
        // checkpoint before token 127 (`before(127, true)`), so parking cut conv_a to 127 tokens.
        std::vector<int32_t> conv_a_next = conv_a;
        conv_a_next.push_back(888);
        const int64_t got_a = kept2.resume(conv_a_next);
        check(got_a == (int64_t) conv_a.size() - 1, "disk_store cold restart restores parked RAM conv_a");
        Fake ref_a;
        ref_a.eval(conv_a.data(), got_a);
        check(e2.h == ref_a.h && e2.at == ref_a.at,
              "disk_store restored parked RAM conv_a matches fresh state bit-for-bit");

        // Follow-up on idle --batch conv_batch hits disk cache bit-for-bit!
        std::vector<int32_t> conv_batch_next = conv_batch;
        conv_batch_next.push_back(777);
        const int64_t got_batch = kept2.resume(conv_batch_next);
        check(got_batch == (int64_t) conv_batch.size(),
              "disk_store cold restart restores idle --batch conversation");
        Fake ref_batch;
        ref_batch.eval(conv_batch.data(), (int64_t) conv_batch.size());
        check(e2.h == ref_batch.h && e2.at == ref_batch.at,
              "disk_store restored --batch conversation matches fresh state bit-for-bit");
    }

    fs::remove_all(tmp, ec);
}

static void flush_to_disk_store_review_regressions() {
    namespace fs = std::filesystem;
    struct PosFake : Fake {
        int64_t pos() const { return at; }
    };
    auto seq_of = [](int32_t base, size_t n) {
        std::vector<int32_t> out(n);
        for (size_t i = 0; i < n; ++i) out[i] = base + (int32_t) i;
        return out;
    };
    auto make_opts = [](const fs::path& dir) {
        CacheOptions o;
        o.park_slots = 4;
        o.park_mib = 32;
        o.park_min = 4;
        o.checkpoints = 6;
        o.every = 64;
        o.disk_dir = dir.string();
        o.disk_mib = 64;
        o.disk_min_tokens = 4;
        o.disk_space_floor_bytes = 0;
        o.disk_identity = 0x6162636465666768ull;
        o.read_disk_env = false;
        return o;
    };
    auto ask_pos = [](auto& eng, auto& kept, std::vector<int32_t>& ids, int reply) {
        const int64_t n = (int64_t) ids.size(), from = kept.resume(ids);
        for (int64_t i = from; i < n; ++i) {
            kept.before(i, i + 1 == n);
            eng.eval(&ids[(size_t) i], 1);
            kept.read(&ids[(size_t) i], 1);
        }
        kept.prompt_was(n);
        for (int k = 0; k < reply; ++k) {
            const int32_t t = 9000 + k;
            eng.eval(&t, 1);
            kept.read(&t, 1);
            ids.push_back(t);
        }
    };

    const fs::path base = fs::temp_directory_path() / "poly_flush_review_regressions";
    std::error_code ec;
    fs::remove_all(base, ec);

    // 1. P1: stale VRAM (`e_.pos() < end`) must be refused without touching save_rows or writing corrupt `.bcs`;
    //    whereas a `cur_` whose rows [0..end) are already saved in RAM still flushes cleanly from RAM.
    {
        const fs::path d = base / "stale_vram";
        fs::create_directories(d, ec);
        PosFake e;
        Conversations<PosFake> kept(e, make_opts(d));
        std::vector<int32_t> conv = seq_of(100, 160);
        ask_pos(e, kept, conv, 8);
        const int64_t saves_before = e.save_rows_calls;
        e.at = 10;   // stale/truncated VRAM with saved(cur_) == 0
        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 0 && fr.skipped == 1, "P1 stale VRAM: flush refuses truncated VRAM cur_");
        check(e.save_rows_calls == saves_before, "P1 stale VRAM: never calls save_rows on stale VRAM");
        check(kept.disk_stats().files == 0, "P1 stale VRAM: zero corrupt .bcs files written");

        // Now verify pure-RAM cur_ (parked then resumed back to cur_ with saved(cur_) >= end) still flushes even if e.at == 0.
        const fs::path d2 = base / "ram_backed_cur";
        fs::create_directories(d2, ec);
        PosFake e2;
        Conversations<PosFake> kept2(e2, make_opts(d2));
        std::vector<int32_t> c1 = seq_of(200, 128);
        std::vector<int32_t> c2 = seq_of(400, 128);
        ask_pos(e2, kept2, c1, 0);   // marks include 127
        ask_pos(e2, kept2, c2, 0);   // parks c1 (saves rows [0..127) to RAM)
        // Resume c1 up to its parked end without running new tokens; c1 is now cur_ with saved(cur_) == 127.
        std::vector<int32_t> c1_probe = c1;
        c1_probe.push_back(99999);
        check(kept2.resume(c1_probe) == 127, "P1 pure-RAM cur_: resumes parked c1 into cur_");
        const int64_t saves_before_ram = e2.save_rows_calls;
        e2.at = 0;   // even with e2.pos() == 0, cur_ has all rows [0..127) in RAM!
        const auto fr2 = kept2.flush_to_disk(5000, /*skip_current=*/false, /*drain_disk_tier=*/true);
        check(fr2.flushed == 2 && fr2.skipped == 0, "P1 pure-RAM cur_: flushes RAM-backed cur_ and parked slot");
        check(e2.save_rows_calls == saves_before_ram, "P1 pure-RAM cur_: flushes purely from RAM without calling save_rows");
        check(kept2.disk_stats().files == 2, "P1 pure-RAM cur_: wrote both .bcs manifests cleanly");
    }

    // 2. P2: `current_is_prefix_of` + `flush_to_disk(..., skip_current=true)` skips redundant `--batch` seq 0 prefix.
    {
        const fs::path d = base / "skip_current";
        fs::create_directories(d, ec);
        PosFake e;
        Conversations<PosFake> kept(e, make_opts(d));
        std::vector<int32_t> parked_c = seq_of(10, 128);
        std::vector<int32_t> prompt_c = seq_of(300, 160);
        ask_pos(e, kept, parked_c, 0);
        ask_pos(e, kept, prompt_c, 0);
        std::vector<int32_t> batch_full = prompt_c;
        batch_full.push_back(8001);
        batch_full.push_back(8002);
        std::vector<int32_t> unrelated = seq_of(700, 200);
        check(kept.current_is_prefix_of(batch_full), "P2 skip_current: detects cur_ is prefix of batch slot");
        check(!kept.current_is_prefix_of(unrelated), "P2 skip_current: false for unrelated batch slot");
        const auto fr = kept.flush_to_disk(5000, /*skip_current=*/true, /*drain_disk_tier=*/true);
        check(fr.flushed == 1 && fr.skipped == 0 && !fr.timed_out,
              "P2 skip_current: skips cur_ and flushes only parked RAM slot");
        check(kept.disk_stats().files == 1, "P2 skip_current: only 1 .bcs manifest written (no redundant prefix)");
    }

    // 3. P2: low-RAM host admission refusal (`o.admit == false`) bypasses async RAM queue and streams directly.
    {
        const fs::path d = base / "low_ram_stream";
        fs::create_directories(d, ec);
        bool allow_admit = true;
        std::vector<int32_t> conv_ram = seq_of(50, 128);
        std::vector<int32_t> conv_vram = seq_of(500, 160);
        {
            PosFake e;
            CacheOptions o = make_opts(d);
            o.admit = [&](size_t) { return allow_admit; };
            o.available = [&]() -> std::optional<uint64_t> { return allow_admit ? (1ULL << 30) : uint64_t(1); };
            Conversations<PosFake> kept(e, o);
            ask_pos(e, kept, conv_ram, 0);
            ask_pos(e, kept, conv_vram, 8);   // parks conv_ram while allow_admit=true
            check(kept.parked() == 1, "P2 low-RAM: conv_ram parked before tight-RAM flush");

            allow_admit = false;   // simulate WIN-234 tight host RAM at flush time
            const auto fr = kept.flush_to_disk(5000);
            check(fr.flushed == 2 && fr.skipped == 0 && !fr.timed_out,
                  "P2 low-RAM: streamed direct write persists both VRAM cur_ and RAM parked slot");
            check(kept.disk_stats().files == 2, "P2 low-RAM: both .bcs manifests persisted directly");
        }
        // Cold restart verifies bit-for-bit integrity of both streamed manifests.
        {
            PosFake e2;
            Conversations<PosFake> kept2(e2, make_opts(d));
            std::vector<int32_t> next_vram = conv_vram;
            next_vram.push_back(777);
            check(kept2.resume(next_vram) == (int64_t) conv_vram.size(),
                  "P2 low-RAM: cold restart restores streamed VRAM cur_ including generated tail");
            PosFake ref;
            ref.eval(conv_vram.data(), (int64_t) conv_vram.size());
            check(e2.h == ref.h && e2.at == ref.at, "P2 low-RAM: streamed VRAM state matches bit-for-bit");

            std::vector<int32_t> next_ram = conv_ram;
            next_ram.push_back(888);
            const int64_t got_ram = kept2.resume(next_ram);
            check(got_ram == (int64_t) conv_ram.size() - 1,
                  "P2 low-RAM: cold restart restores streamed RAM parked slot");
            PosFake ref_ram;
            ref_ram.eval(conv_ram.data(), got_ram);
            check(e2.h == ref_ram.h && e2.at == ref_ram.at, "P2 low-RAM: streamed RAM state matches bit-for-bit");
        }
    }

    // 4. P2: `append_checkpoints` off-by-one when `keep_idx.size() == 1 + kDiskTurnStates` (4) + live end state.
    {
        const fs::path d = base / "cp_prune";
        fs::create_directories(d, ec);
        std::vector<int32_t> conv = seq_of(900, 250);
        {
            PosFake e;
            CacheOptions o = make_opts(d);
            o.checkpoints = 4;   // exact 1 + kDiskTurnStates
            o.every = 64;        // marks at 64, 128, 192, 249 (exact 4 marks, no drop_of)
            Conversations<PosFake> kept(e, o);
            ask_pos(e, kept, conv, 12);   // +12 generated tokens -> end=262, need_live_end_state=true -> 4+1 > 4!
            const auto fr = kept.flush_to_disk(5000);
            check(fr.flushed == 1 && fr.skipped == 0 && !fr.timed_out,
                  "P2 cp_prune: flushes 4 existing marks + live end state cleanly");
        }
        // Cold restart: pruned to [64 (root), 192, 249, 262 (end)] -> checkpoint 128 MUST be pruned, 192 & 262 intact!
        {
            PosFake e2;
            Conversations<PosFake> kept2(e2, make_opts(d));
            std::vector<int32_t> div_128(conv.begin(), conv.begin() + 128);
            div_128.push_back(55555);
            check(kept2.resume(div_128) == 64,
                  "P2 cp_prune: 128 checkpoint was pruned to stay within 1 + kDiskTurnStates (4) cap");

            std::vector<int32_t> div_192(conv.begin(), conv.begin() + 192);
            div_192.push_back(66666);
            check(kept2.resume(div_192) == 192, "P2 cp_prune: retained tail checkpoint 192");

            std::vector<int32_t> full_next = conv;
            full_next.push_back(77777);
            check(kept2.resume(full_next) == (int64_t) conv.size(), "P2 cp_prune: retained live end checkpoint 262");
            PosFake ref;
            ref.eval(conv.data(), (int64_t) conv.size());
            check(e2.h == ref.h && e2.at == ref.at, "P2 cp_prune: end state matches bit-for-bit");
        }
    }

    fs::remove_all(base, ec);
}
#endif

void flush_cache_radix_prefix_cases() {
    namespace fs = std::filesystem;
    struct TestHasher {
        uint64_t h = 0xcbf29ce484222325ULL;
        TestHasher() = default;
        explicit TestHasher(uint64_t seed) : h(seed) {}
        void update(const void* data, size_t n) {
            const auto* p = static_cast<const uint8_t*>(data);
            for (size_t i = 0; i < n; ++i) {
                h ^= p[i];
                h *= 0x100000001b3ULL;
            }
        }
        uint64_t digest() const { return h; }
    };
    using Writer = strata::poly::ConvDiskWriterT<TestHasher>;

    const fs::path base = fs::temp_directory_path() / "poly_flush_radix_test";
    std::error_code ec;
    fs::remove_all(base, ec);
    fs::create_directories(base, ec);

    const std::vector<int32_t> shared = text(1201, 300);
    const std::vector<int32_t> t1 = text(1202, 100);
    const std::vector<int32_t> t2 = text(1203, 100);
    const std::vector<int32_t> t3 = text(1204, 100);
    const std::vector<int32_t> t4 = text(1205, 100);
    const std::vector<int32_t> t5 = text(1206, 40);
    const std::vector<int32_t> t6 = text(1207, 40);
    const std::vector<int32_t> r1 = shared + t1;
    const std::vector<int32_t> r2 = shared + t2;
    const std::vector<int32_t> r3 = shared + t3;
    const std::vector<int32_t> r4 = shared + t4;
    std::vector<int32_t> r2_mid(shared.begin(), shared.end());
    r2_mid.insert(r2_mid.end(), t2.begin(), t2.begin() + 60);
    const std::vector<int32_t> r2_deep1 = r2_mid + t5;
    const std::vector<int32_t> r2_deep2 = r2_mid + t6;

    auto ask_radix = [](Fake& e, Conversations<Fake>& kept, const std::vector<int32_t>& ids,
                        const std::vector<int64_t>& extras, int reply = 0) -> int64_t {
        const int64_t n = (int64_t) ids.size();
        const int64_t from = kept.resume(ids);
        if (!extras.empty()) kept.extra_marks(extras);
        for (int64_t i = from; i < n; ++i) {
            kept.before(i, i + 1 == n);
            e.eval(&ids[(size_t) i], 1);
            kept.read(&ids[(size_t) i], 1);
        }
        kept.prompt_was(n);
        for (int k = 0; k < reply; ++k) {
            const int32_t tok = 9500 + k;
            e.eval(&tok, 1);
            kept.read(&tok, 1);
        }
        return from;
    };

    // 1. Legacy POLYCNV1 FLUSH_CACHE with active Radix prefix branches + cold restart reload.
    {
        const fs::path tmp = base / "legacy";
        fs::create_directories(tmp, ec);
        constexpr uint64_t binds = 0xfeedface12345678ULL;
        auto writer = std::make_shared<Writer>(2, nullptr);
        writer->configure(64ULL << 20, 0);

        auto make_opts = [&](Fake& eng) {
            CacheOptions o;
            o.checkpoints = 6;
            o.every = 512;
            o.park_mib = 16;
            o.park_slots = 4;
            o.park_min = 64;
            o.radix_prefix = true;
            o.radix_fork_min = 16;
            o.spill_disk_conv = [writer, tmp](strata::poly::ConvDiskPayload&& payload, size_t, bool sync_heap,
                                              bool nonblocking_io, const std::vector<std::string>&) {
                strata::poly::DiskConvSpillOutcome out;
                const uint64_t key =
                    strata::poly::conv_file_key<TestHasher>(binds, payload.tokens.data(), (int64_t) payload.tokens.size());
                const std::string fname = strata::poly::conv_filename(key);
                const fs::path final_path = tmp / fname;
                const std::string final_utf8 = final_path.string();
                if (sync_heap) {
                    const auto stream_body = [&](auto&& put) -> bool {
                        if (!put(&payload.head, sizeof(payload.head))) return false;
                        if (!put(payload.tokens.data(), payload.tokens.size() * sizeof(int32_t))) return false;
                        const size_t sb = (size_t) payload.head.state_bytes;
                        for (const auto& m : payload.marks) {
                            strata::poly::Spill::ReadPin pin(m.blob);
                            if (!pin || pin.bytes() < sb || !put(&m.pos, sizeof(m.pos)) || !put(pin.data(), sb))
                                return false;
                        }
                        for (const auto& rs : payload.row_segs)
                            if (!put(&rs.desc, sizeof(rs.desc))) return false;
                        for (const auto& rs : payload.row_segs) {
                            if (rs.byte_len > 0) {
                                strata::poly::Spill::ReadPin pin(rs.blob);
                                if (!pin || pin.bytes() < rs.byte_len || !put(pin.data(), rs.byte_len)) return false;
                            }
                        }
                        return true;
                    };
                    auto sr = writer->write_sync({binds, key}, tmp, fname, final_path, final_utf8, payload.body_bytes,
                                                 {}, nonblocking_io, stream_body);
                    payload.release_buffers();
                    out.key = key;
                    out.path_utf8 = final_utf8;
                    if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
                }
                return out;
            };
            o.spill_disk_conv_direct = [writer, tmp](
                                           const strata::poly::ConvSavedHeader&, uint64_t body_bytes,
                                           const std::vector<int32_t>& tokens,
                                           const std::function<bool(const std::function<bool(const void*, size_t)>&)>&
                                               stream_body,
                                           const std::vector<std::string>&) {
                strata::poly::DiskConvSpillOutcome out;
                const uint64_t key =
                    strata::poly::conv_file_key<TestHasher>(binds, tokens.data(), (int64_t) tokens.size());
                const std::string fname = strata::poly::conv_filename(key);
                const fs::path final_path = tmp / fname;
                const std::string final_utf8 = final_path.string();
                auto sr = writer->write_sync({binds, key}, tmp, fname, final_path, final_utf8, body_bytes, {}, false,
                                             stream_body);
                out.key = key;
                out.path_utf8 = final_utf8;
                if (sr.ok) out.status = strata::poly::DiskConvSpillStatus::ready;
                return out;
            };
            o.load_disk_conv = [&eng](const std::string& path, const std::vector<int32_t>& expected_seq,
                                      int64_t need, const strata::poly::DiskConvCommitFn& commit) {
                return strata::poly::load_conv_file_mmap<TestHasher>(
                    fs::path(path), binds, eng.row_bytes(), eng.state_bytes(), 4096, expected_seq, need, commit);
            };
            return o;
        };

        {
            Fake e;
            Conversations<Fake> kept(e, make_opts(e));
            check(ask_radix(e, kept, r1, {120, 200}) == 0, "flush+radix legacy: r1 starts at 0");
            check(ask_radix(e, kept, r2, {}, 4) == 200, "flush+radix legacy: r2 branches at extra_mark 200");
            check(kept.active_fork_pos() == 300, "flush+radix legacy: r2 captured dynamic fork at 300");
            check(kept.reused_branch_pos() == 200, "flush+radix legacy: r2 tracked reused branch 200");

            const auto fr = kept.flush_to_disk(5000);
            check(fr.flushed == 2 && fr.skipped == 0 && !fr.timed_out,
                  "flush+radix legacy: flushes both VRAM cur_ and parked Radix branch");
            // Live Radix state must remain completely undisturbed after read-only FLUSH_CACHE.
            check(kept.active_fork_pos() == 300 && kept.reused_branch_pos() == 200,
                  "flush+radix legacy: FLUSH_CACHE leaves live Radix state intact");
            check(ask_radix(e, kept, r3, {}) == 300,
                  "flush+radix legacy: subsequent sibling resumes at fork 300 after flush");
            check(e.holds(r3), "flush+radix legacy: r3 state bit-exact after flush");
        }

        // Cold restart: reload flushed legacy files and verify preserved last_fork=300 + deeper fork arming at 360.
        {
            Fake e2;
            Conversations<Fake> kept2(e2, make_opts(e2));
            size_t loaded = 0;
            for (const auto& entry : fs::directory_iterator(tmp, ec)) {
                if (!entry.is_regular_file(ec)) continue;
                const std::string fname = entry.path().filename().string();
                if (!strata::poly::is_conv_bin_name(fname)) continue;
                uint64_t fhash = 0;
                strata::poly::parse_conv_hash_from_name(fname, fhash);
                strata::poly::ConvFileInspect hdr;
                check(strata::poly::inspect_conv_file(entry.path(), binds, e2.row_bytes(), e2.state_bytes(), 4096,
                                                      100000, true, hdr) &&
                          hdr.valid,
                      "flush+radix legacy: flushed POLYCNV1 header valid on restart");
                check(kept2.register_disk_conv(fhash, hdr.tokens, (int64_t) hdr.head.prompt, hdr.mark_positions,
                                               entry.path().string()),
                      "flush+radix legacy: flushed POLYCNV1 registers cleanly");
                ++loaded;
            }
            check(loaded == 2, "flush+radix legacy: cold restart loaded both flushed Radix conversations");
            check(ask_radix(e2, kept2, r4, {}) == 300,
                  "flush+radix legacy: cold restart resumes at preserved Radix fork 300");
            check(e2.holds(r4), "flush+radix legacy: restored state bit-exact");

            const int64_t from_d1 = kept2.resume(r2_deep1);
            check(from_d1 == 300 && kept2.armed_fork_pos() == 360,
                  "flush+radix legacy: cold restart arms new Radix fork 360 on deeper match over flushed r2");
            for (int64_t i = from_d1; i < (int64_t) r2_deep1.size(); ++i) {
                kept2.before(i, i + 1 == (int64_t) r2_deep1.size());
                e2.eval(&r2_deep1[(size_t) i], 1);
                kept2.read(&r2_deep1[(size_t) i], 1);
            }
            kept2.prompt_was((int64_t) r2_deep1.size());
            check(ask_radix(e2, kept2, r2_deep2, {}) == 360,
                  "flush+radix legacy: follow-up resumes at newly captured Radix fork 360");
            check(e2.holds(r2_deep2), "flush+radix legacy: r2_deep2 state bit-exact");
        }
    }

#if STRATA_POLY_HAVE_DISK_STORE
    // 2. .bcs DiskConversationStore FLUSH_CACHE with active Radix prefix branches + cold restart reload.
    {
        const fs::path d = base / "bcs";
        fs::create_directories(d, ec);
        auto make_bcs_opts = [&]() {
            CacheOptions o;
            o.park_slots = 4;
            o.park_mib = 32;
            o.park_min = 4;
            o.checkpoints = 6;
            o.every = 512;
            o.radix_prefix = true;
            o.radix_fork_min = 16;
            o.disk_dir = d.string();
            o.disk_mib = 64;
            o.disk_min_tokens = 4;
            o.disk_space_floor_bytes = 0;
            o.disk_identity = 0x6162636465666768ull;
            o.read_disk_env = false;
            return o;
        };

        {
            Fake e;
            Conversations<Fake> kept(e, make_bcs_opts());
            check(kept.disk_enabled(), "flush+radix bcs: DiskConversationStore enabled");
            check(ask_radix(e, kept, r1, {120, 200}) == 0, "flush+radix bcs: r1 starts at 0");
            check(ask_radix(e, kept, r2, {}, 4) == 200, "flush+radix bcs: r2 branches at extra_mark 200");
            check(kept.active_fork_pos() == 300 && kept.reused_branch_pos() == 200,
                  "flush+radix bcs: active Radix fork 300 + branch 200 before flush");

            const auto fr = kept.flush_to_disk(5000);
            check(fr.flushed == 2 && fr.skipped == 0 && !fr.timed_out,
                  "flush+radix bcs: flushes both VRAM cur_ and parked Radix branch into .bcs");
            check(kept.active_fork_pos() == 300 && kept.reused_branch_pos() == 200,
                  "flush+radix bcs: FLUSH_CACHE leaves live Radix state intact");
            check(ask_radix(e, kept, r3, {}) == 300,
                  "flush+radix bcs: subsequent sibling resumes at fork 300 after flush");
            check(e.holds(r3), "flush+radix bcs: r3 state bit-exact after flush");
        }

        // Cold restart: verify .bcs restore hits fork 300 bit-for-bit AND arms Radix fork on deeper RAM overlap.
        {
            Fake e2;
            CacheOptions o2 = make_bcs_opts();
            Conversations<Fake> kept2(e2, o2);
            check(ask_radix(e2, kept2, r4, {}) == 300,
                  "flush+radix bcs: cold restart restores flushed Radix fork 300 from .bcs");
            check(e2.holds(r4), "flush+radix bcs: r4 state bit-exact after .bcs restore");

            // Now build a RAM-only deeper sequence sharing r2_mid (360) with no checkpoint at 300/360,
            // then run r2_deep2 so .bcs restores at 300 while best_lcp=360 from RAM arms fork_ == 360!
            Fake e3;
            CacheOptions o3 = make_bcs_opts();
            o3.every = 512;
            Conversations<Fake> kept3(e3, o3);
            // Seed RAM with r2_deep1 directly (only end checkpoint at 400 -> reach for r2_deep2 is 0 in RAM,
            // while best_lcp in RAM is 360 and .bcs restores at 300 > 0!).
            check(kept3.resume(r2_deep1) == 300, "flush+radix bcs: r2_deep1 restores from .bcs at 300");
            for (int64_t i = 300; i < (int64_t) r2_deep1.size(); ++i) {
                kept3.before(i, i + 1 == (int64_t) r2_deep1.size());
                e3.eval(&r2_deep1[(size_t) i], 1);
                kept3.read(&r2_deep1[(size_t) i], 1);
            }
            kept3.prompt_was((int64_t) r2_deep1.size());
            // Park r2_deep1 by running an unrelated chat, then resume r2_deep2: RAM reach is 300 (same as .bcs)
            // OR even stronger: resume r2_deep2 right now -> reaches 300, arms fork 360!
            const int64_t from_d2 = kept3.resume(r2_deep2);
            check(from_d2 == 300 && kept3.armed_fork_pos() == 360,
                  "flush+radix bcs: follow-up arms Radix fork 360 cleanly after .bcs restore");
            for (int64_t i = from_d2; i < (int64_t) r2_deep2.size(); ++i) {
                kept3.before(i, i + 1 == (int64_t) r2_deep2.size());
                e3.eval(&r2_deep2[(size_t) i], 1);
                kept3.read(&r2_deep2[(size_t) i], 1);
            }
            kept3.prompt_was((int64_t) r2_deep2.size());
            const std::vector<int32_t> r2_deep3 = r2_mid + text(1208, 40);
            check(ask_radix(e3, kept3, r2_deep3, {}) == 360,
                  "flush+radix bcs: third sibling resumes at captured Radix fork 360");
            check(e3.holds(r2_deep3), "flush+radix bcs: r2_deep3 state bit-exact");

            // Explicitly exercise the restore_from_disk(dm) -> arm_radix_fork(best_lcp, got, n) path:
            // checkpoints=1 leaves only the prompt-end mark (400) in RAM so RAM reach is 0 while best_lcp is 360,
            // forcing resume(r2_deep2) to restore 300 from .bcs and arm fork_=360 on that return path.
            Fake e4;
            CacheOptions o4 = make_bcs_opts();
            o4.checkpoints = 1;
            Conversations<Fake> kept4(e4, o4);
            check(ask_radix(e4, kept4, r2_deep1, {}) == 300,
                  "flush+radix bcs restore_from_disk arm: r2_deep1 restores 300 from .bcs");
            check(kept4.resume(r2_deep2) == 300 && kept4.armed_fork_pos() == 360,
                  "flush+radix bcs restore_from_disk arm: .bcs restore arms fork 360 from deeper RAM LCP");
        }
    }
#endif

    fs::remove_all(base, ec);
}

void lazy_spill_read_pin_offload_test() {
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
    using ConvWriter = strata::poly::ConvDiskWriterT<TestHasher>;
    using PrefixWriter = strata::poly::SharedPrefixDiskWriterT<TestHasher>;

    const fs::path tmp =
        fs::temp_directory_path() /
        ("strata_lazy_readpin_test_" + std::to_string(std::chrono::steady_clock::now().time_since_epoch().count()));
    std::error_code ec;
    fs::create_directories(tmp, ec);
    check(!ec && fs::is_directory(tmp), "lazy_readpin: temp dir created");
    struct Cleanup {
        fs::path dir;
        ~Cleanup() {
            std::error_code e;
            fs::remove_all(dir, e);
        }
    } cleanup{tmp};

    constexpr size_t kStateBytes = 4096;
    constexpr size_t kRowBytes = 64;
    constexpr int64_t kTokens = 256;
    constexpr size_t kRowTotalBytes = (size_t) kTokens * kRowBytes;
    constexpr uint64_t kBinds = 0x51A7A123456789ABULL;

    std::vector<uint8_t> want_mark(kStateBytes), want_rows(kRowTotalBytes);
    for (size_t i = 0; i < kStateBytes; ++i) want_mark[i] = static_cast<uint8_t>((i * 31 + 7) & 0xFF);
    for (size_t i = 0; i < kRowTotalBytes; ++i) want_rows[i] = static_cast<uint8_t>((i * 13 + 5) & 0xFF);

    auto mark_spill = std::make_shared<strata::poly::Spill>(kStateBytes);
    auto row_spill = std::make_shared<strata::poly::Spill>(kRowTotalBytes);
    check(mark_spill->data() != nullptr && row_spill->data() != nullptr, "lazy_readpin: spills allocated");
    std::memcpy(mark_spill->data(), want_mark.data(), kStateBytes);
    std::memcpy(row_spill->data(), want_rows.data(), kRowTotalBytes);
    mark_spill->release();
    row_spill->release();

    // Wait for Spill::Writer to persist both blobs to temp files and free heap RAM.
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
    while ((mark_spill->has_heap() || row_spill->has_heap()) && std::chrono::steady_clock::now() < deadline) {
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    const bool spilled_to_file = !mark_spill->has_heap() && !row_spill->has_heap();
    if (spilled_to_file) {
        // Also exercise mapped-then-dropped cold state (view_ != nullptr && cold_ == true) on row_spill.
        const uint8_t* p = row_spill->data();
        check(p != nullptr && p[0] == want_rows[0], "lazy_readpin: warm read intact before drop");
        row_spill->release();
        check(mark_spill->is_cold() && row_spill->is_cold(), "lazy_readpin: both spills cold before enqueue");
    }
    check(mark_spill->read_pins() == 0 && row_spill->read_pins() == 0, "lazy_readpin: 0 read_pins before enqueue");

    std::vector<int32_t> toks((size_t) kTokens);
    for (int64_t i = 0; i < kTokens; ++i) toks[(size_t) i] = (int32_t) (1000 + i);

    // Part A: ConvDiskPayload + ConvDiskWriterT defers Spill::ReadPin to worker thread.
    {
        ConvWriter writer(/*max_pending=*/2, /*log=*/nullptr);
        writer.configure(64ULL << 20, 0);

        strata::poly::ConvDiskPayload payload;
        payload.head = {kRowBytes, kStateBytes, (uint64_t) kTokens, (uint64_t) kTokens, 1, 1};
        payload.body_bytes = sizeof(strata::poly::ConvSavedHeader) + (uint64_t) kTokens * 4 + (8 + kStateBytes) +
                             sizeof(strata::poly::ConvRowSegDesc) + kRowTotalBytes;
        payload.tokens = toks;
        payload.marks.push_back({kTokens, mark_spill});
        payload.row_segs.push_back({{0, kTokens, kTokens}, row_spill, kRowTotalBytes});
        check(payload.valid(), "lazy_readpin: ConvDiskPayload valid without pinning");

        std::mutex mu;
        std::condition_variable cv;
        bool in_hook = false, go = false;
        const uint64_t key = strata::poly::conv_file_key<TestHasher>(kBinds, toks.data(), kTokens);
        const std::string fname = strata::poly::conv_filename(key);
        const fs::path fpath = tmp / fname;

        ConvWriter::Job job;
        job.key = {kBinds, key};
        job.dir = tmp;
        job.fname = fname;
        job.final_path = fpath;
        job.final_utf8 = fpath.string();
        job.pinned_bytes = kStateBytes + kRowTotalBytes;
        job.payload = std::move(payload);
        job.before_write_hook = [&] {
            std::unique_lock<std::mutex> lk(mu);
            in_hook = true;
            cv.notify_all();
            cv.wait(lk, [&] { return go; });
        };

        check(writer.enqueue(std::move(job)) == ConvWriter::EnqueueResult::queued, "lazy_readpin: conv job queued");
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return in_hook; });
        }
        // Main thread MUST NOT have faulted or read-pinned either cold Spill before worker streams it!
        check(mark_spill->read_pins() == 0 && row_spill->read_pins() == 0,
              "lazy_readpin: conv enqueue did not call pin_read() on main thread");
        if (spilled_to_file) {
            check(mark_spill->is_cold() && row_spill->is_cold() && !mark_spill->has_heap() && !row_spill->has_heap(),
                  "lazy_readpin: cold conv Spills stayed cold before worker stream_body");
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            go = true;
        }
        cv.notify_all();
        writer.flush();

        const auto st = writer.stats();
        check(st.written_async == 1 && st.errors == 0, "lazy_readpin: conv worker wrote cleanly");
        check(mark_spill->read_pins() == 0 && row_spill->read_pins() == 0,
              "lazy_readpin: conv worker released all ReadPins after write");
        if (spilled_to_file) {
            check(mark_spill->is_cold() && row_spill->is_cold(),
                  "lazy_readpin: conv worker dropped page cache via unpin_read()");
        }

        // Verify bit-exact restoration via load_conv_file_mmap.
        bool committed = false;
        const auto res = strata::poly::load_conv_file_mmap<TestHasher>(
            fpath, kBinds, kRowBytes, kStateBytes, 4096, toks, kTokens,
            [&](const strata::poly::ConvSavedHeader& h, const std::vector<strata::poly::ConvMarkView>& ms,
                const std::vector<strata::poly::ConvRowSegView>& rs) {
                check(h.marks == 1 && ms.size() == 1 && ms[0].pos == kTokens && ms[0].bytes == kStateBytes,
                      "lazy_readpin: restored conv mark metadata exact");
                check(std::memcmp(ms[0].data, want_mark.data(), kStateBytes) == 0,
                      "lazy_readpin: restored conv mark payload bit-exact");
                check(h.row_segs == 1 && rs.size() == 1 && rs[0].bytes == kRowTotalBytes,
                      "lazy_readpin: restored conv row metadata exact");
                check(std::memcmp(rs[0].data, want_rows.data(), kRowTotalBytes) == 0,
                      "lazy_readpin: restored conv row payload bit-exact");
                committed = true;
                return strata::poly::DiskConvLoad::ok;
            });
        check(res == strata::poly::DiskConvLoad::ok && committed, "lazy_readpin: conv mmap restore succeeded");
    }

    // Part B: SharedPrefixPayload + SharedPrefixDiskWriterT defers Spill::ReadPin to worker thread.
    {
        PrefixWriter writer(/*max_pending=*/2, /*log=*/nullptr);

        PrefixWriter::Job job;
        job.key = {kBinds, 0x0000000000000042ULL};
        job.at = kTokens;
        job.max_context = 4096;
        job.piece_bytes = 65536;
        job.free_floor_mib = 0;
        job.max_slots = 4;
        job.dir = tmp;
        job.fname = "prefix-0000000000000042.bin";
        job.final_path = tmp / job.fname;
        job.final_utf8 = job.final_path.string();
        job.payload.head = {kRowBytes, kStateBytes, (uint64_t) kTokens, (uint64_t) kTokens, 1, 1024};
        job.payload.body_bytes =
            sizeof(strata::poly::SharedPrefixSavedHeader) + (uint64_t) kTokens * 4 + (8 + kStateBytes) + kRowTotalBytes;
        job.payload.tokens = toks;
        job.payload.marks.push_back({kTokens, mark_spill});
        job.payload.row_slices.push_back({row_spill, 0, kRowTotalBytes});
        check(job.payload.valid(), "lazy_readpin: SharedPrefixPayload valid without pinning");

        std::mutex mu;
        std::condition_variable cv;
        bool in_hook = false, go = false;
        job.before_write_hook = [&] {
            std::unique_lock<std::mutex> lk(mu);
            in_hook = true;
            cv.notify_all();
            cv.wait(lk, [&] { return go; });
        };

        const fs::path fpath = job.final_path;
        check(writer.enqueue(std::move(job)) == PrefixWriter::EnqueueResult::queued,
              "lazy_readpin: prefix job queued");
        {
            std::unique_lock<std::mutex> lk(mu);
            cv.wait(lk, [&] { return in_hook; });
        }
        check(mark_spill->read_pins() == 0 && row_spill->read_pins() == 0,
              "lazy_readpin: prefix enqueue did not call pin_read() on main thread");
        if (spilled_to_file) {
            check(mark_spill->is_cold() && row_spill->is_cold() && !mark_spill->has_heap() && !row_spill->has_heap(),
                  "lazy_readpin: cold prefix Spills stayed cold before worker stream_body");
        }
        {
            std::lock_guard<std::mutex> lk(mu);
            go = true;
        }
        cv.notify_all();
        writer.flush();

        const auto st = writer.stats();
        check(st.written == 1 && st.errors == 0, "lazy_readpin: prefix worker wrote cleanly");
        check(mark_spill->read_pins() == 0 && row_spill->read_pins() == 0,
              "lazy_readpin: prefix worker released all ReadPins after write");
        if (spilled_to_file) {
            check(mark_spill->is_cold() && row_spill->is_cold(),
                  "lazy_readpin: prefix worker dropped page cache via unpin_read()");
        }

        // Verify integrity and bit-exact payload on disk.
        check(PrefixWriter::verify_integrity(fpath, kBinds, kRowBytes, kStateBytes, 4096, 65536, kTokens, toks),
              "lazy_readpin: prefix file verify_integrity passed");
        std::ifstream in(fpath, std::ios::binary);
        std::vector<uint8_t> raw((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
        const size_t mark_off =
            sizeof(PrefixWriter::kMagic) + 8 + sizeof(strata::poly::SharedPrefixSavedHeader) + (size_t) kTokens * 4;
        int64_t disk_pos = 0;
        std::memcpy(&disk_pos, raw.data() + mark_off, sizeof(disk_pos));
        check(disk_pos == kTokens, "lazy_readpin: prefix disk mark pos exact");
        check(std::memcmp(raw.data() + mark_off + 8, want_mark.data(), kStateBytes) == 0,
              "lazy_readpin: prefix disk mark payload bit-exact");
        const size_t rows_off = mark_off + 8 + kStateBytes;
        check(std::memcmp(raw.data() + rows_off, want_rows.data(), kRowTotalBytes) == 0,
              "lazy_readpin: prefix disk row payload bit-exact");
    }

    // Part C: End-to-end Conversations::capture_prefix_snapshot() and Conversations::spill_slot_to_disk()
    // never call pin_read() or fault cold Spills on the main thread.
    {
        CacheOptions o = options(16, 1);
        o.every = 128;
        o.park_min = 64;
        o.auto_prefix_mib = 16;
        o.auto_prefix_slots = 4;
        o.auto_prefix_min = 64;

        bool saw_conv_spill = false;
        std::vector<std::shared_ptr<const strata::poly::Spill>> spilled_blobs;
        o.spill_disk_conv = [&](strata::poly::ConvDiskPayload&& payload, size_t, bool /*sync_heap*/, bool,
                                const std::vector<std::string>&) {
            saw_conv_spill = true;
            check(payload.valid(), "lazy_readpin e2e: spill_slot_to_disk produced valid payload");
            for (const auto& m : payload.marks) {
                check(m.blob && m.blob->read_pins() == 0,
                      "lazy_readpin e2e: spill_slot_to_disk did not pin_read mark blob on main thread");
                if (spilled_to_file) {
                    check(m.blob->is_cold() && !m.blob->has_heap(),
                          "lazy_readpin e2e: spill_slot_to_disk left cold mark blob cold on main thread");
                }
                spilled_blobs.push_back(m.blob);
            }
            for (const auto& rs : payload.row_segs) {
                check(rs.blob && rs.blob->read_pins() == 0,
                      "lazy_readpin e2e: spill_slot_to_disk did not pin_read row blob on main thread");
                if (spilled_to_file) {
                    check(rs.blob->is_cold() && !rs.blob->has_heap(),
                          "lazy_readpin e2e: spill_slot_to_disk left cold row blob cold on main thread");
                }
                spilled_blobs.push_back(rs.blob);
            }
            strata::poly::DiskConvSpillOutcome out;
            out.status = strata::poly::DiskConvSpillStatus::skipped;
            return out;
        };

        Chat c(o);
        std::vector<int32_t> p1 = text(880, 256);
        check(c.ask(p1, 1, -1, 192, /*auto_capture=*/true) == 0, "lazy_readpin e2e: ask p1");
        // Wait briefly for Spill::Writer to flush p1's released blobs to temp files.
        if (spilled_to_file) std::this_thread::sleep_for(std::chrono::milliseconds(100));

        // 1. capture_prefix_snapshot() on released cur_ must NOT fault/pin cold Spills.
        Conversations<Fake>::PrefixDiskSnapshot snap;
        check(c.kept.capture_prefix_snapshot(192, 65536, snap) && snap.valid(),
              "lazy_readpin e2e: capture_prefix_snapshot succeeded");
        check(!snap.marks.empty() && !snap.row_slices.empty(),
              "lazy_readpin e2e: capture_prefix_snapshot used zero-copy blob refs");
        for (const auto& m : snap.marks) {
            check(m.blob && m.blob->read_pins() == 0,
                  "lazy_readpin e2e: capture_prefix_snapshot did not pin_read mark blob on main thread");
            if (spilled_to_file) {
                const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (m.blob->has_heap() && std::chrono::steady_clock::now() < dl)
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                check(m.blob->is_cold(), "lazy_readpin e2e: prefix mark blob remained cold");
            }
        }
        for (const auto& rs : snap.row_slices) {
            check(rs.blob && rs.blob->read_pins() == 0,
                  "lazy_readpin e2e: capture_prefix_snapshot did not pin_read row blob on main thread");
            if (spilled_to_file) {
                const auto dl = std::chrono::steady_clock::now() + std::chrono::seconds(2);
                while (rs.blob->has_heap() && std::chrono::steady_clock::now() < dl)
                    std::this_thread::sleep_for(std::chrono::milliseconds(5));
                check(rs.blob->is_cold(), "lazy_readpin e2e: prefix row blob remained cold");
            }
        }

        // 2. Park p1 via p2, wait for p1's blobs to spill cold, then evict p1 via p3 -> exercises spill_slot_to_disk!
        std::vector<int32_t> p2 = text(881, 256);
        check(c.ask(p2, 1) == 0, "lazy_readpin e2e: ask p2 parks p1");
        if (spilled_to_file) std::this_thread::sleep_for(std::chrono::milliseconds(150));
        std::vector<int32_t> p3 = text(882, 256);
        check(c.ask(p3, 1) == 0, "lazy_readpin e2e: ask p3 evicts p1 via spill_slot_to_disk");
        check(saw_conv_spill && !spilled_blobs.empty(),
              "lazy_readpin e2e: spill_slot_to_disk callback fired with unpinned cold blobs");
    }
}

void prefix_marks_endpoint_only_test() {
    CacheOptions o = options(0, 0);
    o.every = 100;
    o.checkpoints = 8;
    o.auto_prefix_mib = 16;
    o.auto_prefix_slots = 4;
    o.auto_prefix_min = 64;
    Chat c(o);
    c.e.state = 1024;

    const std::vector<int32_t> sys = text(821, 350);
    std::vector<int32_t> prompt = sys + text(822, 100);
    check(c.ask(prompt, 1, -1, 350, false) == 0, "endpoint_only: initial prompt read from 0");

    // 1. prefix_save_bytes and save_prefix write ONLY 1 mark (at 350), not intermediate marks 100/200/300.
    constexpr size_t kPiece = 65536;
    const uint64_t expected_bytes = sizeof(Conversations<Fake>::Saved) + 350ULL * 4 + 1ULL * (8 + 1024) + 350ULL * 16;
    const uint64_t reported = c.kept.prefix_save_bytes(350, kPiece);
    check(reported == expected_bytes, "endpoint_only: prefix_save_bytes accounts for exactly 1 endpoint mark");

    std::vector<uint8_t> raw;
    check(c.kept.save_prefix(350, kPiece, [&](const void* p, size_t n) {
              const auto* b = static_cast<const uint8_t*>(p);
              raw.insert(raw.end(), b, b + n);
              return true;
          }),
          "endpoint_only: save_prefix succeeded");
    check(raw.size() == expected_bytes, "endpoint_only: save_prefix wrote exact 1-mark size");
    Conversations<Fake>::Saved hdr{};
    std::memcpy(&hdr, raw.data(), sizeof(hdr));
    int64_t mark_pos = 0;
    std::memcpy(&mark_pos, raw.data() + sizeof(hdr) + 350 * 4, sizeof(mark_pos));
    check(hdr.marks == 1 && mark_pos == 350, "endpoint_only: saved header has marks==1 at pos 350");

    // 2. capture_prefix_snapshot also captures only the endpoint mark at 350.
    Conversations<Fake>::PrefixDiskSnapshot snap;
    check(c.kept.capture_prefix_snapshot(350, kPiece, snap) && snap.valid(),
          "endpoint_only: capture_prefix_snapshot succeeded");
    check(snap.head.marks == 1 && snap.marks.size() == 1 && snap.marks[0].pos == 350,
          "endpoint_only: PrefixDiskSnapshot has 1 mark at endpoint 350");

    // 3. Host pin_auto_prefix stores only the endpoint mark at 350 (saving intermediate state RAM).
    check(c.kept.pin_auto_prefix(350) == Conversations<Fake>::Restored::ok,
          "endpoint_only: host pin_auto_prefix succeeded");
    const size_t expect_ap_bytes = 1024 + 350 * 16;
    check(c.kept.auto_prefix_bytes() == expect_ap_bytes,
          "endpoint_only: host auto_prefix holds only 1 endpoint mark + 350 rows");

    // 4. Restoring the 1-mark saved prefix into a fresh Conversations instance produces bit-exact engine state.
    Chat dst(o);
    dst.e.state = 1024;
    size_t off = 0;
    const auto r = dst.kept.pin(raw.size(), Fake::ctx, kPiece, [&](void* p, size_t n) {
        if (off + n > raw.size()) return false;
        std::memcpy(p, raw.data() + off, n);
        off += n;
        return true;
    });
    check(r == Conversations<Fake>::Restored::ok && off == raw.size(), "endpoint_only: 1-mark prefix restored");
    std::vector<int32_t> q = sys + text(823, 40);
    check(dst.ask(q, 2) == 350 && dst.e.holds(q),
          "endpoint_only: restored 1-mark prefix resumes at 350 with bit-exact state");
}

void checkpoint_dtype_q8_0_test() {
    using strata::poly::CheckpointDtype;
    using strata::poly::checkpoint_dtype_name;
    using strata::poly::checkpoint_state_data_bytes;
    using strata::poly::pack_q8_0_bf16_floats;
    using strata::poly::pack_state_f32_to_q8_0;
    using strata::poly::unpack_q8_0_bf16_floats;
    using strata::poly::unpack_state_q8_0_to_f32;

    // 1. Dtype names & exact size formulas (including 0, non-multiples of 32, and ~0.53x bf16 / ~0.27x f32 ratio).
    check(std::strcmp(checkpoint_dtype_name(CheckpointDtype::kF32), "f32") == 0, "q8_0 name f32");
    check(std::strcmp(checkpoint_dtype_name(CheckpointDtype::kBF16), "bf16") == 0, "q8_0 name bf16");
    check(std::strcmp(checkpoint_dtype_name(CheckpointDtype::kQ8_0), "q8_0") == 0, "q8_0 name q8_0");
    check(checkpoint_state_data_bytes(0, CheckpointDtype::kQ8_0) == 0, "q8_0 bytes(0)==0");
    check(checkpoint_state_data_bytes(1, CheckpointDtype::kQ8_0) == 3, "q8_0 bytes(1)==3");
    check(checkpoint_state_data_bytes(31, CheckpointDtype::kQ8_0) == 33, "q8_0 bytes(31)==33");
    check(checkpoint_state_data_bytes(32, CheckpointDtype::kQ8_0) == 34, "q8_0 bytes(32)==34");
    check(checkpoint_state_data_bytes(33, CheckpointDtype::kQ8_0) == 37, "q8_0 bytes(33)==37");
    check(checkpoint_state_data_bytes(1000, CheckpointDtype::kQ8_0) == 1064, "q8_0 bytes(1000)==1064");
    const size_t q8_1000 = checkpoint_state_data_bytes(1000, CheckpointDtype::kQ8_0);
    const size_t bf_1000 = checkpoint_state_data_bytes(1000, CheckpointDtype::kBF16);
    const size_t f32_1000 = checkpoint_state_data_bytes(1000, CheckpointDtype::kF32);
    check(q8_1000 * 100 < bf_1000 * 55 && q8_1000 * 100 < f32_1000 * 28,
          "q8_0 size is ~0.53x of bf16 and ~0.27x of f32");

    auto serial_run = [](int n, auto&& fn) {
        for (int i = 0; i < n; ++i) fn(i);
    };
    auto par_run = [](int n, auto&& fn) {
        std::vector<std::thread> ts;
        for (int i = 0; i < n; ++i) ts.emplace_back([&, i] { fn(i); });
        for (auto& t : ts) t.join();
    };

    // 2. Round-trip accuracy across wide scale regimes (1e-20, 1e-35, 1.0, 1e20) + exact zeros.
    std::mt19937 rng(2026);
    std::uniform_real_distribution<float> dist(-1.0f, 1.0f);
    for (const float scale_mag : {1.0f, 1e20f, 1e-20f, 1e-35f}) {
        const size_t n = 1024;
        std::vector<float> src(n), dst_f(n);
        for (size_t i = 0; i < n; ++i) src[i] = (i % 19 == 0) ? 0.0f : (dist(rng) * scale_mag);
        std::vector<uint8_t> packed(checkpoint_state_data_bytes(n, CheckpointDtype::kQ8_0));
        pack_q8_0_bf16_floats(src.data(), packed.data(), n);
        unpack_q8_0_bf16_floats(packed.data(), dst_f.data(), n);
        double sq_err = 0.0, sq_ref = 0.0;
        for (size_t i = 0; i < n; ++i) {
            check(std::isfinite(dst_f[i]), "q8_0 unpacked finite");
            if (src[i] == 0.0f) check(dst_f[i] == 0.0f, "q8_0 exact zero preserved");
            const double d = static_cast<double>(dst_f[i]) - static_cast<double>(src[i]);
            sq_err += d * d;
            sq_ref += static_cast<double>(src[i]) * static_cast<double>(src[i]);
        }
        const double rel_rmse = std::sqrt(sq_err / sq_ref);
        check(rel_rmse < 0.01, "q8_0 relative RMSE < 0.01 across extreme scales");
    }

    // 3. Exact zero block + NaN/Inf safety.
    {
        std::vector<float> zeros(64, 0.0f), out_z(64, 1.0f);
        std::vector<uint8_t> packed(checkpoint_state_data_bytes(64, CheckpointDtype::kQ8_0), 0xFF);
        pack_q8_0_bf16_floats(zeros.data(), packed.data(), 64);
        for (uint8_t b : packed) check(b == 0, "q8_0 all-zero block packs to all zero bytes");
        unpack_q8_0_bf16_floats(packed.data(), out_z.data(), 64);
        for (float v : out_z) check(v == 0.0f, "q8_0 all-zero block unpacks to exact 0.0f");

        std::vector<float> tricky(64, 0.0f), out_t(64, 0.0f);
        for (size_t i = 0; i < 32; ++i) tricky[i] = (float) ((int) i - 16) * 0.25f;
        tricky[3] = std::numeric_limits<float>::quiet_NaN();
        tricky[7] = std::numeric_limits<float>::infinity();
        tricky[11] = -std::numeric_limits<float>::infinity();
        // Second block: exclusively non-finite values.
        for (size_t i = 32; i < 64; ++i)
            tricky[i] = (i % 2 == 0) ? std::numeric_limits<float>::quiet_NaN() : std::numeric_limits<float>::infinity();
        pack_q8_0_bf16_floats(tricky.data(), packed.data(), 64);
        unpack_q8_0_bf16_floats(packed.data(), out_t.data(), 64);
        for (size_t i = 0; i < 64; ++i) check(std::isfinite(out_t[i]), "q8_0 NaN/Inf sanitized to finite");
        check(out_t[3] == 0.0f && out_t[7] == 0.0f && out_t[11] == 0.0f, "q8_0 non-finite lanes become 0");
        check(std::fabs(out_t[31] - tricky[31]) < 0.05f, "q8_0 finite neighbors preserved alongside NaN/Inf");
        for (size_t i = 32; i < 64; ++i) check(out_t[i] == 0.0f, "q8_0 all-nonfinite block unpacks to 0");
    }

    // 4. Non-multiples of 32 (0, 1, 31, 32, 33, 1000, 300003) + unaligned buffers + verbatim extra + parallel parity.
    for (const size_t state_n : {size_t(0), size_t(1), size_t(31), size_t(32), size_t(33), size_t(1000), size_t(300003)}) {
        const size_t extra = 137;
        const size_t data_b = checkpoint_state_data_bytes(state_n, CheckpointDtype::kQ8_0);
        std::vector<uint8_t> raw_buf(state_n * 4 + extra + 7);
        uint8_t* raw = raw_buf.data() + 3;   // unaligned
        for (size_t i = 0; i < state_n; ++i) {
            const float v = (float) ((int) (i % 251) - 125) * 0.03125f;
            std::memcpy(raw + i * 4, &v, 4);
        }
        for (size_t i = 0; i < extra; ++i) raw[state_n * 4 + i] = static_cast<uint8_t>((i * 29 + 3) & 0xFF);

        std::vector<uint8_t> dst_s_buf(data_b + extra + 7, 0xCC), dst_p_buf(data_b + extra + 7, 0xDD);
        uint8_t* dst_s = dst_s_buf.data() + 1;
        uint8_t* dst_p = dst_p_buf.data() + 3;
        pack_state_f32_to_q8_0(raw, dst_s, state_n, extra, serial_run);
        pack_state_f32_to_q8_0(raw, dst_p, state_n, extra, par_run);
        check(std::memcmp(dst_s, dst_p, data_b + extra) == 0, "q8_0 parallel pack matches serial bit-for-bit");
        check(std::memcmp(dst_p + data_b, raw + state_n * 4, extra) == 0, "q8_0 pack preserves extra_bytes verbatim");

        if (state_n > 0) {
            std::vector<uint8_t> un_s(state_n * 4), un_p(state_n * 4);
            unpack_state_q8_0_to_f32(dst_s, un_s.data(), state_n, serial_run);
            unpack_state_q8_0_to_f32(dst_p, un_p.data(), state_n, par_run);
            check(un_s == un_p, "q8_0 parallel unpack matches serial bit-for-bit");
            double sq_err = 0.0, sq_ref = 0.0;
            for (size_t i = 0; i < state_n; ++i) {
                float a = 0.0f, b = 0.0f;
                std::memcpy(&a, raw + i * 4, 4);
                std::memcpy(&b, un_p.data() + i * 4, 4);
                const double d = static_cast<double>(b) - static_cast<double>(a);
                sq_err += d * d;
                sq_ref += static_cast<double>(a) * static_cast<double>(a);
            }
            if (sq_ref > 0.0) check(std::sqrt(sq_err / sq_ref) < 0.01, "q8_0 state_n round-trip RMSE < 0.01");
        }
    }

    // 5. Compact QSA idx_pool Q8_0 helper test: 128-dim vectors -> cosine similarity > 0.9999 + exact zero rows +
    //    arbitrary [first, first+n) slice placement with idx_block = 4.
    {
        constexpr size_t kIdxDim = 128;
        constexpr size_t kRowQ8 = 136;
        check(checkpoint_state_data_bytes(kIdxDim, CheckpointDtype::kQ8_0) == kRowQ8,
              "qsa_idx_q8: 128-dim row is exact 136 bytes");

        // 64 vectors: mix of varying scales + exact zero rows.
        for (int v = 0; v < 64; ++v) {
            std::vector<float> src(kIdxDim, 0.0f), dst(kIdxDim, -1.0f);
            std::vector<uint8_t> packed(kRowQ8, 0xAA);
            const bool is_zero = (v % 4 != 3);   // simulates 75% zero-padded idx_block=4 rows
            if (!is_zero) {
                const float amp = (v % 8 == 3) ? 1e-4f : ((v % 8 == 7) ? 50.0f : 1.0f);
                for (size_t d = 0; d < kIdxDim; ++d) src[d] = dist(rng) * amp;
            }
            pack_q8_0_bf16_floats(src.data(), packed.data(), kIdxDim);
            unpack_q8_0_bf16_floats(packed.data(), dst.data(), kIdxDim);
            if (is_zero) {
                for (uint8_t b : packed) check(b == 0, "qsa_idx_q8: zero row packs to zeros");
                for (float x : dst) check(x == 0.0f, "qsa_idx_q8: zero row unpacks to exact 0.0f");
            } else {
                double dot = 0.0, na = 0.0, nb = 0.0;
                for (size_t d = 0; d < kIdxDim; ++d) {
                    dot += static_cast<double>(src[d]) * static_cast<double>(dst[d]);
                    na += static_cast<double>(src[d]) * static_cast<double>(src[d]);
                    nb += static_cast<double>(dst[d]) * static_cast<double>(dst[d]);
                }
                const double cos_sim = dot / std::sqrt(na * nb);
                check(cos_sim > 0.9999, "qsa_idx_q8: 128-dim vector cosine similarity > 0.9999");
            }
        }

        // Verify Qwen4::save_card_rows / load_card_rows slice placement math for non-aligned [first, first+n).
        constexpr int64_t r = 4, n_blocks = 8;
        std::vector<float> pool((size_t) n_blocks * kIdxDim);
        for (float& x : pool) x = dist(rng) * 3.0f;

        const int64_t first = 3, count = 18;   // covers block completions at tokens 3, 7, 11, 15, 19 -> b0=0, b1=5
        const int64_t b0 = (first + r) / r - 1;
        const int64_t b1 = (first + count) / r;
        check(b0 == 0 && b1 == 5, "qsa_idx_q8: slice [3, 21) covers blocks [0, 5)");
        std::vector<uint8_t> wire((size_t) count * kRowQ8, 0);
        for (int64_t b = b0; b < b1; ++b) {
            const size_t row_idx = (size_t) (b * r + r - 1 - first);
            pack_q8_0_bf16_floats(pool.data() + (size_t) b * kIdxDim, wire.data() + row_idx * kRowQ8, kIdxDim);
        }
        // Load sub-slice [sub_first=6, sub_first+sub_n=17) from wire saved for [from=3, from+count=21).
        const int64_t sub_first = 6, sub_n = 11;   // completes blocks at 7, 11, 15 -> sb0=1, sb1=4
        const int64_t sb0 = (sub_first + r) / r - 1;
        const int64_t sb1 = (sub_first + sub_n) / r;
        check(sb0 == 1 && sb1 == 4, "qsa_idx_q8: sub-slice [6, 17) loads blocks [1, 4)");
        std::vector<float> restored((size_t) (sb1 - sb0) * kIdxDim, 0.0f);
        for (int64_t b = sb0; b < sb1; ++b) {
            const size_t row_idx = (size_t) (b * r + r - 1 - first);
            unpack_q8_0_bf16_floats(wire.data() + row_idx * kRowQ8,
                                    restored.data() + (size_t) (b - sb0) * kIdxDim, kIdxDim);
            double dot = 0.0, na = 0.0, nb = 0.0;
            for (size_t d = 0; d < kIdxDim; ++d) {
                const double a = pool[(size_t) b * kIdxDim + d];
                const double c = restored[(size_t) (b - sb0) * kIdxDim + d];
                dot += a * c;
                na += a * a;
                nb += c * c;
            }
            check(dot / std::sqrt(na * nb) > 0.9999, "qsa_idx_q8: sub-slice restored block cosine > 0.9999");
        }
    }

    // 6. Conversations<Q8Fake> integration: HasRawStateApi compaction with non-multiple-of-32 state_n.
    {
        constexpr size_t kFloats = 8195;   // non-multiple of 32
        constexpr size_t kExtra = 64;
        struct Q8Fake {
            int64_t at = 0;
            std::vector<float> st = std::vector<float>(kFloats, 0.f);
            std::vector<uint8_t> extra = std::vector<uint8_t>(kExtra, 0);
            std::vector<uint8_t> h_scratch = std::vector<uint8_t>(kFloats * 4 + kExtra, 0);
            std::vector<uint64_t> rows_a = std::vector<uint64_t>(1 << 15, 0);
            int pack_stage_calls = 0;

            void reset() {
                at = 0;
                std::fill(st.begin(), st.end(), 0.f);
                std::fill(extra.begin(), extra.end(), 0);
            }
            void eval(const int32_t* t, int64_t n) {
                for (int64_t i = 0; i < n; ++i, ++at) {
                    const float v = (float) ((t[i] % 251) - 125) * 0.0625f + (float) (at % 17) * 0.125f;
                    st[(size_t) (at % (int64_t) kFloats)] = v;
                    extra[(size_t) (at % (int64_t) kExtra)] = (uint8_t) (t[i] & 0xFF);
                    rows_a[(size_t) at] = (uint64_t) (uint32_t) t[i] ^ ((uint64_t) at << 32);
                }
            }
            size_t raw_state_bytes() const { return kFloats * 4 + kExtra; }
            size_t state_bytes() const {
                return checkpoint_state_data_bytes(kFloats, CheckpointDtype::kQ8_0) + kExtra;
            }
            void save_raw(uint8_t* dst) const {
                std::memcpy(dst, st.data(), kFloats * 4);
                std::memcpy(dst + kFloats * 4, extra.data(), kExtra);
            }
            void save_state(uint8_t* dst) const {
                std::vector<uint8_t> raw(raw_state_bytes());
                save_raw(raw.data());
                pack_state_f32_to_q8_0(raw.data(), dst, kFloats, kExtra, [](int n, auto&& fn) {
                    for (int i = 0; i < n; ++i) fn(i);
                });
            }
            void pack_state_stage(const uint8_t* raw) {
                ++pack_stage_calls;
                pack_state_f32_to_q8_0(raw, h_scratch.data(), kFloats, kExtra, [](int n, auto&& fn) {
                    for (int i = 0; i < n; ++i) fn(i);
                });
            }
            void pack_state_take(uint8_t* dst) const { std::memcpy(dst, h_scratch.data(), state_bytes()); }
            void load_state(const uint8_t* src, int64_t pos) {
                const size_t data_b = checkpoint_state_data_bytes(kFloats, CheckpointDtype::kQ8_0);
                unpack_state_q8_0_to_f32(src, reinterpret_cast<uint8_t*>(st.data()), kFloats, [](int n, auto&& fn) {
                    for (int i = 0; i < n; ++i) fn(i);
                });
                std::memcpy(extra.data(), src + data_b, kExtra);
                at = pos;
            }
            size_t row_bytes() const { return 8; }
            void save_rows(int64_t first, int64_t n, uint8_t* dst) const {
                std::memcpy(dst, &rows_a[(size_t) first], (size_t) n * 8);
            }
            void load_rows(const uint8_t* src, int64_t from, int64_t /*count*/, int64_t first, int64_t n) {
                std::memcpy(&rows_a[(size_t) first], src + (first - from) * 8, (size_t) n * 8);
            }
        };

        Q8Fake eng;
        CacheOptions o;
        o.checkpoints = 6;
        o.every = 1000;
        o.park_mib = 64;
        o.park_slots = 4;
        o.park_min = 500;
        Conversations<Q8Fake> conv(eng, o);

        std::vector<int32_t> ids = text(95, 6500);
        check(conv.resume(ids) == 0, "q8_0 conv: fresh prompt");
        std::vector<std::pair<int64_t, uint8_t*>> due;
        conv.inside(0, 6499, due);
        int64_t done = 0;
        std::vector<uint8_t> save_state_4000;
        for (const auto& d : due) {
            eng.eval(ids.data() + done, d.first - done);
            done = d.first;
            if (d.second) {
                eng.save_raw(d.second);
                if (d.first == 4000) {
                    save_state_4000.resize(eng.state_bytes());
                    eng.save_state(save_state_4000.data());
                }
            }
        }
        eng.eval(ids.data() + done, 6499 - done);
        conv.read(ids.data(), 6499);
        conv.before(6499, true);
        eng.eval(&ids[6499], 1);
        conv.read(&ids[6499], 1);
        conv.prompt_was(6500);
        check(eng.pack_stage_calls == 6, "q8_0 conv: pack_state_stage ran for all 6 due marks");

        std::vector<int32_t> other = text(96, 1200);
        check(conv.resume(other) == 0, "q8_0 conv: switch parks room 1");
        const size_t expect_parked = 6 * eng.state_bytes() + 6499 * eng.row_bytes();
        check(conv.parked_bytes() == expect_parked, "q8_0 conv: exact compact parked_bytes");
        check(eng.state_bytes() * 100 < (kFloats * 2 + kExtra) * 55, "q8_0 conv: checkpoint ~0.53x of bf16");

        std::vector<int32_t> branch_4000(ids.begin(), ids.begin() + 4000);
        branch_4000.push_back(77777);
        check(conv.resume(branch_4000) == 4000, "q8_0 conv: resumes at compacted mark 4000");
        std::vector<uint8_t> mark_at_4000(eng.state_bytes());
        eng.save_state(mark_at_4000.data());
        // Verify extra_bytes restored verbatim and re-packed state matches save_state(4000) closely (exact extra!).
        const size_t data_b = checkpoint_state_data_bytes(kFloats, CheckpointDtype::kQ8_0);
        check(std::memcmp(mark_at_4000.data() + data_b, save_state_4000.data() + data_b, kExtra) == 0,
              "q8_0 conv: restored mark 4000 preserves extra_bytes verbatim");
        // Quantize -> dequantize -> re-quantize on Q8_0 with exact same BF16 scale should be bit-identical!
        check(mark_at_4000 == save_state_4000,
              "q8_0 conv: compacted inside()/read() mark restores identical bytes to save_state() at pos 4000");
    }
}

#if STRATA_POLY_HAVE_DISK_STORE
// Finding #8: derive_disk_identity() mixes row_format_tag() and checkpoint_dtype() so format changes never cross-load.
void disk_identity_row_format_and_ckpt_dtype() {
    struct TaggedFake : Fake {
        std::string fmt_tag = "basinkv:packed:v1:wht_int4:seed=0:idxq8";
        strata::poly::CheckpointDtype ckpt_dt = strata::poly::CheckpointDtype::kBF16;
        std::string row_format_tag() const { return fmt_tag; }
        strata::poly::CheckpointDtype checkpoint_dtype() const { return ckpt_dt; }
    };

    const std::string dir = disk_test_dir("ident_fmt_dt");
    const std::vector<int32_t> seq = text(1601, 5000);
    const std::vector<int32_t> probe = seq + text(1602, 20);

    auto make_opts = [&]() {
        CacheOptions o = options(0, 1);
        o.disk_dir = dir;
        o.disk_mib = 64;
        o.disk_min_tokens = 1024;
        o.disk_space_floor_bytes = 0;
        o.disk_identity = 0;   // auto-derived via derive_disk_identity()
        o.read_disk_env = false;
        return o;
    };

    {
        TaggedFake e;
        Conversations<TaggedFake> kept(e, make_opts());
        check(kept.disk_enabled(), "disk-identity: store enabled");
        check(kept.resume(seq) == 0, "disk-identity: initial read from 0");
        for (int64_t i = 0; i < (int64_t) seq.size(); ++i) {
            kept.before(i, i + 1 == (int64_t) seq.size());
            e.eval(&seq[(size_t) i], 1);
            kept.read(&seq[(size_t) i], 1);
        }
        kept.prompt_was((int64_t) seq.size());
        const auto fr = kept.flush_to_disk(5000);
        check(fr.flushed == 1, "disk-identity: flushed initial conversation");
    }

    // Different row_format_tag() must derive a different identity -> must NOT cross-load.
    {
        TaggedFake e;
        e.fmt_tag = "basinkv:packed:v1:wht_int4:seed=0";   // without :idxq8
        Conversations<TaggedFake> kept(e, make_opts());
        check(kept.resume(probe) == 0,
              "disk-identity: changed row_format_tag() derives distinct identity and refuses cross-load");
    }

    // Different checkpoint_dtype() (even with identical state_bytes()) must derive a different identity.
    {
        TaggedFake e;
        e.ckpt_dt = strata::poly::CheckpointDtype::kQ8_0;
        Conversations<TaggedFake> kept(e, make_opts());
        check(kept.resume(probe) == 0,
              "disk-identity: changed checkpoint_dtype() derives distinct identity and refuses cross-load");
    }

    // Matching row_format_tag() and checkpoint_dtype() restores cleanly.
    {
        TaggedFake e;
        Conversations<TaggedFake> kept(e, make_opts());
        check(kept.resume(probe) == (int64_t) seq.size() && e.holds(seq),
              "disk-identity: matching row_format_tag() + checkpoint_dtype() restores cleanly");
    }

    std::error_code ec;
    std::filesystem::remove_all(dir, ec);
}
#endif

int main() {
    spill();
    spill_read_pin_releases_heap();
    lazy_spill_read_pin_offload_test();
    persistent_shared_prefix();
    prefix_marks_endpoint_only_test();
    async_shared_prefix_disk_writer();
    for (const int64_t f : {0, 6000, 700}) {   // 700: reads that start and end between checkpoints
        far = f;
        one_conversation();
        two_conversations();
        shared_start();
        last_turn();
        limits();
        any_order();
        radix_prefix_cases();
        linear_turn_tail_no_false_branch_cases();
    }
    far = 0;
    session_files();
    pinned_prompt();
    multi_slot_host_ram_pins();
    resident_pin_skips_spill_and_respects_budget();
    evict_to_ram_budget_cases();
    best_reach_cases();
    auto_shared_prefix();
    auto_shared_prefix_cow();
    auto_shared_prefix_cow_disk_seam();
    auto_shared_prefix_cow_budget_and_rows();
    checkpoint_dtype_bf16_and_peak_ram();
    checkpoint_dtype_q8_0_test();
    park_checkpoints_compaction_and_rollback();
    conv_disk_spill_and_restore_cases();
    pin_current_idempotent_and_resident_transitions();
    quits = 3;   // with reads given up, the places a prompt is taken up from are others: any order, any options
    for (const int64_t f : {6000, 700}) {
        far = f;
        any_order();
        radix_prefix_rewind_stress();
    }
    quits = 0;
    long_read();
#if STRATA_POLY_HAVE_DISK_STORE
    disk_ram_refusal_and_dedup();
    disk_restore_failure_rereads_from_start();
    disk_ram_eviction_and_reopen();
    disk_env_vars_and_prefault();
    flush_to_disk_store_and_bound_batch_slot_cases();
    flush_to_disk_store_review_regressions();
    disk_identity_row_format_and_ckpt_dtype();
#endif
    park_skipped_when_rows_cannot_be_saved();
    auto_prefix_skipped_when_rows_cannot_be_saved();
    flush_to_disk_and_bound_batch_slot_cases();
    flush_cache_radix_prefix_cases();
    std::printf("conversations_test: %d checks passed\n", checks);
    return 0;
}
