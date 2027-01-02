// src/poly/duplex_session_test.cpp - host-only unit tests for duplex_session.{hpp,cpp} and omni_wire.hpp.
#include "duplex_session.hpp"
#include "omni_wire.hpp"
#include "pos3d_map.hpp"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#ifndef _WIN32
#include <unistd.h>
#endif

namespace {

using namespace strata::poly;

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

std::string percent_encode_path(const std::string& p) {
    static constexpr char kHex[] = "0123456789ABCDEF";
    std::string out;
    for (unsigned char c : p) {
        if ((c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') || (c >= '0' && c <= '9') ||
            c == '/' || c == '\\' || c == '.' || c == '-' || c == '_' || c == '~') {
            out.push_back(static_cast<char>(c));
        } else {
            out.push_back('%');
            out.push_back(kHex[c >> 4]);
            out.push_back(kHex[c & 0xF]);
        }
    }
    return out;
}

struct SveRecordSpec {
    int32_t n = 0;
    int32_t nx = 0;
    int32_t ny = 0;
    std::vector<float> payload;
};

bool write_sve1_file(const std::filesystem::path& path, int32_t n_embd, const std::vector<SveRecordSpec>& recs) {
    std::FILE* f = std::fopen(path.string().c_str(), "wb");
    if (!f) return false;
    bool ok = true;
    for (const auto& r : recs) {
        const int32_t hdr[5] = {0x31455653, r.n, r.nx, r.ny, n_embd};
        if (std::fwrite(hdr, sizeof(int32_t), 5, f) != 5) ok = false;
        if (!r.payload.empty() && std::fwrite(r.payload.data(), sizeof(float), r.payload.size(), f) != r.payload.size()) {
            ok = false;
        }
    }
    if (std::fclose(f) != 0) ok = false;
    return ok;
}

std::vector<std::string> split_lines(const std::string& text) {
    std::vector<std::string> lines;
    std::istringstream iss(text);
    std::string line;
    while (std::getline(iss, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        lines.push_back(line);
    }
    return lines;
}

/// Deterministic host-only mock backend exercising the exact `DuplexSession` <-> `Engine` contract.
class MockDuplexBackend final : public DuplexBackend {
public:
    int vocab = 256;
    int embd = 16;
    int ctx = 512;
    int max_eval_rows = 128;
    size_t state_sz = 32;
    bool supports_sees = true;
    bool isolate_images_in_whole = false;
    std::string detach_err;
    bool stopped = false;
    int stop_after_evals = -1;
    int throw_on_eval_call = -1;
    bool fail_compact = false;
    std::string compact_err = "mock compact failed";
    int compact_calls = 0;
    bool enable_fast_snaps = false;
    bool fail_fast_load = false;
    int fast_save_calls = 0;
    int fast_load_calls = 0;
    int fast_release_calls = 0;
    int slow_save_calls = 0;
    int slow_load_calls = 0;
    std::vector<std::vector<uint8_t>> fast_slots;
    std::vector<int> fast_save_slot_history;

    int64_t cur_pos = 0;
    Pos3dMap p3d;
    std::vector<DuplexImageSpan> cur_images;
    std::vector<std::vector<DuplexImageSpan>> seen_images_during_eval;
    std::vector<std::vector<float>> seen_img_first_vals;
    std::vector<int> eval_chunk_sizes;
    std::vector<bool> eval_want_logits;
    std::vector<int32_t> all_fed_tokens;
    int reset_calls = 0;
    int detach_calls = 0;

    bool cap_hidden = false;
    bool hidden_ok = false;
    std::vector<float> hidden_vec;
    std::vector<float> cur_logits;
    std::vector<uint8_t> gdn_state;
    int32_t scripted_next_tok = 7;
    std::vector<int32_t> scripted_argmax_seq;
    size_t scripted_idx = 0;

    MockDuplexBackend() : cur_logits(static_cast<size_t>(vocab), 0.0f), gdn_state(state_sz, 0u) {}

    int n_vocab() const override { return vocab; }
    int n_embd() const override { return embd; }
    int max_context() const override { return ctx; }
    int max_rows() const override { return max_eval_rows; }
    int64_t whole(int64_t at, int64_t m) const override {
        if (!isolate_images_in_whole) return m;
        for (const auto& im : cur_images) {
            if (at >= im.at + im.n) continue;
            if (at < im.at) return std::min<int64_t>(m, im.at - at);
            if (at != im.at) throw std::logic_error("whole: mid-image start");
            return im.n;
        }
        return m;
    }
    int64_t pos() const override { return cur_pos; }
    size_t state_bytes() const override { return state_sz; }
    bool sees() const override { return supports_sees; }

    void reset() override {
        ++reset_calls;
        cur_pos = 0;
        hidden_ok = false;
        gdn_state.assign(state_sz, 0u);
    }

    void clear_pos3d() override { p3d.clear(); }
    void append_pos3d(Pos3dSpan span) override { p3d.append(std::move(span)); }
    void truncate_pos3d(int64_t new_pos) override { p3d.truncate(new_pos); }
    const Pos3dMap& pos3d_map() const override { return p3d; }

    void set_images(const DuplexImageSpan* spans, int n) override {
        if (!spans || n <= 0) {
            cur_images.clear();
        } else {
            cur_images.assign(spans, spans + n);
        }
    }

    void set_capture_last_hidden(bool on) noexcept override {
        cap_hidden = on;
        if (!on) hidden_ok = false;
    }
    bool capture_last_hidden() const noexcept override { return cap_hidden; }
    bool last_hidden_valid() const noexcept override { return hidden_ok; }
    const float* last_hidden() const noexcept override { return hidden_ok ? hidden_vec.data() : nullptr; }
    void invalidate_last_hidden() noexcept override { hidden_ok = false; }

    void eval(const int32_t* tokens, int n, bool want_logits) override {
        hidden_ok = false;
        const int call_no = static_cast<int>(eval_chunk_sizes.size());
        if (throw_on_eval_call >= 0 && call_no == throw_on_eval_call) {
            throw std::runtime_error("simulated eval failure");
        }
        eval_chunk_sizes.push_back(n);
        eval_want_logits.push_back(want_logits);
        seen_images_during_eval.push_back(cur_images);
        std::vector<float> first_vals;
        for (const auto& sp : cur_images) {
            first_vals.push_back(sp.rows ? sp.rows[0] : -999.0f);
        }
        seen_img_first_vals.push_back(std::move(first_vals));

        for (int i = 0; i < n; ++i) {
            all_fed_tokens.push_back(tokens[i]);
            // Update mock GDN state deterministically from (pos, token)
            const uint8_t mix = static_cast<uint8_t>((cur_pos * 13 + tokens[i] * 7 + 1) & 0xFF);
            for (size_t b = 0; b < gdn_state.size(); ++b) {
                gdn_state[b] = static_cast<uint8_t>(gdn_state[b] ^ static_cast<uint8_t>(mix + b));
            }
            ++cur_pos;
        }
        if (want_logits) {
            cur_logits.assign(static_cast<size_t>(vocab), 0.0f);
            int32_t fav = scripted_next_tok;
            if (scripted_idx < scripted_argmax_seq.size()) fav = scripted_argmax_seq[scripted_idx++];
            fav = std::clamp(fav, 0, vocab - 1);
            cur_logits[static_cast<size_t>(fav)] = 10.0f;
            cur_logits[static_cast<size_t>((fav + 1) % vocab)] = 5.0f;

            if (cap_hidden) {
                hidden_vec.resize(static_cast<size_t>(embd));
                const int32_t last_tok = tokens[n - 1];
                for (int d = 0; d < embd; ++d) {
                    hidden_vec[static_cast<size_t>(d)] =
                        static_cast<float>(last_tok) * 100.0f + static_cast<float>(cur_pos) + static_cast<float>(d) * 0.25f;
                }
                hidden_ok = true;
            }
        }
        if (stop_after_evals > 0) {
            --stop_after_evals;
            if (stop_after_evals == 0) stopped = true;
        }
    }

    const float* logits() const override { return cur_logits.data(); }

    void save_state(uint8_t* dst) override {
        ++slow_save_calls;
        if (state_sz > 0) std::memcpy(dst, gdn_state.data(), state_sz);
    }

    void load_state(const uint8_t* src, int64_t pos) override {
        ++slow_load_calls;
        hidden_ok = false;
        if (src && state_sz > 0) std::memcpy(gdn_state.data(), src, state_sz);
        cur_pos = pos;
        p3d.truncate(pos);
    }

    bool save_state_slot_fast(int slot_idx, size_t bytes) override {
        if (!enable_fast_snaps || slot_idx < 0 || bytes != state_sz) return false;
        if (fast_slots.size() <= static_cast<size_t>(slot_idx)) {
            fast_slots.resize(static_cast<size_t>(slot_idx) + 1u);
        }
        fast_slots[static_cast<size_t>(slot_idx)] = gdn_state;
        fast_save_slot_history.push_back(slot_idx);
        ++fast_save_calls;
        return true;
    }

    bool load_state_slot_fast(int slot_idx, int64_t pos) override {
        ++fast_load_calls;
        if (fail_fast_load || slot_idx < 0 || static_cast<size_t>(slot_idx) >= fast_slots.size() ||
            fast_slots[static_cast<size_t>(slot_idx)].size() != state_sz) {
            return false;
        }
        hidden_ok = false;
        gdn_state = fast_slots[static_cast<size_t>(slot_idx)];
        cur_pos = pos;
        p3d.truncate(pos);
        return true;
    }

    void release_fast_snap_slots() noexcept override {
        ++fast_release_calls;
        fast_slots.clear();
    }

    bool compact_kv(int64_t keep_prefix, int64_t drop_end, std::string& err) override {
        if (fail_compact) {
            err = compact_err;
            return false;
        }
        if (keep_prefix < 0 || drop_end <= keep_prefix || drop_end > cur_pos) {
            err = "SSLIDE range out of bounds";
            return false;
        }
        if (!p3d.can_compact(keep_prefix, drop_end)) {
            err = "SSLIDE boundary splits a 3D position span";
            return false;
        }
        p3d.compact(keep_prefix, drop_end);
        cur_pos = keep_prefix + (cur_pos - drop_end);
        hidden_ok = false;
        ++compact_calls;
        return true;
    }

    int32_t sample_token(const float* lg, int nv, const DuplexSampleParams& params, std::mt19937_64& rng) override {
        (void) params;
        (void) rng;
        int best = 0;
        float best_v = -INFINITY;
        for (int i = 0; i < nv; ++i) {
            if (lg[i] > best_v) {
                best_v = lg[i];
                best = i;
            }
        }
        return static_cast<int32_t>(best);
    }

    std::string detach_conversations() override {
        ++detach_calls;
        return detach_err;
    }

    bool is_stopped() const noexcept override { return stopped; }
};

struct WireHarness {
    MockDuplexBackend backend;
    std::mt19937_64 rng{12345u};
    std::FILE* fp = nullptr;
    long read_off = 0;
    std::unique_ptr<DuplexSession> sess;

    WireHarness() {
        fp = std::tmpfile();
        sess = std::make_unique<DuplexSession>(backend, rng, fp);
    }
    ~WireHarness() {
        sess.reset();
        if (fp) std::fclose(fp);
    }

    std::vector<std::string> send(const std::string& cmd) {
        const bool handled = sess->handle_command(cmd);
        check(handled, ("handle_command returned true for: " + cmd).c_str());
        std::fflush(fp);
        std::fseek(fp, 0, SEEK_END);
        const long end = std::ftell(fp);
        std::string chunk;
        if (end > read_off) {
            chunk.resize(static_cast<size_t>(end - read_off));
            std::fseek(fp, read_off, SEEK_SET);
            const size_t got = std::fread(chunk.data(), 1, chunk.size(), fp);
            chunk.resize(got);
            read_off = end;
        }
        return split_lines(chunk);
    }
};

void test_parsers_and_error_boundaries() {
    // Wire verb recognition
    check(DuplexSession::is_duplex_command("SOPEN"), "verb SOPEN");
    check(DuplexSession::is_duplex_command("SOPEN hidden=1"), "verb SOPEN with args");
    check(DuplexSession::is_duplex_command("SFEED 1,2,3"), "verb SFEED");
    check(DuplexSession::is_duplex_command("SSNAP u0"), "verb SSNAP");
    check(DuplexSession::is_duplex_command("SRESTORE u0"), "verb SRESTORE");
    check(DuplexSession::is_duplex_command("SGEN 16"), "verb SGEN");
    check(DuplexSession::is_duplex_command("SSLIDE keep=10 drop_end=50"), "verb SSLIDE");
    check(DuplexSession::is_duplex_command("SCLOSE"), "verb SCLOSE");
    check(!DuplexSession::is_duplex_command("SAVE /tmp/a"), "SAVE is not duplex");
    check(!DuplexSession::is_duplex_command("STOP"), "STOP is not duplex");
    check(!DuplexSession::is_duplex_command("SOPENX"), "SOPENX is not duplex");
    check(!DuplexSession::is_duplex_command("SSLIDEX keep=1 drop_end=2"), "SSLIDEX is not duplex");

    // SOPEN parser
    {
        SopenReq r;
        std::string err;
        check(parse_sopen("SOPEN", r, err) && !r.hidden && r.snap_slots == 2 && r.hidden_shm.empty(), "parse_sopen defaults");
        check(parse_sopen("SOPEN hidden=1 snap_slots=4 hidden_shm=/tmp/h.bin", r, err) &&
                  r.hidden && r.snap_slots == 4 && r.hidden_shm == "/tmp/h.bin",
              "parse_sopen full");
        check(!parse_sopen("SOPEN snap_slots=-1", r, err), "reject snap_slots=-1");
        check(!parse_sopen("SOPEN snap_slots=5", r, err), "reject snap_slots=5");
        check(!parse_sopen("SOPEN hidden=2", r, err), "reject hidden=2");
        check(!parse_sopen("SOPEN hidden_shm=", r, err), "reject empty hidden_shm");
        check(!parse_sopen("SOPEN bogus=1", r, err), "reject unknown SOPEN opt");
        check(!parse_sopen("SOPEN extra", r, err), "reject positional SOPEN arg");
    }

    // SFEED parser
    {
        SfeedReq r;
        std::string err;
        check(parse_sfeed("SFEED 1,2,3", 256, r, err) && r.ids.size() == 3 && !r.want_logits && r.pad == -1,
              "parse_sfeed bare ids");
        check(parse_sfeed("SFEED pos3d=inline:AAAA== emb=file:/tmp/a=b.sve pad=99 want_logits=1 snap=u0 1,99,2", 256, r, err) &&
                  r.pos3d == "inline:AAAA==" && r.emb == "file:/tmp/a=b.sve" && r.pad == 99 && r.want_logits &&
                  r.snap == "u0" && r.ids.size() == 3,
              "parse_sfeed full options with = inside values");
        check(!parse_sfeed("SFEED", 256, r, err), "reject empty SFEED");
        check(!parse_sfeed("SFEED want_logits=1", 256, r, err), "reject SFEED without ids");
        check(!parse_sfeed("SFEED emb=/tmp/x.sve 1,2", 256, r, err), "reject SFEED emb without pad");
        check(!parse_sfeed("SFEED 1,256", 256, r, err), "reject out-of-vocab id");
        check(!parse_sfeed("SFEED 1,-1", 256, r, err), "reject negative id");
        check(!parse_sfeed("SFEED 1,2,", 256, r, err), "reject trailing comma");
        check(!parse_sfeed("SFEED 1,2 want_logits=1", 256, r, err), "reject trailing tokens after ids");
        check(!parse_sfeed("SFEED want_logits=yes 1,2", 256, r, err), "reject non-01 want_logits");
    }

    // SSNAP / SRESTORE parsers
    {
        SsnapReq sn;
        SrestoreReq sr;
        std::string err;
        check(parse_ssnap("SSNAP unit_1", sn, err) && sn.tag == "unit_1", "parse_ssnap valid");
        check(!parse_ssnap("SSNAP", sn, err), "reject empty SSNAP");
        check(!parse_ssnap("SSNAP a b", sn, err), "reject multi-arg SSNAP");
        check(parse_srestore("SRESTORE unit_1", sr, err) && sr.tag == "unit_1", "parse_srestore valid");
        check(!parse_srestore("SRESTORE", sr, err), "reject empty SRESTORE");
        check(!parse_srestore("SRESTORE a b", sr, err), "reject multi-arg SRESTORE");
    }

    // SGEN parser
    {
        SgenReq g;
        std::string err;
        check(parse_sgen("SGEN 16 temperature=0.7 top_p=0.9 top_k=40 seed=42 stop=1,2 ban=3,4 hidden=1", 256, g, err) &&
                  g.max_new == 16 && std::fabs(g.temperature - 0.7f) < 1e-5f && std::fabs(g.top_p - 0.9f) < 1e-5f &&
                  g.top_k == 40 && g.has_seed && g.seed == 42u && g.stop == std::vector<int32_t>({1, 2}) &&
                  g.ban == std::vector<int32_t>({3, 4}) && g.has_hidden && g.hidden,
              "parse_sgen full");
        check(!parse_sgen("SGEN", 256, g, err), "reject empty SGEN");
        check(!parse_sgen("SGEN 0", 256, g, err), "reject max_new=0");
        check(!parse_sgen("SGEN -5", 256, g, err), "reject negative max_new");
        check(!parse_sgen("SGEN 4 temperature=-0.1", 256, g, err), "reject negative temperature");
        check(!parse_sgen("SGEN 4 top_p=0", 256, g, err), "reject top_p=0");
        check(!parse_sgen("SGEN 4 top_p=1.2", 256, g, err), "reject top_p>1");
        check(!parse_sgen("SGEN 4 top_k=-1", 256, g, err), "reject negative top_k");
        check(!parse_sgen("SGEN 4 stop=", 256, g, err), "reject empty stop");
        check(!parse_sgen("SGEN 4 ban=999", 256, g, err), "reject out-of-vocab ban");
        check(!parse_sgen("SGEN 4 hidden=2", 256, g, err), "reject hidden=2");
    }

    // SSLIDE parser
    {
        SslideReq sl;
        std::string err;
        check(parse_sslide("SSLIDE keep=0 drop_end=10", sl, err) && sl.keep == 0 && sl.drop_end == 10,
              "parse_sslide valid keep=0");
        check(parse_sslide("SSLIDE drop_end=250 keep=50", sl, err) && sl.keep == 50 && sl.drop_end == 250,
              "parse_sslide valid reversed order");
        check(!parse_sslide("SSLIDE", sl, err), "reject bare SSLIDE");
        check(!parse_sslide("SSLIDE keep=10", sl, err), "reject missing drop_end");
        check(!parse_sslide("SSLIDE drop_end=10", sl, err), "reject missing keep");
        check(!parse_sslide("SSLIDE keep=-1 drop_end=10", sl, err), "reject negative keep");
        check(!parse_sslide("SSLIDE keep=0 drop_end=0", sl, err), "reject drop_end=0");
        check(!parse_sslide("SSLIDE keep=10 drop_end=10", sl, err), "reject keep == drop_end");
        check(!parse_sslide("SSLIDE keep=20 drop_end=10", sl, err), "reject keep > drop_end");
        check(!parse_sslide("SSLIDE keep=1 keep=2 drop_end=10", sl, err), "reject duplicate keep");
        check(!parse_sslide("SSLIDE keep=1 drop_end=5 drop_end=10", sl, err), "reject duplicate drop_end");
        check(!parse_sslide("SSLIDE keep=1 drop_end=10 extra=1", sl, err), "reject unknown SSLIDE opt");
        check(!parse_sslide("SSLIDE 10 20", sl, err), "reject positional SSLIDE args");
        check(!parse_sslide("SSLIDE keep=abc drop_end=10", sl, err), "reject non-int keep");
    }

    // Moved omni_wire.hpp serve helpers
    {
        check(is_valid_pin_name("sys_v1-a.b"), "is_valid_pin_name valid");
        check(!is_valid_pin_name(".."), "is_valid_pin_name rejects ..");
        check(!is_valid_pin_name("a/b"), "is_valid_pin_name rejects slash");
        unsigned long pid = 0;
        check(is_prefix_bin_name("prefix-abcdef.bin"), "is_prefix_bin_name valid");
        check(parse_prefix_part_pid("prefix-abcdef.bin.4242.part", pid) && pid == 4242ul, "parse_prefix_part_pid valid");
        check(!parse_prefix_part_pid("prefix-abcdef.bin.0.part", pid), "parse_prefix_part_pid rejects 0");
        long long res = -1;
        bool vr = false, dg = false;
        check(parse_vram_cmd("VRAM 2048 vision-return defer-grow", res, vr, dg) && res == 2048 && vr && dg,
              "parse_vram_cmd full");
        check(parse_vram_cmd("VRAM vision-return", res, vr, dg) && res == -1 && vr && !dg, "parse_vram_cmd vision-return");
        check(!parse_vram_cmd("VRAM -5", res, vr, dg), "parse_vram_cmd rejects negative");
    }

    // Inactive session error boundaries
    {
        WireHarness h;
        auto r1 = h.send("SFEED 1,2,3");
        check(r1.size() == 1 && r1[0].rfind("SERR ", 0) == 0, "SFEED before SOPEN returns SERR");
        auto r2 = h.send("SSNAP t0");
        check(r2.size() == 1 && r2[0].rfind("SERR ", 0) == 0, "SSNAP before SOPEN returns SERR");
        auto r3 = h.send("SRESTORE t0");
        check(r3.size() == 1 && r3[0].rfind("SERR ", 0) == 0, "SRESTORE before SOPEN returns SERR");
        auto r4 = h.send("SGEN 4");
        check(r4.size() == 1 && r4[0].rfind("SERR ", 0) == 0, "SGEN before SOPEN returns SERR");
        auto r_sl = h.send("SSLIDE keep=0 drop_end=10");
        check(r_sl.size() == 1 && r_sl[0].rfind("SERR ", 0) == 0, "SSLIDE before SOPEN returns SERR");
        auto r5 = h.send("SCLOSE");
        check(r5.size() == 1 && r5[0] == "SCLOSED" && h.backend.reset_calls == 0,
              "SCLOSE while inactive returns SCLOSED without resetting engine");
    }
}

void test_sve1_multispan_and_base_pos(const std::filesystem::path& tmpdir) {
    constexpr int kEmbd = 16;
    constexpr int32_t kPad = 200;
    const std::filesystem::path sve_path = tmpdir / "unit 1_vision_audio.sve";

    // Span 0: 64 vision embeddings (8x8); Span 1: 10 audio embeddings (10x1 -> nx=10, skipped=0)
    SveRecordSpec vis{64, 8, 8, std::vector<float>(64u * kEmbd)};
    for (size_t i = 0; i < vis.payload.size(); ++i) vis.payload[i] = 10.0f + static_cast<float>(i) * 0.01f;
    SveRecordSpec aud{10, 10, 1, std::vector<float>(10u * kEmbd)};
    for (size_t i = 0; i < aud.payload.size(); ++i) aud.payload[i] = 500.0f + static_cast<float>(i) * 0.01f;
    check(write_sve1_file(sve_path, kEmbd, {vis, aud}), "write multi-span SVE1 file");

    // Delta: [10, 11, <64 pad>, 12, 13, 14, <10 pad>, 15] -> 80 tokens starting at base_pos = 100
    std::vector<int32_t> delta;
    delta.push_back(10);
    delta.push_back(11);
    delta.insert(delta.end(), 64, kPad);
    delta.push_back(12);
    delta.push_back(13);
    delta.push_back(14);
    delta.insert(delta.end(), 10, kPad);
    delta.push_back(15);
    const std::vector<int32_t> orig_delta = delta;

    DuplexEmbeddings emb;
    const std::string file_spec = "file:" + percent_encode_path(sve_path.string());
    const std::string err = load_duplex_sve1(file_spec, kPad, kEmbd, /*base_pos=*/100, delta, emb);
    check(err.empty(), "load_duplex_sve1 succeeds on file:<percent_encoded>");
    check(delta == orig_delta, "load_duplex_sve1 does not mutate delta ids");
    check(emb.spans.size() == 2, "two SVE1 spans parsed");
    if (emb.spans.size() == 2) {
        check(emb.spans[0].at == 102 && emb.spans[0].n == 64 && emb.spans[0].nx == 8,
              "vision span absolute offset base_pos+2, 64x(8)");
        check(emb.spans[1].at == 169 && emb.spans[1].n == 10 && emb.spans[1].nx == 10,
              "audio span absolute offset base_pos+69, 10x(10)");
        check(std::memcmp(emb.spans[0].rows, vis.payload.data(), vis.payload.size() * sizeof(float)) == 0,
              "vision payload byte-exact");
        check(std::memcmp(emb.spans[1].rows, aud.payload.data(), aud.payload.size() * sizeof(float)) == 0,
              "audio payload byte-exact");
        // Verify skipped == 0 for 1D audio span (nx == n)
        const int64_t skipped = emb.spans[1].n - std::max(emb.spans[1].nx, emb.spans[1].n / emb.spans[1].nx);
        check(skipped == 0, "audio span nx=n has skipped=0");
    }

    // Delta ending directly on an embedding span (no trailing text token) must also succeed
    std::vector<int32_t> tail_pad_delta = {10};
    tail_pad_delta.insert(tail_pad_delta.end(), 64, kPad);
    tail_pad_delta.insert(tail_pad_delta.end(), 10, kPad);
    DuplexEmbeddings emb_adj;
    const std::string err_adj = load_duplex_sve1(sve_path.string(), kPad, kEmbd, 50, tail_pad_delta, emb_adj);
    check(err_adj.empty() && emb_adj.spans.size() == 2 && emb_adj.spans[0].at == 51 && emb_adj.spans[1].at == 115,
          "bare path + adjacent trailing pad spans succeed");

    // Error cases: extra pad, too few pads, wrong embd, empty file
    std::vector<int32_t> extra_pad = delta;
    extra_pad.push_back(kPad);
    check(!load_duplex_sve1(sve_path.string(), kPad, kEmbd, 0, extra_pad, emb).empty(), "reject extra pad runs");
    std::vector<int32_t> short_pad = {10, kPad, kPad, 11};
    check(!load_duplex_sve1(sve_path.string(), kPad, kEmbd, 0, short_pad, emb).empty(), "reject too few pad slots");
    check(!load_duplex_sve1(sve_path.string(), kPad, kEmbd * 2, 0, delta, emb).empty(), "reject mismatched n_embd");

    const std::filesystem::path empty_sve = tmpdir / "empty.sve";
    {
        std::FILE* f = std::fopen(empty_sve.string().c_str(), "wb");
        if (f) std::fclose(f);
    }
    check(!load_duplex_sve1(empty_sve.string(), kPad, kEmbd, 0, delta, emb).empty(), "reject 0-byte SVE1");
}

void test_shm_ring_wraparound_and_sgen(const std::filesystem::path& tmpdir) {
    const std::filesystem::path ring_path = tmpdir / "hidden_ring.bin";
    {
        WireHarness h;
        h.backend.embd = 16;
        h.backend.ctx = 512;
        h.backend.scripted_argmax_seq.clear();
        for (int i = 0; i < 80; ++i) h.backend.scripted_argmax_seq.push_back(20 + (i % 50));

        auto open_r = h.send("SOPEN hidden=1 snap_slots=2 hidden_shm=" + percent_encode_path(ring_path.string()));
        check(open_r.size() == 1 && open_r[0] == "SOPENED pos=0 embd=16 state_bytes=32 ring=64 max_ctx=512",
              "SOPEN with hidden_shm reports ring=64 and max_ctx=512");
        check(h.backend.detach_calls == 1 && h.backend.cap_hidden, "SOPEN detaches conversations and enables capture");

        // SGEN before SFEED want_logits=1 must fail
        auto no_lg = h.send("SGEN 4");
        check(no_lg.size() == 1 && no_lg[0] == "SERR logits not ready", "SGEN before want_logits=1 fails");

        // SFEED with want_logits=1
        auto feed_r = h.send("SFEED want_logits=1 1,2,3,4");
        check(feed_r.size() == 1 && feed_r[0].rfind("SFEED_DONE pos=4 ", 0) == 0, "SFEED want_logits=1 succeeds");

        // SGEN 75 steps (> 64 ring wraparound!)
        auto gen_r = h.send("SGEN 75 temperature=0 hidden=1");
        check(gen_r.size() == 76, "SGEN 75 emits 75 ST lines + 1 SDONE");
        if (gen_r.size() == 76) {
            for (int k = 0; k < 75; ++k) {
                const int expected_tok = 20 + (k % 50);
                const int expected_slot = k % 64;
                const std::string want = "ST " + std::to_string(expected_tok) + " " + std::to_string(expected_slot);
                check(gen_r[static_cast<size_t>(k)] == want, "ST line token and wrapped ring slot match");
            }
            check(gen_r[75].rfind("SDONE produced=75 pos=79 finish=length ", 0) == 0, "SDONE produced=75 pos=79 length");
        }

        // Verify exact bytes in backing ring file after wraparound (slots 0..10 hold steps 64..74; 11..63 hold steps 11..63)
        std::vector<float> file_ring(64u * 16u, 0.0f);
        {
            std::FILE* rf = std::fopen(ring_path.string().c_str(), "rb");
            check(rf != nullptr, "open backing hidden_shm file for verification");
            if (rf) {
                const size_t got = std::fread(file_ring.data(), sizeof(float), file_ring.size(), rf);
                check(got == file_ring.size(), "read full 64-slot ring from backing file");
                std::fclose(rf);
            }
        }
        for (int slot = 0; slot < 64; ++slot) {
            const int step_k = (slot < 11) ? (64 + slot) : slot;
            const int tok = 20 + (step_k % 50);
            const int64_t pos_after = 4 + step_k + 1;
            for (int d = 0; d < 16; ++d) {
                const float want_v = static_cast<float>(tok) * 100.0f + static_cast<float>(pos_after) +
                                     static_cast<float>(d) * 0.25f;
                const float got_v = file_ring[static_cast<size_t>(slot) * 16u + static_cast<size_t>(d)];
                check(got_v == want_v, "ring slot float exact byte match after wraparound");
            }
        }

        // SGEN with ban: scripted next token is 20+(75%50)=45, ban=45 -> must pick 46 (logit 5.0)!
        // Stop on 46 -> emits ST 46 <slot> and finish=stop!
        auto ban_r = h.send("SGEN 5 ban=45 stop=46 hidden=1");
        check(ban_r.size() == 2 && ban_r[0] == "ST 46 11" &&
                  ban_r[1].rfind("SDONE produced=1 pos=80 finish=stop ", 0) == 0,
              "SGEN ban masks banned token and stop terminates after committing stop token");

        // SGEN with STOP async cancellation after 2 evals
        h.backend.stop_after_evals = 2;
        auto cancel_r = h.send("SGEN 10 hidden=1");
        check(cancel_r.size() == 3 && cancel_r[2].rfind("SDONE produced=2 pos=82 finish=cancelled ", 0) == 0,
              "SGEN async STOP terminates with finish=cancelled");
        h.backend.stopped = false;

        // SCLOSE unmaps cleanly without unlinking caller file
        auto close_r = h.send("SCLOSE");
        check(close_r.size() == 1 && close_r[0] == "SCLOSED", "SCLOSE emits SCLOSED");
        check(!h.sess->active() && !h.sess->ring_shm().mapped() && !h.backend.cap_hidden,
              "SCLOSE clears active, unmaps ring, disables capture");
        check(std::filesystem::exists(ring_path), "SCLOSE does not unlink caller's hidden_shm file");
    }

    // P2-3: SGEN hidden=1 must explicitly fail with SERR when hidden capture or hidden_shm is not active
    {
        WireHarness h;
        h.backend.scripted_next_tok = 9;
        auto r0 = h.send("SOPEN hidden=0 snap_slots=1");
        check(r0.size() == 1 && r0[0] == "SOPENED pos=0 embd=16 state_bytes=32 ring=0 max_ctx=512",
              "SOPEN hidden=0 reports ring=0 and max_ctx=512");
        (void) h.send("SFEED want_logits=1 1,2");
        auto g_err0 = h.send("SGEN 2 hidden=1");
        check(g_err0.size() == 1 &&
                  g_err0[0] == "SERR hidden capture not enabled; pass hidden=1 hidden_shm=... on SOPEN",
              "SOPEN hidden=0 -> SGEN hidden=1 returns explicit SERR");
        // SGEN hidden=0 (and omitted hidden) still succeeds cleanly with slot=-1
        auto g_ok0 = h.send("SGEN 2 hidden=0");
        check(g_ok0.size() == 3 && g_ok0[0] == "ST 9 -1" && g_ok0[1] == "ST 9 -1",
              "SOPEN hidden=0 -> SGEN hidden=0 emits ST <tok> -1");

        auto r1 = h.send("SOPEN hidden=1 snap_slots=1");
        check(r1.size() == 1 && r1[0] == "SOPENED pos=0 embd=16 state_bytes=32 ring=0 max_ctx=512",
              "SOPEN hidden=1 without hidden_shm reports ring=0 and max_ctx=512");
        (void) h.send("SFEED want_logits=1 1,2");
        auto g_err1 = h.send("SGEN 2 hidden=1");
        check(g_err1.size() == 1 &&
                  g_err1[0] == "SERR hidden capture not enabled; pass hidden=1 hidden_shm=... on SOPEN",
              "SOPEN hidden=1 without hidden_shm -> SGEN hidden=1 returns explicit SERR");
    }

    // P1-4: percent-encoded hidden_shm path containing spaces
    {
        const std::filesystem::path space_dir = tmpdir / "dir with space";
        std::error_code ec;
        std::filesystem::create_directories(space_dir, ec);
        const std::filesystem::path space_ring = space_dir / "hidden ring.bin";
        const std::string encoded_ring = percent_encode_path(space_ring.string());
        check(encoded_ring.find("%20") != std::string::npos, "encoded hidden_shm contains %20");

        WireHarness h;
        h.backend.embd = 16;
        h.backend.scripted_next_tok = 15;
        auto ro = h.send("SOPEN hidden=1 snap_slots=1 hidden_shm=" + encoded_ring);
        check(ro.size() == 1 && ro[0] == "SOPENED pos=0 embd=16 state_bytes=32 ring=64 max_ctx=512",
              "SOPEN decodes percent-encoded hidden_shm path with spaces");
        (void) h.send("SFEED want_logits=1 1,2");
        auto rg = h.send("SGEN 1 hidden=1");
        check(rg.size() == 2 && rg[0] == "ST 15 0", "SGEN writes ring slot 0 into space-containing path");
        check(std::filesystem::exists(space_ring), "decoded space-containing hidden_shm file exists");
        (void) h.send("SCLOSE");
    }

#ifndef _WIN32
    // P2-1: POSIX O_NOFOLLOW rejects symlink target and never truncates its target file
    {
        const std::filesystem::path target = tmpdir / "protected_target.txt";
        const std::string sentinel = "DO_NOT_TRUNCATE_SENTINEL";
        {
            std::FILE* tf = std::fopen(target.string().c_str(), "wb");
            check(tf != nullptr, "create symlink sentinel target");
            if (tf) {
                std::fwrite(sentinel.data(), 1, sentinel.size(), tf);
                std::fclose(tf);
            }
        }
        const std::filesystem::path link = tmpdir / "ring_symlink.bin";
        std::error_code ec;
        std::filesystem::remove(link, ec);
        std::filesystem::create_symlink(target, link, ec);
        check(!ec, "create symlink for O_NOFOLLOW test");

        WireHarness h;
        auto ro = h.send("SOPEN hidden=1 hidden_shm=" + percent_encode_path(link.string()));
        check(ro.size() == 1 && ro[0].rfind("SERR ", 0) == 0 && !h.sess->active(),
              "SOPEN rejects symlink hidden_shm via O_NOFOLLOW");

        std::string after(sentinel.size(), '\0');
        std::FILE* rf = std::fopen(target.string().c_str(), "rb");
        check(rf != nullptr, "open sentinel target after rejected symlink SOPEN");
        if (rf) {
            const size_t got = std::fread(after.data(), 1, after.size(), rf);
            std::fclose(rf);
            check(got == sentinel.size() && after == sentinel, "symlink target untouched and not truncated");
        }
    }

    // P2-2: emb=shm:<name>:<nbytes> exact length AND omitted :<nbytes> with 16 KiB page-aligned zero tail
    {
        constexpr int kEmbd = 16;
        constexpr int32_t kPad = 200;
        const std::string shm_name = "/psdup_" + std::to_string(static_cast<long>(::getpid()));
        const size_t rec0_bytes = 20u + 4u * kEmbd * sizeof(float);
        const size_t rec1_bytes = 20u + 2u * kEmbd * sizeof(float);
        const size_t exact_bytes = rec0_bytes + rec1_bytes;
        const size_t padded_bytes = 16384u;   // simulates macOS 16 KiB page-rounded shm_open object

        strata::vision_shm::ShmRegion reg;
        std::string serr;
        if (reg.create(shm_name, padded_bytes, /*unlink_when_closed=*/true, serr)) {
            std::memset(reg.ptr, 0, padded_bytes);
            uint8_t* p = static_cast<uint8_t*>(reg.ptr);
            const int32_t h0[5] = {0x31455653, 4, 2, 2, kEmbd};
            std::memcpy(p, h0, sizeof h0);
            std::vector<float> v0(4u * kEmbd, 3.5f);
            std::memcpy(p + 20, v0.data(), v0.size() * sizeof(float));

            const int32_t h1[5] = {0x31455653, 2, 2, 1, kEmbd};
            std::memcpy(p + rec0_bytes, h1, sizeof h1);
            std::vector<float> v1(2u * kEmbd, 7.25f);
            std::memcpy(p + rec0_bytes + 20, v1.data(), v1.size() * sizeof(float));

            const std::vector<int32_t> delta = {1, kPad, kPad, kPad, kPad, 2, kPad, kPad, 3};
            DuplexEmbeddings emb_exact;
            const std::string e_exact = load_duplex_sve1(
                "shm:" + shm_name + ":" + std::to_string(exact_bytes), kPad, kEmbd, 40, delta, emb_exact);
            check(e_exact.empty() && emb_exact.spans.size() == 2 &&
                      emb_exact.spans[0].at == 41 && emb_exact.spans[0].n == 4 && emb_exact.spans[0].rows[0] == 3.5f &&
                      emb_exact.spans[1].at == 46 && emb_exact.spans[1].n == 2 && emb_exact.spans[1].rows[0] == 7.25f,
                  "emb=shm:<name>:<nbytes> parses exact SVE1 payload length");

            DuplexEmbeddings emb_auto;
            const std::string e_auto = load_duplex_sve1("shm:" + shm_name, kPad, kEmbd, 40, delta, emb_auto);
            check(e_auto.empty() && emb_auto.spans.size() == 2 &&
                      emb_auto.spans[0].at == 41 && emb_auto.spans[1].at == 46 &&
                      emb_auto.spans[1].rows[0] == 7.25f,
                  "emb=shm:<name> handles 16 KiB zero-padded page tail cleanly");

            // Corrupt a byte in the zero-padded tail -> must be rejected even in auto-sized mode
            p[exact_bytes + 32] = 0x5Au;
            DuplexEmbeddings emb_bad;
            const std::string e_bad = load_duplex_sve1("shm:" + shm_name, kPad, kEmbd, 40, delta, emb_bad);
            check(!e_bad.empty(), "emb=shm:<name> rejects non-zero corruption in trailing bytes");
        }
    }
#endif
}

void test_multimodal_duplex_pos3d_snap_restore_and_rollback(const std::filesystem::path& tmpdir) {
    WireHarness h;
    h.backend.embd = 16;
    h.backend.max_eval_rows = 128;
    h.backend.scripted_next_tok = 33;

    // 1. SOPEN with 2 snapshot slots
    auto open_r = h.send("SOPEN hidden=1 snap_slots=2");
    check(open_r.size() == 1 && open_r[0] == "SOPENED pos=0 embd=16 state_bytes=32 ring=0 max_ctx=512",
          "SOPEN 2 slots");

    // 2. Unit 0: 100 tokens with Pos3dSpan sp0 at [10, 16), after_pos = 14, snap=u0
    Pos3dSpan sp0;
    sp0.at = 10;
    sp0.n = 6;
    sp0.after_pos = 14;
    sp0.thw = {10, 9, 9, 10, 10, 10, 10, 10, 11, 10, 11, 10, 10, 11, 11, 10, 12, 12};
    const std::vector<uint8_t> sp0_raw = encode_sp3d_bytes({sp0});
    const std::string sp0_spec = "inline:" + base64_encode(sp0_raw.data(), sp0_raw.size());

    std::string u0_ids;
    for (int i = 0; i < 100; ++i) {
        if (i) u0_ids.push_back(',');
        u0_ids += std::to_string(1 + (i % 50));
    }
    auto f0 = h.send("SFEED pos3d=" + sp0_spec + " want_logits=0 snap=u0 " + u0_ids);
    check(f0.size() == 1 && f0[0].rfind("SFEED_DONE pos=100 ", 0) == 0, "Unit 0 SFEED pos=100");
    check(h.backend.eval_chunk_sizes.size() == 1 && h.backend.eval_chunk_sizes[0] == 100,
          "Unit 0 runs in ONE coalesced eval() call (no pos3d split)");
    check(h.backend.cur_images.empty(), "images cleared after Unit 0 SFEED");
    const std::vector<uint8_t> gdn_at_u0 = h.backend.gdn_state;
    const uint64_t pos3d_hash_at_u0 = h.backend.p3d.hash();

    // 3. Unit 1: 85 tokens (2 text + 64 vision + 3 text + 10 audio + 6 text) at base_pos=100
    //    with BOTH multi-span SVE1 emb= AND delta pos3d sp1 at [101, 167), after_pos = 110
    const std::filesystem::path u1_sve = tmpdir / "u1_vis_aud.sve";
    SveRecordSpec vis{64, 8, 8, std::vector<float>(64u * 16u, 77.5f)};
    SveRecordSpec aud{10, 10, 1, std::vector<float>(10u * 16u, 88.25f)};
    check(write_sve1_file(u1_sve, 16, {vis, aud}), "write Unit 1 SVE1");

    Pos3dSpan sp1;
    sp1.at = 101;
    sp1.n = 66;
    sp1.after_pos = 110;
    sp1.thw.resize(66u * 3u);
    for (int j = 0; j < 66; ++j) {
        sp1.thw[static_cast<size_t>(j) * 3u + 0] = 101;
        sp1.thw[static_cast<size_t>(j) * 3u + 1] = 100 + (j / 8);
        sp1.thw[static_cast<size_t>(j) * 3u + 2] = 100 + (j % 8);
    }
    const std::vector<uint8_t> sp1_raw = encode_sp3d_bytes({sp1});
    const std::string sp1_spec = "inline:" + base64_encode(sp1_raw.data(), sp1_raw.size());

    std::string u1_ids;
    auto push_id = [&](int32_t id) {
        if (!u1_ids.empty()) u1_ids.push_back(',');
        u1_ids += std::to_string(id);
    };
    push_id(5);
    push_id(6);
    for (int i = 0; i < 64; ++i) push_id(200);
    push_id(7);
    push_id(8);
    push_id(9);
    for (int i = 0; i < 10; ++i) push_id(200);
    for (int i = 0; i < 6; ++i) push_id(10 + i);

    const std::string u1_emb_spec = "file:" + percent_encode_path(u1_sve.string());
    auto f1 = h.send("SFEED pos3d=" + sp1_spec + " emb=" + u1_emb_spec + " pad=200 want_logits=1 " + u1_ids);
    check(f1.size() == 1 && f1[0].rfind("SFEED_DONE pos=185 ", 0) == 0, "Unit 1 SFEED pos=185");
    check(h.backend.eval_chunk_sizes.size() == 2 && h.backend.eval_chunk_sizes[1] == 85 &&
              h.backend.eval_want_logits[1],
          "Unit 1 runs in ONE coalesced eval() call with want_logits=1");
    check(h.backend.seen_images_during_eval[1].size() == 2 &&
              h.backend.seen_images_during_eval[1][0].at == 102 &&
              h.backend.seen_images_during_eval[1][1].at == 169 &&
              h.backend.seen_img_first_vals[1][0] == 77.5f &&
              h.backend.seen_img_first_vals[1][1] == 88.25f,
          "Unit 1 eval saw absolute-offset vision+audio spans with live buffers");
    check(h.backend.cur_images.empty(), "images immediately cleared after Unit 1 eval");
    check(h.backend.p3d.spans().size() == 2, "Pos3dMap now holds 2 spans");

    // Verify 3D rotary position continuation after sp1
    int32_t thw[3] = {0, 0, 0};
    h.backend.p3d.turn_of(185, thw);
    const int32_t want_185 = static_cast<int32_t>(110 + (185 - 167));
    check(thw[0] == want_185 && thw[1] == want_185 && thw[2] == want_185, "post-Unit-1 1D rotary continues from sp1.after_pos");

    // 4. SGEN 3 tokens + SSNAP u1 + verify 3rd tag fails (snap_slots=2) + overwrite u1 succeeds
    auto g1 = h.send("SGEN 3");
    check(g1.size() == 4 && g1[3].rfind("SDONE produced=3 pos=188 finish=length ", 0) == 0, "SGEN 3 advances to 188");
    auto sn1 = h.send("SSNAP u1");
    check(sn1.size() == 1 && sn1[0].rfind("SSNAP_DONE tag=u1 pos=188 ", 0) == 0, "SSNAP u1 succeeds");
    auto sn_full = h.send("SSNAP u2");
    check(sn_full.size() == 1 && sn_full[0] == "SERR snap slots full", "3rd distinct tag fails when snap_slots=2");
    auto sn_ov = h.send("SSNAP u1");
    check(sn_ov.size() == 1 && sn_ov[0].rfind("SSNAP_DONE tag=u1 pos=188 ", 0) == 0, "overwrite existing tag succeeds");

    // 5. SRESTORE unknown tag fails; SRESTORE u0 atomically rolls back pos, GDN, pos3d, logits, last_hidden
    auto bad_res = h.send("SRESTORE nonexistent");
    check(bad_res.size() == 1 && bad_res[0] == "SERR unknown snap tag", "SRESTORE unknown tag fails");

    auto res0 = h.send("SRESTORE u0");
    check(res0.size() == 1 && res0[0].rfind("SRESTORE_DONE tag=u0 pos=100 ", 0) == 0, "SRESTORE u0 returns pos=100");
    check(h.backend.cur_pos == 100, "engine pos rolled back to 100");
    check(h.backend.gdn_state == gdn_at_u0, "GDN state restored byte-for-byte");
    check(h.backend.p3d.spans().size() == 1 && h.backend.p3d.hash() == pos3d_hash_at_u0,
          "Pos3dMap truncated back to exact u0 state");
    h.backend.p3d.turn_of(100, thw);
    const int32_t want_100 = static_cast<int32_t>(14 + (100 - 16));
    check(thw[0] == want_100 && thw[1] == want_100 && thw[2] == want_100,
          "post-SRESTORE rotary pos continues cleanly from sp0.after_pos");
    check(!h.backend.last_hidden_valid() && !h.sess->has_logits(), "SRESTORE invalidates last_hidden and logits");

    auto gen_after_restore = h.send("SGEN 2");
    check(gen_after_restore.size() == 1 && gen_after_restore[0] == "SERR logits not ready",
          "SGEN right after SRESTORE rejected until SFEED want_logits=1");

    // 6. Error rollback on malformed/overlapping pos3d and throwing eval()
    //    sp_past starts at row 50 (< cur_pos 100) -> rejected before touching pos3d_map
    Pos3dSpan sp_past{50, 2, 60, {50, 50, 50, 50, 50, 51}};
    const std::vector<uint8_t> sp_past_raw = encode_sp3d_bytes({sp_past});
    const std::string sp_past_spec = "inline:" + base64_encode(sp_past_raw.data(), sp_past_raw.size());
    auto err_past = h.send("SFEED pos3d=" + sp_past_spec + " 1,2,3");
    check(err_past.size() == 1 && err_past[0].rfind("SERR ", 0) == 0, "reject pos3d span before current pos");
    check(h.backend.p3d.hash() == pos3d_hash_at_u0 && h.backend.cur_pos == 100, "rejected SFEED leaves state intact");

    // Throwing eval() must still clear images and roll back appended pos3d span
    h.backend.throw_on_eval_call = static_cast<int>(h.backend.eval_chunk_sizes.size());
    auto err_eval = h.send("SFEED pos3d=" + sp1_spec + " emb=" + u1_emb_spec + " pad=200 want_logits=1 " + u1_ids);
    check(err_eval.size() == 1 && err_eval[0] == "SERR simulated eval failure", "throwing eval returns SERR");
    check(h.backend.cur_images.empty(), "images cleared even when eval throws");
    check(h.backend.p3d.hash() == pos3d_hash_at_u0, "pos3d rolled back when eval throws");
    h.backend.throw_on_eval_call = -1;

    // 7. Chunked SFEED when delta > max_rows (e.g., max_rows = 40, delta = 95 -> chunks 40, 40, 15; want_logits only on last!)
    h.backend.max_eval_rows = 40;
    const size_t calls_before = h.backend.eval_chunk_sizes.size();
    std::string big_ids;
    for (int i = 0; i < 95; ++i) {
        if (i) big_ids.push_back(',');
        big_ids += std::to_string(1 + (i % 30));
    }
    auto f_big = h.send("SFEED want_logits=1 " + big_ids);
    check(f_big.size() == 1 && f_big[0].rfind("SFEED_DONE pos=195 ", 0) == 0, "chunked SFEED pos=195");
    check(h.backend.eval_chunk_sizes.size() == calls_before + 3 &&
              h.backend.eval_chunk_sizes[calls_before + 0] == 40 &&
              h.backend.eval_chunk_sizes[calls_before + 1] == 40 &&
              h.backend.eval_chunk_sizes[calls_before + 2] == 15 &&
              !h.backend.eval_want_logits[calls_before + 0] &&
              !h.backend.eval_want_logits[calls_before + 1] &&
              h.backend.eval_want_logits[calls_before + 2],
          "chunked SFEED splits only at max_rows and passes want_logits=true on last chunk only");

    // 8. P1-7: DuplexBackend::whole() image-isolation chunking (Gemma4 / Inkling2 compatibility)
    {
        WireHarness hi;
        hi.backend.embd = 16;
        hi.backend.max_eval_rows = 128;
        hi.backend.isolate_images_in_whole = true;
        (void) hi.send("SOPEN hidden=0 snap_slots=1");
        auto fi = hi.send("SFEED emb=" + u1_emb_spec + " pad=200 want_logits=1 " + u1_ids);
        check(fi.size() == 1 && fi[0].rfind("SFEED_DONE pos=85 ", 0) == 0,
              "SFEED with whole() image isolation completes pos=85");
        check(hi.backend.eval_chunk_sizes == std::vector<int>({2, 64, 3, 10, 6}) &&
                  hi.backend.eval_want_logits == std::vector<bool>({false, false, false, false, true}),
              "SFEED honors backend.whole() chunk boundaries and passes want_logits only on final chunk");
    }
}

void test_pos3d_map_compact() {
    auto thw_eq = [](const int32_t* got, int32_t t, int32_t h, int32_t w) {
        return got[0] == t && got[1] == h && got[2] == w;
    };
    auto check_throws = [](auto&& fn, const char* msg) {
        bool threw = false;
        try {
            fn();
        } catch (const std::logic_error&) {
            threw = true;
        }
        check(threw, msg);
    };

    // 1. No-span single slide and double/multi slide
    {
        Pos3dMap m;
        const uint64_t h0 = m.hash();
        check(m.empty(), "empty initially");
        check(m.can_compact(100, 500), "can_compact valid range on empty map");
        check(!m.can_compact(-1, 10), "can_compact rejects negative keep");
        check(!m.can_compact(10, 10), "can_compact rejects keep == drop_end");
        check(!m.can_compact(20, 10), "can_compact rejects keep > drop_end");

        m.compact(100, 500);
        check(!m.empty(), "no-span slide must make Pos3dMap non-empty");
        check(m.spans().empty() && m.anchors().size() == 1, "single anchor recorded");
        check(m.hash() != h0, "compact changes hash");
        const uint64_t h1 = m.hash();

        int32_t thw[3] = {0, 0, 0};
        m.turn_of(0, thw);   check(thw_eq(thw, 0, 0, 0), "row 0 unchanged");
        m.turn_of(99, thw);  check(thw_eq(thw, 99, 99, 99), "row 99 unchanged");
        m.turn_of(100, thw); check(thw_eq(thw, 500, 500, 500), "row 100 maps to 500");
        m.turn_of(250, thw); check(thw_eq(thw, 650, 650, 650), "row 250 maps to 650");

        // overlaps & next_boundary around anchor seam
        check(!m.overlaps(0, 100), "overlaps strictly before anchor is false");
        check(!m.overlaps(100, 1), "overlaps single row at anchor is false");
        check(!m.overlaps(100, 50), "overlaps batch starting at anchor is false");
        check(!m.overlaps(200, 10), "overlaps batch after anchor is false");
        check(m.overlaps(95, 10), "overlaps straddling anchor seam is true");
        check(m.overlaps(99, 2), "overlaps [99, 101) straddling anchor seam is true");
        bool in_span = false;
        int64_t next_at = 200;
        m.next_boundary(0, 200, in_span, next_at);
        check(!in_span && next_at == 100, "next_boundary lowers next_at to anchor at 100");
        next_at = 200;
        m.next_boundary(100, 200, in_span, next_at);
        check(!in_span && next_at == 200, "next_boundary at anchor does not lower next_at");

        // Double slide at same keep_prefix: old row 500 had virtual pos 500 + (500 - 100) = 900
        m.compact(100, 500);
        check(!m.empty() && m.anchors().size() == 1 && m.hash() != h1, "double slide deduplicates anchor and updates hash");
        m.turn_of(99, thw);  check(thw_eq(thw, 99, 99, 99), "double slide row 99");
        m.turn_of(100, thw); check(thw_eq(thw, 900, 900, 900), "double slide row 100 -> 900");
        m.turn_of(300, thw); check(thw_eq(thw, 1100, 1100, 1100), "double slide row 300 -> 1100");

        // Third slide at larger keep_prefix (200..400): old row 400 had virtual pos 900 + 300 = 1200
        m.compact(200, 400);
        check(m.anchors().size() == 2, "two distinct anchors retained");
        m.turn_of(150, thw); check(thw_eq(thw, 950, 950, 950), "between anchors uses first anchor");
        m.turn_of(200, thw); check(thw_eq(thw, 1200, 1200, 1200), "at second anchor maps to 1200");
        m.turn_of(250, thw); check(thw_eq(thw, 1250, 1250, 1250), "after second anchor advances from 1200");

        // Fourth slide before existing anchors (50..80): shifts anchors 100->70 and 200->170
        m.compact(50, 80);
        check(m.anchors().size() == 3, "three sorted anchors after prefix slide");
        m.turn_of(49, thw);  check(thw_eq(thw, 49, 49, 49), "before all anchors");
        m.turn_of(50, thw);  check(thw_eq(thw, 80, 80, 80), "first anchor at 50 -> 80");
        m.turn_of(69, thw);  check(thw_eq(thw, 99, 99, 99), "row 69 -> 99");
        m.turn_of(70, thw);  check(thw_eq(thw, 900, 900, 900), "shifted anchor at 70 -> 900");
        m.turn_of(170, thw); check(thw_eq(thw, 1200, 1200, 1200), "shifted anchor at 170 -> 1200");
    }

    // 2. Slide with vision spans before, inside (dropped), and after drop_end
    {
        Pos3dSpan sp0{10, 6, 14, {10, 9, 9, 10, 10, 10, 10, 10, 11, 10, 11, 10, 10, 11, 11, 10, 12, 12}};
        Pos3dSpan sp1{30, 6, 32, {28, 27, 27, 28, 28, 28, 28, 28, 29, 28, 29, 28, 28, 29, 29, 28, 30, 30}};
        Pos3dSpan sp2{100, 4, 100, {96, 95, 95, 96, 96, 96, 96, 96, 97, 96, 98, 98}};
        Pos3dMap m;
        m.set({sp0, sp1, sp2});

        // Boundary split rejection with zero mutation
        const uint64_t h_before = m.hash();
        const uint64_t v_before = m.version();
        check(!m.can_compact(12, 50), "reject keep_prefix splitting sp0");
        check(!m.can_compact(20, 33), "reject drop_end splitting sp1");
        check(!m.can_compact(20, 102), "reject drop_end splitting sp2");
        check_throws([&] { m.compact(12, 50); }, "compact throws when keep_prefix splits span");
        check_throws([&] { m.compact(20, 33); }, "compact throws when drop_end splits span");
        check(m.hash() == h_before && m.version() == v_before && m.spans().size() == 3 && m.anchors().empty(),
              "rejected compact leaves map completely untouched");

        // Pre-slide row 80 has pos = sp1.after_pos + (80 - 36) = 32 + 44 = 76
        int32_t thw[3] = {0, 0, 0};
        m.turn_of(80, thw);
        check(thw_eq(thw, 76, 76, 76), "pre-slide row 80 is 76");

        // Compact [20, 80): keeps sp0 at 10, drops sp1, shifts sp2 from 100 -> 40, inserts anchor {20, 76}
        m.compact(20, 80);
        check(m.spans().size() == 2 && m.spans()[0].at == 10 && m.spans()[1].at == 40,
              "spans before kept, inside dropped, after shifted by delta");
        check(m.spans()[1].after_pos == 100 && m.spans()[1].thw == sp2.thw,
              "shifted span preserves thw and after_pos");
        check(m.anchors().size() == 1 && m.anchors()[0].at == 20 && m.anchors()[0].base_pos == 76,
              "anchor inserted at keep_prefix with drop_end rotary pos");

        m.turn_of(15, thw); check(thw_eq(thw, 10, 12, 12), "kept sp0 last row intact");
        m.turn_of(19, thw); check(thw_eq(thw, 17, 17, 17), "row 19 uses sp0.after_pos (14+3)");
        m.turn_of(20, thw); check(thw_eq(thw, 76, 76, 76), "row 20 uses anchor (old row 80)");
        m.turn_of(39, thw); check(thw_eq(thw, 95, 95, 95), "row 39 advances from anchor (old row 99)");
        m.turn_of(40, thw); check(thw_eq(thw, 96, 95, 95), "shifted sp2 row 0 matches original thw");
        m.turn_of(43, thw); check(thw_eq(thw, 96, 98, 98), "shifted sp2 last row matches original thw");
        m.turn_of(44, thw); check(thw_eq(thw, 100, 100, 100), "row after shifted sp2 uses sp2.after_pos");
        m.turn_of(60, thw); check(thw_eq(thw, 116, 116, 116), "future row advances linearly from sp2.after_pos");
    }

    // 3. Slide where drop_end == sp.at AND where keep_prefix == sp_end
    {
        Pos3dSpan sp0{10, 6, 14, {10, 9, 9, 10, 10, 10, 10, 10, 11, 10, 11, 10, 10, 11, 11, 10, 12, 12}};
        Pos3dSpan sp2{80, 4, 84, {78, 77, 77, 78, 78, 78, 78, 78, 79, 78, 80, 80}};
        Pos3dMap m;
        m.set({sp0, sp2});
        check(m.can_compact(20, 80), "drop_end == sp2.at is compactable");
        m.compact(20, 80);
        check(m.spans().size() == 2 && m.spans()[1].at == 20 && m.anchors().empty(),
              "drop_end == sp.at shifts span to keep_prefix with no redundant linear anchor");
        int32_t thw[3] = {0, 0, 0};
        m.turn_of(19, thw); check(thw_eq(thw, 17, 17, 17), "row before shifted sp2");
        m.turn_of(20, thw); check(thw_eq(thw, 78, 77, 77), "shifted sp2 at exact keep_prefix");
        m.turn_of(24, thw); check(thw_eq(thw, 84, 84, 84), "row after shifted sp2");

        // Compact right at sp0 end (keep_prefix == sp0.at + sp0.n == 16, drop_end == 50)
        Pos3dMap m2;
        m2.set({sp0});
        m2.compact(16, 50);   // pre-slide row 50 had pos = 14 + (50 - 16) = 48
        m2.turn_of(15, thw); check(thw_eq(thw, 10, 12, 12), "keep_prefix==sp_end preserves sp0");
        m2.turn_of(16, thw); check(thw_eq(thw, 48, 48, 48), "anchor at sp_end supersedes sp0.after_pos");
        m2.turn_of(20, thw); check(thw_eq(thw, 52, 52, 52), "advances from anchor at sp_end");
    }

    // 4. truncate, clear, and set interactions with anchors
    {
        Pos3dMap m;
        m.compact(100, 500);
        int32_t thw[3] = {0, 0, 0};

        m.truncate(150);
        check(!m.empty() && m.anchors().size() == 1, "truncate above anchor keeps anchor");
        m.turn_of(100, thw); check(thw_eq(thw, 500, 500, 500), "turn_of after truncate(150)");

        m.truncate(100);
        check(!m.empty() && m.anchors().size() == 1, "truncate at exact anchor keeps anchor");
        m.turn_of(100, thw); check(thw_eq(thw, 500, 500, 500), "turn_of after truncate(100)");

        m.truncate(99);
        check(m.empty() && m.anchors().empty(), "truncate below anchor drops anchor");
        m.turn_of(100, thw); check(thw_eq(thw, 100, 100, 100), "turn_of reverts to linear after anchor dropped");

        m.compact(50, 200);
        check(!m.empty(), "re-compacted map non-empty");
        m.clear();
        check(m.empty() && m.anchors().empty() && m.spans().empty(), "clear drops anchors and spans");

        m.compact(50, 200);
        Pos3dSpan s{10, 2, 12, {10, 10, 10, 10, 10, 11}};
        m.set({s});
        check(m.anchors().empty() && m.spans().size() == 1, "set() clears anchors");
    }
}

void test_sslide_duplex_session() {
    WireHarness h;
    h.backend.ctx = 256;
    h.backend.embd = 16;
    h.backend.scripted_next_tok = 42;

    // 1. SOPEN reports max_ctx=256
    auto ro = h.send("SOPEN hidden=1 snap_slots=2");
    check(ro.size() == 1 && ro[0] == "SOPENED pos=0 embd=16 state_bytes=32 ring=0 max_ctx=256",
          "SOPENED appends max_ctx=256");

    // 2. Feed 100 audio/text tokens, save snapshots u0 at pos=40 and u1 at pos=100
    std::string ids40, ids60;
    for (int i = 0; i < 40; ++i) {
        if (i) ids40.push_back(',');
        ids40 += std::to_string(1 + (i % 30));
    }
    for (int i = 0; i < 60; ++i) {
        if (i) ids60.push_back(',');
        ids60 += std::to_string(5 + (i % 30));
    }
    auto f0 = h.send("SFEED want_logits=0 snap=u0 " + ids40);
    check(f0.size() == 1 && f0[0].rfind("SFEED_DONE pos=40 ", 0) == 0, "SFEED u0 pos=40");
    auto f1 = h.send("SFEED want_logits=1 snap=u1 " + ids60);
    check(f1.size() == 1 && f1[0].rfind("SFEED_DONE pos=100 ", 0) == 0, "SFEED u1 pos=100");
    check(h.sess->has_logits() && h.backend.last_hidden_valid(), "logits and hidden ready before SSLIDE");

    // 3. Rejections before valid slide must NOT mutate snapshots, pos, or has_logits
    auto bad_syn = h.send("SSLIDE keep=10");
    check(bad_syn.size() == 1 && bad_syn[0].rfind("SERR ", 0) == 0, "SSLIDE syntax error returns SERR");
    auto bad_ord = h.send("SSLIDE keep=50 drop_end=50");
    check(bad_ord.size() == 1 && bad_ord[0].rfind("SERR ", 0) == 0, "SSLIDE keep==drop_end returns SERR");
    auto bad_oob = h.send("SSLIDE keep=10 drop_end=101");
    check(bad_oob.size() == 1 && bad_oob[0].rfind("SERR ", 0) == 0, "SSLIDE drop_end > pos returns SERR");
    h.backend.fail_compact = true;
    auto bad_be = h.send("SSLIDE keep=20 drop_end=60");
    check(bad_be.size() == 1 && bad_be[0] == "SERR mock compact failed", "SSLIDE backend failure emits SERR");
    h.backend.fail_compact = false;
    check(h.backend.cur_pos == 100 && h.sess->has_logits() && h.backend.last_hidden_valid(),
          "failed SSLIDE preserves pos, logits, and last_hidden");
    // Verify snapshot u1 is still valid after failed SSLIDE
    auto res_u1 = h.send("SRESTORE u1");
    check(res_u1.size() == 1 && res_u1[0].rfind("SRESTORE_DONE tag=u1 pos=100 ", 0) == 0,
          "snapshot u1 intact after failed SSLIDE");

    // 4. Happy-path audio-only SSLIDE keep=20 drop_end=70 (drops 50 rows, pos 100 -> 50)
    auto sl = h.send("SSLIDE keep=20 drop_end=70");
    check(sl.size() == 1 && sl[0].rfind("SSLIDE_DONE pos=50 dropped=50 ms=", 0) == 0,
          "SSLIDE emits SSLIDE_DONE pos=50 dropped=50");
    check(h.backend.cur_pos == 50 && h.backend.compact_calls == 1, "backend compacted pos to 50");
    check(!h.sess->has_logits() && !h.backend.last_hidden_valid(), "SSLIDE invalidates logits and last_hidden");
    check(!h.backend.p3d.empty() && h.backend.p3d.spans().empty() && h.backend.p3d.anchors().size() == 1,
          "audio-only SSLIDE leaves non-empty Pos3dMap with anchor and empty spans");

    // Pre-slide snapshots u0 and u1 must be invalidated
    auto inv0 = h.send("SRESTORE u0");
    auto inv1 = h.send("SRESTORE u1");
    check(inv0.size() == 1 && inv0[0] == "SERR unknown snap tag", "u0 invalidated by SSLIDE");
    check(inv1.size() == 1 && inv1[0] == "SERR unknown snap tag", "u1 invalidated by SSLIDE");
    auto gen_no_lg = h.send("SGEN 2");
    check(gen_no_lg.size() == 1 && gen_no_lg[0] == "SERR logits not ready", "SGEN rejected immediately after SSLIDE");

    // 5. Post-slide vision SFEED with pos3d= (exercises empty spans_ + non-empty anchors_ path!) + SSNAP + SGEN + SRESTORE
    Pos3dSpan post_sp{51, 4, 105, {101, 100, 100, 101, 101, 101, 101, 101, 102, 101, 102, 102}};
    const std::vector<uint8_t> sp_raw = encode_sp3d_bytes({post_sp});
    const std::string sp_spec = "inline:" + base64_encode(sp_raw.data(), sp_raw.size());
    auto fp = h.send("SFEED pos3d=" + sp_spec + " want_logits=1 snap=p0 10,11,12,13,14,15");
    check(fp.size() == 1 && fp[0].rfind("SFEED_DONE pos=56 ", 0) == 0,
          "post-slide vision SFEED succeeds cleanly with anchors_ non-empty and spans_ initially empty");

    // Verify SGEN works after post-slide SFEED
    auto gp = h.send("SGEN 2");
    check(gp.size() == 3 && gp[0] == "ST 42 -1" && gp[2].rfind("SDONE produced=2 pos=58 finish=length ", 0) == 0,
          "post-slide SGEN succeeds");

    // Reject SSLIDE that splits post_sp [51, 55), preserving snapshot p0
    auto split_err = h.send("SSLIDE keep=20 drop_end=53");
    check(split_err.size() == 1 && split_err[0] == "SERR SSLIDE boundary splits a 3D position span",
          "SSLIDE rejects boundary splitting post-slide vision span");
    auto res_p0 = h.send("SRESTORE p0");
    check(res_p0.size() == 1 && res_p0[0].rfind("SRESTORE_DONE tag=p0 pos=56 ", 0) == 0,
          "post-slide snapshot p0 works and survives rejected SSLIDE");

    // Verify monotonic rotary position preserved after SRESTORE p0
    int32_t thw[3] = {0, 0, 0};
    h.backend.p3d.turn_of(50, thw);
    check(thw[0] == 100 && thw[1] == 100 && thw[2] == 100, "row 50 preserves compacted monotonic pos 100");
    h.backend.p3d.turn_of(56, thw);
    check(thw[0] == 106 && thw[1] == 106 && thw[2] == 106, "row 56 continues from post_sp.after_pos (105+1)");
}

void test_fast_pinned_snapshot_slots() {
    WireHarness h;
    h.backend.enable_fast_snaps = true;
    h.backend.scripted_next_tok = 17;

    // 1. SOPEN releases any stale fast slots before allocating session slots.
    const int rel_before_open = h.backend.fast_release_calls;
    auto ro = h.send("SOPEN hidden=0 snap_slots=2");
    check(ro.size() == 1 && ro[0].rfind("SOPENED ", 0) == 0, "fast snap: SOPEN succeeds");
    check(h.backend.fast_release_calls > rel_before_open, "fast snap: SOPEN calls release_fast_snap_slots");

    // 2. SFEED + SSNAP pre_speak uses fast path (0 slow saves).
    (void) h.send("SFEED want_logits=1 1,2,3,4");
    const std::vector<uint8_t> gdn_p4 = h.backend.gdn_state;
    auto sn0 = h.send("SSNAP pre_speak");
    check(sn0.size() == 1 && sn0[0].rfind("SSNAP_DONE tag=pre_speak pos=4 ", 0) == 0, "fast snap: initial SSNAP succeeds");
    check(h.backend.fast_save_calls == 1 && h.backend.slow_save_calls == 0,
          "fast snap: initial SSNAP uses save_state_slot_fast without slow save_state");

    // 3. Advance state, overwrite same tag pre_speak -> reuses exact same slot index!
    (void) h.send("SFEED want_logits=1 5,6,7");
    const std::vector<uint8_t> gdn_p7 = h.backend.gdn_state;
    check(gdn_p7 != gdn_p4, "fast snap: state diverged after second SFEED");
    auto sn1 = h.send("SSNAP pre_speak");
    check(sn1.size() == 1 && sn1[0].rfind("SSNAP_DONE tag=pre_speak pos=7 ", 0) == 0,
          "fast snap: overwrite SSNAP succeeds");
    check(h.backend.fast_save_calls == 2 && h.backend.slow_save_calls == 0 &&
              h.backend.fast_save_slot_history.size() == 2 &&
              h.backend.fast_save_slot_history[0] == h.backend.fast_save_slot_history[1],
          "fast snap: overwriting same tag reuses identical slot index");

    // 4. SGEN mutates state, then SRESTORE pre_speak uses fast load and restores byte-for-byte.
    (void) h.send("SGEN 3");
    check(h.backend.cur_pos == 10 && h.backend.gdn_state != gdn_p7, "fast snap: SGEN advanced pos and GDN state");
    auto sr0 = h.send("SRESTORE pre_speak");
    check(sr0.size() == 1 && sr0[0].rfind("SRESTORE_DONE tag=pre_speak pos=7 ", 0) == 0,
          "fast snap: SRESTORE succeeds");
    check(h.backend.fast_load_calls == 1 && h.backend.slow_load_calls == 0,
          "fast snap: SRESTORE uses load_state_slot_fast without slow load_state");
    check(h.backend.cur_pos == 7 && h.backend.gdn_state == gdn_p7, "fast snap: state restored byte-for-byte");

    // 5. Fast load returning false reports SERR cleanly.
    h.backend.fail_fast_load = true;
    auto sr_fail = h.send("SRESTORE pre_speak");
    check(sr_fail.size() == 1 && sr_fail[0] == "SERR fast snapshot restore failed",
          "fast snap: failed fast restore emits SERR");
    h.backend.fail_fast_load = false;

    // 6. Graceful fallback when fast save returns false (e.g. pinned alloc failure on overwrite).
    (void) h.send("SFEED want_logits=1 8,9");
    const std::vector<uint8_t> gdn_p9 = h.backend.gdn_state;
    h.backend.enable_fast_snaps = false;
    auto sn_fb = h.send("SSNAP pre_speak");
    check(sn_fb.size() == 1 && sn_fb[0].rfind("SSNAP_DONE tag=pre_speak pos=9 ", 0) == 0,
          "fast snap fallback: SSNAP succeeds via slow path");
    check(h.backend.slow_save_calls == 1, "fast snap fallback: fell back to save_state");
    (void) h.send("SGEN 2");
    auto sr_fb = h.send("SRESTORE pre_speak");
    check(sr_fb.size() == 1 && sr_fb[0].rfind("SRESTORE_DONE tag=pre_speak pos=9 ", 0) == 0,
          "fast snap fallback: SRESTORE succeeds via slow load_state");
    check(h.backend.slow_load_calls == 1 && h.backend.gdn_state == gdn_p9,
          "fast snap fallback: slow load restored byte-for-byte after fast->slow overwrite");

    // 7. Re-enable fast snaps, save a slot, then verify SCLOSE and re-SOPEN release fast slots.
    h.backend.enable_fast_snaps = true;
    (void) h.send("SSNAP second_slot");
    check(!h.backend.fast_slots.empty(), "fast snap: fast slot populated before SCLOSE");
    const int rel_before_close = h.backend.fast_release_calls;
    auto rc = h.send("SCLOSE");
    check(rc.size() == 1 && rc[0] == "SCLOSED", "fast snap: SCLOSE succeeds");
    check(h.backend.fast_release_calls > rel_before_close && h.backend.fast_slots.empty(),
          "fast snap: SCLOSE releases all fast snapshot slots");

    // Re-open while active releases fast slots cleanly too.
    (void) h.send("SOPEN hidden=0 snap_slots=2");
    (void) h.send("SFEED want_logits=0 1,2");
    (void) h.send("SSNAP pre_speak");
    check(!h.backend.fast_slots.empty(), "fast snap: slot populated before nested SOPEN");
    const int rel_before_reopen = h.backend.fast_release_calls;
    (void) h.send("SOPEN hidden=0 snap_slots=2");
    check(h.backend.fast_release_calls > rel_before_reopen && h.backend.fast_slots.empty(),
          "fast snap: re-SOPEN while active releases previous fast snapshot slots");
}

}   // namespace

int main() {
    namespace fs = std::filesystem;
    const fs::path tmpdir = fs::temp_directory_path() / "poly_duplex_session_test";
    std::error_code ec;
    fs::remove_all(tmpdir, ec);
    fs::create_directories(tmpdir, ec);

    test_parsers_and_error_boundaries();
    test_sve1_multispan_and_base_pos(tmpdir);
    test_shm_ring_wraparound_and_sgen(tmpdir);
    test_multimodal_duplex_pos3d_snap_restore_and_rollback(tmpdir);
    test_pos3d_map_compact();
    test_sslide_duplex_session();
    test_fast_pinned_snapshot_slots();

    fs::remove_all(tmpdir, ec);

    if (g_fails > 0) {
        std::fprintf(stderr, "poly_duplex_session_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("poly_duplex_session_test: OK\n");
    return 0;
}
