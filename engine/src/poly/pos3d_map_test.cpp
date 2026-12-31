// src/poly/pos3d_map_test.cpp - host-only unit tests for pos3d_map.hpp and omni_wire.hpp.
#include "omni_wire.hpp"
#include "pos3d_map.hpp"

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

int g_fails = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_fails;
    }
}

template <class Fn>
void check_throws(Fn&& fn, const char* msg) {
    bool threw = false;
    try {
        fn();
    } catch (const std::logic_error&) {
        threw = true;
    }
    check(threw, msg);
}

bool thw_eq(const int32_t* got, int32_t t, int32_t h, int32_t w) {
    return got[0] == t && got[1] == h && got[2] == w;
}

std::string percent_encode_for_test(const std::string& p) {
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

}   // namespace

int main() {
    using namespace strata::poly;

    // 1. Empty map behavior
    {
        Pos3dMap m;
        check(m.empty(), "empty initially");
        check(m.version() == 0, "initial version 0");
        const uint64_t h0 = m.hash();
        int32_t thw[3] = {-1, -1, -1};
        m.turn_of(0, thw);
        check(thw_eq(thw, 0, 0, 0), "empty turn_of(0)");
        m.turn_of(42, thw);
        check(thw_eq(thw, 42, 42, 42), "empty turn_of(42)");
        check(!m.overlaps(0, 100), "empty overlaps false");
        bool in_span = false;
        int64_t next_at = 100;
        m.next_boundary(5, 100, in_span, next_at);
        check(!in_span && next_at == 100, "empty next_boundary unchanged");
        check(m.clip_to_prefix(50).empty(), "empty clip_to_prefix");
        m.clear();
        check(m.version() == 1 && m.hash() == h0, "clear bumps version and keeps empty hash");
    }

    // 2. Single unsliced canvas span: <image> halo at row 9 (im.at - 1), 2x2 thumb at 10..13, </image> at 14
    {
        Pos3dSpan sp;
        sp.at = 9;
        sp.n = 6;   // <image> + 4 thumb + </image>
        const int32_t base = 9;
        sp.after_pos = base + 2 + 1;   // 12
        sp.thw = {
            base, base - 1, base - 1,   // row 9:  <image>
            base, base + 0, base + 0,   // row 10: thumb (0,0)
            base, base + 0, base + 1,   // row 11: thumb (0,1)
            base, base + 1, base + 0,   // row 12: thumb (1,0)
            base, base + 1, base + 1,   // row 13: thumb (1,1)
            base, base + 2, base + 2,   // row 14: </image>
        };
        Pos3dMap m;
        m.set({sp});
        check(!m.empty() && m.version() == 1, "single span set");
        int32_t thw[3];
        m.turn_of(0, thw);  check(thw_eq(thw, 0, 0, 0), "before span row 0");
        m.turn_of(8, thw);  check(thw_eq(thw, 8, 8, 8), "before span row 8");
        m.turn_of(9, thw);  check(thw_eq(thw, 9, 8, 8), "halo <image> row 9");
        m.turn_of(12, thw); check(thw_eq(thw, 9, 10, 9), "thumb (1,0) row 12");
        m.turn_of(14, thw); check(thw_eq(thw, 9, 11, 11), "halo </image> row 14");
        m.turn_of(15, thw); check(thw_eq(thw, 12, 12, 12), "after span row 15");
        m.turn_of(20, thw); check(thw_eq(thw, 17, 17, 17), "after span row 20");

        // overlaps edge cases (including can_record(1) single-row halo & post-span text boundaries)
        check(!m.overlaps(0, 9), "overlaps strictly before");
        check(!m.overlaps(8, 1), "overlaps(8, 1) strictly before halo");
        check(m.overlaps(0, 10), "overlaps hitting halo at 9");
        check(m.overlaps(9, 1), "overlaps(sp.at, 1) first halo row true");
        check(m.overlaps(14, 1), "overlaps(sp.at + sp.n - 1, 1) last halo row true");
        check(!m.overlaps(15, 1), "overlaps(sp.at + sp.n, 1) first text row after span false");
        check(!m.overlaps(15, 50), "overlaps strictly after");
        check(!m.overlaps(10, 0), "overlaps count=0");

        // next_boundary: im.at = 10, halo at 9 must stop text_run strictly before 9
        bool in_span = false;
        int64_t picture_at = 10;
        m.next_boundary(0, 100, in_span, picture_at);
        check(!in_span && picture_at == 9, "next_boundary lowers picture_at from im.at=10 to halo at 9");

        in_span = false;
        picture_at = 10;
        m.next_boundary(9, 100, in_span, picture_at);
        check(in_span, "next_boundary marks halo row 9 as in_span");

        in_span = false;
        picture_at = 100;
        m.next_boundary(15, 100, in_span, picture_at);
        check(!in_span && picture_at == 100, "next_boundary after span allows text_run");
    }

    // 3. Multi-slice 2x3 canvas span + tightly-adjacent 2-frame spans
    {
        // Frame 0: 2 rows x 3 cols of 2x2 slices => canvas 4x6, thumb 2x3 (6 tokens)
        // Layout: <image>(1) + thumb(6) + </image>(1) + row0: 3*(<slice>+4+</slice> = 6) = 18 + \n(1) + row1: 18 = 45
        Pos3dSpan f0;
        f0.at = 4;
        f0.n = 45;
        const int32_t b0 = 4;
        f0.after_pos = b0 + 6 + 1;   // max(4, 6) = 6 => after_pos = 11
        f0.thw.reserve(static_cast<size_t>(f0.n) * 3u);
        auto push3 = [](std::vector<int32_t>& dst, int32_t t, int32_t h, int32_t w) {
            dst.push_back(t);
            dst.push_back(h);
            dst.push_back(w);
        };
        push3(f0.thw, b0, b0 - 1, b0 - 1);   // <image>
        // thumb 2x3 mapped over 4x6: h=[0,3], w=[0,2,5]
        const int32_t th_h[2] = {0, 3};
        const int32_t th_w[3] = {0, 2, 5};
        for (int r = 0; r < 2; ++r)
            for (int c = 0; c < 3; ++c) push3(f0.thw, b0, b0 + th_h[r], b0 + th_w[c]);
        push3(f0.thw, b0, b0 + 4, b0 + 6);   // </image>
        for (int gr = 0; gr < 2; ++gr) {
            for (int gc = 0; gc < 3; ++gc) {
                const int32_t hoff = gr * 2, woff = gc * 2;
                push3(f0.thw, b0, b0 + hoff, b0 + woff);
                for (int sr = 0; sr < 2; ++sr)
                    for (int sc = 0; sc < 2; ++sc) push3(f0.thw, b0, b0 + hoff + sr, b0 + woff + sc);
                push3(f0.thw, b0, b0 + hoff + 1, b0 + woff + 1);
            }
            if (gr == 0) push3(f0.thw, b0, b0 + 1, b0 + 6);   // inter-row \n
        }
        check(static_cast<int64_t>(f0.thw.size()) == f0.n * 3, "2x3 span size 45*3");

        // Tightly adjacent frame 1 separated by 1 gap token (\n at row 49):
        // gap row 49 gets 1D pos = f0.after_pos = 11; +1 buffer => b1 = 13, halo_lo = 12.
        Pos3dSpan f1;
        f1.at = 50;
        f1.n = 4;   // <image> + 1x2 thumb + </image>
        const int32_t b1 = 13;
        f1.after_pos = b1 + 2 + 1;   // 16
        f1.thw = {
            b1, b1 - 1, b1 - 1,
            b1, b1, b1,
            b1, b1, b1 + 1,
            b1, b1 + 1, b1 + 2,
        };

        Pos3dMap m;
        m.set({f0});
        const uint64_t v1 = m.version();
        m.append(f1);
        check(m.version() == v1 + 1 && m.spans().size() == 2, "append frame 1");

        int32_t thw[3];
        m.turn_of(4 + 26, thw); check(thw_eq(thw, b0, b0 + 1, b0 + 6), "2x3 inter-row newline coord");
        m.turn_of(49, thw);     check(thw_eq(thw, 11, 11, 11), "inter-frame gap token 1D pos");
        m.turn_of(50, thw);     check(thw_eq(thw, 13, 12, 12), "frame 1 halo after +1 buffer");
        m.turn_of(54, thw);     check(thw_eq(thw, 16, 16, 16), "post-frame1 text pos");
        m.turn_of(60, thw);     check(thw_eq(thw, 22, 22, 22), "post-frame1 text pos +6");

        // clip_to_prefix
        check(m.clip_to_prefix(48).empty(), "clip before end of f0");
        check(m.clip_to_prefix(49).size() == 1, "clip exact end of f0");
        check(m.clip_to_prefix(53).size() == 1, "clip mid f1 keeps only f0");
        check(m.clip_to_prefix(54).size() == 2, "clip exact end of f1 keeps both");

        // truncate: exact parity with clip_pos3d_to_prefix (drops any span not fully within [0, cut))
        for (int64_t cut : {int64_t{60}, int64_t{54}, int64_t{52}, int64_t{50}, int64_t{49}, int64_t{20}, int64_t{4}, int64_t{0}}) {
            Pos3dMap tmap = m;
            tmap.truncate(cut);
            const auto clipped = clip_pos3d_to_prefix(m.spans(), cut);
            check(tmap.spans().size() == clipped.size(), "truncate span count matches clip_pos3d_to_prefix");
            Pos3dMap cmap;
            cmap.set(clipped);
            check(tmap.hash() == cmap.hash(), "truncate hash matches clip_pos3d_to_prefix");
        }
        {
            // Mid-f1 cut (52) drops partial f1 -> turn_of(52) continues smoothly from f0.after_pos (11 + (52 - 49) = 14)
            Pos3dMap tmap = m;
            tmap.truncate(52);
            check(tmap.spans().size() == 1 && tmap.spans()[0].at == 4, "truncate mid-f1 drops partial f1");
            tmap.turn_of(52, thw);
            check(thw_eq(thw, 14, 14, 14), "post-truncate mid-f1 turn_of continues 1D from f0.after_pos");
            // Mid-f0 cut (20) drops partial f0 -> empty map, turn_of(20) == (20, 20, 20)
            tmap.truncate(20);
            check(tmap.empty(), "truncate mid-f0 drops partial f0");
            tmap.turn_of(20, thw);
            check(thw_eq(thw, 20, 20, 20), "post-truncate empty turn_of returns 1D cut pos");
            check_throws([&] { tmap.truncate(-1); }, "truncate negative throws");
        }

        // append validation & strong exception safety
        Pos3dMap amap;
        amap.set({f0});
        const uint64_t vh = amap.hash();
        Pos3dSpan overlap = f1;
        overlap.at = 48;   // overlaps f0 [4, 49)
        check_throws([&] { amap.append(overlap); }, "append overlapping span throws");
        check(amap.spans().size() == 1 && amap.hash() == vh, "failed append leaves map intact");

        // SP3D binary + inline:<base64> + file:<percent_encoded> roundtrip
        const std::vector<uint8_t> raw = encode_sp3d_bytes(m.spans());
        std::vector<Pos3dSpan> decoded;
        std::string err;
        check(parse_sp3d_bytes(raw.data(), raw.size(), decoded, err) && err.empty(), "SP3D binary decode");
        Pos3dMap m_dec;
        m_dec.set(decoded);
        check(m_dec.hash() == m.hash() && m_dec.spans().size() == 2, "SP3D binary hash match");

        const std::string inline_spec = "inline:" + base64_encode(raw.data(), raw.size());
        std::vector<Pos3dSpan> dec_inline;
        check(parse_pos3d_spec(inline_spec, dec_inline, err) && err.empty(), "inline:<base64> decode");
        Pos3dMap m_inl;
        m_inl.set(dec_inline);
        check(m_inl.hash() == m.hash(), "inline:<base64> hash match");

        namespace fs = std::filesystem;
        const fs::path tmpdir = fs::temp_directory_path() / "poly_pos3d_map_test";
        std::error_code ec;
        fs::create_directories(tmpdir, ec);
        const fs::path sp_file = tmpdir / "a b,c:d.sp3d";
        {
            std::FILE* fp = std::fopen(sp_file.string().c_str(), "wb");
            check(fp != nullptr, "open sp3d file for write");
            if (fp) {
                check(std::fwrite(raw.data(), 1, raw.size(), fp) == raw.size(), "write sp3d file");
                std::fclose(fp);
            }
        }
        const std::string file_spec = "file:" + percent_encode_for_test(sp_file.string());
        std::vector<Pos3dSpan> dec_file;
        check(parse_pos3d_spec(file_spec, dec_file, err) && err.empty(), "file:<percent_encoded> decode");
        Pos3dMap m_file;
        m_file.set(dec_file);
        check(m_file.hash() == m.hash(), "file:<percent_encoded> hash match");

        // 0-byte plain .sve file must be rejected by take_pictures_impl
        const fs::path empty_sve = tmpdir / "empty.sve";
        {
            std::FILE* fp = std::fopen(empty_sve.string().c_str(), "wb");
            check(fp != nullptr, "open empty.sve for write");
            if (fp) std::fclose(fp);
        }
        struct TestImg { int64_t at = 0; int n = 0, nx = 0; const float* rows = nullptr; };
        PicturesT<TestImg> empty_pics;
        std::vector<int32_t> empty_ids = {1, 2, 3};
        const std::string empty_err = take_pictures_impl(empty_sve.string(), 99, 8, empty_ids, empty_pics);
        check(!empty_err.empty(), "take_pictures_impl rejects 0-byte plain .sve file");

        fs::remove_all(tmpdir, ec);
    }

    // 4. Malformed inputs rejection
    {
        Pos3dMap m;
        Pos3dSpan bad_at{-1, 1, 1, {0, 0, 0}};
        Pos3dSpan bad_n{0, 0, 1, {}};
        Pos3dSpan bad_after{0, 1, -1, {0, 0, 0}};
        Pos3dSpan bad_thw{0, 2, 2, {0, 0, 0}};
        Pos3dSpan a{5, 3, 8, {5, 5, 5, 5, 5, 6, 5, 6, 5}};
        Pos3dSpan b{7, 1, 9, {7, 7, 7}};   // overlaps a [5, 8)
        Pos3dSpan c{2, 1, 3, {2, 2, 2}};   // out of order
        check_throws([&] { m.set({bad_at}); }, "reject negative at");
        check_throws([&] { m.set({bad_n}); }, "reject n=0");
        check_throws([&] { m.set({bad_after}); }, "reject negative after_pos");
        check_throws([&] { m.set({bad_thw}); }, "reject mismatched thw size");
        check_throws([&] { m.set({a, b}); }, "reject overlapping spans");
        check_throws([&] { m.set({a, c}); }, "reject out-of-order spans");

        std::vector<Pos3dSpan> out;
        std::string err;
        const std::vector<uint8_t> good = encode_sp3d_bytes({a});
        check(!parse_sp3d_bytes(good.data(), 8, out, err), "reject truncated SP3D header");
        {
            auto bad = good;
            bad[0] = 'X';
            check(!parse_sp3d_bytes(bad.data(), bad.size(), out, err), "reject bad magic");
        }
        {
            auto bad = good;
            bad[4] = 2;
            check(!parse_sp3d_bytes(bad.data(), bad.size(), out, err), "reject unsupported version");
        }
        {
            auto bad = good;
            bad.pop_back();
            check(!parse_sp3d_bytes(bad.data(), bad.size(), out, err), "reject truncated thw");
        }
        {
            auto bad = good;
            bad.push_back(0);
            check(!parse_sp3d_bytes(bad.data(), bad.size(), out, err), "reject trailing bytes");
        }
        check(!parse_pos3d_spec("inline:not!base64", out, err), "reject bad base64 chars");
        check(!parse_pos3d_spec("inline:ABC", out, err), "reject non-multiple-of-4 base64");
        check(!parse_pos3d_spec("inline:AB==", out, err), "reject non-zero base64 padding bits");
        check(!parse_pos3d_spec("unknown:AAAA", out, err), "reject unknown scheme");
        check(!parse_pos3d_spec("file:/nonexistent/path/to/missing.sp3d", out, err), "reject missing file");
    }

    // 5. apply_pos3d_prefix_salt: determinism, 0-op when empty, coordinate sensitivity, PROBE_PREFIX parity
    {
        const std::vector<int32_t> base = {10, 20, -100, -101, -102, 30, 40};
        std::vector<int32_t> unchanged = base;
        apply_pos3d_prefix_salt(unchanged, {});
        check(unchanged == base, "apply_pos3d_prefix_salt 0-op when empty");

        Pos3dSpan s1{1, 5, 10, {1, 0, 0, 1, 1, 1, 1, 1, 2, 1, 2, 1, 1, 3, 3}};
        Pos3dSpan s2 = s1;
        s2.after_pos = 12;
        Pos3dSpan s3 = s1;
        s3.thw[7] = 99;

        std::vector<int32_t> salted1 = base, salted1_again = base, salted2 = base, salted3 = base;
        apply_pos3d_prefix_salt(salted1, {s1});
        apply_pos3d_prefix_salt(salted1_again, {s1});
        apply_pos3d_prefix_salt(salted2, {s2});
        apply_pos3d_prefix_salt(salted3, {s3});

        check(salted1 == salted1_again, "prefix salt deterministic");
        check(salted1[0] == 10 && salted1[1] == 20 && salted1[5] == 30 && salted1[6] == 40,
              "positive tokens (including halo <image> and </image>) untouched");
        for (size_t idx : {2u, 3u, 4u}) {
            check(salted1[idx] < 0 && salted1[idx] >= -(1 << 30), "salted negative ID in [-2^30, -1]");
            check(salted1[idx] != base[idx], "salted ID differs from unsalted");
        }
        check(salted1 != salted2, "different after_pos yields different salted IDs");
        check(salted1 != salted3, "different thw coord yields different salted IDs");

        // Verify PROBE_PREFIX parsing accepts pos3d=<spec>
        const std::vector<uint8_t> sp_raw = encode_sp3d_bytes({s1});
        const std::string sp_spec = "inline:" + base64_encode(sp_raw.data(), sp_raw.size());
        const std::string probe_line =
            "PROBE_PREFIX image_pad=99 img_meta=3:1:0123456789abcdef pos3d=" + sp_spec + " 10,20,99,99,99,30,40";
        int32_t pad = -1;
        std::vector<ImageMeta> metas;
        std::vector<int32_t> pids;
        std::string parsed_spec;
        auto parse_csv = [](const char* p, std::vector<int32_t>& out) -> bool {
            out.clear();
            while (*p == ' ') ++p;
            while (*p) {
                char* end = nullptr;
                long v = std::strtol(p, &end, 10);
                if (end == p) return false;
                out.push_back(static_cast<int32_t>(v));
                p = end;
                if (*p == ',') ++p;
                else if (*p != '\0') return false;
            }
            return !out.empty();
        };
        const std::string perr = parse_probe_prefix_impl(probe_line, pad, metas, pids, nullptr, parse_csv, &parsed_spec);
        check(perr.empty() && pad == 99 && metas.size() == 1 && parsed_spec == sp_spec && pids.size() == 7,
              "parse_probe_prefix_impl parses pos3d=");
    }

    if (g_fails > 0) {
        std::fprintf(stderr, "poly_pos3d_map_test: %d failure(s)\n", g_fails);
        return 1;
    }
    std::printf("poly_pos3d_map_test: OK\n");
    return 0;
}
