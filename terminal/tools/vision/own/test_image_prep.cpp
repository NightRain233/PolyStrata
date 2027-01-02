// tools/vision/own/test_image_prep.cpp - own_prep_check: our picture preparation against mtmd's, bit for bit.
//
//   strata-vision-own-prep-check <mmproj.gguf> <oracle dir> <min_tokens> <max_tokens> <image> [<image> ...]
// The oracle files come from strata-vision-prep-oracle (oracle_prep.cpp) run with the same limits.  For every image: our decode, smart_resize,
// bicubic resize with padding and normalisation must reproduce mtmd's float buffer exactly (same size, every value equal).
// Without images it only runs the self-checks of smart_resize.
#include "image_prep.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

using namespace strata_vit;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

static std::string base_name(const std::string& p) {
    const size_t s = p.find_last_of("/\\");
    return s == std::string::npos ? p : p.substr(s + 1);
}

// Minimal baseline 4:4:4 RGB JPEG encoder for self-contained MPO + EXIF orientation tests.
// Generates an (8 * blocks_x) x 8 JPEG where each 8x8 block's Y/Cb/Cr channels have specified (DC, vertical AC[0,1])
// coefficients, giving distinct asymmetric corner colors without external image files.
static std::vector<uint8_t> make_synthetic_jpeg(int blocks_x, const int coeffs[][3][2], bool with_dri_rst = false) {
    std::vector<uint8_t> b;
    auto u8 = [&](uint8_t v) { b.push_back(v); };
    auto u16 = [&](uint16_t v) { u8((uint8_t) (v >> 8)); u8((uint8_t) (v & 0xFF)); };
    auto seg = [&](uint8_t marker, const std::vector<uint8_t>& body) {
        u8(0xFF); u8(marker);
        u16((uint16_t) (body.size() + 2));
        b.insert(b.end(), body.begin(), body.end());
    };
    u8(0xFF); u8(0xD8);   // SOI
    // DQT: table 0, 8-bit precision, all quantization steps = 1
    {
        std::vector<uint8_t> q(65, 1);
        q[0] = 0x00;
        seg(0xDB, q);
    }
    // SOF0: 8-bit, height=8, width=8*blocks_x, 3 components (4:4:4)
    {
        const uint16_t w = (uint16_t) (blocks_x * 8);
        std::vector<uint8_t> sof = {8, 0, 8, (uint8_t) (w >> 8), (uint8_t) (w & 0xFF), 3,
                                    1, 0x11, 0,  2, 0x11, 0,  3, 0x11, 0};
        seg(0xC0, sof);
    }
    // DHT DC table 0: 12 4-bit codes -> categories 0..11
    {
        std::vector<uint8_t> dht(1 + 16 + 12, 0);
        dht[0] = 0x00;
        dht[4] = 12;
        for (int i = 0; i < 12; ++i) dht[17 + i] = (uint8_t) i;
        seg(0xC4, dht);
    }
    // DHT AC table 0: 11 4-bit codes -> 0x00 (EOB), 0x11..0x1A (run=1 zero + cat 1..10 for zig-zag index 2)
    {
        std::vector<uint8_t> dht(1 + 16 + 11, 0);
        dht[0] = 0x10;
        dht[4] = 11;
        dht[17] = 0x00;
        for (int i = 1; i <= 10; ++i) dht[17 + i] = (uint8_t) (0x10 | i);
        seg(0xC4, dht);
    }
    if (with_dri_rst && blocks_x > 1) {
        seg(0xDD, {0x00, 0x01});   // DRI = 1 MCU
    }
    // SOS: 3 components using DC/AC table 0
    seg(0xDA, {3, 1, 0x00, 2, 0x00, 3, 0x00, 0x00, 0x3F, 0x00});

    // Entropy stream (MSB-first with 0xFF -> 0xFF 0x00 byte stuffing)
    uint32_t bitbuf = 0;
    int bitcnt = 0;
    auto put_bits = [&](uint32_t val, int nbits) {
        for (int i = nbits - 1; i >= 0; --i) {
            bitbuf = (bitbuf << 1) | ((val >> i) & 1u);
            if (++bitcnt == 8) {
                const uint8_t byte = (uint8_t) (bitbuf & 0xFFu);
                u8(byte);
                if (byte == 0xFF) u8(0x00);
                bitbuf = 0;
                bitcnt = 0;
            }
        }
    };
    auto flush_bits = [&]() {
        if (bitcnt > 0) {
            const uint8_t byte = (uint8_t) ((bitbuf << (8 - bitcnt)) | ((1u << (8 - bitcnt)) - 1u));
            u8(byte);
            if (byte == 0xFF) u8(0x00);
            bitbuf = 0;
            bitcnt = 0;
        }
    };
    auto val_cat = [](int v) -> int {
        int a = v < 0 ? -v : v;
        int c = 0;
        while (a > 0) { ++c; a >>= 1; }
        return c;
    };
    auto val_bits = [](int v, int cat) -> uint32_t {
        return v >= 0 ? (uint32_t) v : (uint32_t) (v + (1 << cat) - 1);
    };

    int prev_dc[3] = {0, 0, 0};
    for (int bx = 0; bx < blocks_x; ++bx) {
        for (int c = 0; c < 3; ++c) {
            const int diff = coeffs[bx][c][0] - prev_dc[c];
            prev_dc[c] = coeffs[bx][c][0];
            const int dc_cat = val_cat(diff);
            put_bits((uint32_t) dc_cat, 4);
            if (dc_cat > 0) put_bits(val_bits(diff, dc_cat), dc_cat);
            const int ac2 = coeffs[bx][c][1];
            if (ac2 != 0) {
                const int ac_cat = val_cat(ac2);
                put_bits((uint32_t) ac_cat, 4);   // symbol (0x10 | ac_cat) has 4-bit code = ac_cat
                put_bits(val_bits(ac2, ac_cat), ac_cat);
            }
            put_bits(0u, 4);   // EOB (0x00 has 4-bit code 0)
        }
        if (with_dri_rst && bx + 1 < blocks_x) {
            flush_bits();
            u8(0xFF);
            u8((uint8_t) (0xD0 + (bx & 7)));
            prev_dc[0] = prev_dc[1] = prev_dc[2] = 0;
        }
    }
    flush_bits();
    u8(0xFF); u8(0xD9);   // EOI
    return b;
}

static std::vector<uint8_t> make_app_seg(uint8_t marker, const std::vector<uint8_t>& payload) {
    std::vector<uint8_t> seg;
    seg.push_back(0xFF);
    seg.push_back(marker);
    const uint16_t len = (uint16_t) (payload.size() + 2);
    seg.push_back((uint8_t) (len >> 8));
    seg.push_back((uint8_t) (len & 0xFF));
    seg.insert(seg.end(), payload.begin(), payload.end());
    return seg;
}

static std::vector<uint8_t> make_exif_app1(uint16_t orient, bool le, bool with_embedded_thumb,
                                           uint16_t magic = 42, uint32_t ifd0_off = 8,
                                           uint16_t n_entries = 1, uint16_t tag_type = 3, uint32_t tag_count = 1) {
    std::vector<uint8_t> p = {'E', 'x', 'i', 'f', 0, 0};
    auto put16 = [&](uint16_t v) {
        if (le) { p.push_back((uint8_t) (v & 0xFF)); p.push_back((uint8_t) (v >> 8)); }
        else { p.push_back((uint8_t) (v >> 8)); p.push_back((uint8_t) (v & 0xFF)); }
    };
    auto put32 = [&](uint32_t v) {
        if (le) {
            p.push_back((uint8_t) (v & 0xFF)); p.push_back((uint8_t) ((v >> 8) & 0xFF));
            p.push_back((uint8_t) ((v >> 16) & 0xFF)); p.push_back((uint8_t) (v >> 24));
        } else {
            p.push_back((uint8_t) (v >> 24)); p.push_back((uint8_t) ((v >> 16) & 0xFF));
            p.push_back((uint8_t) ((v >> 8) & 0xFF)); p.push_back((uint8_t) (v & 0xFF));
        }
    };
    p.push_back(le ? 'I' : 'M');
    p.push_back(le ? 'I' : 'M');
    put16(magic);
    put32(ifd0_off);
    put16(n_entries);
    put16(0x0112);       // Orientation tag
    put16(tag_type);     // SHORT = 3
    put32(tag_count);    // count = 1
    put16(orient);
    put16(0);
    put32(0);            // next IFD offset = 0
    if (with_embedded_thumb) {
        // Embedded JPEG thumbnail inside APP1 payload containing both SOI (FF D8) and EOI (FF D9)
        const uint8_t thumb[] = {0xFF, 0xD8, 0xFF, 0xE0, 0x00, 0x04, 0x00, 0x00, 0xFF, 0xDA, 0x00, 0x02, 0x12, 0x34, 0xFF, 0xD9};
        p.insert(p.end(), thumb, thumb + sizeof(thumb));
    }
    return make_app_seg(0xE1, p);
}

static std::vector<uint8_t> inject_after_soi(const std::vector<uint8_t>& jpeg, const std::vector<uint8_t>& extra) {
    std::vector<uint8_t> out;
    out.reserve(jpeg.size() + extra.size());
    out.insert(out.end(), jpeg.begin(), jpeg.begin() + 2);
    out.insert(out.end(), extra.begin(), extra.end());
    out.insert(out.end(), jpeg.begin() + 2, jpeg.end());
    return out;
}

static ImageU8 expected_orient(const ImageU8& src, int orient) {
    if (orient == 1) return src;
    const int w = src.w, h = src.h;
    const int nw = orient >= 5 ? h : w;
    const int nh = orient >= 5 ? w : h;
    ImageU8 dst;
    dst.w = nw; dst.h = nh;
    dst.rgb.resize((size_t) nw * (size_t) nh * 3);
    for (int dy = 0; dy < nh; ++dy) {
        for (int dx = 0; dx < nw; ++dx) {
            int sx = dx, sy = dy;
            switch (orient) {
                case 2: sx = w - 1 - dx; sy = dy; break;
                case 3: sx = w - 1 - dx; sy = h - 1 - dy; break;
                case 4: sx = dx;         sy = h - 1 - dy; break;
                case 5: sx = dy;         sy = dx; break;
                case 6: sx = dy;         sy = h - 1 - dx; break;
                case 7: sx = w - 1 - dy; sy = h - 1 - dx; break;
                case 8: sx = w - 1 - dy; sy = dx; break;
                default: break;
            }
            const size_t s = ((size_t) sy * w + sx) * 3;
            const size_t d = ((size_t) dy * nw + dx) * 3;
            dst.rgb[d + 0] = src.rgb[s + 0];
            dst.rgb[d + 1] = src.rgb[s + 1];
            dst.rgb[d + 2] = src.rgb[s + 2];
        }
    }
    return dst;
}

static void test_jpeg_mpo_and_exif_orientation() {
    // Frame 0: 16x8 RGB JPEG with 2 distinct asymmetric 8x8 blocks (vertical gradient in each block -> 4 distinct corners).
    const int f0_coeffs[2][3][2] = {
        {{0, 0},     {0, -400},   {0, 400}},     // left 8x8: red/orange top, blue/cyan bottom
        {{320, -320}, {-320, 0},  {-320, 0}},    // right 8x8: dark green top, bright lime bottom
    };
    // Frame 1 (secondary MPO image): 8x8 solid purple
    const int f1_coeffs[1][3][2] = {
        {{-200, 0}, {300, 0}, {300, 0}},
    };
    const std::vector<uint8_t> frame0 = make_synthetic_jpeg(2, f0_coeffs, true);
    const std::vector<uint8_t> frame1 = make_synthetic_jpeg(1, f1_coeffs, false);

    ImageU8 ref0;
    std::string err;
    CHECK(image_decode(frame0.data(), frame0.size(), ref0, err));
    CHECK(ref0.w == 16 && ref0.h == 8 && ref0.rgb.size() == 16 * 8 * 3);
    // Verify all 4 corners of ref0 are pairwise distinct so every D4 symmetry is uniquely observable
    auto corner = [&](const ImageU8& im, int x, int y) {
        const size_t o = ((size_t) y * im.w + x) * 3;
        return std::vector<uint8_t>{im.rgb[o], im.rgb[o + 1], im.rgb[o + 2]};
    };
    const auto c_tl = corner(ref0, 0, 0);
    const auto c_tr = corner(ref0, 15, 0);
    const auto c_bl = corner(ref0, 0, 7);
    const auto c_br = corner(ref0, 15, 7);
    CHECK(c_tl != c_tr && c_tl != c_bl && c_tl != c_br && c_tr != c_bl && c_tr != c_br && c_bl != c_br);

    // XMP APP1 segment (must be skipped before Exif APP1) + APP2 MPF segment
    const std::string xmp_str = std::string("http://ns.adobe.com/xap/1.0/\0<x:xmpmeta/>", 41);
    const std::vector<uint8_t> xmp_app1 = make_app_seg(0xE1, std::vector<uint8_t>(xmp_str.begin(), xmp_str.end()));
    const std::vector<uint8_t> mpf_payload = {'M', 'P', 'F', 0, 'I', 'I', 0x2A, 0x00, 0x08, 0x00, 0x00, 0x00, 0x00, 0x00};
    const std::vector<uint8_t> mpf_app2 = make_app_seg(0xE2, mpf_payload);

    // Full MPO test across all 8 orientations x both little-endian ("II") and big-endian ("MM")
    for (int le_i = 0; le_i < 2; ++le_i) {
        const bool le = (le_i == 0);
        for (int orient = 1; orient <= 8; ++orient) {
            const std::vector<uint8_t> exif_app1 = make_exif_app1((uint16_t) orient, le, true);
            std::vector<uint8_t> headers;
            headers.insert(headers.end(), xmp_app1.begin(), xmp_app1.end());
            headers.insert(headers.end(), exif_app1.begin(), exif_app1.end());
            headers.insert(headers.end(), mpf_app2.begin(), mpf_app2.end());
            const std::vector<uint8_t> primary = inject_after_soi(frame0, headers);
            std::vector<uint8_t> mpo = primary;
            mpo.insert(mpo.end(), frame1.begin(), frame1.end());

            // jpeg_primary_frame_len must skip embedded APP1 thumbnail FF D9 and stop exactly at primary EOI
            CHECK(jpeg_primary_frame_len(mpo.data(), mpo.size()) == primary.size());
            CHECK(jpeg_exif_orientation(mpo.data(), mpo.size()) == orient);

            ImageU8 decoded;
            CHECK(image_decode(mpo.data(), mpo.size(), decoded, err));
            const ImageU8 want = expected_orient(ref0, orient);
            CHECK(decoded.w == want.w && decoded.h == want.h && decoded.rgb == want.rgb);
        }
    }

    // Missing primary EOI: Frame 0 with trailing FF D9 stripped directly followed by Frame 1's FF D8 -> stops right before FF D8
    {
        const std::vector<uint8_t> exif_app1 = make_exif_app1(6, true, true);
        std::vector<uint8_t> primary_no_eoi = inject_after_soi(frame0, exif_app1);
        CHECK(primary_no_eoi.size() >= 2 && primary_no_eoi[primary_no_eoi.size() - 2] == 0xFF && primary_no_eoi.back() == 0xD9);
        primary_no_eoi.resize(primary_no_eoi.size() - 2);
        std::vector<uint8_t> mpo_no_eoi = primary_no_eoi;
        mpo_no_eoi.insert(mpo_no_eoi.end(), frame1.begin(), frame1.end());
        CHECK(jpeg_primary_frame_len(mpo_no_eoi.data(), mpo_no_eoi.size()) == primary_no_eoi.size());
        ImageU8 decoded;
        CHECK(image_decode(mpo_no_eoi.data(), mpo_no_eoi.size(), decoded, err));
        const ImageU8 want = expected_orient(ref0, 6);
        CHECK(decoded.w == want.w && decoded.h == want.h && decoded.rgb == want.rgb);
    }

    // Multi-scan / progressive JPEG framing: SOS -> entropy -> DHT -> SOS -> entropy -> EOI + Frame 1
    {
        std::vector<uint8_t> prog = {
            0xFF, 0xD8,
            0xFF, 0xDA, 0x00, 0x04, 0x01, 0x00,   // scan 1 header
            0x12, 0xFF, 0x00, 0x34,               // scan 1 entropy with stuffed FF 00
            0xFF, 0xC4, 0x00, 0x04, 0xAA, 0xBB,   // intermediate DHT between scans
            0xFF, 0xDA, 0x00, 0x04, 0x02, 0x00,   // scan 2 header
            0x56, 0xFF, 0xD0, 0x78,               // scan 2 entropy with RST0
            0xFF, 0xD9,                           // real primary EOI
        };
        const size_t primary_len = prog.size();
        prog.insert(prog.end(), frame1.begin(), frame1.end());
        CHECK(jpeg_primary_frame_len(prog.data(), prog.size()) == primary_len);
    }

    // Hostile / malformed inputs: never crash, return orientation 1, and decode safely when attached to valid JPEG
    {
        CHECK(jpeg_primary_frame_len(nullptr, 0) == 0);
        CHECK(jpeg_exif_orientation(nullptr, 0) == 1);
        const uint8_t png_sig[] = {0x89, 'P', 'N', 'G', 0x0D, 0x0A, 0x1A, 0x0A};
        CHECK(jpeg_primary_frame_len(png_sig, sizeof(png_sig)) == sizeof(png_sig));
        CHECK(jpeg_exif_orientation(png_sig, sizeof(png_sig)) == 1);

        // Truncated JPEG without EOI -> returns full length safely
        const uint8_t trunc[] = {0xFF, 0xD8, 0xFF, 0xE1, 0x00, 0x20, 'E', 'x', 'i', 'f', 0, 0};
        CHECK(jpeg_primary_frame_len(trunc, sizeof(trunc)) == sizeof(trunc));
        CHECK(jpeg_exif_orientation(trunc, sizeof(trunc)) == 1);

        const std::vector<std::vector<uint8_t>> hostile_app1s = {
            make_exif_app1(6, true, false, 99),                 // bad TIFF magic (!= 42)
            make_exif_app1(6, true, false, 42, 0xFFFFFFFFu),    // huge IFD0 offset (overflow check)
            make_exif_app1(6, true, false, 42, 8, 0xFFFFu),     // huge n_entries (overflow check)
            make_exif_app1(0, true, false),                     // invalid orientation 0
            make_exif_app1(9, true, false),                     // invalid orientation 9
            make_exif_app1(999, false, false),                  // invalid orientation 999 (BE)
            make_exif_app1(6, true, false, 42, 8, 1, 4, 1),     // wrong tag type (LONG != SHORT)
            make_exif_app1(6, true, false, 42, 8, 1, 3, 0),     // zero tag count
            make_exif_app1(6, true, false, 42, 8, 1, 3, 3),     // count > 1 (EXIF 2.32 requires Count == 1; external offset, not inline value)
            make_app_seg(0xE1, {'E', 'x', 'i', 'f', 0, 0, 'I', 'I', 42}),   // truncated TIFF header
        };
        for (const auto& bad_app1 : hostile_app1s) {
            const std::vector<uint8_t> jpg = inject_after_soi(frame0, bad_app1);
            CHECK(jpeg_exif_orientation(jpg.data(), jpg.size()) == 1);
            ImageU8 decoded;
            CHECK(image_decode(jpg.data(), jpg.size(), decoded, err));
            CHECK(decoded.w == ref0.w && decoded.h == ref0.h && decoded.rgb == ref0.rgb);
        }
    }
}

int main(int argc, char** argv) {
    // --- smart_resize self-checks (the 32-aligned sides and the pixel bounds) ---
    {
        const int align = 32, mn = 8 * 1024, mx = 4096 * 1024;
        for (int w : {1, 2, 31, 33, 64, 100, 640, 800, 1000, 1024, 3000, 4000, 8000, 20000})
            for (int h : {1, 3, 32, 45, 90, 400, 450, 517, 1024, 3000, 8000}) {
                const Size2 s = smart_resize(w, h, align, mn, mx);
                CHECK(s.w >= align && s.h >= align && s.w % align == 0 && s.h % align == 0);
                CHECK((long long) s.w * s.h <= (long long) mx + 2LL * align * (s.w + s.h));   // the floor of each side can only shrink it
                if ((long long) w * h * 4 >= mn && (long long) w * h <= mx / 2) CHECK((long long) s.w * s.h >= mn / 2);
            }
        CHECK(smart_resize(640, 400, 32, 8192, 4194304) == (Size2{640, 416}));
        CHECK(smart_resize(1024, 1024, 32, 8192, 4194304) == (Size2{1024, 1024}));
        CHECK(smart_resize(64, 48, 32, 8192, 4194304).w * smart_resize(64, 48, 32, 8192, 4194304).h >= 8192);
        CHECK(smart_resize(0, 5, 32, 8192, 4194304) == (Size2{0, 0}));
    }
    {   // Pixtral's dynamic size: align 28, 8..1024 merged tokens; the sizes mtmd gave the test pictures
        VitGeometry g;
        g.projector = "pixtral";
        g.patch = 14;
        g.merge = 2;
        g.min_tokens = 8;
        g.max_tokens = 1024;
        CHECK(g.align() == 28);
        CHECK(prepared_size(64, 48, g, 0, 0) == (Size2{112, 84}));
        CHECK(prepared_size(333, 333, g, 0, 0) == (Size2{336, 336}));
        CHECK(prepared_size(640, 400, g, 0, 0) == (Size2{644, 392}));
    }
    // --- MiniCPM-V 4.7's tiles: the shapes poly.10's reader (mtmd, llama.cpp 69f201a2) cut the test pictures into (overview, slice, grid) ---
    {
        VitGeometry g;
        g.projector = "minicpmv4_7";
        g.patch = 14;
        g.merge = 4;
        g.slice_size = 448;
        g.max_slices = 9;
        struct Want {
            int w, h;
            Size2 ov, cell;
            int gx, gy;
        };
        const Want want[] = {
            {64, 48, {504, 392}, {0, 0}, 0, 0},           // tiny_64x48: one tile, stretched up to a tile's area
            {333, 333, {448, 448}, {0, 0}, 0, 0},         // odd_333x333
            {90, 1000, {112, 1512}, {0, 0}, 0, 0},        // tall_90x1000
            {1024, 1024, {448, 448}, {560, 392}, 2, 3},   // big1024: 2 x 3 slices
            {1600, 1200, {504, 392}, {504, 392}, 3, 3},   // photo_1600x1200: 3 x 3 slices
        };
        for (const Want& c : want) {
            Size2 ov, cell;
            int gx = -1, gy = -1;
            tile_sizes(c.w, c.h, g, ov, cell, gx, gy);
            CHECK(ov == c.ov && cell == c.cell && gx == c.gx && gy == c.gy);
        }
        // prepare_overview must be bit-identical to prepare_tiles().overview for both single-tile and multi-slice inputs
        g.mean[0] = g.mean[1] = g.mean[2] = 0.5f;
        g.stdv[0] = g.stdv[1] = g.stdv[2] = 0.5f;
        for (Size2 sz : std::vector<Size2>{{64, 48}, {1024, 1024}}) {
            ImageU8 img;
            img.w = sz.w;
            img.h = sz.h;
            img.rgb.resize((size_t) sz.w * sz.h * 3);
            for (int y = 0; y < sz.h; ++y) {
                for (int x = 0; x < sz.w; ++x) {
                    const size_t off = ((size_t) y * sz.w + x) * 3;
                    img.rgb[off + 0] = (uint8_t) ((x * 7 + y * 3) & 255);
                    img.rgb[off + 1] = (uint8_t) ((x * 11 + y * 5 + 17) & 255);
                    img.rgb[off + 2] = (uint8_t) ((x * 13 + y * 19 + 41) & 255);
                }
            }
            TiledImage ti;
            PreparedImage ov_only;
            std::string perr;
            CHECK(prepare_tiles(img, g, ti, perr));
            CHECK(prepare_overview(img, g, ov_only, perr));
            CHECK(ov_only.w == ti.overview.w && ov_only.h == ti.overview.h);
            CHECK(ov_only.chw.size() == ti.overview.chw.size());
            CHECK(std::memcmp(ov_only.chw.data(), ti.overview.chw.data(), ov_only.chw.size() * sizeof(float)) == 0);
        }
    }
    // --- Muse Glimmer 1.5 grid sizing & Lanczos3 separable resize ---
    {
        VitGeometry g;
        g.projector = "muse-glimmer-1.5";
        g.patch = 14;
        g.merge = 2;
        g.min_tokens = 1;
        g.max_tokens = 4096;
        g.mean[0] = g.mean[1] = g.mean[2] = 0.5f;
        g.stdv[0] = g.stdv[1] = g.stdv[2] = 0.5f;
        CHECK(g.align() == 28);
        CHECK(muse_glimmer_grid_size(896, 896, 28, 1, 4096) == (Size2{896, 896}));
        CHECK(muse_glimmer_grid_size(2048, 2048, 28, 1, 4096) == (Size2{1792, 1792}));   // clamped to 64x64 = 4096 tokens
        CHECK(muse_glimmer_grid_size(560, 280, 28, 1, 4096) == (Size2{560, 280}));       // wide 2:1 exact
        CHECK(muse_glimmer_grid_size(280, 560, 28, 1, 4096) == (Size2{280, 560}));       // tall 1:2 exact
        CHECK(muse_glimmer_grid_size(10, 10, 28, 1, 4096) == (Size2{28, 28}));           // tiny -> 1x1 token
        CHECK(muse_glimmer_grid_size(42, 42, 28, 1, 4096) == (Size2{56, 56}));           // tie-break prefers larger area (2x2 over 1x1)
        CHECK(muse_glimmer_grid_size(0, 100, 28, 1, 4096) == (Size2{0, 0}));
        CHECK(prepared_size(896, 896, g, 0, 0) == (Size2{896, 896}));
        CHECK(prepared_size(2048, 2048, g, 0, 0) == (Size2{1792, 1792}));
        // Sweep including extreme aspect ratios and >4096-token images: always multiples of 28 and <= max_tokens
        for (int w : {1, 10, 28, 100, 500, 1920, 4000, 10000, 500000}) {
            for (int h : {1, 10, 28, 100, 500, 1080, 4000, 10000}) {
                const Size2 s = muse_glimmer_grid_size(w, h, 28, 1, 4096);
                CHECK(s.w >= 28 && s.h >= 28 && s.w % 28 == 0 && s.h % 28 == 0);
                const int64_t toks = (int64_t) (s.w / 28) * (int64_t) (s.h / 28);
                CHECK(toks >= 1 && toks <= 4096);
            }
        }
        // Lanczos3: constant image preservation across upscale and downscale
        ImageU8 cimg;
        cimg.w = 37; cimg.h = 29;
        cimg.rgb.resize((size_t) cimg.w * cimg.h * 3);
        for (size_t i = 0; i < (size_t) cimg.w * cimg.h; ++i) {
            cimg.rgb[i * 3 + 0] = 64;
            cimg.rgb[i * 3 + 1] = 128;
            cimg.rgb[i * 3 + 2] = 200;
        }
        for (Size2 sz : std::vector<Size2>{{56, 28}, {14, 14}, {84, 56}, {37, 29}}) {
            ImageU8 out;
            resize_lanczos(cimg, out, sz.w, sz.h);
            CHECK(out.w == sz.w && out.h == sz.h && out.rgb.size() == (size_t) sz.w * sz.h * 3);
            for (size_t i = 0; i < (size_t) sz.w * sz.h; ++i) {
                CHECK(out.rgb[i * 3 + 0] == 64 && out.rgb[i * 3 + 1] == 128 && out.rgb[i * 3 + 2] == 200);
            }
        }
        // Lanczos3: smooth horizontal gradient preserves monotonicity away from edges and stays well-bounded
        ImageU8 grad;
        grad.w = 64; grad.h = 32;
        grad.rgb.resize((size_t) grad.w * grad.h * 3);
        for (int y = 0; y < grad.h; ++y) {
            for (int x = 0; x < grad.w; ++x) {
                const uint8_t v = (uint8_t) (20 + x * 3);
                grad.rgb[((size_t) y * grad.w + x) * 3 + 0] = v;
                grad.rgb[((size_t) y * grad.w + x) * 3 + 1] = v;
                grad.rgb[((size_t) y * grad.w + x) * 3 + 2] = v;
            }
        }
        ImageU8 gres;
        resize_lanczos(grad, gres, 56, 28);
        CHECK(gres.w == 56 && gres.h == 28);
        for (int x = 3; x + 4 < gres.w; ++x) {
            CHECK(gres.rgb[(size_t) (14 * gres.w + x) * 3] <= gres.rgb[(size_t) (14 * gres.w + x + 1) * 3] + 1);
        }
        // prepare_image for muse-glimmer: direct stretch + (v/255 - 0.5)/0.5 normalization, no black padding
        PreparedImage prep;
        ImageU8 resized_out;
        std::string perr;
        CHECK(prepare_image(cimg, g, 0, 0, prep, perr, &resized_out));
        const Size2 want_sz = prepared_size(cimg.w, cimg.h, g, 0, 0);
        CHECK(prep.w == want_sz.w && prep.h == want_sz.h && resized_out.w == want_sz.w && resized_out.h == want_sz.h);
        const size_t npix = (size_t) prep.w * prep.h;
        CHECK(prep.chw.size() == 3 * npix);
        const float want_c[3] = {(64.0f / 255.0f - 0.5f) / 0.5f, (128.0f / 255.0f - 0.5f) / 0.5f, (200.0f / 255.0f - 0.5f) / 0.5f};
        for (int c = 0; c < 3; ++c) {
            CHECK(std::fabs(prep.chw[(size_t) c * npix] - want_c[c]) < 1e-6f);
            CHECK(std::fabs(prep.chw[(size_t) c * npix + npix - 1] - want_c[c]) < 1e-6f);
        }
    }
    test_jpeg_mpo_and_exif_orientation();
    if (argc < 6) {
        std::printf(g_fail ? "own_prep_check: %d FAILED\n" : "own_prep_check: self-checks ok\n", g_fail);
        return g_fail ? 1 : 0;
    }

    const std::string mmproj = argv[1], dir = argv[2];
    const int min_t = std::atoi(argv[3]), max_t = std::atoi(argv[4]);
    Gguf gg;
    std::string err;
    VitGeometry geo;
    if (!gg.open(mmproj, err) || !vit_geometry_from_gguf(gg, geo, err)) { std::printf("FAIL %s: %s\n", mmproj.c_str(), err.c_str()); return 1; }

    int same = 0, total = 0;
    for (int a = 5; a < argc; ++a) {
        const std::string img = argv[a];
        ++total;
        ImageU8 src, resized;
        PreparedImage prep;
        if (!image_load_file(img, src, err) || !prepare_image(src, geo, min_t, max_t, prep, err, &resized)) {
            std::printf("FAIL %s: %s\n", img.c_str(), err.c_str());
            ++g_fail;
            continue;
        }
        const std::string path = dir + "/" + base_name(img) + "." + std::to_string(min_t) + "." + std::to_string(max_t) + ".prep";
        FILE* f = std::fopen(path.c_str(), "rb");
        if (!f) { std::printf("FAIL %s: no oracle file %s\n", img.c_str(), path.c_str()); ++g_fail; continue; }
        int32_t hdr[2] = {0, 0};
        if (std::fread(hdr, sizeof hdr, 1, f) != 1) { std::printf("FAIL %s: oracle header\n", img.c_str()); ++g_fail; std::fclose(f); continue; }
        std::vector<float> ref((size_t) hdr[0] * hdr[1] * 3);
        const bool got = std::fread(ref.data(), sizeof(float), ref.size(), f) == ref.size();
        std::fclose(f);
        if (!got) { std::printf("FAIL %s: oracle data short\n", img.c_str()); ++g_fail; continue; }
        if (hdr[0] != prep.w || hdr[1] != prep.h) {
            std::printf("FAIL %s: %dx%d -> ours %dx%d, mtmd %dx%d\n", img.c_str(), src.w, src.h, prep.w, prep.h, hdr[0], hdr[1]);
            ++g_fail;
            continue;
        }
        const size_t n = (size_t) prep.w * prep.h;
        size_t differ = 0;
        double maxd = 0;
        for (size_t i = 0; i < n; ++i)
            for (int c = 0; c < 3; ++c) {
                const float x = prep.chw[c * n + i], y = ref[i * 3 + c];
                if (std::memcmp(&x, &y, 4) != 0) { ++differ; maxd = std::fmax(maxd, std::fabs((double) x - y)); }
            }
        std::printf("%-28s %5dx%-5d -> %4dx%-4d (%d x %d tokens)  %s", base_name(img).c_str(), src.w, src.h, prep.w, prep.h, prep.w / geo.align(),
                    prep.h / geo.align(), differ ? "DIFFERS" : "identical");
        if (differ) std::printf(": %zu of %zu values, max |diff| %g", differ, n * 3, maxd);
        std::printf("\n");
        if (differ) ++g_fail; else ++same;
    }
    std::printf("own_prep_check: %d of %d pictures identical to mtmd (min_tokens %d, max_tokens %d)%s\n", same, total, min_t, max_t, g_fail ? ", FAILED" : "");
    return g_fail ? 1 : 0;
}
