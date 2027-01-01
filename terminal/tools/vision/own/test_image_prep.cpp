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
