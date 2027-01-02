// tools/vision/own/image_prep.cpp - see image_prep.h
//
// The resize below is a port of llama.cpp's tools/mtmd/mtmd-image.cpp (resize_pillow, calc_size_preserved_ratio, img_tool::resize),
// itself adapted from Pillow's Resample.c.  llama.cpp: MIT, Copyright (c) 2023-2026 The ggml authors.  Pillow: HPND.
#include "image_prep.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>

#define STBI_NO_STDIO
#define STB_IMAGE_STATIC            // private to this file: the mtmd build of strata-vision has its own copy of stb_image
#define STB_IMAGE_IMPLEMENTATION
#include "stb_image.h"

namespace strata_vit {

size_t jpeg_primary_frame_len(const uint8_t* data, size_t n) {
    if (!data || n < 4 || data[0] != 0xFF || data[1] != 0xD8) return n;
    size_t pos = 2;
    while (pos < n) {
        if (data[pos] != 0xFF) return n;
        const size_t ff_start = pos;
        while (pos < n && data[pos] == 0xFF) ++pos;
        if (pos >= n) return n;
        const uint8_t marker = data[pos++];
        if (marker == 0x00) return n;
        if (marker == 0xD9) return pos;          // EOI: immediately after FF D9
        if (marker == 0xD8) return ff_start;     // unexpected SOI of next frame: immediately before FF D8
        if ((marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) continue;   // standalone markers (RST0..RST7, TEM)
        if (n - pos < 2) return n;
        const size_t seg_len = ((size_t) data[pos] << 8) | (size_t) data[pos + 1];
        if (seg_len < 2 || seg_len > n - pos) return n;
        pos += seg_len;
        if (marker == 0xDA) {                    // SOS: scan entropy-coded data until real marker
            while (pos < n) {
                if (data[pos] != 0xFF) { ++pos; continue; }
                const size_t scan_ff = pos;
                while (pos < n && data[pos] == 0xFF) ++pos;
                if (pos >= n) return n;
                const uint8_t next = data[pos];
                if (next == 0x00 || (next >= 0xD0 && next <= 0xD7)) {   // stuffed 0xFF or RST0..RST7
                    ++pos;
                    continue;
                }
                if (next == 0xD9) return pos + 1;      // primary EOI: immediately after FF D9
                if (next == 0xD8) return scan_ff;      // unexpected Frame 1 SOI when EOI0 missing
                pos = scan_ff;                         // another marker (DHT/DQT/DRI/SOS in progressive JPEG): resume segment loop
                break;
            }
        }
    }
    return n;
}

int jpeg_exif_orientation(const uint8_t* data, size_t n) {
    if (!data || n < 4 || data[0] != 0xFF || data[1] != 0xD8) return 1;
    auto read_u16 = [](const uint8_t* p, bool le) -> uint16_t {
        return le ? (uint16_t) ((uint16_t) p[0] | ((uint16_t) p[1] << 8))
                  : (uint16_t) (((uint16_t) p[0] << 8) | (uint16_t) p[1]);
    };
    auto read_u32 = [](const uint8_t* p, bool le) -> uint32_t {
        return le ? ((uint32_t) p[0] | ((uint32_t) p[1] << 8) | ((uint32_t) p[2] << 16) | ((uint32_t) p[3] << 24))
                  : (((uint32_t) p[0] << 24) | ((uint32_t) p[1] << 16) | ((uint32_t) p[2] << 8) | (uint32_t) p[3]);
    };
    size_t pos = 2;
    while (pos < n) {
        if (data[pos] != 0xFF) return 1;
        while (pos < n && data[pos] == 0xFF) ++pos;
        if (pos >= n) return 1;
        const uint8_t marker = data[pos++];
        if (marker == 0x00 || marker == 0xD9 || marker == 0xDA || marker == 0xD8) return 1;
        if ((marker >= 0xD0 && marker <= 0xD7) || marker == 0x01) continue;
        if (n - pos < 2) return 1;
        const size_t seg_len = ((size_t) data[pos] << 8) | (size_t) data[pos + 1];
        if (seg_len < 2 || seg_len > n - pos) return 1;
        if (marker == 0xE1 && seg_len >= 8 && std::memcmp(data + pos + 2, "Exif\0\0", 6) == 0) {
            const size_t tiff = pos + 8;
            const size_t tiff_len = seg_len - 8;
            if (tiff_len < 8) return 1;
            bool le = false;
            if (data[tiff] == 'I' && data[tiff + 1] == 'I') le = true;
            else if (data[tiff] == 'M' && data[tiff + 1] == 'M') le = false;
            else return 1;
            if (read_u16(data + tiff + 2, le) != 42) return 1;
            const uint32_t ifd0_off = read_u32(data + tiff + 4, le);
            if ((size_t) ifd0_off > tiff_len || tiff_len - (size_t) ifd0_off < 2) return 1;
            const size_t ifd0 = tiff + (size_t) ifd0_off;
            const size_t n_entries = (size_t) read_u16(data + ifd0, le);
            const size_t avail = tiff_len - (size_t) ifd0_off - 2;
            if (n_entries > avail / 12) return 1;
            for (size_t i = 0; i < n_entries; ++i) {
                const uint8_t* ep = data + ifd0 + 2 + i * 12;
                const uint16_t tag = read_u16(ep, le);
                if (tag == 0x0112) {
                    const uint16_t typ = read_u16(ep + 2, le);
                    const uint32_t cnt = read_u32(ep + 4, le);
                    if (typ != 3 || cnt != 1) return 1;
                    const uint16_t orient = read_u16(ep + 8, le);
                    return (orient >= 1 && orient <= 8) ? (int) orient : 1;
                }
            }
            return 1;
        }
        pos += seg_len;
    }
    return 1;
}

static void apply_exif_orientation(ImageU8& img, int orient) {
    if (orient < 2 || orient > 8 || img.w <= 0 || img.h <= 0) return;
    const int w = img.w, h = img.h;
    const bool swap_wh = (orient >= 5);
    const int nw = swap_wh ? h : w;
    const int nh = swap_wh ? w : h;
    std::vector<uint8_t> dst((size_t) nw * (size_t) nh * 3);
    const uint8_t* src = img.rgb.data();
    for (int dy = 0; dy < nh; ++dy) {
        for (int dx = 0; dx < nw; ++dx) {
            int sx = dx, sy = dy;
            switch (orient) {
                case 2: sx = w - 1 - dx; sy = dy; break;               // FlipH
                case 3: sx = w - 1 - dx; sy = h - 1 - dy; break;       // Rot180
                case 4: sx = dx;         sy = h - 1 - dy; break;       // FlipV
                case 5: sx = dy;         sy = dx; break;               // Transpose
                case 6: sx = dy;         sy = h - 1 - dx; break;       // Rot90CW
                case 7: sx = w - 1 - dy; sy = h - 1 - dx; break;       // Transverse
                case 8: sx = w - 1 - dy; sy = dx; break;               // Rot270CW
                default: break;
            }
            const size_t s_off = ((size_t) sy * (size_t) w + (size_t) sx) * 3;
            const size_t d_off = ((size_t) dy * (size_t) nw + (size_t) dx) * 3;
            dst[d_off + 0] = src[s_off + 0];
            dst[d_off + 1] = src[s_off + 1];
            dst[d_off + 2] = src[s_off + 2];
        }
    }
    img.w = nw;
    img.h = nh;
    img.rgb = std::move(dst);
}

bool image_decode(const uint8_t* data, size_t n, ImageU8& out, std::string& err) {
    int nx = 0, ny = 0, nc = 0;
    if (!data || n == 0 || n > 0x7FFFFFFFu) { err = "the picture is empty or too large"; return false; }
    size_t decode_len = n;
    int orient = 1;
    if (n >= 4 && data[0] == 0xFF && data[1] == 0xD8) {
        decode_len = jpeg_primary_frame_len(data, n);
        orient = jpeg_exif_orientation(data, decode_len);
    }
    unsigned char* px = stbi_load_from_memory(data, (int) decode_len, &nx, &ny, &nc, 3);
    if (!px) { err = std::string("cannot decode the picture: ") + stbi_failure_reason(); return false; }
    out.w = nx;
    out.h = ny;
    out.rgb.assign(px, px + (size_t) nx * ny * 3);
    stbi_image_free(px);
    if (orient >= 2 && orient <= 8) {
        apply_exif_orientation(out, orient);
    }
    return true;
}

bool image_load_file(const std::string& path, ImageU8& out, std::string& err) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) { err = "cannot open " + path; return false; }
    std::vector<uint8_t> buf;
    uint8_t tmp[1 << 16];
    size_t k;
    while ((k = std::fread(tmp, 1, sizeof tmp, f)) > 0) buf.insert(buf.end(), tmp, tmp + k);
    std::fclose(f);
    return image_decode(buf.data(), buf.size(), out, err);
}

Size2 smart_resize(int width, int height, int align, int min_pixels, int max_pixels) {
    if (width <= 0 || height <= 0 || align <= 0) return {0, 0};
    // the same float arithmetic as mtmd (calc_size_preserved_ratio with longest_edge off)
    auto round_by_factor = [align](float x) { return static_cast<int>(std::round(x / static_cast<float>(align))) * align; };
    auto ceil_by_factor = [align](float x) { return static_cast<int>(std::ceil(x / static_cast<float>(align))) * align; };
    auto floor_by_factor = [align](float x) { return static_cast<int>(std::floor(x / static_cast<float>(align))) * align; };
    int w_bar = std::max(align, round_by_factor((float) width));
    int h_bar = std::max(align, round_by_factor((float) height));
    if (max_pixels > 0 && h_bar * w_bar > max_pixels) {
        const auto beta = std::sqrt(static_cast<float>(height) * width / max_pixels);
        h_bar = std::max(align, floor_by_factor(height / beta));
        w_bar = std::max(align, floor_by_factor(width / beta));
    } else if (min_pixels > 0 && h_bar * w_bar < min_pixels) {
        const auto beta = std::sqrt(static_cast<float>(min_pixels) / (static_cast<float>(height) * width));
        h_bar = ceil_by_factor(height * beta);
        w_bar = ceil_by_factor(width * beta);
    }
    return {w_bar, h_bar};
}

Size2 muse_glimmer_grid_size(int img_w, int img_h, int patch_hw, int min_tokens, int max_tokens) {
    if (img_w <= 0 || img_h <= 0 || patch_hw <= 0) return {0, 0};
    if (min_tokens < 1) min_tokens = 1;
    if (max_tokens < min_tokens) max_tokens = min_tokens;

    double i_nph = (double) img_h / (double) patch_hw;
    double i_npw = (double) img_w / (double) patch_hw;
    const double ratio = i_nph > 0.0 ? i_npw / i_nph : 1.0;

    if (i_nph * i_npw > (double) max_tokens) {
        i_nph = std::sqrt((double) max_tokens / ratio);
        i_npw = i_nph * ratio;
    } else if (i_nph * i_npw < (double) min_tokens) {
        i_nph = std::sqrt((double) min_tokens / ratio);
        i_npw = i_nph * ratio;
    }

    const double target_ar = (double) img_h / (double) img_w;
    int best_npw = 0, best_nph = 0;
    double best_err = std::numeric_limits<double>::infinity();
    int64_t best_area = -1;

    const int h_cands[2] = {(int) std::floor(i_nph), (int) std::ceil(i_nph)};
    const int w_cands[2] = {(int) std::floor(i_npw), (int) std::ceil(i_npw)};
    for (int nph : h_cands) {
        for (int npw : w_cands) {
            if (nph < 1 || npw < 1) continue;
            const int64_t area = (int64_t) nph * (int64_t) npw;
            if (area < min_tokens || area > max_tokens) continue;
            const double err = std::fabs((double) nph / (double) npw - target_ar);
            if (err < best_err - 1e-12 || (std::fabs(err - best_err) <= 1e-12 && area > best_area)) {
                best_err = err;
                best_area = area;
                best_npw = npw;
                best_nph = nph;
            }
        }
    }

    if (best_npw == 0 || best_nph == 0) {
        int nph = std::max(1, (int) std::lround(i_nph));
        int npw = std::max(1, (int) std::lround(i_npw));
        if ((int64_t) nph * npw > max_tokens) {
            if (nph >= npw) {
                nph = std::min(nph, max_tokens);
                npw = std::max(1, max_tokens / nph);
            } else {
                npw = std::min(npw, max_tokens);
                nph = std::max(1, max_tokens / npw);
            }
        }
        best_nph = nph;
        best_npw = npw;
        best_err = std::fabs((double) nph / (double) npw - target_ar);
        best_area = (int64_t) nph * (int64_t) npw;
        auto try_pair = [&](int hc, int wc) {
            if (hc < 1 || wc < 1) return;
            const int64_t area = (int64_t) hc * (int64_t) wc;
            if (area > max_tokens) return;
            const double err = std::fabs((double) hc / (double) wc - target_ar);
            if (err < best_err - 1e-12 || (std::fabs(err - best_err) <= 1e-12 && area > best_area)) {
                best_err = err;
                best_area = area;
                best_nph = hc;
                best_npw = wc;
            }
        };
        try_pair(1, std::min(max_tokens, std::max(1, (int) std::lround(ratio))));
        try_pair(std::min(max_tokens, std::max(1, (int) std::lround(1.0 / ratio))), 1);
        for (int dh = -2; dh <= 2; ++dh) {
            const int hc = nph + dh;
            if (hc >= 1 && hc <= max_tokens) {
                const int wc_max = max_tokens / hc;
                const int wc_ideal = std::max(1, std::min(wc_max, (int) std::lround(hc * ratio)));
                try_pair(hc, wc_ideal);
                if (wc_ideal > 1) try_pair(hc, wc_ideal - 1);
                if (wc_ideal < wc_max) try_pair(hc, wc_ideal + 1);
            }
        }
    }

    return {best_npw * patch_hw, best_nph * patch_hw};
}

namespace {

const int PRECISION_BITS = 32 - 8 - 2;   // 22 fractional bits: 32 - 8 (uint8 pixels) - 2 (headroom for the accumulation)

double bicubic(double x) {               // Pillow's a = -0.5
    if (x < 0.0) x = -x;
    constexpr double a = -0.5;
    if (x < 1.0) return ((a + 2.0) * x - (a + 3.0)) * x * x + 1;
    if (x < 2.0) return (((x - 5) * x + 8) * x - 4) * a;
    return 0.0;
}

double sinc_pi(double x) {
    x *= 3.14159265358979323846;
    if (x == 0.0) return 1.0;
    return std::sin(x) / x;
}

double lanczos3(double x) {              // Pillow's Lanczos (a = 3)
    if (x < 0.0) x = -x;
    if (x < 3.0) return sinc_pi(x) * sinc_pi(x / 3.0);
    return 0.0;
}

uint8_t clip8(int v) { return v < 0 ? 0 : v > 255 ? 255 : (uint8_t) v; }

// the filter coefficients of one dimension: bounds[2 i] first input pixel, bounds[2 i + 1] their count; weights in fixed point; returns the kernel size
int precompute_weights(int in_size, int out_size, double (*filter)(double), double filter_support, std::vector<int>& bounds,
                       std::vector<int32_t>& weights) {
    if (in_size <= 0 || out_size <= 0) {
        bounds.clear();
        weights.clear();
        return 0;
    }
    double filterscale, scale;
    filterscale = scale = (double) in_size / out_size;
    if (filterscale < 1.0) filterscale = 1.0;
    const double support = filter_support * filterscale;
    const int ksize = (int) std::ceil(support) * 2 + 1;
    std::vector<double> pre((size_t) out_size * ksize);
    bounds.resize((size_t) out_size * 2);
    for (int xx = 0; xx < out_size; ++xx) {
        const double center = (xx + 0.5) * scale;
        double ww = 0.0;
        const double ss = 1.0 / filterscale;
        int xmin = (int) (center - support + 0.5);
        if (xmin < 0) xmin = 0;
        int xmax = (int) (center + support + 0.5);
        if (xmax > in_size) xmax = in_size;
        xmax -= xmin;
        int x = 0;
        for (; x < xmax; ++x) {
            const double w = filter((x + xmin - center + 0.5) * ss);
            pre[(size_t) xx * ksize + x] = w;
            ww += w;
        }
        for (x = 0; x < xmax; ++x)
            if (ww != 0.0) pre[(size_t) xx * ksize + x] /= ww;
        for (; x < ksize; ++x) pre[(size_t) xx * ksize + x] = 0;
        bounds[(size_t) xx * 2 + 0] = xmin;
        bounds[(size_t) xx * 2 + 1] = xmax;
    }
    weights.resize((size_t) out_size * ksize);
    const double fxp_scale = std::ldexp(1.0, PRECISION_BITS);
    for (size_t i = 0; i < weights.size(); ++i) {
        const double rounded = pre[i] * fxp_scale + (pre[i] < 0 ? -0.5 : 0.5);   // Pillow: add 0.5 then truncate toward zero
        weights[i] = (int32_t) rounded;
    }
    return ksize;
}
std::vector<uint8_t> resample_horizontal(const uint8_t* src, int in_nx, int in_ny, int out_nx, int ksize, const std::vector<int>& bounds,
                                         const std::vector<int32_t>& weights) {
    std::vector<uint8_t> out((size_t) out_nx * in_ny * 3);
    for (int yy = 0; yy < in_ny; ++yy) {
        const uint8_t* src_row = src + (size_t) yy * in_nx * 3;
        uint8_t* dst_row = out.data() + (size_t) yy * out_nx * 3;
        for (int xx = 0; xx < out_nx; ++xx) {
            const int xmin = bounds[(size_t) xx * 2 + 0], xcnt = bounds[(size_t) xx * 2 + 1];
            const int32_t* k = &weights[(size_t) xx * ksize];
            const uint8_t* p = src_row + (size_t) xmin * 3;
            int32_t ss0 = 1 << (PRECISION_BITS - 1), ss1 = ss0, ss2 = ss0;
            for (int x = 0; x < xcnt; ++x) {
                ss0 += p[0] * k[x];
                ss1 += p[1] * k[x];
                ss2 += p[2] * k[x];
                p += 3;
            }
            dst_row[xx * 3 + 0] = clip8(ss0 >> PRECISION_BITS);
            dst_row[xx * 3 + 1] = clip8(ss1 >> PRECISION_BITS);
            dst_row[xx * 3 + 2] = clip8(ss2 >> PRECISION_BITS);
        }
    }
    return out;
}

std::vector<uint8_t> resample_vertical(const uint8_t* src, int in_nx, int out_ny, int ksize, const std::vector<int>& bounds,
                                       const std::vector<int32_t>& weight) {
    const size_t row_elems = (size_t) in_nx * 3;
    std::vector<uint8_t> out(row_elems * out_ny);
    std::vector<int32_t> acc(row_elems);
    for (int yy = 0; yy < out_ny; ++yy) {
        const int ymin = bounds[(size_t) yy * 2 + 0], ycnt = bounds[(size_t) yy * 2 + 1];
        const int32_t* k = &weight[(size_t) yy * ksize];
        std::fill(acc.begin(), acc.end(), 1 << (PRECISION_BITS - 1));
        for (int y = 0; y < ycnt; ++y) {
            const uint8_t* src_row = src + (size_t) (ymin + y) * row_elems;
            const int32_t w = k[y];
            for (size_t i = 0; i < row_elems; ++i) acc[i] += src_row[i] * w;
        }
        uint8_t* dst_row = out.data() + (size_t) yy * row_elems;
        for (size_t i = 0; i < row_elems; ++i) dst_row[i] = clip8(acc[i] >> PRECISION_BITS);
    }
    return out;
}

void resize_separable(const ImageU8& img, ImageU8& dst, int target_w, int target_h, double (*filter)(double), double filter_support) {
    if (img.w <= 0 || img.h <= 0 || target_w <= 0 || target_h <= 0) { dst = ImageU8{}; return; }
    const bool need_h = target_w != img.w, need_v = target_h != img.h;
    std::vector<int> bh, bv;
    std::vector<int32_t> wh, wv;
    int kh = 0, kv = 0;
    if (need_h) kh = precompute_weights(img.w, target_w, filter, filter_support, bh, wh);
    if (need_v) kv = precompute_weights(img.h, target_h, filter, filter_support, bv, wv);
    std::vector<uint8_t> res;
    if (need_h && need_v) {
        auto tmp = resample_horizontal(img.rgb.data(), img.w, img.h, target_w, kh, bh, wh);
        res = resample_vertical(tmp.data(), target_w, target_h, kv, bv, wv);
    } else if (need_h) {
        res = resample_horizontal(img.rgb.data(), img.w, img.h, target_w, kh, bh, wh);
    } else if (need_v) {
        res = resample_vertical(img.rgb.data(), img.w, target_h, kv, bv, wv);
    } else {
        res = img.rgb;
    }
    dst.w = target_w;
    dst.h = target_h;
    dst.rgb = std::move(res);
}

}  // namespace

int precompute_bicubic_weights(int in_size, int out_size, std::vector<int>& bounds, std::vector<int32_t>& weights) {
    if (in_size <= 0 || out_size <= 0) {
        bounds.clear();
        weights.clear();
        return 0;
    }
    return precompute_weights(in_size, out_size, bicubic, 2.0, bounds, weights);
}

void resize_bicubic(const ImageU8& img, ImageU8& dst, int target_w, int target_h) {
    resize_separable(img, dst, target_w, target_h, bicubic, 2.0);
}

void resize_lanczos(const ImageU8& img, ImageU8& dst, int target_w, int target_h) {
    resize_separable(img, dst, target_w, target_h, lanczos3, 3.0);
}

void resize_pad_ceil(const ImageU8& src, ImageU8& dst, Size2 target) {
    if (src.w == target.w && src.h == target.h) { dst = src; return; }
    const float scale_w = static_cast<float>(target.w) / src.w;
    const float scale_h = static_cast<float>(target.h) / src.h;
    const float scale = std::min(scale_w, scale_h);
    const int new_w = std::min(static_cast<int>(std::ceil(src.w * scale)), target.w);
    const int new_h = std::min(static_cast<int>(std::ceil(src.h * scale)), target.h);
    ImageU8 resized;
    resize_bicubic(src, resized, new_w, new_h);
    ImageU8 out;
    out.w = target.w;
    out.h = target.h;
    out.rgb.assign((size_t) target.w * target.h * 3, 0);   // black canvas
    const int ox = (target.w - new_w) / 2, oy = (target.h - new_h) / 2;
    for (int y = 0; y < new_h; ++y) {
        std::memcpy(&out.rgb[((size_t) (y + oy) * target.w + ox) * 3], &resized.rgb[(size_t) y * new_w * 3], (size_t) new_w * 3);
    }
    dst = std::move(out);
}

namespace {
int align_up(int v, int a) { return (v + a - 1) / a * a; }
// inkling2v: the picture's own size, or the resized one when the padded area passes max_px
Size2 inkling_content(int w, int h, const VitGeometry& g, int max_px) {
    const int a = g.align();
    if (max_px > 0 && (int64_t) align_up(w, a) * align_up(h, a) > max_px) return smart_resize(w, h, a, 0, max_px);
    return {w, h};
}
}  // namespace

Size2 prepared_size(int w, int h, const VitGeometry& g, int min_tokens, int max_tokens) {
    if (g.muse_glimmer()) {
        const int mn = min_tokens > 0 ? min_tokens : g.min_tokens;
        const int mx = max_tokens > 0 ? max_tokens : g.max_tokens;
        return muse_glimmer_grid_size(w, h, g.align(), mn, mx);
    }
    const int patch_area = g.patch * g.patch * g.merge * g.merge;
    const int min_px = (min_tokens > 0 ? min_tokens : g.min_tokens) * patch_area;
    const int max_px = (max_tokens > 0 ? max_tokens : g.max_tokens) * patch_area;
    if (g.inkling()) {
        if (w <= 0 || h <= 0) return {0, 0};
        const Size2 c = inkling_content(w, h, g, max_px);
        return {align_up(c.w, g.align()), align_up(c.h, g.align())};
    }
    return smart_resize(w, h, g.align(), min_px, max_px);
}

namespace {

void normalise(const ImageU8& r, const VitGeometry& g, PreparedImage& out) {
    out.w = r.w;
    out.h = r.h;
    const size_t n = (size_t) r.w * r.h;
    out.chw.resize(3 * n);
    for (size_t i = 0; i < n; ++i)
        for (int c = 0; c < 3; ++c) out.chw[c * n + i] = ((float) r.rgb[i * 3 + c] / 255.0f - g.mean[c]) / g.stdv[c];
}

// mtmd_image_preprocessor_llava_uhd's helpers with MiniCPM-V's rounding (Python's round(): halves to even)
int round_even(double v) {
    const double fl = std::floor(v), diff = v - fl;
    if (diff > 0.5) return (int) fl + 1;
    if (diff < 0.5) return (int) fl;
    return ((int64_t) fl % 2 == 0) ? (int) fl : (int) fl + 1;
}

int ensure_divide(int length, int align) { return std::max(round_even((double) length / align) * align, align); }

Size2 best_resize(Size2 s, int side, int align, bool allow_upscale) {
    int w = s.w, h = s.h;
    if (w * h > side * side || allow_upscale) {
        const float r = static_cast<float>(w) / h;
        h = static_cast<int>(side / std::sqrt(r));
        w = static_cast<int>(h * r);
    }
    return {ensure_divide(w, align), ensure_divide(h, align)};
}

Size2 best_grid(int max_slices, int multiple, float log_ratio) {
    Size2 best{1, 1};
    float min_error = std::numeric_limits<float>::infinity();
    for (int n : {multiple - 1, multiple, multiple + 1}) {
        if (n == 1 || n > max_slices) continue;
        for (int m = 1; m <= n; ++m) {
            if (n % m) continue;
            const float error = std::abs(log_ratio - std::log(1.0 * m / (n / m)));
            if (error < min_error) { best = {m, n / m}; min_error = error; }
        }
    }
    return best;
}

}  // namespace

void tile_sizes(int w, int h, const VitGeometry& g, Size2& overview, Size2& slice, int& grid_x, int& grid_y) {
    const int side = g.slice_size, align = g.patch * 4;
    const float ratio = (float) w * h / (side * side);
    slice = {0, 0};
    grid_x = grid_y = 0;
    if (ratio <= 1.0f) {   // overview only (MiniCPM-V's override of llava-uhd, which slices once one side exceeds the tile)
        overview = best_resize({w, h}, side, align, true);
        return;
    }
    overview = best_resize({w, h}, side, align, false);
    const float log_ratio = std::log((float) w / h);
    const int multiple = (int) std::fmin(std::ceil(ratio), g.max_slices);
    const Size2 grid = best_grid(g.max_slices, multiple, log_ratio);
    const Size2 cell = best_resize({ensure_divide(w, grid.w) / grid.w, ensure_divide(h, grid.h) / grid.h}, side, align, true);
    slice = cell;
    grid_x = grid.w;
    grid_y = grid.h;
}

bool prepare_overview(const ImageU8& src, const VitGeometry& g, PreparedImage& out, std::string& err) {
    if (src.w <= 0 || src.h <= 0 || src.rgb.size() != (size_t) src.w * src.h * 3) { err = "the picture is empty"; return false; }
    Size2 ov, cell;
    int gx = 0, gy = 0;
    tile_sizes(src.w, src.h, g, ov, cell, gx, gy);
    ImageU8 r;
    resize_bicubic(src, r, ov.w, ov.h);     // stretched: bit-identical to prepare_tiles().overview
    normalise(r, g, out);
    return true;
}

bool prepare_tiles(const ImageU8& src, const VitGeometry& g, TiledImage& out, std::string& err) {
    if (src.w <= 0 || src.h <= 0 || src.rgb.size() != (size_t) src.w * src.h * 3) { err = "the picture is empty"; return false; }
    Size2 ov, cell;
    int gx = 0, gy = 0;
    tile_sizes(src.w, src.h, g, ov, cell, gx, gy);
    ImageU8 r;
    resize_bicubic(src, r, ov.w, ov.h);     // stretched: MiniCPM-V pads neither the overview nor the refined picture
    normalise(r, g, out.overview);
    out.grid_x = gx;
    out.grid_y = gy;
    out.slices.clear();
    if (gx == 0) return true;
    ImageU8 refined;
    resize_bicubic(src, refined, cell.w * gx, cell.h * gy);
    ImageU8 tile;
    tile.w = cell.w;
    tile.h = cell.h;
    tile.rgb.resize((size_t) cell.w * cell.h * 3);
    for (int ty = 0; ty < gy; ++ty)
        for (int tx = 0; tx < gx; ++tx) {
            for (int y = 0; y < cell.h; ++y)
                std::memcpy(&tile.rgb[(size_t) y * cell.w * 3], &refined.rgb[((size_t) (ty * cell.h + y) * refined.w + (size_t) tx * cell.w) * 3], (size_t) cell.w * 3);
            out.slices.emplace_back();
            normalise(tile, g, out.slices.back());
        }
    return true;
}

bool prepare_image(const ImageU8& src, const VitGeometry& g, int min_tokens, int max_tokens, PreparedImage& out, std::string& err, ImageU8* resized) {
    if (src.w <= 0 || src.h <= 0 || src.rgb.size() != (size_t) src.w * src.h * 3) { err = "the picture is empty"; return false; }
    const Size2 t = prepared_size(src.w, src.h, g, min_tokens, max_tokens);
    if (t.w <= 0 || t.h <= 0) { err = "the picture has no usable size"; return false; }
    if (g.inkling()) {   // the content at the top left, the rest the raw value -1, normalised as a pixel
        const int patch_area = g.patch * g.patch * g.merge * g.merge;
        const Size2 c = inkling_content(src.w, src.h, g, (max_tokens > 0 ? max_tokens : g.max_tokens) * patch_area);
        ImageU8 r;
        const ImageU8* in = &src;
        if (c.w != src.w || c.h != src.h) {
            resize_bicubic(src, r, c.w, c.h);
            in = &r;
        }
        out.w = t.w;
        out.h = t.h;
        const size_t n = (size_t) t.w * t.h;
        out.chw.resize(3 * n);
        for (int ch = 0; ch < 3; ++ch) {
            const float pad = (-1.0f / 255.0f - g.mean[ch]) / g.stdv[ch];
            float* plane = &out.chw[(size_t) ch * n];
            for (int y = 0; y < t.h; ++y)
                for (int x = 0; x < t.w; ++x)
                    plane[(size_t) y * t.w + x] = y < in->h && x < in->w
                        ? ((float) in->rgb[((size_t) y * in->w + x) * 3 + ch] / 255.0f - g.mean[ch]) / g.stdv[ch] : pad;
        }
        if (resized) *resized = *in;
        return true;
    }
    if (g.muse_glimmer()) {
        ImageU8 r;
        resize_lanczos(src, r, t.w, t.h);
        normalise(r, g, out);
        if (resized) *resized = std::move(r);
        return true;
    }
    ImageU8 r;
    resize_pad_ceil(src, r, t);
    normalise(r, g, out);
    if (resized) *resized = std::move(r);
    return true;
}

}  // namespace strata_vit
