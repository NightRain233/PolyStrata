// tools/vision/own/test_vit_cuda_fast.cu - unit tests for the opt-in CUDA vision fast path (STRATA_VIT_CUDA_FAST=1).
//
// Usage:
//   strata-vision-own-cuda-test                 # standalone kernel parity checks (requires a CUDA GPU, no mmproj)
//   strata-vision-own-cuda-test <mmproj.gguf>   # also runs full VitGpu FAST=0 vs FAST=1 parity & 16K-token VRAM checks
#include "gguf_lite.h"
#include "image_prep.h"
#include "vit_f16.h"
#include "vit_geometry.h"
#include "vit_gpu.h"

#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <string>
#include <utility>
#include <vector>

using namespace strata_vit;

namespace {

int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::printf("FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

void set_env_var(const char* name, const char* value) {
#if defined(_WIN32)
    _putenv_s(name, value ? value : "");
#else
    if (value) setenv(name, value, 1);
    else unsetenv(name);
#endif
}

uint16_t f32_to_f16_bits(float v) {
    const __half h = __float2half_rn(v);
    uint16_t u = 0;
    std::memcpy(&u, &h, 2);
    return u;
}

float f16_bits_to_f32(uint16_t u) {
    __half h;
    std::memcpy(&h, &u, 2);
    return __half2float(h);
}

// Deterministic high-contrast synthetic RGB8 test image exercising sharp edges, checkerboards, diagonals, and saturation.
ImageU8 make_test_image(int w, int h, uint32_t seed) {
    ImageU8 img;
    img.w = w;
    img.h = h;
    img.rgb.resize((size_t) w * (size_t) h * 3);
    for (int y = 0; y < h; ++y) {
        for (int x = 0; x < w; ++x) {
            const uint32_t hval = (uint32_t) (x * 73856093u ^ y * 19349663u ^ seed * 83492791u);
            const bool checker = (((x / 7) + (y / 7)) & 1) != 0;
            const bool stripe = ((x + y) % 19) < 3;
            uint8_t r = (uint8_t) ((x * 255) / std::max(1, w - 1));
            uint8_t g = (uint8_t) ((y * 255) / std::max(1, h - 1));
            uint8_t b = (uint8_t) ((hval >> 8) & 0xffu);
            if (stripe) { r = 255; g = 0; b = 255; }
            else if (checker && (x % 23 < 5)) { r = 0; g = 255; b = 0; }
            const size_t idx = ((size_t) y * (size_t) w + (size_t) x) * 3;
            img.rgb[idx + 0] = r;
            img.rgb[idx + 1] = g;
            img.rgb[idx + 2] = b;
        }
    }
    return img;
}

// CPU reference for 2x2-merge patchify matching k_patches(..., merge2x2=1, mul=1, add=0).
void cpu_pack_patches_qwen(const PreparedImage& prep, int P, std::vector<float>& out) {
    const int pw = prep.w / P, ph = prep.h / P, N = pw * ph, nbx = pw / 2;
    const int PP = P * P, K0 = 3 * PP;
    const size_t plane = (size_t) prep.w * (size_t) prep.h;
    out.resize((size_t) N * (size_t) K0);
    for (int t = 0; t < N; ++t) {
        const int b = t >> 2, r = t & 3;
        const int py = 2 * (b / nbx) + (r >> 1);
        const int px = 2 * (b % nbx) + (r & 1);
        for (int c = 0; c < 3; ++c) {
            for (int ky = 0; ky < P; ++ky) {
                for (int kx = 0; kx < P; ++kx) {
                    out[(size_t) t * K0 + (size_t) c * PP + (size_t) ky * P + kx] =
                        prep.chw[(size_t) c * plane + (size_t) (py * P + ky) * prep.w + (size_t) px * P + kx];
                }
            }
        }
    }
}

void test_cuda_fast_tier_whitelist() {
    constexpr uint64_t kGiB = uint64_t(1) << 30;
    constexpr uint64_t kMiB = uint64_t(1) << 20;
    const uint64_t vram_8g = 8151ULL * kMiB;
    const uint64_t ram_32g = 32ULL * kGiB;

    // Exact tier match: Windows 11 single discrete sm_120 8 GiB WDDM with >= 28 GiB host RAM -> default ON.
    CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, ram_32g, nullptr, nullptr));
    CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, ram_32g, "", ""));
    CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, ram_32g, "   ", "1"));
    CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, ram_32g, nullptr, "auto"));

    // Inclusive VRAM (7..10 GiB) and host RAM (>= 28 GiB) bounds.
    CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, 7ULL * kGiB, 28ULL * kGiB, nullptr, nullptr));
    CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, 10ULL * kGiB, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, 7ULL * kGiB - 1, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, 6ULL * kGiB, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, 10ULL * kGiB + 1, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, 12ULL * kGiB, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, 16ULL * kGiB, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, 24ULL * kGiB, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 28ULL * kGiB - 1, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 16ULL * kGiB, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 0ULL, nullptr, nullptr));

    // Multi-GPU / integrated, TCC, non-Windows (Linux), and non-sm_120 architectures stay default OFF.
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, false, 12, 0, vram_8g, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, false, true, 12, 0, vram_8g, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(false, false, true, 12, 0, vram_8g, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(false, true, true, 12, 0, vram_8g, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(false, false, true, 12, 0, 96ULL * kGiB, 128ULL * kGiB, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 8, 9, vram_8g, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 8, 6, vram_8g, ram_32g, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 1, vram_8g, ram_32g, nullptr, nullptr));

    // Global STRATA_CUDA_AUTOTUNE rollback turns tier default OFF.
    for (const char* off : {"0", "off", "OFF", "false", "False", "no", "NO", " off "}) {
        CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, ram_32g, nullptr, off));
    }

    // Explicit STRATA_VIT_CUDA_FAST always wins over tier default, multi-GPU/integrated, and STRATA_CUDA_AUTOTUNE=0.
    for (const char* off : {"0", "off", "false", "no"}) {
        CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, ram_32g, off, nullptr));
    }
    for (const char* on : {"1", "on", "true", "yes", "TRUE", "2"}) {
        CHECK(vit_gpu_cuda_fast_enabled(false, false, true, 8, 9, 24ULL * kGiB, 64ULL * kGiB, on, nullptr));
        CHECK(vit_gpu_cuda_fast_enabled(true, true, false, 12, 0, vram_8g, ram_32g, on, nullptr));
        CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, ram_32g, on, "0"));
    }

    // Opt-in STRATA_CUDA_WIN8G_LOW_RAM for 12..28 GiB host RAM on Windows 8 GiB sm_120 WDDM.
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 16ULL * kGiB, nullptr, nullptr, nullptr));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 16ULL * kGiB, nullptr, nullptr, ""));
    for (const char* off : {"0", "off", "false", "no", "auto", "2"}) {
        CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 16ULL * kGiB, nullptr, nullptr, off));
    }
    for (const char* on : {"1", "true", "TRUE", "on", "ON", "yes", " Yes "}) {
        CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 16ULL * kGiB, nullptr, nullptr, on));
        CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 12ULL * kGiB, nullptr, nullptr, on));
        CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 28ULL * kGiB - 1, nullptr, nullptr, on));
    }
    // Global STRATA_CUDA_AUTOTUNE=0 and explicit STRATA_VIT_CUDA_FAST=0 still override STRATA_CUDA_WIN8G_LOW_RAM=1.
    for (const char* off : {"0", "off", "false", "no"}) {
        CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 16ULL * kGiB, nullptr, off, "1"));
        CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 16ULL * kGiB, off, nullptr, "1"));
    }
    // < 12 GiB host RAM stays OFF even with STRATA_CUDA_WIN8G_LOW_RAM=1 (unless explicit STRATA_VIT_CUDA_FAST=1).
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 11ULL * kGiB, nullptr, nullptr, "1"));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 12ULL * kGiB - 1, nullptr, nullptr, "1"));
    CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, 11ULL * kGiB, "1", nullptr, "1"));
    // Non-matching GPU/OS/TCC/multi-GPU stay OFF even with STRATA_CUDA_WIN8G_LOW_RAM=1.
    CHECK(!vit_gpu_cuda_fast_enabled(false, false, true, 12, 0, vram_8g, 16ULL * kGiB, nullptr, nullptr, "1"));
    CHECK(!vit_gpu_cuda_fast_enabled(true, false, true, 12, 0, vram_8g, 16ULL * kGiB, nullptr, nullptr, "1"));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, false, 12, 0, vram_8g, 16ULL * kGiB, nullptr, nullptr, "1"));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 8, 9, vram_8g, 16ULL * kGiB, nullptr, nullptr, "1"));
    CHECK(!vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, 12ULL * kGiB, 16ULL * kGiB, nullptr, nullptr, "1"));
    // >= 28 GiB host RAM remains default ON regardless of STRATA_CUDA_WIN8G_LOW_RAM.
    CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, ram_32g, nullptr, nullptr, "0"));
    CHECK(vit_gpu_cuda_fast_enabled(true, true, true, 12, 0, vram_8g, ram_32g, nullptr, nullptr, "1"));
    std::printf("cuda_fast tier whitelist: ok\n");
}

void test_bicubic_weights_invariants() {
    const std::pair<int, int> cases[] = {
        {1, 1}, {16, 16}, {333, 336}, {64, 128}, {1280, 720}, {1920, 1024}, {3840, 1280}, {90, 1000}, {1000, 90},
    };
    const int64_t one_q22 = 1LL << 22;
    for (const auto& c : cases) {
        std::vector<int> bounds;
        std::vector<int32_t> weights;
        const int ksize = precompute_bicubic_weights(c.first, c.second, bounds, weights);
        CHECK(ksize > 0);
        CHECK(bounds.size() == (size_t) c.second * 2);
        CHECK(weights.size() == (size_t) c.second * (size_t) ksize);
        for (int i = 0; i < c.second; ++i) {
            const int xmin = bounds[(size_t) i * 2 + 0];
            const int xcnt = bounds[(size_t) i * 2 + 1];
            CHECK(xmin >= 0 && xcnt > 0 && xmin + xcnt <= c.first && xcnt <= ksize);
            int64_t sum = 0;
            for (int t = 0; t < xcnt; ++t) sum += weights[(size_t) i * ksize + t];
            CHECK(std::llabs(sum - one_q22) <= xcnt);
            for (int t = xcnt; t < ksize; ++t) CHECK(weights[(size_t) i * ksize + t] == 0);
        }
    }
    std::printf("bicubic weights invariants: ok\n");
}

void test_gpu_prep_parity() {
    VitGeometry g;
    g.projector = "qwen3vl_merger";
    g.patch = 16;
    g.merge = 2;
    g.min_tokens = 8;
    g.max_tokens = 4096;
    g.mean[0] = 0.5f; g.mean[1] = 0.5f; g.mean[2] = 0.5f;
    g.stdv[0] = 0.5f; g.stdv[1] = 0.5f; g.stdv[2] = 0.5f;

    struct Case { int w, h, max_tok; };
    const Case cases[] = {
        {64, 48, 1024},        // upscale to min_tokens
        {333, 333, 1024},      // odd square
        {1024, 1024, 1024},    // exact aligned size (no resize, no pad)
        {640, 400, 1024},      // pad_ceil vertical padding (oy > 0)
        {400, 640, 1024},      // pad_ceil horizontal padding (ox > 0)
        {1280, 720, 1024},     // 16:9 downscale + pad
        {1920, 1080, 1024},    // 1080p downscale
        {1920, 1080, 4096},    // 1080p high budget
        {960, 320, 1024},      // wide aspect
        {3840, 2160, 1024},    // 4K downscale
    };
    int idx = 0;
    for (const Case& c : cases) {
        const ImageU8 src = make_test_image(c.w, c.h, (uint32_t) (100 + idx++));
        PreparedImage prep;
        std::string err;
        CHECK(prepare_image(src, g, 0, c.max_tok, prep, err));
        std::vector<float> ref_patches, gpu_patches;
        cpu_pack_patches_qwen(prep, g.patch, ref_patches);
        int pw = 0, ph = 0;
        CHECK(vit_cuda_test_prep_patches(src, g, 0, c.max_tok, gpu_patches, pw, ph, err));
        if (!err.empty()) { std::printf("FAIL prep %dx%d: %s\n", c.w, c.h, err.c_str()); continue; }
        CHECK(pw == prep.w / g.patch && ph == prep.h / g.patch);
        CHECK(gpu_patches.size() == ref_patches.size());
        float max_diff = 0.0f;
        size_t bit_diff = 0;
        for (size_t i = 0; i < ref_patches.size(); ++i) {
            const float d = std::fabs(gpu_patches[i] - ref_patches[i]);
            if (d > max_diff) max_diff = d;
            if (std::memcmp(&gpu_patches[i], &ref_patches[i], 4) != 0) ++bit_diff;
        }
        std::printf("gpu prep %4dx%-4d (max_tok=%4d -> %4dx%-4d): max_abs_diff=%.6g bit_diff=%zu\n",
                    c.w, c.h, c.max_tok, prep.w, prep.h, max_diff, bit_diff);
        CHECK(max_diff == 0.0f && bit_diff == 0);
    }
}

void test_fa_bq128_parity() {
    const int ns[] = {1, 63, 64, 127, 128, 129, 513, 1024};
    struct Shape { int H, HD; };
    const Shape shapes[] = {{16, 72}, {8, 64}};
    for (const Shape& sh : shapes) {
        const float qscale = 1.0f / std::sqrt((float) sh.HD);
        for (int N : ns) {
            const int D = sh.H * sh.HD;
            const size_t elems = (size_t) N * (size_t) D;
            std::vector<uint16_t> q(elems), k(elems), v(elems);
            uint32_t st = (uint32_t) (N * 1315423911u ^ sh.HD * 2654435761u);
            auto next_f = [&]() -> float {
                st = st * 1664525u + 1013904223u;
                return ((float) ((int) (st >> 16) - 32768) / 32768.0f);
            };
            for (size_t i = 0; i < elems; ++i) {
                q[i] = f32_to_f16_bits(next_f() * qscale);
                k[i] = f32_to_f16_bits(next_f());
                v[i] = f32_to_f16_bits(next_f());
            }
            std::vector<float> ref_bq64, bq128_f32;
            std::vector<uint16_t> bq128_f16;
            bool skipped = false;
            std::string err;
            CHECK(vit_cuda_test_fa_bq128(N, sh.H, sh.HD, q.data(), k.data(), v.data(), ref_bq64, bq128_f32, bq128_f16, skipped, err));
            if (!err.empty()) { std::printf("FAIL FA N=%d HD=%d: %s\n", N, sh.HD, err.c_str()); continue; }
            if (skipped) {
                std::printf("fa_bq128 parity: skipped (compute capability < 8.0)\n");
                return;
            }
            float max_f32_diff = 0.0f, max_f16_diff = 0.0f;
            for (size_t i = 0; i < elems; ++i) {
                max_f32_diff = std::max(max_f32_diff, std::fabs(bq128_f32[i] - ref_bq64[i]));
                const float ref_f16 = f16_bits_to_f32(f32_to_f16_bits(f16_clamp(ref_bq64[i])));
                max_f16_diff = std::max(max_f16_diff, std::fabs(f16_bits_to_f32(bq128_f16[i]) - ref_f16));
            }
            CHECK(max_f32_diff == 0.0f);
            CHECK(max_f16_diff <= 1e-3f);
            std::printf("fa_bq128 H=%2d HD=%2d N=%4d: f32_max_diff=%.6g f16_max_diff=%.6g\n", sh.H, sh.HD, N, max_f32_diff, max_f16_diff);
        }
    }
}

void test_layernorm_parity() {
    const int dims[] = {1152, 1024, 1155};
    const int rows = 17;
    const float eps = 1e-6f;
    for (int D : dims) {
        const size_t n = (size_t) rows * (size_t) D;
        std::vector<float> x(n), y(n), rb(D), w(D), b(D);
        uint32_t st = (uint32_t) (D * 747796405u + 2891336453u);
        auto next_f = [&]() -> float {
            st = st * 1664525u + 1013904223u;
            return ((float) ((int) (st >> 16) - 32768) / 16384.0f);
        };
        for (size_t i = 0; i < n; ++i) { x[i] = next_f(); y[i] = next_f(); }
        for (int i = 0; i < D; ++i) { rb[i] = next_f(); w[i] = 0.5f + 0.5f * next_f(); b[i] = next_f(); }

        std::vector<float> gpu_ln, gpu_res_x, gpu_res_ln;
        std::string err;
        CHECK(vit_cuda_test_layernorm(rows, D, eps, x.data(), y.data(), rb.data(), w.data(), b.data(), gpu_ln, gpu_res_x, gpu_res_ln, err));
        if (!err.empty()) { std::printf("FAIL layernorm D=%d: %s\n", D, err.c_str()); continue; }

        float max_ln = 0.0f, max_rx = 0.0f, max_rln = 0.0f;
        for (int r = 0; r < rows; ++r) {
            double s = 0.0;
            for (int i = 0; i < D; ++i) s += x[(size_t) r * D + i];
            const double mean = s / D;
            double v = 0.0;
            for (int i = 0; i < D; ++i) { const double d = x[(size_t) r * D + i] - mean; v += d * d; }
            const double inv = 1.0 / std::sqrt(v / D + eps);
            for (int i = 0; i < D; ++i) {
                const float ref = (float) ((x[(size_t) r * D + i] - mean) * inv * w[i] + b[i]);
                max_ln = std::max(max_ln, std::fabs(gpu_ln[(size_t) r * D + i] - ref));
            }

            std::vector<float> rx(D);
            double sr = 0.0;
            for (int i = 0; i < D; ++i) {
                rx[i] = x[(size_t) r * D + i] + (y[(size_t) r * D + i] + rb[i]);
                max_rx = std::max(max_rx, std::fabs(gpu_res_x[(size_t) r * D + i] - rx[i]));
                sr += rx[i];
            }
            const double mean_r = sr / D;
            double vr = 0.0;
            for (int i = 0; i < D; ++i) { const double d = rx[i] - mean_r; vr += d * d; }
            const double inv_r = 1.0 / std::sqrt(vr / D + eps);
            for (int i = 0; i < D; ++i) {
                const float ref = (float) ((rx[i] - mean_r) * inv_r * w[i] + b[i]);
                max_rln = std::max(max_rln, std::fabs(gpu_res_ln[(size_t) r * D + i] - ref));
            }
        }
        std::printf("layernorm D=%4d: max_ln=%.6g max_res_x=%.6g max_res_ln=%.6g\n", D, max_ln, max_rx, max_rln);
        CHECK(max_ln <= 1e-5f && max_rx <= 1e-6f && max_rln <= 1e-5f);
    }
}

void cosine_stats(const std::vector<float>& a, const std::vector<float>& b, int n_tok, int dim, double& global_cos, double& tokmin_cos) {
    double gdot = 0.0, ga = 0.0, gb = 0.0;
    tokmin_cos = 1.0;
    for (int t = 0; t < n_tok; ++t) {
        double dot = 0.0, na = 0.0, nb = 0.0;
        const size_t base = (size_t) t * (size_t) dim;
        for (int d = 0; d < dim; ++d) {
            const double va = a[base + d], vb = b[base + d];
            dot += va * vb;
            na += va * va;
            nb += vb * vb;
        }
        gdot += dot;
        ga += na;
        gb += nb;
        const double denom = std::sqrt(na) * std::sqrt(nb);
        const double c = denom > 0.0 ? (dot / denom) : 1.0;
        if (c < tokmin_cos) tokmin_cos = c;
    }
    const double gdenom = std::sqrt(ga) * std::sqrt(gb);
    global_cos = gdenom > 0.0 ? (gdot / gdenom) : 1.0;
}

void test_mmproj_end_to_end(const std::string& mmproj_path) {
    Gguf gg;
    VitGeometry geo;
    std::string err;
    if (!gg.open(mmproj_path, err) || !vit_geometry_from_gguf(gg, geo, err) || !vit_geometry_supported(geo, err)) {
        std::printf("FAIL load %s: %s\n", mmproj_path.c_str(), err.c_str());
        ++g_fail;
        return;
    }
    if (geo.projector != "qwen3vl_merger") {
        std::printf("mmproj %s has projector=%s (skipping Qwen fast_u8 e2e check)\n", mmproj_path.c_str(), geo.projector.c_str());
        return;
    }

    const std::pair<int, int> sizes[] = {
        {333, 333}, {1280, 720}, {1920, 1080}, {2560, 1440}, {3840, 2160}, {1024, 1024},
    };
    const int limits[] = {1024, 4096};
    struct RefOut {
        int nx = 0, ny = 0;
        std::vector<float> rows;
    };
    std::vector<ImageU8> imgs;
    for (size_t i = 0; i < sizeof(sizes) / sizeof(sizes[0]); ++i)
        imgs.push_back(make_test_image(sizes[i].first, sizes[i].second, (uint32_t) (500 + i)));

    std::vector<RefOut> refs;
    size_t bytes0_16k = 0;
    {
        set_env_var("STRATA_VIT_CUDA_FAST", "0");
        VitGpu gpu0;
        if (!gpu0.load(gg, geo, 0, 4096 * 4, err)) {
            std::printf("FAIL gpu0.load: %s\n", err.c_str());
            ++g_fail;
            return;
        }
        CHECK(!gpu0.supports_fast_u8());
        for (int max_tok : limits) {
            for (const ImageU8& img : imgs) {
                PreparedImage prep;
                CHECK(prepare_image(img, geo, 0, max_tok, prep, err));
                RefOut r;
                CHECK(gpu0.encode(prep, r.rows, r.nx, r.ny, err));
                refs.push_back(std::move(r));
            }
        }
        // Measure 16,384-token budget on 3840x2160 (8,160 tokens, N=32,640 patches -> triggers 1 GiB d_S when FAST=0).
        PreparedImage prep16k;
        std::vector<float> rows16k;
        int nx16 = 0, ny16 = 0;
        CHECK(prepare_image(imgs[4], geo, 0, 16384, prep16k, err));
        CHECK(gpu0.encode(prep16k, rows16k, nx16, ny16, err));
        bytes0_16k = gpu0.device_bytes();
    }

    size_t bytes1_16k = 0;
    {
        set_env_var("STRATA_VIT_CUDA_FAST", "1");
        VitGpu gpu1;
        if (!gpu1.load(gg, geo, 0, 4096 * 4, err)) {
            std::printf("FAIL gpu1.load: %s\n", err.c_str());
            ++g_fail;
            return;
        }
        CHECK(gpu1.supports_fast_u8());
        size_t ridx = 0;
        for (int max_tok : limits) {
            for (const ImageU8& img : imgs) {
                std::vector<float> rows1, rows2;
                int nx1 = 0, ny1 = 0, nx2 = 0, ny2 = 0;
                CHECK(gpu1.encode_u8(img, 0, max_tok, rows1, nx1, ny1, err));
                CHECK(gpu1.encode_u8(img, 0, max_tok, rows2, nx2, ny2, err));
                const RefOut& ref = refs[ridx++];
                CHECK(nx1 == ref.nx && ny1 == ref.ny);
                CHECK(nx2 == nx1 && ny2 == ny1 && rows1 == rows2);
                double gcos = 0.0, tokmin = 0.0;
                cosine_stats(ref.rows, rows1, nx1 * ny1, geo.out_dim, gcos, tokmin);
                std::printf("e2e %4dx%-4d max_tok=%4d (%dx%d=%4d tok): cos=%.7f tokmin=%.7f det=%s\n",
                            img.w, img.h, max_tok, nx1, ny1, nx1 * ny1, gcos, tokmin, rows1 == rows2 ? "exact" : "DIFF");
                CHECK(gcos >= 0.99999);
                CHECK(tokmin >= 0.999);
            }
        }
        std::vector<float> rows16k;
        int nx16 = 0, ny16 = 0;
        CHECK(gpu1.encode_u8(imgs[4], 0, 16384, rows16k, nx16, ny16, err));
        bytes1_16k = gpu1.device_bytes();
    }

    int major = 0;
    (void) cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, 0);
    const int hdp = (geo.head_dim + 15) / 16 * 16;
    const double mb0 = (double) bytes0_16k / (1024.0 * 1024.0);
    const double mb1 = (double) bytes1_16k / (1024.0 * 1024.0);
    if (major >= 7 && geo.head_dim % 8 == 0 && hdp >= 64 && hdp <= 128) {
        size_t bytes_nofa_16k = 0;
        {
            set_env_var("STRATA_VIT_CUDA_FAST", "0");
            set_env_var("STRATA_VIT_FA_WMMA", "0");
            VitGpu gpu_nofa;
            if (gpu_nofa.load(gg, geo, 0, 4096 * 4, err)) {
                PreparedImage prep16k;
                std::vector<float> rows16k;
                int nx16 = 0, ny16 = 0;
                CHECK(prepare_image(imgs[4], geo, 0, 16384, prep16k, err));
                CHECK(gpu_nofa.encode(prep16k, rows16k, nx16, ny16, err));
                bytes_nofa_16k = gpu_nofa.device_bytes();
            } else {
                std::printf("FAIL gpu_nofa.load: %s\n", err.c_str());
                ++g_fail;
            }
            set_env_var("STRATA_VIT_FA_WMMA", nullptr);
        }
        const double mb_nofa = (double) bytes_nofa_16k / (1024.0 * 1024.0);
        std::printf("16K-token VRAM (3840x2160): NOFA %.1f MiB, FAST=0 %.1f MiB, FAST=1 %.1f MiB (saved %.1f MiB)\n",
                    mb_nofa, mb0, mb1, mb_nofa - mb1);
        CHECK(bytes_nofa_16k >= bytes0_16k + 900ULL * 1024ULL * 1024ULL);
        CHECK(bytes_nofa_16k >= bytes1_16k + 900ULL * 1024ULL * 1024ULL);
    } else {
        std::printf("16K-token VRAM (3840x2160): FAST=0 %.1f MiB, FAST=1 %.1f MiB\n", mb0, mb1);
    }
}

}  // namespace

int main(int argc, char** argv) {
    test_cuda_fast_tier_whitelist();
    test_bicubic_weights_invariants();
    std::string why;
    if (!VitGpu::available(why)) {
        std::printf("strata-vision-own-cuda-test: no CUDA GPU (%s), skipping GPU tests\n", why.c_str());
        return g_fail ? 1 : 0;
    }
    test_gpu_prep_parity();
    test_fa_bq128_parity();
    test_layernorm_parity();
    if (argc >= 2 && argv[1][0] != '\0') {
        test_mmproj_end_to_end(argv[1]);
    }
    std::printf(g_fail ? "strata-vision-own-cuda-test: %d FAILED\n" : "strata-vision-own-cuda-test: all ok\n", g_fail);
    return g_fail ? 1 : 0;
}
