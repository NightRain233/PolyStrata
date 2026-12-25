// metal/src/poly/m41_prefill.cpp - Opt-in Apple11 Metal 4.1 (MTLLanguageVersion4_1)
// hardware zero-LUT F16 x MXFP4 -> F32 and native direct-store FP8 x FP8 -> F32 dense prefill.
#include "m41_prefill.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "pipeline_cache.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>

namespace strata::poly::metal_detail {
namespace {

constexpr const char* kLibNameMsl41 = "poly_m41_prefill";
constexpr const char* kLibNamePrep = "poly_m41_prep";
constexpr int kGroupM = 8;

struct M41RepackMxfp4Args {
    const void* p[3]{};
    int n_in = 0;
    int n_out = 0;
};
static_assert(sizeof(M41RepackMxfp4Args) == 32);

struct M41ElemFp8Args {
    const void* p[2]{};
    uint64_t n = 0;
};
static_assert(sizeof(M41ElemFp8Args) == 24);

struct M41DqFp8Args {
    const void* p[2]{};
    uint64_t row_bytes = 0;
    int ni = 0;
    int no = 0;
};
static_assert(sizeof(M41DqFp8Args) == 32);

struct M41Mxfp4GemmArgs {
    const void* p[4]{};
    int m = 0;
    int n = 0;
    int k = 0;
    int group_m = kGroupM;
};
static_assert(sizeof(M41Mxfp4GemmArgs) == 48);

struct M41Fp8GemmArgs {
    const void* p[3]{};
    int m = 0;
    int n = 0;
    int k = 0;
    int group_m = kGroupM;
};
static_assert(sizeof(M41Fp8GemmArgs) == 40);

std::atomic<int> g_mxfp4_override{-1};  // -1 = env, 0 = off, 1 = on, 2 = force
std::atomic<int> g_fp8_override{-1};    // -1 = env, 0 = off, 1 = on
std::atomic<int> g_fp8_tile_override{int(M41Fp8Tile::Auto)};
thread_local bool g_suppress_m41_fp8 = false;

int m41_mxfp4_env_mode() noexcept {
    static const int mode = []() noexcept -> int {
        const char* raw = std::getenv("STRATA_METAL_M41_MXFP4");
        if (!raw || !*raw) return 0;
        std::string s(raw);
        for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
        if (s == "force") return 2;
        if (s == "1" || s == "on" || s == "true" || s == "yes") return 1;
        return 0;
    }();
    return mode;
}

int m41_mxfp4_active_mode() noexcept {
    const int ov = g_mxfp4_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov;
    return m41_mxfp4_env_mode();
}

bool m41_fp8_env_on() noexcept {
    static const int env = parse_optional_bool_env("STRATA_METAL_M41_FP8");
    return env > 0;
}

inline size_t align256(size_t n) noexcept {
    return (n + 255u) & ~size_t(255u);
}

bool mul_le_limit(size_t a, size_t b, size_t limit, size_t& out) noexcept {
    if (a > 0 && b > limit / a) return false;
    out = a * b;
    return out <= limit;
}

bool ranges_overlap(const void* a, size_t a_len, const void* b, size_t b_len) noexcept {
    if (!a || !b || a_len == 0 || b_len == 0) return false;
    const uintptr_t a_lo = reinterpret_cast<uintptr_t>(a);
    const uintptr_t b_lo = reinterpret_cast<uintptr_t>(b);
    const uintptr_t max_u = std::numeric_limits<uintptr_t>::max();
    const uintptr_t a_hi = (a_len > max_u - a_lo) ? max_u : (a_lo + a_len);
    const uintptr_t b_hi = (b_len > max_u - b_lo) ? max_u : (b_lo + b_len);
    return a_lo < b_hi && b_lo < a_hi;
}

struct M41DqFp8Spec {
    const char* kernel = nullptr;
    int64_t qk = 0;
};

M41DqFp8Spec m41_dq_fp8_spec(int type) noexcept {
    switch (type) {
    case 8:  return {"poly_m41_dq_fp8_a16_q8_0", 32};
    case 12: return {"poly_m41_dq_fp8_a16_q4_K", 256};
    case 13: return {"poly_m41_dq_fp8_a16_q5_K", 256};
    case 14: return {"poly_m41_dq_fp8_a16_q6_K", 256};
    case 18: return {"poly_m41_dq_fp8_a16_iq3_xxs", 256};
    case 21: return {"poly_m41_dq_fp8_a16_iq3_s", 256};
    case 23: return {"poly_m41_dq_fp8_a16_iq4_xs", 256};
    case 39: return {"poly_m41_dq_fp8_a16_mxfp4", 32};
    default: return {nullptr, 0};  // Strictly excludes NVFP4 (40), F32 (0), and unsupported quants
    }
}

template <class Args>
void dispatch_m41_prep(const char* name, const Args& args, void* stream,
                       gpu::metal::Grid groups, uint32_t threads,
                       gpu::metal::Resources resources) {
    if (metal_device_supports_apple11()) {
        dispatch_msl41(kLibNameMsl41, m41_prefill_nax_source(), name, args, stream, groups, threads, resources);
    } else {
        dispatch(kLibNamePrep, m41_prefill_source(), name, args, stream, groups, threads, resources);
    }
}

void launch_elem_to_fp8_a16(const void* src, void* dst_fp8, int64_t count, const char* kname, void* stream) {
    if (!src || !dst_fp8 || count <= 0) {
        throw std::invalid_argument(std::string(kname) + ": invalid count or null buffer");
    }
    if ((reinterpret_cast<uintptr_t>(src) & 7u) != 0u || (reinterpret_cast<uintptr_t>(dst_fp8) & 3u) != 0u) {
        throw std::invalid_argument(std::string(kname) + ": misaligned src (need 8B) or dst_fp8 (need 4B)");
    }
    M41ElemFp8Args args{};
    args.p[0] = src;
    args.p[1] = dst_fp8;
    args.n = uint64_t(count);

    const size_t src_bytes = 2ULL * size_t(count);
    const size_t dst_bytes = size_t(count);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, uint64_t(src_bytes) + uint64_t(dst_bytes), 0});
    }
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {src_bytes, dst_bytes};
    const uint64_t threads = (uint64_t(count) + 3ULL) / 4ULL;
    const uint32_t gx = uint32_t((threads + 255ULL) / 256ULL);
    dispatch_m41_prep(kname, args, stream, {gx, 1u, 1u}, 256u, {args.p, 2, true, nullptr, modes, sizes});
}

bool m41_mxfp4_ready() noexcept {
    static const bool ok = []() noexcept {
        if (!metal_device_supports_apple11()) return false;
        try {
            std::string err;
            const auto& src = m41_prefill_nax_source();
            auto ok_p = [&](const char* name, uint32_t min_th) -> bool {
                auto* p = strata::poly::metal_detail::pipeline_msl41(kLibNameMsl41, src.c_str(), name, err);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_m41_repack_mxfp4_ggml_to_planar", 256u) &&
                   ok_p("poly_m41_gemm_f16_mxfp4_64_64_4", 128u) &&
                   ok_p("poly_m41_gemm_f16_mxfp4_32_64_2", 64u);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool m41_fp8_ready() noexcept {
    static const bool ok = []() noexcept {
        if (!metal_device_supports_apple11()) return false;
        try {
            std::string err;
            const auto& src = m41_prefill_nax_source();
            auto ok_p = [&](const char* name, uint32_t min_th) -> bool {
                auto* p = strata::poly::metal_detail::pipeline_msl41(kLibNameMsl41, src.c_str(), name, err);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_m41_half_to_fp8_a16", 256u) &&
                   ok_p("poly_m41_half_to_fp8_w_a16", 256u) &&
                   ok_p("poly_m41_bf16_to_fp8_a16", 256u) &&
                   ok_p("poly_m41_bf16_to_fp8_w_a16", 256u) &&
                   ok_p("poly_m41_gemm_fp8_swiz_64_64_2", 64u) &&
                   ok_p("poly_m41_gemm_fp8_swiz_128_64_4", 128u);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

}  // namespace

const std::string& m41_prefill_source() {
    static const std::string src = quant_block_source() + read_source(STRATA_POLY_M41_PREFILL_SOURCE);
    return src;
}

const std::string& m41_prefill_nax_source() {
    static const std::string src = std::string("#define STRATA_METAL_M41_NAX 1\n") + m41_prefill_source();
    return src;
}

ScopedSuppressM41Fp8::ScopedSuppressM41Fp8(bool suppress) noexcept : prev(g_suppress_m41_fp8) {
    if (suppress) g_suppress_m41_fp8 = true;
}

ScopedSuppressM41Fp8::~ScopedSuppressM41Fp8() noexcept {
    g_suppress_m41_fp8 = prev;
}

bool metal_m41_mxfp4_flag_on() noexcept {
    return m41_mxfp4_active_mode() > 0;
}

bool metal_m41_mxfp4_force_on() noexcept {
    return m41_mxfp4_active_mode() == 2;
}

bool metal_m41_mxfp4_enabled() noexcept {
    if (!metal_m41_mxfp4_flag_on()) return false;
    if (!hw_topo().is_apple11) return false;
    if (!gpu::metal::optimize()) return false;
    if (!mm_backend_is_m4()) return false;
    return m41_mxfp4_ready();
}

void metal_m41_mxfp4_set_override(int mode) noexcept {
    g_mxfp4_override.store(mode, std::memory_order_release);
}

bool metal_m41_fp8_flag_on() noexcept {
    const int ov = g_fp8_override.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    return m41_fp8_env_on();
}

bool metal_m41_fp8_enabled() noexcept {
    if (!metal_m41_fp8_flag_on()) return false;
    if (!hw_topo().is_apple11) return false;
    if (!gpu::metal::optimize()) return false;
    if (!mm_backend_is_m4()) return false;
    return m41_fp8_ready();
}

void metal_m41_fp8_set_override(int mode) noexcept {
    g_fp8_override.store(mode, std::memory_order_release);
}

void metal_m41_fp8_set_tile_override(M41Fp8Tile tile) noexcept {
    g_fp8_tile_override.store(int(tile), std::memory_order_release);
}

M41Fp8Choice pick_m41_fp8_tile(int m, int n, int k, int gpu_cores) noexcept {
    (void) k;
    const auto ov = static_cast<M41Fp8Tile>(g_fp8_tile_override.load(std::memory_order_acquire));
    if (ov == M41Fp8Tile::Tile64x64Sg2) return {64, 64, 2, kGroupM};
    if (ov == M41Fp8Tile::Tile128x64Sg4) return {128, 64, 4, kGroupM};
    const uint64_t min_tgs = topo_gemm_min_tgs(gpu_cores);
    const uint64_t um = m > 0 ? uint64_t(m) : 0ULL;
    const uint64_t un = n > 0 ? uint64_t(n) : 0ULL;
    const uint64_t tgs_128_64 = ((um + 127ULL) / 128ULL) * ((un + 63ULL) / 64ULL);
    if (tgs_128_64 >= min_tgs && m >= 2048 && n >= 2048) {
        return {128, 64, 4, kGroupM};
    }
    return {64, 64, 2, kGroupM};
}

// ---- Part A: MXFP4 Repack & Hardware Zero-LUT GEMM ----

void repack_mxfp4_ggml_to_a11_cpu(const void* src_gguf, void* dst_data, void* dst_scales,
                                  int64_t n_in, int64_t n_out) {
    if (!src_gguf || !dst_data || !dst_scales || n_in <= 0 || n_out <= 0 || (n_in % 32) != 0) {
        throw std::invalid_argument("repack_mxfp4_ggml_to_a11_cpu: invalid shape or null buffer");
    }
    const auto* src = static_cast<const uint8_t*>(src_gguf);
    auto* data_out = static_cast<uint8_t*>(dst_data);
    auto* scale_out = static_cast<uint8_t*>(dst_scales);
    const uint64_t n_kb = uint64_t(n_in / 32);
    const uint64_t total_blocks = uint64_t(n_out) * n_kb;
    for (uint64_t blk = 0; blk < total_blocks; ++blk) {
        const uint8_t* bl = src + blk * 17ULL;
        scale_out[blk] = bl[0];
        uint8_t* out = data_out + blk * 16ULL;
        for (int j = 0; j < 8; ++j) {
            const uint8_t b0 = bl[1 + 2 * j];
            const uint8_t b1 = bl[1 + 2 * j + 1];
            out[j] = static_cast<uint8_t>((b0 & 0x0Fu) | ((b1 & 0x0Fu) << 4));
            out[8 + j] = static_cast<uint8_t>((b0 >> 4) | (b1 & 0xF0u));
        }
    }
}

void m41_repack_mxfp4_ggml_to_planar_gpu(const void* src_ggml, void* dst_data, void* dst_scales,
                                         int64_t n_in, int64_t n_out, void* stream) {
    if (!src_ggml || !dst_data || !dst_scales || n_in <= 0 || n_out <= 0 ||
        n_in > INT32_MAX || n_out > INT32_MAX || (n_in % 32) != 0) {
        throw std::invalid_argument("m41_repack_mxfp4_ggml_to_planar_gpu: invalid shape or null buffer");
    }
    if ((reinterpret_cast<uintptr_t>(dst_data) & 15u) != 0u) {
        throw std::invalid_argument("m41_repack_mxfp4_ggml_to_planar_gpu: dst_data must be 16-byte aligned");
    }
    const uint64_t n_kb = uint64_t(n_in / 32);
    const uint64_t total_blocks = uint64_t(n_out) * n_kb;
    const size_t src_bytes = size_t(total_blocks) * 17ULL;
    const size_t data_bytes = size_t(total_blocks) * 16ULL;
    const size_t scale_bytes = size_t(total_blocks);

    M41RepackMxfp4Args args{};
    args.p[0] = src_ggml;
    args.p[1] = dst_data;
    args.p[2] = dst_scales;
    args.n_in = int(n_in);
    args.n_out = int(n_out);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize,
                                    uint64_t(src_bytes) + uint64_t(data_bytes) + uint64_t(scale_bytes), 0});
    }
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W
    };
    const size_t sizes[3] = {src_bytes, data_bytes, scale_bytes};
    const uint32_t gx = uint32_t((total_blocks + 255ULL) / 256ULL);
    dispatch_m41_prep("poly_m41_repack_mxfp4_ggml_to_planar", args, stream, {gx, 1u, 1u}, 256u,
                      {args.p, 3, true, nullptr, modes, sizes});
}

void m41_gemm_f16_mxfp4_planar(const void* a_f16, const void* b_data, const void* b_scales,
                               float* y_f32, int m, int n, int k, void* stream, int force_tile) {
    if (!a_f16 || !b_data || !b_scales || !y_f32 || m <= 0 || n <= 0 || k <= 0 || (k % 32) != 0) {
        throw std::invalid_argument("m41_gemm_f16_mxfp4_planar: invalid shape or null buffer");
    }
    const bool use_32 = (force_tile == 1) || (force_tile == 0 && m < 128);
    const int tm = use_32 ? 32 : 64;
    const int tn = 64;
    const int sg = use_32 ? 2 : 4;
    const char* kname = use_32 ? "poly_m41_gemm_f16_mxfp4_32_64_2" : "poly_m41_gemm_f16_mxfp4_64_64_4";

    M41Mxfp4GemmArgs args{};
    args.p[0] = a_f16;
    args.p[1] = b_data;
    args.p[2] = b_scales;
    args.p[3] = y_f32;
    args.m = m;
    args.n = n;
    args.k = k;
    args.group_m = kGroupM;

    const size_t a_bytes = 2ULL * size_t(m) * size_t(k);
    const size_t data_bytes = size_t(n) * size_t(k / 2);
    const size_t scale_bytes = size_t(n) * size_t(k / 32);
    const size_t y_bytes = 4ULL * size_t(m) * size_t(n);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = uint64_t(a_bytes) + uint64_t(data_bytes) + uint64_t(scale_bytes) + uint64_t(y_bytes);
        const uint64_t flops = 2ULL * uint64_t(m) * uint64_t(n) * uint64_t(k);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, bytes, flops});
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
    };
    const size_t sizes[4] = {a_bytes, data_bytes, scale_bytes, y_bytes};
    const uint32_t gx = uint32_t((uint64_t(n) + uint64_t(tn) - 1ULL) / uint64_t(tn));
    const uint32_t gy = uint32_t((uint64_t(m) + uint64_t(tm) - 1ULL) / uint64_t(tm));
    dispatch_msl41(kLibNameMsl41, m41_prefill_nax_source(), kname, args, stream, {gx, gy, 1u}, uint32_t(sg * 32),
                   {args.p, 4, true, nullptr, modes, sizes});
}

bool try_dispatch_m41_mxfp4_mul(const void* w_ggml, int64_t nr, int64_t nc,
                                const void* x_f16, int64_t total, float* y_f32, void* stream) {
    if (!metal_m41_mxfp4_enabled()) return false;
    if (!w_ggml || !x_f16 || !y_f32) return false;
    const int64_t min_total = metal_m41_mxfp4_force_on() ? 64 : 128;
    if (total < min_total || nr < 64 || nc < 32 || (nc % 32) != 0) return false;
    if (total > INT32_MAX || nr > INT32_MAX || nc > INT32_MAX) return false;

    const size_t max_b = dq_store_max_bytes();
    const size_t u_nr = size_t(nr);
    const size_t u_nc = size_t(nc);
    const size_t u_tot = size_t(total);
    size_t data_bytes = 0, scale_bytes = 0;
    if (!mul_le_limit(u_nr, u_nc / 2u, max_b, data_bytes)) return false;
    if (!mul_le_limit(u_nr, u_nc / 32u, max_b, scale_bytes)) return false;
    const size_t data_aligned = align256(data_bytes);
    if (data_aligned > max_b || scale_bytes > max_b - data_aligned) return false;
    const size_t total_scratch = data_aligned + scale_bytes;

    DqStoreLease lease = dq_store_ensure_leased(total_scratch, stream);
    if (!lease) return false;

    const size_t w_src_bytes = size_t(quant::row_bytes(39, nc)) * u_nr;
    const size_t x_in_bytes = 2ULL * u_tot * u_nc;
    const size_t y_out_bytes = 4ULL * u_tot * u_nr;
    if (ranges_overlap(lease.ptr, total_scratch, w_ggml, w_src_bytes) ||
        ranges_overlap(lease.ptr, total_scratch, x_f16, x_in_bytes) ||
        ranges_overlap(lease.ptr, total_scratch, y_f32, y_out_bytes)) {
        return false;
    }

    void* dst_data = lease.ptr;
    void* dst_scales = static_cast<uint8_t*>(lease.ptr) + data_aligned;
    m41_repack_mxfp4_ggml_to_planar_gpu(w_ggml, dst_data, dst_scales, nc, nr, stream);
    m41_gemm_f16_mxfp4_planar(x_f16, dst_data, dst_scales, y_f32, int(total), int(nr), int(nc), stream);
    return true;
}

// ---- Part B: Balanced alpha=16 1-pass FP8 Quantizers & Native Direct-Store FP8 GEMM ----

uint8_t m41_f32_to_fp8_e4m3_cpu(float x) noexcept {
    if (std::isnan(x)) return 0u;
    uint32_t bits = 0;
    std::memcpy(&bits, &x, sizeof(bits));
    const uint8_t sign = static_cast<uint8_t>((bits >> 24) & 0x80u);
    const float ax = std::fabs(x);
    if (ax >= 448.0f) return static_cast<uint8_t>(sign | 0x7Eu);
    if (ax < 0.015625f) {
        const float scaled = ax * 512.0f;
        const float fl = std::floor(scaled);
        const float frac = scaled - fl;
        uint32_t m = static_cast<uint32_t>(fl);
        if (frac > 0.5f || (frac == 0.5f && (m & 1u) != 0u)) ++m;
        return static_cast<uint8_t>(sign | static_cast<uint8_t>(m));
    }
    uint32_t abits = 0;
    std::memcpy(&abits, &ax, sizeof(abits));
    const uint32_t exp_biased = ((abits >> 23) & 0xFFu) - 120u;
    const uint32_t mant23 = abits & 0x7FFFFFu;
    const uint32_t r = mant23 + 0x7FFFFu + ((mant23 >> 20) & 1u);
    const uint32_t code = (exp_biased << 3) + (r >> 20);
    return static_cast<uint8_t>(sign | static_cast<uint8_t>(std::min<uint32_t>(code, 0x7Eu)));
}

float m41_fp8_e4m3_to_f32_cpu(uint8_t b) noexcept {
    const float sign = (b & 0x80u) ? -1.0f : 1.0f;
    const uint32_t exp = (b >> 3) & 0x0Fu;
    const uint32_t mant = b & 0x07u;
    if (exp == 15u && mant == 7u) return std::numeric_limits<float>::quiet_NaN();
    if (exp == 0u) return sign * static_cast<float>(mant) * (1.0f / 512.0f);
    return sign * std::ldexp(1.0f + static_cast<float>(mant) * 0.125f, static_cast<int>(exp) - 7);
}

void m41_quantize_half_to_fp8_a16(const void* src_f16, void* dst_fp8, int64_t count,
                                  bool is_weight, void* stream) {
    const char* kname = is_weight ? "poly_m41_half_to_fp8_w_a16" : "poly_m41_half_to_fp8_a16";
    launch_elem_to_fp8_a16(src_f16, dst_fp8, count, kname, stream);
}

void m41_quantize_bf16_to_fp8_a16(const void* src_bf16, void* dst_fp8, int64_t count,
                                  bool is_weight, void* stream) {
    const char* kname = is_weight ? "poly_m41_bf16_to_fp8_w_a16" : "poly_m41_bf16_to_fp8_a16";
    launch_elem_to_fp8_a16(src_bf16, dst_fp8, count, kname, stream);
}

bool m41_dq_quant_to_fp8_a16(const void* w_quant, int type, int64_t nr, int64_t nc,
                             void* dst_fp8, void* stream) {
    if (!w_quant || !dst_fp8 || nr <= 0 || nc <= 0 || nr > INT32_MAX || nc > INT32_MAX) return false;
    if ((reinterpret_cast<uintptr_t>(dst_fp8) & 15u) != 0u) return false;
    const M41DqFp8Spec spec = m41_dq_fp8_spec(type);
    if (!spec.kernel || (nc % spec.qk) != 0 || (nc % 16) != 0) return false;

    const uint64_t row_bytes = quant::row_bytes(type, nc);
    const size_t src_bytes = size_t(row_bytes) * size_t(nr);
    const size_t dst_bytes = size_t(nr) * size_t(nc);

    M41DqFp8Args args{};
    args.p[0] = w_quant;
    args.p[1] = dst_fp8;
    args.row_bytes = row_bytes;
    args.ni = int(nc);
    args.no = int(nr);

    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::Quantize, uint64_t(src_bytes) + uint64_t(dst_bytes), 0});
    }
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {src_bytes, dst_bytes};
    const uint64_t threads = uint64_t(nr) * uint64_t(nc / 16);
    const uint32_t gx = uint32_t((threads + 255ULL) / 256ULL);
    dispatch_m41_prep(spec.kernel, args, stream, {gx, 1u, 1u}, 256u, {args.p, 2, true, nullptr, modes, sizes});
    return true;
}

void m41_gemm_fp8_direct(const void* a_fp8, const void* b_fp8, float* y_f32,
                         int m, int n, int k, void* stream) {
    if (!a_fp8 || !b_fp8 || !y_f32 || m <= 0 || n <= 0 || k <= 0) {
        throw std::invalid_argument("m41_gemm_fp8_direct: invalid shape or null buffer");
    }
    const M41Fp8Choice ch = pick_m41_fp8_tile(m, n, k, hw_topo().gpu_cores);
    const char* kname = (ch.tm == 128 && ch.tn == 64 && ch.sg == 4)
        ? "poly_m41_gemm_fp8_swiz_128_64_4"
        : "poly_m41_gemm_fp8_swiz_64_64_2";

    M41Fp8GemmArgs args{};
    args.p[0] = a_fp8;
    args.p[1] = b_fp8;
    args.p[2] = y_f32;
    args.m = m;
    args.n = n;
    args.k = k;
    args.group_m = ch.group_m;

    const size_t a_bytes = size_t(m) * size_t(k);
    const size_t b_bytes = size_t(n) * size_t(k);
    const size_t y_bytes = 4ULL * size_t(m) * size_t(n);
    if (__builtin_expect(gpu::metal::prof_level() > 0, 0)) {
        const uint64_t bytes = uint64_t(a_bytes) + uint64_t(b_bytes) + uint64_t(y_bytes);
        const uint64_t flops = 2ULL * uint64_t(m) * uint64_t(n) * uint64_t(k);
        gpu::metal::prof_push_hint({gpu::metal::ProfCat::GemmPrefill, bytes, flops});
    }
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
    };
    const size_t sizes[3] = {a_bytes, b_bytes, y_bytes};
    const uint32_t gx = uint32_t((uint64_t(n) + uint64_t(ch.tn) - 1ULL) / uint64_t(ch.tn));
    const uint32_t gy = uint32_t((uint64_t(m) + uint64_t(ch.tm) - 1ULL) / uint64_t(ch.tm));
    dispatch_msl41(kLibNameMsl41, m41_prefill_nax_source(), kname, args, stream, {gx, gy, 1u}, uint32_t(ch.sg * 32),
                   {args.p, 3, true, nullptr, modes, sizes});
}

bool try_dispatch_m41_fp8_mul(const void* w, int type, int64_t nr, int64_t nc,
                              const void* x_f16, int64_t total, float* y_f32, void* stream) {
    if (g_suppress_m41_fp8) return false;
    if (!metal_m41_fp8_enabled()) return false;
    if (!w || !x_f16 || !y_f32) return false;
    if ((reinterpret_cast<uintptr_t>(x_f16) & 7u) != 0u) return false;
    if (type == 40 || type == 0) return false;  // Strictly exclude unscaled NVFP4 and F32
    if (type == 8 && poly::metal_planar_q8_registry_active() && poly::metal_planar_q8_is_registered(w)) return false;
    if (poly::metal_planar_pack_registry_active() &&
        poly::metal_planar_pack_query(w) != poly::PlanarPackFormat::None) {
        return false;
    }
    if (total < 128 || nr < 128 || nc < 256 || (nc % 64) != 0) return false;
    if (total > INT32_MAX || nr > INT32_MAX || nc > INT32_MAX) return false;

    const M41DqFp8Spec spec = m41_dq_fp8_spec(type);
    if (!spec.kernel || (nc % spec.qk) != 0) return false;

    const size_t max_b = dq_store_max_bytes();
    const size_t u_nr = size_t(nr);
    const size_t u_nc = size_t(nc);
    const size_t u_tot = size_t(total);
    size_t x_bytes = 0, w_bytes = 0;
    if (!mul_le_limit(u_tot, u_nc, max_b, x_bytes)) return false;
    if (!mul_le_limit(u_nr, u_nc, max_b, w_bytes)) return false;
    const size_t x_aligned = align256(x_bytes);
    const size_t w_aligned = align256(w_bytes);
    if (x_aligned > max_b || w_aligned > max_b - x_aligned) return false;
    const size_t total_scratch = x_aligned + w_aligned;

    DqStoreLease lease = dq_store_ensure_leased(total_scratch, stream);
    if (!lease) return false;

    const size_t w_src_bytes = size_t(quant::row_bytes(type, nc)) * u_nr;
    const size_t x_in_bytes = 2ULL * x_bytes;
    const size_t y_out_bytes = 4ULL * u_tot * u_nr;
    if (ranges_overlap(lease.ptr, total_scratch, w, w_src_bytes) ||
        ranges_overlap(lease.ptr, total_scratch, x_f16, x_in_bytes) ||
        ranges_overlap(lease.ptr, total_scratch, y_f32, y_out_bytes)) {
        return false;
    }

    void* x_fp8 = lease.ptr;
    void* w_fp8 = static_cast<uint8_t*>(lease.ptr) + x_aligned;
    if (!m41_dq_quant_to_fp8_a16(w, type, nr, nc, w_fp8, stream)) return false;
    m41_quantize_half_to_fp8_a16(x_f16, x_fp8, total * nc, /*is_weight=*/false, stream);
    m41_gemm_fp8_direct(x_fp8, w_fp8, y_f32, int(total), int(nr), int(nc), stream);
    return true;
}

bool try_dispatch_m41_fp8_gemm(const void* a, const void* b, float* y,
                               int m, int n, int k, bool is_a_bf16, bool is_b_bf16, void* stream) {
    if (g_suppress_m41_fp8) return false;
    if (!metal_m41_fp8_enabled()) return false;
    if (!a || !b || !y) return false;
    if (((reinterpret_cast<uintptr_t>(a) | reinterpret_cast<uintptr_t>(b)) & 7u) != 0u) return false;
    if (m < 128 || n < 128 || k < 256 || (k % 64) != 0) return false;

    const size_t max_b = dq_store_max_bytes();
    const size_t u_m = size_t(m);
    const size_t u_n = size_t(n);
    const size_t u_k = size_t(k);
    size_t a_bytes = 0, b_bytes = 0;
    if (!mul_le_limit(u_m, u_k, max_b, a_bytes)) return false;
    if (!mul_le_limit(u_n, u_k, max_b, b_bytes)) return false;
    const size_t a_aligned = align256(a_bytes);
    const size_t b_aligned = align256(b_bytes);
    if (a_aligned > max_b || b_aligned > max_b - a_aligned) return false;
    const size_t total_scratch = a_aligned + b_aligned;

    DqStoreLease lease = dq_store_ensure_leased(total_scratch, stream);
    if (!lease) return false;

    const size_t a_in_bytes = 2ULL * a_bytes;
    const size_t b_in_bytes = 2ULL * b_bytes;
    const size_t y_out_bytes = 4ULL * u_m * u_n;
    if (ranges_overlap(lease.ptr, total_scratch, a, a_in_bytes) ||
        ranges_overlap(lease.ptr, total_scratch, b, b_in_bytes) ||
        ranges_overlap(lease.ptr, total_scratch, y, y_out_bytes)) {
        return false;
    }

    void* a_fp8 = lease.ptr;
    void* b_fp8 = static_cast<uint8_t*>(lease.ptr) + a_aligned;
    const int64_t a_elems = int64_t(m) * int64_t(k);
    const int64_t b_elems = int64_t(n) * int64_t(k);
    if (is_a_bf16) m41_quantize_bf16_to_fp8_a16(a, a_fp8, a_elems, /*is_weight=*/false, stream);
    else           m41_quantize_half_to_fp8_a16(a, a_fp8, a_elems, /*is_weight=*/false, stream);
    if (is_b_bf16) m41_quantize_bf16_to_fp8_a16(b, b_fp8, b_elems, /*is_weight=*/true, stream);
    else           m41_quantize_half_to_fp8_a16(b, b_fp8, b_elems, /*is_weight=*/true, stream);
    m41_gemm_fp8_direct(a_fp8, b_fp8, y, m, n, k, stream);
    return true;
}

}  // namespace strata::poly::metal_detail
