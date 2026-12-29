// metal/src/poly/dense_a10_1pass.cpp - Host launcher & policy gate for Apple10 Metal 4
// 1-pass TGSM-reduction kernels (STRATA_METAL_A10_1PASS_FUSE; default ON on apple10-ultra-96g+, OFF elsewhere).
// Zero persistent scratch allocations (0 B).
#include "dense_a10_1pass.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"
#include "repack.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_dense_a10_1pass";

std::atomic<int> g_override_a10_1pass_fuse{-1};
std::atomic<bool> g_1pass_pipelines_probed{false};

bool a10_1pass_fuse_flag_on_impl() noexcept {
    // Atomic rollback: STRATA_METAL_AUTOTUNE=0 strictly disables all 1-pass fusion paths.
    if (!metal_detail::metal_autotune_enabled()) return false;
    const int ov = g_override_a10_1pass_fuse.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_A10_1PASS_FUSE");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().a10_1pass_fuse;
}

struct A10OnePassQ8K8Args {
    const void* w = nullptr;
    const void* x_h = nullptr;
    float* y = nullptr;
    uint64_t row_bytes = 0;
    int32_t m = 0;
    int32_t n = 0;
    int32_t k = 0;
    int32_t pad = 0;
};
static_assert(sizeof(A10OnePassQ8K8Args) == 48);
static_assert(offsetof(A10OnePassQ8K8Args, w) == 0);
static_assert(offsetof(A10OnePassQ8K8Args, x_h) == 8);
static_assert(offsetof(A10OnePassQ8K8Args, y) == 16);
static_assert(offsetof(A10OnePassQ8K8Args, row_bytes) == 24);
static_assert(offsetof(A10OnePassQ8K8Args, m) == 32);
static_assert(offsetof(A10OnePassQ8K8Args, n) == 36);
static_assert(offsetof(A10OnePassQ8K8Args, k) == 40);

struct A10OnePassSmallNArgs {
    const void* x_h = nullptr;
    const void* w = nullptr;
    float* y = nullptr;
    int32_t m = 0;
    int32_t n = 0;
    int32_t k = 0;
    int32_t pad = 0;
};
static_assert(sizeof(A10OnePassSmallNArgs) == 40);
static_assert(offsetof(A10OnePassSmallNArgs, x_h) == 0);
static_assert(offsetof(A10OnePassSmallNArgs, w) == 8);
static_assert(offsetof(A10OnePassSmallNArgs, y) == 16);
static_assert(offsetof(A10OnePassSmallNArgs, m) == 24);
static_assert(offsetof(A10OnePassSmallNArgs, n) == 28);
static_assert(offsetof(A10OnePassSmallNArgs, k) == 32);

struct A10OnePassI8Args {
    const void* x = nullptr;
    const void* xs = nullptr;
    const void* w[2]{};
    const void* ws[2]{};
    float* y[2]{};
    uint32_t no[2]{};
    uint32_t tile_off[3]{};
    int32_t m = 0;
    int32_t k = 0;
    int32_t n_mats = 0;
};
static_assert(sizeof(A10OnePassI8Args) == 96);
static_assert(offsetof(A10OnePassI8Args, x) == 0);
static_assert(offsetof(A10OnePassI8Args, xs) == 8);
static_assert(offsetof(A10OnePassI8Args, w) == 16);
static_assert(offsetof(A10OnePassI8Args, ws) == 32);
static_assert(offsetof(A10OnePassI8Args, y) == 48);
static_assert(offsetof(A10OnePassI8Args, no) == 64);
static_assert(offsetof(A10OnePassI8Args, tile_off) == 72);
static_assert(offsetof(A10OnePassI8Args, m) == 84);
static_assert(offsetof(A10OnePassI8Args, k) == 88);
static_assert(offsetof(A10OnePassI8Args, n_mats) == 92);

bool a10_1pass_fuse_ready() noexcept {
    static std::atomic<int> state{-1};  // -1=unprobed, 0=failed, 1=ready
    const int s = state.load(std::memory_order_acquire);
    if (s >= 0) return s == 1;
    static std::mutex mu;
    std::lock_guard<std::mutex> lk(mu);
    const int s2 = state.load(std::memory_order_relaxed);
    if (s2 >= 0) return s2 == 1;
    g_1pass_pipelines_probed.store(true, std::memory_order_release);
    try {
        const std::string& src = metal_detail::dense_a10_1pass_source();
        struct KernelSpec {
            const char* name;
            uint32_t min_threads;
        };
        static constexpr KernelSpec kKernels[] = {
            {"poly_a10_1pass_q8k8_16x16_ksg8", 256u},
            {"poly_a10_1pass_bf16_16x16_ksg8", 256u},
            {"poly_a10_1pass_bf16_16x32_ksg8", 256u},
            {"poly_a10_1pass_bf16_32x16_ksg8", 256u},
            {"poly_a10_1pass_f32rw_16x16_ksg8", 256u},
            {"poly_a10_1pass_f32rw_32x16_ksg8", 256u},
            {"poly_a10_1pass_i8_32x16_ksg4", 128u},
            {"poly_a10_1pass_i8_32x32_ksg4", 128u},
            {"poly_a10_1pass_i8_64x32_ksg4", 128u},
            {"poly_a10_1pass_i8_64x32_ksg2", 128u},
        };
        std::string err;
        for (const KernelSpec& k : kKernels) {
            auto* p = metal_detail::pipeline(kLibName, src.c_str(), k.name, err, /*fast_math=*/true);
            if (!p || gpu::metal::max_threads(p) < k.min_threads) {
                state.store(0, std::memory_order_release);
                return false;
            }
        }
        state.store(1, std::memory_order_release);
        return true;
    } catch (...) {
        state.store(0, std::memory_order_release);
        return false;
    }
}

void pick_bf16_kernel(int64_t rows, int64_t no, const char*& kname, int& tm, int& tn) noexcept {
    if (no <= 128 || rows <= 32) {
        kname = "poly_a10_1pass_bf16_16x16_ksg8";
        tm = 16;
        tn = 16;
    } else if (no >= 256 && rows >= 64) {
        kname = "poly_a10_1pass_bf16_16x32_ksg8";
        tm = 16;
        tn = 32;
    } else {
        kname = "poly_a10_1pass_bf16_32x16_ksg8";
        tm = 32;
        tn = 16;
    }
}

void pick_f32rw_kernel(int64_t rows, int64_t no, const char*& kname, int& tm) noexcept {
    if (rows <= 64 || no <= 128) {
        kname = "poly_a10_1pass_f32rw_16x16_ksg8";
        tm = 16;
    } else {
        kname = "poly_a10_1pass_f32rw_32x16_ksg8";
        tm = 32;
    }
}

void pick_i8_single_kernel(int64_t m, int64_t n, int64_t k,
                           const char*& kname, int& tm, int& tn) noexcept {
    if (n <= 384 && m <= 256) {
        kname = "poly_a10_1pass_i8_32x16_ksg4";
        tm = 32;
        tn = 16;
    } else if (n >= 1536 && k >= 2048) {
        if (m <= 160) {
            kname = "poly_a10_1pass_i8_32x32_ksg4";
            tm = 32;
            tn = 32;
        } else if (m <= 320) {
            kname = "poly_a10_1pass_i8_64x32_ksg4";
            tm = 64;
            tn = 32;
        } else {
            kname = "poly_a10_1pass_i8_64x32_ksg2";
            tm = 64;
            tn = 32;
        }
    } else if (m <= 256) {
        kname = "poly_a10_1pass_i8_32x32_ksg4";
        tm = 32;
        tn = 32;
    } else {
        kname = "poly_a10_1pass_i8_64x32_ksg4";
        tm = 64;
        tn = 32;
    }
}

void pick_i8_pair_kernel(int64_t m, const char*& kname, int& tm, int& tn) noexcept {
    if (m <= 256) {
        kname = "poly_a10_1pass_i8_32x32_ksg4";
        tm = 32;
        tn = 32;
    } else {
        kname = "poly_a10_1pass_i8_64x32_ksg4";
        tm = 64;
        tn = 32;
    }
}

}  // namespace

namespace metal_detail {

const std::string& dense_a10_1pass_source() {
    static const std::string src = read_source(STRATA_POLY_DENSE_A10_1PASS_SOURCE);
    return src;
}

bool a10_1pass_fuse_flag_on() noexcept {
    return a10_1pass_fuse_flag_on_impl();
}

bool a10_1pass_fuse_pipelines_probed() noexcept {
    return g_1pass_pipelines_probed.load(std::memory_order_acquire);
}

void a10_1pass_q8k8_raw(const void* w, const void* x_h, float* y,
                        int64_t ni, int64_t no, int64_t rows, void* stream) {
    A10OnePassQ8K8Args a{};
    a.w = w;
    a.x_h = x_h;
    a.y = y;
    a.row_bytes = uint64_t(ni / 256) * 272ULL;
    a.m = int32_t(rows);
    a.n = int32_t(no);
    a.k = int32_t(ni);

    const void* ptrs[3] = {w, x_h, y};
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
    };
    const size_t wb = size_t(no) * size_t(a.row_bytes);
    const size_t xb = size_t(rows) * size_t(ni) * 2ULL;
    const size_t yb = size_t(rows) * size_t(no) * sizeof(float);
    const size_t sizes[3] = {wb, xb, yb};

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemmPrefill,
                                      uint64_t(wb) + uint64_t(xb) + uint64_t(yb),
                                      2ULL * uint64_t(rows) * uint64_t(no) * uint64_t(ni));
    }
    const uint32_t gx = uint32_t((uint64_t(no) + 15ULL) / 16ULL);
    const uint32_t gy = uint32_t((uint64_t(rows) + 15ULL) / 16ULL);
    dispatch(kLibName, dense_a10_1pass_source(), "poly_a10_1pass_q8k8_16x16_ksg8", a, stream,
             {gx, gy, 1u}, 256u, {ptrs, 3u, true, nullptr, modes, sizes},
             /*threadgroup_bytes=*/0u, /*fast_math=*/true);
}

void a10_1pass_bf16_raw(const char* kname, int tm, int tn,
                        const void* w_bf16, const void* x_h, float* y,
                        int64_t ni, int64_t no, int64_t rows, void* stream) {
    A10OnePassSmallNArgs a{};
    a.x_h = x_h;
    a.w = w_bf16;
    a.y = y;
    a.m = int32_t(rows);
    a.n = int32_t(no);
    a.k = int32_t(ni);

    const void* ptrs[3] = {x_h, w_bf16, y};
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
    };
    const size_t xb = size_t(rows) * size_t(ni) * 2ULL;
    const size_t wb = size_t(no) * size_t(ni) * 2ULL;
    const size_t yb = size_t(rows) * size_t(no) * sizeof(float);
    const size_t sizes[3] = {xb, wb, yb};

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemmPrefill,
                                      uint64_t(xb) + uint64_t(wb) + uint64_t(yb),
                                      2ULL * uint64_t(rows) * uint64_t(no) * uint64_t(ni));
    }
    const uint32_t gx = uint32_t((uint64_t(no) + uint64_t(tn) - 1ULL) / uint64_t(tn));
    const uint32_t gy = uint32_t((uint64_t(rows) + uint64_t(tm) - 1ULL) / uint64_t(tm));
    dispatch(kLibName, dense_a10_1pass_source(), kname, a, stream,
             {gx, gy, 1u}, 256u, {ptrs, 3u, true, nullptr, modes, sizes},
             /*threadgroup_bytes=*/0u, /*fast_math=*/true);
}

void a10_1pass_f32rw_raw(const char* kname, int tm,
                         const void* w_f32, const void* x_h, float* y,
                         int64_t ni, int64_t no, int64_t rows, void* stream) {
    A10OnePassSmallNArgs a{};
    a.x_h = x_h;
    a.w = w_f32;
    a.y = y;
    a.m = int32_t(rows);
    a.n = int32_t(no);
    a.k = int32_t(ni);

    const void* ptrs[3] = {x_h, w_f32, y};
    const gpu::metal::Access modes[3] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W
    };
    const size_t xb = size_t(rows) * size_t(ni) * 2ULL;
    const size_t wb = size_t(no) * size_t(ni) * 4ULL;
    const size_t yb = size_t(rows) * size_t(no) * sizeof(float);
    const size_t sizes[3] = {xb, wb, yb};

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemmPrefill,
                                      uint64_t(xb) + uint64_t(wb) + uint64_t(yb),
                                      2ULL * uint64_t(rows) * uint64_t(no) * uint64_t(ni));
    }
    const uint32_t gx = uint32_t((uint64_t(no) + 15ULL) / 16ULL);
    const uint32_t gy = uint32_t((uint64_t(rows) + uint64_t(tm) - 1ULL) / uint64_t(tm));
    dispatch(kLibName, dense_a10_1pass_source(), kname, a, stream,
             {gx, gy, 1u}, 256u, {ptrs, 3u, true, nullptr, modes, sizes},
             /*threadgroup_bytes=*/0u, /*fast_math=*/true);
}

void a10_1pass_i8_raw(const char* kname, int tm, int tn,
                      const void* x_i8, const void* xs,
                      const void* w1_i8, const void* ws1,
                      const void* w2_i8, const void* ws2,
                      float* y1, float* y2,
                      int64_t m, int64_t n1, int64_t n2, int64_t k, void* stream) {
    const bool paired = (w2_i8 != nullptr && ws2 != nullptr && y2 != nullptr && n2 > 0);
    A10OnePassI8Args a{};
    a.x = x_i8;
    a.xs = xs;
    a.w[0] = w1_i8;
    a.ws[0] = ws1;
    a.y[0] = y1;
    a.no[0] = uint32_t(n1);
    const uint32_t t0 = uint32_t((uint64_t(n1) + uint64_t(tn) - 1ULL) / uint64_t(tn));
    a.tile_off[0] = 0u;
    a.tile_off[1] = t0;
    uint32_t total_tiles = t0;
    if (paired) {
        a.w[1] = w2_i8;
        a.ws[1] = ws2;
        a.y[1] = y2;
        a.no[1] = uint32_t(n2);
        const uint32_t t1 = uint32_t((uint64_t(n2) + uint64_t(tn) - 1ULL) / uint64_t(tn));
        total_tiles += t1;
        a.tile_off[2] = total_tiles;
        a.n_mats = 2;
    } else {
        a.tile_off[2] = t0;
        a.n_mats = 1;
    }
    a.m = int32_t(m);
    a.k = int32_t(k);

    const void* ptrs[8]{};
    gpu::metal::Access modes[8]{};
    size_t sizes[8]{};
    size_t nres = 0;

    const size_t xb = size_t(m) * size_t(k);
    const size_t xsb = size_t(m) * sizeof(float);
    const size_t w1b = size_t(n1) * size_t(k);
    const size_t ws1b = size_t(n1) * sizeof(float);
    const size_t y1b = size_t(m) * size_t(n1) * sizeof(float);

    ptrs[nres] = x_i8; modes[nres] = gpu::metal::Access::R; sizes[nres++] = xb;
    ptrs[nres] = xs;   modes[nres] = gpu::metal::Access::R; sizes[nres++] = xsb;
    ptrs[nres] = w1_i8; modes[nres] = gpu::metal::Access::R; sizes[nres++] = w1b;
    ptrs[nres] = ws1;  modes[nres] = gpu::metal::Access::R; sizes[nres++] = ws1b;
    ptrs[nres] = y1;   modes[nres] = gpu::metal::Access::W; sizes[nres++] = y1b;

    uint64_t tot_bytes = uint64_t(xb) + uint64_t(xsb) + uint64_t(w1b) + uint64_t(ws1b) + uint64_t(y1b);
    uint64_t tot_n = uint64_t(n1);
    if (paired) {
        const size_t w2b = size_t(n2) * size_t(k);
        const size_t ws2b = size_t(n2) * sizeof(float);
        const size_t y2b = size_t(m) * size_t(n2) * sizeof(float);
        ptrs[nres] = w2_i8; modes[nres] = gpu::metal::Access::R; sizes[nres++] = w2b;
        ptrs[nres] = ws2;  modes[nres] = gpu::metal::Access::R; sizes[nres++] = ws2b;
        ptrs[nres] = y2;   modes[nres] = gpu::metal::Access::W; sizes[nres++] = y2b;
        tot_bytes += uint64_t(w2b) + uint64_t(ws2b) + uint64_t(y2b);
        tot_n += uint64_t(n2);
    }

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemmPrefill,
                                      tot_bytes,
                                      2ULL * uint64_t(m) * tot_n * uint64_t(k));
    }
    const uint32_t gy = uint32_t((uint64_t(m) + uint64_t(tm) - 1ULL) / uint64_t(tm));
    dispatch(kLibName, dense_a10_1pass_source(), kname, a, stream,
             {total_tiles, gy, 1u}, 128u, {ptrs, nres, true, nullptr, modes, sizes},
             /*threadgroup_bytes=*/0u, /*fast_math=*/true);
}

}  // namespace metal_detail

bool metal_a10_1pass_fuse_enabled() noexcept {
    if (!a10_1pass_fuse_flag_on_impl()) return false;
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::hw_topo().is_apple10) return false;
    if (metal_detail::metal_force_m3_enabled()) return false;
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    return a10_1pass_fuse_ready();
}

void metal_a10_1pass_fuse_set_override(int v) noexcept {
    g_override_a10_1pass_fuse.store(v, std::memory_order_relaxed);
}

void warm_dense_a10_1pass_pipelines() {
    (void) metal_a10_1pass_fuse_enabled();
}

bool metal_a10_1pass_q8k8_fits(int type, const void* w, int64_t ni, int64_t no, int64_t rows) noexcept {
    if (!metal_a10_1pass_fuse_enabled()) return false;
    if (type != 8 || !w || (reinterpret_cast<uintptr_t>(w) & 15ULL) != 0ULL) return false;
    if (no <= 0 || no > 128 || ni < 1024 || (ni % 256) != 0) return false;
    if (rows < 32 || rows > 512) return false;
    if (!metal_planar_pack_registry_active()) return false;
    return metal_planar_pack_query_entry(w) == PlanarPackFormat::Q8_0_K8;
}

bool metal_a10_1pass_q8k8_mul_f16(const void* w, const void* x_h, float* y,
                                  int64_t ni, int64_t no, int64_t rows, void* stream) {
    if (!x_h || !y) return false;
    if ((reinterpret_cast<uintptr_t>(x_h) & 1ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(y) & 3ULL) != 0ULL) {
        return false;
    }
    if (!metal_a10_1pass_q8k8_fits(8, w, ni, no, rows)) return false;
    metal_detail::a10_1pass_q8k8_raw(w, x_h, y, ni, no, rows, stream);
    return true;
}

bool metal_a10_1pass_bf16_fits(int64_t ni, int64_t no, int64_t rows) noexcept {
    if (!metal_a10_1pass_fuse_enabled()) return false;
    if (no <= 0 || no > 512 || ni < 1024 || (ni % 256) != 0) return false;
    if (rows < 32 || rows > 512) return false;
    return true;
}

bool metal_a10_1pass_bf16_mul_f16(const void* w_bf16, const void* x_h, float* y,
                                  int64_t ni, int64_t no, int64_t rows, void* stream) {
    if (!w_bf16 || !x_h || !y) return false;
    if (((reinterpret_cast<uintptr_t>(w_bf16) | reinterpret_cast<uintptr_t>(x_h)) & 1ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(y) & 3ULL) != 0ULL) {
        return false;
    }
    if (!metal_a10_1pass_bf16_fits(ni, no, rows)) return false;
    const char* kname = nullptr;
    int tm = 16, tn = 16;
    pick_bf16_kernel(rows, no, kname, tm, tn);
    metal_detail::a10_1pass_bf16_raw(kname, tm, tn, w_bf16, x_h, y, ni, no, rows, stream);
    return true;
}

bool metal_a10_1pass_f32rw_fits(const void* w_f32, int64_t ni, int64_t no, int64_t rows) noexcept {
    if (!metal_a10_1pass_fuse_enabled()) return false;
    if (!w_f32 || (reinterpret_cast<uintptr_t>(w_f32) & 15ULL) != 0ULL) return false;
    if (no <= 0 || no > 512 || ni < 1024 || (ni % 256) != 0) return false;
    if (rows < 32 || rows > 512) return false;
    return true;
}

bool metal_a10_1pass_f32rw_mul_f16(const void* w_f32, const void* x_h, float* y,
                                   int64_t ni, int64_t no, int64_t rows, void* stream) {
    if (!x_h || !y) return false;
    if ((reinterpret_cast<uintptr_t>(x_h) & 1ULL) != 0ULL ||
        (reinterpret_cast<uintptr_t>(y) & 3ULL) != 0ULL) {
        return false;
    }
    if (!metal_a10_1pass_f32rw_fits(w_f32, ni, no, rows)) return false;
    const char* kname = nullptr;
    int tm = 16;
    pick_f32rw_kernel(rows, no, kname, tm);
    metal_detail::a10_1pass_f32rw_raw(kname, tm, w_f32, x_h, y, ni, no, rows, stream);
    return true;
}

bool metal_a10_1pass_i8_fits(int64_t m, int64_t n, int64_t k) noexcept {
    if (!metal_a10_1pass_fuse_enabled()) return false;
    if (m < 128 || m > 512) return false;
    if (n <= 0 || n > 2048 || (n % 4) != 0) return false;
    if (k < 512 || k > 131072 || (k % 256) != 0) return false;
    return true;
}

bool metal_a10_1pass_i8_mul(const void* x_i8, const void* xs, const void* w_i8, const void* ws,
                            float* y, int64_t m, int64_t n, int64_t k, void* stream) {
    if (!x_i8 || !xs || !w_i8 || !ws || !y) return false;
    if ((reinterpret_cast<uintptr_t>(xs) & 3ULL) != 0ULL) return false;
    if (((reinterpret_cast<uintptr_t>(ws) | reinterpret_cast<uintptr_t>(y)) & 15ULL) != 0ULL) return false;
    if (!metal_a10_1pass_i8_fits(m, n, k)) return false;
    const char* kname = nullptr;
    int tm = 32, tn = 32;
    pick_i8_single_kernel(m, n, k, kname, tm, tn);
    metal_detail::a10_1pass_i8_raw(kname, tm, tn, x_i8, xs, w_i8, ws, nullptr, nullptr, y, nullptr,
                                   m, n, 0, k, stream);
    return true;
}

bool metal_a10_1pass_i8_mul_pair(const void* x_i8, const void* xs,
                                 const void* w1_i8, const void* ws1,
                                 const void* w2_i8, const void* ws2,
                                 float* y1, float* y2,
                                 int64_t m, int64_t n1, int64_t n2, int64_t k, void* stream) {
    if (!x_i8 || !xs || !w1_i8 || !ws1 || !w2_i8 || !ws2 || !y1 || !y2) return false;
    if (n1 != n2) return false;
    if ((reinterpret_cast<uintptr_t>(xs) & 3ULL) != 0ULL) return false;
    if (((reinterpret_cast<uintptr_t>(ws1) | reinterpret_cast<uintptr_t>(ws2) |
          reinterpret_cast<uintptr_t>(y1) | reinterpret_cast<uintptr_t>(y2)) & 15ULL) != 0ULL) {
        return false;
    }
    if (!metal_a10_1pass_i8_fits(m, n1, k)) return false;
    const char* kname = nullptr;
    int tm = 32, tn = 32;
    pick_i8_pair_kernel(m, kname, tm, tn);
    metal_detail::a10_1pass_i8_raw(kname, tm, tn, x_i8, xs, w1_i8, ws1, w2_i8, ws2, y1, y2,
                                   m, n1, n2, k, stream);
    return true;
}

}  // namespace strata::poly
