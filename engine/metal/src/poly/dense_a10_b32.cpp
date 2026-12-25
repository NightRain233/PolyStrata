// metal/src/poly/dense_a10_b32.cpp - Opt-in Apple10 Metal 4 TM=32 (rows in [17, 64])
// TileQ8_0_K8 dense decode GEMM (sk=1, zero atomics, multi-matrix count = 1..8).
#include "dense_a10_b32.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"
#include "moe_mpp.hpp"
#include "quantized.hpp"
#include "repack.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_dense_a10_b32";
constexpr int kMinRows = 17;
constexpr int kMaxRows = 64;
constexpr size_t kXhCapBytes = size_t(kMaxRows) * 8192ULL * 2ULL;  // 1.0 MiB

std::atomic<int> g_override_dense_a10_b32{-1};
std::atomic<bool> g_b32_pipelines_probed{false};

bool dense_a10_b32_flag_on_impl() noexcept {
    const int ov = g_override_dense_a10_b32.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_B32");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().dense_a10_b32;
}

struct DenseA10B32ConvArgs {
    const float* x = nullptr;
    void* y = nullptr;
    int32_t ni = 0;
    int32_t rows = 0;
};
static_assert(sizeof(DenseA10B32ConvArgs) == 24);
static_assert(offsetof(DenseA10B32ConvArgs, x) == 0);
static_assert(offsetof(DenseA10B32ConvArgs, y) == 8);
static_assert(offsetof(DenseA10B32ConvArgs, ni) == 16);
static_assert(offsetof(DenseA10B32ConvArgs, rows) == 20);

struct DenseA10B32Args {
    const void* w[8]{};
    float* y[8]{};
    const void* x_h = nullptr;
    uint64_t row_bytes = 0;
    uint32_t no[8]{};
    uint32_t tile_off[9]{};
    int32_t ni = 0;
    int32_t rows = 0;
    int32_t count = 0;
};
static_assert(sizeof(DenseA10B32Args) == 224);
static_assert(sizeof(DenseA10B32Args) <= 512);
static_assert(offsetof(DenseA10B32Args, w) == 0);
static_assert(offsetof(DenseA10B32Args, y) == 64);
static_assert(offsetof(DenseA10B32Args, x_h) == 128);
static_assert(offsetof(DenseA10B32Args, row_bytes) == 136);
static_assert(offsetof(DenseA10B32Args, no) == 144);
static_assert(offsetof(DenseA10B32Args, tile_off) == 176);
static_assert(offsetof(DenseA10B32Args, ni) == 212);
static_assert(offsetof(DenseA10B32Args, rows) == 216);
static_assert(offsetof(DenseA10B32Args, count) == 220);

// Process-lifetime 1.0 MiB FP16 activation scratch. Never allocates during Metal ICB graph capture;
// stays 0 bytes when STRATA_METAL_DENSE_A10_B32 is OFF or on non-Apple10 hardware.
struct DenseA10B32Scratch {
    std::mutex mu;
    std::atomic<void*> xh{nullptr};
    std::atomic<size_t> alloc_bytes{0};
    bool failed = false;

    ~DenseA10B32Scratch() {
        void* p = xh.load(std::memory_order_relaxed);
        if (p) {
            gpu::device_synchronize();
            gpu::free_device(p);
        }
    }

    bool ensure(void* stream) {
        if (xh.load(std::memory_order_acquire) != nullptr) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (xh.load(std::memory_order_relaxed) != nullptr) return true;
        if (failed) return false;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kXhCapBytes) != gpu::kSuccess || !p) {
            failed = true;
            return false;
        }
        alloc_bytes.store(kXhCapBytes, std::memory_order_relaxed);
        xh.store(p, std::memory_order_release);
        return true;
    }
};

DenseA10B32Scratch& b32_scratch() {
    static DenseA10B32Scratch sc;
    return sc;
}

bool b32_ready() noexcept {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    if (!metal_detail::coop_k4()) {
        return false;
    }
    static const bool ok = [] {
        g_b32_pipelines_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const auto& src = metal_detail::dense_a10_b32_source();
            auto* p0 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b32_f32_to_half", err, /*fast_math=*/false);
            auto* p1 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b32_pipe_q8_k8_16_k8", err, /*fast_math=*/true);
            auto* p2 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b32_q8_k8_32_k4", err, /*fast_math=*/true);
            return p0 != nullptr && p1 != nullptr && p2 != nullptr &&
                   gpu::metal::max_threads(p0) >= 256u &&
                   gpu::metal::max_threads(p1) >= 256u &&
                   gpu::metal::max_threads(p2) >= 128u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

}  // namespace

namespace metal_detail {

const std::string& dense_a10_b32_source() {
    static const std::string src = read_source(STRATA_POLY_DENSE_A10_B32_SOURCE);
    return src;
}

size_t dense_a10_b32_scratch_allocated_bytes() noexcept {
    return b32_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

bool dense_a10_b32_flag_on() noexcept {
    return dense_a10_b32_flag_on_impl();
}

bool dense_a10_b32_pipelines_probed() noexcept {
    return g_b32_pipelines_probed.load(std::memory_order_acquire);
}

}  // namespace metal_detail

bool metal_dense_a10_b32_enabled() noexcept {
    if (!dense_a10_b32_flag_on_impl()) return false;
    if (!gpu::metal::optimize()) return false;
    return b32_ready();
}

void metal_dense_a10_b32_set_override(int v) noexcept {
    g_override_dense_a10_b32.store(v, std::memory_order_relaxed);
}

void warm_dense_a10_b32_pipelines() {
    if (!metal_dense_a10_b32_enabled()) return;
    (void) b32_scratch().ensure(nullptr);
}

bool metal_dense_a10_b32_many_fits(int type, const void* const* ws, int ni, const int* n_outs,
                                   int count, int rows) noexcept {
    if (!metal_dense_a10_b32_enabled()) return false;
    if (type != 8 || rows < kMinRows || rows > kMaxRows) return false;
    if (ni < 512 || (ni % 256) != 0) return false;
    if (size_t(rows) * size_t(ni) * 2ULL > kXhCapBytes) return false;
    if (!ws || !n_outs || count < 1 || count > 8) return false;
    if (!metal_planar_pack_registry_active()) return false;
    for (int j = 0; j < count; ++j) {
        if (!ws[j] || (reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) return false;
        if (n_outs[j] < 32) return false;
        if (metal_planar_pack_query(ws[j]) != PlanarPackFormat::Q8_0_K8) return false;
        if (metal_planar_q8_is_registered(ws[j])) return false;
    }
    return true;
}

bool metal_dense_a10_b32_fits(int type, const void* w, int ni, int no, int rows) noexcept {
    return metal_dense_a10_b32_many_fits(type, &w, ni, &no, 1, rows);
}

void* metal_dense_a10_b32_to_half(const float* x, int ni, int rows, void* stream) {
    if (!metal_dense_a10_b32_enabled()) return nullptr;
    if (!x || (reinterpret_cast<uintptr_t>(x) & 3ULL) != 0ULL) return nullptr;
    if (ni <= 0 || (ni & 3) != 0 || rows <= 0 || rows > kMaxRows) return nullptr;
    const size_t dst_bytes = size_t(rows) * size_t(ni) * 2ULL;
    if (dst_bytes > kXhCapBytes) return nullptr;

    auto& sc = b32_scratch();
    if (!sc.ensure(stream)) return nullptr;
    void* dst = sc.xh.load(std::memory_order_acquire);
    if (!dst) return nullptr;

    DenseA10B32ConvArgs a{};
    a.x = x;
    a.y = dst;
    a.ni = ni;
    a.rows = rows;

    const size_t src_bytes = size_t(rows) * size_t(ni) * sizeof(float);
    const void* ptrs[2] = {x, dst};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {src_bytes, dst_bytes};
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::NormElem, src_bytes + dst_bytes, 0ULL);
    }
    const uint32_t gx = uint32_t(((uint32_t(ni) >> 2u) + 255u) / 256u);
    metal_detail::dispatch(kLibName, metal_detail::dense_a10_b32_source(),
                           "poly_a10_b32_f32_to_half", a, stream,
                           {gx, uint32_t(rows), 1u}, 256u,
                           {ptrs, 2u, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0u, /*fast_math=*/false);
    return dst;
}

bool metal_dense_a10_b32_mul_many_f16(int type, const void* const* ws, const void* x_h,
                                      float* const* ys, const int* n_outs, int count,
                                      int ni, int rows, void* stream) {
    if (!x_h || (reinterpret_cast<uintptr_t>(x_h) & 1ULL) != 0ULL || !ys) return false;
    if (!metal_dense_a10_b32_many_fits(type, ws, ni, n_outs, count, rows)) return false;

    uint64_t sum_no = 0;
    for (int j = 0; j < count; ++j) {
        if (!ys[j] || (reinterpret_cast<uintptr_t>(ys[j]) & 3ULL) != 0ULL) return false;
        sum_no += uint64_t(n_outs[j]);
    }

    const bool use_32k4 = (sum_no >= 4096ULL);
    const uint32_t tn = use_32k4 ? 32u : 16u;
    const uint32_t threads = use_32k4 ? 128u : 256u;
    const char* kname = use_32k4 ? "poly_a10_b32_q8_k8_32_k4" : "poly_a10_b32_pipe_q8_k8_16_k8";

    DenseA10B32Args a{};
    a.x_h = x_h;
    a.row_bytes = uint64_t(ni / 256) * 272ULL;
    a.ni = ni;
    a.rows = rows;
    a.count = count;

    const void* ptrs[17]{};
    gpu::metal::Access modes[17]{};
    size_t sizes[17]{};
    size_t nres = 0;
    ptrs[nres] = x_h;
    modes[nres] = gpu::metal::Access::R;
    sizes[nres++] = size_t(rows) * size_t(ni) * 2ULL;

    uint32_t tiles = 0;
    uint64_t tot_wb = 0;
    for (int j = 0; j < count; ++j) {
        a.w[j] = ws[j];
        a.y[j] = ys[j];
        a.no[j] = uint32_t(n_outs[j]);
        a.tile_off[j] = tiles;
        tiles += uint32_t((uint32_t(n_outs[j]) + tn - 1u) / tn);
        const size_t wb = size_t(n_outs[j]) * size_t(a.row_bytes);
        const size_t yb = size_t(rows) * size_t(n_outs[j]) * sizeof(float);
        ptrs[nres] = ws[j];
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = wb;
        ptrs[nres] = ys[j];
        modes[nres] = gpu::metal::Access::W;
        sizes[nres++] = yb;
        tot_wb += wb;
    }
    a.tile_off[count] = tiles;
    if (tiles == 0u) return false;

    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                                    tot_wb,
                                    2ULL * uint64_t(rows) * sum_no * uint64_t(ni));
    }
    const uint32_t gz = uint32_t((rows + 31) / 32);
    metal_detail::dispatch(kLibName, metal_detail::dense_a10_b32_source(), kname, a, stream,
                           {tiles, 1u, gz}, threads,
                           {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0u, /*fast_math=*/true);
    return true;
}

bool metal_dense_a10_b32_mul_f16(int type, const void* w, const void* x_h, float* y,
                                 int ni, int no, int rows, void* stream) {
    const void* ws[1] = {w};
    float* ys[1] = {y};
    const int n_outs[1] = {no};
    return metal_dense_a10_b32_mul_many_f16(type, ws, x_h, ys, n_outs, 1, ni, rows, stream);
}

}  // namespace strata::poly
