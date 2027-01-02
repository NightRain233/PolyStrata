// metal/src/poly/dense_a10_b64.cpp - Opt-in Apple10 Metal 4 pure-lossless FP16
// (rows in [17, 256]) TileQ8_0_K8 dense decode GEMM (register-direct rw, sk=1,
// zero atomics, multi-matrix count = 1..8).
#include "dense_a10_b64.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "midbatch_a10.hpp"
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

constexpr const char* kLibName = "poly_dense_a10_b64";
constexpr int kMinRows = 17;
constexpr int kMaxRows = 256;
constexpr uint64_t kMaxHalfElems = 1048576ULL;          // e.g. R=256 x ni=4096
constexpr size_t kXhCapBytes = size_t(kMaxHalfElems * 2ULL);  // 2.0 MiB (2,097,152 B)

std::atomic<int> g_override_dense_a10_b64{-1};
std::atomic<bool> g_b64_pipelines_probed{false};
std::atomic<int> g_b64_q6k_ready_state{0};  // 0=unprobed, 1=ready, -1=failed
std::mutex g_b64_q6k_mu;

bool dense_a10_b64_flag_on_impl() noexcept {
    const int ov = g_override_dense_a10_b64.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_B64");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().dense_a10_b64;
}

struct DenseA10B64ConvArgs {
    const float* x = nullptr;
    void* y = nullptr;
    int32_t ni = 0;
    int32_t rows = 0;
};
static_assert(sizeof(DenseA10B64ConvArgs) == 24);
static_assert(offsetof(DenseA10B64ConvArgs, x) == 0);
static_assert(offsetof(DenseA10B64ConvArgs, y) == 8);
static_assert(offsetof(DenseA10B64ConvArgs, ni) == 16);
static_assert(offsetof(DenseA10B64ConvArgs, rows) == 20);

struct DenseA10B64Args {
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
static_assert(sizeof(DenseA10B64Args) == 224);
static_assert(sizeof(DenseA10B64Args) <= 512);
static_assert(offsetof(DenseA10B64Args, w) == 0);
static_assert(offsetof(DenseA10B64Args, y) == 64);
static_assert(offsetof(DenseA10B64Args, x_h) == 128);
static_assert(offsetof(DenseA10B64Args, row_bytes) == 136);
static_assert(offsetof(DenseA10B64Args, no) == 144);
static_assert(offsetof(DenseA10B64Args, tile_off) == 176);
static_assert(offsetof(DenseA10B64Args, ni) == 212);
static_assert(offsetof(DenseA10B64Args, rows) == 216);
static_assert(offsetof(DenseA10B64Args, count) == 220);

// Process-lifetime 2.0 MiB FP16 activation scratch. Never allocates during Metal ICB graph capture;
// stays 0 bytes when STRATA_METAL_DENSE_A10_B64 is OFF or on ineligible hardware.
struct DenseA10B64Scratch {
    std::mutex mu;
    std::atomic<void*> xh{nullptr};
    std::atomic<size_t> alloc_bytes{0};
    bool failed = false;

    ~DenseA10B64Scratch() {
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

DenseA10B64Scratch& b64_scratch() {
    static DenseA10B64Scratch sc;
    return sc;
}

bool dense_a10_b64_ready() noexcept {
    if (!metal_detail::hw_topo().is_apple10 ||
        metal_detail::metal_force_m3_enabled() ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    static const bool ok = [] {
        g_b64_pipelines_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const auto& src = metal_detail::dense_a10_b64_source();
            auto* p_conv = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b64_f32_to_half", err, /*fast_math=*/false);
            auto* p_2x32 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b64_2x32_k8", err, /*fast_math=*/true);
            auto* p_sg1 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b64_1x64_k64_sg1", err, /*fast_math=*/true);
            auto* p_64_32_sg1 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b64_64_or_32_k64_sg1", err, /*fast_math=*/true);
            auto* p_k8 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b64_1x64_k8", err, /*fast_math=*/true);
            auto* p_1x32_sg4 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b64_1x32_k64_sg4", err, /*fast_math=*/true);
            auto* p_sg4 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b64_1x64_k64_sg4", err, /*fast_math=*/true);
            auto* p_k2 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_b64_1x64_k2", err, /*fast_math=*/true);
            return p_conv != nullptr && p_2x32 != nullptr && p_sg1 != nullptr &&
                   p_64_32_sg1 != nullptr && p_k8 != nullptr && p_1x32_sg4 != nullptr &&
                   p_sg4 != nullptr && p_k2 != nullptr &&
                   gpu::metal::max_threads(p_conv) >= 256u &&
                   gpu::metal::max_threads(p_2x32) >= 256u &&
                   gpu::metal::max_threads(p_sg1) >= 32u &&
                   gpu::metal::max_threads(p_64_32_sg1) >= 32u &&
                   gpu::metal::max_threads(p_k8) >= 256u &&
                   gpu::metal::max_threads(p_1x32_sg4) >= 128u &&
                   gpu::metal::max_threads(p_sg4) >= 128u &&
                   gpu::metal::max_threads(p_k2) >= 64u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool dense_a10_b64_q6k_ready(void* stream) noexcept {
    const int st = g_b64_q6k_ready_state.load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    if (!metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo()) ||
        metal_detail::metal_force_m3_enabled() ||
        metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    if (stream && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        return false;
    }
    std::lock_guard<std::mutex> lk(g_b64_q6k_mu);
    const int st2 = g_b64_q6k_ready_state.load(std::memory_order_relaxed);
    if (st2 != 0) return st2 > 0;
    if (stream && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        return false;
    }
    bool ok = false;
    try {
        std::string err;
        const auto& src = metal_detail::dense_a10_b64_source();
        auto* p_2x32 = metal_detail::pipeline(
            kLibName, src.c_str(), "poly_a10_b64_2x32_k8_q6_K", err, /*fast_math=*/true);
        auto* p_sg1 = metal_detail::pipeline(
            kLibName, src.c_str(), "poly_a10_b64_1x64_k64_sg1_q6_K", err, /*fast_math=*/true);
        auto* p_64_32 = metal_detail::pipeline(
            kLibName, src.c_str(), "poly_a10_b64_64_or_32_k64_sg1_q6_K", err, /*fast_math=*/true);
        auto* p_k8 = metal_detail::pipeline(
            kLibName, src.c_str(), "poly_a10_b64_1x64_k8_q6_K", err, /*fast_math=*/true);
        auto* p_1x32 = metal_detail::pipeline(
            kLibName, src.c_str(), "poly_a10_b64_1x32_k64_sg4_q6_K", err, /*fast_math=*/true);
        auto* p_sg4 = metal_detail::pipeline(
            kLibName, src.c_str(), "poly_a10_b64_1x64_k64_sg4_q6_K", err, /*fast_math=*/true);
        auto* p_k2 = metal_detail::pipeline(
            kLibName, src.c_str(), "poly_a10_b64_1x64_k2_q6_K", err, /*fast_math=*/true);
        ok = p_2x32 != nullptr && p_sg1 != nullptr && p_64_32 != nullptr &&
             p_k8 != nullptr && p_1x32 != nullptr && p_sg4 != nullptr && p_k2 != nullptr &&
             gpu::metal::max_threads(p_2x32) >= 256u &&
             gpu::metal::max_threads(p_sg1) >= 32u &&
             gpu::metal::max_threads(p_64_32) >= 32u &&
             gpu::metal::max_threads(p_k8) >= 256u &&
             gpu::metal::max_threads(p_1x32) >= 128u &&
             gpu::metal::max_threads(p_sg4) >= 128u &&
             gpu::metal::max_threads(p_k2) >= 64u;
    } catch (...) {
        ok = false;
    }
    g_b64_q6k_ready_state.store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

const char* dense_a10_b64_pick_q6k_kernel(int rows, uint64_t sum_no,
                                          uint32_t* threads_out,
                                          uint32_t* tile_m_out) noexcept {
    const char* kname = nullptr;
    uint32_t threads = 0u;
    uint32_t tile_m = 64u;
    if (rows <= 32) {
        kname = "poly_a10_b64_2x32_k8_q6_K";
        threads = 256u;
    } else if (rows <= 64) {
        if (sum_no > 2048ULL) {
            kname = "poly_a10_b64_1x64_k64_sg1_q6_K";
            threads = 32u;
        } else {
            kname = "poly_a10_b64_1x64_k8_q6_K";
            threads = 256u;
        }
    } else if (rows <= 96) {
        if (sum_no > 2048ULL) {
            kname = "poly_a10_b64_64_or_32_k64_sg1_q6_K";
            threads = 32u;
        } else {
            kname = "poly_a10_b64_1x32_k64_sg4_q6_K";
            threads = 128u;
            tile_m = 32u;
        }
    } else if (sum_no > 2048ULL) {
        kname = "poly_a10_b64_1x64_k64_sg1_q6_K";
        threads = 32u;
    } else if (rows <= 128) {
        kname = "poly_a10_b64_1x64_k64_sg4_q6_K";
        threads = 128u;
    } else {
        kname = "poly_a10_b64_1x64_k2_q6_K";
        threads = 64u;
    }
    if (threads_out) *threads_out = threads;
    if (tile_m_out) *tile_m_out = tile_m;
    return kname;
}

}  // namespace

namespace metal_detail {

const std::string& dense_a10_b64_source() {
    static const std::string src = read_source(STRATA_POLY_DENSE_A10_B64_SOURCE);
    return src;
}

size_t dense_a10_b64_scratch_allocated_bytes() noexcept {
    return b64_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

bool dense_a10_b64_flag_on() noexcept {
    return dense_a10_b64_flag_on_impl();
}

bool dense_a10_b64_pipelines_probed() noexcept {
    return g_b64_pipelines_probed.load(std::memory_order_acquire);
}

const char* dense_a10_b64_pick_kernel(int rows, uint64_t sum_no,
                                      uint32_t* threads_out,
                                      uint32_t* tile_m_out) noexcept {
    const char* kname = nullptr;
    uint32_t threads = 0u;
    uint32_t tile_m = 64u;
    if (rows <= 32) {
        kname = "poly_a10_b64_2x32_k8";
        threads = 256u;
    } else if (rows <= 64) {
        if (sum_no > 2048ULL) {
            kname = "poly_a10_b64_1x64_k64_sg1";
            threads = 32u;
        } else {
            kname = "poly_a10_b64_1x64_k8";
            threads = 256u;
        }
    } else if (rows <= 96) {
        if (sum_no > 2048ULL) {
            kname = "poly_a10_b64_64_or_32_k64_sg1";
            threads = 32u;
        } else {
            kname = "poly_a10_b64_1x32_k64_sg4";
            threads = 128u;
            tile_m = 32u;
        }
    } else if (sum_no > 2048ULL) {
        kname = "poly_a10_b64_1x64_k64_sg1";
        threads = 32u;
    } else if (rows <= 128) {
        kname = "poly_a10_b64_1x64_k64_sg4";
        threads = 128u;
    } else {
        kname = "poly_a10_b64_1x64_k2";
        threads = 64u;
    }
    if (threads_out) *threads_out = threads;
    if (tile_m_out) *tile_m_out = tile_m;
    return kname;
}

}  // namespace metal_detail

bool metal_dense_a10_b64_enabled() noexcept {
    if (!dense_a10_b64_flag_on_impl()) return false;
    if (!gpu::metal::optimize()) return false;
    if (!metal_detail::hw_topo().is_apple10) return false;
    if (metal_detail::metal_force_m3_enabled()) return false;
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    return dense_a10_b64_ready();
}

void metal_dense_a10_b64_set_override(int v) noexcept {
    g_override_dense_a10_b64.store(v, std::memory_order_relaxed);
}

void warm_dense_a10_b64_pipelines() {
    if (!metal_dense_a10_b64_enabled()) return;
    (void) b64_scratch().ensure(nullptr);
    if (metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
        (void) dense_a10_b64_q6k_ready(nullptr);
    }
    if (metal_midbatch_a10_enabled()) {
        std::string err;
        metal_detail::warm_midbatch_a10_dense_r48_pipelines(err);
    }
}

bool metal_dense_a10_b64_many_fits(int type, const void* const* ws, int ni, const int* n_outs,
                                   int count, int rows) noexcept {
    if (!metal_dense_a10_b64_enabled()) return false;
    if (rows < kMinRows || rows > kMaxRows) return false;
    if (ni < 256 || (ni % 256) != 0) return false;
    if (uint64_t(rows) * uint64_t(ni) > kMaxHalfElems) return false;
    if (!ws || !n_outs || count < 1 || count > 8) return false;
    if (type == 8) {
        if (!metal_planar_pack_registry_active()) return false;
        for (int j = 0; j < count; ++j) {
            if (!ws[j] || (reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) return false;
            if (n_outs[j] <= 0) return false;
            if (metal_planar_pack_query_entry(ws[j]) != PlanarPackFormat::Q8_0_K8) return false;
        }
        return true;
    }
    if (type == 14) {
        // Strict zero-extrapolation: raw Q6_K b64 path is verified only on apple10-ultra-96g+.
        if (!metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) return false;
        if (g_b64_q6k_ready_state.load(std::memory_order_acquire) < 0) return false;
        const bool reg_active = metal_planar_pack_registry_active();
        for (int j = 0; j < count; ++j) {
            if (!ws[j] || (reinterpret_cast<uintptr_t>(ws[j]) & 1ULL) != 0ULL) return false;
            if (n_outs[j] <= 0) return false;
            if (reg_active && metal_planar_pack_query_entry(ws[j]) != PlanarPackFormat::None) return false;
        }
        return true;
    }
    return false;
}

bool metal_dense_a10_b64_fits(int type, const void* w, int ni, int no, int rows) noexcept {
    return metal_dense_a10_b64_many_fits(type, &w, ni, &no, 1, rows);
}

void* metal_dense_a10_b64_to_half(const float* x, int ni, int rows, void* stream) {
    if (!metal_dense_a10_b64_enabled()) return nullptr;
    if (!x || (reinterpret_cast<uintptr_t>(x) & 3ULL) != 0ULL) return nullptr;
    if (ni <= 0 || (ni & 3) != 0 || rows <= 0 || rows > kMaxRows) return nullptr;
    if (uint64_t(rows) * uint64_t(ni) > kMaxHalfElems) return nullptr;

    auto& sc = b64_scratch();
    if (!sc.ensure(stream)) return nullptr;
    void* dst = sc.xh.load(std::memory_order_acquire);
    if (!dst) return nullptr;

    DenseA10B64ConvArgs a{};
    a.x = x;
    a.y = dst;
    a.ni = ni;
    a.rows = rows;

    const size_t src_bytes = size_t(rows) * size_t(ni) * sizeof(float);
    const size_t dst_bytes = size_t(rows) * size_t(ni) * 2ULL;
    const void* ptrs[2] = {x, dst};
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {src_bytes, dst_bytes};
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::NormElem, src_bytes + dst_bytes, 0ULL);
    }
    const uint32_t gx = uint32_t(((uint32_t(ni) >> 2u) + 255u) / 256u);
    metal_detail::dispatch(kLibName, metal_detail::dense_a10_b64_source(),
                           "poly_a10_b64_f32_to_half", a, stream,
                           {gx, uint32_t(rows), 1u}, 256u,
                           {ptrs, 2u, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0u, /*fast_math=*/false);
    return dst;
}

bool metal_dense_a10_b64_mul_many_f16(int type, const void* const* ws, const void* x_h,
                                      float* const* ys, const int* n_outs, int count,
                                      int ni, int rows, void* stream) {
    if (!x_h || (reinterpret_cast<uintptr_t>(x_h) & 1ULL) != 0ULL || !ys) return false;
    if (!metal_dense_a10_b64_many_fits(type, ws, ni, n_outs, count, rows)) return false;

    if (type == 14 && !dense_a10_b64_q6k_ready(stream)) return false;

    uint64_t sum_no = 0;
    for (int j = 0; j < count; ++j) {
        if (!ys[j] || (reinterpret_cast<uintptr_t>(ys[j]) & 3ULL) != 0ULL) return false;
        sum_no += uint64_t(n_outs[j]);
    }

    const bool use_r48 = (type == 8 && rows >= 33 && rows <= 48 &&
                          metal_midbatch_a10_enabled() &&
                          metal_detail::midbatch_a10_dense_r48_ready());
    const char* lib_name = kLibName;
    const std::string* lib_src = &metal_detail::dense_a10_b64_source();
    uint32_t threads = 0u;
    uint32_t tile_m = 64u;
    const char* kname = nullptr;
    if (type == 14) {
        kname = dense_a10_b64_pick_q6k_kernel(rows, sum_no, &threads, &tile_m);
    } else if (use_r48) {
        lib_name = metal_detail::kMidbatchDenseR48LibName;
        lib_src = &metal_detail::midbatch_a10_dense_r48_source();
        kname = (sum_no > 2048ULL) ? "poly_a10_b64_1x48_k64_sg1" : "poly_a10_b64_1x48_k8";
        threads = (sum_no > 2048ULL) ? 32u : 256u;
        tile_m = 48u;
    } else {
        kname = metal_detail::dense_a10_b64_pick_kernel(rows, sum_no, &threads, &tile_m);
    }
    constexpr uint32_t kTn = 16u;

    DenseA10B64Args a{};
    a.x_h = x_h;
    a.row_bytes = uint64_t(ni / 256) * (type == 14 ? 210ULL : 272ULL);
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
        tiles += uint32_t((uint32_t(n_outs[j]) + kTn - 1u) / kTn);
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
    const uint32_t gz = (uint32_t(rows) + tile_m - 1u) / tile_m;
    metal_detail::dispatch(lib_name, *lib_src, kname, a, stream,
                           {tiles, 1u, gz}, threads,
                           {ptrs, nres, true, nullptr, modes, sizes},
                           /*threadgroup_bytes=*/0u, /*fast_math=*/true);
    return true;
}

bool metal_dense_a10_b64_mul_f16(int type, const void* w, const void* x_h, float* y,
                                 int ni, int no, int rows, void* stream) {
    const void* ws[1] = {w};
    float* ys[1] = {y};
    const int n_outs[1] = {no};
    return metal_dense_a10_b64_mul_many_f16(type, ws, x_h, ys, n_outs, 1, ni, rows, stream);
}

}  // namespace strata::poly
