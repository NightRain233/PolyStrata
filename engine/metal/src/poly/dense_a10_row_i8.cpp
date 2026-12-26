// metal/src/poly/dense_a10_row_i8.cpp - Opt-in Apple10 Ultra Metal 4 Row-INT8
// dense decode GEMM (rows in [24, 128], TileQ8_0_K8, PersistentWCache fmt_tag=1).
#include "dense_a10_row_i8.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "moe_mpp.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"
#include "repack.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <mutex>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_dense_a10_row_i8";
constexpr int kMinRows = 24;
constexpr int kMaxRows = 128;
constexpr int kMinNi = 512;
constexpr int kMaxNi = 131072;  // 131072 * 127 * 127 < INT32_MAX
constexpr int kPersistentWCacheFmtRow = 1;  // matches DenseI8Mode::Row in quantized.cpp

constexpr size_t kXi8CapBytes = size_t(kMaxRows) * 8192ULL;  // 1,048,576 B (1 MiB), 256B-aligned
constexpr size_t kXsCapBytes = (size_t(kMaxRows) * sizeof(float) + 255ULL) & ~size_t(255ULL);  // 512 B
constexpr size_t kScratchCapBytes = kXi8CapBytes + kXsCapBytes;

std::atomic<int> g_override_dense_a10_row_i8{-1};
std::atomic<bool> g_row_i8_pipelines_probed{false};
std::atomic<bool> g_row_i8_has_32x32{false};
std::atomic<int> g_row_i8_last_tile_n{0};

inline size_t align256(size_t n) noexcept {
    return (n + 255ULL) & ~size_t(255ULL);
}

inline bool mul_size_ok(size_t a, size_t b, size_t& out) noexcept {
    if (a > 0 && b > std::numeric_limits<size_t>::max() / a) return false;
    out = a * b;
    return true;
}

bool dense_a10_row_i8_flag_on_impl() noexcept {
    const int ov = g_override_dense_a10_row_i8.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_METAL_DENSE_A10_ROW_I8");
    return env == 1;
}

bool row_i8_tier_allowed(bool warn) noexcept {
    const auto& topo = metal_detail::hw_topo();
    if (metal_detail::is_apple10_ultra_96g_tier(topo)) {
        return true;
    }
    if (warn) {
        static std::atomic<bool> warned{false};
        bool expected = false;
        if (warned.compare_exchange_strong(expected, true, std::memory_order_relaxed)) {
            std::fprintf(stderr,
                         "strata-poly: warning: STRATA_METAL_DENSE_A10_ROW_I8=1 ignored on unsupported tier "
                         "(is_apple10=%d, gpu_gen=%d, gpu_cores=%d, host_ram_gib=%.1f; "
                         "requires Apple10 Ultra gen=17, >= 48 GPU cores, and >= 96 GiB RAM)\n",
                         int(topo.is_apple10), topo.gpu_gen, topo.gpu_cores,
                         double(topo.host_ram_bytes) / double(1ULL << 30));
        }
    }
    return false;
}

struct DenseA10RowI8DqArgs {
    const void* w_k8 = nullptr;
    void* dst_i8 = nullptr;
    float* dst_s = nullptr;
    uint64_t row_bytes = 0;
    int32_t ni = 0;
    int32_t no = 0;
};
static_assert(sizeof(DenseA10RowI8DqArgs) == 40);
static_assert(offsetof(DenseA10RowI8DqArgs, w_k8) == 0);
static_assert(offsetof(DenseA10RowI8DqArgs, dst_i8) == 8);
static_assert(offsetof(DenseA10RowI8DqArgs, dst_s) == 16);
static_assert(offsetof(DenseA10RowI8DqArgs, row_bytes) == 24);
static_assert(offsetof(DenseA10RowI8DqArgs, ni) == 32);
static_assert(offsetof(DenseA10RowI8DqArgs, no) == 36);

struct DenseA10RowI8QuantArgs {
    const void* x = nullptr;
    void* x_i8 = nullptr;
    float* x_s = nullptr;
    int32_t ni = 0;
    int32_t rows = 0;
};
static_assert(sizeof(DenseA10RowI8QuantArgs) == 32);
static_assert(offsetof(DenseA10RowI8QuantArgs, x) == 0);
static_assert(offsetof(DenseA10RowI8QuantArgs, x_i8) == 8);
static_assert(offsetof(DenseA10RowI8QuantArgs, x_s) == 16);
static_assert(offsetof(DenseA10RowI8QuantArgs, ni) == 24);
static_assert(offsetof(DenseA10RowI8QuantArgs, rows) == 28);

struct DenseA10RowI8Args {
    const void* w[8]{};
    float* y[8]{};
    const void* x_i8 = nullptr;
    const float* x_s = nullptr;
    const float* w_s[8]{};
    uint32_t no[8]{};
    uint32_t tile_off[9]{};
    int32_t ni = 0;
    int32_t rows = 0;
    int32_t count = 0;
};
static_assert(sizeof(DenseA10RowI8Args) == 288);
static_assert(sizeof(DenseA10RowI8Args) <= 512);
static_assert(offsetof(DenseA10RowI8Args, w) == 0);
static_assert(offsetof(DenseA10RowI8Args, y) == 64);
static_assert(offsetof(DenseA10RowI8Args, x_i8) == 128);
static_assert(offsetof(DenseA10RowI8Args, x_s) == 136);
static_assert(offsetof(DenseA10RowI8Args, w_s) == 144);
static_assert(offsetof(DenseA10RowI8Args, no) == 208);
static_assert(offsetof(DenseA10RowI8Args, tile_off) == 240);
static_assert(offsetof(DenseA10RowI8Args, ni) == 276);
static_assert(offsetof(DenseA10RowI8Args, rows) == 280);
static_assert(offsetof(DenseA10RowI8Args, count) == 284);

// Process-lifetime activation scratch (x_i8 + x_s). Allocated lazily on first enabled non-capturing
// call; stays 0 bytes when OFF or on unsupported tiers.
struct DenseA10RowI8Scratch {
    std::mutex mu;
    std::atomic<void*> base{nullptr};
    std::atomic<size_t> alloc_bytes{0};
    bool failed = false;

    ~DenseA10RowI8Scratch() {
        void* p = base.load(std::memory_order_relaxed);
        if (p) {
            gpu::device_synchronize();
            gpu::free_device(p);
        }
    }

    bool ensure(void* stream) {
        if (base.load(std::memory_order_acquire) != nullptr) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (base.load(std::memory_order_relaxed) != nullptr) return true;
        if (failed) return false;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
            return false;
        }
        void* p = nullptr;
        if (gpu::malloc_device_raw(&p, kScratchCapBytes) != gpu::kSuccess || !p) {
            failed = true;
            return false;
        }
        alloc_bytes.store(kScratchCapBytes, std::memory_order_relaxed);
        base.store(p, std::memory_order_release);
        return true;
    }

    void* x_i8() const noexcept {
        return base.load(std::memory_order_acquire);
    }

    float* x_s() const noexcept {
        void* p = base.load(std::memory_order_acquire);
        return p ? reinterpret_cast<float*>(static_cast<uint8_t*>(p) + kXi8CapBytes) : nullptr;
    }
};

DenseA10RowI8Scratch& row_i8_scratch() {
    static DenseA10RowI8Scratch sc;
    return sc;
}

bool row_i8_ready() noexcept {
    if (!row_i8_tier_allowed(/*warn=*/true)) {
        return false;
    }
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) {
        return false;
    }
    if (!metal_detail::metal_dense_i8_wcache_enabled()) {
        return false;
    }
    if (!metal_detail::coop_k4()) {
        return false;
    }
    static const bool ok = [] {
        g_row_i8_pipelines_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const auto& src = metal_detail::dense_a10_row_i8_source();
            auto* p_dq = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_row_i8_dq_q8_k8", err, /*fast_math=*/false);
            auto* p_f32 = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_row_i8_f32_to_i8", err, /*fast_math=*/false);
            auto* p_h = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_row_i8_h_to_i8", err, /*fast_math=*/false);
            auto* p_mm = metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_row_i8_32x16_tk128_k4", err, /*fast_math=*/true);
            const bool base_ok = p_dq != nullptr && p_f32 != nullptr && p_h != nullptr && p_mm != nullptr &&
                                 gpu::metal::max_threads(p_dq) >= 256u &&
                                 gpu::metal::max_threads(p_f32) >= 256u &&
                                 gpu::metal::max_threads(p_h) >= 256u &&
                                 gpu::metal::max_threads(p_mm) >= 128u;
            if (!base_ok) return false;
            try {
                std::string err_32x32;
                auto* p_mm32 = metal_detail::pipeline(
                    kLibName, src.c_str(), "poly_a10_row_i8_32x32_tk128_k2", err_32x32, /*fast_math=*/true);
                const bool ok32 = p_mm32 != nullptr && gpu::metal::max_threads(p_mm32) >= 64u;
                g_row_i8_has_32x32.store(ok32, std::memory_order_release);
            } catch (...) {
                g_row_i8_has_32x32.store(false, std::memory_order_release);
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

}  // namespace

namespace metal_detail {

const std::string& dense_a10_row_i8_source() {
    static const std::string src = read_source(STRATA_POLY_DENSE_A10_ROW_I8_SOURCE);
    return src;
}

size_t dense_a10_row_i8_scratch_allocated_bytes() noexcept {
    return row_i8_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

bool dense_a10_row_i8_flag_on() noexcept {
    return dense_a10_row_i8_flag_on_impl();
}

bool dense_a10_row_i8_pipelines_probed() noexcept {
    return g_row_i8_pipelines_probed.load(std::memory_order_acquire);
}

bool dense_a10_row_i8_select_32x32(int rows, uint64_t sum_no) noexcept {
    return (rows > 32) && (sum_no > 2048ULL);
}

int dense_a10_row_i8_last_tile_n() noexcept {
    return g_row_i8_last_tile_n.load(std::memory_order_relaxed);
}

}  // namespace metal_detail

bool metal_dense_a10_row_i8_enabled() noexcept {
    if (!dense_a10_row_i8_flag_on_impl()) return false;
    if (!gpu::metal::optimize()) return false;
    return row_i8_ready();
}

void metal_dense_a10_row_i8_set_override(int v) noexcept {
    g_override_dense_a10_row_i8.store(v, std::memory_order_relaxed);
}

void warm_dense_a10_row_i8_pipelines() {
    if (!metal_dense_a10_row_i8_enabled()) return;
    (void) row_i8_scratch().ensure(nullptr);
}

bool metal_dense_a10_row_i8_many_fits(int type, const void* const* ws, int ni, const int* n_outs,
                                      int count, int rows) noexcept {
    if (!metal_dense_a10_row_i8_enabled()) return false;
    if (type != 8 || rows < kMinRows || rows > kMaxRows) return false;
    if (ni < kMinNi || (ni % 256) != 0 || ni > kMaxNi) return false;
    if (size_t(rows) * size_t(ni) > kXi8CapBytes) return false;
    if (!ws || !n_outs || count < 1 || count > 8) return false;
    if (!metal_planar_pack_registry_active()) return false;

    uint64_t sum_no = 0;
    for (int j = 0; j < count; ++j) {
        if (!ws[j] || (reinterpret_cast<uintptr_t>(ws[j]) & 15ULL) != 0ULL) return false;
        if (n_outs[j] < 16) return false;
        if (metal_planar_pack_query(ws[j]) != PlanarPackFormat::Q8_0_K8) return false;
        if (metal_planar_q8_is_registered(ws[j])) return false;
        sum_no += uint64_t(n_outs[j]);
    }
    const uint64_t min_sum_no = (rows <= 64) ? 1024ULL : 512ULL;
    return sum_no >= min_sum_no;
}

bool metal_dense_a10_row_i8_fits(int type, const void* w, int ni, int no, int rows) noexcept {
    return metal_dense_a10_row_i8_many_fits(type, &w, ni, &no, 1, rows);
}

bool metal_dense_a10_row_i8_mul_many(int type, const void* const* ws, const void* x, bool x_is_half,
                                     float* const* ys, const int* n_outs, int count,
                                     int ni, int rows, void* stream) {
    if (!stream || !x || !ys) return false;
    const uintptr_t x_align_mask = x_is_half ? 1ULL : 3ULL;
    if ((reinterpret_cast<uintptr_t>(x) & x_align_mask) != 0ULL) return false;
    if (!metal_dense_a10_row_i8_many_fits(type, ws, ni, n_outs, count, rows)) return false;

    uint64_t sum_no = 0;
    for (int j = 0; j < count; ++j) {
        if (!ys[j] || (reinterpret_cast<uintptr_t>(ys[j]) & 3ULL) != 0ULL) return false;
        sum_no += uint64_t(n_outs[j]);
    }
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;

    const uint64_t row_bytes = uint64_t(ni / 256) * 272ULL;
    size_t w_i8_raw[8]{};
    size_t ws_raw[8]{};
    size_t w_i8_b[8]{};
    size_t ws_b[8]{};
    size_t w_part[8]{};
    size_t w_src_bytes[8]{};
    void* w_buf[8]{};
    bool w_hit[8]{};
    bool w_dispatched[8]{};

    auto rollback_range = [&](int upto) noexcept {
        for (int k = 0; k < upto; ++k) {
            if (!w_hit[k] && !w_dispatched[k] && w_buf[k] != nullptr) {
                metal_detail::metal_persistent_wcache_rollback_alloc(
                    stream, ws[k], 8, int64_t(n_outs[k]), int64_t(ni),
                    kPersistentWCacheFmtRow, w_buf[k]);
                w_buf[k] = nullptr;
            }
        }
    };

    for (int j = 0; j < count; ++j) {
        const size_t u_no = size_t(n_outs[j]);
        const size_t u_ni = size_t(ni);
        if (!mul_size_ok(u_no, u_ni, w_i8_raw[j]) ||
            !mul_size_ok(u_no, sizeof(float), ws_raw[j]) ||
            !mul_size_ok(u_no, size_t(row_bytes), w_src_bytes[j]) ||
            w_i8_raw[j] > std::numeric_limits<size_t>::max() - 255ULL ||
            ws_raw[j] > std::numeric_limits<size_t>::max() - 255ULL) {
            rollback_range(j);
            return false;
        }
        w_i8_b[j] = align256(w_i8_raw[j]);
        ws_b[j] = align256(ws_raw[j]);
        if (w_i8_b[j] > std::numeric_limits<size_t>::max() - ws_b[j]) {
            rollback_range(j);
            return false;
        }
        w_part[j] = w_i8_b[j] + ws_b[j];
        w_buf[j] = metal_detail::metal_persistent_wcache_lookup_or_alloc(
            stream, ws[j], 8, int64_t(n_outs[j]), int64_t(ni),
            kPersistentWCacheFmtRow, w_part[j], w_src_bytes[j], w_hit[j]);
        if (!w_buf[j]) {
            rollback_range(j);
            return false;
        }
    }

    auto& sc = row_i8_scratch();
    if (!sc.ensure(stream)) {
        rollback_range(count);
        return false;
    }
    void* x_i8 = sc.x_i8();
    float* x_s = sc.x_s();
    if (!x_i8 || !x_s) {
        rollback_range(count);
        return false;
    }

    const auto& src = metal_detail::dense_a10_row_i8_source();
    try {
        // 1. Populate any missing PersistentWCache Row-INT8 entries (fmt_tag = 1).
        for (int j = 0; j < count; ++j) {
            if (w_hit[j]) continue;
            void* dst_i8 = w_buf[j];
            float* dst_s = reinterpret_cast<float*>(static_cast<uint8_t*>(w_buf[j]) + w_i8_b[j]);
            DenseA10RowI8DqArgs da{};
            da.w_k8 = ws[j];
            da.dst_i8 = dst_i8;
            da.dst_s = dst_s;
            da.row_bytes = row_bytes;
            da.ni = ni;
            da.no = n_outs[j];
            const void* d_ptrs[3] = {ws[j], dst_i8, dst_s};
            const gpu::metal::Access d_modes[3] = {
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t d_sizes[3] = {w_src_bytes[j], w_i8_raw[j], ws_raw[j]};
            if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
                strata::poly::metal_prof_hint(
                    gpu::metal::ProfCat::Quantize,
                    uint64_t(w_src_bytes[j]) + uint64_t(w_i8_raw[j]) + uint64_t(ws_raw[j]), 0ULL);
            }
            const uint32_t gx = uint32_t((uint32_t(n_outs[j]) + 7u) / 8u);
            metal_detail::dispatch(kLibName, src, "poly_a10_row_i8_dq_q8_k8", da, stream,
                                   {gx, 1u, 1u}, 256u,
                                   {d_ptrs, 3u, true, nullptr, d_modes, d_sizes},
                                   /*threadgroup_bytes=*/0u, /*fast_math=*/false);
            // Once dq is encoded on `stream`, never roll back this entry: a later lookup on
            // another stream could otherwise overwrite the in-flight GPU write.
            w_dispatched[j] = true;
        }

        // 2. Quantize shared input x once into Row-INT8 scratch.
        const size_t x_i8_bytes = size_t(rows) * size_t(ni);
        const size_t x_s_bytes = size_t(rows) * sizeof(float);
        const size_t x_in_bytes = x_i8_bytes * (x_is_half ? 2ULL : 4ULL);
        DenseA10RowI8QuantArgs qa{};
        qa.x = x;
        qa.x_i8 = x_i8;
        qa.x_s = x_s;
        qa.ni = ni;
        qa.rows = rows;
        const void* q_ptrs[3] = {x, x_i8, x_s};
        const gpu::metal::Access q_modes[3] = {
            gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t q_sizes[3] = {x_in_bytes, x_i8_bytes, x_s_bytes};
        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(
                gpu::metal::ProfCat::Quantize,
                uint64_t(x_in_bytes) + uint64_t(x_i8_bytes) + uint64_t(x_s_bytes), 0ULL);
        }
        const char* qkname = x_is_half ? "poly_a10_row_i8_h_to_i8" : "poly_a10_row_i8_f32_to_i8";
        metal_detail::dispatch(kLibName, src, qkname, qa, stream,
                               {uint32_t(rows), 1u, 1u}, 256u,
                               {q_ptrs, 3u, true, nullptr, q_modes, q_sizes},
                               /*threadgroup_bytes=*/0u, /*fast_math=*/false);

        // 3. Single multi-matrix matmul2d into int32_t with final sa*sw scale.
        //    Shape-split routing: use 32x32_tk128_k2 for wide fused outputs (rows > 32 &&
        //    sum_no > 2048, e.g. QKV); keep 32x16_tk128_k4 for rows <= 32 or sum_no <= 2048
        //    (e.g. wo, sh_gu, sh_d) where 4-SG K-split gives better occupancy.
        const bool use_32x32 = metal_detail::dense_a10_row_i8_select_32x32(rows, sum_no) &&
                               g_row_i8_has_32x32.load(std::memory_order_acquire);
        const uint32_t tile_n = use_32x32 ? 32u : 16u;
        const uint32_t tg_threads = use_32x32 ? 64u : 128u;
        const char* mm_kname = use_32x32 ? "poly_a10_row_i8_32x32_tk128_k2"
                                         : "poly_a10_row_i8_32x16_tk128_k4";

        DenseA10RowI8Args a{};
        a.x_i8 = x_i8;
        a.x_s = x_s;
        a.ni = ni;
        a.rows = rows;
        a.count = count;

        const void* ptrs[26]{};
        gpu::metal::Access modes[26]{};
        size_t sizes[26]{};
        size_t nres = 0;

        uint32_t tiles = 0;
        uint64_t tot_wb = 0;
        for (int j = 0; j < count; ++j) {
            const void* w_i8 = w_buf[j];
            const float* w_s = reinterpret_cast<const float*>(static_cast<const uint8_t*>(w_buf[j]) + w_i8_b[j]);
            a.w[j] = w_i8;
            a.y[j] = ys[j];
            a.w_s[j] = w_s;
            a.no[j] = uint32_t(n_outs[j]);
            a.tile_off[j] = tiles;
            tiles += uint32_t((uint32_t(n_outs[j]) + tile_n - 1u) / tile_n);
            const size_t y_bytes = size_t(rows) * size_t(n_outs[j]) * sizeof(float);
            ptrs[nres] = w_i8;
            modes[nres] = gpu::metal::Access::R;
            sizes[nres++] = w_i8_raw[j];
            ptrs[nres] = ys[j];
            modes[nres] = gpu::metal::Access::W;
            sizes[nres++] = y_bytes;
            ptrs[nres] = w_s;
            modes[nres] = gpu::metal::Access::R;
            sizes[nres++] = ws_raw[j];
            tot_wb += uint64_t(w_i8_raw[j]) + uint64_t(ws_raw[j]);
        }
        a.tile_off[count] = tiles;
        ptrs[nres] = x_i8;
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = x_i8_bytes;
        ptrs[nres] = x_s;
        modes[nres] = gpu::metal::Access::R;
        sizes[nres++] = x_s_bytes;
        if (tiles == 0u) {
            rollback_range(count);
            return false;
        }

        if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
            strata::poly::metal_prof_hint(
                gpu::metal::ProfCat::GemvDecode,
                tot_wb,
                2ULL * uint64_t(rows) * sum_no * uint64_t(ni));
        }
        const uint32_t gz = uint32_t((rows + 31) / 32);
        metal_detail::dispatch(kLibName, src, mm_kname, a, stream,
                               {tiles, 1u, gz}, tg_threads,
                               {ptrs, nres, true, nullptr, modes, sizes},
                               /*threadgroup_bytes=*/0u, /*fast_math=*/true);
        g_row_i8_last_tile_n.store(int(tile_n), std::memory_order_relaxed);
    } catch (...) {
        rollback_range(count);
        throw;
    }
    return true;
}

bool metal_dense_a10_row_i8_mul(int type, const void* w, const void* x, bool x_is_half,
                                float* y, int ni, int no, int rows, void* stream) {
    const void* ws[1] = {w};
    float* ys[1] = {y};
    const int n_outs[1] = {no};
    return metal_dense_a10_row_i8_mul_many(type, ws, x, x_is_half, ys, n_outs, 1, ni, rows, stream);
}

}  // namespace strata::poly
