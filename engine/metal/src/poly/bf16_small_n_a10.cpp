// metal/src/poly/bf16_small_n_a10.cpp - Standalone Apple10 high-occupancy narrow-N BF16 dispatcher.
#include "bf16_small_n_a10.hpp"
#include "dense_a10.hpp"
#include "launch.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "strata/gpu/metal.hpp"

#include <atomic>
#include <cctype>
#include <cstdint>
#include <stdexcept>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_bf16_small_n_a10";

struct A10Bf16SmallNArgs {
    const void* w0;
    const void* w1;
    const void* x_h;
    float* y0;
    float* y1;
    int32_t ni;
    int32_t no0;
    int32_t no1;
    int32_t rows;
    int32_t pad0;
};
static_assert(sizeof(A10Bf16SmallNArgs) == 64, "A10Bf16SmallNArgs ABI");

std::atomic<int> g_override{-1};

bool pipelines_ready() noexcept {
    static const bool ok = [] {
        try {
            const auto& src = metal_detail::bf16_small_n_a10_source();
            std::string err;
            static constexpr const char* kAll[] = {
                "poly_a10_bf16_small_n_f16_r1",
                "poly_a10_bf16_small_n_f16_r2",
                "poly_a10_bf16_small_n_f16_r4",
                "poly_a10_bf16_small_n_f16_r8",
            };
            for (const char* k : kAll) {
                if (!metal_detail::pipeline(kLibName, src.c_str(), k, err, /*fast_math=*/false)) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

const char* select_kernel(int rows) noexcept {
    if (rows <= 1) return "poly_a10_bf16_small_n_f16_r1";
    if (rows == 2) return "poly_a10_bf16_small_n_f16_r2";
    if (rows <= 4) return "poly_a10_bf16_small_n_f16_r4";
    return "poly_a10_bf16_small_n_f16_r8";
}

}  // namespace

namespace metal_detail {

const std::string& bf16_small_n_a10_source() {
    static const std::string src = read_source(STRATA_POLY_BF16_SMALL_N_A10_SOURCE);
    return src;
}

bool bf16_small_n_a10_flag_on() noexcept {
    const int ov = g_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return strata::poly::env::env_tri("STRATA_METAL_DENSE_A10") != 0 &&
           strata::poly::env::env_tri("STRATA_METAL_DENSE_A10_BF16_ALL") != 0;
}

bool bf16_small_n_a10_raw(const void* w0, const void* w1, const void* x_h,
                          float* y0, float* y1, int ni, int no0, int no1, int rows, void* stream) {
    if (!w0 || !x_h || !y0 || no0 < 1 || no1 < 0 || rows < 1 || rows > 8) return false;
    if ((no1 > 0) && (!w1 || !y1)) return false;
    if (ni < 256 || (ni % 256) != 0) return false;
    if ((reinterpret_cast<uintptr_t>(w0) & 7u) != 0u ||
        (reinterpret_cast<uintptr_t>(x_h) & 7u) != 0u) {
        return false;
    }
    if (no1 > 0 && (reinterpret_cast<uintptr_t>(w1) & 7u) != 0u) return false;

    const int total_no = no0 + no1;
    A10Bf16SmallNArgs a{};
    a.w0 = w0;
    a.w1 = (no1 > 0) ? w1 : nullptr;
    a.x_h = x_h;
    a.y0 = y0;
    a.y1 = (no1 > 0) ? y1 : nullptr;
    a.ni = ni;
    a.no0 = no0;
    a.no1 = no1;
    a.rows = rows;

    const void* ptrs[5]{};
    gpu::metal::Access modes[5]{};
    size_t sizes[5]{};
    size_t nres = 0;

    const size_t w0_b = 2ULL * size_t(no0) * size_t(ni);
    const size_t x_b = 2ULL * size_t(rows) * size_t(ni);
    const size_t y0_b = 4ULL * size_t(rows) * size_t(no0);
    ptrs[nres] = w0;  modes[nres] = gpu::metal::Access::R; sizes[nres++] = w0_b;
    ptrs[nres] = x_h; modes[nres] = gpu::metal::Access::R; sizes[nres++] = x_b;
    ptrs[nres] = y0;  modes[nres] = gpu::metal::Access::W; sizes[nres++] = y0_b;
    uint64_t prof_b = uint64_t(w0_b + x_b + y0_b);
    if (no1 > 0) {
        const size_t w1_b = 2ULL * size_t(no1) * size_t(ni);
        const size_t y1_b = 4ULL * size_t(rows) * size_t(no1);
        ptrs[nres] = w1; modes[nres] = gpu::metal::Access::R; sizes[nres++] = w1_b;
        ptrs[nres] = y1; modes[nres] = gpu::metal::Access::W; sizes[nres++] = y1_b;
        prof_b += uint64_t(w1_b + y1_b);
    }

    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::GemvDecode, prof_b,
                        2ULL * uint64_t(rows) * uint64_t(total_no) * uint64_t(ni));
    }

    std::string err;
    auto* pipe = metal_detail::pipeline(kLibName, bf16_small_n_a10_source().c_str(),
                                        select_kernel(rows), err, /*fast_math=*/false);
    if (!pipe || gpu::metal::max_threads(pipe) < 128u) return false;
    const auto rc = gpu::metal::dispatch(static_cast<gpu::Stream>(stream), pipe, &a, sizeof(a),
                                         {uint32_t(total_no), 1u, 1u}, {128u, 1u, 1u},
                                         /*threadgroup_bytes=*/0u,
                                         {ptrs, nres, true, nullptr, modes, sizes});
    if (rc != gpu::kSuccess) throw std::runtime_error(gpu::error_string(rc));
    return true;
}

}  // namespace metal_detail

bool metal_bf16_small_n_a10_enabled() noexcept {
    if (!metal_detail::bf16_small_n_a10_flag_on()) return false;
    if (!metal_dense_a10_bf16_enabled()) return false;
    return pipelines_ready();
}

void metal_bf16_small_n_a10_set_override(int v) noexcept {
    g_override.store(v, std::memory_order_relaxed);
}

void warm_bf16_small_n_a10_pipelines() {
    (void) metal_bf16_small_n_a10_enabled();
}

bool metal_bf16_small_n_a10_fits(int ni, int total_no, int rows) noexcept {
    if (!metal_bf16_small_n_a10_enabled()) return false;
    // Rows <= 8 are strictly memory/occupancy-bound on 64-core Apple10 where 1-row/TG SIMT beats
    // 8-TG matmul2d by ~28%; rows >= 9 keep Metal 4 tensor ops for peak C=4 throughput.
    return rows >= 1 && rows <= 8 && total_no >= 1 && total_no <= 512 &&
           ni >= 1024 && (ni % 256) == 0;
}

bool metal_bf16_small_n_a10_mul1(const void* w_bf16, const void* x_h, float* y,
                                 int ni, int no, int rows, void* stream) {
    if (!metal_bf16_small_n_a10_fits(ni, no, rows)) return false;
    return metal_detail::bf16_small_n_a10_raw(w_bf16, nullptr, x_h, y, nullptr, ni, no, 0, rows, stream);
}

bool metal_bf16_small_n_a10_mul2(const void* w0_bf16, const void* w1_bf16, const void* x_h,
                                 float* y0, float* y1, int ni, int no0, int no1, int rows, void* stream) {
    if (no0 < 1 || no1 < 0 || no0 > 512 || no1 > 512) return false;
    if (!metal_bf16_small_n_a10_fits(ni, no0 + no1, rows)) return false;
    return metal_detail::bf16_small_n_a10_raw(w0_bf16, w1_bf16, x_h, y0, y1, ni, no0, no1, rows, stream);
}

}  // namespace strata::poly
