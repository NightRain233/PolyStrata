// metal/src/poly/gpu_topk_metal.cpp - Metal GPU exact top-64 logits selection launcher
// (STRATA_POLY_GPU_TOPK: override > explicit env > tier default; default ON on apple10-ultra-96g+, OFF elsewhere).
#include "gpu_topk.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "poly_prof.hpp"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <string>

namespace strata::poly {
namespace {

static_assert(sizeof(TopKRow) == 528, "TopKRow must match gpu_topk_metal.metal layout");
static_assert(offsetof(TopKRow, ids) == 0, "TopKRow::ids offset mismatch");
static_assert(offsetof(TopKRow, vals) == 256, "TopKRow::vals offset mismatch");
static_assert(offsetof(TopKRow, count) == 512, "TopKRow::count offset mismatch");
static_assert(offsetof(TopKRow, flags) == 516, "TopKRow::flags offset mismatch");
static_assert(offsetof(TopKRow, total_exp_sum) == 520, "TopKRow::total_exp_sum offset mismatch");
static_assert(offsetof(TopKRow, pad) == 524, "TopKRow::pad offset mismatch");

constexpr const char* kLibName = "poly_gpu_topk";
constexpr int kBlocksPerRow = 32;
constexpr uint32_t kThreads = 256u;

struct TopKArgs {
    const void* p[3]{};
    int n[2]{};
};
static_assert(sizeof(TopKArgs) == 32, "TopKArgs must match gpu_topk_metal.metal layout");

const std::string& topk_source() {
    static const std::string src = metal_detail::read_source(STRATA_POLY_GPU_TOPK_SOURCE);
    return src;
}

std::atomic<int> g_gpu_topk_override{-1};

}  // namespace

bool gpu_topk_enabled() noexcept {
    const int ov = g_gpu_topk_override.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const int env = metal_detail::parse_optional_bool_env("STRATA_POLY_GPU_TOPK");
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().gpu_topk;
}

void gpu_topk_set_override(int mode) noexcept {
    g_gpu_topk_override.store(mode, std::memory_order_relaxed);
}

size_t gpu_topk_part_bytes(int max_rows) noexcept {
    if (max_rows <= 0) return 0;
    return static_cast<size_t>(max_rows) * static_cast<size_t>(kBlocksPerRow) * sizeof(TopKRow);
}

bool gpu_topk_rows(const float* logits, int n_vocab, int rows,
                   void* part_scratch, TopKRow* out, void* stream) {
    if (!logits || !part_scratch || !out || n_vocab <= 0 || rows <= 0 || rows > 65535) return false;

    const std::string* src = nullptr;
    try {
        src = &topk_source();
    } catch (const std::exception& e) {
        std::fprintf(stderr, "strata-poly: gpu_topk_rows: %s\n", e.what());
        return false;
    }

    // fast_math=false (MTL::MathModeSafe) is mandatory for exact IEEE-754 NaN/+Inf/-INFINITY
    // classification and bit-exact ordering.
    std::string err;
    auto* p_stage1 = metal_detail::pipeline(kLibName, src->c_str(), "poly_gpu_topk_stage1", err, /*fast_math=*/false);
    if (!p_stage1) {
        std::fprintf(stderr, "strata-poly: gpu_topk_rows stage1 pipeline failed: %s\n", err.c_str());
        return false;
    }
    auto* p_stage2 = metal_detail::pipeline(kLibName, src->c_str(), "poly_gpu_topk_stage2", err, /*fast_math=*/false);
    if (!p_stage2) {
        std::fprintf(stderr, "strata-poly: gpu_topk_rows stage2 pipeline failed: %s\n", err.c_str());
        return false;
    }

    const size_t logits_bytes = static_cast<size_t>(rows) * static_cast<size_t>(n_vocab) * sizeof(float);
    const size_t part_bytes = static_cast<size_t>(rows) * static_cast<size_t>(kBlocksPerRow) * sizeof(TopKRow);
    const size_t out_bytes = static_cast<size_t>(rows) * sizeof(TopKRow);

    TopKArgs a1{};
    a1.p[0] = logits;
    a1.p[1] = part_scratch;
    a1.p[2] = nullptr;
    a1.n[0] = n_vocab;
    a1.n[1] = rows;
    const gpu::metal::Access modes1[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes1[2] = {logits_bytes, part_bytes};
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::NormElem,
                                      uint64_t(logits_bytes) + uint64_t(part_bytes), 0);
    }
    const gpu::Error rc1 = gpu::metal::dispatch(
        static_cast<gpu::Stream>(stream), p_stage1, &a1, sizeof(a1),
        {static_cast<uint32_t>(kBlocksPerRow), static_cast<uint32_t>(rows), 1u},
        {kThreads, 1u, 1u}, 0u,
        {a1.p, 2u, true, nullptr, modes1, sizes1});
    if (rc1 != gpu::kSuccess) return false;

    TopKArgs a2{};
    a2.p[0] = part_scratch;
    a2.p[1] = out;
    a2.p[2] = nullptr;
    a2.n[0] = n_vocab;
    a2.n[1] = rows;
    const gpu::metal::Access modes2[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes2[2] = {part_bytes, out_bytes};
    if (__builtin_expect(strata::poly::metal_prof_any_active(), 0)) {
        strata::poly::metal_prof_hint(gpu::metal::ProfCat::NormElem,
                                      uint64_t(part_bytes) + uint64_t(out_bytes), 0);
    }
    const gpu::Error rc2 = gpu::metal::dispatch(
        static_cast<gpu::Stream>(stream), p_stage2, &a2, sizeof(a2),
        {static_cast<uint32_t>(rows), 1u, 1u},
        {kThreads, 1u, 1u}, 0u,
        {a2.p, 2u, true, nullptr, modes2, sizes2});
    return rc2 == gpu::kSuccess;
}

}  // namespace strata::poly
