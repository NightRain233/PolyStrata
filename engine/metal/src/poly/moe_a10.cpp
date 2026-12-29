// metal/src/poly/moe_a10.cpp - Apple10 Metal 4 Routed MoE (Q4_K, Q5_K, Q6_K; opt-in Q3_K,
// IQ3_XXS, IQ3_S, IQ4_XS via STRATA_METAL_MOE_A10_Q3=1) using descending-m GPU group sort,
// direct FP16 input read, unified Dual-SG COOP_K4 gate+up+SwiGLU->FP16 with 0-TGSM native
// half4 m==1 path, and K_SG=2 COOP_K4 down->FP32 (16 cols/TG) with m==1 path.
#include "moe_a10.hpp"
#include "dense_a10.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "midbatch_a10.hpp"
#include "moe_prof_bytes.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/kernels/native_mmvq.hpp"
#include "strata/quant/types.hpp"

#include <algorithm>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_moe_a10";
constexpr const char* kN16LibName = "poly_moe_a10_n16";
constexpr const char* kN16OptLibName = "poly_moe_a10_n16_opt";
constexpr size_t kMidBytes = 128ULL * 2048ULL * 2ULL;  // 512 KiB (e.g. rr<=256, n_ff_exp<=1024 or rr<=128, n_ff_exp<=2048)

std::atomic<int> g_override_moe_a10_q3{-1};
std::atomic<int> g_override_moe_n16_adaptive{-1};
std::atomic<size_t> g_warmed_n16_pipelines{0};
std::atomic<size_t> g_warmed_n16_opt_pipelines{0};

int moe_n16_adaptive_env_tri() noexcept {
    static const int env = strata::poly::env::env_tri("STRATA_METAL_MOE_N16_ADAPTIVE");
    return env;
}

bool moe_n16_adaptive_explicitly_off() noexcept {
    const int ov = g_override_moe_n16_adaptive.load(std::memory_order_relaxed);
    if (ov >= 0) return ov == 0;
    return moe_n16_adaptive_env_tri() == 0;
}

const char* moe_a10_type_tag(int type) noexcept {
    switch (type) {
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    case 11: return metal_moe_a10_q3_enabled() ? "q3_K" : nullptr;
    case 18: return metal_moe_a10_q3_enabled() ? "iq3_xxs" : nullptr;
    case 21: return metal_moe_a10_q3_enabled() ? "iq3_s" : nullptr;
    case 23: return metal_moe_a10_q3_enabled() ? "iq4_xs" : nullptr;
    default: return nullptr;
    }
}

bool moe_a10_offset_aligned(int type, uint64_t off) noexcept {
    return metal_detail::moe_a10_offset_aligned(type, off);
}

struct MoeA10GroupArgs {
    const void* p[2]{};
    int32_t count = 0;
    int32_t pad = 0;
};
static_assert(sizeof(MoeA10GroupArgs) == 24);

struct MoeA10Args {
    const void* p[4]{};
    uint64_t row_bytes = 0;
    uint64_t w_off = 0;
    uint64_t up_off = 0;
    int32_t ni = 0;
    int32_t no = 0;
    int32_t n_groups_cap = 0;  // In moe_a10_n16_opt kernels, carries persistent grid_y stride (>= 1).
    int32_t n_used = 8;
};
static_assert(sizeof(MoeA10Args) == 72);

// Fixed, non-aliasing, process-lifetime device scratch (512 KiB mid_h; 0 bytes on non-Apple10 or disabled).
// Never calls free_device() during execution or Metal ICB graph capture.
struct MoeA10Scratch {
    std::mutex mu;
    void* mid_h = nullptr;
    std::atomic<size_t> alloc_bytes{0};
    std::atomic<bool> mid_ready{false};
    bool mid_failed = false;

    ~MoeA10Scratch() {
        if (mid_h) {
            gpu::device_synchronize();
            gpu::free_device(mid_h);
        }
    }

    bool ensure(void* stream = nullptr) {
        if (mid_ready.load(std::memory_order_acquire)) return true;
        std::lock_guard<std::mutex> lk(mu);
        if (mid_ready.load(std::memory_order_relaxed)) return true;
        if (mid_failed) return false;
        if (stream != nullptr && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
        void* p_mid = nullptr;
        if (gpu::malloc_device_raw(&p_mid, kMidBytes) != gpu::kSuccess) {
            mid_failed = true;
            return false;
        }
        mid_h = p_mid;
        alloc_bytes.fetch_add(kMidBytes, std::memory_order_relaxed);
        mid_ready.store(true, std::memory_order_release);
        return true;
    }
};

MoeA10Scratch& moe_a10_scratch() {
    static MoeA10Scratch s;
    return s;
}

bool moe_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gu_direct_q4_K", err) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dn_q4_K", err) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_a10_n16_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_a10_n16_source();
            auto ok_p = [&](const char* name, uint32_t min_th) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kN16LibName, src.c_str(), name, err);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_gu_direct_n16_q4_K", 128u) &&
                   ok_p("poly_a10_moe_gu_direct_n16_q5_K", 128u) &&
                   ok_p("poly_a10_moe_dn_n16_q5_K", 64u) &&
                   ok_p("poly_a10_moe_dn_n16_q6_K", 64u);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_a10_n16_opt_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_a10_n16_opt_source();
            auto ok_p = [&](const char* name, uint32_t min_th) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kN16OptLibName, src.c_str(), name, err);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_gu_direct_n16_opt_q4_K", 128u) &&
                   ok_p("poly_a10_moe_gu_direct_n16_opt_q5_K", 128u) &&
                   ok_p("poly_a10_moe_dn_n16_opt_q5_K", 64u) &&
                   ok_p("poly_a10_moe_dn_n16_opt_q6_K", 64u);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

}  // namespace

namespace metal_detail {

const std::string& moe_a10_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_SOURCE);
    return src;
}

const std::string& moe_a10_n16_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_N16_SOURCE);
    return src;
}

const std::string& moe_a10_n16_opt_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_A10_N16_OPT_SOURCE);
    return src;
}

size_t moe_a10_warmed_n16_pipelines_for_test() noexcept {
    return g_warmed_n16_pipelines.load(std::memory_order_relaxed);
}

size_t moe_a10_warmed_n16_opt_pipelines_for_test() noexcept {
    return g_warmed_n16_opt_pipelines.load(std::memory_order_relaxed);
}

size_t moe_a10_scratch_allocated_bytes() noexcept {
    return moe_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

void moe_a10_group_sort_desc_raw(const int32_t* ids, int count, void* group_buf, void* stream) {
    if (!ids || !group_buf || count <= 0 || count > 256) return;
    MoeA10GroupArgs a{};
    a.p[0] = ids;
    a.p[1] = group_buf;
    a.count = count;

    const size_t ids_b = 4ULL * size_t(count);
    const size_t grp_b = kernels::kMmvqIdsGroupBytes;
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        metal_prof_hint(gpu::metal::ProfCat::NormElem, uint64_t(ids_b + grp_b), 0ULL);
    }
    const gpu::metal::Access modes[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[2] = {ids_b, grp_b};
    dispatch(kLibName, moe_a10_source(), "poly_a10_moe_group_sort_desc", a, stream,
             {1u, 1u, 1u}, 256u, {a.p, 2u, true, nullptr, modes, sizes});
}

bool moe_a10_gu_direct_raw(int gu_type, const void* const* table, uint64_t gate_off, uint64_t up_off,
                           const void* group_buf, const void* x_h, void* mid_h,
                           int n_embd, int n_ff_exp, int n_tok, int count, int n_used, void* stream,
                           bool planar_moe_n16) {
    if (!metal_moe_a10_enabled()) return false;
    const char* tag = moe_a10_type_tag(gu_type);
    if (!tag || !table || !group_buf || !x_h || !mid_h) return false;
    if (n_tok <= 0 || count <= 0 || count > 256 || n_used < 1 || int64_t(count) > int64_t(n_tok) * int64_t(n_used)) {
        return false;
    }
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 1) return false;
    const bool use_opt = planar_moe_n16 && metal_moe_n16_adaptive_enabled();
    if (planar_moe_n16) {
        if ((gu_type != 12 && gu_type != 13) || (n_ff_exp & 15) != 0) return false;
        if ((gate_off & 15ULL) != 0ULL || (up_off & 15ULL) != 0ULL) return false;
        if (!use_opt && !moe_a10_n16_ready()) return false;
    } else {
        metal_planar_moe_n16_guard_table("moe_a10_gu_direct_raw", gu_type, table, gate_off, 1, nullptr);
        metal_planar_moe_n16_guard_table("moe_a10_gu_direct_raw", gu_type, table, up_off, 1, nullptr);
        if (!moe_a10_offset_aligned(gu_type, gate_off) || !moe_a10_offset_aligned(gu_type, up_off)) return false;
    }

    const uint64_t row_bytes = quant::row_bytes(gu_type, n_embd);
    MoeA10Args a{};
    a.p[0] = table;
    a.p[1] = group_buf;
    a.p[2] = x_h;
    a.p[3] = mid_h;
    a.row_bytes = row_bytes;
    a.w_off = gate_off;
    a.up_off = up_off;
    a.ni = n_embd;
    a.no = n_ff_exp;
    a.n_groups_cap = count;
    a.n_used = n_used;

    const size_t x_b   = size_t(n_tok) * size_t(n_embd) * 2ULL;
    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        const uint64_t w_b = moe_weight_bytes_euniq(
            2ULL * row_bytes * uint64_t(n_ff_exp), prof_n_expert_hint(), n_used, n_tok, count);
        metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                        w_b + uint64_t(x_b) + uint64_t(mid_b),
                        4ULL * uint64_t(count) * uint64_t(n_embd) * uint64_t(n_ff_exp));
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, kernels::kMmvqIdsGroupBytes, x_b, mid_b};

    if (planar_moe_n16) {
        if (use_opt) {
            const int grid_y = midbatch_a10_icb_grid_y(n_tok, count, metal_midbatch_a10_enabled());
            a.n_groups_cap = grid_y;
            const char* kname = (gu_type == 12) ? "poly_a10_moe_gu_direct_n16_opt_q4_K"
                                                : "poly_a10_moe_gu_direct_n16_opt_q5_K";
            dispatch(kN16OptLibName, moe_a10_n16_opt_source(), kname, a, stream,
                     {uint32_t(n_ff_exp / 16), uint32_t(grid_y), 1u}, 128u,
                     {a.p, 4u, true, table, modes, sizes, true});
        } else {
            const char* kname = (gu_type == 12) ? "poly_a10_moe_gu_direct_n16_q4_K" : "poly_a10_moe_gu_direct_n16_q5_K";
            dispatch(kN16LibName, moe_a10_n16_source(), kname, a, stream,
                     {uint32_t(n_ff_exp / 16), uint32_t(count), 1u}, 128u,
                     {a.p, 4u, true, table, modes, sizes, true});
        }
    } else {
        char kname[48];
        std::snprintf(kname, sizeof kname, "poly_a10_moe_gu_direct_%s", tag);
        dispatch(kLibName, moe_a10_source(), kname, a, stream,
                 {uint32_t((n_ff_exp + 15) / 16), uint32_t(count), 1u}, 256u,
                 {a.p, 4u, true, table, modes, sizes, true});
    }
    return true;
}

bool moe_a10_down_raw(int d_type, const void* const* table, uint64_t down_off,
                      const void* group_buf, const void* mid_h, float* d_out,
                      int n_ff_exp, int n_embd, int count, int n_used, void* stream,
                      bool planar_q6_n8, bool planar_moe_n16) {
    if (!metal_moe_a10_enabled()) return false;
    if (planar_q6_n8 && planar_moe_n16) return false;
    const char* tag = moe_a10_type_tag(d_type);
    if (!tag || !table || !group_buf || !mid_h || !d_out) return false;
    if (count <= 0 || count > 256 || n_used < 1) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0 || n_embd < 1) return false;
    const bool use_opt = planar_moe_n16 && metal_moe_n16_adaptive_enabled();
    const bool use_midbatch_dn = planar_moe_n16 && !moe_n16_adaptive_explicitly_off() && metal_midbatch_a10_enabled();
    const int n_tok_eff = std::max(1, (count + n_used - 1) / n_used);
    bool dispatch_midbatch_dn = false;
    if (planar_moe_n16) {
        if ((d_type != 13 && d_type != 14) || (n_embd & 15) != 0 || (down_off & 15ULL) != 0ULL) return false;
        dispatch_midbatch_dn = use_midbatch_dn && n_tok_eff >= 12 && metal_detail::midbatch_a10_moe_ready();
        if (!dispatch_midbatch_dn && !use_opt && !moe_a10_n16_ready()) return false;
    } else {
        metal_planar_moe_n16_guard_table("moe_a10_down_raw", d_type, table, down_off, 1, nullptr);
        if (planar_q6_n8) {
            if (d_type != 14 || (down_off & 15ULL) != 0ULL) return false;
        } else if (!moe_a10_offset_aligned(d_type, down_off)) {
            return false;
        }
    }

    const uint64_t row_bytes = quant::row_bytes(d_type, n_ff_exp);
    MoeA10Args a{};
    a.p[0] = table;
    a.p[1] = group_buf;
    a.p[2] = mid_h;
    a.p[3] = d_out;
    a.row_bytes = row_bytes;
    a.w_off = down_off;
    a.up_off = 0ULL;
    a.ni = n_ff_exp;
    a.no = n_embd;
    a.n_groups_cap = count;
    a.n_used = n_used;

    const size_t mid_b = size_t(count) * size_t(n_ff_exp) * 2ULL;
    const size_t out_b = size_t(count) * size_t(n_embd) * 4ULL;
    if (__builtin_expect(metal_prof_any_active(), 0)) {
        const auto mh = prof_moe_hint();
        const int n_tok = (mh.n_tok > 0) ? mh.n_tok : std::max(1, (count + n_used - 1) / n_used);
        const uint64_t w_b = moe_weight_bytes_euniq(
            row_bytes * uint64_t(n_embd), mh.n_expert, n_used, n_tok, count);
        metal_prof_hint(gpu::metal::ProfCat::GemvDecode,
                        w_b + uint64_t(mid_b) + uint64_t(out_b),
                        2ULL * uint64_t(count) * uint64_t(n_ff_exp) * uint64_t(n_embd));
    }
    const gpu::metal::Access modes[4] = {
        gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W};
    const size_t sizes[4] = {0ULL, kernels::kMmvqIdsGroupBytes, mid_b, out_b};

    if (planar_moe_n16) {
        if (dispatch_midbatch_dn) {
            const int grid_y = use_opt ? midbatch_a10_icb_grid_y(n_tok_eff, count, true) : count;
            a.n_groups_cap = grid_y;
            const char* kname = (d_type == 13) ? "poly_a10_moe_dn_n16_midbatch_tm16_q5_K"
                                               : "poly_a10_moe_dn_n16_midbatch_tm16_q6_K";
            dispatch(metal_detail::kMidbatchMoeLibName, metal_detail::midbatch_a10_moe_source(),
                     kname, a, stream,
                     {uint32_t(n_embd / 16), uint32_t(grid_y), 1u}, 64u,
                     {a.p, 4u, true, table, modes, sizes, true},
                     /*threadgroup_bytes=*/0u, /*fast_math=*/true);
        } else if (use_opt) {
            const int grid_y = midbatch_a10_icb_grid_y(n_tok_eff, count, metal_midbatch_a10_enabled());
            a.n_groups_cap = grid_y;
            const char* kname = (d_type == 13) ? "poly_a10_moe_dn_n16_opt_q5_K"
                                               : "poly_a10_moe_dn_n16_opt_q6_K";
            dispatch(kN16OptLibName, moe_a10_n16_opt_source(), kname, a, stream,
                     {uint32_t(n_embd / 16), uint32_t(grid_y), 1u}, 64u,
                     {a.p, 4u, true, table, modes, sizes, true});
        } else {
            const char* kname = (d_type == 13) ? "poly_a10_moe_dn_n16_q5_K" : "poly_a10_moe_dn_n16_q6_K";
            dispatch(kN16LibName, moe_a10_n16_source(), kname, a, stream,
                     {uint32_t(n_embd / 16), uint32_t(count), 1u}, 64u,
                     {a.p, 4u, true, table, modes, sizes, true});
        }
    } else {
        char kname[64];
        if (planar_q6_n8) {
            std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_n8_q6_K");
        } else {
            std::snprintf(kname, sizeof kname, "poly_a10_moe_dn_%s", tag);
        }
        dispatch(kLibName, moe_a10_source(), kname, a, stream,
                 {uint32_t((n_embd + 15) / 16), uint32_t(count), 1u}, 64u,
                 {a.p, 4u, true, table, modes, sizes, true});
    }
    return true;
}

bool moe_a10_offset_aligned(int type, uint64_t off) noexcept {
    switch (type) {
    case 12:
    case 13:
    case 23:
        return (off & 7ULL) == 0ULL;
    case 11:
    case 14:
    case 18:
    case 21:
        return (off & 1ULL) == 0ULL;
    default:
        return false;
    }
}

}  // namespace metal_detail

bool metal_moe_a10_enabled() noexcept {
    if (!metal_dense_a10_enabled()) return false;
    return moe_a10_ready();
}

bool metal_moe_a10_q3_enabled() noexcept {
    if (!metal_moe_a10_enabled()) return false;
    const int ov = g_override_moe_a10_q3.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    static const bool env_on = [] {
        return metal_detail::parse_optional_bool_env("STRATA_METAL_MOE_A10_Q3") == 1;
    }();
    return env_on;
}

void metal_moe_a10_set_q3_override(int v) noexcept {
    g_override_moe_a10_q3.store(v, std::memory_order_relaxed);
}

bool metal_moe_n16_adaptive_flag_on() noexcept {
    const int ov = g_override_moe_n16_adaptive.load(std::memory_order_relaxed);
    if (ov >= 0) return ov != 0;
    return moe_n16_adaptive_env_tri() == 1;
}

void metal_moe_n16_adaptive_set_override(int v) noexcept {
    g_override_moe_n16_adaptive.store(v, std::memory_order_relaxed);
}

bool metal_moe_n16_adaptive_enabled() noexcept {
    if (!metal_moe_n16_adaptive_flag_on()) return false;
    if (metal_detail::metal_force_m3_enabled()) return false;
    if (!metal_moe_a10_enabled()) return false;
    try {
        if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    } catch (...) {
        return false;
    }
    return moe_a10_n16_opt_ready();
}

void warm_moe_a10_pipelines() {
    if (!metal_moe_a10_enabled()) return;
    static const bool warmed_pipes = [] {
        const auto& src = metal_detail::moe_a10_source();
        std::string err;
        static constexpr const char* kKernels[] = {
            "poly_a10_moe_group_sort_desc",
            "poly_a10_moe_gu_direct_q4_K",
            "poly_a10_moe_gu_direct_q5_K",
            "poly_a10_moe_gu_direct_q6_K",
            "poly_a10_moe_dn_q4_K",
            "poly_a10_moe_dn_q5_K",
            "poly_a10_moe_dn_q6_K",
        };
        for (const char* k : kKernels) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err);
        }
        return true;
    }();
    (void) warmed_pipes;
    if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
        static const bool warmed_n8 = [] {
            const auto& src = metal_detail::moe_a10_source();
            std::string err;
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dn_n8_q6_K", err);
            return true;
        }();
        (void) warmed_n8;
    }
    if (metal_planar_moe_n16_enabled()) {
        if (metal_moe_n16_adaptive_flag_on() && !metal_detail::metal_force_m3_enabled()) {
            static const bool warmed_n16_opt = [] {
                const auto& src = metal_detail::moe_a10_n16_opt_source();
                std::string err;
                size_t ok_n = 0;
                for (const char* k : {"poly_a10_moe_gu_direct_n16_opt_q4_K", "poly_a10_moe_gu_direct_n16_opt_q5_K",
                                      "poly_a10_moe_dn_n16_opt_q5_K", "poly_a10_moe_dn_n16_opt_q6_K"}) {
                    if (strata::poly::metal_detail::pipeline(kN16OptLibName, src.c_str(), k, err) != nullptr) ++ok_n;
                }
                g_warmed_n16_opt_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
                return true;
            }();
            (void) warmed_n16_opt;
        } else {
            static const bool warmed_n16 = [] {
                const auto& src = metal_detail::moe_a10_n16_source();
                std::string err;
                size_t ok_n = 0;
                for (const char* k : {"poly_a10_moe_gu_direct_n16_q4_K", "poly_a10_moe_gu_direct_n16_q5_K",
                                      "poly_a10_moe_dn_n16_q5_K", "poly_a10_moe_dn_n16_q6_K"}) {
                    if (strata::poly::metal_detail::pipeline(kN16LibName, src.c_str(), k, err) != nullptr) ++ok_n;
                }
                g_warmed_n16_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
                return true;
            }();
            (void) warmed_n16;
        }
        if (metal_midbatch_a10_enabled() && !moe_n16_adaptive_explicitly_off()) {
            std::string err;
            metal_detail::warm_midbatch_a10_moe_pipelines(err);
        }
    }
    (void) moe_a10_scratch().ensure();
}

bool metal_moe_a10_fits(int gu_type, int d_type, int n_embd, int n_ff_exp, int n_tok, int n_used,
                        bool planar_moe_n16) noexcept {
    if (!metal_moe_a10_enabled()) return false;
    if (planar_moe_n16) {
        if ((gu_type != 12 && gu_type != 13) || (d_type != 13 && d_type != 14)) return false;
        if (!metal_moe_n16_adaptive_enabled() && !moe_a10_n16_ready()) return false;
    } else {
        if (!moe_a10_type_tag(gu_type) || !moe_a10_type_tag(d_type)) return false;
    }
    if (n_tok < metal_a10_small_n_moe_min_rows() || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_embd < 256 || (n_embd % 256) != 0) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    return true;
}

void metal_moe_a10_group_sort_desc(const int32_t* ids, int count, void* group_buf, void* stream) {
    if (!metal_moe_a10_enabled()) return;
    metal_detail::moe_a10_group_sort_desc_raw(ids, count, group_buf, stream);
}

bool metal_moe_a10_gu(int gu_type, const void* const* table, uint64_t up_off, const void* group_buf,
                      const void* x_h, int n_embd, int n_ff_exp, int n_tok, int n_used, void* stream,
                      bool planar_moe_n16) {
    if (!metal_moe_a10_enabled()) return false;
    if (planar_moe_n16) {
        if (gu_type != 12 && gu_type != 13) return false;
    } else if (!moe_a10_type_tag(gu_type)) {
        return false;
    }
    if (!table || !group_buf || !x_h || n_tok < 1 || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_embd < 256 || (n_embd % 256) != 0 || n_ff_exp < 256 || (n_ff_exp % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    if (planar_moe_n16 ? ((up_off & 15ULL) != 0ULL) : !moe_a10_offset_aligned(gu_type, up_off)) return false;

    auto& sc = moe_a10_scratch();
    if (!sc.ensure(stream) || !sc.mid_h) return false;
    return metal_detail::moe_a10_gu_direct_raw(gu_type, table, 0ULL, up_off, group_buf, x_h, sc.mid_h,
                                               n_embd, n_ff_exp, n_tok, int(rr), n_used, stream, planar_moe_n16);
}

bool metal_moe_a10_down(int d_type, const void* const* table, uint64_t down_off, const void* group_buf,
                        float* d_out, int n_ff_exp, int n_embd, int n_tok, int n_used, void* stream,
                        bool planar_q6_n8, bool planar_moe_n16) {
    if (!metal_moe_a10_enabled()) return false;
    if (planar_q6_n8 && planar_moe_n16) return false;
    if (planar_moe_n16) {
        if (d_type != 13 && d_type != 14) return false;
    } else if (!moe_a10_type_tag(d_type)) {
        return false;
    }
    if (!table || !group_buf || !d_out || n_tok < 1 || n_tok > metal_a10_max_decode_rows() || n_used < 1) return false;
    const int64_t rr = int64_t(n_tok) * int64_t(n_used);
    if (rr < 1 || rr > 256) return false;
    if (n_ff_exp < 256 || (n_ff_exp % 256) != 0 || n_embd < 256 || (n_embd % 256) != 0) return false;
    if (uint64_t(rr) * uint64_t(n_ff_exp) * 2ULL > kMidBytes) return false;
    if (planar_moe_n16) {
        if ((down_off & 15ULL) != 0ULL) return false;
    } else if (planar_q6_n8) {
        if (d_type != 14 || (down_off & 15ULL) != 0ULL) return false;
    } else if (!moe_a10_offset_aligned(d_type, down_off)) {
        return false;
    }

    auto& sc = moe_a10_scratch();
    if (!sc.ensure(stream) || !sc.mid_h) return false;
    return metal_detail::moe_a10_down_raw(d_type, table, down_off, group_buf, sc.mid_h, d_out,
                                          n_ff_exp, n_embd, int(rr), n_used, stream, planar_q6_n8, planar_moe_n16);
}

}  // namespace strata::poly
