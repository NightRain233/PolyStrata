// metal/src/poly/midbatch_a10.cpp - Apple10 Ultra mid-batch policy,
// lazy MSL library loaders, pipeline probes, and warmup helpers.
#include "midbatch_a10.hpp"
#include "launch.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/gpu/metal.hpp"

#include <atomic>
#include <cstdint>
#include <exception>
#include <string>

namespace strata::poly {
namespace {

std::atomic<int> g_override_midbatch_a10{-1};
std::atomic<bool> g_moe_pipelines_probed{false};
std::atomic<bool> g_dense_r48_pipelines_probed{false};
std::atomic<size_t> g_warmed_moe_pipelines{0};
std::atomic<size_t> g_warmed_dense_r48_pipelines{0};

}  // namespace

bool metal_midbatch_a10_enabled() noexcept {
    const int ov = g_override_midbatch_a10.load(std::memory_order_acquire);
    const bool flag_on = (ov >= 0) ? (ov != 0) : metal_planar_moe_n16_midbatch_flag_on();
    if (!flag_on) return false;
    bool m4_backend = false;
    try {
        m4_backend = (metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp);
    } catch (...) {
        return false;
    }
    return metal_detail::metal_midbatch_a10_policy_for(
        metal_detail::hw_topo(),
        metal_detail::metal_autotune_enabled(),
        flag_on,
        metal_detail::metal_force_m3_enabled(),
        m4_backend);
}

int midbatch_a10_simt_max_m(int n) noexcept {
    return (n >= 32 && n <= 64) ? 1 : 0;
}

void set_metal_midbatch_a10_override_for_test(int v) noexcept {
    g_override_midbatch_a10.store(v, std::memory_order_release);
}

namespace metal_detail {

const std::string& midbatch_a10_moe_source() {
    static const std::string src = read_source(STRATA_POLY_MIDBATCH_A10_MOE_SOURCE);
    return src;
}

const std::string& midbatch_a10_dense_r48_source() {
    static const std::string src = read_source(STRATA_POLY_MIDBATCH_A10_DENSE_R48_SOURCE);
    return src;
}

bool midbatch_a10_moe_ready() noexcept {
    if (!metal_midbatch_a10_enabled()) return false;
    static const bool ok = [] {
        g_moe_pipelines_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const auto& src = midbatch_a10_moe_source();
            auto ok_p = [&](const char* name, uint32_t min_th, bool fast_math) -> bool {
                auto* p = pipeline(kMidbatchMoeLibName, src.c_str(), name, err, fast_math);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_plan_fused_1tg_split_m32", 256u, false) &&
                   ok_p("poly_a10_moe_simt_gu_4sg_m1_q4_K", 128u, true) &&
                   ok_p("poly_a10_moe_simt_gu_4sg_m1_q5_K", 128u, true) &&
                   ok_p("poly_a10_moe_simt_dn_m1_q5_K", 64u, true) &&
                   ok_p("poly_a10_moe_simt_dn_m1_q6_K", 64u, true) &&
                   ok_p("poly_a10_moe_dn_n16_midbatch_tm16_q5_K", 64u, true) &&
                   ok_p("poly_a10_moe_dn_n16_midbatch_tm16_q6_K", 64u, true);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool midbatch_a10_dense_r48_ready() noexcept {
    if (!metal_midbatch_a10_enabled()) return false;
    static const bool ok = [] {
        g_dense_r48_pipelines_probed.store(true, std::memory_order_release);
        try {
            std::string err;
            const auto& src = midbatch_a10_dense_r48_source();
            auto* p_sg1 = pipeline(kMidbatchDenseR48LibName, src.c_str(),
                                   "poly_a10_b64_1x48_k64_sg1", err, /*fast_math=*/true);
            auto* p_k8 = pipeline(kMidbatchDenseR48LibName, src.c_str(),
                                  "poly_a10_b64_1x48_k8", err, /*fast_math=*/true);
            return p_sg1 != nullptr && p_k8 != nullptr &&
                   gpu::metal::max_threads(p_sg1) >= 32u &&
                   gpu::metal::max_threads(p_k8) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

void warm_midbatch_a10_moe_pipelines(std::string& err) {
    if (!metal_midbatch_a10_enabled()) return;
    static const bool warmed = [&] {
        g_moe_pipelines_probed.store(true, std::memory_order_release);
        try {
            const auto& src = midbatch_a10_moe_source();
            size_t ok_n = 0;
            if (pipeline(kMidbatchMoeLibName, src.c_str(),
                         "poly_a10_moe_plan_fused_1tg_split_m32", err, false) != nullptr) {
                ++ok_n;
            }
            for (const char* k : {"poly_a10_moe_simt_gu_4sg_m1_q4_K",
                                  "poly_a10_moe_simt_gu_4sg_m1_q5_K",
                                  "poly_a10_moe_simt_dn_m1_q5_K",
                                  "poly_a10_moe_simt_dn_m1_q6_K",
                                  "poly_a10_moe_dn_n16_midbatch_tm16_q5_K",
                                  "poly_a10_moe_dn_n16_midbatch_tm16_q6_K"}) {
                if (pipeline(kMidbatchMoeLibName, src.c_str(), k, err, true) != nullptr) ++ok_n;
            }
            g_warmed_moe_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
        } catch (const std::exception& ex) {
            err = ex.what();
        } catch (...) {
            err = "midbatch_a10 warmup failed";
        }
        return true;
    }();
    (void) warmed;
}

void warm_midbatch_a10_dense_r48_pipelines(std::string& err) {
    if (!metal_midbatch_a10_enabled()) return;
    static const bool warmed = [&] {
        g_dense_r48_pipelines_probed.store(true, std::memory_order_release);
        try {
            const auto& src = midbatch_a10_dense_r48_source();
            size_t ok_n = 0;
            for (const char* k : {"poly_a10_b64_1x48_k64_sg1", "poly_a10_b64_1x48_k8"}) {
                if (pipeline(kMidbatchDenseR48LibName, src.c_str(), k, err, true) != nullptr) ++ok_n;
            }
            g_warmed_dense_r48_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
        } catch (const std::exception& ex) {
            err = ex.what();
        } catch (...) {
            err = "midbatch_a10 warmup failed";
        }
        return true;
    }();
    (void) warmed;
}

size_t midbatch_a10_warmed_moe_pipelines_for_test() noexcept {
    return g_warmed_moe_pipelines.load(std::memory_order_relaxed);
}

size_t midbatch_a10_warmed_dense_r48_pipelines_for_test() noexcept {
    return g_warmed_dense_r48_pipelines.load(std::memory_order_relaxed);
}

bool midbatch_a10_moe_pipelines_probed_for_test() noexcept {
    return g_moe_pipelines_probed.load(std::memory_order_acquire);
}

bool midbatch_a10_dense_r48_pipelines_probed_for_test() noexcept {
    return g_dense_r48_pipelines_probed.load(std::memory_order_acquire);
}

}  // namespace metal_detail
}  // namespace strata::poly
