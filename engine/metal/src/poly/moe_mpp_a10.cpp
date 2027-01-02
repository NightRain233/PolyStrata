// metal/src/poly/moe_mpp_a10.cpp - Apple10 Metal 4 Prefill Routed MoE On-the-Fly MPP v2:
// STRATA_METAL_PREFILL_A10_MOE switch, zero-sync lazy scratch,
// and 256-thread (SG=8) 8 x execution_simdgroup dispatch orchestration:
//   mode=1: Zero-Gather FP16 (gu_f16_tg 16 KiB + down_f16 8 KiB, M_CAP=128)
//   mode=2: Unpadded-Gather dev x tg FP16 (default; gather_unpadded + gu_f16_dev 16 KiB sG+sU + down_f16 8 KiB, M_CAP=128)
//   mode=3: Opt-in SLC-Tiled 0-Barrier Per-Row INT8 + 128x64 execution_simdgroups<4> NAX (M_CAP=128, 0 extra VRAM)
//   mode=4: Opt-in SLC-Hot Persistent M_CAP=64 Per-Row INT8 + static-K 16/32/64x64 NAX + coalesced epilogue (<= mode=3 VRAM)
#include "moe_mpp_a10.hpp"
#include "direct_i8_a10.hpp"
#include "gr_mpp_i8.hpp"
#include "hw_topo.hpp"
#include "launch.hpp"
#include "midbatch_a10.hpp"
#include "moe_prof_bytes.hpp"
#include "poly_env.hpp"
#include "poly_prof.hpp"
#include "quantized.hpp"
#include "repack.hpp"
#include "strata/gpu/metal.hpp"
#include "strata/quant/types.hpp"
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cerrno>
#include <cstddef>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace strata::poly {
namespace {

constexpr const char* kLibName = "poly_moe_mpp_a10";
constexpr const char* kN16LibName = "poly_moe_mpp_a10_n16";
constexpr const char* kQ2LibName = "poly_moe_mpp_a10_q2";

std::atomic<int> g_override_mode{-1};
std::atomic<int> g_override_q3{-1};
std::atomic<int> g_override_gu_f16_tn16{-1};
std::atomic<int> g_override_gu_f16_k256{-1};
std::atomic<int> g_q2_gu_tn16_ready_state{0};      // 0=unprobed, 1=ready, -1=failed
std::atomic<int> g_q2_gu_tn16_k256_ready_state{0}; // 0=unprobed, 1=ready, -1=failed
std::mutex g_q2_gu_tn16_mu;

int parse_prefill_a10_moe_env() noexcept {
    const char* raw = strata::poly::env::env_nonempty_str("STRATA_METAL_PREFILL_A10_MOE");
    if (!raw) return -1;
    std::string s(raw);
    for (char& ch : s) ch = static_cast<char>(std::tolower(static_cast<unsigned char>(ch)));
    if (s == "0" || s == "off" || s == "false" || s == "no") return 0;
    if (s == "1" || s == "on" || s == "true" || s == "yes" || s == "tg" || s == "nogather") return 1;
    if (s == "2" || s == "dev" || s == "gather") return 2;
    if (s == "3" || s == "i8" || s == "int8") return 3;
    if (s == "4" || s == "i8v4" || s == "slc4") return 4;
    return 0;
}

int env_prefill_a10_moe_mode() noexcept {
    static const int val = parse_prefill_a10_moe_env();
    return val;
}

int env_prefill_a10_moe_q3() noexcept {
    static const int val = strata::poly::env::env_tri("STRATA_METAL_PREFILL_A10_MOE_Q3");
    return val;
}

bool q3_flag_enabled() noexcept {
    const int ov = g_override_q3.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    const int env = env_prefill_a10_moe_q3();
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().prefill_a10;
}

bool a10_moe_is_q2_type(int t) noexcept {
    return t == 10 || t == 16 || t == 17 || t == 22;
}

int env_moe_gu_f16_tn16() noexcept {
    static const int val = metal_detail::parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_TN16");
    return val;
}

bool gu_f16_tn16_flag_on_impl() noexcept {
    const int ov = g_override_gu_f16_tn16.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    const int env = env_moe_gu_f16_tn16();
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().moe_gu_f16_tn16;
}

int env_moe_gu_f16_k256() noexcept {
    static const int val = metal_detail::parse_optional_bool_env("STRATA_METAL_MOE_GU_F16_K256");
    return val;
}

bool gu_f16_k256_flag_on_impl() noexcept {
    const int ov = g_override_gu_f16_k256.load(std::memory_order_acquire);
    if (ov >= 0) return ov != 0;
    const int env = env_moe_gu_f16_k256();
    if (env >= 0) return env != 0;
    return metal_detail::metal_tier_defaults_now().moe_gu_f16_k256;
}

bool a10_moe_gu_tn16_type_supported(int t) noexcept {
    return t == 8 || t == 12 || t == 13 || t == 14;
}

const char* a10_moe_type_tag(int t, bool allow_q3) noexcept {
    switch (t) {
    case 8:  return "q8_0";
    case 12: return "q4_K";
    case 13: return "q5_K";
    case 14: return "q6_K";
    case 10: return allow_q3 ? "q2_K"    : nullptr;
    case 11: return allow_q3 ? "q3_K"    : nullptr;
    case 16: return allow_q3 ? "iq2_xxs" : nullptr;
    case 17: return allow_q3 ? "iq2_xs"  : nullptr;
    case 18: return allow_q3 ? "iq3_xxs" : nullptr;
    case 21: return allow_q3 ? "iq3_s"   : nullptr;
    case 22: return allow_q3 ? "iq2_s"   : nullptr;
    case 23: return allow_q3 ? "iq4_xs"  : nullptr;
    default: return nullptr;
    }
}

bool a10_moe_off_aligned(int type, size_t off) noexcept {
    if (type == 12 || type == 13) return (off & 15ULL) == 0ULL;
    if (type == 23)               return (off & 7ULL) == 0ULL;
    if (type == 8 || type == 14 || type == 10 || type == 11 ||
        type == 16 || type == 17 || type == 18 || type == 21 || type == 22) {
        return (off & 1ULL) == 0ULL;
    }
    return false;
}

bool a10_moe_shape_fits(int gu_type, int d_type, int n_expert, int n_embd, int n_ff, bool allow_q3) noexcept {
    if (!a10_moe_type_tag(gu_type, allow_q3) || !a10_moe_type_tag(d_type, allow_q3)) return false;
    if (n_expert <= 0 || n_expert > 1024) return false;
    if (n_embd < 256 || (n_embd % 256) != 0) return false;
    if (n_ff < 256 || (n_ff % 256) != 0) return false;
    return true;
}

bool is_small_mem_mac() noexcept {
    static const bool small = [] {
        gpu::DeviceProp prop{};
        return gpu::get_device_properties(&prop, 0) == gpu::kSuccess &&
               prop.totalGlobalMem <= (size_t(24) << 30);
    }();
    return small;
}

bool moe_mpp_a10_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_plan_scan_v2", err, false) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_combine_f16", err, false) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gu_f16_tg_q4_K", err, true) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gu_f16_dev_q4_K", err, true) != nullptr &&
                   strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q4_K", err, true) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_q6_n8_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            return strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q6_K_n8", err, true) != nullptr;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_gu_tn16_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
                const std::string kn = std::string("poly_a10_moe_gu_f16_dev_tn16_") + t;
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kn.c_str(), err, true);
                if (!p || gpu::metal::max_threads(p) < 64u) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_gu_tn16_k256_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto* pp = strata::poly::metal_detail::pipeline(
                kLibName, src.c_str(), "poly_a10_moe_plan_fused_1tg", err, false);
            if (!pp || gpu::metal::max_threads(pp) < 256u) return false;
            for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
                const std::string kn = std::string("poly_a10_moe_gu_f16_dev_tn16_k256_") + t;
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kn.c_str(), err, true);
                if (!p || gpu::metal::max_threads(p) < 128u) return false;
            }
            return true;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_i8_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto ok_p = [&](const char* name, uint32_t min_th, bool fast_math) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), name, err, fast_math);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_plan_scan_slc", 1024u, false) &&
                   ok_p("poly_a10_moe_gather_unpadded_i8_row_f32", 256u, false) &&
                   ok_p("poly_a10_moe_gather_unpadded_i8_row_h16", 256u, false) &&
                   ok_p("poly_a10_moe_swiglu_i8_row", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_gu_q4_K", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_dn_q4_K", 256u, false) &&
                   ok_p("poly_a10_moe_gemm_i8_slc_gu", 128u, true) &&
                   ok_p("poly_a10_moe_gemm_i8_slc_dn", 128u, true);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_i8_q6_n8_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_q6_n8_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dq_i8_row_dn_q6_K_n8", err, false);
            return p != nullptr && gpu::metal::max_threads(p) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_i8_v4_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto ok_p = [&](const char* name, uint32_t min_th, bool fast_math) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), name, err, fast_math);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_plan_hist_v2", 512u, false) &&
                   ok_p("poly_a10_moe_plan_place_v2", 512u, false) &&
                   ok_p("poly_a10_moe_plan_scan_slc4", 1024u, false) &&
                   ok_p("poly_a10_moe_gather_unpadded_i8_row_f32", 256u, false) &&
                   ok_p("poly_a10_moe_gather_unpadded_i8_row_h16", 256u, false) &&
                   ok_p("poly_a10_moe_swiglu_i8_row_v4", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_gu_q4_K", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_gu_q5_K_v4", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_dn_q4_K", 256u, false) &&
                   ok_p("poly_a10_moe_dq_i8_row_dn_q5_K_v4", 256u, false) &&
                   ok_p("poly_a10_moe_gemm_i8_slc4_k512", 128u, true) &&
                   ok_p("poly_a10_moe_gemm_i8_slc4_k2048", 128u, true) &&
                   ok_p("poly_a10_moe_gemm_i8_slc4_dyn", 128u, true);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_i8_v4_q6_n8_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_q6_n8_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dq_i8_row_dn_q6_K_n8_v4", err, false);
            return p != nullptr && gpu::metal::max_threads(p) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_copy_gather_ready() noexcept {
    static const bool ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_source();
            auto ok_p = [&](const char* name) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kLibName, src.c_str(), name, err, false);
                return p != nullptr && gpu::metal::max_threads(p) >= 256u;
            };
            return ok_p("poly_a10_moe_quant_xn_i8_row_f32") &&
                   ok_p("poly_a10_moe_quant_xn_i8_row_h16") &&
                   ok_p("poly_a10_moe_gather_unpadded_i8_copy");
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool a10_moe_n16_types_supported(int gu_type, int d_type) noexcept {
    return (gu_type == 12 || gu_type == 13) && (d_type == 13 || d_type == 14);
}

bool moe_mpp_a10_n16_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_n16_source();
            auto ok_p = [&](const char* name, uint32_t min_th, bool fast_math) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kN16LibName, src.c_str(), name, err, fast_math);
                return p != nullptr && gpu::metal::max_threads(p) >= min_th;
            };
            return ok_p("poly_a10_moe_plan_fused_1tg_m32", 256u, false) &&
                   ok_p("poly_a10_moe_plan_scan_v2_m32", 1024u, false) &&
                   ok_p("poly_a10_moe_gu_f16_n16_ks_q4_K", 128u, true) &&
                   ok_p("poly_a10_moe_gu_f16_n16_ks_q5_K", 128u, true) &&
                   ok_p("poly_a10_moe_gu_f16_n16_n32_q4_K", 128u, true) &&
                   ok_p("poly_a10_moe_gu_f16_n16_n32_q5_K", 128u, true) &&
                   ok_p("poly_a10_moe_dn_f16_n16_2sg_q5_K", 64u, true) &&
                   ok_p("poly_a10_moe_dn_f16_n16_2sg_q6_K", 64u, true) &&
                   ok_p("poly_a10_moe_dn_f16_n16_4sg_q5_K", 128u, true) &&
                   ok_p("poly_a10_moe_dn_f16_n16_4sg_q6_K", 128u, true);
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_i8_n16_ready() noexcept {
    static const bool ok = [] {
        try {
            if (!moe_mpp_a10_n16_ready()) return false;
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_n16_source();
            auto ok_p = [&](const char* name) -> bool {
                auto* p = strata::poly::metal_detail::pipeline(kN16LibName, src.c_str(), name, err, false);
                return p != nullptr && gpu::metal::max_threads(p) >= 256u;
            };
            return ok_p("poly_a10_moe_dq_i8_row_gu_q4_K_n16") &&
                   ok_p("poly_a10_moe_dq_i8_row_gu_q5_K_n16_v4") &&
                   ok_p("poly_a10_moe_dq_i8_row_dn_q5_K_n16_v4") &&
                   ok_p("poly_a10_moe_dq_i8_row_dn_q6_K_n16_v4");
        } catch (...) {
            return false;
        }
    }();
    return ok;
}

bool moe_mpp_a10_q2_gu_tn16_ready(void* stream) noexcept {
    const int st = g_q2_gu_tn16_ready_state.load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    if (stream && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    std::lock_guard<std::mutex> lk(g_q2_gu_tn16_mu);
    const int st2 = g_q2_gu_tn16_ready_state.load(std::memory_order_relaxed);
    if (st2 != 0) return st2 > 0;
    if (stream && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    bool ok = false;
    try {
        std::string err;
        const auto& src = metal_detail::moe_mpp_a10_q2_source();
        ok = true;
        for (const char* t : {"q2_K", "iq2_xxs", "iq2_xs", "iq2_s"}) {
            const std::string kn = std::string("poly_a10_moe_gu_f16_dev_tn16_") + t;
            auto* p = strata::poly::metal_detail::pipeline(kQ2LibName, src.c_str(), kn.c_str(), err, true);
            if (!p || gpu::metal::max_threads(p) < 64u) { ok = false; break; }
        }
    } catch (...) {
        ok = false;
    }
    g_q2_gu_tn16_ready_state.store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

bool moe_mpp_a10_q2_gu_tn16_k256_ready(void* stream) noexcept {
    const int st = g_q2_gu_tn16_k256_ready_state.load(std::memory_order_acquire);
    if (st != 0) return st > 0;
    if (stream && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    std::lock_guard<std::mutex> lk(g_q2_gu_tn16_mu);
    const int st2 = g_q2_gu_tn16_k256_ready_state.load(std::memory_order_relaxed);
    if (st2 != 0) return st2 > 0;
    if (stream && gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    bool ok = false;
    try {
        std::string err;
        const auto& base_src = metal_detail::moe_mpp_a10_source();
        auto* pp = strata::poly::metal_detail::pipeline(
            kLibName, base_src.c_str(), "poly_a10_moe_plan_fused_1tg", err, false);
        ok = (pp != nullptr && gpu::metal::max_threads(pp) >= 256u);
        if (ok) {
            const auto& q2_src = metal_detail::moe_mpp_a10_q2_source();
            for (const char* t : {"q2_K", "iq2_xxs", "iq2_xs", "iq2_s"}) {
                const std::string kn = std::string("poly_a10_moe_gu_f16_dev_tn16_k256_") + t;
                auto* p = strata::poly::metal_detail::pipeline(kQ2LibName, q2_src.c_str(), kn.c_str(), err, true);
                if (!p || gpu::metal::max_threads(p) < 128u) { ok = false; break; }
            }
        }
    } catch (...) {
        ok = false;
    }
    g_q2_gu_tn16_k256_ready_state.store(ok ? 1 : -1, std::memory_order_release);
    return ok;
}

bool moe_mpp_a10_q2_ready(int mode) noexcept {
    static const bool f16_ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_q2_source();
            auto* ptg = strata::poly::metal_detail::pipeline(kQ2LibName, src.c_str(), "poly_a10_moe_gu_f16_tg_iq2_xs", err, true);
            auto* p0 = strata::poly::metal_detail::pipeline(kQ2LibName, src.c_str(), "poly_a10_moe_gu_f16_dev_iq2_xs", err, true);
            auto* p1 = strata::poly::metal_detail::pipeline(kQ2LibName, src.c_str(), "poly_a10_moe_down_f16_iq2_s", err, true);
            return ptg != nullptr && gpu::metal::max_threads(ptg) >= 256u &&
                   p0 != nullptr && gpu::metal::max_threads(p0) >= 256u &&
                   p1 != nullptr && gpu::metal::max_threads(p1) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    if (!f16_ok) return false;
    if (mode != 3 && mode != 4) return true;
    static const bool i8_ok = [] {
        try {
            std::string err;
            const auto& src = metal_detail::moe_mpp_a10_q2_source();
            auto* p0 = strata::poly::metal_detail::pipeline(kQ2LibName, src.c_str(), "poly_a10_moe_dq_i8_row_gu_iq2_xs", err, false);
            auto* p1 = strata::poly::metal_detail::pipeline(kQ2LibName, src.c_str(), "poly_a10_moe_dq_i8_row_dn_iq2_s", err, false);
            return p0 != nullptr && gpu::metal::max_threads(p0) >= 256u &&
                   p1 != nullptr && gpu::metal::max_threads(p1) >= 256u;
        } catch (...) {
            return false;
        }
    }();
    return i8_ok;
}

static size_t align256(size_t n) noexcept { return (n + 255ULL) & ~255ULL; }

// Lazily allocated prefill-only device scratch. Growth retires prior slabs without freeing them mid-flight
// (protecting concurrent readers/leases), and release() synchronizes and frees all slabs once active_leases == 0.
struct MoeMppA10Scratch {
    std::mutex mu;
    void* buf = nullptr;
    size_t bytes = 0;
    std::vector<std::pair<void*, size_t>> retired;
    size_t retired_bytes = 0;
    bool has_sole_stream = false;
    void* sole_stream = nullptr;
    bool multi_stream = false;
    uint32_t active_leases = 0;
    uint32_t deferred_leases = 0;
    std::atomic<size_t> alloc_bytes{0};

    struct Lease {
        MoeMppA10Scratch* store = nullptr;
        void* ptr = nullptr;
        Lease() = default;
        Lease(MoeMppA10Scratch* st, void* p) noexcept : store(st), ptr(p) {}
        Lease(const Lease&) = delete;
        Lease& operator=(const Lease&) = delete;
        Lease(Lease&& o) noexcept : store(o.store), ptr(o.ptr) {
            o.store = nullptr;
            o.ptr = nullptr;
        }
        Lease& operator=(Lease&& o) noexcept {
            if (this != &o) {
                reset();
                store = o.store;
                ptr = o.ptr;
                o.store = nullptr;
                o.ptr = nullptr;
            }
            return *this;
        }
        void reset() noexcept {
            if (store && ptr) store->end_lease();
            store = nullptr;
            ptr = nullptr;
        }
        ~Lease() { reset(); }
        explicit operator bool() const noexcept { return ptr != nullptr; }
    };

    ~MoeMppA10Scratch() {
        if (buf || !retired.empty()) {
            gpu::device_synchronize();
            if (buf) gpu::free_device(buf);
            for (const auto& r : retired) gpu::free_device(r.first);
        }
    }

    void end_lease() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (active_leases > 0) --active_leases;
    }

    void promote_to_deferred(Lease& lease) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (lease.store == this && lease.ptr != nullptr) {
            ++deferred_leases;
            lease.store = nullptr;
            lease.ptr = nullptr;
        }
    }

    void end_deferred_lease() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (deferred_leases > 0) --deferred_leases;
        if (active_leases > 0) --active_leases;
    }

    bool has_deferred_leases() noexcept {
        std::lock_guard<std::mutex> lk(mu);
        return deferred_leases > 0;
    }

    static void release_deferred_lease(void* ctx) noexcept {
        if (ctx) static_cast<MoeMppA10Scratch*>(ctx)->end_deferred_lease();
    }

    void free_retired_locked() {
        for (const auto& r : retired) gpu::free_device(r.first);
        retired.clear();
        retired_bytes = 0;
    }

    Lease ensure_leased(size_t need, void* stream, bool reject_if_deferred = false) {
        std::lock_guard<std::mutex> lk(mu);
        if (reject_if_deferred && (deferred_leases > 0 || active_leases > 0)) {
            return {};
        }
        if (!multi_stream) {
            if (!has_sole_stream) {
                has_sole_stream = true;
                sole_stream = stream;
            } else if (sole_stream != stream) {
                multi_stream = true;
            }
        }
        if (deferred_leases == 0 && need <= bytes && buf) {
            ++active_leases;
            return Lease{this, buf};
        }
        const size_t exact = align256(need);
        const size_t prev_bytes = bytes;
        size_t grow = (exact > prev_bytes)
            ? std::max<size_t>(exact, prev_bytes * size_t(2))
            : exact;
        void* next = nullptr;
        if (gpu::malloc_device_raw(&next, grow) != gpu::kSuccess) {
            if (grow > exact) {
                grow = exact;
                if (gpu::malloc_device_raw(&next, grow) != gpu::kSuccess) return {};
            } else {
                return {};
            }
        }
        if (buf) {
            retired.emplace_back(buf, bytes);
            retired_bytes += bytes;
        }
        buf = next;
        bytes = grow;
        alloc_bytes.store(bytes + retired_bytes, std::memory_order_release);
        ++active_leases;
        return Lease{this, buf};
    }

    void release(void* stream) noexcept {
        std::lock_guard<std::mutex> lk(mu);
        if (active_leases > 0) return;
        if (!buf && retired.empty()) return;
        if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return;
        if (multi_stream || (has_sole_stream && sole_stream != stream)) {
            gpu::device_synchronize();
        } else {
            gpu::stream_synchronize(static_cast<gpu::Stream>(stream));
        }
        if (buf) {
            gpu::free_device(buf);
            buf = nullptr;
            bytes = 0;
        }
        if (!retired.empty()) free_retired_locked();
        has_sole_stream = false;
        sole_stream = nullptr;
        multi_stream = false;
        alloc_bytes.store(0, std::memory_order_release);
    }
};

MoeMppA10Scratch& moe_mpp_a10_scratch() {
    static MoeMppA10Scratch s;
    return s;
}

struct MoeA10PlanArgs {
    const void* p[8]{};
    uint32_t n_ent = 0;
    uint32_t topk = 0;
    uint32_t n_expert = 0;
    uint32_t n_blocks = 0;
    uint32_t block_th = 256;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeA10PlanArgs) == 88);

struct MoeA10PlanSlcArgs {
    const void* p[10]{}; // 0:ids, 1:bcnt, 2:boff, 3:eoff, 4:tiles, 5:meta, 6:srt_tok, 7:pos, 8:ecnt, 9:chunk_meta
    uint32_t n_ent = 0;
    uint32_t topk = 0;
    uint32_t n_expert = 0;
    uint32_t n_blocks = 0;
    uint32_t block_th = 256;
    uint32_t e_chunk = 1;
};
static_assert(sizeof(MoeA10PlanSlcArgs) == 104);

struct MoeA10PlanSplitArgs {
    const void* p[6]{}; // 0:ids, 1:nax_tiles, 2:simt_tiles, 3:meta, 4:srt_tok, 5:pos
    uint32_t n_ent = 0;
    uint32_t topk = 0;
    uint32_t n_expert = 0;
    uint32_t simt_max_m = 0;
    uint32_t gu_nax_gx = 0;
    uint32_t dn_nax_gx = 0;
    uint32_t gu_simt_gx = 0;
    uint32_t dn_simt_gx = 0;
};
static_assert(sizeof(MoeA10PlanSplitArgs) == 80);
static_assert(offsetof(MoeA10PlanSplitArgs, p) == 0);
static_assert(offsetof(MoeA10PlanSplitArgs, n_ent) == 48);
static_assert(offsetof(MoeA10PlanSplitArgs, topk) == 52);
static_assert(offsetof(MoeA10PlanSplitArgs, n_expert) == 56);
static_assert(offsetof(MoeA10PlanSplitArgs, simt_max_m) == 60);
static_assert(offsetof(MoeA10PlanSplitArgs, gu_nax_gx) == 64);
static_assert(offsetof(MoeA10PlanSplitArgs, dn_nax_gx) == 68);
static_assert(offsetof(MoeA10PlanSplitArgs, gu_simt_gx) == 72);
static_assert(offsetof(MoeA10PlanSplitArgs, dn_simt_gx) == 76);

struct MoeA10CvtArgs {
    const void* p[4]{};
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(MoeA10CvtArgs) == 48);

struct MoeA10CvtI8Args {
    const void* p[5]{};
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(MoeA10CvtI8Args) == 56);

struct MoeA10QuantXnI8Args {
    const void* p[3]{}; // 0:src (f32 or h16), 1:xn_i8, 2:xn_s
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(MoeA10QuantXnI8Args) == 40);

struct MoeA10GatherI8CopyArgs {
    const void* p[6]{}; // 0:meta, 1:srt_tok, 2:src_i8, 3:src_s, 4:dst_i8, 5:dst_s
    uint32_t rows = 0;
    uint32_t cols = 0;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(MoeA10GatherI8CopyArgs) == 64);

struct MoeA10MppArgs {
    const void* p[6]{};
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    uint32_t gu_row = 0;
    uint32_t d_row = 0;
    uint32_t n_embd = 0;
    uint32_t n_ff = 0;
    float clamp_limit = 0.0f;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeA10MppArgs) == 88);

struct MoeA10DqSlcArgs {
    const void* p[4]{}; // 0:table, 1:ecnt, 2:w_i8, 3:ws
    uint64_t up_off = 0;
    uint64_t down_off = 0;
    uint32_t row_bytes = 0;
    uint32_t n_expert = 0;
    uint32_t e_begin = 0;
    uint32_t nr = 0;
    uint32_t nc = 0;
    uint32_t n_ff = 0;
};
static_assert(sizeof(MoeA10DqSlcArgs) == 72);

struct MoeA10GemmSlcArgs {
    const void* p[7]{}; // 0:x_i8, 1:w_i8, 2:xs, 3:ws, 4:out_h, 5:tiles, 6:chunk_meta
    uint32_t nr = 0;
    uint32_t nc = 0;
    uint32_t chunk_idx = 0;
    uint32_t pad = 0;
};
static_assert(sizeof(MoeA10GemmSlcArgs) == 72);

struct MoeA10GemmSlc4Args {
    const void* p[7]{}; // 0:x_i8, 1:w_i8, 2:xs, 3:ws, 4:out_h, 5:tiles, 6:chunk_meta
    uint32_t nr = 0;
    uint32_t nc = 0;
    uint32_t chunk_idx = 0;
    uint32_t e_begin = 0;
    uint32_t grid_y = 1;
    uint32_t chunk_cnt = 1;
};
static_assert(sizeof(MoeA10GemmSlc4Args) == 80);

struct MoeA10SwigluI8Args {
    const void* p[4]{}; // 0:meta, 1:gu_h, 2:hs_i8, 3:hs_s
    uint32_t n_ff = 0;
    float clamp_limit = 0.0f;
    uint32_t pad0 = 0;
    uint32_t pad1 = 0;
};
static_assert(sizeof(MoeA10SwigluI8Args) == 48);

struct MoeA10CombineArgs {
    const void* p[4]{};
    uint32_t n_tok = 0;
    uint32_t n_embd = 0;
    uint32_t topk = 0;
    uint32_t add_to_out = 1;
};
static_assert(sizeof(MoeA10CombineArgs) == 48);

struct SlcChunkCfg {
    int e_chunk = 0;
    int dn_k = 1;         // mode=4 only: ec_dn = e_chunk * dn_k (1 keeps mode=3 and default mode=4 identical)
    int n_slots = 0;      // 2 = ping-pong double-buffered DQ/GEMM overlap; 1 = single-buffered
    size_t gu_slot_b = 0; // exact 256B-aligned bytes per GU weight slot (w_i8 + ws)
    size_t dn_slot_b = 0; // exact 256B-aligned bytes per Down weight slot (w_i8 + ws)
    int e_chunk_dn() const noexcept { return e_chunk * std::max(1, dn_k); }
};

struct ChunkLayout {
    int eff_mode = 2;     // 1, 2, 3, or 4 (mode=3/4 fall back to eff_mode=2 on small/ineligible chunks)
    SlcChunkCfg slc{};    // eff_mode=3/4 only: e_chunk, n_slots (1 or 2), slot byte strides
    uint32_t n_ent = 0;
    uint32_t block_th = 256;
    uint32_t n_blocks = 0;
    uint32_t max_tiles = 0;
    uint32_t max_simt_tiles = 0;
    size_t bcnt_b = 0;
    size_t boff_b = 0;
    size_t eoff_b = 0;
    size_t ecnt_b = 0;  // eff_mode=3/4 only: uint32_t[n_expert]
    size_t tiles_b = 0;
    size_t simt_tiles_b = 0;
    size_t cmeta_b = 0; // eff_mode=3: uint2[n_expert]; eff_mode=4: uint2[n_chunks]
    size_t meta_b = 0;
    size_t stok_b = 0;
    size_t pos_b = 0;
    size_t x_buf_b = 0; // mode=1: xn_h (0 if xn_h_pre); mode=2: xs_h; mode=3/4: xs_i8 (aliased as w_dn during Down)
    size_t xs_s_b = 0;  // eff_mode=3/4 only: per-row activation scales for xs_i8
    size_t hs_b = 0;    // mode=1,2: hs_h; mode=3/4: hs_i8 (mode=4: [hs..ye_h+(ye_h_b-gu_h_b)) aliased as w_gu)
    size_t hs_s_b = 0;  // eff_mode=3/4 only: per-row activation scales for hs_i8
    size_t ye_h_b = 0;  // mode=3: [0..gu_h_b)=gu_h; mode=4: [ye_h_b-gu_h_b..ye_h_b)=gu_h; overwritten by Down -> ye_h
    size_t gu_h_b = 0;  // eff_mode=3/4 only: align256(n_ent * 2 * n_ff * 2)
    size_t total_b = 0;
};

constexpr int kDefaultSlcMinRows = 2560;
std::atomic<int> g_slc_min_n_override{-1};
std::atomic<int> g_slc4_max_ec_override{0};
std::atomic<int> g_slc4_dn_k_override{0};

SlcChunkCfg compute_slc_plan(int n_expert, int n_used, int n_embd, int n_ff, int n) noexcept {
    SlcChunkCfg cfg{};
    const int ov = g_slc_min_n_override.load(std::memory_order_acquire);
    const int min_n = (ov >= 0) ? ov : kDefaultSlcMinRows;
    if (n < min_n) return cfg;
    if ((2 * n_ff) >= n_embd) return cfg;
    if (((2 * n_ff) % 64) != 0 || (n_embd % 256) != 0 || (n_ff % 256) != 0) return cfg;
    const size_t n_ent    = size_t(int64_t(n) * int64_t(n_used));
    const size_t xs_i8_b  = align256(n_ent * size_t(n_embd));
    const size_t ye_h_b   = align256(n_ent * size_t(n_embd) * sizeof(uint16_t));
    const size_t gu_h_b   = align256(n_ent * size_t(2 * n_ff) * sizeof(uint16_t));
    const size_t avail_gu = (ye_h_b > gu_h_b) ? (ye_h_b - gu_h_b) : 0ULL;
    const size_t avail_dn = xs_i8_b;
    auto gu_need = [&](int ec) -> size_t {
        return align256(size_t(ec) * size_t(2 * n_ff) * size_t(n_embd)) +
               align256(size_t(ec) * size_t(2 * n_ff) * sizeof(float));
    };
    auto dn_need = [&](int ec) -> size_t {
        return align256(size_t(ec) * size_t(n_embd) * size_t(n_ff)) +
               align256(size_t(ec) * size_t(n_embd) * sizeof(float));
    };
    const size_t exp_gu_b = gu_need(1);
    const size_t exp_dn_b = dn_need(1);

    // 1. Prefer ping-pong double-buffered (n_slots = 2) so DQ(c+1) overlaps concurrently with GEMM(c).
    constexpr int kMaxDoubleBufChunk = 12;
    if (avail_gu >= 2ULL * exp_gu_b && avail_dn >= 2ULL * exp_dn_b) {
        int ec = std::min({kMaxDoubleBufChunk, n_expert,
                           int((avail_gu / 2ULL) / exp_gu_b), int((avail_dn / 2ULL) / exp_dn_b)});
        while (ec > 0) {
            const size_t gsb = gu_need(ec);
            const size_t dsb = dn_need(ec);
            if (2ULL * gsb <= avail_gu && 2ULL * dsb <= avail_dn) {
                cfg.e_chunk   = ec;
                cfg.n_slots   = 2;
                cfg.gu_slot_b = gsb;
                cfg.dn_slot_b = dsb;
                return cfg;
            }
            --ec;
        }
    }

    // 2. Fallback to single-buffered (n_slots = 1) when only 1 slot fits (e.g. n=256).
    if (avail_gu >= exp_gu_b && avail_dn >= exp_dn_b) {
        int ec = std::min({16, n_expert, int(avail_gu / exp_gu_b), int(avail_dn / exp_dn_b)});
        while (ec > 0) {
            const size_t gsb = gu_need(ec);
            const size_t dsb = dn_need(ec);
            if (gsb <= avail_gu && dsb <= avail_dn) {
                cfg.e_chunk   = ec;
                cfg.n_slots   = 1;
                cfg.gu_slot_b = gsb;
                cfg.dn_slot_b = dsb;
                return cfg;
            }
            --ec;
        }
    }
    return cfg;
}

bool iequals_ascii(const char* raw, const char* lit) noexcept {
    if (!raw) return false;
    for (size_t i = 0;; ++i) {
        unsigned char a = static_cast<unsigned char>(raw[i]);
        unsigned char b = static_cast<unsigned char>(lit[i]);
        if (a >= 'A' && a <= 'Z') a = static_cast<unsigned char>(a - 'A' + 'a');
        if (a != b) return false;
        if (b == 0) return true;
    }
}

int parse_strict_range_int(const char* raw, int lo, int hi) noexcept {
    if (!raw || !*raw) return 0;
    if (std::isspace(static_cast<unsigned char>(raw[0])) || raw[0] == '-' || raw[0] == '+') return 0;
    char* end = nullptr;
    errno = 0;
    const long v = std::strtol(raw, &end, 10);
    if (errno == ERANGE || end == raw || *end != '\0') return 0;
    return (v >= lo && v <= hi) ? int(v) : 0;
}

SlcChunkCfg compute_slc4_plan(int n_expert, int n_used, int n_embd, int n_ff, int n) noexcept {
    SlcChunkCfg cfg{};
    const int ov = g_slc_min_n_override.load(std::memory_order_acquire);
    const int min_n = (ov >= 0) ? ov : kDefaultSlcMinRows;
    if (n < min_n) return cfg;
    if ((2 * n_ff) >= n_embd) return cfg;
    if (((2 * n_ff) % 64) != 0 || (n_embd % 256) != 0 || (n_ff % 256) != 0) return cfg;

    const size_t n_ent    = size_t(int64_t(n) * int64_t(n_used));
    const size_t xs_i8_b  = align256(n_ent * size_t(n_embd));
    const size_t xs_s_b   = align256(n_ent * sizeof(float));
    const size_t hs_b     = align256(n_ent * size_t(n_ff));
    const size_t hs_s_b   = align256(n_ent * sizeof(float));
    const size_t ye_h_b   = align256(n_ent * size_t(n_embd) * sizeof(uint16_t));
    const size_t gu_h_b   = align256(n_ent * size_t(2 * n_ff) * sizeof(uint16_t));
    const size_t avail_gu = hs_b + hs_s_b + ((ye_h_b > gu_h_b) ? (ye_h_b - gu_h_b) : 0ULL);
    const size_t avail_dn = xs_i8_b + xs_s_b;

    auto gu_need = [&](int ec) -> size_t {
        return align256(size_t(ec) * size_t(2 * n_ff) * size_t(n_embd)) +
               align256(size_t(ec) * size_t(2 * n_ff) * sizeof(float));
    };
    auto dn_need = [&](int ec) -> size_t {
        return align256(size_t(ec) * size_t(n_embd) * size_t(n_ff)) +
               align256(size_t(ec) * size_t(n_embd) * sizeof(float));
    };

    struct Slc4RawEnv {
        bool has_echunk = false;
        bool has_dn_k = false;
        std::string echunk;
        std::string dn_k;
    };
    static const Slc4RawEnv raw_env = []() noexcept {
        Slc4RawEnv e{};
        try {
            if (const char* r = strata::poly::env::env_str("STRATA_METAL_MOE_SLC4_ECHUNK")) {
                e.has_echunk = true;
                e.echunk = r;
            }
            if (const char* r = strata::poly::env::env_str("STRATA_METAL_MOE_SLC4_DN_K")) {
                e.has_dn_k = true;
                e.dn_k = r;
            }
        } catch (...) {
            e.has_echunk = false;
            e.has_dn_k = false;
            e.echunk.clear();
            e.dn_k.clear();
        }
        return e;
    }();
    metal_detail::Slc4ChunkLimits limits = metal_detail::resolve_slc4_chunk_limits(
        metal_detail::hw_topo(),
        metal_detail::metal_autotune_enabled(),
        raw_env.has_echunk ? raw_env.echunk.c_str() : nullptr,
        raw_env.has_dn_k ? raw_env.dn_k.c_str() : nullptr);
    const int ec_ov = g_slc4_max_ec_override.load(std::memory_order_acquire);
    const int dk_ov = g_slc4_dn_k_override.load(std::memory_order_acquire);
    if (ec_ov > 0) limits.max_ec_gu = ec_ov;
    if (dk_ov > 0) limits.want_dn_k = dk_ov;
    const int kMaxSlc4Chunk = limits.max_ec_gu;
    const int want_dn_k     = limits.want_dn_k;
    const bool log_enabled  = (limits.max_ec_gu != 16 || limits.want_dn_k != 1);
    auto log_plan = [&](const SlcChunkCfg& c) noexcept {
        if (!log_enabled) return;
        const int ec_dn = std::min(n_expert, c.e_chunk_dn());
        const uint64_t key = (uint64_t(uint32_t(n) & 0xfffffu) << 44) |
                             (uint64_t(uint32_t(n_expert) & 0x7ffu) << 33) |
                             (uint64_t(uint32_t(c.e_chunk) & 0x7fu) << 26) |
                             (uint64_t(uint32_t(ec_dn) & 0x7ffu) << 15) |
                             (uint64_t(uint32_t(c.dn_k) & 0x1fu) << 10) |
                             uint64_t(uint32_t(c.n_slots) & 0x3u);
        static std::atomic<uint64_t> seen[16]{};
        bool inserted = false;
        for (auto& slot : seen) {
            uint64_t cur = slot.load(std::memory_order_acquire);
            if (cur == key) return;
            if (cur == 0u) {
                if (slot.compare_exchange_strong(cur, key, std::memory_order_acq_rel)) {
                    inserted = true;
                    break;
                }
                if (cur == key) return;
            }
        }
        if (!inserted) return;
        std::fprintf(stderr,
                     "[slc4-plan] n=%d ec_gu=%d ec_dn=%d dn_k=%d n_slots=%d gu_slot=%.2fMiB dn_slot=%.2fMiB\n",
                     n, c.e_chunk, ec_dn, c.dn_k, c.n_slots,
                     double(c.gu_slot_b) / 1048576.0, double(c.dn_slot_b) / 1048576.0);
    };
    auto try_slots = [&](int slots) noexcept -> bool {
        const size_t s = size_t(slots);
        for (int ec = std::min(kMaxSlc4Chunk, n_expert); ec >= 1; --ec) {
            const size_t gsb = gu_need(ec);
            if (s * gsb > avail_gu) continue;
            const int dk_cap = std::min(want_dn_k, (n_expert + ec - 1) / ec);
            for (int dk = dk_cap; dk >= 1; --dk) {
                const int ec_dn = std::min(n_expert, ec * dk);
                const size_t dsb = dn_need(ec_dn);
                if (s * dsb <= avail_dn) {
                    cfg.e_chunk   = ec;
                    cfg.dn_k      = dk;
                    cfg.n_slots   = slots;
                    cfg.gu_slot_b = gsb;
                    cfg.dn_slot_b = dsb;
                    log_plan(cfg);
                    return true;
                }
            }
        }
        return false;
    };
    // 1. Prefer ping-pong double-buffered (n_slots = 2).
    if (try_slots(2)) return cfg;

    // 2. Fallback to single-buffered (n_slots = 1) when only 1 slot fits.
    if (try_slots(1)) return cfg;
    return cfg;
}

ChunkLayout compute_layout(int mode, int n_expert, int n_used, int n_embd, int n_ff, int n,
                           bool has_xn_h_pre, bool planar_moe_n16 = false,
                           bool midbatch_split = false) noexcept {
    ChunkLayout l{};
    l.n_ent = uint32_t(int64_t(n) * int64_t(n_used));
    l.block_th = 256u;
    l.n_blocks = (l.n_ent + l.block_th - 1u) / l.block_th;
    const uint32_t act_exp_max = std::min<uint32_t>(uint32_t(n_expert), l.n_ent);
    l.max_tiles = act_exp_max + l.n_ent / 128u + 1u;

    if (mode == 3) {
        l.slc = compute_slc_plan(n_expert, n_used, n_embd, n_ff, n);
        l.eff_mode = (l.slc.e_chunk >= 1) ? 3 : 2;
    } else if (mode == 4) {
        l.slc = compute_slc4_plan(n_expert, n_used, n_embd, n_ff, n);
        l.eff_mode = (l.slc.e_chunk >= 1) ? 4 : 2;
    } else {
        l.eff_mode = mode;
    }

    if (l.eff_mode == 4) {
        l.block_th = (l.n_ent >= 512u) ? 512u : 256u;
        l.n_blocks = (l.n_ent + l.block_th - 1u) / l.block_th;
        l.max_tiles = act_exp_max + l.n_ent / 64u + 1u;
    } else if (planar_moe_n16 && l.eff_mode == 2) {
        l.max_tiles = std::min<uint32_t>(l.n_ent, act_exp_max + l.n_ent / 32u) + 1u;
    }

    l.bcnt_b  = align256(size_t(l.n_blocks) * size_t(n_expert) * sizeof(uint32_t));
    l.boff_b  = l.bcnt_b;
    l.eoff_b  = align256(size_t(n_expert) * sizeof(uint32_t));
    l.tiles_b = align256(size_t(l.max_tiles) * 4ULL * sizeof(int32_t));
    if (midbatch_split && planar_moe_n16 && l.eff_mode == 2 && n >= 32 && n <= 64) {
        l.max_simt_tiles = std::min<uint32_t>(uint32_t(n_expert), l.n_ent) + 1u;
        l.simt_tiles_b = align256(size_t(l.max_simt_tiles) * 4ULL * sizeof(int32_t));
    }
    l.meta_b  = 256ULL;
    l.stok_b  = align256(size_t(l.n_ent) * sizeof(int32_t));
    l.pos_b   = align256(size_t(l.n_ent) * sizeof(int32_t));
    if (l.eff_mode == 3 || l.eff_mode == 4) {
        l.ecnt_b  = align256(size_t(n_expert) * sizeof(uint32_t));
        const size_t cmeta_cnt = (l.eff_mode == 4)
            ? size_t((n_expert + l.slc.e_chunk - 1) / l.slc.e_chunk)
            : size_t(n_expert);
        l.cmeta_b = align256(cmeta_cnt * 2ULL * sizeof(uint32_t));
        l.x_buf_b = align256(size_t(l.n_ent) * size_t(n_embd));
        l.xs_s_b  = align256(size_t(l.n_ent) * sizeof(float));
        l.hs_b    = align256(size_t(l.n_ent) * size_t(n_ff));
        l.hs_s_b  = align256(size_t(l.n_ent) * sizeof(float));
        l.ye_h_b  = align256(size_t(l.n_ent) * size_t(n_embd) * sizeof(uint16_t));
        l.gu_h_b  = align256(size_t(l.n_ent) * size_t(2 * n_ff) * sizeof(uint16_t));
    } else if (l.eff_mode == 2) {
        l.x_buf_b = align256(size_t(l.n_ent) * size_t(n_embd) * sizeof(uint16_t));
        l.hs_b    = align256(size_t(l.n_ent) * size_t(n_ff) * sizeof(uint16_t));
        l.ye_h_b  = align256(size_t(l.n_ent) * size_t(n_embd) * sizeof(uint16_t));
    } else {
        l.x_buf_b = has_xn_h_pre ? 0ULL : align256(size_t(n) * size_t(n_embd) * sizeof(uint16_t));
        l.hs_b    = align256(size_t(l.n_ent) * size_t(n_ff) * sizeof(uint16_t));
        l.ye_h_b  = align256(size_t(l.n_ent) * size_t(n_embd) * sizeof(uint16_t));
    }
    l.total_b = l.bcnt_b + l.boff_b + l.eoff_b + l.ecnt_b + l.tiles_b + l.simt_tiles_b + l.cmeta_b + l.meta_b +
                l.stok_b + l.pos_b + l.x_buf_b + l.xs_s_b + l.hs_b + l.hs_s_b + l.ye_h_b;
    return l;
}

template<class Args>
void a10_dispatch_maybe_indirect(const char* lib_name, const char* name, const std::string& src, const Args& ma,
                                 void* stream, const void* ind_buf, size_t ind_off,
                                 uint32_t gx, uint32_t gy, uint32_t threads,
                                 const gpu::metal::Resources& res, bool want_ind,
                                 bool prof, uint64_t prof_bytes, uint64_t prof_flops) {
    if (want_ind && ind_buf != nullptr && (ind_off & 3ULL) == 0ULL &&
        !gpu::stream_capturing(static_cast<gpu::Stream>(stream))) {
        if (prof) metal_prof_hint(gpu::metal::ProfCat::GemmPrefill, prof_bytes, prof_flops);
        const gpu::Error ind_rc = metal_detail::try_dispatch_indirect(
            lib_name, src, name, ma, stream, ind_buf, ind_off, threads, res, 0, true);
        if (ind_rc == gpu::kSuccess) return;
        if (ind_rc != gpu::kErrorUnsupported && gpu::peek_last_error() == ind_rc) {
            (void) gpu::get_last_error();
        }
    }
    if (prof) metal_prof_hint(gpu::metal::ProfCat::GemmPrefill, prof_bytes, prof_flops);
    metal_detail::dispatch(lib_name, src, name, ma, stream, {gx, gy, 1u}, threads, res, 0, true);
}

void run_chunk(uint8_t* base, const ChunkLayout& l,
               const void* const* table, int gu_type, int d_type,
               size_t up_off, size_t down_off, int n_expert, int n_used,
               int n_embd, int n_ff, int n, float clamp_limit,
               const float* xn, const void* xn_h_pre,
               const void* cached_xn_i8, const void* cached_xn_s,
               const int32_t* ids, const float* d_wts, float* fo,
               bool add_to_out, bool planar_q6_n8, bool planar_moe_n16, bool allow_q3,
               bool midbatch_on, void* stream, MetalDeferredMoeCombine* defer_mc = nullptr) {
    const int mode = l.eff_mode;
    size_t off = 0;
    auto take = [&](size_t sz) -> void* {
        if (sz == 0) return nullptr;
        void* p = base + off;
        off += sz;
        return p;
    };
    void* bcnt       = take(l.bcnt_b);
    void* boff       = take(l.boff_b);
    void* eoff       = take(l.eoff_b);
    void* ecnt       = take(l.ecnt_b);
    void* tiles      = take(l.tiles_b);
    void* simt_tiles = take(l.simt_tiles_b);
    void* cmeta      = take(l.cmeta_b);
    void* meta       = take(l.meta_b);
    void* srt_tok    = take(l.stok_b);
    void* pos        = take(l.pos_b);
    void* x_buf      = take(l.x_buf_b);
    void* xs_s       = take(l.xs_s_b);
    void* hs         = take(l.hs_b);
    void* hs_s       = take(l.hs_s_b);
    void* ye_h       = take(l.ye_h_b);

    const auto& src = metal_detail::moe_mpp_a10_source();
    const size_t ids_b = size_t(l.n_ent) * sizeof(int32_t);
    const size_t xn_b  = size_t(n) * size_t(n_embd) * sizeof(float);
    const size_t xnh_b = size_t(n) * size_t(n_embd) * sizeof(uint16_t);
    const bool prof = __builtin_expect(metal_prof_any_active(), 0);

    const bool use_n16_mode2 = planar_moe_n16 && (mode == 2);
    const bool n16_gu_ks = (n <= 128);
    const bool n16_dn_2sg = (n <= 64);

    const bool is_q2_gu = a10_moe_is_q2_type(gu_type);
    const bool q2_tn16_tier_ok = is_q2_gu && allow_q3 &&
                                 metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo());
    const bool use_gu_k256 =
        !use_n16_mode2 &&
        (mode == 2) &&
        gu_f16_k256_flag_on_impl() &&
        (metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp) &&
        (is_q2_gu ? (q2_tn16_tier_ok && moe_mpp_a10_q2_gu_tn16_k256_ready(stream))
                  : (a10_moe_gu_tn16_type_supported(gu_type) && moe_mpp_a10_gu_tn16_k256_ready()));
    const bool use_gu_tn16 =
        !use_n16_mode2 &&
        !use_gu_k256 &&
        (mode == 2) &&
        gu_f16_tn16_flag_on_impl() &&
        (metal_detail::mm_backend() == metal_detail::MmBackend::Metal4Mpp) &&
        (is_q2_gu ? (q2_tn16_tier_ok && moe_mpp_a10_q2_gu_tn16_ready(stream))
                  : (a10_moe_gu_tn16_type_supported(gu_type) && moe_mpp_a10_gu_tn16_ready()));
    const uint32_t gu_ind_gx = use_n16_mode2
        ? (n16_gu_ks ? uint32_t(n_ff / 16) : uint32_t(n_ff / 32))
        : uint32_t(n_ff / 16);
    const uint32_t dn_gx = use_n16_mode2
        ? (n16_dn_2sg ? uint32_t(n_embd / 32) : uint32_t(n_embd / 64))
        : uint32_t(n_embd / 64);
    const bool want_ind = (use_n16_mode2 || use_gu_k256 || use_gu_tn16) &&
                          gu_ind_gx > 0u && gu_ind_gx <= 65535u &&
                          dn_gx > 0u && dn_gx <= 65535u;
    const uint32_t gu_simt_gx = uint32_t(n_ff / 8);
    const uint32_t dn_simt_gx = uint32_t(n_embd / 16);
    const bool use_midbatch_hybrid =
        midbatch_on && use_n16_mode2 && want_ind &&
        !gpu::stream_capturing(static_cast<gpu::Stream>(stream)) &&
        (n >= 32 && n <= 64) && (n_expert <= 256) && (l.n_ent <= 4096u) &&
        (simt_tiles != nullptr) &&
        gu_simt_gx > 0u && gu_simt_gx <= 65535u &&
        dn_simt_gx > 0u && dn_simt_gx <= 65535u &&
        metal_detail::midbatch_a10_moe_ready();
    const int simt_max_m = use_midbatch_hybrid ? midbatch_a10_simt_max_m(n) : 0;
    const bool use_plan_fused_1tg_m32 =
        !use_midbatch_hybrid && use_n16_mode2 && (n_expert <= 256) && (l.n_ent <= 4096u);
    const bool use_plan_fused_1tg =
        !use_n16_mode2 && (mode == 2) && use_gu_k256 && (n_expert <= 256) && (l.n_ent <= 2048u);

    MoeA10PlanArgs pa{};
    pa.p[0] = ids;
    pa.p[1] = bcnt;
    pa.p[2] = boff;
    pa.p[3] = eoff;
    pa.p[4] = tiles;
    pa.p[5] = meta;
    pa.p[6] = srt_tok;
    pa.p[7] = pos;
    pa.n_ent = l.n_ent;
    pa.topk = uint32_t(n_used);
    pa.n_expert = uint32_t(n_expert);
    pa.n_blocks = l.n_blocks;
    pa.block_th = l.block_th;
    pa.pad = want_ind ? ((gu_ind_gx << 16u) | dn_gx) : 0u;

    if (use_midbatch_hybrid) {
        const auto& mb_src = metal_detail::midbatch_a10_moe_source();
        MoeA10PlanSplitArgs psa{};
        psa.p[0] = ids;
        psa.p[1] = tiles;
        psa.p[2] = simt_tiles;
        psa.p[3] = meta;
        psa.p[4] = srt_tok;
        psa.p[5] = pos;
        psa.n_ent = l.n_ent;
        psa.topk = uint32_t(n_used);
        psa.n_expert = uint32_t(n_expert);
        psa.simt_max_m = uint32_t(simt_max_m);
        psa.gu_nax_gx = gu_ind_gx;
        psa.dn_nax_gx = dn_gx;
        psa.gu_simt_gx = gu_simt_gx;
        psa.dn_simt_gx = dn_simt_gx;
        const void* r[6] = {ids, tiles, simt_tiles, meta, srt_tok, pos};
        const gpu::metal::Access m[6] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t sz[6] = {ids_b, l.tiles_b, l.simt_tiles_b, l.meta_b, l.stok_b, l.pos_b};
        metal_detail::dispatch(metal_detail::kMidbatchMoeLibName, mb_src,
                               "poly_a10_moe_plan_fused_1tg_split_m32", psa, stream,
                               {1u, 1u, 1u}, 256u, {r, 6u, true, nullptr, m, sz}, 0, false);
    } else if (use_plan_fused_1tg_m32) {
        const auto& n16_src = metal_detail::moe_mpp_a10_n16_source();
        const void* r[5] = {ids, tiles, meta, srt_tok, pos};
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W};
        const size_t sz[5] = {ids_b, l.tiles_b, l.meta_b, l.stok_b, l.pos_b};
        metal_detail::dispatch(kN16LibName, n16_src, "poly_a10_moe_plan_fused_1tg_m32", pa, stream,
                               {1u, 1u, 1u}, 256u, {r, 5, true, nullptr, m, sz}, 0, false);
    } else if (use_plan_fused_1tg) {
        // 1-3. Opt-in fused single-TG histogram + 5-bucket scan + placement (n_expert <= 256, n_ent <= 2048).
        const void* r[5] = {ids, tiles, meta, srt_tok, pos};
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W, gpu::metal::Access::W,
                                         gpu::metal::Access::W};
        const size_t sz[5] = {ids_b, l.tiles_b, l.meta_b, l.stok_b, l.pos_b};
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_fused_1tg", pa, stream,
                               {1u, 1u, 1u}, 256u, {r, 5, true, nullptr, m, sz}, 0, false);
    } else {
        // 1. Histogram
        {
            const void* r[2] = {ids, bcnt};
            const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
            const size_t sz[2] = {ids_b, l.bcnt_b};
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_hist_v2", pa, stream,
                                   {l.n_blocks, 1u, 1u}, l.block_th, {r, 2, true, nullptr, m, sz}, 0, false);
        }
        // 2. Scan (mode=1,2: 5-bucket M_CAP=128 or N16 2-bucket M_CAP=32; mode=3/4: SLC chunks)
        if (mode == 3) {
            MoeA10PlanSlcArgs psa{};
            psa.p[0] = ids;
            psa.p[1] = bcnt;
            psa.p[2] = boff;
            psa.p[3] = eoff;
            psa.p[4] = tiles;
            psa.p[5] = meta;
            psa.p[6] = srt_tok;
            psa.p[7] = pos;
            psa.p[8] = ecnt;
            psa.p[9] = cmeta;
            psa.n_ent = l.n_ent;
            psa.topk = uint32_t(n_used);
            psa.n_expert = uint32_t(n_expert);
            psa.n_blocks = l.n_blocks;
            psa.block_th = l.block_th;
            psa.e_chunk = uint32_t(l.slc.e_chunk);
            const void* r[7] = {bcnt, boff, eoff, tiles, meta, ecnt, cmeta};
            const gpu::metal::Access m[7] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W};
            const size_t sz[7] = {l.bcnt_b, l.boff_b, l.eoff_b, l.tiles_b, l.meta_b, l.ecnt_b, l.cmeta_b};
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_scan_slc", psa, stream,
                                   {1u, 1u, 1u}, 1024u, {r, 7, true, nullptr, m, sz}, 0, false);
        } else if (mode == 4) {
            MoeA10PlanSlcArgs psa{};
            psa.p[0] = ids;
            psa.p[1] = bcnt;
            psa.p[2] = boff;
            psa.p[3] = eoff;
            psa.p[4] = tiles;
            psa.p[5] = meta;
            psa.p[6] = srt_tok;
            psa.p[7] = pos;
            psa.p[8] = ecnt;
            psa.p[9] = cmeta;
            psa.n_ent = l.n_ent;
            psa.topk = uint32_t(n_used);
            psa.n_expert = uint32_t(n_expert);
            psa.n_blocks = l.n_blocks;
            psa.block_th = l.block_th;
            psa.e_chunk = uint32_t(l.slc.e_chunk);
            const uint32_t scan_th = std::min<uint32_t>(
                1024u, std::max<uint32_t>(32u, ((uint32_t(n_expert) + 31u) / 32u) * 32u));
            const void* r[7] = {bcnt, boff, eoff, tiles, meta, ecnt, cmeta};
            const gpu::metal::Access m[7] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W};
            const size_t sz[7] = {l.bcnt_b, l.boff_b, l.eoff_b, l.tiles_b, l.meta_b, l.ecnt_b, l.cmeta_b};
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_scan_slc4", psa, stream,
                                   {1u, 1u, 1u}, scan_th, {r, 7, true, nullptr, m, sz}, 0, false);
        } else if (use_n16_mode2) {
            const auto& n16_src = metal_detail::moe_mpp_a10_n16_source();
            const uint32_t scan_th = std::min<uint32_t>(
                1024u, std::max<uint32_t>(32u, ((uint32_t(n_expert) + 31u) / 32u) * 32u));
            const void* r[5] = {bcnt, boff, eoff, tiles, meta};
            const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[5] = {l.bcnt_b, l.boff_b, l.eoff_b, l.tiles_b, l.meta_b};
            metal_detail::dispatch(kN16LibName, n16_src, "poly_a10_moe_plan_scan_v2_m32", pa, stream,
                                   {1u, 1u, 1u}, scan_th, {r, 5, true, nullptr, m, sz}, 0, false);
        } else {
            const uint32_t scan_th = std::min<uint32_t>(
                1024u, std::max<uint32_t>(32u, ((uint32_t(n_expert) + 31u) / 32u) * 32u));
            const void* r[5] = {bcnt, boff, eoff, tiles, meta};
            const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W,
                                             gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[5] = {l.bcnt_b, l.boff_b, l.eoff_b, l.tiles_b, l.meta_b};
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_scan_v2", pa, stream,
                                   {1u, 1u, 1u}, scan_th, {r, 5, true, nullptr, m, sz}, 0, false);
        }
        // 3. Place exact unpadded srt_tok + pos (no clear_tok needed!)
        {
            const void* r[5] = {ids, boff, eoff, srt_tok, pos};
            const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                                             gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[5] = {ids_b, l.boff_b, l.eoff_b, l.stok_b, l.pos_b};
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_plan_place_v2", pa, stream,
                                   {l.n_blocks, 1u, 1u}, l.block_th, {r, 5, true, nullptr, m, sz}, 0, false);
        }
    }

    const uint32_t gu_row = uint32_t(quant::row_bytes(gu_type, n_embd));
    const uint32_t d_row  = uint32_t(quant::row_bytes(d_type, n_ff));
    const double e_uniq = prof ? expected_unique_experts(n_expert, n_used, n, int(l.n_ent)) : 0.0;
    auto scale_euniq = [&](uint64_t per_expert_bytes) noexcept -> uint64_t {
        if (!prof || per_expert_bytes == 0 || !(e_uniq > 0.0)) return 0ULL;
        return static_cast<uint64_t>(std::llround(double(per_expert_bytes) * e_uniq));
    };

    auto dispatch_i8_gather = [&]() {
        const bool from_h16 = (xn_h_pre != nullptr);
        const void* src_ptr = from_h16 ? xn_h_pre : static_cast<const void*>(xn);
        const size_t src_b = from_h16 ? xnh_b : xn_b;
        const size_t tmp_xn_i8_b = align256(size_t(n) * size_t(n_embd));
        const size_t tmp_xn_s_b = align256(size_t(n) * sizeof(float));
        const bool use_cached_copy =
            (cached_xn_i8 != nullptr && cached_xn_s != nullptr) && !from_h16 &&
            metal_a10_direct_i8_prefill_enabled() && n_used >= 2 && (n_embd & 15) == 0 &&
            moe_mpp_a10_copy_gather_ready();
        const bool use_copy_gather =
            use_cached_copy ||
            (metal_a10_direct_i8_prefill_enabled() && n_used >= 2 && (n_embd & 15) == 0 &&
             ye_h != nullptr && (tmp_xn_i8_b + tmp_xn_s_b) <= l.ye_h_b &&
             moe_mpp_a10_copy_gather_ready());
        if (use_copy_gather) {
            // Sub-3c: reuse DenseI8XCache (xn_i8, xn_s) directly when valid (0 quant kernels!),
            // otherwise quantize n unique tokens ONCE into dead ye_h (SLC-hot, 0 extra VRAM),
            // then gather via 0-TGSM, 0-barrier, 0-float-math uint4 copy (1 SG/row, 8 rows/TG).
            const void* src_xn_i8 = use_cached_copy ? cached_xn_i8 : ye_h;
            const void* src_xn_s  = use_cached_copy ? cached_xn_s
                                                    : static_cast<const void*>(static_cast<uint8_t*>(ye_h) + tmp_xn_i8_b);
            if (!use_cached_copy) {
                MoeA10QuantXnI8Args qa{};
                qa.p[0] = src_ptr;
                qa.p[1] = src_xn_i8;
                qa.p[2] = src_xn_s;
                qa.rows = uint32_t(n);
                qa.cols = uint32_t(n_embd);
                if (prof) {
                    const uint64_t b = uint64_t(n) * uint64_t(n_embd) * (from_h16 ? 3ULL : 5ULL) +
                                       uint64_t(n) * 4ULL;
                    metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
                }
                const void* rq[3] = {src_ptr, src_xn_i8, src_xn_s};
                const gpu::metal::Access mq[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
                const size_t szq[3] = {src_b, tmp_xn_i8_b, tmp_xn_s_b};
                uint32_t qgx = uint32_t(n);
                uint32_t qth = (n_embd <= 2048) ? 128u : 256u;
                if (from_h16 && n_embd == 2048) {
                    qgx = (uint32_t(n) + 7u) / 8u;
                    qth = 256u;
                }
                metal_detail::dispatch(kLibName, src,
                                       from_h16 ? "poly_a10_moe_quant_xn_i8_row_h16"
                                                : "poly_a10_moe_quant_xn_i8_row_f32",
                                       qa, stream, {qgx, 1u, 1u}, qth, {rq, 3u, true, nullptr, mq, szq}, 0, false);
            }

            MoeA10GatherI8CopyArgs ga{};
            ga.p[0] = meta;
            ga.p[1] = srt_tok;
            ga.p[2] = src_xn_i8;
            ga.p[3] = src_xn_s;
            ga.p[4] = x_buf;
            ga.p[5] = xs_s;
            ga.rows = l.n_ent;
            ga.cols = uint32_t(n_embd);
            if (prof) {
                const uint64_t b = uint64_t(l.n_ent) * uint64_t(n_embd) * 2ULL + uint64_t(l.n_ent) * 8ULL;
                metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
            }
            const void* rg[6] = {meta, srt_tok, src_xn_i8, src_xn_s, x_buf, xs_s};
            const gpu::metal::Access mg[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::R, gpu::metal::Access::R,
                                              gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t szg[6] = {l.meta_b, l.stok_b, tmp_xn_i8_b, tmp_xn_s_b, l.x_buf_b, l.xs_s_b};
            const uint32_t ggx = (l.n_ent + 7u) / 8u;
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_gather_unpadded_i8_copy",
                                   ga, stream, {ggx, 1u, 1u}, 256u, {rg, 6u, true, nullptr, mg, szg}, 0, false);
            return;
        }
        MoeA10CvtI8Args ca{};
        ca.p[0] = meta;
        ca.p[1] = srt_tok;
        ca.p[2] = src_ptr;
        ca.p[3] = x_buf;
        ca.p[4] = xs_s;
        ca.rows = l.n_ent;
        ca.cols = uint32_t(n_embd);
        if (prof) {
            const uint64_t b = uint64_t(l.n_ent) * uint64_t(n_embd) * (from_h16 ? 3ULL : 5ULL) +
                               uint64_t(l.n_ent) * 4ULL;
            metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
        }
        const void* r[5] = {meta, srt_tok, src_ptr, x_buf, xs_s};
        const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W,
                                         gpu::metal::Access::W};
        const size_t sz[5] = {l.meta_b, l.stok_b, src_b, l.x_buf_b, l.xs_s_b};
        uint32_t gx = l.n_ent;
        uint32_t th = (n_embd <= 2048) ? 128u : 256u;
        if (from_h16 && n_embd == 2048) {
            gx = (l.n_ent + 7u) / 8u;
            th = 256u;
        }
        metal_detail::dispatch(kLibName, src,
                               from_h16 ? "poly_a10_moe_gather_unpadded_i8_row_h16"
                                        : "poly_a10_moe_gather_unpadded_i8_row_f32",
                               ca, stream, {gx, 1u, 1u}, th, {r, 5, true, nullptr, m, sz}, 0, false);
    };

    if (mode == 3) {
        // 4. Unpadded coalesced per-row INT8 activation gather -> (xs_i8, xs_s)
        dispatch_i8_gather();

        const int e_chunk = l.slc.e_chunk;
        const int n_slots = l.slc.n_slots;
        const int n_chunks = (n_expert + e_chunk - 1) / e_chunk;
        const uint32_t gu_nr = uint32_t(2 * n_ff);
        const uint32_t dn_nr = uint32_t(n_embd);
        uint8_t* gu_h_ptr = static_cast<uint8_t*>(ye_h);
        uint8_t* w_gu_base = gu_h_ptr + l.gu_h_b;
        uint8_t* w_dn_base = static_cast<uint8_t*>(x_buf);
        const char* dq_gu_lib = planar_moe_n16
            ? kN16LibName
            : (a10_moe_is_q2_type(gu_type) ? kQ2LibName : kLibName);
        const std::string& dq_gu_src = planar_moe_n16
            ? metal_detail::moe_mpp_a10_n16_source()
            : (a10_moe_is_q2_type(gu_type) ? metal_detail::moe_mpp_a10_q2_source() : src);
        const char* dq_dn_lib = planar_moe_n16
            ? kN16LibName
            : ((!planar_q6_n8 && a10_moe_is_q2_type(d_type)) ? kQ2LibName : kLibName);
        const std::string& dq_dn_src = planar_moe_n16
            ? metal_detail::moe_mpp_a10_n16_source()
            : ((!planar_q6_n8 && a10_moe_is_q2_type(d_type)) ? metal_detail::moe_mpp_a10_q2_source() : src);
        const std::string dq_gu_kname = planar_moe_n16
            ? std::string(gu_type == 12 ? "poly_a10_moe_dq_i8_row_gu_q4_K_n16"
                                        : "poly_a10_moe_dq_i8_row_gu_q5_K_n16_v4")
            : (std::string("poly_a10_moe_dq_i8_row_gu_") + a10_moe_type_tag(gu_type, allow_q3));
        const std::string dq_dn_kname = planar_moe_n16
            ? std::string(d_type == 13 ? "poly_a10_moe_dq_i8_row_dn_q5_K_n16_v4"
                                       : "poly_a10_moe_dq_i8_row_dn_q6_K_n16_v4")
            : (planar_q6_n8
                ? std::string("poly_a10_moe_dq_i8_row_dn_q6_K_n8")
                : (std::string("poly_a10_moe_dq_i8_row_dn_") + a10_moe_type_tag(d_type, allow_q3)));

        const uint64_t tot_gu_dq_b = scale_euniq(2ULL * uint64_t(gu_row) * uint64_t(n_ff) +
                                                 uint64_t(gu_nr) * uint64_t(n_embd) +
                                                 uint64_t(gu_nr) * 4ULL);
        const uint64_t tot_gu_gemm_b = scale_euniq(uint64_t(gu_nr) * uint64_t(n_embd)) +
                                       uint64_t(l.n_ent) * uint64_t(n_embd) +
                                       2ULL * uint64_t(l.n_ent) * uint64_t(gu_nr);
        const uint64_t tot_gu_flops = 4ULL * uint64_t(l.n_ent) * uint64_t(n_ff) * uint64_t(n_embd);

        // 5. SLC-tiled Gate+Up chunks: ping-pong double-buffered DQ(c+1) / GEMM(c) overlap when n_slots == 2.
        auto dispatch_gu_dq = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_gu_base + size_t(slot) * l.slc.gu_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(gu_nr) * size_t(n_embd));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(gu_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10DqSlcArgs da{};
            da.p[0] = table;
            da.p[1] = ecnt;
            da.p[2] = w_i8;
            da.p[3] = w_s;
            da.up_off = uint64_t(up_off);
            da.down_off = uint64_t(down_off);
            da.row_bytes = gu_row;
            da.n_expert = uint32_t(n_expert);
            da.e_begin = uint32_t(e_begin);
            da.nr = gu_nr;
            da.nc = uint32_t(n_embd);
            da.n_ff = uint32_t(n_ff);
            if (prof) {
                const uint64_t b = (tot_gu_dq_b * uint64_t(e_count)) / uint64_t(n_expert);
                metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {size_t(n_expert) * sizeof(void*), l.ecnt_b, w_i8_b, w_s_b};
            const uint32_t gx = (gu_nr + 7u) / 8u;
            metal_detail::dispatch(dq_gu_lib, dq_gu_src, dq_gu_kname.c_str(), da, stream,
                                   {gx, uint32_t(e_count), 1u}, 256u,
                                   {da.p, 4u, true, table, m, sz, true}, 0, false);
        };
        auto dispatch_gu_gemm = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_gu_base + size_t(slot) * l.slc.gu_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(gu_nr) * size_t(n_embd));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(gu_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10GemmSlcArgs ga{};
            ga.p[0] = x_buf;
            ga.p[1] = w_i8;
            ga.p[2] = xs_s;
            ga.p[3] = w_s;
            ga.p[4] = gu_h_ptr;
            ga.p[5] = tiles;
            ga.p[6] = cmeta;
            ga.nr = gu_nr;
            ga.nc = uint32_t(n_embd);
            ga.chunk_idx = uint32_t(c);
            if (prof) {
                const uint64_t b  = (tot_gu_gemm_b * uint64_t(e_count)) / uint64_t(n_expert);
                const uint64_t fl = (tot_gu_flops  * uint64_t(e_count)) / uint64_t(n_expert);
                metal_prof_hint(gpu::metal::ProfCat::GemmPrefill, b, fl);
            }
            const gpu::metal::Access m[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                gpu::metal::Access::R};
            const size_t sz[7] = {
                l.x_buf_b, w_i8_b, l.xs_s_b, w_s_b, l.gu_h_b, l.tiles_b, l.cmeta_b};
            const uint32_t gx = gu_nr / 64u;
            const uint32_t gy = std::min<uint32_t>(l.max_tiles, uint32_t(e_count) + l.n_ent / 128u);
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_gemm_i8_slc_gu", ga, stream,
                                   {gx, gy, 1u}, 128u, {ga.p, 7u, true, nullptr, m, sz}, 0, true);
        };
        if (n_slots == 2 && n_chunks > 1) {
            dispatch_gu_dq(0);
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_gu_gemm(c);
                if (c + 1 < n_chunks) dispatch_gu_dq(c + 1);
            }
        } else {
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_gu_dq(c);
                dispatch_gu_gemm(c);
            }
        }

        // 6. 0-barrier SwiGLU + optional clamp + per-row INT8 quantizer: gu_h -> (hs_i8, hs_s)
        {
            MoeA10SwigluI8Args sa{};
            sa.p[0] = meta;
            sa.p[1] = gu_h_ptr;
            sa.p[2] = hs;
            sa.p[3] = hs_s;
            sa.n_ff = uint32_t(n_ff);
            sa.clamp_limit = clamp_limit;
            if (prof) {
                const uint64_t b = uint64_t(l.n_ent) * (2ULL * uint64_t(gu_nr) + uint64_t(n_ff) + 4ULL);
                metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {l.meta_b, l.gu_h_b, l.hs_b, l.hs_s_b};
            const uint32_t gx = (n_ff == 512) ? ((l.n_ent + 7u) / 8u) : l.n_ent;
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_swiglu_i8_row", sa, stream,
                                   {gx, 1u, 1u}, 256u, {sa.p, 4u, true, nullptr, m, sz}, 0, false);
        }

        const uint64_t tot_dn_dq_b = scale_euniq(uint64_t(d_row) * uint64_t(n_embd) +
                                                 uint64_t(dn_nr) * uint64_t(n_ff) +
                                                 uint64_t(dn_nr) * 4ULL);
        const uint64_t tot_dn_gemm_b = scale_euniq(uint64_t(dn_nr) * uint64_t(n_ff)) +
                                       uint64_t(l.n_ent) * uint64_t(n_ff) +
                                       2ULL * uint64_t(l.n_ent) * uint64_t(dn_nr);
        const uint64_t tot_dn_flops = 2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) * uint64_t(n_ff);
        const uint32_t dn_dq_gx = (n_ff == 512) ? ((dn_nr + 31u) / 32u) : ((dn_nr + 7u) / 8u);

        // 7. SLC-tiled Down chunks: ping-pong double-buffered DQ(c+1) / GEMM(c) overlap into dead xs_i8 -> ye_h.
        auto dispatch_dn_dq = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_dn_base + size_t(slot) * l.slc.dn_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(dn_nr) * size_t(n_ff));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(dn_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10DqSlcArgs da{};
            da.p[0] = table;
            da.p[1] = ecnt;
            da.p[2] = w_i8;
            da.p[3] = w_s;
            da.up_off = uint64_t(up_off);
            da.down_off = uint64_t(down_off);
            da.row_bytes = d_row;
            da.n_expert = uint32_t(n_expert);
            da.e_begin = uint32_t(e_begin);
            da.nr = dn_nr;
            da.nc = uint32_t(n_ff);
            da.n_ff = uint32_t(n_ff);
            if (prof) {
                const uint64_t b = (tot_dn_dq_b * uint64_t(e_count)) / uint64_t(n_expert);
                metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {size_t(n_expert) * sizeof(void*), l.ecnt_b, w_i8_b, w_s_b};
            metal_detail::dispatch(dq_dn_lib, dq_dn_src, dq_dn_kname.c_str(), da, stream,
                                   {dn_dq_gx, uint32_t(e_count), 1u}, 256u,
                                   {da.p, 4u, true, table, m, sz, true}, 0, false);
        };
        auto dispatch_dn_gemm = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_dn_base + size_t(slot) * l.slc.dn_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(dn_nr) * size_t(n_ff));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(dn_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10GemmSlcArgs ga{};
            ga.p[0] = hs;
            ga.p[1] = w_i8;
            ga.p[2] = hs_s;
            ga.p[3] = w_s;
            ga.p[4] = ye_h;
            ga.p[5] = tiles;
            ga.p[6] = cmeta;
            ga.nr = dn_nr;
            ga.nc = uint32_t(n_ff);
            ga.chunk_idx = uint32_t(c);
            if (prof) {
                const uint64_t b  = (tot_dn_gemm_b * uint64_t(e_count)) / uint64_t(n_expert);
                const uint64_t fl = (tot_dn_flops  * uint64_t(e_count)) / uint64_t(n_expert);
                metal_prof_hint(gpu::metal::ProfCat::GemmPrefill, b, fl);
            }
            const gpu::metal::Access m[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                gpu::metal::Access::R};
            const size_t sz[7] = {
                l.hs_b, w_i8_b, l.hs_s_b, w_s_b, l.ye_h_b, l.tiles_b, l.cmeta_b};
            const uint32_t gx = dn_nr / 64u;
            const uint32_t gy = std::min<uint32_t>(l.max_tiles, uint32_t(e_count) + l.n_ent / 128u);
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_gemm_i8_slc_dn", ga, stream,
                                   {gx, gy, 1u}, 128u, {ga.p, 7u, true, nullptr, m, sz}, 0, true);
        };
        if (n_slots == 2 && n_chunks > 1) {
            dispatch_dn_dq(0);
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_dn_gemm(c);
                if (c + 1 < n_chunks) dispatch_dn_dq(c + 1);
            }
        } else {
            for (int c = 0; c < n_chunks; ++c) {
                dispatch_dn_dq(c);
                dispatch_dn_gemm(c);
            }
        }
    } else if (mode == 4) {
        // 4. Unpadded coalesced per-row INT8 activation gather -> (xs_i8, xs_s)
        dispatch_i8_gather();

        const int e_chunk = l.slc.e_chunk;
        const int dn_k = std::max(1, l.slc.dn_k);
        const int ec_dn = std::min(n_expert, l.slc.e_chunk_dn());
        const int n_slots = l.slc.n_slots;
        const int n_gu_chunks = (n_expert + e_chunk - 1) / e_chunk;
        const int n_dn_chunks = (n_expert + ec_dn - 1) / ec_dn;
        const uint32_t gu_nr = uint32_t(2 * n_ff);
        const uint32_t dn_nr = uint32_t(n_embd);
        uint8_t* gu_h_ptr = static_cast<uint8_t*>(ye_h) + (l.ye_h_b - l.gu_h_b);
        uint8_t* w_gu_base = static_cast<uint8_t*>(hs);
        uint8_t* w_dn_base = static_cast<uint8_t*>(x_buf);
        const char* dq_gu_lib = planar_moe_n16
            ? kN16LibName
            : (a10_moe_is_q2_type(gu_type) ? kQ2LibName : kLibName);
        const std::string& dq_gu_src = planar_moe_n16
            ? metal_detail::moe_mpp_a10_n16_source()
            : (a10_moe_is_q2_type(gu_type) ? metal_detail::moe_mpp_a10_q2_source() : src);
        const char* dq_dn_lib = planar_moe_n16
            ? kN16LibName
            : ((!planar_q6_n8 && a10_moe_is_q2_type(d_type)) ? kQ2LibName : kLibName);
        const std::string& dq_dn_src = planar_moe_n16
            ? metal_detail::moe_mpp_a10_n16_source()
            : ((!planar_q6_n8 && a10_moe_is_q2_type(d_type)) ? metal_detail::moe_mpp_a10_q2_source() : src);
        const std::string dq_gu_kname = planar_moe_n16
            ? std::string(gu_type == 12 ? "poly_a10_moe_dq_i8_row_gu_q4_K_n16"
                                        : "poly_a10_moe_dq_i8_row_gu_q5_K_n16_v4")
            : ((gu_type == 13)
                ? std::string("poly_a10_moe_dq_i8_row_gu_q5_K_v4")
                : (std::string("poly_a10_moe_dq_i8_row_gu_") + a10_moe_type_tag(gu_type, allow_q3)));
        const std::string dq_dn_kname = planar_moe_n16
            ? std::string(d_type == 13 ? "poly_a10_moe_dq_i8_row_dn_q5_K_n16_v4"
                                       : "poly_a10_moe_dq_i8_row_dn_q6_K_n16_v4")
            : (planar_q6_n8
                ? std::string("poly_a10_moe_dq_i8_row_dn_q6_K_n8_v4")
                : ((d_type == 13)
                    ? std::string("poly_a10_moe_dq_i8_row_dn_q5_K_v4")
                    : (std::string("poly_a10_moe_dq_i8_row_dn_") + a10_moe_type_tag(d_type, allow_q3))));
        const char* gemm_gu_kname = (n_embd == 2048) ? "poly_a10_moe_gemm_i8_slc4_k2048"
                                  : (n_embd == 512)  ? "poly_a10_moe_gemm_i8_slc4_k512"
                                                     : "poly_a10_moe_gemm_i8_slc4_dyn";
        const char* gemm_dn_kname = (n_ff == 512)  ? "poly_a10_moe_gemm_i8_slc4_k512"
                                  : (n_ff == 2048) ? "poly_a10_moe_gemm_i8_slc4_k2048"
                                                   : "poly_a10_moe_gemm_i8_slc4_dyn";
        auto slc4_gy = [&](int e_count) -> uint32_t {
            const uint32_t est = uint32_t(e_count) +
                uint32_t((uint64_t(l.n_ent) * uint64_t(e_count)) / (uint64_t(n_expert) * 64ULL)) + 16u;
            const uint32_t gy = std::min<uint32_t>(l.max_tiles, std::max<uint32_t>(32u, est));
            return std::max<uint32_t>(1u, gy);
        };

        const uint64_t tot_gu_dq_b = scale_euniq(2ULL * uint64_t(gu_row) * uint64_t(n_ff) +
                                                 uint64_t(gu_nr) * uint64_t(n_embd) +
                                                 uint64_t(gu_nr) * 4ULL);
        const uint64_t tot_gu_gemm_b = scale_euniq(uint64_t(gu_nr) * uint64_t(n_embd)) +
                                       uint64_t(l.n_ent) * uint64_t(n_embd) +
                                       2ULL * uint64_t(l.n_ent) * uint64_t(gu_nr);
        const uint64_t tot_gu_flops = 4ULL * uint64_t(l.n_ent) * uint64_t(n_ff) * uint64_t(n_embd);

        // 5. SLC-hot Gate+Up chunks: ping-pong double-buffered DQ(c+1) / GEMM(c) overlap into [hs .. gu_h_ptr) when n_slots == 2.
        auto dispatch_gu_dq = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_gu_base + size_t(slot) * l.slc.gu_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(gu_nr) * size_t(n_embd));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(gu_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10DqSlcArgs da{};
            da.p[0] = table;
            da.p[1] = ecnt;
            da.p[2] = w_i8;
            da.p[3] = w_s;
            da.up_off = uint64_t(up_off);
            da.down_off = uint64_t(down_off);
            da.row_bytes = gu_row;
            da.n_expert = uint32_t(n_expert);
            da.e_begin = uint32_t(e_begin);
            da.nr = gu_nr;
            da.nc = uint32_t(n_embd);
            da.n_ff = uint32_t(n_ff);
            if (prof) {
                const uint64_t b = (tot_gu_dq_b * uint64_t(e_count)) / uint64_t(n_expert);
                metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {size_t(n_expert) * sizeof(void*), l.ecnt_b, w_i8_b, w_s_b};
            const uint32_t gx = (gu_nr + 7u) / 8u;
            metal_detail::dispatch(dq_gu_lib, dq_gu_src, dq_gu_kname.c_str(), da, stream,
                                   {gx, uint32_t(e_count), 1u}, 256u,
                                   {da.p, 4u, true, table, m, sz, true}, 0, false);
        };
        auto dispatch_gu_gemm = [&](int c) {
            const int e_begin = c * e_chunk;
            const int e_count = std::min(e_chunk, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_gu_base + size_t(slot) * l.slc.gu_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(gu_nr) * size_t(n_embd));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(gu_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            const uint32_t gy = slc4_gy(e_count);
            MoeA10GemmSlc4Args ga{};
            ga.p[0] = x_buf;
            ga.p[1] = w_i8;
            ga.p[2] = xs_s;
            ga.p[3] = w_s;
            ga.p[4] = gu_h_ptr;
            ga.p[5] = tiles;
            ga.p[6] = cmeta;
            ga.nr = gu_nr;
            ga.nc = uint32_t(n_embd);
            ga.chunk_idx = uint32_t(c);
            ga.e_begin = uint32_t(e_begin);
            ga.grid_y = gy;
            ga.chunk_cnt = 1u;
            if (prof) {
                const uint64_t b  = (tot_gu_gemm_b * uint64_t(e_count)) / uint64_t(n_expert);
                const uint64_t fl = (tot_gu_flops  * uint64_t(e_count)) / uint64_t(n_expert);
                metal_prof_hint(gpu::metal::ProfCat::GemmPrefill, b, fl);
            }
            const gpu::metal::Access m[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                gpu::metal::Access::R};
            const size_t sz[7] = {
                l.x_buf_b, w_i8_b, l.xs_s_b, w_s_b, l.gu_h_b, l.tiles_b, l.cmeta_b};
            const uint32_t gx = gu_nr / 64u;
            metal_detail::dispatch(kLibName, src, gemm_gu_kname, ga, stream,
                                   {gx, gy, 1u}, 128u, {ga.p, 7u, true, nullptr, m, sz}, 0, true);
        };
        if (n_slots == 2 && n_gu_chunks > 1) {
            dispatch_gu_dq(0);
            for (int c = 0; c < n_gu_chunks; ++c) {
                dispatch_gu_gemm(c);
                if (c + 1 < n_gu_chunks) dispatch_gu_dq(c + 1);
            }
        } else {
            for (int c = 0; c < n_gu_chunks; ++c) {
                dispatch_gu_dq(c);
                dispatch_gu_gemm(c);
            }
        }

        // 6. 0-barrier SwiGLU v4 (fast::exp2, fast_math=false) + optional clamp -> (hs_i8, hs_s)
        {
            MoeA10SwigluI8Args sa{};
            sa.p[0] = meta;
            sa.p[1] = gu_h_ptr;
            sa.p[2] = hs;
            sa.p[3] = hs_s;
            sa.n_ff = uint32_t(n_ff);
            sa.clamp_limit = clamp_limit;
            if (prof) {
                const uint64_t b = uint64_t(l.n_ent) * (2ULL * uint64_t(gu_nr) + uint64_t(n_ff) + 4ULL);
                metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {l.meta_b, l.gu_h_b, l.hs_b, l.hs_s_b};
            const uint32_t gx = (n_ff == 512) ? ((l.n_ent + 7u) / 8u) : l.n_ent;
            metal_detail::dispatch(kLibName, src, "poly_a10_moe_swiglu_i8_row_v4", sa, stream,
                                   {gx, 1u, 1u}, 256u, {sa.p, 4u, true, nullptr, m, sz}, 0, false);
        }

        const uint64_t tot_dn_dq_b = scale_euniq(uint64_t(d_row) * uint64_t(n_embd) +
                                                 uint64_t(dn_nr) * uint64_t(n_ff) +
                                                 uint64_t(dn_nr) * 4ULL);
        const uint64_t tot_dn_gemm_b = scale_euniq(uint64_t(dn_nr) * uint64_t(n_ff)) +
                                       uint64_t(l.n_ent) * uint64_t(n_ff) +
                                       2ULL * uint64_t(l.n_ent) * uint64_t(dn_nr);
        const uint64_t tot_dn_flops = 2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) * uint64_t(n_ff);
        const uint32_t dn_dq_gx = (n_ff == 512) ? ((dn_nr + 31u) / 32u) : ((dn_nr + 7u) / 8u);

        // 7. SLC-hot Down chunks: ping-pong double-buffered DQ(c+1) / GEMM(c) overlap into [x_buf .. hs) -> ye_h.
        auto dispatch_dn_dq = [&](int c) {
            const int e_begin = c * ec_dn;
            const int e_count = std::min(ec_dn, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_dn_base + size_t(slot) * l.slc.dn_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(dn_nr) * size_t(n_ff));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(dn_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            MoeA10DqSlcArgs da{};
            da.p[0] = table;
            da.p[1] = ecnt;
            da.p[2] = w_i8;
            da.p[3] = w_s;
            da.up_off = uint64_t(up_off);
            da.down_off = uint64_t(down_off);
            da.row_bytes = d_row;
            da.n_expert = uint32_t(n_expert);
            da.e_begin = uint32_t(e_begin);
            da.nr = dn_nr;
            da.nc = uint32_t(n_ff);
            da.n_ff = uint32_t(n_ff);
            if (prof) {
                const uint64_t b = (tot_dn_dq_b * uint64_t(e_count)) / uint64_t(n_expert);
                metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
            }
            const gpu::metal::Access m[4] = {
                gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::W, gpu::metal::Access::W};
            const size_t sz[4] = {size_t(n_expert) * sizeof(void*), l.ecnt_b, w_i8_b, w_s_b};
            metal_detail::dispatch(dq_dn_lib, dq_dn_src, dq_dn_kname.c_str(), da, stream,
                                   {dn_dq_gx, uint32_t(e_count), 1u}, 256u,
                                   {da.p, 4u, true, table, m, sz, true}, 0, false);
        };
        auto dispatch_dn_gemm = [&](int c) {
            const int c_gu0 = c * dn_k;
            const int chunk_cnt = std::min(dn_k, n_gu_chunks - c_gu0);
            if (c_gu0 >= n_gu_chunks || chunk_cnt <= 0) return;
            const int e_begin = c * ec_dn;
            const int e_count = std::min(ec_dn, n_expert - e_begin);
            const int slot = (n_slots == 2) ? (c & 1) : 0;
            uint8_t* slot_base = w_dn_base + size_t(slot) * l.slc.dn_slot_b;
            const size_t w_i8_b = align256(size_t(e_count) * size_t(dn_nr) * size_t(n_ff));
            const size_t w_s_b  = align256(size_t(e_count) * size_t(dn_nr) * sizeof(float));
            void* w_i8 = slot_base;
            void* w_s  = slot_base + w_i8_b;
            const uint32_t gy = slc4_gy(e_count);
            MoeA10GemmSlc4Args ga{};
            ga.p[0] = hs;
            ga.p[1] = w_i8;
            ga.p[2] = hs_s;
            ga.p[3] = w_s;
            ga.p[4] = ye_h;
            ga.p[5] = tiles;
            ga.p[6] = cmeta;
            ga.nr = dn_nr;
            ga.nc = uint32_t(n_ff);
            ga.chunk_idx = uint32_t(c_gu0);
            ga.e_begin = uint32_t(e_begin);
            ga.grid_y = gy;
            ga.chunk_cnt = uint32_t(chunk_cnt);
            if (prof) {
                const uint64_t b  = (tot_dn_gemm_b * uint64_t(e_count)) / uint64_t(n_expert);
                const uint64_t fl = (tot_dn_flops  * uint64_t(e_count)) / uint64_t(n_expert);
                metal_prof_hint(gpu::metal::ProfCat::GemmPrefill, b, fl);
            }
            const gpu::metal::Access m[7] = {
                gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
                gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::R,
                gpu::metal::Access::R};
            const size_t sz[7] = {
                l.hs_b, w_i8_b, l.hs_s_b, w_s_b, l.ye_h_b, l.tiles_b, l.cmeta_b};
            const uint32_t gx = dn_nr / 64u;
            metal_detail::dispatch(kLibName, src, gemm_dn_kname, ga, stream,
                                   {gx, gy, 1u}, 128u, {ga.p, 7u, true, nullptr, m, sz}, 0, true);
        };
        if (n_slots == 2 && n_dn_chunks > 1) {
            dispatch_dn_dq(0);
            for (int c = 0; c < n_dn_chunks; ++c) {
                dispatch_dn_gemm(c);
                if (c + 1 < n_dn_chunks) dispatch_dn_dq(c + 1);
            }
        } else {
            for (int c = 0; c < n_dn_chunks; ++c) {
                dispatch_dn_dq(c);
                dispatch_dn_gemm(c);
            }
        }
    } else {
    // 4. Activation frontend:
    //    mode=1: coalesced xn -> xn_h (n rows only; skipped if xn_h_pre != nullptr)
    //    mode=2: unpadded coalesced xn (or xn_h_pre) -> xs_h (exact total_rows = n_ent; skips f32_to_f16)
    const void* gu_x_ptr = nullptr;
    size_t gu_x_bytes = 0;
    if (mode == 2) {
        const bool from_h16 = (xn_h_pre != nullptr);
        MoeA10CvtArgs ca{};
        ca.p[0] = meta;
        ca.p[1] = srt_tok;
        ca.p[2] = from_h16 ? xn_h_pre : static_cast<const void*>(xn);
        ca.p[3] = x_buf;
        ca.rows = l.n_ent;
        ca.cols = uint32_t(n_embd);
        const size_t src_b = from_h16 ? xnh_b : xn_b;
        if (prof) {
            const uint64_t b = uint64_t(l.n_ent) * uint64_t(n_embd) * (from_h16 ? 4ULL : 6ULL);
            metal_prof_hint(gpu::metal::ProfCat::Quantize, b, 0ULL);
        }
        const void* r[4] = {meta, srt_tok, ca.p[2], x_buf};
        const gpu::metal::Access m[4] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                         gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sz[4] = {l.meta_b, l.stok_b, src_b, l.x_buf_b};
        metal_detail::dispatch(kLibName, src,
                               from_h16 ? "poly_a10_moe_gather_unpadded_h16" : "poly_a10_moe_gather_unpadded_f16",
                               ca, stream, {l.n_ent, 1u, 1u}, 256u, {r, 4, true, nullptr, m, sz}, 0, false);
        gu_x_ptr = x_buf;
        gu_x_bytes = l.x_buf_b;
    } else if (xn_h_pre != nullptr) {
        gu_x_ptr = xn_h_pre;
        gu_x_bytes = xnh_b;
    } else {
        MoeA10CvtArgs ca{};
        ca.p[0] = xn;
        ca.p[1] = x_buf;
        ca.rows = uint32_t(n);
        ca.cols = uint32_t(n_embd);
        if (prof) {
            metal_prof_hint(gpu::metal::ProfCat::Quantize,
                            uint64_t(xn_b + xnh_b), 0ULL);
        }
        const void* r[2] = {xn, x_buf};
        const gpu::metal::Access m[2] = {gpu::metal::Access::R, gpu::metal::Access::W};
        const size_t sz[2] = {xn_b, l.x_buf_b};
        const uint64_t total4 = (uint64_t(n) * uint64_t(n_embd)) >> 2ULL;
        const uint32_t gx = uint32_t((total4 + 255ULL) / 256ULL);
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_f32_to_f16", ca, stream,
                               {gx, 1u, 1u}, 256u, {r, 2, true, nullptr, m, sz}, 0, false);
        gu_x_ptr = x_buf;
        gu_x_bytes = l.x_buf_b;
    }

    // 5. Fused Gate + Up + SwiGLU -> HS (FP16)
    //    Default: 8 x execution_simdgroup (256 th/TG, 4 th/row, TN=64, M_CAP=128)
    //    Opt-in mode=2 (STRATA_METAL_MOE_GU_F16_K256=1): 4 x execution_simdgroup (128 th/TG, 16 KiB K=256 TGSM, TN=16) + indirect gy
    //    Opt-in mode=2 (STRATA_METAL_MOE_GU_F16_TN16=1): 2 x execution_simdgroup (64 th/TG, 4 KiB TGSM, TN=16) + indirect gy
    {
        MoeA10MppArgs ma{};
        ma.p[0] = table;
        ma.p[1] = gu_x_ptr;
        ma.p[2] = hs;
        ma.p[3] = tiles;
        ma.p[4] = meta;
        ma.p[5] = (mode == 1) ? srt_tok : nullptr;
        ma.up_off = uint64_t(up_off);
        ma.down_off = uint64_t(down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(n_embd);
        ma.n_ff = uint32_t(n_ff);
        ma.clamp_limit = clamp_limit;
        const uint64_t prof_b = prof
            ? (scale_euniq(2ULL * uint64_t(gu_row) * uint64_t(n_ff)) +
               2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) +
               2ULL * uint64_t(l.n_ent) * uint64_t(n_ff))
            : 0ULL;
        const uint64_t prof_f = prof ? (4ULL * uint64_t(l.n_ent) * uint64_t(n_ff) * uint64_t(n_embd)) : 0ULL;
        const gpu::metal::Access m[6] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sz[6] = {
            size_t(n_expert) * sizeof(void*), gu_x_bytes, l.hs_b,
            l.tiles_b, l.meta_b, l.stok_b};
        const gpu::metal::Resources res{ma.p, mode == 1 ? 6u : 5u, true, table, m, sz, true};
        if (use_midbatch_hybrid) {
            const auto& n16_src = metal_detail::moe_mpp_a10_n16_source();
            const auto& mb_src = metal_detail::midbatch_a10_moe_source();
            const char* nax_k = (gu_type == 12)
                ? "poly_a10_moe_gu_f16_n16_ks_q4_K"
                : "poly_a10_moe_gu_f16_n16_ks_q5_K";
            const char* simt_k = (gu_type == 12)
                ? "poly_a10_moe_simt_gu_4sg_m1_q4_K"
                : "poly_a10_moe_simt_gu_4sg_m1_q5_K";
            MoeA10MppArgs ma_s = ma;
            ma_s.p[3] = simt_tiles;
            const size_t sz_s[5] = {
                size_t(n_expert) * sizeof(void*), gu_x_bytes, l.hs_b,
                l.simt_tiles_b, l.meta_b};
            const gpu::metal::Resources res_s{ma_s.p, 5u, true, table, m, sz_s, true};
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(stream), true);
            a10_dispatch_maybe_indirect(kN16LibName, nax_k, n16_src, ma, stream, meta, 16ULL,
                                        gu_ind_gx, l.max_tiles, 128u, res, want_ind,
                                        prof, prof_b, prof_f);
            a10_dispatch_maybe_indirect(metal_detail::kMidbatchMoeLibName, simt_k, mb_src, ma_s,
                                        stream, meta, 48ULL, gu_simt_gx, l.max_simt_tiles, 128u,
                                        res_s, want_ind, false, 0ULL, 0ULL);
        } else if (use_n16_mode2) {
            const auto& n16_src = metal_detail::moe_mpp_a10_n16_source();
            const char* kname = n16_gu_ks
                ? ((gu_type == 12) ? "poly_a10_moe_gu_f16_n16_ks_q4_K" : "poly_a10_moe_gu_f16_n16_ks_q5_K")
                : ((gu_type == 12) ? "poly_a10_moe_gu_f16_n16_n32_q4_K" : "poly_a10_moe_gu_f16_n16_n32_q5_K");
            a10_dispatch_maybe_indirect(kN16LibName, kname, n16_src, ma, stream, meta, 16ULL,
                                        gu_ind_gx, l.max_tiles, 128u, res, want_ind,
                                        prof, prof_b, prof_f);
        } else if (use_gu_k256) {
            const char* gu_lib = is_q2_gu ? kQ2LibName : kLibName;
            const std::string& gu_src = is_q2_gu ? metal_detail::moe_mpp_a10_q2_source() : src;
            const std::string kname = std::string("poly_a10_moe_gu_f16_dev_tn16_k256_") +
                                      a10_moe_type_tag(gu_type, allow_q3);
            a10_dispatch_maybe_indirect(gu_lib, kname.c_str(), gu_src, ma, stream, meta, 16ULL,
                                        gu_ind_gx, l.max_tiles, 128u, res, want_ind,
                                        prof, prof_b, prof_f);
        } else if (use_gu_tn16) {
            const char* gu_lib = is_q2_gu ? kQ2LibName : kLibName;
            const std::string& gu_src = is_q2_gu ? metal_detail::moe_mpp_a10_q2_source() : src;
            const std::string kname = std::string("poly_a10_moe_gu_f16_dev_tn16_") +
                                      a10_moe_type_tag(gu_type, allow_q3);
            a10_dispatch_maybe_indirect(gu_lib, kname.c_str(), gu_src, ma, stream, meta, 16ULL,
                                        gu_ind_gx, l.max_tiles, 64u, res, want_ind,
                                        prof, prof_b, prof_f);
        } else {
            if (prof) metal_prof_hint(gpu::metal::ProfCat::GemmPrefill, prof_b, prof_f);
            const bool is_q2 = a10_moe_is_q2_type(gu_type);
            const char* gu_lib = is_q2 ? kQ2LibName : kLibName;
            const std::string& gu_src = is_q2 ? metal_detail::moe_mpp_a10_q2_source() : src;
            const std::string kname = std::string(mode == 2 ? "poly_a10_moe_gu_f16_dev_" : "poly_a10_moe_gu_f16_tg_") +
                                      a10_moe_type_tag(gu_type, allow_q3);
            const uint32_t gx = uint32_t(n_ff / 64);
            metal_detail::dispatch(gu_lib, gu_src, kname.c_str(), ma, stream,
                                   {gx, l.max_tiles, 1u}, 256u, res, 0, true);
        }
    }

    // 6. Down projection -> FP16 YE_h: 8 x execution_simdgroup dev x tg (8 KiB TGSM = 4 TGs/core, 256 th/TG, M_CAP=128)
    {
        MoeA10MppArgs ma{};
        ma.p[0] = table;
        ma.p[1] = hs;
        ma.p[2] = ye_h;
        ma.p[3] = tiles;
        ma.p[4] = meta;
        ma.p[5] = nullptr;
        ma.up_off = uint64_t(up_off);
        ma.down_off = uint64_t(down_off);
        ma.gu_row = gu_row;
        ma.d_row = d_row;
        ma.n_embd = uint32_t(n_embd);
        ma.n_ff = uint32_t(n_ff);
        ma.clamp_limit = clamp_limit;
        const uint64_t prof_b = prof
            ? (scale_euniq(uint64_t(d_row) * uint64_t(n_embd)) +
               2ULL * uint64_t(l.n_ent) * uint64_t(n_ff) +
               2ULL * uint64_t(l.n_ent) * uint64_t(n_embd))
            : 0ULL;
        const uint64_t prof_f = prof ? (2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) * uint64_t(n_ff)) : 0ULL;
        const gpu::metal::Access m[5] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::W,
            gpu::metal::Access::R, gpu::metal::Access::R};
        const size_t sz[5] = {
            size_t(n_expert) * sizeof(void*), l.hs_b, l.ye_h_b,
            l.tiles_b, l.meta_b};
        const gpu::metal::Resources res{ma.p, 5u, true, table, m, sz, true};
        if (use_midbatch_hybrid) {
            const auto& n16_src = metal_detail::moe_mpp_a10_n16_source();
            const auto& mb_src = metal_detail::midbatch_a10_moe_source();
            const char* nax_k = (d_type == 13)
                ? "poly_a10_moe_dn_f16_n16_2sg_q5_K"
                : "poly_a10_moe_dn_f16_n16_2sg_q6_K";
            const char* simt_k = (d_type == 13)
                ? "poly_a10_moe_simt_dn_m1_q5_K"
                : "poly_a10_moe_simt_dn_m1_q6_K";
            MoeA10MppArgs ma_s = ma;
            ma_s.p[3] = simt_tiles;
            const size_t sz_s[5] = {
                size_t(n_expert) * sizeof(void*), l.hs_b, l.ye_h_b,
                l.simt_tiles_b, l.meta_b};
            const gpu::metal::Resources res_s{ma_s.p, 5u, true, table, m, sz_s, true};
            gpu::metal::ParallelScope par(static_cast<gpu::Stream>(stream), true);
            a10_dispatch_maybe_indirect(kN16LibName, nax_k, n16_src, ma, stream, meta, 32ULL,
                                        dn_gx, l.max_tiles, 64u, res, want_ind,
                                        prof, prof_b, prof_f);
            a10_dispatch_maybe_indirect(metal_detail::kMidbatchMoeLibName, simt_k, mb_src, ma_s,
                                        stream, meta, 64ULL, dn_simt_gx, l.max_simt_tiles, 64u,
                                        res_s, want_ind, false, 0ULL, 0ULL);
        } else if (use_n16_mode2) {
            const auto& n16_src = metal_detail::moe_mpp_a10_n16_source();
            const char* kname = n16_dn_2sg
                ? ((d_type == 13) ? "poly_a10_moe_dn_f16_n16_2sg_q5_K" : "poly_a10_moe_dn_f16_n16_2sg_q6_K")
                : ((d_type == 13) ? "poly_a10_moe_dn_f16_n16_4sg_q5_K" : "poly_a10_moe_dn_f16_n16_4sg_q6_K");
            const uint32_t dn_th = n16_dn_2sg ? 64u : 128u;
            a10_dispatch_maybe_indirect(kN16LibName, kname, n16_src, ma, stream, meta, 32ULL,
                                        dn_gx, l.max_tiles, dn_th, res, want_ind,
                                        prof, prof_b, prof_f);
        } else {
            const bool is_q2 = !planar_q6_n8 && a10_moe_is_q2_type(d_type);
            const char* dn_lib = is_q2 ? kQ2LibName : kLibName;
            const std::string& dn_src = is_q2 ? metal_detail::moe_mpp_a10_q2_source() : src;
            const std::string kname = planar_q6_n8
                ? std::string("poly_a10_moe_down_f16_q6_K_n8")
                : (std::string("poly_a10_moe_down_f16_") + a10_moe_type_tag(d_type, allow_q3));
            if (want_ind) {
                a10_dispatch_maybe_indirect(dn_lib, kname.c_str(), dn_src, ma, stream, meta, 32ULL,
                                            dn_gx, l.max_tiles, 256u, res, true,
                                            prof, prof_b, prof_f);
            } else {
                if (prof) metal_prof_hint(gpu::metal::ProfCat::GemmPrefill, prof_b, prof_f);
                metal_detail::dispatch(dn_lib, dn_src, kname.c_str(), ma, stream,
                                       {dn_gx, l.max_tiles, 1u}, 256u, res, 0, true);
            }
        }
    }
    }

    // 7. Vectorized deterministic FP16 combine -> fo (+= when add_to_out), or defer into next-layer GR write+norm.
    if (defer_mc != nullptr) {
        defer_mc->ye_h = ye_h;
        defer_mc->ye_h_b = l.ye_h_b;
        defer_mc->pos = pos;
        defer_mc->pos_b = l.pos_b;
        defer_mc->d_wts = d_wts;
        defer_mc->wts_b = size_t(l.n_ent) * sizeof(float);
        defer_mc->sh_fo = fo;
        defer_mc->n_used = n_used;
        defer_mc->rows = n;
        defer_mc->n_embd = n_embd;
        defer_mc->stream = stream;
        return;
    }
    {
        MoeA10CombineArgs ca{};
        ca.p[0] = ye_h;
        ca.p[1] = pos;
        ca.p[2] = d_wts;
        ca.p[3] = fo;
        ca.n_tok = uint32_t(n);
        ca.n_embd = uint32_t(n_embd);
        ca.topk = uint32_t(n_used);
        ca.add_to_out = add_to_out ? 1u : 0u;
        const size_t wts_b = size_t(l.n_ent) * sizeof(float);
        const size_t fo_b  = size_t(n) * size_t(n_embd) * sizeof(float);
        if (prof) {
            const uint64_t b = 2ULL * uint64_t(l.n_ent) * uint64_t(n_embd) +
                               (add_to_out ? 8ULL : 4ULL) * uint64_t(n) * uint64_t(n_embd) +
                               8ULL * uint64_t(l.n_ent);
            metal_prof_hint(gpu::metal::ProfCat::NormElem, b,
                            2ULL * uint64_t(n_embd) * uint64_t(l.n_ent));
        }
        const gpu::metal::Access m[4] = {
            gpu::metal::Access::R, gpu::metal::Access::R, gpu::metal::Access::R,
            add_to_out ? gpu::metal::Access::RW : gpu::metal::Access::W};
        const size_t sz[4] = {l.ye_h_b, l.pos_b, wts_b, fo_b};
        const uint32_t n8 = uint32_t(n_embd >> 3);
        const uint32_t gy = (n8 + 255u) / 256u;
        metal_detail::dispatch(kLibName, src, "poly_a10_moe_combine_f16", ca, stream,
                               {uint32_t(n), gy, 1u}, 256u, {ca.p, 4u, true, nullptr, m, sz}, 0, false);
    }
}

bool execute_mode(int mode, const void* const* table, int gu_type, int d_type,
                  size_t up_off, size_t down_off, int n_expert, int n_used,
                  int n_embd, int n_ff, int n, float clamp_limit,
                  const float* xn, const int32_t* ids,
                  const float* d_wts, float* fo, void* stream,
                  const void* xn_h_pre, bool add_to_out, bool unchunked, bool planar_q6_n8,
                  bool planar_moe_n16, bool allow_q3, MetalDeferredMoeCombine* defer_mc = nullptr) {
    if (mode != 1 && mode != 2 && mode != 3 && mode != 4) return false;
    if (planar_q6_n8 && planar_moe_n16) return false;
    if (!table || !ids || !d_wts || !fo || (!xn && !xn_h_pre)) return false;
    if (n < (planar_moe_n16 ? 1 : 16) || n_used <= 0) return false;
    if (defer_mc != nullptr) {
        if (defer_mc->active || !add_to_out || n_used < 1 || n_used > 16 ||
            n_embd <= 0 || n_embd > 2048 || (n_embd & 7) != 0 ||
            moe_mpp_a10_scratch().has_deferred_leases()) {
            return false;
        }
    }
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    if (!a10_moe_shape_fits(gu_type, d_type, n_expert, n_embd, n_ff, allow_q3)) return false;
    if (!planar_moe_n16) {
        metal_planar_moe_n16_guard_table("metal_moe_mpp_a10_run", gu_type, table, 0ULL, n_expert, nullptr);
        metal_planar_moe_n16_guard_table("metal_moe_mpp_a10_run", gu_type, table, up_off, n_expert, nullptr);
        metal_planar_moe_n16_guard_table("metal_moe_mpp_a10_run", d_type, table, down_off, n_expert, nullptr);
    }
    if (planar_moe_n16) {
        if (mode == 1) return false;
        if (!a10_moe_n16_types_supported(gu_type, d_type)) return false;
        if ((up_off & 15ULL) != 0ULL || (down_off & 15ULL) != 0ULL) return false;
        if (mode == 3 || mode == 4) {
            if (!moe_mpp_a10_i8_n16_ready()) return false;
        } else {
            if (!moe_mpp_a10_n16_ready()) return false;
        }
    } else {
        if (!a10_moe_off_aligned(gu_type, up_off)) return false;
        if (planar_q6_n8) {
            if (d_type != 14 || (down_off & 15ULL) != 0ULL) return false;
            if (mode == 4 ? !moe_mpp_a10_i8_v4_q6_n8_ready()
                          : (mode == 3 ? !moe_mpp_a10_i8_q6_n8_ready() : !moe_mpp_a10_q6_n8_ready())) {
                return false;
            }
        } else if (!a10_moe_off_aligned(d_type, down_off)) {
            return false;
        }
    }
    if (mode == 4 ? !moe_mpp_a10_i8_v4_ready()
                  : (mode == 3 ? !moe_mpp_a10_i8_ready() : !moe_mpp_a10_ready())) {
        return false;
    }
    if ((a10_moe_is_q2_type(gu_type) || a10_moe_is_q2_type(d_type)) && !moe_mpp_a10_q2_ready(mode)) {
        return false;
    }

    const bool midbatch_on = planar_moe_n16 && (mode != 1) && metal_midbatch_a10_enabled();
    const int max_n = metal_detail::moe_mpp_a10_resolve_chunk_rows(
        mode, n_expert, n_used, n_embd, n_ff, n, xn_h_pre != nullptr, unchunked,
        planar_moe_n16, midbatch_on);
    if (defer_mc != nullptr && n > max_n) return false;
    const int peak_m = std::min(n, max_n);
    const ChunkLayout peak_l = compute_layout(mode, n_expert, n_used, n_embd, n_ff, peak_m,
                                              xn_h_pre != nullptr, planar_moe_n16, midbatch_on);
    size_t peak_need = peak_l.total_b;
    const int tail_m = (n > max_n) ? (n % max_n) : 0;
    if (tail_m > 0) {
        const ChunkLayout tail_l = compute_layout(mode, n_expert, n_used, n_embd, n_ff, tail_m,
                                                  xn_h_pre != nullptr, planar_moe_n16, midbatch_on);
        peak_need = std::max(peak_need, tail_l.total_b);
    }
    auto scratch_lease = moe_mpp_a10_scratch().ensure_leased(
        peak_need, stream, /*reject_if_deferred=*/defer_mc != nullptr);
    uint8_t* base = static_cast<uint8_t*>(scratch_lease.ptr);
    if (!base) return false;

    const void* cached_xn_i8 = nullptr;
    const void* cached_xn_s = nullptr;
    metal_detail::DqStoreLease cached_xn_lease;
    if ((mode == 3 || mode == 4) && xn != nullptr && xn_h_pre == nullptr &&
        metal_a10_direct_i8_prefill_enabled() && n_used >= 2 && (n_embd & 15) == 0 &&
        moe_mpp_a10_copy_gather_ready()) {
        metal_detail::metal_dense_i8_borrow_cached_x_f32(
            xn, int64_t(n), int64_t(n_embd), stream, cached_xn_i8, cached_xn_s, cached_xn_lease);
    }
    for (int off = 0; off < n; off += max_n) {
        const int m = std::min(max_n, n - off);
        const ChunkLayout cl = (m == peak_m)
            ? peak_l
            : compute_layout(mode, n_expert, n_used, n_embd, n_ff, m,
                             xn_h_pre != nullptr, planar_moe_n16, midbatch_on);
        run_chunk(base, cl, table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                  n_embd, n_ff, m, clamp_limit,
                  xn ? (xn + size_t(off) * size_t(n_embd)) : nullptr,
                  xn_h_pre ? (static_cast<const uint16_t*>(xn_h_pre) + size_t(off) * size_t(n_embd)) : nullptr,
                  cached_xn_i8 ? (static_cast<const uint8_t*>(cached_xn_i8) + size_t(off) * size_t(n_embd)) : nullptr,
                  cached_xn_s ? (static_cast<const float*>(cached_xn_s) + size_t(off)) : nullptr,
                  ids + size_t(off) * size_t(n_used),
                  d_wts + size_t(off) * size_t(n_used),
                  fo + size_t(off) * size_t(n_embd),
                  add_to_out, planar_q6_n8, planar_moe_n16, allow_q3, midbatch_on, stream, defer_mc);
    }
    if (defer_mc != nullptr) {
        moe_mpp_a10_scratch().promote_to_deferred(scratch_lease);
        defer_mc->lease_ctx = &moe_mpp_a10_scratch();
        defer_mc->release_lease = &MoeMppA10Scratch::release_deferred_lease;
        defer_mc->active = true;
    }
    return true;
}

std::atomic<size_t> g_warmed_q3_pipelines{0};
std::atomic<size_t> g_warmed_tn16_pipelines{0};
std::atomic<size_t> g_warmed_k256_pipelines{0};
std::atomic<size_t> g_warmed_n16_pipelines{0};

void warm_n16_pipelines(int mode, std::string& err) {
    const auto& src = metal_detail::moe_mpp_a10_n16_source();
    size_t ok_n = 0;
    for (const char* k : {"poly_a10_moe_plan_fused_1tg_m32", "poly_a10_moe_plan_scan_v2_m32"}) {
        if (strata::poly::metal_detail::pipeline(kN16LibName, src.c_str(), k, err, false) != nullptr) ++ok_n;
    }
    for (const char* k : {"poly_a10_moe_gu_f16_n16_ks_q4_K", "poly_a10_moe_gu_f16_n16_ks_q5_K",
                          "poly_a10_moe_gu_f16_n16_n32_q4_K", "poly_a10_moe_gu_f16_n16_n32_q5_K",
                          "poly_a10_moe_dn_f16_n16_2sg_q5_K", "poly_a10_moe_dn_f16_n16_2sg_q6_K",
                          "poly_a10_moe_dn_f16_n16_4sg_q5_K", "poly_a10_moe_dn_f16_n16_4sg_q6_K"}) {
        if (strata::poly::metal_detail::pipeline(kN16LibName, src.c_str(), k, err, true) != nullptr) ++ok_n;
    }
    if (mode == 3 || mode == 4) {
        for (const char* k : {"poly_a10_moe_dq_i8_row_gu_q4_K_n16",
                              "poly_a10_moe_dq_i8_row_gu_q5_K_n16_v4",
                              "poly_a10_moe_dq_i8_row_dn_q5_K_n16_v4",
                              "poly_a10_moe_dq_i8_row_dn_q6_K_n16_v4"}) {
            if (strata::poly::metal_detail::pipeline(kN16LibName, src.c_str(), k, err, false) != nullptr) ++ok_n;
        }
    }
    g_warmed_n16_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
    if (metal_midbatch_a10_enabled()) {
        metal_detail::warm_midbatch_a10_moe_pipelines(err);
    }
}

void warm_gu_f16_tn16_pipelines(const std::string& src, std::string& err) {
    for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
        const std::string kn = std::string("poly_a10_moe_gu_f16_dev_tn16_") + t;
        if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kn.c_str(), err, true) != nullptr) {
            g_warmed_tn16_pipelines.fetch_add(1u, std::memory_order_relaxed);
        }
    }
}

void warm_gu_f16_k256_pipelines(const std::string& src, std::string& err) {
    if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_plan_fused_1tg", err, false) != nullptr) {
        g_warmed_k256_pipelines.fetch_add(1u, std::memory_order_relaxed);
    }
    for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
        const std::string kn = std::string("poly_a10_moe_gu_f16_dev_tn16_k256_") + t;
        if (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), kn.c_str(), err, true) != nullptr) {
            g_warmed_k256_pipelines.fetch_add(1u, std::memory_order_relaxed);
        }
    }
}

void warm_q3_i8_pipelines(const std::string& src, std::string& err) {
    for (const char* t : {"q3_K", "iq3_xxs", "iq3_s", "iq4_xs"}) {
        const std::string dq_gu = std::string("poly_a10_moe_dq_i8_row_gu_") + t;
        const std::string dq_dn = std::string("poly_a10_moe_dq_i8_row_dn_") + t;
        const std::string fb_gu = std::string("poly_a10_moe_gu_f16_dev_") + t;
        const std::string fb_dn = std::string("poly_a10_moe_down_f16_") + t;
        size_t ok_n = 0;
        ok_n += (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_gu.c_str(), err, false) != nullptr) ? 1u : 0u;
        ok_n += (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_dn.c_str(), err, false) != nullptr) ? 1u : 0u;
        ok_n += (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_gu.c_str(), err, true) != nullptr) ? 1u : 0u;
        ok_n += (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_dn.c_str(), err, true) != nullptr) ? 1u : 0u;
        g_warmed_q3_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
    }
}

}  // namespace

namespace metal_detail {

Slc4ChunkLimits resolve_slc4_chunk_limits(const MetalHwTopo& topo, bool autotune_on,
                                          const char* echunk_raw, const char* dn_k_raw) noexcept {
    Slc4ChunkLimits out{};
    const int dn_k_ov = parse_strict_range_int(dn_k_raw, 1, 16);
    if (!echunk_raw || !*echunk_raw) {
        if (metal_tier_defaults(topo, autotune_on).moe_slc4_echunk_auto) {
            out.max_ec_gu = 3;
            out.want_dn_k = (dn_k_ov > 0) ? dn_k_ov : 2;
        }
        return out;
    }
    if (iequals_ascii(echunk_raw, "0") || iequals_ascii(echunk_raw, "off") ||
        iequals_ascii(echunk_raw, "false") || iequals_ascii(echunk_raw, "no")) {
        return out;
    }
    if (iequals_ascii(echunk_raw, "auto") || iequals_ascii(echunk_raw, "on") ||
        iequals_ascii(echunk_raw, "true") || iequals_ascii(echunk_raw, "yes") ||
        iequals_ascii(echunk_raw, "slc")) {
        if (metal_tier_defaults(topo, autotune_on).moe_slc4_echunk_auto) {
            out.max_ec_gu = 3;
            out.want_dn_k = (dn_k_ov > 0) ? dn_k_ov : 2;
        }
        return out;
    }
    const int ec_ov = parse_strict_range_int(echunk_raw, 1, 64);
    if (ec_ov > 0) {
        out.max_ec_gu = ec_ov;
        out.want_dn_k = (dn_k_ov > 0) ? dn_k_ov : 1;
    }
    return out;
}

const std::string& moe_mpp_a10_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_MPP_A10_SOURCE);
    return src;
}

const std::string& moe_mpp_a10_n16_source() {
    static const std::string src = read_source(STRATA_POLY_MOE_MPP_A10_N16_SOURCE);
    return src;
}

const std::string& moe_mpp_a10_q2_source() {
    static const std::string src =
        "#include <metal_stdlib>\n"
        "#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\n"
        "using namespace metal;\n"
        "using namespace mpp::tensor_ops;\n"
        "#define GGML_COMMON_DECL_METAL\n"
        "#define GGML_COMMON_IMPL_METAL\n" +
        read_source(STRATA_POLY_QUANT_COMMON) +
        read_source(STRATA_POLY_MOE_MPP_A10_Q2_SOURCE);
    return src;
}

size_t moe_mpp_a10_warmed_n16_pipelines_for_test() noexcept {
    return g_warmed_n16_pipelines.load(std::memory_order_relaxed);
}

size_t moe_mpp_a10_scratch_allocated_bytes() noexcept {
    return moe_mpp_a10_scratch().alloc_bytes.load(std::memory_order_relaxed);
}

size_t moe_mpp_a10_warmed_q3_pipelines_for_test() noexcept {
    return g_warmed_q3_pipelines.load(std::memory_order_relaxed);
}

bool moe_gu_f16_tn16_flag_on() noexcept {
    return gu_f16_tn16_flag_on_impl();
}

void set_metal_moe_gu_f16_tn16_for_test(int mode) noexcept {
    g_override_gu_f16_tn16.store(mode, std::memory_order_release);
}

size_t moe_mpp_a10_warmed_tn16_pipelines_for_test() noexcept {
    return g_warmed_tn16_pipelines.load(std::memory_order_relaxed);
}

bool moe_gu_f16_k256_flag_on() noexcept {
    return gu_f16_k256_flag_on_impl();
}

void set_metal_moe_gu_f16_k256_for_test(int mode) noexcept {
    g_override_gu_f16_k256.store(mode, std::memory_order_release);
}

size_t moe_mpp_a10_warmed_k256_pipelines_for_test() noexcept {
    return g_warmed_k256_pipelines.load(std::memory_order_relaxed);
}

void set_moe_mpp_a10_i8_min_n_for_test(int min_n) noexcept {
    g_slc_min_n_override.store(min_n, std::memory_order_release);
}

void set_moe_mpp_a10_slc4_limits_for_test(int max_ec_gu, int want_dn_k) noexcept {
    g_slc4_max_ec_override.store(max_ec_gu, std::memory_order_release);
    g_slc4_dn_k_override.store(want_dn_k, std::memory_order_release);
}

int moe_mpp_a10_max_ent_cap(int mode) noexcept {
    return (mode >= 3 && metal_large_prompt_batch_scratch_enabled()) ? 131072 : 65536;
}

int moe_mpp_a10_resolve_chunk_rows(int mode, int n_expert, int n_used, int n_embd, int n_ff,
                                   int n, bool has_xn_h_pre, bool unchunked,
                                   bool planar_moe_n16, bool midbatch_on) noexcept {
    int max_ent_cap = moe_mpp_a10_max_ent_cap(mode);
    int max_by_ent = std::max(1, max_ent_cap / std::max(1, n_used));
    int max_n = (!unchunked && is_small_mem_mac()) ? std::min(256, max_by_ent) : max_by_ent;
    if (mode >= 3 && max_ent_cap > 65536) {
        const int peak_m = std::min(n, max_n);
        const ChunkLayout peak_l = compute_layout(mode, n_expert, n_used, n_embd, n_ff, peak_m,
                                                  has_xn_h_pre, planar_moe_n16, midbatch_on);
        if (peak_l.eff_mode < 3) {
            max_by_ent = std::max(1, 65536 / std::max(1, n_used));
            max_n = (!unchunked && is_small_mem_mac()) ? std::min(256, max_by_ent) : max_by_ent;
        }
    }
    return max_n;
}

bool moe_mpp_a10_run_mode(int mode, const void* const* table, int gu_type, int d_type,
                          size_t up_off, size_t down_off, int n_expert, int n_used,
                          int n_embd, int n_ff, int n, float clamp_limit,
                          const float* xn, const int32_t* ids,
                          const float* d_wts, float* fo, void* stream,
                          const void* xn_h_pre, bool add_to_out, bool unchunked, bool planar_q6_n8,
                          bool planar_moe_n16, MetalDeferredMoeCombine* defer_mc) {
    return execute_mode(mode, table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                        n_embd, n_ff, n, clamp_limit, xn, ids, d_wts, fo, stream,
                        xn_h_pre, add_to_out, unchunked, planar_q6_n8, planar_moe_n16,
                        q3_flag_enabled(), defer_mc);
}

bool moe_mpp_a10_gather_i8_raw_for_test(const void* meta, const void* srt_tok,
                                        const void* src_x, bool from_h16,
                                        void* dst_i8, void* dst_s,
                                        void* tmp_xn_i8, void* tmp_xn_s,
                                        uint32_t n_tok, uint32_t n_ent, uint32_t cols,
                                        bool use_copy_gather, void* stream) {
    if (!meta || !srt_tok || !src_x || !dst_i8 || !dst_s || n_tok == 0u || n_ent == 0u || cols == 0u || (cols & 15u) != 0u) {
        return false;
    }
    const auto& src = moe_mpp_a10_source();
    const size_t meta_b = 256ULL;
    const size_t stok_b = size_t(n_ent) * sizeof(int32_t);
    const size_t src_b = size_t(n_tok) * size_t(cols) * (from_h16 ? sizeof(uint16_t) : sizeof(float));
    const size_t dst_b = size_t(n_ent) * size_t(cols);
    const size_t ds_b = size_t(n_ent) * sizeof(float);
    if (use_copy_gather) {
        if (!tmp_xn_i8 || !tmp_xn_s || !moe_mpp_a10_copy_gather_ready()) return false;
        const size_t tmp_b = size_t(n_tok) * size_t(cols);
        const size_t tmps_b = size_t(n_tok) * sizeof(float);
        MoeA10QuantXnI8Args qa{};
        qa.p[0] = src_x;
        qa.p[1] = tmp_xn_i8;
        qa.p[2] = tmp_xn_s;
        qa.rows = n_tok;
        qa.cols = cols;
        const void* rq[3] = {src_x, tmp_xn_i8, tmp_xn_s};
        const gpu::metal::Access mq[3] = {gpu::metal::Access::R, gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t szq[3] = {src_b, tmp_b, tmps_b};
        uint32_t qgx = n_tok;
        uint32_t qth = (cols <= 2048u) ? 128u : 256u;
        if (from_h16 && cols == 2048u) {
            qgx = (n_tok + 7u) / 8u;
            qth = 256u;
        }
        dispatch(kLibName, src, from_h16 ? "poly_a10_moe_quant_xn_i8_row_h16" : "poly_a10_moe_quant_xn_i8_row_f32",
                 qa, stream, {qgx, 1u, 1u}, qth, {rq, 3u, true, nullptr, mq, szq}, 0, false);

        MoeA10GatherI8CopyArgs ga{};
        ga.p[0] = meta;
        ga.p[1] = srt_tok;
        ga.p[2] = tmp_xn_i8;
        ga.p[3] = tmp_xn_s;
        ga.p[4] = dst_i8;
        ga.p[5] = dst_s;
        ga.rows = n_ent;
        ga.cols = cols;
        const void* rg[6] = {meta, srt_tok, tmp_xn_i8, tmp_xn_s, dst_i8, dst_s};
        const gpu::metal::Access mg[6] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::R, gpu::metal::Access::R,
                                          gpu::metal::Access::W, gpu::metal::Access::W};
        const size_t szg[6] = {meta_b, stok_b, tmp_b, tmps_b, dst_b, ds_b};
        dispatch(kLibName, src, "poly_a10_moe_gather_unpadded_i8_copy",
                 ga, stream, {(n_ent + 7u) / 8u, 1u, 1u}, 256u, {rg, 6u, true, nullptr, mg, szg}, 0, false);
        return true;
    }
    MoeA10CvtI8Args ca{};
    ca.p[0] = meta;
    ca.p[1] = srt_tok;
    ca.p[2] = src_x;
    ca.p[3] = dst_i8;
    ca.p[4] = dst_s;
    ca.rows = n_ent;
    ca.cols = cols;
    const void* r[5] = {meta, srt_tok, src_x, dst_i8, dst_s};
    const gpu::metal::Access m[5] = {gpu::metal::Access::R, gpu::metal::Access::R,
                                     gpu::metal::Access::R, gpu::metal::Access::W,
                                     gpu::metal::Access::W};
    const size_t sz[5] = {meta_b, stok_b, src_b, dst_b, ds_b};
    uint32_t gx = n_ent;
    uint32_t th = (cols <= 2048u) ? 128u : 256u;
    if (from_h16 && cols == 2048u) {
        gx = (n_ent + 7u) / 8u;
        th = 256u;
    }
    dispatch(kLibName, src, from_h16 ? "poly_a10_moe_gather_unpadded_i8_row_h16" : "poly_a10_moe_gather_unpadded_i8_row_f32",
             ca, stream, {gx, 1u, 1u}, th, {r, 5u, true, nullptr, m, sz}, 0, false);
    return true;
}

}  // namespace metal_detail

int metal_moe_mpp_a10_mode() noexcept {
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return 0;
    if (!metal_detail::metal_prefill_a10_enabled()) return 0;
    const int ov = g_override_mode.load(std::memory_order_acquire);
    int want = (ov >= 0) ? ov : env_prefill_a10_moe_mode();
    if (want < 0) want = metal_detail::metal_tier_defaults_now().prefill_a10_moe_mode;
    if (want == 1 || want == 2) return moe_mpp_a10_ready() ? want : 0;
    if (want == 3) return moe_mpp_a10_i8_ready() ? 3 : 0;
    if (want == 4) return moe_mpp_a10_i8_v4_ready() ? 4 : 0;
    return 0;
}

bool metal_moe_mpp_a10_enabled() noexcept {
    return metal_moe_mpp_a10_mode() > 0;
}

void metal_moe_mpp_a10_set_override(int mode) noexcept {
    g_override_mode.store(mode, std::memory_order_release);
}

bool metal_moe_mpp_a10_q3_enabled() noexcept {
    if (!metal_moe_mpp_a10_enabled()) return false;
    return q3_flag_enabled();
}

void metal_moe_mpp_a10_set_q3_override(int v) noexcept {
    g_override_q3.store(v, std::memory_order_release);
}

bool metal_moe_gu_f16_tn16_enabled() noexcept {
    if (!gu_f16_tn16_flag_on_impl()) return false;
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    const int mode = metal_moe_mpp_a10_mode();
    if (mode != 2 && mode != 3 && mode != 4) return false;
    return moe_mpp_a10_gu_tn16_ready();
}

bool metal_moe_gu_f16_k256_enabled() noexcept {
    if (!gu_f16_k256_flag_on_impl()) return false;
    if (metal_detail::mm_backend() != metal_detail::MmBackend::Metal4Mpp) return false;
    const int mode = metal_moe_mpp_a10_mode();
    if (mode != 2 && mode != 3 && mode != 4) return false;
    return moe_mpp_a10_gu_tn16_k256_ready();
}

bool metal_moe_mpp_a10_ready_for(int gu_type, int d_type, int n_expert, int n_embd, int n_ff,
                                 bool planar_q6_n8, bool planar_moe_n16) noexcept {
    if (planar_q6_n8 && planar_moe_n16) return false;
    const int mode = metal_moe_mpp_a10_mode();
    if (mode == 0) return false;
    if (planar_moe_n16) {
        if (mode == 1) return false;
        if (!a10_moe_n16_types_supported(gu_type, d_type)) return false;
        if (mode == 3 || mode == 4) {
            if (!moe_mpp_a10_i8_n16_ready()) return false;
        } else {
            if (!moe_mpp_a10_n16_ready()) return false;
        }
        return a10_moe_shape_fits(gu_type, d_type, n_expert, n_embd, n_ff, false);
    }
    if (planar_q6_n8) {
        if (d_type != 14) return false;
        if (mode == 4 ? !moe_mpp_a10_i8_v4_q6_n8_ready()
                      : (mode == 3 ? !moe_mpp_a10_i8_q6_n8_ready() : !moe_mpp_a10_q6_n8_ready())) {
            return false;
        }
    }
    if (!a10_moe_shape_fits(gu_type, d_type, n_expert, n_embd, n_ff, metal_moe_mpp_a10_q3_enabled())) {
        return false;
    }
    if ((a10_moe_is_q2_type(gu_type) || a10_moe_is_q2_type(d_type)) && !moe_mpp_a10_q2_ready(mode)) {
        return false;
    }
    return true;
}

bool metal_moe_mpp_a10_off_aligned(int type, size_t off) noexcept {
    return a10_moe_off_aligned(type, off);
}

void warm_moe_mpp_a10_pipelines() {
    const int mode = metal_moe_mpp_a10_mode();
    if (mode == 0) return;
    const bool warm_q3 =
        (g_override_q3.load(std::memory_order_acquire) == 1 || env_prefill_a10_moe_q3() == 1) &&
        metal_moe_mpp_a10_q3_enabled();
    const auto& src = metal_detail::moe_mpp_a10_source();
    std::string err;
    if (mode == 4) {
        for (const char* k : {"poly_a10_moe_plan_hist_v2", "poly_a10_moe_plan_scan_slc4",
                              "poly_a10_moe_plan_scan_v2", "poly_a10_moe_plan_place_v2",
                              "poly_a10_moe_combine_f16",
                              "poly_a10_moe_gather_unpadded_i8_row_f32",
                              "poly_a10_moe_gather_unpadded_i8_row_h16",
                              "poly_a10_moe_swiglu_i8_row_v4",
                              "poly_a10_moe_gather_unpadded_f16",
                              "poly_a10_moe_gather_unpadded_h16"}) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, false);
        }
        if (metal_a10_direct_i8_prefill_enabled()) {
            for (const char* k : {"poly_a10_moe_quant_xn_i8_row_f32",
                                  "poly_a10_moe_quant_xn_i8_row_h16",
                                  "poly_a10_moe_gather_unpadded_i8_copy"}) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, false);
            }
        }
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc4_k512", err, true);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc4_k2048", err, true);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc4_dyn", err, true);
        for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
            const bool is_q5 = (std::string_view(t) == "q5_K");
            const std::string dq_gu = is_q5 ? std::string("poly_a10_moe_dq_i8_row_gu_q5_K_v4")
                                            : (std::string("poly_a10_moe_dq_i8_row_gu_") + t);
            const std::string dq_dn = is_q5 ? std::string("poly_a10_moe_dq_i8_row_dn_q5_K_v4")
                                            : (std::string("poly_a10_moe_dq_i8_row_dn_") + t);
            const std::string fb_gu = std::string("poly_a10_moe_gu_f16_dev_") + t;
            const std::string fb_dn = std::string("poly_a10_moe_down_f16_") + t;
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_gu.c_str(), err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_dn.c_str(), err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_gu.c_str(), err, true);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_dn.c_str(), err, true);
        }
        if (warm_q3) warm_q3_i8_pipelines(src, err);
        if (metal_moe_gu_f16_k256_enabled()) {
            warm_gu_f16_k256_pipelines(src, err);
            if (warm_q3 && metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
                (void) moe_mpp_a10_q2_gu_tn16_k256_ready(nullptr);
            }
        } else if (metal_moe_gu_f16_tn16_enabled()) {
            warm_gu_f16_tn16_pipelines(src, err);
            if (warm_q3 && metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
                (void) moe_mpp_a10_q2_gu_tn16_ready(nullptr);
            }
        }
        if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dq_i8_row_dn_q6_K_n8_v4", err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q6_K_n8", err, true);
        }
        if (metal_planar_moe_n16_enabled()) warm_n16_pipelines(mode, err);
        return;
    }
    if (mode == 3) {
        for (const char* k : {"poly_a10_moe_plan_hist_v2", "poly_a10_moe_plan_scan_slc",
                              "poly_a10_moe_plan_scan_v2", "poly_a10_moe_plan_place_v2",
                              "poly_a10_moe_combine_f16",
                              "poly_a10_moe_gather_unpadded_i8_row_f32",
                              "poly_a10_moe_gather_unpadded_i8_row_h16",
                              "poly_a10_moe_swiglu_i8_row",
                              "poly_a10_moe_gather_unpadded_f16",
                              "poly_a10_moe_gather_unpadded_h16"}) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, false);
        }
        if (metal_a10_direct_i8_prefill_enabled()) {
            for (const char* k : {"poly_a10_moe_quant_xn_i8_row_f32",
                                  "poly_a10_moe_quant_xn_i8_row_h16",
                                  "poly_a10_moe_gather_unpadded_i8_copy"}) {
                strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, false);
            }
        }
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc_gu", err, true);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gemm_i8_slc_dn", err, true);
        for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
            const std::string dq_gu = std::string("poly_a10_moe_dq_i8_row_gu_") + t;
            const std::string dq_dn = std::string("poly_a10_moe_dq_i8_row_dn_") + t;
            const std::string fb_gu = std::string("poly_a10_moe_gu_f16_dev_") + t;
            const std::string fb_dn = std::string("poly_a10_moe_down_f16_") + t;
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_gu.c_str(), err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dq_dn.c_str(), err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_gu.c_str(), err, true);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), fb_dn.c_str(), err, true);
        }
        if (warm_q3) warm_q3_i8_pipelines(src, err);
        if (metal_moe_gu_f16_k256_enabled()) {
            warm_gu_f16_k256_pipelines(src, err);
            if (warm_q3 && metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
                (void) moe_mpp_a10_q2_gu_tn16_k256_ready(nullptr);
            }
        } else if (metal_moe_gu_f16_tn16_enabled()) {
            warm_gu_f16_tn16_pipelines(src, err);
            if (warm_q3 && metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
                (void) moe_mpp_a10_q2_gu_tn16_ready(nullptr);
            }
        }
        if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_dq_i8_row_dn_q6_K_n8", err, false);
            strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q6_K_n8", err, true);
        }
        if (metal_planar_moe_n16_enabled()) warm_n16_pipelines(mode, err);
        return;
    }
    for (const char* k : {"poly_a10_moe_plan_hist_v2", "poly_a10_moe_plan_scan_v2",
                          "poly_a10_moe_plan_place_v2", "poly_a10_moe_combine_f16"}) {
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), k, err, false);
    }
    if (mode == 2) {
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gather_unpadded_f16", err, false);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_gather_unpadded_h16", err, false);
    } else {
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_f32_to_f16", err, false);
    }
    const char* gu_pfx = (mode == 2) ? "poly_a10_moe_gu_f16_dev_" : "poly_a10_moe_gu_f16_tg_";
    for (const char* t : {"q4_K", "q5_K", "q6_K", "q8_0"}) {
        const std::string gu_k = std::string(gu_pfx) + t;
        const std::string dn_k = std::string("poly_a10_moe_down_f16_") + t;
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), gu_k.c_str(), err, true);
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dn_k.c_str(), err, true);
    }
    if (mode == 2) {
        if (metal_moe_gu_f16_k256_enabled()) {
            warm_gu_f16_k256_pipelines(src, err);
            if (warm_q3 && metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
                (void) moe_mpp_a10_q2_gu_tn16_k256_ready(nullptr);
            }
        } else if (metal_moe_gu_f16_tn16_enabled()) {
            warm_gu_f16_tn16_pipelines(src, err);
            if (warm_q3 && metal_detail::is_apple10_ultra_96g_tier(metal_detail::hw_topo())) {
                (void) moe_mpp_a10_q2_gu_tn16_ready(nullptr);
            }
        }
    }
    if (warm_q3) {
        for (const char* t : {"q3_K", "iq3_xxs", "iq3_s", "iq4_xs"}) {
            const std::string gu_k = std::string(gu_pfx) + t;
            const std::string dn_k = std::string("poly_a10_moe_down_f16_") + t;
            size_t ok_n = 0;
            ok_n += (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), gu_k.c_str(), err, true) != nullptr) ? 1u : 0u;
            ok_n += (strata::poly::metal_detail::pipeline(kLibName, src.c_str(), dn_k.c_str(), err, true) != nullptr) ? 1u : 0u;
            g_warmed_q3_pipelines.fetch_add(ok_n, std::memory_order_relaxed);
        }
    }
    if ((metal_planar_q6k_mode() & kPlanarQ6KMoe) != 0) {
        strata::poly::metal_detail::pipeline(kLibName, src.c_str(), "poly_a10_moe_down_f16_q6_K_n8", err, true);
    }
    if (mode == 2 && metal_planar_moe_n16_enabled()) warm_n16_pipelines(mode, err);
}

void metal_moe_mpp_a10_release_scratch(void* stream) noexcept {
    moe_mpp_a10_scratch().release(stream);
    const int mode = metal_moe_mpp_a10_mode();
    if (mode == 3 || mode == 4 ||
        metal_detail::dense_i8_splitk_small_n_enabled() ||
        metal_gr_prefill_i8_enabled()) {
        metal_detail::dq_store_release_uncaptured(stream);
    }
}

bool metal_moe_mpp_a10_can_defer_combine(int gu_type, int d_type, size_t up_off, size_t down_off,
                                         int n_expert, int n_used, int n_embd, int n_ff, int n,
                                         bool planar_q6_n8, bool planar_moe_n16, void* stream) noexcept {
    if (planar_q6_n8 && planar_moe_n16) return false;
    if (n < (planar_moe_n16 ? 1 : 16) || n_used < 1 || n_used > 16) return false;
    if (n_embd <= 0 || n_embd > 2048 || (n_embd & 7) != 0) return false;
    if (gpu::stream_capturing(static_cast<gpu::Stream>(stream))) return false;
    if (moe_mpp_a10_scratch().has_deferred_leases()) return false;
    const int mode = metal_moe_mpp_a10_mode();
    if (mode == 0) return false;
    const bool midbatch_on = planar_moe_n16 && (mode != 1) && metal_midbatch_a10_enabled();
    const int max_n = metal_detail::moe_mpp_a10_resolve_chunk_rows(
        mode, n_expert, n_used, n_embd, n_ff, n, /*has_xn_h_pre=*/false, /*unchunked=*/false,
        planar_moe_n16, midbatch_on);
    if (n > max_n) return false;
    if (!metal_moe_mpp_a10_ready_for(gu_type, d_type, n_expert, n_embd, n_ff, planar_q6_n8, planar_moe_n16)) {
        return false;
    }
    if (planar_moe_n16) {
        return (up_off & 15ULL) == 0ULL && (down_off & 15ULL) == 0ULL;
    }
    if (!a10_moe_off_aligned(gu_type, up_off)) return false;
    return planar_q6_n8 ? ((down_off & 15ULL) == 0ULL) : a10_moe_off_aligned(d_type, down_off);
}

bool metal_moe_mpp_a10_run(const void* const* table, int gu_type, int d_type,
                           size_t up_off, size_t down_off, int n_expert, int n_used,
                           int n_embd, int n_ff, int n, float clamp_limit,
                           const float* xn, const int32_t* ids,
                           const float* d_wts, float* fo, void* stream,
                           const void* xn_h_pre, bool add_to_out, bool planar_q6_n8,
                           bool planar_moe_n16, MetalDeferredMoeCombine* defer_mc) {
    const int mode = metal_moe_mpp_a10_mode();
    if (mode == 0) return false;
    return execute_mode(mode, table, gu_type, d_type, up_off, down_off, n_expert, n_used,
                        n_embd, n_ff, n, clamp_limit, xn, ids, d_wts, fo, stream,
                        xn_h_pre, add_to_out, /*unchunked=*/false, planar_q6_n8,
                        planar_moe_n16, metal_moe_mpp_a10_q3_enabled(), defer_mc);
}

}  // namespace strata::poly
