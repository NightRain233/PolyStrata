// src/poly/hip_coop_guard.hpp - host-testable co-residency guards for HIP Wave32 cooperative spin-wait kernels
// and Windows standalone ROCm DLL search-path helper.
//
// Pure C++ (no HIP headers), unit-tested without a GPU in hip_coop_guard_test.cpp.
#pragma once

#include <cstddef>
#include <cstring>
#include <string>
#include <string_view>

#include "strata/kernels/gfx_arch.hpp"

namespace strata::poly {

// q4_hip_hc_mix_fused_kernel launches 80 CTAs (256 threads/CTA) and spin-waits for all 80 CTAs at
// hip_hc_wait(&sync_st[1], 80u). Assuming 2 resident CTAs per CU (16 wave32/CU on RDNA3/3.5/4), fewer than
// 40 CUs cannot hold all 80 CTAs simultaneously and deterministically deadlock.
constexpr int kHipHcMixFusedCtas = 80;
constexpr int kHipHcMixFusedBlocksPerCu = 2;
constexpr int kHipHcMixFusedMinCus = kHipHcMixFusedCtas / kHipHcMixFusedBlocksPerCu;

/// Parse a tri-state environment override for HIP cooperative kernels:
///   -1: unset or empty (auto)
///    0: explicitly disabled (starts with '0')
///    1: explicitly enabled (any other non-empty string)
inline int parse_hip_coop_env(const char* raw) noexcept {
    if (raw == nullptr || raw[0] == '\0') return -1;
    if (raw[0] == '0') return 0;
    return 1;
}

/// Eligibility gate for the 80-CTA cooperative q4_hip_hc_mix_fused_kernel.
///
/// Hard deadlock floor: requires Wave32 and cu_count >= kHipHcMixFusedMinCus (40), even when env_mode > 0.
/// Default (env_mode < 0): enabled only on >= 40-CU RDNA3/3.5/4 targets covered by gfx_arch_is_gfx11_wmma /
/// gfx_arch_is_gfx12; fail-closed on null/empty/unknown architectures and unverified RDNA2 (opt-in via env_mode > 0
/// on >= 40-CU Wave32 GPUs).
inline bool hip_hc_mix_fused_allowed(int cu_count, int warp_size, const char* gcn_arch, int env_mode) noexcept {
    if (warp_size != 32 || cu_count < kHipHcMixFusedMinCus) return false;
    if (env_mode == 0) return false;
    if (env_mode > 0) return true;
    return strata::kernels::gfx_arch_is_gfx11_wmma(gcn_arch) || strata::kernels::gfx_arch_is_gfx12(gcn_arch);
}

/// Eligibility gate for single-sequence (SEG_MODE == 0) q4_hip_gdn_decode_1launch_kernel.
///
/// Launches v_heads CTAs with __launch_bounds__(256) (no min-blocks-per-CU guarantee) where CTAs 0..k_heads-1
/// spin-wait on pair_cnt updates from CTAs k_heads..v_heads-1. Worst-case 1 CTA/CU occupancy therefore requires
/// cu_count >= v_heads to guarantee co-residency without deadlock.
inline bool hip_gdn_1launch_c1_allowed(int cu_count, int warp_size, int v_heads, int k_heads, int env_mode) noexcept {
    if (env_mode == 0) return false;
    if (warp_size != 32 || v_heads <= 0 || k_heads <= 0 || k_heads > 16 || v_heads != 2 * k_heads) return false;
    return cu_count >= v_heads;
}

/// Derive "<exe_dir>\\rocm\\bin" from a full executable path for Windows SetDllDirectoryW.
///
/// Contract:
/// - Finds the last '\\' or '/' separator in `exe_path`.
/// - Returns empty if `exe_path` is empty, has no separator, starts with the only separator (`cut == 0`, e.g.
///   "/strata-poly.exe"), or ends with a trailing separator (`cut + 1 == exe_path.size()`, no filename).
/// - Otherwise returns `exe_path.substr(0, cut) + "\\rocm\\bin"` (so "C:\\strata-poly.exe" -> "C:\\rocm\\bin"
///   and "C:\\pkg\\strata-poly.exe" -> "C:\\pkg\\rocm\\bin").
template <class CharT>
inline std::basic_string<CharT> resolve_win_rocm_bin_dir(std::basic_string_view<CharT> exe_path) {
    if (exe_path.empty()) return {};
    const CharT seps[2] = {static_cast<CharT>('\\'), static_cast<CharT>('/')};
    const std::size_t cut = exe_path.find_last_of(std::basic_string_view<CharT>(seps, 2));
    if (cut == std::basic_string_view<CharT>::npos || cut == 0 || cut + 1 == exe_path.size()) return {};
    static constexpr char kSuffix[] = "\\rocm\\bin";
    std::basic_string<CharT> out;
    out.reserve(cut + (sizeof(kSuffix) - 1));
    out.append(exe_path.data(), cut);
    for (std::size_t i = 0; i + 1 < sizeof(kSuffix); ++i) {
        out.push_back(static_cast<CharT>(kSuffix[i]));
    }
    return out;
}

}  // namespace strata::poly
