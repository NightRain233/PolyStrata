// Host-only unit tests for HIP Wave32 cooperative kernel co-residency guards and Windows ROCm DLL path helper
// (no GPU or model required).
#include "hip_coop_guard.hpp"

#include <climits>
#include <cstdio>
#include <string>
#include <string_view>

namespace {

int g_failed = 0;

void check(bool cond, const char* msg) {
    if (!cond) {
        std::fprintf(stderr, "FAIL: %s\n", msg);
        ++g_failed;
    }
}

}  // namespace

int main() {
    using namespace strata::poly;

    static_assert(kHipHcMixFusedCtas == 80, "fused HC mixer launches 80 CTAs");
    static_assert(kHipHcMixFusedBlocksPerCu == 2, "fused HC mixer targets 2 resident CTAs per CU");
    static_assert(kHipHcMixFusedMinCus == 40, "80 CTAs / 2 CTAs per CU requires at least 40 CUs");

    // 1. Tri-state env parser (matches legacy getenv semantics: unset/empty -> -1, leading '0' -> 0, else -> 1).
    check(parse_hip_coop_env(nullptr) == -1, "nullptr env must return -1 (auto)");
    check(parse_hip_coop_env("") == -1, "empty env must return -1 (auto)");
    check(parse_hip_coop_env("0") == 0, "\"0\" must return 0 (off)");
    check(parse_hip_coop_env("01") == 0, "\"01\" starts with '0' and must return 0 (off)");
    check(parse_hip_coop_env("1") == 1, "\"1\" must return 1 (on)");
    check(parse_hip_coop_env("true") == 1, "\"true\" must return 1 (on)");

    // 2. hip_hc_mix_fused_allowed: hard < 40 CU deadlock floor across default and explicit env=1.
    struct LowCuCase {
        int cus;
        const char* arch;
        const char* label;
    };
    const LowCuCase low_cu_cases[] = {
        {0, "gfx1151", "0-CU fail-closed"},
        {-1, "gfx1151", "negative-CU fail-closed"},
        {12, "gfx1103", "12-CU RDNA3 iGPU (780M)"},
        {16, "gfx1150", "16-CU RDNA3.5 iGPU (890M)"},
        {28, "gfx1032", "28-CU RDNA2 (RX 6600)"},
        {32, "gfx1032", "32-CU RDNA2 (RX 6600 XT)"},
        {32, "gfx1102", "32-CU RDNA3 (RX 7600)"},
        {32, "gfx1200", "32-CU RDNA4 (RX 9060 XT)"},
        {39, "gfx1151", "39-CU boundary below 40"},
    };
    for (const auto& c : low_cu_cases) {
        check(!hip_hc_mix_fused_allowed(c.cus, 32, c.arch, -1), c.label);
        check(!hip_hc_mix_fused_allowed(c.cus, 32, c.arch, 0), c.label);
        check(!hip_hc_mix_fused_allowed(c.cus, 32, c.arch, 1), c.label);
    }

    // >= 40-CU RDNA3/3.5/4 targets: ON by default, OFF when env=0, ON when env=1.
    struct HighCuDefaultOnCase {
        int cus;
        const char* arch;
        const char* label;
    };
    const HighCuDefaultOnCase default_on_cases[] = {
        {40, "gfx1151", "40-CU gfx1151"},
        {40, "gfx1151:sramecc-:xnack-", "40-CU gfx1151 with feature suffix"},
        {54, "gfx1101", "54-CU gfx1101 (RX 7700 XT)"},
        {60, "gfx1101", "60-CU gfx1101 (RX 7800 XT)"},
        {84, "gfx1100", "84-CU gfx1100 (RX 7900 XT)"},
        {96, "gfx1100:sramecc-:xnack-", "96-CU gfx1100 (RX 7900 XTX)"},
        {56, "gfx1201", "56-CU gfx1201 (RX 9070)"},
        {64, "gfx1201:sramecc-:xnack-", "64-CU gfx1201 (RX 9070 XT)"},
    };
    for (const auto& c : default_on_cases) {
        check(hip_hc_mix_fused_allowed(c.cus, 32, c.arch, -1), c.label);
        check(hip_hc_mix_fused_allowed(c.cus, 32, c.arch, 1), c.label);
        check(!hip_hc_mix_fused_allowed(c.cus, 32, c.arch, 0), c.label);
    }

    // >= 40-CU RDNA2 targets: OFF by default, ON with explicit env=1, OFF with env=0.
    const HighCuDefaultOnCase rdna2_cases[] = {
        {40, "gfx1031", "40-CU gfx1031 (RX 6700 XT)"},
        {80, "gfx1030", "80-CU gfx1030 (RX 6900 XT)"},
        {80, "gfx1030:sramecc-:xnack-", "80-CU gfx1030 with feature suffix"},
    };
    for (const auto& c : rdna2_cases) {
        check(!hip_hc_mix_fused_allowed(c.cus, 32, c.arch, -1), c.label);
        check(hip_hc_mix_fused_allowed(c.cus, 32, c.arch, 1), c.label);
        check(!hip_hc_mix_fused_allowed(c.cus, 32, c.arch, 0), c.label);
    }

    // Null / empty / unknown gcn_arch: fail-closed by default; explicit env=1 allowed only when cu >= 40 && wave32.
    const char* unknown_arches[] = {nullptr, "", "gfx1152", "gfx1152:sramecc-:xnack-"};
    for (const char* arch : unknown_arches) {
        check(!hip_hc_mix_fused_allowed(40, 32, arch, -1), "unknown arch must be OFF by default at 40 CUs");
        check(!hip_hc_mix_fused_allowed(64, 32, arch, -1), "unknown arch must be OFF by default at 64 CUs");
        check(!hip_hc_mix_fused_allowed(40, 32, arch, 0), "unknown arch must be OFF with env=0");
        check(hip_hc_mix_fused_allowed(40, 32, arch, 1), "unknown arch may opt in with env=1 at >= 40 CUs wave32");
        check(!hip_hc_mix_fused_allowed(39, 32, arch, 1), "unknown arch with env=1 must fail below 40 CUs");
        check(!hip_hc_mix_fused_allowed(64, 64, arch, 1), "unknown arch with env=1 must fail on wave64");
    }

    // Non-wave32 always rejected regardless of CU count, arch, or env_mode.
    for (int warp : {0, 16, 64, -32}) {
        for (int env : {-1, 0, 1}) {
            check(!hip_hc_mix_fused_allowed(96, warp, "gfx1100", env), "non-wave32 must reject fused HC mixer");
            check(!hip_hc_mix_fused_allowed(64, warp, "gfx1201", env), "non-wave32 must reject fused HC mixer (gfx12)");
        }
    }

    // 3. hip_gdn_1launch_c1_allowed (SEG_MODE == 0 single-sequence pair_cnt spin-wait).
    // Standard 32 v_heads / 16 k_heads: requires cu_count >= 32 even when env=1.
    for (int cus : {-1, 0, 12, 16, 28, 31}) {
        check(!hip_gdn_1launch_c1_allowed(cus, 32, 32, 16, -1), "GDN 1-launch must reject < 32 CUs for v_heads=32 (auto)");
        check(!hip_gdn_1launch_c1_allowed(cus, 32, 32, 16, 1), "GDN 1-launch must reject < 32 CUs for v_heads=32 (env=1)");
        check(!hip_gdn_1launch_c1_allowed(cus, 32, 32, 16, 0), "GDN 1-launch must reject < 32 CUs for v_heads=32 (env=0)");
    }
    for (int cus : {32, 40, 64, 96}) {
        check(hip_gdn_1launch_c1_allowed(cus, 32, 32, 16, -1), "GDN 1-launch must allow >= 32 CUs for v_heads=32 (auto)");
        check(hip_gdn_1launch_c1_allowed(cus, 32, 32, 16, 1), "GDN 1-launch must allow >= 32 CUs for v_heads=32 (env=1)");
        check(!hip_gdn_1launch_c1_allowed(cus, 32, 32, 16, 0), "GDN 1-launch must honor env=0 for >= 32 CUs");
    }

    // Smaller geometry: v_heads=16, k_heads=8 -> exact 16-CU boundary.
    check(!hip_gdn_1launch_c1_allowed(15, 32, 16, 8, -1), "v_heads=16 must reject 15 CUs (auto)");
    check(!hip_gdn_1launch_c1_allowed(15, 32, 16, 8, 1), "v_heads=16 must reject 15 CUs (env=1)");
    check(hip_gdn_1launch_c1_allowed(16, 32, 16, 8, -1), "v_heads=16 must allow 16 CUs (auto)");
    check(hip_gdn_1launch_c1_allowed(16, 32, 16, 8, 1), "v_heads=16 must allow 16 CUs (env=1)");
    check(!hip_gdn_1launch_c1_allowed(16, 32, 16, 8, 0), "v_heads=16 must honor env=0");

    // Invalid geometries & non-wave32.
    check(!hip_gdn_1launch_c1_allowed(96, 32, 31, 16, -1), "v_heads != 2*k_heads must be rejected");
    check(!hip_gdn_1launch_c1_allowed(96, 32, 16, 16, -1), "v_heads == k_heads must be rejected");
    check(!hip_gdn_1launch_c1_allowed(96, 32, 34, 17, -1), "k_heads > 16 must be rejected");
    check(!hip_gdn_1launch_c1_allowed(96, 32, 32, INT_MAX, -1), "k_heads == INT_MAX must be rejected without overflow");
    check(!hip_gdn_1launch_c1_allowed(96, 32, 0, 0, -1), "v_heads == 0 && k_heads == 0 must be rejected");
    check(!hip_gdn_1launch_c1_allowed(96, 32, -2, -1, -1), "negative heads must be rejected");
    check(!hip_gdn_1launch_c1_allowed(96, 32, 32, -16, -1), "negative k_heads must be rejected");
    check(!hip_gdn_1launch_c1_allowed(96, 64, 32, 16, -1), "wave64 must be rejected for GDN 1-launch");
    check(!hip_gdn_1launch_c1_allowed(96, 0, 32, 16, 1), "warp_size=0 must be rejected for GDN 1-launch");

    // 4. resolve_win_rocm_bin_dir (narrow char).
    check(resolve_win_rocm_bin_dir(std::string_view("C:\\PolyStrata\\strata-poly.exe")) == "C:\\PolyStrata\\rocm\\bin",
          "standard Windows path (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("C:\\Program Files\\PolyStrata\\bin\\strata-poly.exe")) ==
              "C:\\Program Files\\PolyStrata\\bin\\rocm\\bin",
          "nested Windows path with spaces (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("C:/PolyStrata/strata-poly.exe")) == "C:/PolyStrata\\rocm\\bin",
          "forward-slash Windows path (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("C:\\PolyStrata/bin\\strata-poly.exe")) ==
              "C:\\PolyStrata/bin\\rocm\\bin",
          "mixed-slash Windows path (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("C:\\strata-poly.exe")) == "C:\\rocm\\bin",
          "drive root backslash path (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("C:/strata-poly.exe")) == "C:\\rocm\\bin",
          "drive root forward-slash path (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("strata-poly.exe")).empty(), "no separator must return empty (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("")).empty(), "empty path must return empty (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("C:\\PolyStrata\\")).empty(),
          "trailing backslash must return empty (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("C:/PolyStrata/")).empty(),
          "trailing forward slash must return empty (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("/strata-poly.exe")).empty(),
          "leading forward slash (cut==0) must return empty (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("\\strata-poly.exe")).empty(),
          "leading backslash (cut==0) must return empty (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("/")).empty(), "single forward slash must return empty (char)");
    check(resolve_win_rocm_bin_dir(std::string_view("\\")).empty(), "single backslash must return empty (char)");

    // 5. resolve_win_rocm_bin_dir (wide wchar_t).
    check(resolve_win_rocm_bin_dir(std::wstring_view(L"C:\\PolyStrata\\strata-poly.exe")) ==
              L"C:\\PolyStrata\\rocm\\bin",
          "standard Windows path (wchar_t)");
    check(resolve_win_rocm_bin_dir(std::wstring_view(L"C:/PolyStrata/strata-poly.exe")) ==
              L"C:/PolyStrata\\rocm\\bin",
          "forward-slash Windows path (wchar_t)");
    check(resolve_win_rocm_bin_dir(std::wstring_view(L"C:\\strata-poly.exe")) == L"C:\\rocm\\bin",
          "drive root path (wchar_t)");
    check(resolve_win_rocm_bin_dir(std::wstring_view(L"strata-poly.exe")).empty(),
          "no separator must return empty (wchar_t)");
    check(resolve_win_rocm_bin_dir(std::wstring_view(L"")).empty(), "empty path must return empty (wchar_t)");
    check(resolve_win_rocm_bin_dir(std::wstring_view(L"C:\\PolyStrata\\")).empty(),
          "trailing backslash must return empty (wchar_t)");
    check(resolve_win_rocm_bin_dir(std::wstring_view(L"/strata-poly.exe")).empty(),
          "leading forward slash (cut==0) must return empty (wchar_t)");
    check(resolve_win_rocm_bin_dir(std::wstring_view(L"\\strata-poly.exe")).empty(),
          "leading backslash (cut==0) must return empty (wchar_t)");

    std::printf("poly_hip_coop_guard_test: %s\n", g_failed ? "FAIL" : "PASS");
    return g_failed ? 1 : 0;
}
